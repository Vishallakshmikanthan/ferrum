//! Fixed-trace scheduling comparison harness (`Sequential` vs `StaticBatch` vs `Continuous`)
//! measuring TTFT, TPOT, E2E latency, queue delay (`p50`/`p95`/`p99`), throughput,
//! and SLO goodput (`IMPLEMENTATION.md` P06-T03).

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::thread;
use std::time::{Duration, Instant};

use ferrum_core::Result;
use ferrum_engine::{BatchedPagedRunner, SamplingParams};
use ferrum_kv::{PagedKvManager, PrefixNamespace};
use serde::{Deserialize, Serialize};

use crate::policy::{SchedulerConfig, SchedulerMetricsSnapshot, SchedulingMode};
use crate::scheduler::{ContinuousScheduler, EnqueueRequest, SequenceStepEvent};

/// One deterministic request entry inside a fixed benchmark trace.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraceRequest {
    /// Stable request identifier.
    pub request_id: String,
    /// Tenant scope (`"tenant-a"`, `"tenant-b"`, ...).
    pub tenant_id: String,
    /// Relative arrival timestamp in milliseconds from trace start `t = 0`.
    pub arrival_offset_ms: u64,
    /// Exact tokenized prompt IDs.
    pub prompt_tokens: Vec<u32>,
    /// Maximum new tokens to generate.
    pub max_new_tokens: usize,
    /// Sampling temperature (`0.0` = greedy for exact cross-mode parity verification).
    pub temperature: f32,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

/// Interactive Service Level Objective thresholds defining SLO goodput.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SloThresholds {
    /// Maximum acceptable Time To First Token (queue wait + prefill) in milliseconds.
    pub max_ttft_ms: f64,
    /// Maximum acceptable average Time Per Output Token after the first token in milliseconds.
    pub max_tpot_ms: f64,
}

/// Summary distribution (`mean`, `p50`, `p95`, `p99`, `max`) in milliseconds.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LatencyStats {
    /// Sample count.
    pub count: usize,
    /// Arithmetic mean in milliseconds.
    pub mean_ms: f64,
    /// Median (`50th` percentile) in milliseconds.
    pub p50_ms: f64,
    /// `95th` percentile in milliseconds.
    pub p95_ms: f64,
    /// `99th` percentile in milliseconds.
    pub p99_ms: f64,
    /// Maximum observed value in milliseconds.
    pub max_ms: f64,
}

impl LatencyStats {
    /// Computes exact summary statistics from an unsorted millisecond sample slice.
    pub fn from_samples(samples: &[f64]) -> Self {
        if samples.is_empty() {
            return Self::default();
        }
        let mut sorted = samples.to_vec();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let mean_ms = samples.iter().sum::<f64>() / (samples.len() as f64);
        Self {
            count: samples.len(),
            mean_ms,
            p50_ms: percentile_sorted(&sorted, 0.50),
            p95_ms: percentile_sorted(&sorted, 0.95),
            p99_ms: percentile_sorted(&sorted, 0.99),
            max_ms: *sorted.last().unwrap_or(&0.0),
        }
    }
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = (((sorted.len() - 1) as f64) * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

/// Recorded per-request result from replaying a fixed trace under one scheduling mode.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RequestTraceOutcome {
    /// Request identifier.
    pub request_id: String,
    /// Tenant identifier.
    pub tenant_id: String,
    /// Prompt token count.
    pub prompt_tokens: usize,
    /// Generated output token IDs (used to verify exact cross-mode greedy parity!).
    pub generated_tokens: Vec<u32>,
    /// Prompt tokens reused from prefix cache.
    pub prefix_matched_tokens: usize,
    /// Queue delay in milliseconds.
    pub queue_delay_ms: f64,
    /// Time To First Token in milliseconds.
    pub ttft_ms: f64,
    /// Average Time Per Output Token in milliseconds.
    pub tpot_ms: f64,
    /// End-to-end latency in milliseconds.
    pub e2e_ms: f64,
    /// Whether this request satisfied BOTH `max_ttft_ms` and `max_tpot_ms`.
    pub met_slo: bool,
}

/// Aggregated metrics comparing one [`SchedulingMode`] on a fixed request trace.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraceModeSummary {
    /// Evaluated scheduling mode (`Sequential`, `StaticBatch`, or `Continuous`).
    pub mode: SchedulingMode,
    /// Total requests replayed.
    pub total_requests: usize,
    /// Completed requests.
    pub completed_requests: usize,
    /// Failed or cancelled requests (expected `0` on healthy trace runs).
    pub failed_or_cancelled_requests: usize,
    /// Cumulative prompt tokens processed.
    pub total_prompt_tokens: usize,
    /// Cumulative output tokens emitted.
    pub total_output_tokens: usize,
    /// Total wall-clock elapsed time for the trace in milliseconds.
    pub total_elapsed_ms: f64,
    /// Aggregate output throughput (`total_output_tokens / total_elapsed_sec`).
    pub output_tokens_per_sec: f64,
    /// Aggregate request completion rate (`completed_requests / total_elapsed_sec`).
    pub requests_per_sec: f64,
    /// SLO thresholds evaluated.
    pub slo_thresholds: SloThresholds,
    /// Number of completed requests meeting both TTFT and TPOT SLOs.
    pub slo_met_requests: usize,
    /// Percentage of requests meeting SLO (`0.0..=100.0`).
    pub slo_attainment_pct: f64,
    /// SLO goodput (`slo_met_requests / total_elapsed_sec`).
    pub slo_goodput_req_per_sec: f64,
    /// Queue wait delay distribution (`ms`).
    pub queue_delay_ms: LatencyStats,
    /// TTFT distribution (`ms`).
    pub ttft_ms: LatencyStats,
    /// TPOT distribution (`ms`).
    pub tpot_ms: LatencyStats,
    /// End-to-end latency distribution (`ms`).
    pub e2e_ms: LatencyStats,
    /// Scheduler high-water marks and counters.
    pub scheduler_metrics: SchedulerMetricsSnapshot,
    /// Whether all KV blocks returned to `allocated == 0` with valid invariants after trace end.
    pub zero_kv_leaks_verified: bool,
    /// Per-request recorded outputs and latencies.
    pub outcomes: Vec<RequestTraceOutcome>,
}

/// Replays `trace` deterministically honoring each request's `arrival_offset_ms` against
/// `engine` + `pool` under `config`, returning complete throughput, percentile, and SLO goodput metrics.
#[allow(clippy::too_many_arguments)]
pub fn run_fixed_trace<E: BatchedPagedRunner>(
    engine: &E,
    pool: &mut E::Pool,
    config: SchedulerConfig,
    num_kv_blocks: usize,
    kv_block_size: usize,
    base_namespace: &PrefixNamespace,
    eos_token_ids: &[u32],
    max_seq_len: usize,
    trace: &[TraceRequest],
    slo: SloThresholds,
) -> Result<TraceModeSummary> {
    let mode = config.mode;
    let kv_manager = PagedKvManager::new(num_kv_blocks, kv_block_size)?;
    let mut sched = ContinuousScheduler::new(config, kv_manager)?;

    let mut pending: Vec<&TraceRequest> = trace.iter().collect();
    pending.sort_by_key(|r| r.arrival_offset_ms);
    let mut next_idx = 0usize;

    let mut outcomes_by_id: BTreeMap<String, RequestTraceOutcome> = BTreeMap::new();
    let mut failed_or_cancelled = 0usize;

    let trace_start = Instant::now();

    while next_idx < pending.len() || sched.has_pending_work() {
        let now = Instant::now();
        let elapsed_ms = now.saturating_duration_since(trace_start).as_millis() as u64;

        while next_idx < pending.len() && pending[next_idx].arrival_offset_ms <= elapsed_ms {
            let req = pending[next_idx];
            next_idx += 1;
            let arrival_time = trace_start + Duration::from_millis(req.arrival_offset_ms);
            let ns = base_namespace.with_tenant(&req.tenant_id)?;
            let params = SamplingParams {
                temperature: req.temperature,
                top_k: 0,
                top_p: 1.0,
                seed: req.seed,
                max_new_tokens: req.max_new_tokens,
                eos_token_ids: eos_token_ids.to_vec(),
            };
            let _ = sched.enqueue(EnqueueRequest {
                request_id: req.request_id.clone(),
                tenant_id: req.tenant_id.clone(),
                namespace: ns,
                prompt_tokens: req.prompt_tokens.clone(),
                sampling_params: params,
                max_seq_len,
                cancel_flag: Arc::new(AtomicBool::new(false)),
                arrival_time: Some(arrival_time),
            });
        }

        if !sched.has_pending_work() {
            if next_idx < pending.len() {
                let target =
                    trace_start + Duration::from_millis(pending[next_idx].arrival_offset_ms);
                let now2 = Instant::now();
                if target > now2 {
                    thread::sleep(target - now2);
                }
            }
            continue;
        }

        let step_events = sched.step(engine, pool)?;
        for ev in step_events {
            match ev.event {
                SequenceStepEvent::Finished {
                    prompt_tokens,
                    generated_tokens,
                    prefix_matched_tokens,
                    queue_delay_ms,
                    ttft_ms,
                    tpot_ms,
                    e2e_ms,
                    ..
                } => {
                    let tenant_id = trace
                        .iter()
                        .find(|r| r.request_id == ev.request_id)
                        .map(|r| r.tenant_id.clone())
                        .unwrap_or_default();
                    let met_slo = ttft_ms <= slo.max_ttft_ms && tpot_ms <= slo.max_tpot_ms;
                    outcomes_by_id.insert(
                        ev.request_id.clone(),
                        RequestTraceOutcome {
                            request_id: ev.request_id,
                            tenant_id,
                            prompt_tokens,
                            generated_tokens,
                            prefix_matched_tokens,
                            queue_delay_ms,
                            ttft_ms,
                            tpot_ms,
                            e2e_ms,
                            met_slo,
                        },
                    );
                }
                SequenceStepEvent::Cancelled { .. } | SequenceStepEvent::Failed { .. } => {
                    failed_or_cancelled += 1;
                }
                SequenceStepEvent::Token { .. } => {}
            }
        }
    }

    let total_elapsed_ms = trace_start.elapsed().as_secs_f64() * 1_000.0;
    let total_elapsed_sec = (total_elapsed_ms / 1_000.0).max(1e-9);

    let _ = sched.kv_manager_mut().wait_and_reclaim_all()?;
    let zero_kv_leaks_verified = sched.allocator_stats().allocated_blocks == 0
        && sched.kv_manager().assert_invariants().is_ok();

    let outcomes: Vec<RequestTraceOutcome> = trace
        .iter()
        .filter_map(|r| outcomes_by_id.remove(&r.request_id))
        .collect();

    let completed_requests = outcomes.len();
    let total_prompt_tokens: usize = outcomes.iter().map(|o| o.prompt_tokens).sum();
    let total_output_tokens: usize = outcomes.iter().map(|o| o.generated_tokens.len()).sum();
    let slo_met_requests = outcomes.iter().filter(|o| o.met_slo).count();
    let slo_attainment_pct = if trace.is_empty() {
        100.0
    } else {
        (slo_met_requests as f64) * 100.0 / (trace.len() as f64)
    };

    let qd_samples: Vec<f64> = outcomes.iter().map(|o| o.queue_delay_ms).collect();
    let ttft_samples: Vec<f64> = outcomes.iter().map(|o| o.ttft_ms).collect();
    let tpot_samples: Vec<f64> = outcomes.iter().map(|o| o.tpot_ms).collect();
    let e2e_samples: Vec<f64> = outcomes.iter().map(|o| o.e2e_ms).collect();

    Ok(TraceModeSummary {
        mode,
        total_requests: trace.len(),
        completed_requests,
        failed_or_cancelled_requests: failed_or_cancelled,
        total_prompt_tokens,
        total_output_tokens,
        total_elapsed_ms,
        output_tokens_per_sec: (total_output_tokens as f64) / total_elapsed_sec,
        requests_per_sec: (completed_requests as f64) / total_elapsed_sec,
        slo_thresholds: slo,
        slo_met_requests,
        slo_attainment_pct,
        slo_goodput_req_per_sec: (slo_met_requests as f64) / total_elapsed_sec,
        queue_delay_ms: LatencyStats::from_samples(&qd_samples),
        ttft_ms: LatencyStats::from_samples(&ttft_samples),
        tpot_ms: LatencyStats::from_samples(&tpot_samples),
        e2e_ms: LatencyStats::from_samples(&e2e_samples),
        scheduler_metrics: sched.metrics(),
        zero_kv_leaks_verified,
        outcomes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferrum_core::DType;
    use ferrum_engine::CpuQwen2Engine;
    use ferrum_model::fixture::{tiny_test_qwen2_config, write_synthetic_qwen2_checkpoint};
    use ferrum_model::{WeightLoadDType, load_qwen2_weights};
    use std::fs;
    use std::path::PathBuf;

    fn temp_dir(tag: &str) -> PathBuf {
        let mut p = std::env::temp_dir();
        p.push(format!(
            "ferrum_trace_{tag}_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        p
    }

    #[test]
    fn fixed_trace_produces_exact_greedy_parity_across_sequential_static_and_continuous_modes() {
        let dir = temp_dir("modes_parity");
        let cfg = tiny_test_qwen2_config();
        write_synthetic_qwen2_checkpoint(&dir, &cfg, DType::F32, 6064).expect("fixture");
        let weights = load_qwen2_weights(&dir, &cfg, WeightLoadDType::F32).expect("weights");
        let engine = CpuQwen2Engine::from_weights(&weights).expect("engine");
        let base_ns =
            PrefixNamespace::new("rev", "base", DType::F32, "hash", "default").expect("ns");

        let trace = vec![
            TraceRequest {
                request_id: "r0".to_string(),
                tenant_id: "t0".to_string(),
                arrival_offset_ms: 0,
                prompt_tokens: vec![1, 2, 3, 4, 5, 6, 7],
                max_new_tokens: 6,
                temperature: 0.0,
                seed: 42,
            },
            TraceRequest {
                request_id: "r1".to_string(),
                tenant_id: "t1".to_string(),
                arrival_offset_ms: 0,
                prompt_tokens: vec![8, 9, 10],
                max_new_tokens: 2,
                temperature: 0.0,
                seed: 42,
            },
            TraceRequest {
                request_id: "r2".to_string(),
                tenant_id: "t2".to_string(),
                arrival_offset_ms: 0,
                prompt_tokens: vec![11, 12, 13, 14, 15],
                max_new_tokens: 4,
                temperature: 0.0,
                seed: 42,
            },
            TraceRequest {
                request_id: "r3".to_string(),
                tenant_id: "t3".to_string(),
                arrival_offset_ms: 0,
                prompt_tokens: vec![16, 17, 18, 19],
                max_new_tokens: 3,
                temperature: 0.0,
                seed: 42,
            },
        ];

        let slo = SloThresholds {
            max_ttft_ms: 5_000.0,
            max_tpot_ms: 1_000.0,
        };

        let mut summaries = Vec::new();
        for (mode, max_active, chunk) in [
            (SchedulingMode::Sequential, 1usize, 32usize),
            (SchedulingMode::StaticBatch, 2, 32),
            (SchedulingMode::Continuous, 2, 4),
        ] {
            let mut pool = engine.create_paged_kv_pool(48, 4).expect("pool");
            let summary = run_fixed_trace(
                &engine,
                &mut pool,
                SchedulerConfig {
                    mode,
                    max_queue_depth: 16,
                    max_active_sequences: max_active,
                    max_tokens_per_step: 32,
                    prefill_chunk_size: chunk,
                    ..SchedulerConfig::default()
                },
                48,
                4,
                &base_ns,
                &[999],
                32,
                &trace,
                slo,
            )
            .expect("run trace");
            assert_eq!(summary.completed_requests, 4);
            assert_eq!(summary.failed_or_cancelled_requests, 0);
            assert!(summary.zero_kv_leaks_verified);
            assert_eq!(summary.slo_met_requests, 4);
            summaries.push(summary);
        }

        // Exact token-for-token greedy parity across Sequential, StaticBatch, and Continuous!
        for mode_summary in &summaries[1..] {
            for (got, exp) in mode_summary
                .outcomes
                .iter()
                .zip(summaries[0].outcomes.iter())
            {
                assert_eq!(got.request_id, exp.request_id);
                assert_eq!(
                    got.generated_tokens, exp.generated_tokens,
                    "mode {:?} diverged from Sequential on {}",
                    mode_summary.mode, got.request_id
                );
            }
        }

        let _ = fs::remove_dir_all(&dir);
    }
}
