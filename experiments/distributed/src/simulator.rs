//! Explicitly labeled discrete-event multi-worker disaggregated inference simulator (P10-T02).
//!
//! HONESTY CONTRACT: Every report emitted by this module carries `SIMULATION_DISCLAIMER`
//! stating clearly that these are synthetic single-host discrete-event simulation results
//! calibrated from P07 single-GPU RTX 5070 assumptions — NEVER real multi-GPU or RDMA
//! hardware measurements.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};

use ferrum_core::DType;
use ferrum_kv::{PrefixBlockKey, PrefixNamespace};
use serde::{Deserialize, Serialize};

use crate::health::{HealthConfig, WorkerRole};
use crate::router::{CacheAwareRouter, IdempotencyLedger, RetryPolicy, RoutingPolicy};

/// Mandatory banner embedded in every P10-T02 simulation report.
pub const SIMULATION_DISCLAIMER: &str = "SYNTHETIC DISCRETE-EVENT SIMULATION ON SINGLE-HOST CPU — NOT REAL MULTI-GPU, NVLINK, OR RDMA HARDWARE MEASUREMENTS";

/// Calibrated single-worker latency assumptions (derived from P07 RTX 5070 BF16 observations)
/// and modeled network parameters used purely as simulation inputs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimulationModelParams {
    /// Human-readable calibration source note.
    pub calibration_source: String,
    /// Fixed per-prefill scheduling/launch overhead (ms).
    pub prefill_base_ms: f64,
    /// Compute time per uncached prompt token (ms/tok) during prefill.
    pub prefill_ms_per_uncached_token: f64,
    /// KV size per token in bytes (`12,288` B = `12 KiB/tok` for Qwen2.5-0.5B BF16).
    pub kv_bytes_per_token: usize,
    /// Fixed KV block size in tokens (`16`).
    pub block_size: usize,
    /// Modeled KV link effective bandwidth in Gbps (e.g., `10.0` TCP or `200.0` modeled link).
    pub modeled_link_gbps: f64,
    /// Modeled fixed network RTT / handshake overhead (ms).
    pub modeled_link_rtt_ms: f64,
    /// Base single-stream decode step latency (ms) (`5.23 ms` from P07-T03 CUDA Graphs B=1).
    pub decode_base_tpot_ms: f64,
    /// Additional decode TPOT penalty per concurrent active decode stream on the same decode worker (ms).
    pub decode_concurrency_slope_ms: f64,
    /// Per-worker KV pool capacity in physical blocks (decode active slots).
    pub kv_blocks_per_worker: usize,
    /// Per-prefill-worker LRU prefix cache capacity in physical blocks (`48` = 3 tenants' 256-tok
    /// prompts per worker so a 6-tenant working set of 96 blocks fits across 3 workers but not 1).
    pub prefill_prefix_cache_blocks: usize,
    /// Max concurrent active requests per prefill worker.
    pub prefill_max_active: usize,
    /// Max concurrent active sequences per decode worker.
    pub decode_max_active: usize,
}

impl SimulationModelParams {
    /// Default parameters calibrated from FERRUM's real P07 RTX 5070 `Qwen2.5-0.5B-Instruct` BF16 baselines.
    pub fn qwen25_05b_p07_calibrated(modeled_link_gbps: f64) -> Self {
        Self {
            calibration_source: "Calibrated from FERRUM P07 RTX 5070 Qwen2.5-0.5B-Instruct BF16 single-GPU measurements (p07_t03_cuda_graphs_bench.json: B=1 5.23 ms -> B=8 7.81 ms; 12 KiB/tok KV). Multi-worker & link numbers are MODELED, not measured multi-GPU hardware.".to_string(),
            prefill_base_ms: 2.5,
            prefill_ms_per_uncached_token: 0.085,
            kv_bytes_per_token: 12 * 1024,
            block_size: 16,
            modeled_link_gbps,
            modeled_link_rtt_ms: if modeled_link_gbps >= 100.0 { 0.15 } else { 1.2 },
            decode_base_tpot_ms: 5.23,
            decode_concurrency_slope_ms: 0.37,
            kv_blocks_per_worker: 256,
            prefill_prefix_cache_blocks: 48,
            prefill_max_active: 4,
            decode_max_active: 8,
        }
    }

    /// Computes modeled KV transfer latency in milliseconds for `prompt_tokens`.
    pub fn modeled_transfer_ms(&self, prompt_tokens: usize) -> f64 {
        let bytes = (prompt_tokens * self.kv_bytes_per_token) as f64;
        let bits = bytes * 8.0;
        let wire_ms = bits / (self.modeled_link_gbps * 1_000_000.0);
        self.modeled_link_rtt_ms + wire_ms
    }
}

/// Fault injection event executed during simulation to verify health & retry recovery.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InjectedFault {
    /// Target worker ID (e.g., `"decode-0"` or `"prefill-1"`).
    pub worker_id: String,
    /// Virtual start time (ms) when the worker begins failing transfers/requests.
    pub start_ms: u64,
    /// Virtual end time (ms) when the worker recovers.
    pub end_ms: u64,
}

/// Complete configuration for one labeled multi-worker simulation run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimulationConfig {
    /// Number of simulated prefill workers (`prefill-0..`).
    pub num_prefill_workers: usize,
    /// Number of simulated decode workers (`decode-0..`).
    pub num_decode_workers: usize,
    /// Routing policy under evaluation.
    pub routing_policy: RoutingPolicy,
    /// Health / circuit breaker settings.
    pub health_config: HealthConfig,
    /// Bounded retry settings.
    pub retry_policy: RetryPolicy,
    /// Calibrated latency and modeled link inputs.
    pub model: SimulationModelParams,
    /// SLO target for simulated TTFT (ms).
    pub slo_max_ttft_ms: f64,
    /// SLO target for simulated TPOT (ms).
    pub slo_max_tpot_ms: f64,
    /// Injected worker outage windows for fault-recovery verification.
    pub faults: Vec<InjectedFault>,
}

/// One deterministic synthetic request in a multi-tenant workload trace.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimRequest {
    /// Unique request label.
    pub request_id: String,
    /// Idempotency key (may deliberately repeat to test idempotent deduplication!).
    pub idempotency_key: String,
    /// Tenant identifier (prefix caches are strictly isolated per tenant).
    pub tenant_id: String,
    /// Arrival timestamp on the virtual clock (ms).
    pub arrival_ms: u64,
    /// Full prompt token IDs (shared tenant system prompt + unique user suffix).
    pub prompt_tokens: Vec<u32>,
    /// Target output token count for decode.
    pub output_tokens: usize,
}

/// Per-worker simulated prefix LRU cache (simplified block-hash model).
#[derive(Debug, Clone)]
struct SimPrefillWorkerState {
    worker_id: String,
    /// Completion times (ms) of currently active prefill tasks on this worker.
    active_finish_times: Vec<f64>,
    /// LRU-ordered cached `(PrefixNamespace, block_hash)` keys resident in this worker's pool.
    cached_blocks: VecDeque<(PrefixNamespace, u64)>,
    cached_set: HashMap<(PrefixNamespace, u64), usize>,
    max_cached_blocks: usize,
    total_requests: u64,
    total_prefix_blocks_hit: u64,
    total_prefix_blocks_eval: u64,
}

impl SimPrefillWorkerState {
    fn new(worker_id: String, max_cached_blocks: usize) -> Self {
        Self {
            worker_id,
            active_finish_times: Vec::new(),
            cached_blocks: VecDeque::new(),
            cached_set: HashMap::new(),
            max_cached_blocks: max_cached_blocks.max(1),
            total_requests: 0,
            total_prefix_blocks_hit: 0,
            total_prefix_blocks_eval: 0,
        }
    }

    fn prune_finished(&mut self, now_ms: f64) {
        self.active_finish_times.retain(|&fin| fin > now_ms);
    }

    fn earliest_slot_ms(&self, now_ms: f64, max_active: usize) -> f64 {
        if self.active_finish_times.len() < max_active {
            now_ms
        } else {
            self.active_finish_times
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min)
                .max(now_ms)
        }
    }

    fn match_and_insert_prefix(
        &mut self,
        ns: &PrefixNamespace,
        block_size: usize,
        prompt_tokens: &[u32],
    ) -> (usize, usize) {
        let full_blocks = prompt_tokens.len().saturating_sub(1) / block_size.max(1);
        let mut matched = 0usize;
        let mut hashes = Vec::with_capacity(full_blocks);

        for blk_idx in 0..full_blocks {
            let end = (blk_idx + 1) * block_size;
            let key = PrefixBlockKey::new(ns.clone(), block_size, &prompt_tokens[..end])
                .expect("valid sim prefix key");
            hashes.push(key.hash_u64());
        }

        for &h in &hashes {
            if self.cached_set.contains_key(&(ns.clone(), h)) {
                matched += 1;
            } else {
                break;
            }
        }

        // Insert missing full blocks with LRU eviction.
        for &h in &hashes {
            let entry = (ns.clone(), h);
            if !self.cached_set.contains_key(&entry) {
                while self.cached_blocks.len() >= self.max_cached_blocks {
                    if let Some(victim) = self.cached_blocks.pop_front() {
                        self.cached_set.remove(&victim);
                    }
                }
                self.cached_blocks.push_back(entry.clone());
                self.cached_set.insert(entry, 1);
            }
        }

        self.total_prefix_blocks_hit += matched as u64;
        self.total_prefix_blocks_eval += full_blocks as u64;
        (matched, full_blocks)
    }
}

#[derive(Debug, Clone)]
struct SimDecodeWorkerState {
    worker_id: String,
    /// `(finish_time_ms, kv_blocks_held)` for active decode streams.
    active_streams: Vec<(f64, usize)>,
    total_requests: u64,
}

impl SimDecodeWorkerState {
    fn new(worker_id: String) -> Self {
        Self {
            worker_id,
            active_streams: Vec::new(),
            total_requests: 0,
        }
    }

    fn prune_finished(&mut self, now_ms: f64) {
        self.active_streams.retain(|&(fin, _)| fin > now_ms);
    }

    fn kv_blocks_used(&self) -> usize {
        self.active_streams.iter().map(|&(_, b)| b).sum()
    }
}

/// Summary metrics for one simulated routing policy / scenario.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PolicySimulationSummary {
    /// Mandatory disclaimer reminding readers this is a simulation, not multi-GPU hardware.
    pub simulation_disclaimer: String,
    /// Human-readable policy name (`RoundRobin`, `LeastLoaded`, `CacheAware`).
    pub policy_name: String,
    /// Modeled KV link bandwidth (Gbps).
    pub modeled_link_gbps: f64,
    /// Total submitted requests in the trace.
    pub total_requests: usize,
    /// Requests that completed successfully (including failover recoveries & idempotent hits).
    pub succeeded_requests: usize,
    /// Requests that failed after exhausting bounded retries.
    pub failed_requests: usize,
    /// Requests served via idempotent deduplication without re-running workers.
    pub idempotent_dedup_hits: u64,
    /// Total failover retry attempts triggered by injected worker faults.
    pub total_retries: u64,
    /// Requests recovered via bounded failover after hitting a faulted worker.
    pub failovers_recovered: u64,
    /// Simulated prefill prefix block hit rate (`0.0..=1.0`).
    pub simulated_prefix_block_hit_rate: f64,
    /// Simulated TTFT median (ms).
    pub simulated_ttft_p50_ms: f64,
    /// Simulated TTFT p95 (ms).
    pub simulated_ttft_p95_ms: f64,
    /// Simulated TPOT median (ms).
    pub simulated_tpot_p50_ms: f64,
    /// Simulated TPOT p95 (ms).
    pub simulated_tpot_p95_ms: f64,
    /// Percentage of non-deduped requests meeting both simulated TTFT & TPOT SLOs (`0.0..=100.0`).
    pub simulated_slo_goodput_pct: f64,
    /// Per-prefill-worker request counts showing load balance.
    pub prefill_worker_request_counts: BTreeMap<String, u64>,
    /// Per-decode-worker request counts showing load balance.
    pub decode_worker_request_counts: BTreeMap<String, u64>,
    /// Total circuit-breaker opens triggered across the cluster.
    pub total_circuit_opens: u64,
}

/// Deterministic trace generator modeling a realistic multi-tenant shared-prefix workload
/// with 6 tenants, distinct 256-token (`16` full blocks at `B=16`) tenant system prompts
/// (`96` blocks aggregate working set > `48`-block per-worker prefix cache, < `144`-block
/// 3-worker aggregate cache), varying user suffixes, staggered arrivals, and 4 deliberate
/// duplicate idempotent retry submissions.
pub fn build_default_multi_tenant_trace(num_unique_requests: usize, seed: u64) -> Vec<SimRequest> {
    let tenants = [
        "tenant-alpha",
        "tenant-beta",
        "tenant-gamma",
        "tenant-delta",
        "tenant-epsilon",
        "tenant-zeta",
    ];
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut next_u64 = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };

    // Each tenant gets a distinct 256-token (16 full blocks at B=16) system prompt.
    let system_prompts: Vec<Vec<u32>> = (0..tenants.len())
        .map(|t| {
            let base = (t as u32 + 1) * 1000;
            (0..256u32).map(|i| base + i).collect()
        })
        .collect();

    let mut trace = Vec::with_capacity(num_unique_requests + 4);
    let mut arrival_ms = 0u64;

    for i in 0..num_unique_requests {
        // Balanced-with-skew traffic across 6 tenants.
        let r = next_u64() % 100;
        let tenant_idx = if r < 24 {
            0
        } else if r < 44 {
            1
        } else if r < 62 {
            2
        } else if r < 76 {
            3
        } else if r < 89 {
            4
        } else {
            5
        };
        let suffix_len = 24 + (next_u64() % 48) as usize;
        let mut prompt = system_prompts[tenant_idx].clone();
        for s in 0..suffix_len {
            prompt.push(50_000 + ((i as u32) * 100) + (s as u32));
        }
        let output_tokens = 24 + (next_u64() % 40) as usize;

        trace.push(SimRequest {
            request_id: format!("sim-req-{i:03}"),
            idempotency_key: format!("idem-{i:03}"),
            tenant_id: tenants[tenant_idx].to_string(),
            arrival_ms,
            prompt_tokens: prompt,
            output_tokens,
        });

        // Inject 4 duplicate client retries (same tenant + same idempotency_key + same prompt)
        // shortly after the original arrival to exercise IdempotencyLedger deduplication!
        if i == 8 || i == 20 || i == 36 || i == 50 {
            let dup = trace.last().expect("just pushed").clone();
            trace.push(SimRequest {
                request_id: format!("sim-req-{i:03}-retry-dup"),
                arrival_ms: arrival_ms + 5,
                ..dup
            });
        }

        arrival_ms += 25 + (next_u64() % 20);
    }

    trace.sort_by_key(|r| r.arrival_ms);
    trace
}

/// Runs one deterministic multi-worker disaggregated simulation over `trace`.
pub fn run_disaggregated_simulation(
    config: &SimulationConfig,
    trace: &[SimRequest],
) -> PolicySimulationSummary {
    let mut router = CacheAwareRouter::new(config.routing_policy, config.health_config);
    let mut prefill_workers = Vec::with_capacity(config.num_prefill_workers);
    let mut decode_workers = Vec::with_capacity(config.num_decode_workers);

    for i in 0..config.num_prefill_workers {
        let id = format!("prefill-{i}");
        router.health_mut().register_worker(
            id.clone(),
            WorkerRole::Prefill,
            config.model.prefill_max_active,
            config.model.kv_blocks_per_worker,
            0,
        );
        let cache_cap = config.model.prefill_prefix_cache_blocks;
        prefill_workers.push(SimPrefillWorkerState::new(id, cache_cap));
    }
    for i in 0..config.num_decode_workers {
        let id = format!("decode-{i}");
        router.health_mut().register_worker(
            id.clone(),
            WorkerRole::Decode,
            config.model.decode_max_active,
            config.model.kv_blocks_per_worker,
            0,
        );
        decode_workers.push(SimDecodeWorkerState::new(id));
    }

    let mut idempotency: IdempotencyLedger<(f64, f64)> = IdempotencyLedger::new(2048, 300_000);
    let mut ttfts: Vec<f64> = Vec::new();
    let mut tpots: Vec<f64> = Vec::new();
    let mut succeeded = 0usize;
    let mut failed = 0usize;
    let mut slo_met = 0usize;
    let mut non_dedup_evaluated = 0usize;
    let mut total_retries = 0u64;
    let mut failovers_recovered = 0u64;

    let bs = config.model.block_size.max(1);

    for req in trace {
        let now_ms = req.arrival_ms;
        let now_f = now_ms as f64;

        // Compute deterministic request fingerprint for idempotency checking.
        let fp = format!(
            "{}:{}:{}",
            req.tenant_id,
            req.prompt_tokens.len(),
            req.output_tokens
        );
        if let Ok(Some(_)) = idempotency.lookup(&req.tenant_id, &req.idempotency_key, &fp, now_ms) {
            succeeded += 1;
            continue;
        }
        non_dedup_evaluated += 1;

        // Refresh all simulated worker states & heartbeats at virtual time `now_ms`.
        for pw in &mut prefill_workers {
            pw.prune_finished(now_f);
            let kv_used =
                (pw.active_finish_times.len() * 12).min(config.model.kv_blocks_per_worker);
            router.health_mut().record_heartbeat(
                &pw.worker_id,
                now_ms,
                pw.active_finish_times.len(),
                kv_used,
            );
        }
        for dw in &mut decode_workers {
            dw.prune_finished(now_f);
            router.health_mut().record_heartbeat(
                &dw.worker_id,
                now_ms,
                dw.active_streams.len(),
                dw.kv_blocks_used(),
            );
        }

        let ns = PrefixNamespace::new(
            "sim-qwen2.5-0.5b-rev",
            "base",
            DType::Bf16,
            "sim-tok-hash",
            req.tenant_id.clone(),
        )
        .expect("valid sim namespace");

        // --- Stage 1: Prefill routing with bounded failover retries ---
        let mut excluded_p = BTreeSet::new();
        let mut prefill_done: Option<(usize, f64, f64)> = None; // (worker_idx, finish_ms, ttft_prefill_ms)
        let mut req_had_retry = false;

        for attempt in 1..=config.retry_policy.max_attempts.max(1) {
            let attempt_now = now_ms
                + if attempt > 1 {
                    config.retry_policy.backoff_ms(attempt - 1)
                } else {
                    0
                };
            let decision = match router.select_prefill_worker(
                &ns,
                bs,
                &req.prompt_tokens,
                &excluded_p,
                attempt_now,
            ) {
                Ok(d) => d,
                Err(_) => break,
            };
            excluded_p.insert(decision.worker_id.clone());

            if is_worker_faulted(&config.faults, &decision.worker_id, attempt_now) {
                router
                    .health_mut()
                    .record_failure(&decision.worker_id, attempt_now);
                total_retries += 1;
                req_had_retry = true;
                continue;
            }

            let pw_idx = prefill_workers
                .iter()
                .position(|w| w.worker_id == decision.worker_id)
                .expect("registered prefill worker");
            let pw = &mut prefill_workers[pw_idx];
            let start_ms = pw.earliest_slot_ms(attempt_now as f64, config.model.prefill_max_active);
            let (matched_blocks, _total_blocks) =
                pw.match_and_insert_prefix(&ns, bs, &req.prompt_tokens);
            let uncached_tokens = req.prompt_tokens.len().saturating_sub(matched_blocks * bs);
            let compute_ms = config.model.prefill_base_ms
                + (uncached_tokens as f64) * config.model.prefill_ms_per_uncached_token;
            let finish_ms = start_ms + compute_ms;
            pw.active_finish_times.push(finish_ms);
            pw.total_requests += 1;

            router
                .health_mut()
                .record_success(&decision.worker_id, compute_ms, finish_ms as u64);
            let _ = router.prefix_index_mut().record_prefill_blocks(
                &decision.worker_id,
                &ns,
                bs,
                &req.prompt_tokens,
            );
            prefill_done = Some((pw_idx, finish_ms, finish_ms - now_f));
            break;
        }

        let Some((_pw_idx, prefill_finish_ms, prefill_wait_plus_compute_ms)) = prefill_done else {
            failed += 1;
            continue;
        };

        // --- Stage 2: Modeled KV transfer + Decode routing with bounded failover retries ---
        let mut excluded_d = BTreeSet::new();
        let mut decode_done: Option<(f64, f64)> = None; // (total_ttft_ms, tpot_ms)
        let kv_xfer_ms = config.model.modeled_transfer_ms(req.prompt_tokens.len());
        let seq_blocks = (req.prompt_tokens.len() + req.output_tokens).div_ceil(bs);

        for attempt in 1..=config.retry_policy.max_attempts.max(1) {
            let backoff_ms = if attempt > 1 {
                config.retry_policy.backoff_ms(attempt - 1) as f64
            } else {
                0.0
            };
            let handoff_ms = (prefill_finish_ms + backoff_ms) as u64;
            for dw in &mut decode_workers {
                dw.prune_finished(handoff_ms as f64);
                router.health_mut().record_heartbeat(
                    &dw.worker_id,
                    handoff_ms,
                    dw.active_streams.len(),
                    dw.kv_blocks_used(),
                );
            }
            let decode_id = match router.select_decode_worker(&excluded_d, handoff_ms) {
                Ok(id) => id,
                Err(_) => break,
            };
            excluded_d.insert(decode_id.clone());

            if is_worker_faulted(&config.faults, &decode_id, handoff_ms) {
                router.health_mut().record_failure(&decode_id, handoff_ms);
                total_retries += 1;
                req_had_retry = true;
                continue;
            }

            let dw_idx = decode_workers
                .iter()
                .position(|w| w.worker_id == decode_id)
                .expect("registered decode worker");
            let dw = &mut decode_workers[dw_idx];
            dw.prune_finished(handoff_ms as f64);

            let concurrent = dw.active_streams.len();
            let tpot_ms = config.model.decode_base_tpot_ms
                + (concurrent as f64) * config.model.decode_concurrency_slope_ms;
            let decode_dur_ms = (req.output_tokens.saturating_sub(1) as f64) * tpot_ms;
            let decode_finish_ms = (handoff_ms as f64) + kv_xfer_ms + decode_dur_ms;
            dw.active_streams.push((decode_finish_ms, seq_blocks));
            dw.total_requests += 1;

            let total_ttft_ms = prefill_wait_plus_compute_ms + backoff_ms + kv_xfer_ms;
            router.health_mut().record_success(
                &decode_id,
                kv_xfer_ms + decode_dur_ms,
                decode_finish_ms as u64,
            );
            decode_done = Some((total_ttft_ms, tpot_ms));
            break;
        }

        if let Some((ttft_ms, tpot_ms)) = decode_done {
            succeeded += 1;
            if req_had_retry {
                failovers_recovered += 1;
            }
            ttfts.push(ttft_ms);
            tpots.push(tpot_ms);
            if ttft_ms <= config.slo_max_ttft_ms && tpot_ms <= config.slo_max_tpot_ms {
                slo_met += 1;
            }
            idempotency.record(
                &req.tenant_id,
                &req.idempotency_key,
                fp,
                (ttft_ms, tpot_ms),
                now_ms,
            );
        } else {
            failed += 1;
        }
    }

    ttfts.sort_by(f64::total_cmp);
    tpots.sort_by(f64::total_cmp);

    let total_hits: u64 = prefill_workers
        .iter()
        .map(|w| w.total_prefix_blocks_hit)
        .sum();
    let total_eval: u64 = prefill_workers
        .iter()
        .map(|w| w.total_prefix_blocks_eval)
        .sum();
    let hit_rate = if total_eval == 0 {
        0.0
    } else {
        (total_hits as f64) / (total_eval as f64)
    };

    let prefill_counts: BTreeMap<String, u64> = prefill_workers
        .iter()
        .map(|w| (w.worker_id.clone(), w.total_requests))
        .collect();
    let decode_counts: BTreeMap<String, u64> = decode_workers
        .iter()
        .map(|w| (w.worker_id.clone(), w.total_requests))
        .collect();
    let total_circuit_opens: u64 = router
        .health()
        .all_workers(WorkerRole::Prefill)
        .into_iter()
        .chain(router.health().all_workers(WorkerRole::Decode))
        .map(|w| w.circuit_opens)
        .sum();

    let policy_name = match config.routing_policy {
        RoutingPolicy::RoundRobin => "RoundRobin".to_string(),
        RoutingPolicy::LeastLoaded => "LeastLoaded".to_string(),
        RoutingPolicy::CacheAware { .. } => "CacheAware".to_string(),
    };

    let slo_pct = if non_dedup_evaluated == 0 {
        0.0
    } else {
        (slo_met as f64 / non_dedup_evaluated as f64) * 100.0
    };

    PolicySimulationSummary {
        simulation_disclaimer: SIMULATION_DISCLAIMER.to_string(),
        policy_name,
        modeled_link_gbps: config.model.modeled_link_gbps,
        total_requests: trace.len(),
        succeeded_requests: succeeded,
        failed_requests: failed,
        idempotent_dedup_hits: idempotency.dedup_hits(),
        total_retries,
        failovers_recovered,
        simulated_prefix_block_hit_rate: round4(hit_rate),
        simulated_ttft_p50_ms: round3(percentile(&ttfts, 0.50)),
        simulated_ttft_p95_ms: round3(percentile(&ttfts, 0.95)),
        simulated_tpot_p50_ms: round3(percentile(&tpots, 0.50)),
        simulated_tpot_p95_ms: round3(percentile(&tpots, 0.95)),
        simulated_slo_goodput_pct: round2(slo_pct),
        prefill_worker_request_counts: prefill_counts,
        decode_worker_request_counts: decode_counts,
        total_circuit_opens,
    }
}

fn is_worker_faulted(faults: &[InjectedFault], worker_id: &str, now_ms: u64) -> bool {
    faults
        .iter()
        .any(|f| f.worker_id == worker_id && now_ms >= f.start_ms && now_ms < f.end_ms)
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

fn round4(v: f64) -> f64 {
    (v * 10000.0).round() / 10000.0
}
