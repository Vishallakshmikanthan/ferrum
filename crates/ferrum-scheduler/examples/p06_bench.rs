#![forbid(unsafe_code)]
//! Phase P06 Fixed-Trace Scheduling Benchmark (`Sequential` vs `StaticBatch` vs `Continuous`).
//!
//! Replays an identical 16-request heterogeneous trace (mixed short/long prompts, mixed
//! short/long outputs, staggered burst arrivals, distinct tenants to isolate pure
//! scheduling impact) on pinned `Qwen/Qwen2.5-0.5B-Instruct` (`BF16`) across all three
//! modes, verifying exact greedy token parity and zero KV leaks, and reporting TTFT, TPOT,
//! E2E latency, queue delay (`p50`/`p95`/`p99`), throughput, and SLO goodput.

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use ferrum_scheduler::{SloThresholds, TraceModeSummary};
use serde::Serialize;

#[cfg(feature = "cuda")]
use ferrum_core::DType;
#[cfg(feature = "cuda")]
use ferrum_engine::CudaQwen2Engine;
#[cfg(feature = "cuda")]
use ferrum_kv::PrefixNamespace;
#[cfg(feature = "cuda")]
use ferrum_model::{
    ChatMessage, FerrumTokenizer, Qwen2Config, WeightLoadDType, load_qwen2_weights,
};
#[cfg(feature = "cuda")]
use ferrum_scheduler::{SchedulerConfig, SchedulingMode, TraceRequest, run_fixed_trace};

#[derive(Debug, Serialize)]
struct ModeComparisonRow {
    mode: String,
    exact_greedy_parity_vs_sequential: bool,
    summary: TraceModeSummary,
}

#[derive(Debug, Serialize)]
struct P06BenchReport {
    phase: String,
    backend_status: String,
    device_name: Option<String>,
    model_dir: String,
    dtype: String,
    kv_block_size: usize,
    kv_num_blocks: usize,
    slo_thresholds: SloThresholds,
    modes: Vec<ModeComparisonRow>,
    continuous_vs_sequential_throughput_x: Option<f64>,
    continuous_vs_static_throughput_x: Option<f64>,
    continuous_vs_sequential_ttft_p95_reduction_x: Option<f64>,
    continuous_vs_static_ttft_p95_reduction_x: Option<f64>,
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("p06_bench error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    let get_arg = |flag: &str| -> Option<String> {
        args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
    };
    let model_dir = PathBuf::from(
        get_arg("--model").unwrap_or_else(|| "models/qwen2.5-0.5b-instruct".to_string()),
    );
    let dtype_arg = get_arg("--dtype").unwrap_or_else(|| "bf16".to_string());
    let output_path = get_arg("--output").map(PathBuf::from);
    let slo = SloThresholds {
        max_ttft_ms: 500.0,
        max_tpot_ms: 40.0,
    };

    #[cfg(not(feature = "cuda"))]
    let report = {
        P06BenchReport {
            phase: "P06".to_string(),
            backend_status:
                "BLOCKED: compiled without --features cuda; GPU trace benchmark skipped".to_string(),
            device_name: None,
            model_dir: model_dir.display().to_string(),
            dtype: dtype_arg,
            kv_block_size: 16,
            kv_num_blocks: 512,
            slo_thresholds: slo,
            modes: Vec::new(),
            continuous_vs_sequential_throughput_x: None,
            continuous_vs_static_throughput_x: None,
            continuous_vs_sequential_ttft_p95_reduction_x: None,
            continuous_vs_static_ttft_p95_reduction_x: None,
        }
    };

    #[cfg(feature = "cuda")]
    let report = run_gpu_trace_benchmark(&model_dir, &dtype_arg, slo)?;

    let json = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
    if let Some(ref path) = output_path {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| format!("create output dir: {e}"))?;
        }
        fs::write(path, &json).map_err(|e| format!("write {}: {e}", path.display()))?;
    }
    println!("{json}");
    Ok(())
}

#[cfg(feature = "cuda")]
fn run_gpu_trace_benchmark(
    model_dir: &std::path::Path,
    dtype_arg: &str,
    slo: SloThresholds,
) -> Result<P06BenchReport, String> {
    let compute_dtype = match dtype_arg.to_ascii_lowercase().as_str() {
        "bf16" => DType::Bf16,
        "f16" => DType::F16,
        "f32" => DType::F32,
        other => {
            return Err(format!(
                "unsupported --dtype {other:?}; expected bf16, f16, or f32"
            ));
        }
    };
    let kv_block_size = 16usize;
    let kv_num_blocks = 512usize; // 96 MiB BF16 / 192 MiB FP32 pool = 8,192 token slots

    let config = Qwen2Config::from_dir(model_dir).map_err(|e| e.to_string())?;
    let tokenizer = FerrumTokenizer::from_dir(model_dir).map_err(|e| e.to_string())?;
    let load_dtype = if compute_dtype == DType::F32 {
        WeightLoadDType::F32
    } else {
        WeightLoadDType::Native
    };
    let weights = load_qwen2_weights(model_dir, &config, load_dtype).map_err(|e| e.to_string())?;
    let engine =
        CudaQwen2Engine::from_weights(&weights, 0, compute_dtype).map_err(|e| e.to_string())?;
    let device_name = engine.device_name().to_string();

    // Build a deterministic 16-request heterogeneous trace:
    // - Mix of short prompts (~45 tok) and long prompts (~190 tok)
    // - Mix of short outputs (12 tok) and long outputs (48 tok) — stresses StaticBatch HoL!
    // - Distinct tenant per request so prefix cache does not confound scheduling speedup.
    // - Staggered burst arrivals (t = 0, 40, 120, 220 ms).
    let long_sys = concat!(
        "You are FERRUM, a concise GPU systems engineering assistant covering Rust ownership, ",
        "CUDA thread blocks, warps, coalesced global memory, shared memory bank conflicts, ",
        "PagedAttention virtual block tables, copy-on-write reference counts, CUDA event fences, ",
        "iteration-level continuous batching, chunked prefill scheduling, fair multi-tenant queues, ",
        "starvation aging boosts, bounded admission backpressure, and SLO goodput measurement. ",
        "Answer in short direct technical English sentences and avoid speculation."
    );
    let questions = [
        "Define a CUDA warp in one sentence.",
        "What is internal fragmentation in KV caches?",
        "Why does static batching waste GPU slots?",
        "How does chunked prefill reduce decode stalls?",
        "What is an ABA bug in a block allocator?",
        "Why use CUDA events for block reclamation?",
        "What does SLO goodput measure?",
        "Why use tenant round-robin queueing?",
    ];

    let mut trace = Vec::with_capacity(16);
    let burst_times = [0u64, 40, 120, 220];
    for i in 0..16usize {
        let is_long_prompt = i % 3 == 0;
        let is_long_output = i % 4 == 0;
        let q = questions[i % questions.len()];
        let msgs = if is_long_prompt {
            vec![ChatMessage::system(long_sys), ChatMessage::user(q)]
        } else {
            vec![ChatMessage::user(q)]
        };
        let prompt_tokens = tokenizer
            .encode_chat(&msgs, true)
            .map_err(|e| e.to_string())?;
        trace.push(TraceRequest {
            request_id: format!("trace-req-{i:02}"),
            tenant_id: format!("trace-tenant-{i:02}"),
            arrival_offset_ms: burst_times[i / 4],
            prompt_tokens,
            max_new_tokens: if is_long_output { 48 } else { 12 },
            temperature: 0.0,
            seed: 42,
        });
    }

    let base_ns = PrefixNamespace::new(
        "7ae557604adf67be50417f59c2c2f167def9a775",
        "base",
        compute_dtype,
        "qwen2.5-0.5b-p06-trace",
        "default",
    )
    .map_err(|e| e.to_string())?;
    let eos = config.eos_token_ids();
    let max_seq_len = 512usize;

    // Warmup GPU kernels + cuBLAS on 2 small requests before timed comparison.
    {
        let mut warm_pool = engine
            .create_paged_kv_pool(128, kv_block_size)
            .map_err(|e| e.to_string())?;
        let warm_trace = &trace[..2];
        let _ = run_fixed_trace(
            &engine,
            &mut warm_pool,
            SchedulerConfig {
                mode: SchedulingMode::Continuous,
                max_active_sequences: 2,
                max_tokens_per_step: 256,
                prefill_chunk_size: 64,
                ..SchedulerConfig::default()
            },
            128,
            kv_block_size,
            &base_ns,
            &eos,
            max_seq_len,
            warm_trace,
            slo,
        )
        .map_err(|e| e.to_string())?;
    }

    let mode_configs = [
        (
            "sequential",
            SchedulerConfig {
                mode: SchedulingMode::Sequential,
                max_queue_depth: 64,
                max_active_sequences: 1,
                max_tokens_per_step: 512,
                prefill_chunk_size: 512,
                ..SchedulerConfig::default()
            },
        ),
        (
            "static_batch",
            SchedulerConfig {
                mode: SchedulingMode::StaticBatch,
                max_queue_depth: 64,
                max_active_sequences: 8,
                max_tokens_per_step: 512,
                prefill_chunk_size: 512,
                ..SchedulerConfig::default()
            },
        ),
        (
            "continuous",
            SchedulerConfig {
                mode: SchedulingMode::Continuous,
                max_queue_depth: 64,
                max_active_sequences: 8,
                max_tokens_per_step: 256,
                prefill_chunk_size: 64,
                ..SchedulerConfig::default()
            },
        ),
    ];

    let mut modes = Vec::with_capacity(3);
    let mut seq_ref_tokens: Option<Vec<Vec<u32>>> = None;

    for (label, sched_cfg) in mode_configs {
        let mut pool = engine
            .create_paged_kv_pool(kv_num_blocks, kv_block_size)
            .map_err(|e| e.to_string())?;
        let summary = run_fixed_trace(
            &engine,
            &mut pool,
            sched_cfg,
            kv_num_blocks,
            kv_block_size,
            &base_ns,
            &eos,
            max_seq_len,
            &trace,
            slo,
        )
        .map_err(|e| e.to_string())?;

        let cur_tokens: Vec<Vec<u32>> = summary
            .outcomes
            .iter()
            .map(|o| o.generated_tokens.clone())
            .collect();
        let parity = match &seq_ref_tokens {
            None => {
                seq_ref_tokens = Some(cur_tokens);
                true
            }
            Some(ref_toks) => ref_toks == &cur_tokens,
        };
        modes.push(ModeComparisonRow {
            mode: label.to_string(),
            exact_greedy_parity_vs_sequential: parity,
            summary,
        });
    }

    let seq_s = &modes[0].summary;
    let stat_s = &modes[1].summary;
    let cont_s = &modes[2].summary;

    Ok(P06BenchReport {
        phase: "P06".to_string(),
        backend_status: "CUDA_VERIFIED".to_string(),
        device_name: Some(device_name),
        model_dir: model_dir.display().to_string(),
        dtype: compute_dtype.name().to_string(),
        kv_block_size,
        kv_num_blocks,
        slo_thresholds: slo,
        continuous_vs_sequential_throughput_x: Some(
            cont_s.output_tokens_per_sec / seq_s.output_tokens_per_sec.max(1e-9),
        ),
        continuous_vs_static_throughput_x: Some(
            cont_s.output_tokens_per_sec / stat_s.output_tokens_per_sec.max(1e-9),
        ),
        continuous_vs_sequential_ttft_p95_reduction_x: Some(
            seq_s.ttft_ms.p95_ms / cont_s.ttft_ms.p95_ms.max(1e-9),
        ),
        continuous_vs_static_ttft_p95_reduction_x: Some(
            stat_s.ttft_ms.p95_ms / cont_s.ttft_ms.p95_ms.max(1e-9),
        ),
        modes,
    })
}
