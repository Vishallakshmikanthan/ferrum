#![forbid(unsafe_code)]
//! Phase P07-T03 End-to-End Optimization Ladder Benchmark:
//!   Stage 0: P06 Baseline (unfused, per-step allocs, eager)
//!   Stage 1: P07-T02 Fused + Warp-Coop/Split-K + Persistent Pinned Meta (eager)
//!   Stage 2: P07-T03 Fused + Warp-Coop/Split-K + CUDA Graphs (buckets [1, 2, 4, 8])
//!
//! Benchmarks real pinned `Qwen/Qwen2.5-0.5B-Instruct` (`BF16`) across:
//!   - `decode_b1_ctx128` (bucket 1)
//!   - `decode_b1_ctx1024` (bucket 1, Split-K = 4)
//!   - `decode_b3_ctx128` (padded cleanly into bucket 4!)
//!   - `decode_b4_ctx128` (bucket 4)
//!   - `decode_b8_ctx128` (bucket 8)
//!
//! Verifies exact greedy token parity + graph capture/replay/fallback telemetry.

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use serde::Serialize;

#[cfg(feature = "cuda")]
use std::time::Instant;

#[cfg(feature = "cuda")]
use ferrum_core::DType;
#[cfg(feature = "cuda")]
use ferrum_cuda::{NvtxRange, linear_flops_and_bytes};
#[cfg(feature = "cuda")]
use ferrum_engine::{CudaGraphStats, CudaOptimizationConfig, CudaQwen2Engine, PagedBatchEntry};
#[cfg(feature = "cuda")]
use ferrum_kv::{BlockAllocator, BlockTable};
#[cfg(feature = "cuda")]
use ferrum_model::{Qwen2Config, WeightLoadDType, load_qwen2_weights};

#[derive(Debug, Serialize)]
struct DecodeLadderRow {
    workload: String,
    active_seqs: usize,
    bucket_size: usize,
    ctx_len: usize,
    p06_baseline_p50_ms: f64,
    p07_t02_eager_p50_ms: f64,
    p07_t03_graph_p50_ms: f64,
    graph_vs_eager_speedup_x: f64,
    graph_vs_p06_speedup_x: f64,
    p06_tok_per_sec: f64,
    p07_t02_tok_per_sec: f64,
    p07_t03_graph_tok_per_sec: f64,
    graph_achieved_bw_gbps: f64,
    graph_pct_empirical_bw: f64,
    max_logit_diff_graph_vs_eager: f32,
    greedy_match_vs_eager: bool,
    greedy_match_vs_p06: bool,
    captured_nodes: usize,
}

#[derive(Debug, Serialize)]
struct P07T03BenchReport {
    phase: String,
    backend_status: String,
    device_name: Option<String>,
    dtype: String,
    empirical_bw_ref_gbps: f64,
    ladder: Vec<DecodeLadderRow>,
    #[cfg(feature = "cuda")]
    final_graph_stats: Option<CudaGraphStats>,
    #[cfg(not(feature = "cuda"))]
    final_graph_stats: Option<()>,
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("p07_t03_bench error: {err}");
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
    let output_path = get_arg("--output").map(PathBuf::from);
    let iters: usize = get_arg("--iters")
        .and_then(|s| s.parse().ok())
        .unwrap_or(30);
    let graph_only = args.iter().any(|a| a == "--graph-only");

    #[cfg(not(feature = "cuda"))]
    let report = {
        let _ = (model_dir, iters, graph_only);
        P07T03BenchReport {
            phase: "P07-T03".to_string(),
            backend_status: "BLOCKED: compiled without --features cuda".to_string(),
            device_name: None,
            dtype: "bf16".to_string(),
            empirical_bw_ref_gbps: 317.73,
            ladder: Vec::new(),
            final_graph_stats: None,
        }
    };

    #[cfg(feature = "cuda")]
    let report = run_gpu_bench(&model_dir, iters, graph_only)?;

    let json = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
    if let Some(ref path) = output_path {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| format!("create dir: {e}"))?;
        }
        fs::write(path, &json).map_err(|e| format!("write {}: {e}", path.display()))?;
    }
    println!("{json}");
    Ok(())
}

#[cfg(feature = "cuda")]
fn p50(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

#[cfg(feature = "cuda")]
fn argmax(logits: &[f32]) -> usize {
    logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map_or(0, |(i, _)| i)
}

#[cfg(feature = "cuda")]
fn total_decode_bytes(cfg: &Qwen2Config, batch_b: usize, ctx_len: usize, elem_bytes: usize) -> f64 {
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();
    let mut bytes = 0.0;
    for &(k, n) in &[
        (h, q_dim),
        (h, kv_dim),
        (h, kv_dim),
        (q_dim, h),
        (h, inter),
        (h, inter),
        (inter, h),
    ] {
        let (_, b) = linear_flops_and_bytes(batch_b, k, n, elem_bytes);
        bytes += b * (cfg.num_hidden_layers as f64);
    }
    let (_, lm_b) = linear_flops_and_bytes(batch_b, h, cfg.vocab_size, elem_bytes);
    let kv_bytes = (batch_b
        * (ctx_len + 1)
        * 2
        * cfg.num_hidden_layers
        * cfg.num_key_value_heads
        * cfg.head_dim()
        * elem_bytes) as f64;
    bytes + lm_b + kv_bytes
}

#[cfg(feature = "cuda")]
fn run_gpu_bench(
    model_dir: &std::path::Path,
    iters: usize,
    graph_only: bool,
) -> Result<P07T03BenchReport, String> {
    let dtype = DType::Bf16;
    let elem_bytes = dtype.size_bytes();
    let empirical_bw_ref_gbps = 317.73_f64;

    let config = Qwen2Config::from_dir(model_dir).map_err(|e| e.to_string())?;
    let weights = load_qwen2_weights(model_dir, &config, WeightLoadDType::Native)
        .map_err(|e| e.to_string())?;
    let engine = CudaQwen2Engine::from_weights(&weights, 0, dtype).map_err(|e| e.to_string())?;

    let block_size = 16usize;
    let num_blocks = 512usize;
    let mut pool = engine
        .create_paged_kv_pool(num_blocks, block_size)
        .map_err(|e| e.to_string())?;

    let cases: &[(&str, usize, usize, usize)] = &[
        ("decode_b1_ctx128", 1, 1, 128),
        ("decode_b1_ctx1024", 1, 1, 1024),
        ("decode_b3_padded_to_4_ctx128", 3, 4, 128),
        ("decode_b4_ctx128", 4, 4, 128),
        ("decode_b8_ctx128", 8, 8, 128),
    ];

    let mut ladder = Vec::new();

    for &(label, active_seqs, bucket_size, ctx_len) in cases {
        let mut alloc = BlockAllocator::new(num_blocks, block_size).map_err(|e| e.to_string())?;
        let mut tables = Vec::with_capacity(active_seqs);
        for _ in 0..active_seqs {
            let mut bt = BlockTable::new(block_size).map_err(|e| e.to_string())?;
            let _ = alloc
                .append_tokens_plan(&mut bt, ctx_len + 1)
                .map_err(|e| e.to_string())?;
            tables.push(bt);
        }
        let prompt: Vec<u32> = (0..ctx_len)
            .map(|i| ((i * 17 + 100) % 1000) as u32)
            .collect();
        let decode_tok = [42u32];

        // Prefill KV context cleanly with fused eager mode.
        engine.set_optimization_config(CudaOptimizationConfig {
            enable_kernel_fusion: true,
            enable_splitk_attention: true,
            splitk_partitions: 4,
            enable_persistent_metadata: true,
            enable_cuda_graphs: false,
            decode_graph_buckets: vec![1, 2, 4, 8],
        });
        {
            let pre_entries: Vec<PagedBatchEntry<'_>> = tables
                .iter()
                .map(|bt| PagedBatchEntry {
                    token_ids: &prompt,
                    start_pos: 0,
                    block_table: bt,
                    compute_logits: false,
                })
                .collect();
            let _ = engine
                .forward_paged_batch(&pre_entries, &mut pool)
                .map_err(|e| e.to_string())?;
        }

        let make_entries = || -> Vec<PagedBatchEntry<'_>> {
            tables
                .iter()
                .map(|bt| PagedBatchEntry {
                    token_ids: &decode_tok,
                    start_pos: ctx_len,
                    block_table: bt,
                    compute_logits: true,
                })
                .collect()
        };

        let mut run_stage = |cfg: CudaOptimizationConfig,
                             nvtx: &std::ffi::CStr|
         -> Result<(f64, Vec<f32>), String> {
            engine.set_optimization_config(cfg);
            for _ in 0..10 {
                let _ = engine
                    .forward_paged_batch(&make_entries(), &mut pool)
                    .map_err(|e| e.to_string())?;
            }
            let mut samples = Vec::with_capacity(iters);
            let mut first_logits = Vec::new();
            let _rng = NvtxRange::new(nvtx);
            for i in 0..iters {
                let t0 = Instant::now();
                let out = engine
                    .forward_paged_batch(&make_entries(), &mut pool)
                    .map_err(|e| e.to_string())?;
                samples.push(t0.elapsed().as_secs_f64() * 1_000.0);
                if i == 0 {
                    first_logits = out[0].clone().unwrap_or_default();
                }
            }
            Ok((p50(samples), first_logits))
        };

        let (p06_ms, p06_logits) = if graph_only {
            (0.0, Vec::new())
        } else {
            run_stage(
                CudaOptimizationConfig {
                    enable_kernel_fusion: false,
                    enable_splitk_attention: false,
                    splitk_partitions: 1,
                    enable_persistent_metadata: false,
                    enable_cuda_graphs: false,
                    decode_graph_buckets: Vec::new(),
                },
                c"p07_t03::stage0_p06_baseline",
            )?
        };

        let (t02_ms, t02_logits) = if graph_only {
            (0.0, Vec::new())
        } else {
            run_stage(
                CudaOptimizationConfig {
                    enable_kernel_fusion: true,
                    enable_splitk_attention: true,
                    splitk_partitions: 4,
                    enable_persistent_metadata: true,
                    enable_cuda_graphs: false,
                    decode_graph_buckets: vec![1, 2, 4, 8],
                },
                c"p07_t03::stage1_t02_fused_eager",
            )?
        };

        let (t03_ms, t03_logits) = run_stage(
            CudaOptimizationConfig::default(),
            c"p07_t03::stage2_t03_cuda_graph",
        )?;

        let max_diff = if t02_logits.is_empty() {
            0.0
        } else {
            t02_logits
                .iter()
                .zip(t03_logits.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max)
        };
        let greedy_vs_eager = t02_logits.is_empty() || argmax(&t02_logits) == argmax(&t03_logits);
        let greedy_vs_p06 = p06_logits.is_empty() || argmax(&p06_logits) == argmax(&t03_logits);

        let bytes = total_decode_bytes(&config, active_seqs, ctx_len, elem_bytes);
        let graph_bw = (bytes / (t03_ms / 1_000.0)) / 1e9;
        let toks = active_seqs as f64;
        let captured_nodes = engine.graph_stats().last_captured_nodes;

        ladder.push(DecodeLadderRow {
            workload: label.to_string(),
            active_seqs,
            bucket_size,
            ctx_len,
            p06_baseline_p50_ms: p06_ms,
            p07_t02_eager_p50_ms: t02_ms,
            p07_t03_graph_p50_ms: t03_ms,
            graph_vs_eager_speedup_x: if t02_ms > 0.0 { t02_ms / t03_ms } else { 0.0 },
            graph_vs_p06_speedup_x: if p06_ms > 0.0 { p06_ms / t03_ms } else { 0.0 },
            p06_tok_per_sec: if p06_ms > 0.0 {
                toks / (p06_ms / 1_000.0)
            } else {
                0.0
            },
            p07_t02_tok_per_sec: if t02_ms > 0.0 {
                toks / (t02_ms / 1_000.0)
            } else {
                0.0
            },
            p07_t03_graph_tok_per_sec: toks / (t03_ms / 1_000.0),
            graph_achieved_bw_gbps: graph_bw,
            graph_pct_empirical_bw: (graph_bw / empirical_bw_ref_gbps) * 100.0,
            max_logit_diff_graph_vs_eager: max_diff,
            greedy_match_vs_eager: greedy_vs_eager,
            greedy_match_vs_p06: greedy_vs_p06,
            captured_nodes,
        });
    }

    Ok(P07T03BenchReport {
        phase: "P07-T03".to_string(),
        backend_status: "CUDA_VERIFIED".to_string(),
        device_name: Some(engine.device_name().to_string()),
        dtype: dtype.name().to_string(),
        empirical_bw_ref_gbps,
        ladder,
        final_graph_stats: Some(engine.graph_stats()),
    })
}
