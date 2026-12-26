#![forbid(unsafe_code)]
//! Phase P07-T02 Optimization Microbenchmark & A/B Ablation Suite:
//!   1. Fused residual+RMSNorm vs unfused `add_inplace + rms_norm` (30 CUDA-event iters)
//!   2. Warp-cooperative v2 & Split-K (4, 8) paged GQA attention vs P06 baseline (`T = 64..2048`)
//!   3. Custom 64x64x16 Tiled GEMM vs `cuBLAS GemmEx` vs `cuBLASLt` (+ epilogue bias) via `AutotuneCache`
//!   4. End-to-end `Qwen2.5-0.5B-Instruct` (`BF16`) baseline vs P07-T02 fused+Split-K ablation

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use serde::Serialize;

#[cfg(feature = "cuda")]
use std::sync::Arc;
#[cfg(feature = "cuda")]
use std::time::Instant;

#[cfg(feature = "cuda")]
use ferrum_core::DType;
#[cfg(feature = "cuda")]
use ferrum_cuda::{
    AutotuneCache, AutotuneEntry, CuBlasLtHandle, DEFAULT_CUBLASLT_WORKSPACE_BYTES, DeviceBuffer,
    GpuFloatBuffer, GpuTimer, RaggedPagedKvMeta,
};
#[cfg(feature = "cuda")]
use ferrum_engine::{CudaOptimizationConfig, CudaQwen2Engine, PagedBatchEntry};
#[cfg(feature = "cuda")]
use ferrum_kv::{BlockAllocator, BlockTable};
#[cfg(feature = "cuda")]
use ferrum_model::{Qwen2Config, WeightLoadDType, load_qwen2_weights};

#[derive(Debug, Serialize)]
struct FusionBenchRow {
    label: String,
    rows: usize,
    hidden: usize,
    unfused_dev_ms: f64,
    fused_dev_ms: f64,
    dev_speedup_x: f64,
    unfused_wall_ms: f64,
    fused_wall_ms: f64,
    wall_speedup_x: f64,
}

#[derive(Debug, Serialize)]
struct PagedAttnCompareRow {
    batch_b: usize,
    ctx_len: usize,
    baseline_dev_ms: f64,
    v2_dev_ms: f64,
    splitk4_dev_ms: f64,
    splitk8_dev_ms: f64,
    best_dev_ms: f64,
    best_label: String,
    speedup_vs_baseline_x: f64,
    best_achieved_bw_gbps: f64,
    max_abs_diff_vs_baseline: f32,
}

#[derive(Debug, Serialize)]
struct E2eAblationRow {
    workload: String,
    baseline_p50_ms: f64,
    fused_p50_ms: f64,
    speedup_x: f64,
    baseline_tok_per_sec: f64,
    fused_tok_per_sec: f64,
    max_logit_diff: f32,
    greedy_token_match: bool,
}

#[derive(Debug, Serialize)]
struct P07T02BenchReport {
    phase: String,
    backend_status: String,
    device_name: Option<String>,
    dtype: String,
    fusion_add_rmsnorm: Vec<FusionBenchRow>,
    paged_attention_compare: Vec<PagedAttnCompareRow>,
    #[cfg(feature = "cuda")]
    gemm_autotune: Vec<AutotuneEntry>,
    #[cfg(not(feature = "cuda"))]
    gemm_autotune: Vec<()>,
    e2e_ablation: Vec<E2eAblationRow>,
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("p07_t02_bench error: {err}");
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
    let cache_path = get_arg("--autotune-cache").map(PathBuf::from);

    #[cfg(not(feature = "cuda"))]
    let report = {
        let _ = (model_dir, cache_path);
        P07T02BenchReport {
            phase: "P07-T02".to_string(),
            backend_status: "BLOCKED: compiled without --features cuda".to_string(),
            device_name: None,
            dtype: "bf16".to_string(),
            fusion_add_rmsnorm: Vec::new(),
            paged_attention_compare: Vec::new(),
            gemm_autotune: Vec::new(),
            e2e_ablation: Vec::new(),
        }
    };

    #[cfg(feature = "cuda")]
    let report = run_gpu_bench(&model_dir, cache_path.as_deref())?;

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
fn run_gpu_bench(
    model_dir: &std::path::Path,
    cache_path: Option<&std::path::Path>,
) -> Result<P07T02BenchReport, String> {
    let dtype = DType::Bf16;
    let elem_bytes = dtype.size_bytes();
    let config = Qwen2Config::from_dir(model_dir).map_err(|e| e.to_string())?;
    let weights = load_qwen2_weights(model_dir, &config, WeightLoadDType::Native)
        .map_err(|e| e.to_string())?;
    let engine = CudaQwen2Engine::from_weights(&weights, 0, dtype).map_err(|e| e.to_string())?;

    let ctx = engine.cuda_context();
    let stream = engine.cuda_stream();
    let kernels = engine.cuda_kernels();
    let cublas = engine.cublas_handle();
    let cublaslt = CuBlasLtHandle::new(Arc::clone(ctx), DEFAULT_CUBLASLT_WORKSPACE_BYTES, stream)
        .map_err(|e| e.to_string())?;
    let timer = GpuTimer::new(ctx).map_err(|e| e.to_string())?;

    // 1. Fused residual + RMSNorm vs unfused (30 CUDA-event iters).
    let mut fusion_add_rmsnorm = Vec::new();
    for &rows in &[1usize, 8, 128] {
        let hidden = config.hidden_size;
        let mut h = GpuFloatBuffer::alloc_zeros(Arc::clone(ctx), dtype, rows * hidden, stream)
            .map_err(|e| e.to_string())?;
        let res = GpuFloatBuffer::alloc_zeros(Arc::clone(ctx), dtype, rows * hidden, stream)
            .map_err(|e| e.to_string())?;
        let w = GpuFloatBuffer::alloc_zeros(Arc::clone(ctx), dtype, hidden, stream)
            .map_err(|e| e.to_string())?;
        let mut out = GpuFloatBuffer::alloc_zeros(Arc::clone(ctx), dtype, rows * hidden, stream)
            .map_err(|e| e.to_string())?;

        for _ in 0..10 {
            kernels
                .add_inplace(&mut h, &res, stream)
                .map_err(|e| e.to_string())?;
            kernels
                .rms_norm(&h, &w, &mut out, rows, hidden, 1e-6, stream)
                .map_err(|e| e.to_string())?;
            kernels
                .fused_add_rms_norm(&mut h, &res, &w, &mut out, rows, hidden, 1e-6, stream)
                .map_err(|e| e.to_string())?;
        }
        stream.synchronize().map_err(|e| e.to_string())?;

        let (mut u_dev, mut u_wall, mut f_dev, mut f_wall) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for _ in 0..30 {
            let r1 = timer
                .measure(stream, |s| {
                    kernels.add_inplace(&mut h, &res, s)?;
                    kernels.rms_norm(&h, &w, &mut out, rows, hidden, 1e-6, s)
                })
                .map_err(|e| e.to_string())?;
            u_dev.push(r1.device_elapsed_ms as f64);
            u_wall.push(r1.wall_elapsed_ms);

            let r2 = timer
                .measure(stream, |s| {
                    kernels.fused_add_rms_norm(&mut h, &res, &w, &mut out, rows, hidden, 1e-6, s)
                })
                .map_err(|e| e.to_string())?;
            f_dev.push(r2.device_elapsed_ms as f64);
            f_wall.push(r2.wall_elapsed_ms);
        }
        let ud = p50(u_dev);
        let fd = p50(f_dev);
        let uw = p50(u_wall);
        let fw = p50(f_wall);
        fusion_add_rmsnorm.push(FusionBenchRow {
            label: format!("add_rmsnorm_rows{rows}_h{hidden}"),
            rows,
            hidden,
            unfused_dev_ms: ud,
            fused_dev_ms: fd,
            dev_speedup_x: ud / fd.max(1e-9),
            unfused_wall_ms: uw,
            fused_wall_ms: fw,
            wall_speedup_x: uw / fw.max(1e-9),
        });
    }

    // 2. Paged GQA Attention: P06 baseline vs warp-coop v2 vs Split-K (4 & 8).
    let mut paged_attention_compare = Vec::new();
    let h_q = config.num_attention_heads;
    let h_kv = config.num_key_value_heads;
    let head_dim = config.head_dim();
    let block_size = 16usize;
    let pool_blocks = 1280usize;
    let pool_elems = pool_blocks * h_kv * block_size * head_dim;
    let init_k: Vec<f32> = (0..pool_elems)
        .map(|i| ((i as f32) * 0.0013).sin() * 0.25)
        .collect();
    let init_v: Vec<f32> = (0..pool_elems)
        .map(|i| ((i as f32) * 0.0017).cos() * 0.25)
        .collect();
    let k_pool = GpuFloatBuffer::from_f32_slice(Arc::clone(ctx), dtype, &init_k, stream)
        .map_err(|e| e.to_string())?;
    let v_pool = GpuFloatBuffer::from_f32_slice(Arc::clone(ctx), dtype, &init_v, stream)
        .map_err(|e| e.to_string())?;

    for &(batch_b, ctx_len) in &[
        (1usize, 64usize),
        (1, 256),
        (1, 1024),
        (1, 2048),
        (8, 256),
        (8, 1024),
    ] {
        let bps = ctx_len.div_ceil(block_size);
        let q_h: Vec<f32> = (0..h_q * batch_b * head_dim)
            .map(|i| ((i as f32) * 0.019).sin() * 0.3)
            .collect();
        let q_buf = GpuFloatBuffer::from_f32_slice(Arc::clone(ctx), dtype, &q_h, stream)
            .map_err(|e| e.to_string())?;
        let mut out_base =
            GpuFloatBuffer::alloc_zeros(Arc::clone(ctx), dtype, batch_b * h_q * head_dim, stream)
                .map_err(|e| e.to_string())?;
        let mut out_v2 =
            GpuFloatBuffer::alloc_zeros(Arc::clone(ctx), dtype, batch_b * h_q * head_dim, stream)
                .map_err(|e| e.to_string())?;
        let mut out_sk =
            GpuFloatBuffer::alloc_zeros(Arc::clone(ctx), dtype, batch_b * h_q * head_dim, stream)
                .map_err(|e| e.to_string())?;

        let max_splits = 8usize;
        let p_slots = batch_b * h_q * max_splits;
        let mut pm = DeviceBuffer::<f32>::alloc_zeros(Arc::clone(ctx), p_slots, stream)
            .map_err(|e| e.to_string())?;
        let mut pl = DeviceBuffer::<f32>::alloc_zeros(Arc::clone(ctx), p_slots, stream)
            .map_err(|e| e.to_string())?;
        let mut pacc =
            DeviceBuffer::<f32>::alloc_zeros(Arc::clone(ctx), p_slots * head_dim, stream)
                .map_err(|e| e.to_string())?;

        let seq_ids: Vec<u32> = (0..batch_b as u32).collect();
        let positions: Vec<u32> = vec![(ctx_len - 1) as u32; batch_b];
        let mut flat_bt = Vec::with_capacity(batch_b * bps);
        let mut bt_off = Vec::with_capacity(batch_b);
        let mut bt_len = Vec::with_capacity(batch_b);
        for s in 0..batch_b {
            bt_off.push((s * bps) as u32);
            bt_len.push(bps as u32);
            for b in 0..bps {
                flat_bt.push((((s * bps + b) * 7 + 3) % pool_blocks) as u32);
            }
        }
        let d_seq = DeviceBuffer::from_host_slice(Arc::clone(ctx), &seq_ids, stream)
            .map_err(|e| e.to_string())?;
        let d_pos = DeviceBuffer::from_host_slice(Arc::clone(ctx), &positions, stream)
            .map_err(|e| e.to_string())?;
        let d_bt = DeviceBuffer::from_host_slice(Arc::clone(ctx), &flat_bt, stream)
            .map_err(|e| e.to_string())?;
        let d_off = DeviceBuffer::from_host_slice(Arc::clone(ctx), &bt_off, stream)
            .map_err(|e| e.to_string())?;
        let d_len = DeviceBuffer::from_host_slice(Arc::clone(ctx), &bt_len, stream)
            .map_err(|e| e.to_string())?;
        let meta = RaggedPagedKvMeta {
            token_seq_ids: &d_seq,
            token_positions: &d_pos,
            flat_block_tables: &d_bt,
            bt_offsets: &d_off,
            bt_lens: &d_len,
        };

        // Warmup + correctness check
        for _ in 0..10 {
            kernels
                .paged_gqa_attention_ragged(
                    &q_buf,
                    &k_pool,
                    &v_pool,
                    meta,
                    &mut out_base,
                    h_q,
                    h_kv,
                    batch_b,
                    head_dim,
                    block_size,
                    pool_blocks,
                    stream,
                )
                .map_err(|e| e.to_string())?;
            kernels
                .paged_gqa_attention_ragged_v2(
                    &q_buf,
                    &k_pool,
                    &v_pool,
                    meta,
                    &mut out_v2,
                    h_q,
                    h_kv,
                    batch_b,
                    head_dim,
                    block_size,
                    pool_blocks,
                    stream,
                )
                .map_err(|e| e.to_string())?;
            kernels
                .paged_gqa_attention_ragged_splitk(
                    &q_buf,
                    &k_pool,
                    &v_pool,
                    meta,
                    &mut pm,
                    &mut pl,
                    &mut pacc,
                    &mut out_sk,
                    h_q,
                    h_kv,
                    batch_b,
                    head_dim,
                    block_size,
                    pool_blocks,
                    8,
                    stream,
                )
                .map_err(|e| e.to_string())?;
        }
        let h_base = out_base
            .copy_to_host_f32(stream)
            .map_err(|e| e.to_string())?;
        let h_sk = out_sk.copy_to_host_f32(stream).map_err(|e| e.to_string())?;
        let max_diff = h_base
            .iter()
            .zip(h_sk.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);

        let (mut m_base, mut m_v2, mut m_sk4, mut m_sk8) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for _ in 0..30 {
            m_base.push(
                timer
                    .measure(stream, |s| {
                        kernels.paged_gqa_attention_ragged(
                            &q_buf,
                            &k_pool,
                            &v_pool,
                            meta,
                            &mut out_base,
                            h_q,
                            h_kv,
                            batch_b,
                            head_dim,
                            block_size,
                            pool_blocks,
                            s,
                        )
                    })
                    .map_err(|e| e.to_string())?
                    .device_elapsed_ms as f64,
            );
            m_v2.push(
                timer
                    .measure(stream, |s| {
                        kernels.paged_gqa_attention_ragged_v2(
                            &q_buf,
                            &k_pool,
                            &v_pool,
                            meta,
                            &mut out_v2,
                            h_q,
                            h_kv,
                            batch_b,
                            head_dim,
                            block_size,
                            pool_blocks,
                            s,
                        )
                    })
                    .map_err(|e| e.to_string())?
                    .device_elapsed_ms as f64,
            );
            m_sk4.push(
                timer
                    .measure(stream, |s| {
                        kernels.paged_gqa_attention_ragged_splitk(
                            &q_buf,
                            &k_pool,
                            &v_pool,
                            meta,
                            &mut pm,
                            &mut pl,
                            &mut pacc,
                            &mut out_sk,
                            h_q,
                            h_kv,
                            batch_b,
                            head_dim,
                            block_size,
                            pool_blocks,
                            4,
                            s,
                        )
                    })
                    .map_err(|e| e.to_string())?
                    .device_elapsed_ms as f64,
            );
            m_sk8.push(
                timer
                    .measure(stream, |s| {
                        kernels.paged_gqa_attention_ragged_splitk(
                            &q_buf,
                            &k_pool,
                            &v_pool,
                            meta,
                            &mut pm,
                            &mut pl,
                            &mut pacc,
                            &mut out_sk,
                            h_q,
                            h_kv,
                            batch_b,
                            head_dim,
                            block_size,
                            pool_blocks,
                            8,
                            s,
                        )
                    })
                    .map_err(|e| e.to_string())?
                    .device_elapsed_ms as f64,
            );
        }
        let (b_ms, v2_ms, sk4_ms, sk8_ms) = (p50(m_base), p50(m_v2), p50(m_sk4), p50(m_sk8));
        let (best_label, best_ms) = [("v2", v2_ms), ("splitk4", sk4_ms), ("splitk8", sk8_ms)]
            .into_iter()
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        let bytes = ((batch_b * 2 * h_kv * ctx_len * head_dim + batch_b * 2 * h_q * head_dim)
            * elem_bytes) as f64;
        paged_attention_compare.push(PagedAttnCompareRow {
            batch_b,
            ctx_len,
            baseline_dev_ms: b_ms,
            v2_dev_ms: v2_ms,
            splitk4_dev_ms: sk4_ms,
            splitk8_dev_ms: sk8_ms,
            best_dev_ms: best_ms,
            best_label: best_label.to_string(),
            speedup_vs_baseline_x: b_ms / best_ms.max(1e-9),
            best_achieved_bw_gbps: (bytes / (best_ms / 1_000.0)) / 1e9,
            max_abs_diff_vs_baseline: max_diff,
        });
    }
    drop(k_pool);
    drop(v_pool);

    // 3. GEMM Autotuning Sweep: Custom Tiled GEMM vs cuBLAS GemmEx vs cuBLASLt (+ bias epilogue).
    let mut cache = AutotuneCache::new();
    let mut gemm_autotune = Vec::new();
    let shapes: &[(usize, usize, usize, bool)] = &[
        (1, 896, 896, true),     // Q_proj decode B=1 (with bias epilogue!)
        (8, 896, 896, true),     // Q_proj decode B=8 (with bias epilogue!)
        (1, 896, 4864, false),   // MLP gate_proj decode B=1
        (8, 896, 4864, false),   // MLP gate_proj decode B=8
        (128, 896, 4864, false), // MLP gate_proj prefill T=128
        (128, 4864, 896, false), // MLP down_proj prefill T=128
        (1, 896, 151936, false), // LM head decode B=1
    ];
    for &(m, k, n, has_bias) in shapes {
        let x_h: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32) * 0.007).sin() * 0.1)
            .collect();
        let w_h: Vec<f32> = (0..n * k)
            .map(|i| ((i as f32) * 0.011).cos() * 0.1)
            .collect();
        let d_x = GpuFloatBuffer::from_f32_slice(Arc::clone(ctx), dtype, &x_h, stream)
            .map_err(|e| e.to_string())?;
        let d_w = GpuFloatBuffer::from_f32_slice(Arc::clone(ctx), dtype, &w_h, stream)
            .map_err(|e| e.to_string())?;
        let d_b = if has_bias {
            let b_h: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.03).sin() * 0.05).collect();
            Some(
                GpuFloatBuffer::from_f32_slice(Arc::clone(ctx), dtype, &b_h, stream)
                    .map_err(|e| e.to_string())?,
            )
        } else {
            None
        };
        let mut d_y = GpuFloatBuffer::alloc_zeros(Arc::clone(ctx), dtype, m * n, stream)
            .map_err(|e| e.to_string())?;

        let entry = cache
            .benchmark_and_select(
                cublas,
                &cublaslt,
                kernels,
                &d_x,
                &d_w,
                d_b.as_ref(),
                &mut d_y,
                m,
                k,
                n,
                6,
                5,
                30,
                stream,
            )
            .map_err(|e| e.to_string())?;
        gemm_autotune.push(entry);
    }
    if let Some(cp) = cache_path {
        cache.save_to_file(cp).map_err(|e| e.to_string())?;
    }

    // 4. End-to-End Qwen2.5-0.5B-Instruct (BF16) Ablation: P06 Unfused Baseline vs P07-T02 Fused+Split-K.
    let mut e2e_ablation = Vec::new();
    let num_blocks = 512usize;
    let mut pool = engine
        .create_paged_kv_pool(num_blocks, block_size)
        .map_err(|e| e.to_string())?;

    for &(label, batch_b, ctx_len, is_prefill) in &[
        ("decode_b1_ctx128", 1usize, 128usize, false),
        ("decode_b8_ctx128", 8, 128, false),
        ("decode_b1_ctx1024", 1, 1024, false),
        ("prefill_b1_t128", 1, 128, true),
    ] {
        let mut alloc = BlockAllocator::new(num_blocks, block_size).map_err(|e| e.to_string())?;
        let mut tables = Vec::with_capacity(batch_b);
        for _ in 0..batch_b {
            let mut bt = BlockTable::new(block_size).map_err(|e| e.to_string())?;
            let _ = alloc
                .append_tokens_plan(&mut bt, if is_prefill { ctx_len } else { ctx_len + 1 })
                .map_err(|e| e.to_string())?;
            tables.push(bt);
        }
        let prompt: Vec<u32> = (0..ctx_len)
            .map(|i| ((i * 17 + 100) % 1000) as u32)
            .collect();
        let decode_tok = [42u32];

        // Seed KV pool using baseline config first.
        engine.set_optimization_config(CudaOptimizationConfig {
            enable_kernel_fusion: false,
            enable_splitk_attention: false,
            splitk_partitions: 1,
            enable_persistent_metadata: false,
            enable_cuda_graphs: false,
            decode_graph_buckets: Vec::new(),
        });
        if !is_prefill {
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
                    token_ids: if is_prefill { &prompt } else { &decode_tok },
                    start_pos: if is_prefill { 0 } else { ctx_len },
                    block_table: bt,
                    compute_logits: true,
                })
                .collect()
        };

        let iters = if is_prefill { 10 } else { 30 };
        let warmup = if is_prefill { 3 } else { 10 };

        // Baseline unfused
        for _ in 0..warmup {
            let _ = engine
                .forward_paged_batch(&make_entries(), &mut pool)
                .map_err(|e| e.to_string())?;
        }
        let mut base_times = Vec::with_capacity(iters);
        let mut base_logits = Vec::new();
        for i in 0..iters {
            let t0 = Instant::now();
            let out = engine
                .forward_paged_batch(&make_entries(), &mut pool)
                .map_err(|e| e.to_string())?;
            base_times.push(t0.elapsed().as_secs_f64() * 1_000.0);
            if i == 0 {
                base_logits = out[0].clone().unwrap_or_default();
            }
        }

        // P07-T02 Fused + Warp-Coop/Split-K (eager mode, isolating T02 kernel gains from T03 CUDA Graphs)
        engine.set_optimization_config(CudaOptimizationConfig {
            enable_kernel_fusion: true,
            enable_splitk_attention: true,
            splitk_partitions: 4,
            enable_persistent_metadata: false,
            enable_cuda_graphs: false,
            decode_graph_buckets: Vec::new(),
        });
        for _ in 0..warmup {
            let _ = engine
                .forward_paged_batch(&make_entries(), &mut pool)
                .map_err(|e| e.to_string())?;
        }
        let mut fused_times = Vec::with_capacity(iters);
        let mut fused_logits = Vec::new();
        for i in 0..iters {
            let t0 = Instant::now();
            let out = engine
                .forward_paged_batch(&make_entries(), &mut pool)
                .map_err(|e| e.to_string())?;
            fused_times.push(t0.elapsed().as_secs_f64() * 1_000.0);
            if i == 0 {
                fused_logits = out[0].clone().unwrap_or_default();
            }
        }

        let b_ms = p50(base_times);
        let f_ms = p50(fused_times);
        let max_logit_diff = base_logits
            .iter()
            .zip(fused_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let greedy_match = argmax(&base_logits) == argmax(&fused_logits);
        let toks_per_step = if is_prefill { ctx_len } else { batch_b } as f64;

        e2e_ablation.push(E2eAblationRow {
            workload: label.to_string(),
            baseline_p50_ms: b_ms,
            fused_p50_ms: f_ms,
            speedup_x: b_ms / f_ms.max(1e-9),
            baseline_tok_per_sec: toks_per_step / (b_ms / 1_000.0),
            fused_tok_per_sec: toks_per_step / (f_ms / 1_000.0),
            max_logit_diff,
            greedy_token_match: greedy_match,
        });
    }

    Ok(P07T02BenchReport {
        phase: "P07-T02".to_string(),
        backend_status: "CUDA_VERIFIED".to_string(),
        device_name: Some(engine.device_name().to_string()),
        dtype: dtype.name().to_string(),
        fusion_add_rmsnorm,
        paged_attention_compare,
        gemm_autotune,
        e2e_ablation,
    })
}
