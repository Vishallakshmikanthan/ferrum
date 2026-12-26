#![forbid(unsafe_code)]
//! Phase P07-T01 Hardware Profiling & Roofline Analysis Harness.
//!
//! Runs controlled steady-state workloads on pinned `Qwen/Qwen2.5-0.5B-Instruct`
//! (`BF16`), emits NVTX3 ranges for `nsys profile --trace=cuda,nvtx`, measures
//! empirical VRAM copy bandwidth above L2, and exports achieved bandwidth,
//! arithmetic intensity, and Roofline classifications to JSON.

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
    DeviceBuffer, GpuFloatBuffer, GpuHardwareSpec, GpuTimer, NvtxRange, RaggedPagedKvMeta,
    RooflineSample, is_nvtx_enabled, linear_flops_and_bytes,
};
#[cfg(feature = "cuda")]
use ferrum_engine::{CudaQwen2Engine, PagedBatchEntry};
#[cfg(feature = "cuda")]
use ferrum_kv::{BlockAllocator, BlockTable};
#[cfg(feature = "cuda")]
use ferrum_model::{Qwen2Config, WeightLoadDType, load_qwen2_weights};

#[derive(Debug, Serialize)]
struct P07ProfileReport {
    phase: String,
    backend_status: String,
    nvtx_enabled: bool,
    model_dir: String,
    dtype: String,
    #[cfg(feature = "cuda")]
    hardware: Option<GpuHardwareSpec>,
    #[cfg(not(feature = "cuda"))]
    hardware: Option<()>,
    assumed_bf16_peak_tflops: f64,
    assumed_peak_note: String,
    empirical_copy_mib: usize,
    empirical_copy_iters: usize,
    empirical_copy_p50_ms: Option<f64>,
    #[cfg(feature = "cuda")]
    workloads: Vec<RooflineSample>,
    #[cfg(not(feature = "cuda"))]
    workloads: Vec<()>,
    #[cfg(feature = "cuda")]
    paged_attention_sweep: Vec<RooflineSample>,
    #[cfg(not(feature = "cuda"))]
    paged_attention_sweep: Vec<()>,
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("p07_profile error: {err}");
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
    let decode_iters: usize = get_arg("--iters")
        .and_then(|s| s.parse().ok())
        .unwrap_or(30);

    #[cfg(not(feature = "cuda"))]
    let report = {
        let _ = decode_iters;
        P07ProfileReport {
            phase: "P07-T01".to_string(),
            backend_status: "BLOCKED: compiled without --features cuda".to_string(),
            nvtx_enabled: false,
            model_dir: model_dir.display().to_string(),
            dtype: dtype_arg,
            hardware: None,
            assumed_bf16_peak_tflops: 0.0,
            assumed_peak_note: "CPU build".to_string(),
            empirical_copy_mib: 64,
            empirical_copy_iters: 30,
            empirical_copy_p50_ms: None,
            workloads: Vec::new(),
            paged_attention_sweep: Vec::new(),
        }
    };

    #[cfg(feature = "cuda")]
    let report = run_gpu_profile(&model_dir, &dtype_arg, decode_iters)?;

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
fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

#[cfg(feature = "cuda")]
fn model_linear_totals(cfg: &Qwen2Config, m: usize, elem_bytes: usize) -> (f64, f64) {
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();
    let v = cfg.vocab_size;

    let mut total_flops = 0.0;
    let mut total_bytes = 0.0;
    let per_layer_shapes = [
        (h, q_dim),
        (h, kv_dim),
        (h, kv_dim),
        (q_dim, h),
        (h, inter),
        (h, inter),
        (inter, h),
    ];
    for &(k, n) in &per_layer_shapes {
        let (f, b) = linear_flops_and_bytes(m, k, n, elem_bytes);
        total_flops += f * (cfg.num_hidden_layers as f64);
        total_bytes += b * (cfg.num_hidden_layers as f64);
    }
    // LM head runs on `m` rows in pure decode or `1` row in single-seq prefill; caller passes logit_rows separately if needed.
    let (lm_f, lm_b) = linear_flops_and_bytes(m, h, v, elem_bytes);
    total_flops += lm_f;
    total_bytes += lm_b;
    (total_flops, total_bytes)
}

#[cfg(feature = "cuda")]
fn run_gpu_profile(
    model_dir: &std::path::Path,
    dtype_arg: &str,
    decode_iters: usize,
) -> Result<P07ProfileReport, String> {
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
    let elem_bytes = compute_dtype.size_bytes();

    let config = Qwen2Config::from_dir(model_dir).map_err(|e| e.to_string())?;
    let load_dtype = if compute_dtype == DType::F32 {
        WeightLoadDType::F32
    } else {
        WeightLoadDType::Native
    };
    let weights = load_qwen2_weights(model_dir, &config, load_dtype).map_err(|e| e.to_string())?;
    let engine =
        CudaQwen2Engine::from_weights(&weights, 0, compute_dtype).map_err(|e| e.to_string())?;

    let ctx = engine.cuda_context();
    let stream = engine.cuda_stream();
    let kernels = engine.cuda_kernels();
    let timer = GpuTimer::new(ctx).map_err(|e| e.to_string())?;

    let mut hw = ctx.hardware_spec();

    // 1. Measure empirical sustained VRAM copy bandwidth (64 MiB src + 64 MiB dst = 128 MiB > 32 MiB L2).
    let copy_mib = 64usize;
    let copy_elems = (copy_mib * 1024 * 1024) / std::mem::size_of::<f32>();
    let copy_bytes_moved = (copy_elems * std::mem::size_of::<f32>() * 2) as f64;
    let src_buf = DeviceBuffer::<f32>::alloc_zeros(Arc::clone(ctx), copy_elems, stream)
        .map_err(|e| e.to_string())?;
    let mut dst_buf = DeviceBuffer::<f32>::alloc_zeros(Arc::clone(ctx), copy_elems, stream)
        .map_err(|e| e.to_string())?;
    stream.synchronize().map_err(|e| e.to_string())?;

    for _ in 0..10 {
        kernels
            .mem_copy_f32(&src_buf, &mut dst_buf, stream)
            .map_err(|e| e.to_string())?;
    }
    stream.synchronize().map_err(|e| e.to_string())?;

    let copy_iters = 30usize;
    let mut copy_ms_samples = Vec::with_capacity(copy_iters);
    {
        let _nvtx = NvtxRange::new(c"p07_profile::empirical_dram_copy_64mib");
        for _ in 0..copy_iters {
            let rep = timer
                .measure(stream, |s| kernels.mem_copy_f32(&src_buf, &mut dst_buf, s))
                .map_err(|e| e.to_string())?;
            copy_ms_samples.push(rep.device_elapsed_ms as f64);
        }
    }
    copy_ms_samples.sort_by(|a, b| a.total_cmp(b));
    let empirical_copy_p50_ms = percentile_sorted(&copy_ms_samples, 0.50);
    let empirical_bw_gbps = (copy_bytes_moved / (empirical_copy_p50_ms / 1_000.0)) / 1e9;
    hw.empirical_dram_bw_gbps = Some(empirical_bw_gbps);
    drop(src_buf);
    drop(dst_buf);

    // Explicit Roofline compute ceiling assumption for RTX 5070 Laptop GPU (36 SMs, 1.425 GHz):
    // Standard Blackwell SM dense BF16 FMA with FP32 accum = 512 FLOP/cycle/SM ->
    // 36 * 512 * 1.425 GHz * 2 (FMA) ~ 52.5 TFLOPS nominal (or ~26–50 TFLOPS under laptop TDP).
    // We state 40.0 TFLOPS explicitly as our dense BF16 FP32-accum Roofline reference assumption.
    let assumed_bf16_peak_tflops = if compute_dtype == DType::F32 {
        13.1
    } else {
        40.0
    };
    let assumed_peak_note = "Stated Roofline assumption for RTX 5070 Laptop GPU (36 SMs, 1425 MHz nominal): 40.0 TFLOPS dense BF16/FP16 FP32-accum Tensor Core (13.1 TFLOPS FP32 SIMT) under laptop power envelope; ridge AI = peak_TFLOPS * 1000 / empirical_DRAM_BW.".to_string();

    let block_size = 16usize;
    let num_blocks = 512usize;
    let mut pool = engine
        .create_paged_kv_pool(num_blocks, block_size)
        .map_err(|e| e.to_string())?;

    let mut workloads = Vec::new();

    // Helper: measure steady-state batched decode at batch B and context length ctx_len.
    let mut bench_decode = |label: &str, batch_b: usize, ctx_len: usize| -> Result<(), String> {
        let mut alloc = BlockAllocator::new(num_blocks, block_size).map_err(|e| e.to_string())?;
        let mut tables: Vec<BlockTable> = Vec::with_capacity(batch_b);
        for _ in 0..batch_b {
            let mut bt = BlockTable::new(block_size).map_err(|e| e.to_string())?;
            let _ = alloc
                .append_tokens_plan(&mut bt, ctx_len)
                .map_err(|e| e.to_string())?;
            tables.push(bt);
        }
        // Populate KV context once via one prefill batch.
        let prompt: Vec<u32> = (0..ctx_len)
            .map(|i| ((i * 17 + 100) % 1000) as u32)
            .collect();
        {
            let entries: Vec<PagedBatchEntry<'_>> = tables
                .iter()
                .map(|bt| PagedBatchEntry {
                    token_ids: &prompt,
                    start_pos: 0,
                    block_table: bt,
                    compute_logits: false,
                })
                .collect();
            let _ = engine
                .forward_paged_batch(&entries, &mut pool)
                .map_err(|e| e.to_string())?;
        }

        // Reserve 1 decode slot (reusing position `ctx_len` repeatedly for steady-state microbenchmark).
        for bt in &mut tables {
            let _ = alloc.append_tokens_plan(bt, 1).map_err(|e| e.to_string())?;
        }
        let decode_tok = [42u32];

        // Warmup
        for _ in 0..10 {
            let entries: Vec<PagedBatchEntry<'_>> = tables
                .iter()
                .map(|bt| PagedBatchEntry {
                    token_ids: &decode_tok,
                    start_pos: ctx_len,
                    block_table: bt,
                    compute_logits: true,
                })
                .collect();
            let _ = engine
                .forward_paged_batch(&entries, &mut pool)
                .map_err(|e| e.to_string())?;
        }

        let mut wall_samples = Vec::with_capacity(decode_iters);
        let nvtx_name = if batch_b == 1 {
            c"p07_profile::decode_b1_ctx128"
        } else {
            c"p07_profile::decode_b8_ctx128"
        };
        {
            let _nvtx = NvtxRange::new(nvtx_name);
            for _ in 0..decode_iters {
                let entries: Vec<PagedBatchEntry<'_>> = tables
                    .iter()
                    .map(|bt| PagedBatchEntry {
                        token_ids: &decode_tok,
                        start_pos: ctx_len,
                        block_table: bt,
                        compute_logits: true,
                    })
                    .collect();
                let t0 = Instant::now();
                let _ = engine
                    .forward_paged_batch(&entries, &mut pool)
                    .map_err(|e| e.to_string())?;
                wall_samples.push(t0.elapsed().as_secs_f64() * 1_000.0);
            }
        }
        wall_samples.sort_by(|a, b| a.total_cmp(b));
        let wall_p50_ms = percentile_sorted(&wall_samples, 0.50);

        // Compute exact analytical minimum FLOPs & bytes (linear projections + KV reads across 24 layers).
        let (lin_flops, lin_bytes) = model_linear_totals(&config, batch_b, elem_bytes);
        let kv_bytes_per_tok = (2
            * config.num_hidden_layers
            * config.num_key_value_heads
            * config.head_dim()
            * elem_bytes) as f64;
        let attn_kv_bytes = (batch_b as f64) * ((ctx_len + 1) as f64) * kv_bytes_per_tok;
        let attn_flops = (batch_b as f64)
            * (config.num_hidden_layers as f64)
            * (config.num_attention_heads as f64)
            * 4.0
            * ((ctx_len + 1) as f64)
            * (config.head_dim() as f64);

        // Note: `forward_paged_batch` includes internal host metadata upload + D2H sync, so wall_p50_ms
        // is reported for both device_ms and wall_ms here (nsys isolates exact GPU-only kernel sum).
        workloads.push(RooflineSample::compute(
            label,
            lin_flops + attn_flops,
            lin_bytes + attn_kv_bytes,
            wall_p50_ms,
            wall_p50_ms,
            &hw,
            assumed_bf16_peak_tflops,
        ));
        Ok(())
    };

    bench_decode("qwen2_decode_b1_ctx128_e2e", 1, 128)?;
    bench_decode("qwen2_decode_b8_ctx128_e2e", 8, 128)?;

    // 2. Prefill T = 128 steady-state profile.
    {
        let t_pre = 128usize;
        let mut alloc = BlockAllocator::new(num_blocks, block_size).map_err(|e| e.to_string())?;
        let mut bt = BlockTable::new(block_size).map_err(|e| e.to_string())?;
        let _ = alloc
            .append_tokens_plan(&mut bt, t_pre)
            .map_err(|e| e.to_string())?;
        let prompt: Vec<u32> = (0..t_pre).map(|i| ((i * 23 + 100) % 1000) as u32).collect();

        for _ in 0..5 {
            let entry = [PagedBatchEntry {
                token_ids: &prompt,
                start_pos: 0,
                block_table: &bt,
                compute_logits: true,
            }];
            let _ = engine
                .forward_paged_batch(&entry, &mut pool)
                .map_err(|e| e.to_string())?;
        }
        let mut pre_samples = Vec::with_capacity(10);
        {
            let _nvtx = NvtxRange::new(c"p07_profile::prefill_b1_t128");
            for _ in 0..10 {
                let entry = [PagedBatchEntry {
                    token_ids: &prompt,
                    start_pos: 0,
                    block_table: &bt,
                    compute_logits: true,
                }];
                let t0 = Instant::now();
                let _ = engine
                    .forward_paged_batch(&entry, &mut pool)
                    .map_err(|e| e.to_string())?;
                pre_samples.push(t0.elapsed().as_secs_f64() * 1_000.0);
            }
        }
        pre_samples.sort_by(|a, b| a.total_cmp(b));
        let pre_p50_ms = percentile_sorted(&pre_samples, 0.50);

        // Prefill runs 24 layers on M=128 tokens and LM head on 1 gathered last row.
        let (lin_all_f, lin_all_b) = model_linear_totals(&config, t_pre, elem_bytes);
        let (lm_full_f, lm_full_b) =
            linear_flops_and_bytes(t_pre, config.hidden_size, config.vocab_size, elem_bytes);
        let (lm_one_f, lm_one_b) =
            linear_flops_and_bytes(1, config.hidden_size, config.vocab_size, elem_bytes);
        let total_f = lin_all_f - lm_full_f + lm_one_f;
        let total_b = lin_all_b - lm_full_b + lm_one_b;
        workloads.push(RooflineSample::compute(
            "qwen2_prefill_b1_t128_e2e",
            total_f,
            total_b,
            pre_p50_ms,
            pre_p50_ms,
            &hw,
            assumed_bf16_peak_tflops,
        ));
    }

    // 3. Isolated single-layer ragged paged GQA attention microbenchmark (GPU event vs wall time).
    let mut paged_attention_sweep = Vec::new();
    let h_q = config.num_attention_heads;
    let h_kv = config.num_key_value_heads;
    let head_dim = config.head_dim();
    let attn_pool_blocks = 1280usize;
    let per_layer_kv_elems = attn_pool_blocks * h_kv * block_size * head_dim;
    let k_pool_layer =
        GpuFloatBuffer::alloc_zeros(Arc::clone(ctx), compute_dtype, per_layer_kv_elems, stream)
            .map_err(|e| e.to_string())?;
    let v_pool_layer =
        GpuFloatBuffer::alloc_zeros(Arc::clone(ctx), compute_dtype, per_layer_kv_elems, stream)
            .map_err(|e| e.to_string())?;

    for &(batch_b, ctx_len) in &[
        (1usize, 64usize),
        (1, 256),
        (1, 1024),
        (1, 2048),
        (8, 256),
        (8, 1024),
    ] {
        let blocks_per_seq = ctx_len.div_ceil(block_size);
        let q_buf = GpuFloatBuffer::alloc_zeros(
            Arc::clone(ctx),
            compute_dtype,
            h_q * batch_b * head_dim,
            stream,
        )
        .map_err(|e| e.to_string())?;
        let mut out_buf = GpuFloatBuffer::alloc_zeros(
            Arc::clone(ctx),
            compute_dtype,
            batch_b * h_q * head_dim,
            stream,
        )
        .map_err(|e| e.to_string())?;

        let seq_ids: Vec<u32> = (0..batch_b as u32).collect();
        let positions: Vec<u32> = vec![(ctx_len - 1) as u32; batch_b];
        let mut flat_bt = Vec::with_capacity(batch_b * blocks_per_seq);
        let mut bt_offsets = Vec::with_capacity(batch_b);
        let mut bt_lens = Vec::with_capacity(batch_b);
        for s in 0..batch_b {
            bt_offsets.push((s * blocks_per_seq) as u32);
            bt_lens.push(blocks_per_seq as u32);
            for b in 0..blocks_per_seq {
                // Permuted physical block assignment to exercise real non-contiguous page table reads.
                let phys = ((s * blocks_per_seq + b) * 7 + 3) % attn_pool_blocks;
                flat_bt.push(phys as u32);
            }
        }
        let seq_ids_gpu = DeviceBuffer::from_host_slice(Arc::clone(ctx), &seq_ids, stream)
            .map_err(|e| e.to_string())?;
        let pos_gpu = DeviceBuffer::from_host_slice(Arc::clone(ctx), &positions, stream)
            .map_err(|e| e.to_string())?;
        let flat_bt_gpu = DeviceBuffer::from_host_slice(Arc::clone(ctx), &flat_bt, stream)
            .map_err(|e| e.to_string())?;
        let bt_off_gpu = DeviceBuffer::from_host_slice(Arc::clone(ctx), &bt_offsets, stream)
            .map_err(|e| e.to_string())?;
        let bt_len_gpu = DeviceBuffer::from_host_slice(Arc::clone(ctx), &bt_lens, stream)
            .map_err(|e| e.to_string())?;
        let meta = RaggedPagedKvMeta {
            token_seq_ids: &seq_ids_gpu,
            token_positions: &pos_gpu,
            flat_block_tables: &flat_bt_gpu,
            bt_offsets: &bt_off_gpu,
            bt_lens: &bt_len_gpu,
        };

        for _ in 0..10 {
            kernels
                .paged_gqa_attention_ragged(
                    &q_buf,
                    &k_pool_layer,
                    &v_pool_layer,
                    meta,
                    &mut out_buf,
                    h_q,
                    h_kv,
                    batch_b,
                    head_dim,
                    block_size,
                    attn_pool_blocks,
                    stream,
                )
                .map_err(|e| e.to_string())?;
        }
        stream.synchronize().map_err(|e| e.to_string())?;

        let mut dev_ms_list = Vec::with_capacity(30);
        let mut wall_ms_list = Vec::with_capacity(30);
        {
            let _nvtx = NvtxRange::new(c"p07_profile::paged_attn_sweep");
            for _ in 0..30 {
                let rep = timer
                    .measure(stream, |s| {
                        kernels.paged_gqa_attention_ragged(
                            &q_buf,
                            &k_pool_layer,
                            &v_pool_layer,
                            meta,
                            &mut out_buf,
                            h_q,
                            h_kv,
                            batch_b,
                            head_dim,
                            block_size,
                            attn_pool_blocks,
                            s,
                        )
                    })
                    .map_err(|e| e.to_string())?;
                dev_ms_list.push(rep.device_elapsed_ms as f64);
                wall_ms_list.push(rep.wall_elapsed_ms);
            }
        }
        dev_ms_list.sort_by(|a, b| a.total_cmp(b));
        wall_ms_list.sort_by(|a, b| a.total_cmp(b));
        let dev_p50 = percentile_sorted(&dev_ms_list, 0.50);
        let wall_p50 = percentile_sorted(&wall_ms_list, 0.50);

        // Minimum unique KV bytes read (each K/V head shared across GQA group) + Q + Out.
        let kv_unique_bytes = (batch_b * 2 * h_kv * ctx_len * head_dim * elem_bytes) as f64;
        let qo_bytes = (batch_b * 2 * h_q * head_dim * elem_bytes) as f64;
        let flops = (batch_b * h_q * 4 * ctx_len * head_dim) as f64;
        paged_attention_sweep.push(RooflineSample::compute(
            format!("paged_attn_baseline_b{batch_b}_t{ctx_len}"),
            flops,
            kv_unique_bytes + qo_bytes,
            dev_p50,
            wall_p50,
            &hw,
            assumed_bf16_peak_tflops,
        ));
    }

    Ok(P07ProfileReport {
        phase: "P07-T01".to_string(),
        backend_status: "CUDA_VERIFIED".to_string(),
        nvtx_enabled: is_nvtx_enabled(),
        model_dir: model_dir.display().to_string(),
        dtype: compute_dtype.name().to_string(),
        hardware: Some(hw),
        assumed_bf16_peak_tflops,
        assumed_peak_note,
        empirical_copy_mib: copy_mib,
        empirical_copy_iters: copy_iters,
        empirical_copy_p50_ms: Some(empirical_copy_p50_ms),
        workloads,
        paged_attention_sweep,
    })
}
