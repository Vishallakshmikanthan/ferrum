#![forbid(unsafe_code)]
#![cfg_attr(not(feature = "cuda"), allow(dead_code, unused_imports))]
//! Phase P08-T02 GPU Quantization Benchmark & Blackwell FP8/NVFP4 Verification:
//! 1. Isolated linear comparison (`BF16 cuBLAS` vs Unfused W4 dequant+cuBLAS vs Fused W8A16 vs Fused W4A16)
//!    across decode (`M=1, 8`) and prefill (`M=128`) Qwen2.5-0.5B shapes.
//! 2. Live Blackwell `sm_120` native `FP8 E4M3` and `NVFP4 E2M1 + VEC16_UE4M3` `cuBLASLt` probes.
//! 3. End-to-end `Qwen/Qwen2.5-0.5B-Instruct` decode (`B=1` & `B=8`, `ctx=128`, CUDA Graphs):
//!    `BF16` vs `W8A16` (`lm_fp16` & `lm_w8`) vs `W4A16` (`G=128` & `G=64`, `lm_fp16` & `lm_w4`).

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
    CuBlasHandle, CuBlasLtHandle, CudaContext, CudaKernels, DEFAULT_CUBLASLT_WORKSPACE_BYTES,
    DeviceBuffer, GpuFloatBuffer, LowPrecisionGemmProbe,
};
#[cfg(feature = "cuda")]
use ferrum_engine::{
    CudaQwen2Engine, PagedBatchEntry, QuantizedCudaQwen2Engine, QuantizedWeightConfig,
};
#[cfg(feature = "cuda")]
use ferrum_kv::{BlockAllocator, BlockTable};
#[cfg(feature = "cuda")]
use ferrum_model::{Qwen2Config, WeightLoadDType, load_qwen2_weights};
#[cfg(feature = "cuda")]
use ferrum_tensor::{QuantScheme, QuantizedInt4Matrix, QuantizedInt8Matrix, f16};

#[derive(Debug, Serialize)]
struct LinearKernelCompareRow {
    shape: String,
    bf16_cublas_p50_ms: f64,
    unfused_w4_deq_cublas_p50_ms: f64,
    fused_w8a16_p50_ms: f64,
    fused_w4a16_g128_p50_ms: f64,
    w8_vs_bf16_speedup_x: f64,
    w4_vs_bf16_speedup_x: f64,
    w4_vs_unfused_speedup_x: f64,
}

#[derive(Debug, Serialize)]
struct E2eQuantDecodeRow {
    label: String,
    batch_b: usize,
    ctx_len: usize,
    vram_weight_mib: f64,
    p50_ms: f64,
    tok_per_sec: f64,
    speedup_vs_bf16_x: f64,
    graph_nodes: usize,
}

#[derive(Debug, Serialize)]
struct P08T02Report {
    phase: String,
    backend_status: String,
    device_name: Option<String>,
    linear_kernel_compare: Vec<LinearKernelCompareRow>,
    #[cfg(feature = "cuda")]
    blackwell_low_precision_probes: Vec<LowPrecisionGemmProbe>,
    e2e_decode_compare: Vec<E2eQuantDecodeRow>,
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    let mut model_dir = PathBuf::from("models/qwen2.5-0.5b-instruct");
    let mut output_path: Option<PathBuf> = None;
    let mut idx = 1;
    while idx < args.len() {
        match args[idx].as_str() {
            "--model" if idx + 1 < args.len() => {
                model_dir = PathBuf::from(&args[idx + 1]);
                idx += 2;
            }
            "--output" if idx + 1 < args.len() => {
                output_path = Some(PathBuf::from(&args[idx + 1]));
                idx += 2;
            }
            _ => idx += 1,
        }
    }

    #[cfg(not(feature = "cuda"))]
    {
        let _ = (model_dir, output_path);
        eprintln!("p08_t02_quant_gpu_bench requires --features cuda");
        ExitCode::FAILURE
    }

    #[cfg(feature = "cuda")]
    {
        let report = run_gpu(&model_dir);
        let json = serde_json::to_string_pretty(&report).expect("json");
        if let Some(path) = output_path {
            if let Some(parent) = path.parent() {
                let _ = fs::create_dir_all(parent);
            }
            fs::write(&path, &json).expect("write json");
        }
        println!("{json}");
        ExitCode::SUCCESS
    }
}

#[cfg(feature = "cuda")]
fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

#[cfg(feature = "cuda")]
fn time_cuda_event_p50<F: FnMut()>(
    ctx: &Arc<CudaContext>,
    stream: &ferrum_cuda::CudaStream,
    warmup: usize,
    iters: usize,
    mut f: F,
) -> f64 {
    for _ in 0..warmup {
        f();
    }
    stream.synchronize().expect("sync warmup");
    let s = ctx.create_event(true).expect("ev s");
    let e = ctx.create_event(true).expect("ev e");
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        s.record(stream).expect("rec s");
        f();
        e.record(stream).expect("rec e");
        e.synchronize().expect("sync e");
        samples.push(f64::from(e.elapsed_ms_since(&s).expect("elapsed")));
    }
    median(samples)
}

#[cfg(feature = "cuda")]
fn run_gpu(model_dir: &std::path::Path) -> P08T02Report {
    let ctx = CudaContext::new(0).expect("ctx");
    let stream = ctx.create_stream().expect("stream");
    let kernels = CudaKernels::load(Arc::clone(&ctx)).expect("kernels");
    let cublas = CuBlasHandle::new(Arc::clone(&ctx)).expect("cublas");
    let cublaslt = CuBlasLtHandle::new(Arc::clone(&ctx), DEFAULT_CUBLASLT_WORKSPACE_BYTES, &stream)
        .expect("cublaslt");

    // 1. Isolated linear microbenchmarks on real Qwen2.5-0.5B shapes.
    let mut linear_rows = Vec::new();
    for &(m, k, n) in &[
        (1usize, 896usize, 4864usize),
        (8, 896, 4864),
        (16, 896, 4864),
        (128, 896, 4864),
        (1, 896, 151936),
    ] {
        let x_h: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32) * 0.017).sin() * 0.5)
            .collect();
        let w_h: Vec<f32> = (0..n * k)
            .map(|i| ((i as f32) * 0.013).cos() * 0.2)
            .collect();
        let q8 = QuantizedInt8Matrix::quantize_f32(&w_h, n, k).expect("q8");
        let q4 = QuantizedInt4Matrix::quantize_f32(&w_h, n, k, 128).expect("q4");
        let q4_s16: Vec<u16> = q4
            .scales()
            .iter()
            .map(|&s| f16::from_f32(s).to_bits())
            .collect();

        let d_x = GpuFloatBuffer::from_f32_slice(Arc::clone(&ctx), DType::Bf16, &x_h, &stream)
            .expect("dx");
        let d_w = GpuFloatBuffer::from_f32_slice(Arc::clone(&ctx), DType::Bf16, &w_h, &stream)
            .expect("dw");
        let mut d_deq = GpuFloatBuffer::alloc_zeros(Arc::clone(&ctx), DType::Bf16, n * k, &stream)
            .expect("deq");
        let d_q8 = DeviceBuffer::from_host_slice(Arc::clone(&ctx), q8.data(), &stream).expect("q8");
        let d_s8 =
            DeviceBuffer::from_host_slice(Arc::clone(&ctx), q8.scales(), &stream).expect("s8");
        let d_q4 =
            DeviceBuffer::from_host_slice(Arc::clone(&ctx), q4.packed(), &stream).expect("q4");
        let d_s4 = DeviceBuffer::from_host_slice(Arc::clone(&ctx), &q4_s16, &stream).expect("s4");
        let mut d_y =
            GpuFloatBuffer::alloc_zeros(Arc::clone(&ctx), DType::Bf16, m * n, &stream).expect("dy");

        let bf16_ms = time_cuda_event_p50(&ctx, &stream, 10, 30, || {
            cublas
                .linear_nt(&d_x, &d_w, &mut d_y, m, k, n, &stream)
                .expect("bf16");
        });
        let unfused_ms = time_cuda_event_p50(&ctx, &stream, 10, 30, || {
            kernels
                .dequant_w4(&d_q4, &d_s4, &mut d_deq, n, k, 128, &stream)
                .expect("deq4");
            cublas
                .linear_nt(&d_x, &d_deq, &mut d_y, m, k, n, &stream)
                .expect("cublas");
        });
        let w8_ms = time_cuda_event_p50(&ctx, &stream, 10, 30, || {
            kernels
                .w8a16_linear_nt(&d_x, &d_q8, &d_s8, None, &mut d_y, m, k, n, &stream)
                .expect("w8");
        });
        let w4_ms = time_cuda_event_p50(&ctx, &stream, 10, 30, || {
            kernels
                .w4a16_linear_nt(&d_x, &d_q4, &d_s4, None, &mut d_y, m, k, n, 128, &stream)
                .expect("w4");
        });

        linear_rows.push(LinearKernelCompareRow {
            shape: format!("{m}x{k}x{n}"),
            bf16_cublas_p50_ms: bf16_ms,
            unfused_w4_deq_cublas_p50_ms: unfused_ms,
            fused_w8a16_p50_ms: w8_ms,
            fused_w4a16_g128_p50_ms: w4_ms,
            w8_vs_bf16_speedup_x: bf16_ms / w8_ms,
            w4_vs_bf16_speedup_x: bf16_ms / w4_ms,
            w4_vs_unfused_speedup_x: unfused_ms / w4_ms,
        });
    }

    // 2. Live Blackwell `sm_120` FP8 E4M3 and NVFP4 E2M1 cuBLASLt probes.
    let mut probes = Vec::new();
    for &(m, k, n) in &[
        (16usize, 896usize, 4864usize),
        (128, 896, 4864),
        (1024, 1024, 1024),
    ] {
        probes.push(
            cublaslt
                .probe_fp8_e4m3_gemm(m, k, n, 30, &stream)
                .expect("fp8"),
        );
        probes.push(
            cublaslt
                .probe_nvfp4_e2m1_gemm(m, k, n, 30, &stream)
                .expect("nvfp4"),
        );
    }

    // 3. End-to-end Qwen2.5-0.5B-Instruct decode (B=1 & B=8, ctx=128, CUDA Graphs).
    let config = Qwen2Config::from_dir(model_dir).expect("cfg");
    let weights = load_qwen2_weights(model_dir, &config, WeightLoadDType::Native).expect("weights");
    let mut e2e_rows = Vec::new();
    let block_size = 16usize;
    let num_blocks = 256usize;
    let ctx_len = 128usize;
    let iters = 30usize;

    // 3a. BF16 baseline (P07-T03 CUDA Graphs)
    let mut bf16_b1_ms = 1.0_f64;
    let mut bf16_b8_ms = 1.0_f64;
    {
        let eng = CudaQwen2Engine::from_weights(&weights, 0, DType::Bf16).expect("bf16 eng");
        let w_mib = (eng.weight_vram_bytes() as f64) / (1024.0 * 1024.0);
        for batch_b in [1usize, 8] {
            let mut pool = eng
                .create_paged_kv_pool(num_blocks, block_size)
                .expect("pool");
            let mut alloc = BlockAllocator::new(num_blocks, block_size).expect("alloc");
            let mut tables = Vec::new();
            let prompt = vec![142u32; ctx_len];
            for _ in 0..batch_b {
                let mut bt = BlockTable::new(block_size).expect("bt");
                alloc.append_tokens_plan(&mut bt, ctx_len).expect("app");
                tables.push(bt);
            }
            let pre_entries: Vec<PagedBatchEntry<'_>> = tables
                .iter()
                .map(|bt| PagedBatchEntry {
                    token_ids: &prompt,
                    start_pos: 0,
                    block_table: bt,
                    compute_logits: true,
                })
                .collect();
            let _ = eng
                .forward_paged_batch(&pre_entries, &mut pool)
                .expect("pre");

            let tok = [200u32];
            for step in 0..5 {
                let pos = ctx_len + step;
                for bt in &mut tables {
                    alloc.append_tokens_plan(bt, 1).expect("w");
                }
                let e: Vec<PagedBatchEntry<'_>> = tables
                    .iter()
                    .map(|bt| PagedBatchEntry {
                        token_ids: &tok,
                        start_pos: pos,
                        block_table: bt,
                        compute_logits: true,
                    })
                    .collect();
                let _ = eng.forward_paged_batch(&e, &mut pool).expect("warm");
            }

            let mut times = Vec::with_capacity(iters);
            for step in 0..iters {
                let pos = ctx_len + 5 + step;
                for bt in &mut tables {
                    alloc.append_tokens_plan(bt, 1).expect("m");
                }
                let e: Vec<PagedBatchEntry<'_>> = tables
                    .iter()
                    .map(|bt| PagedBatchEntry {
                        token_ids: &tok,
                        start_pos: pos,
                        block_table: bt,
                        compute_logits: true,
                    })
                    .collect();
                let t0 = Instant::now();
                let _ = eng.forward_paged_batch(&e, &mut pool).expect("dec");
                times.push(t0.elapsed().as_secs_f64() * 1_000.0);
            }
            let p50 = median(times);
            if batch_b == 1 {
                bf16_b1_ms = p50;
            } else {
                bf16_b8_ms = p50;
            }
            e2e_rows.push(E2eQuantDecodeRow {
                label: "bf16_p07_graph".to_string(),
                batch_b,
                ctx_len,
                vram_weight_mib: w_mib,
                p50_ms: p50,
                tok_per_sec: (batch_b as f64) / (p50 / 1_000.0),
                speedup_vs_bf16_x: 1.0,
                graph_nodes: eng.graph_stats().last_captured_nodes,
            });
        }
    }

    // 3b. Quantized CUDA engines (W8A16 & W4A16 with CUDA Graphs)
    let quant_variants = [
        ("w8a16_lm_bf16_graph", QuantScheme::Int8PerRow, false),
        ("w8a16_lm_w8_graph", QuantScheme::Int8PerRow, true),
        (
            "w4a16_g128_lm_bf16_graph",
            QuantScheme::Int4Groupwise { group_size: 128 },
            false,
        ),
        (
            "w4a16_g128_lm_w4_graph",
            QuantScheme::Int4Groupwise { group_size: 128 },
            true,
        ),
        (
            "w4a16_g64_lm_bf16_graph",
            QuantScheme::Int4Groupwise { group_size: 64 },
            false,
        ),
    ];

    for (label, scheme, quantize_lm_head) in quant_variants {
        let eng = QuantizedCudaQwen2Engine::from_weights(
            &weights,
            0,
            DType::Bf16,
            QuantizedWeightConfig {
                scheme,
                quantize_lm_head,
            },
        )
        .expect("qeng");
        let w_mib = (eng.weight_vram_bytes() as f64) / (1024.0 * 1024.0);

        for batch_b in [1usize, 8] {
            let mut pool = eng
                .create_paged_kv_pool(num_blocks, block_size)
                .expect("pool");
            let mut alloc = BlockAllocator::new(num_blocks, block_size).expect("alloc");
            let mut tables = Vec::new();
            let prompt = vec![142u32; ctx_len];
            for _ in 0..batch_b {
                let mut bt = BlockTable::new(block_size).expect("bt");
                alloc.append_tokens_plan(&mut bt, ctx_len).expect("app");
                tables.push(bt);
            }
            let pre_entries: Vec<PagedBatchEntry<'_>> = tables
                .iter()
                .map(|bt| PagedBatchEntry {
                    token_ids: &prompt,
                    start_pos: 0,
                    block_table: bt,
                    compute_logits: true,
                })
                .collect();
            let _ = eng
                .forward_paged_batch(&pre_entries, &mut pool)
                .expect("pre");

            let tok = [200u32];
            for step in 0..5 {
                let pos = ctx_len + step;
                for bt in &mut tables {
                    alloc.append_tokens_plan(bt, 1).expect("w");
                }
                let e: Vec<PagedBatchEntry<'_>> = tables
                    .iter()
                    .map(|bt| PagedBatchEntry {
                        token_ids: &tok,
                        start_pos: pos,
                        block_table: bt,
                        compute_logits: true,
                    })
                    .collect();
                let _ = eng.forward_paged_batch(&e, &mut pool).expect("warm");
            }

            let mut times = Vec::with_capacity(iters);
            for step in 0..iters {
                let pos = ctx_len + 5 + step;
                for bt in &mut tables {
                    alloc.append_tokens_plan(bt, 1).expect("m");
                }
                let e: Vec<PagedBatchEntry<'_>> = tables
                    .iter()
                    .map(|bt| PagedBatchEntry {
                        token_ids: &tok,
                        start_pos: pos,
                        block_table: bt,
                        compute_logits: true,
                    })
                    .collect();
                let t0 = Instant::now();
                let _ = eng.forward_paged_batch(&e, &mut pool).expect("dec");
                times.push(t0.elapsed().as_secs_f64() * 1_000.0);
            }
            let p50 = median(times);
            let ref_ms = if batch_b == 1 { bf16_b1_ms } else { bf16_b8_ms };
            e2e_rows.push(E2eQuantDecodeRow {
                label: label.to_string(),
                batch_b,
                ctx_len,
                vram_weight_mib: w_mib,
                p50_ms: p50,
                tok_per_sec: (batch_b as f64) / (p50 / 1_000.0),
                speedup_vs_bf16_x: ref_ms / p50,
                graph_nodes: eng.graph_stats().last_captured_nodes,
            });
        }
    }

    P08T02Report {
        phase: "P08-T02".to_string(),
        backend_status: "CUDA_VERIFIED".to_string(),
        device_name: Some(ctx.device_name().to_string()),
        linear_kernel_compare: linear_rows,
        blackwell_low_precision_probes: probes,
        e2e_decode_compare: e2e_rows,
    }
}
