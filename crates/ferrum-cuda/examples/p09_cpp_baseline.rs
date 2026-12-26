#![forbid(unsafe_code)]
#![cfg_attr(not(feature = "cuda"), allow(dead_code, unused_imports))]
//! Phase P09-T02 CUDA C++ Baseline Benchmark (`ferrum_vector_add_f32` & `ferrum_rms_norm_f32`).
//!
//! Executes FERRUM's stable `nvcc`-compiled CUDA C++ kernels on the exact same
//! deterministic FP32 inputs and shapes used by `experiments/cuda-rust/cutile-exp`
//! and `experiments/cuda-rust/oxide-exp`, emitting JSON for head-to-head comparison.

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
use ferrum_cuda::{CudaContext, CudaKernels, DeviceBuffer, GpuTimer, compiled_cuda_arch};

#[derive(Debug, Serialize)]
struct KernelBenchRow {
    backend: String,
    kernel: String,
    shape: String,
    rows: usize,
    cols: usize,
    traffic_bytes: usize,
    max_abs_err: f32,
    cold_first_ms: f64,
    warmup_iters: usize,
    measured_iters: usize,
    device_median_us: f64,
    device_p95_us: f64,
    wall_median_us: f64,
    achieved_gb_s: f64,
}

#[derive(Debug, Serialize)]
struct CppBaselineReport {
    phase: String,
    backend: String,
    compiled_arch: String,
    device_name: String,
    rows: Vec<KernelBenchRow>,
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    let mut output_path: Option<PathBuf> = None;
    let mut idx = 1;
    while idx < args.len() {
        if args[idx] == "--output" && idx + 1 < args.len() {
            output_path = Some(PathBuf::from(&args[idx + 1]));
            idx += 2;
        } else {
            idx += 1;
        }
    }

    #[cfg(not(feature = "cuda"))]
    {
        let _ = output_path;
        eprintln!("p09_cpp_baseline requires --features cuda");
        ExitCode::FAILURE
    }

    #[cfg(feature = "cuda")]
    {
        let report = run_cpp_baseline();
        let json = serde_json::to_string_pretty(&report).expect("serialize json");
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
fn percentile(sorted: &[f64], p: f64) -> f64 {
    let idx = (((sorted.len() - 1) as f64) * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

#[cfg(feature = "cuda")]
fn deterministic_vec(len: usize, seed_a: usize, scale: f32, bias: f32) -> Vec<f32> {
    (0..len)
        .map(|i| (((i.wrapping_mul(seed_a).wrapping_add(17)) % 199) as f32) * scale + bias)
        .collect()
}

#[cfg(feature = "cuda")]
fn cpu_rms_norm(x: &[f32], weight: &[f32], rows: usize, hidden: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * hidden];
    for r in 0..rows {
        let base = r * hidden;
        let mut sum_sq = 0.0_f64;
        for c in 0..hidden {
            let v = f64::from(x[base + c]);
            sum_sq += v * v;
        }
        let inv_rms = 1.0_f64 / (sum_sq / (hidden as f64) + f64::from(eps)).sqrt();
        for c in 0..hidden {
            out[base + c] = ((f64::from(x[base + c]) * inv_rms) * f64::from(weight[c])) as f32;
        }
    }
    out
}

#[cfg(feature = "cuda")]
fn run_cpp_baseline() -> CppBaselineReport {
    let ctx = CudaContext::new(0).expect("cuda ctx");
    let dev_name = ctx.device_name().to_string();
    let stream = ctx.create_stream().expect("stream");
    let t_load = Instant::now();
    let kernels = CudaKernels::load(Arc::clone(&ctx)).expect("load cubin");
    let load_ms = t_load.elapsed().as_secs_f64() * 1e3;
    let timer = GpuTimer::new(&ctx).expect("timer");

    const WARMUP: usize = 10;
    const ITERS: usize = 50;
    let mut rows_out = Vec::new();

    // 1. vector_add FP32: L2-resident (N = 1M, 12.58 MB) and DRAM-resident (N = 16M, 201 MB > 32 MiB L2)
    for n in [1_048_576usize, 16_777_216usize] {
        let a_h = deterministic_vec(n, 13, 0.025, -2.5);
        let b_h = deterministic_vec(n, 29, 0.031, -1.7);
        let a_d = DeviceBuffer::from_host_slice(Arc::clone(&ctx), &a_h, &stream).expect("a");
        let b_d = DeviceBuffer::from_host_slice(Arc::clone(&ctx), &b_h, &stream).expect("b");
        let mut c_d = DeviceBuffer::<f32>::alloc_zeros(Arc::clone(&ctx), n, &stream).expect("c");

        let t0 = Instant::now();
        kernels
            .vector_add_f32(&a_d, &b_d, &mut c_d, &stream)
            .expect("cold vecadd");
        stream.synchronize().expect("sync");
        let cold_ms = if n == 1_048_576 {
            load_ms + t0.elapsed().as_secs_f64() * 1e3
        } else {
            t0.elapsed().as_secs_f64() * 1e3
        };

        let got = c_d.copy_to_host_vec(&stream).expect("d2h");
        let max_abs_err = got
            .iter()
            .enumerate()
            .map(|(i, &g)| (g - (a_h[i] + b_h[i])).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_abs_err <= 1e-6, "vecadd err={max_abs_err}");

        for _ in 0..WARMUP {
            kernels
                .vector_add_f32(&a_d, &b_d, &mut c_d, &stream)
                .expect("warmup");
        }
        stream.synchronize().expect("sync");

        let mut dev_us = Vec::with_capacity(ITERS);
        let mut wall_us = Vec::with_capacity(ITERS);
        for _ in 0..ITERS {
            let rep = timer
                .measure(&stream, |s| kernels.vector_add_f32(&a_d, &b_d, &mut c_d, s))
                .expect("time");
            dev_us.push(f64::from(rep.device_elapsed_ms) * 1e3);
            wall_us.push(rep.wall_elapsed_ms * 1e3);
        }
        dev_us.sort_by(|a, b| a.total_cmp(b));
        wall_us.sort_by(|a, b| a.total_cmp(b));

        let traffic_bytes = 3 * n * 4;
        let med_us = percentile(&dev_us, 0.50);
        let p95_us = percentile(&dev_us, 0.95);
        let wall_med_us = percentile(&wall_us, 0.50);
        let gb_s = (traffic_bytes as f64) / (med_us * 1e-6) / 1e9;

        rows_out.push(KernelBenchRow {
            backend: "cuda_cpp".to_string(),
            kernel: "vector_add_f32".to_string(),
            shape: format!("N={n}"),
            rows: 1,
            cols: n,
            traffic_bytes,
            max_abs_err,
            cold_first_ms: cold_ms,
            warmup_iters: WARMUP,
            measured_iters: ITERS,
            device_median_us: med_us,
            device_p95_us: p95_us,
            wall_median_us: wall_med_us,
            achieved_gb_s: gb_s,
        });
    }

    // 2. RMSNorm FP32 across Qwen2.5-0.5B (H=896) and 7B/8B-class (H=1024, 4096) shapes
    let eps = 1e-6_f32;
    let shapes = [
        (1usize, 896usize),
        (8, 896),
        (64, 896),
        (512, 896),
        (512, 1024),
        (512, 4096),
        (4096, 4096),
    ];

    for (m, h) in shapes {
        let x_h = deterministic_vec(m * h, 17, 0.02, -2.0);
        let w_h = deterministic_vec(h, 31, 0.01, 0.5);
        let exp = cpu_rms_norm(&x_h, &w_h, m, h, eps);

        let x_d = DeviceBuffer::from_host_slice(Arc::clone(&ctx), &x_h, &stream).expect("x");
        let w_d = DeviceBuffer::from_host_slice(Arc::clone(&ctx), &w_h, &stream).expect("w");
        let mut out_d =
            DeviceBuffer::<f32>::alloc_zeros(Arc::clone(&ctx), m * h, &stream).expect("out");

        let t0 = Instant::now();
        kernels
            .rms_norm_f32(&x_d, &w_d, &mut out_d, m, h, eps, &stream)
            .expect("cold rmsnorm");
        stream.synchronize().expect("sync");
        let cold_ms = t0.elapsed().as_secs_f64() * 1e3;

        let got = out_d.copy_to_host_vec(&stream).expect("d2h");
        let max_abs_err = got
            .iter()
            .zip(exp.iter())
            .map(|(&g, &e)| (g - e).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_abs_err <= 1e-5, "rmsnorm ({m},{h}) err={max_abs_err}");

        for _ in 0..WARMUP {
            kernels
                .rms_norm_f32(&x_d, &w_d, &mut out_d, m, h, eps, &stream)
                .expect("warmup");
        }
        stream.synchronize().expect("sync");

        let mut dev_us = Vec::with_capacity(ITERS);
        let mut wall_us = Vec::with_capacity(ITERS);
        for _ in 0..ITERS {
            let rep = timer
                .measure(&stream, |s| {
                    kernels.rms_norm_f32(&x_d, &w_d, &mut out_d, m, h, eps, s)
                })
                .expect("time");
            dev_us.push(f64::from(rep.device_elapsed_ms) * 1e3);
            wall_us.push(rep.wall_elapsed_ms * 1e3);
        }
        dev_us.sort_by(|a, b| a.total_cmp(b));
        wall_us.sort_by(|a, b| a.total_cmp(b));

        // Ideal single-read-x + read-w + write-out traffic: (2*M*H + H) * 4 bytes
        let traffic_bytes = (2 * m * h + h) * 4;
        let med_us = percentile(&dev_us, 0.50);
        let p95_us = percentile(&dev_us, 0.95);
        let wall_med_us = percentile(&wall_us, 0.50);
        let gb_s = (traffic_bytes as f64) / (med_us * 1e-6) / 1e9;

        rows_out.push(KernelBenchRow {
            backend: "cuda_cpp".to_string(),
            kernel: "rms_norm_f32".to_string(),
            shape: format!("M={m},H={h}"),
            rows: m,
            cols: h,
            traffic_bytes,
            max_abs_err,
            cold_first_ms: cold_ms,
            warmup_iters: WARMUP,
            measured_iters: ITERS,
            device_median_us: med_us,
            device_p95_us: p95_us,
            wall_median_us: wall_med_us,
            achieved_gb_s: gb_s,
        });
    }

    CppBaselineReport {
        phase: "P09-T02".to_string(),
        backend: "cuda_cpp (ferrum-cuda nvcc sm_120)".to_string(),
        compiled_arch: compiled_cuda_arch().unwrap_or("unknown").to_string(),
        device_name: dev_name,
        rows: rows_out,
    }
}
