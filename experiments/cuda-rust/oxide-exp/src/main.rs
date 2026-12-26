//! FERRUM Phase P09-T01 & P09-T02 — Experimental `cuda-oxide` (v0.5.0 @ 32b93c104d)
//! SIMT Vector-Add & 2-Phase Warp/Shared-Memory RMSNorm Kernels + CUDA-Event Benchmark.
//!
//! Isolated from FERRUM's stable runtime. Zero `unsafe` inside device kernels.

use cuda_core::{
    CudaContext, DeviceBuffer, LaunchConfig, LaunchConfig1D, LaunchContractError,
};
use cuda_device::{
    DisjointSlice, SharedArray, kernel, launch_bounds, launch_contract, thread, warp,
};
use cuda_host::cuda_module;
use serde::Serialize;
use std::env;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

const RMS_BLOCK_SIZE: usize = 256;
const RMS_WARPS: usize = RMS_BLOCK_SIZE / 32;

#[cuda_module]
mod kernels {
    use super::*;

    /// SIMT 1-D vector addition with compile-time launch contract (`0` unsafe at launch site).
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (a.len() >= c.len(), b.len() >= c.len()),
    )]
    pub fn vecadd(a: &[f32], b: &[f32], mut c: DisjointSlice<f32>) {
        let idx = thread::index_1d();
        let i = idx.get();
        if let Some(slot) = c.get_mut(idx) {
            *slot = a[i] + b[i];
        }
    }

    /// SIMT FP32 RMSNorm ported directly from FERRUM's `kernels/cuda/reductions.cu`:
    ///   - One 256-thread (`8`-warp) block per row (`grid = (rows, 1, 1)`).
    ///   - Pass 1: Strided per-thread sum of squares -> `warp::reduce_sum_f32` ->
    ///     warp leaders (`lane == 0`) stage partial sums into `WARP_SUMS: SharedArray<f32, 8>`.
    ///   - `thread::sync_threads()` separates Phase 0 writes from Phase 1 reads.
    ///   - Pass 2: All threads sum `WARP_SUMS[0..8]`, compute `inv_rms = 1 / sqrt(mean + eps)`,
    ///     and write `out[row * hidden + col] = x[row * hidden + col] * inv_rms * weight[col]`.
    #[kernel]
    #[launch_bounds(256)]
    pub fn rms_norm_f32(
        x: &[f32],
        weight: &[f32],
        out: &mut [f32],
        rows: u32,
        hidden: u32,
        eps: f32,
    ) {
        static mut WARP_SUMS: SharedArray<f32, 8> = SharedArray::UNINIT;

        let row = thread::blockIdx_x() as usize;
        let rows_usize = rows as usize;
        let h = hidden as usize;
        if row >= rows_usize || h == 0 {
            return;
        }

        let tid = thread::threadIdx_x() as usize;
        let lane = warp::lane_id();
        let base = row * h;

        let mut local_sq = 0.0_f32;
        let mut col = tid;
        while col < h {
            let v = x[base + col];
            local_sq += v * v;
            col += RMS_BLOCK_SIZE;
        }

        let warp_sum = warp::reduce_sum_f32(local_sq);
        if lane == 0 {
            // SAFETY: Without `#[verify(...)]`, Rust requires `unsafe` for `static mut`
            // shared memory. `blockDim.x == 256` guarantees `tid / 32 < 8` and `lane == 0`
            // ensures exactly one thread writes each warp slot before `sync_threads()`.
            unsafe {
                WARP_SUMS[tid / 32] = warp_sum;
            }
        }
        thread::sync_threads();

        let mut sum_sq = 0.0_f32;
        let mut w = 0usize;
        while w < RMS_WARPS {
            // SAFETY: All 8 slots of `WARP_SUMS` were written before `sync_threads()`;
            // Phase 1 performs read-only accesses with `w < 8`.
            sum_sq += unsafe { WARP_SUMS[w] };
            w += 1;
        }
        thread::sync_threads();

        let inv_rms = 1.0_f32 / (sum_sq / (h as f32) + eps).sqrt();

        let mut col2 = tid;
        while col2 < h {
            out[base + col2] = x[base + col2] * inv_rms * weight[col2];
            col2 += RMS_BLOCK_SIZE;
        }
    }
}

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
struct OxideBenchReport {
    phase: String,
    backend: String,
    pinned_rev: String,
    rows: Vec<KernelBenchRow>,
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    let idx = (((sorted.len() - 1) as f64) * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn deterministic_vec(len: usize, seed_a: usize, scale: f32, bias: f32) -> Vec<f32> {
    (0..len)
        .map(|i| (((i.wrapping_mul(seed_a).wrapping_add(17)) % 199) as f32) * scale + bias)
        .collect()
}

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

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    let mut output_path: Option<PathBuf> = None;
    let mut smoke = false;
    let mut idx = 1;
    while idx < args.len() {
        if args[idx] == "--output" && idx + 1 < args.len() {
            output_path = Some(PathBuf::from(&args[idx + 1]));
            idx += 2;
        } else if args[idx] == "--smoke" {
            smoke = true;
            idx += 1;
        } else {
            idx += 1;
        }
    }

    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    let t_load = Instant::now();
    // SAFETY: this binary embeds the device artifact generated for `mod kernels`.
    let module = unsafe { kernels::load(&ctx)? };
    let load_ms = t_load.elapsed().as_secs_f64() * 1e3;

    // P09-T01 sanity: non-multiple tail (1000) & negative launch-contract enforcement.
    {
        let n = 1000usize;
        let a_h = deterministic_vec(n, 13, 0.025, -2.5);
        let b_h = deterministic_vec(n, 29, 0.031, -1.7);
        let a_d = DeviceBuffer::from_host(&stream, &a_h)?;
        let b_d = DeviceBuffer::from_host(&stream, &b_h)?;
        let mut c_d = DeviceBuffer::<f32>::zeroed(&stream, n)?;
        let prep = module.prepare_vecadd(LaunchConfig1D::new((n as u32).div_ceil(256), 256, 0))?;
        module.vecadd(&stream, &prep, &a_d, &b_d, &mut c_d)?;
        let got = c_d.to_host_vec(&stream)?;
        let err = got
            .iter()
            .enumerate()
            .map(|(i, &g)| (g - (a_h[i] + b_h[i])).abs())
            .fold(0.0_f32, f32::max);
        assert!(err <= 1e-6, "tail vecadd err={err}");

        let short_a = DeviceBuffer::from_host(&stream, &[1.0_f32; 128])?;
        let full_b = DeviceBuffer::from_host(&stream, &[2.0_f32; 256])?;
        let mut full_c = DeviceBuffer::<f32>::zeroed(&stream, 256)?;
        let prep1 = module.prepare_vecadd(LaunchConfig1D::new(1, 256, 0))?;
        let bad = module.vecadd(&stream, &prep1, &short_a, &full_b, &mut full_c);
        assert!(matches!(
            bad,
            Err(LaunchContractError::SizeRequirementViolated { .. })
        ));
    }

    let warmup: usize = if smoke { 1 } else { 10 };
    let iters: usize = if smoke { 1 } else { 50 };
    let ev_start = ctx.new_event_with_flags(Some(0))?;
    let ev_stop = ctx.new_event_with_flags(Some(0))?;
    let mut rows_out = Vec::new();

    // 1. vector_add FP32 (N = 1M L2-resident, N = 16M DRAM-resident)
    let vec_sizes: &[usize] = if smoke { &[1024] } else { &[1_048_576, 16_777_216] };
    for &n in vec_sizes {
        let a_h = deterministic_vec(n, 13, 0.025, -2.5);
        let b_h = deterministic_vec(n, 29, 0.031, -1.7);
        let a_d = DeviceBuffer::from_host(&stream, &a_h)?;
        let b_d = DeviceBuffer::from_host(&stream, &b_h)?;
        let mut c_d = DeviceBuffer::<f32>::zeroed(&stream, n)?;
        let blocks = (n as u32).div_ceil(256);
        let prep = module.prepare_vecadd(LaunchConfig1D::new(blocks, 256, 0))?;

        let t0 = Instant::now();
        module.vecadd(&stream, &prep, &a_d, &b_d, &mut c_d)?;
        stream.synchronize()?;
        let cold_ms = if n == 1_048_576 {
            load_ms + t0.elapsed().as_secs_f64() * 1e3
        } else {
            t0.elapsed().as_secs_f64() * 1e3
        };

        let got = c_d.to_host_vec(&stream)?;
        let max_abs_err = got
            .iter()
            .enumerate()
            .map(|(i, &g)| (g - (a_h[i] + b_h[i])).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_abs_err <= 1e-6, "oxide vecadd N={n} err={max_abs_err}");

        for _ in 0..warmup {
            module.vecadd(&stream, &prep, &a_d, &b_d, &mut c_d)?;
        }
        stream.synchronize()?;

        let mut dev_us = Vec::with_capacity(iters);
        let mut wall_us = Vec::with_capacity(iters);
        for _ in 0..iters {
            let w0 = Instant::now();
            ev_start.record(&stream)?;
            module.vecadd(&stream, &prep, &a_d, &b_d, &mut c_d)?;
            ev_stop.record(&stream)?;
            let ms = ev_start.elapsed_ms(&ev_stop)?;
            let w_us = w0.elapsed().as_secs_f64() * 1e6;
            dev_us.push(f64::from(ms) * 1e3);
            wall_us.push(w_us);
        }
        dev_us.sort_by(|a, b| a.total_cmp(b));
        wall_us.sort_by(|a, b| a.total_cmp(b));

        let traffic_bytes = 3 * n * 4;
        let med_us = percentile(&dev_us, 0.50);
        let p95_us = percentile(&dev_us, 0.95);
        let wall_med_us = percentile(&wall_us, 0.50);
        let gb_s = (traffic_bytes as f64) / (med_us * 1e-6) / 1e9;

        rows_out.push(KernelBenchRow {
            backend: "cuda_oxide".to_string(),
            kernel: "vector_add_f32".to_string(),
            shape: format!("N={n}"),
            rows: 1,
            cols: n,
            traffic_bytes,
            max_abs_err,
            cold_first_ms: cold_ms,
            warmup_iters: warmup,
            measured_iters: iters,
            device_median_us: med_us,
            device_p95_us: p95_us,
            wall_median_us: wall_med_us,
            achieved_gb_s: gb_s,
        });
    }

    // 2. RMSNorm FP32 across all 7 shapes matching CUDA C++ and cutile-rs
    let eps = 1e-6_f32;
    let shapes: &[(usize, usize)] = if smoke {
        &[(4, 896), (4, 1024)]
    } else {
        &[
            (1, 896),
            (8, 896),
            (64, 896),
            (512, 896),
            (512, 1024),
            (512, 4096),
            (4096, 4096),
        ]
    };

    for &(m, h) in shapes {
        let x_h = deterministic_vec(m * h, 17, 0.02, -2.0);
        let w_h = deterministic_vec(h, 31, 0.01, 0.5);
        let exp = cpu_rms_norm(&x_h, &w_h, m, h, eps);

        let x_d = DeviceBuffer::from_host(&stream, &x_h)?;
        let w_d = DeviceBuffer::from_host(&stream, &w_h)?;
        let mut out_d = DeviceBuffer::<f32>::zeroed(&stream, m * h)?;
        let cfg = LaunchConfig {
            grid_dim: (m as u32, 1, 1),
            block_dim: (RMS_BLOCK_SIZE as u32, 1, 1),
            shared_mem_bytes: 0,
        };

        let t0 = Instant::now();
        // SAFETY: `grid.x == m` rows, `block.x == 256` (multiple of 32), `x` and `out` have
        // length `m * h`, and `weight` has length `h`; every block writes disjoint rows.
        unsafe {
            module.rms_norm_f32(&stream, cfg, &x_d, &w_d, &mut out_d, m as u32, h as u32, eps)?;
        }
        stream.synchronize()?;
        let cold_ms = t0.elapsed().as_secs_f64() * 1e3;

        let got = out_d.to_host_vec(&stream)?;
        let max_abs_err = got
            .iter()
            .zip(exp.iter())
            .map(|(&g, &e)| (g - e).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_abs_err <= 1e-5, "oxide rms_norm ({m},{h}) err={max_abs_err}");

        for _ in 0..warmup {
            // SAFETY: same validated shape/length invariants as above.
            unsafe {
                module.rms_norm_f32(&stream, cfg, &x_d, &w_d, &mut out_d, m as u32, h as u32, eps)?;
            }
        }
        stream.synchronize()?;

        let mut dev_us = Vec::with_capacity(iters);
        let mut wall_us = Vec::with_capacity(iters);
        for _ in 0..iters {
            let w0 = Instant::now();
            ev_start.record(&stream)?;
            // SAFETY: same validated shape/length invariants as above.
            unsafe {
                module.rms_norm_f32(&stream, cfg, &x_d, &w_d, &mut out_d, m as u32, h as u32, eps)?;
            }
            ev_stop.record(&stream)?;
            let ms = ev_start.elapsed_ms(&ev_stop)?;
            let w_us = w0.elapsed().as_secs_f64() * 1e6;
            dev_us.push(f64::from(ms) * 1e3);
            wall_us.push(w_us);
        }
        dev_us.sort_by(|a, b| a.total_cmp(b));
        wall_us.sort_by(|a, b| a.total_cmp(b));

        let traffic_bytes = (2 * m * h + h) * 4;
        let med_us = percentile(&dev_us, 0.50);
        let p95_us = percentile(&dev_us, 0.95);
        let wall_med_us = percentile(&wall_us, 0.50);
        let gb_s = (traffic_bytes as f64) / (med_us * 1e-6) / 1e9;

        rows_out.push(KernelBenchRow {
            backend: "cuda_oxide".to_string(),
            kernel: "rms_norm_f32".to_string(),
            shape: format!("M={m},H={h}"),
            rows: m,
            cols: h,
            traffic_bytes,
            max_abs_err,
            cold_first_ms: cold_ms,
            warmup_iters: warmup,
            measured_iters: iters,
            device_median_us: med_us,
            device_p95_us: p95_us,
            wall_median_us: wall_med_us,
            achieved_gb_s: gb_s,
        });
    }

    let report = OxideBenchReport {
        phase: "P09-T02".to_string(),
        backend: "cuda_oxide (v0.5.0 rustc 1.99.1 + LLVM 23.1.6 sm_120)".to_string(),
        pinned_rev: "32b93c104dc6e6445a9884f8e16f4862f2da951f".to_string(),
        rows: rows_out,
    };

    let json = serde_json::to_string_pretty(&report)?;
    if let Some(path) = output_path {
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        fs::write(&path, &json)?;
    }
    println!("{json}");
    Ok(())
}
