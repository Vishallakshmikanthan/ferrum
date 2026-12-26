//! FERRUM Phase P09-T01 & P09-T02 — Experimental `cutile-rs` (0.6.0 @ 92b6886933)
//! Tile Vector-Add & RMSNorm Kernels + CUDA-Event Benchmark vs CUDA C++.
//!
//! Isolated from FERRUM's stable runtime. Zero `unsafe` blocks in user code.

use cuda_async::device_operation::DeviceOp;
use cuda_core::{Context, Stream};
use cutile::api::{copy_host_vec_to_device, zeros};
use cutile::error::Error;
use cutile::prelude::Reshape;
use cutile::tensor::{IntoPartition, Partition, Tensor, ToHostVec};
use cutile::tile_kernel::TileKernel;
use serde::Serialize;
use std::env;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

#[cutile::module]
mod ferrum_cutile_kernels {
    use cutile::core::*;

    /// Tile-level FP32 vector addition: `z[tile] = x[tile] + y[tile]`.
    #[cutile::entry()]
    fn vector_add<const B: i32>(
        z: &mut Tensor<f32, { [B] }>,
        x: &Tensor<f32, { [-1] }>,
        y: &Tensor<f32, { [-1] }>,
    ) {
        let tx: Tile<f32, { [B] }> = x.load_like(z);
        let ty: Tile<f32, { [B] }> = y.load_like(z);
        z.store(tx + ty);
    }

    /// Tile-level FP32 RMSNorm matching FERRUM's `ferrum_rms_norm_f32`:
    ///   `out[row, col] = x[row, col] * rsqrt(mean_c(x[row, c]^2) + eps) * w[col]`
    ///
    /// Grid is `(M, 1, 1)` determined by partitioning `out` into `[1, N]` rows.
    /// `BLOCK_SIZE` must be a power of two dividing `N` (e.g., `128` for Qwen2.5 `H = 896`,
    /// `1024` for `H = 1024` or `4096`).
    #[cutile::entry()]
    fn rms_norm<const N: i32, const BLOCK_SIZE: i32>(
        x: &Tensor<f32, { [-1, N] }>,
        w: &Tensor<f32, { [N] }>,
        out: &mut Tensor<f32, { [1, N] }>,
        eps: f32,
    ) {
        let tile_shape: Shape<{ [1, BLOCK_SIZE] }> = shape![1, BLOCK_SIZE];
        let num_tiles: i32 = N / BLOCK_SIZE;
        let pid: (i32, i32, i32) = get_tile_block_id();
        let row = pid.0;

        let x_part: Partition<f32, { [1, BLOCK_SIZE] }> = x.partition(tile_shape);
        let mut sq_acc: Tile<f32, { [1, BLOCK_SIZE] }> = constant(0.0f32, tile_shape);
        for j in 0i32..num_tiles {
            let tx: Tile<f32, { [1, BLOCK_SIZE] }> = x_part.load([row, j]);
            sq_acc = sq_acc + tx * tx;
        }
        let sum_sq_tile: Tile<f32, { [1] }> = reduce_sum(sq_acc, 1i32);
        let sum_sq: f32 = tile_to_scalar(sum_sq_tile.reshape(shape![]));
        let n_f32: f32 = convert_scalar(N);
        let inv_var: f32 = 1.0f32 / (sum_sq / n_f32 + eps);
        let inv_rms_tile: Tile<f32, { [] }> =
            sqrt(scalar_to_tile(inv_var), rounding::NearestEven, ftz::Disabled);
        let inv_rms: f32 = tile_to_scalar(inv_rms_tile);
        let inv_rms_bcast: Tile<f32, { [1, BLOCK_SIZE] }> = inv_rms.broadcast(tile_shape);

        let w_part: Partition<f32, { [BLOCK_SIZE] }> = w.partition(shape![BLOCK_SIZE]);
        let mut out_part: PartitionMut<f32, { [1, BLOCK_SIZE] }> = out.partition_mut(tile_shape);
        for j in 0i32..num_tiles {
            let tx: Tile<f32, { [1, BLOCK_SIZE] }> = x_part.load([row, j]);
            let tw: Tile<f32, { [1, BLOCK_SIZE] }> = w_part.load([j]).reshape(tile_shape);
            out_part.store(tx * inv_rms_bcast * tw, [0i32, j]);
        }
    }
}

use ferrum_cutile_kernels::{rms_norm, vector_add};

#[derive(Debug, Serialize)]
struct KernelBenchRow {
    backend: String,
    kernel: String,
    shape: String,
    rows: usize,
    cols: usize,
    tile_size: usize,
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
struct CutileBenchReport {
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

fn bench_vecadd(
    device: &Arc<Context>,
    stream: &Arc<Stream>,
    n: usize,
    tile_size: usize,
    warmup: usize,
    iters: usize,
) -> Result<KernelBenchRow, Error> {
    let a_h = Arc::new(deterministic_vec(n, 13, 0.025, -2.5));
    let b_h = Arc::new(deterministic_vec(n, 29, 0.031, -1.7));

    let mut x: Arc<Tensor<f32>> = copy_host_vec_to_device(&a_h).sync_on(stream)?.into();
    let mut y: Arc<Tensor<f32>> = copy_host_vec_to_device(&b_h).sync_on(stream)?.into();
    let mut z: Partition<Tensor<f32>> = zeros::<f32>(&[n])
        .sync_on(stream)?
        .partition([tile_size]);

    let t0 = Instant::now();
    (z, x, y) = vector_add(z, x, y).sync_on(stream)?;
    let cold_ms = t0.elapsed().as_secs_f64() * 1e3;

    for _ in 0..warmup {
        (z, x, y) = vector_add(z, x, y).sync_on(stream)?;
    }

    let ev_start = device.new_event_with_flags(Some(0))?;
    let ev_stop = device.new_event_with_flags(Some(0))?;
    let mut dev_us = Vec::with_capacity(iters);
    let mut wall_us = Vec::with_capacity(iters);
    for _ in 0..iters {
        let w0 = Instant::now();
        ev_start.record(stream)?;
        (z, x, y) = vector_add(z, x, y).sync_on(stream)?;
        ev_stop.record(stream)?;
        let elapsed_ms = ev_start.elapsed_ms(&ev_stop)?;
        let w_us = w0.elapsed().as_secs_f64() * 1e6;
        dev_us.push(f64::from(elapsed_ms) * 1e3);
        wall_us.push(w_us);
    }
    dev_us.sort_by(|a, b| a.total_cmp(b));
    wall_us.sort_by(|a, b| a.total_cmp(b));

    let got: Vec<f32> = z.unpartition().to_host_vec().sync_on(stream)?;
    let max_abs_err = got
        .iter()
        .enumerate()
        .map(|(i, &g)| (g - (a_h[i] + b_h[i])).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_abs_err <= 1e-6,
        "cutile vector_add N={n} err={max_abs_err}"
    );

    let traffic_bytes = 3 * n * 4;
    let med_us = percentile(&dev_us, 0.50);
    let p95_us = percentile(&dev_us, 0.95);
    let wall_med_us = percentile(&wall_us, 0.50);
    let gb_s = (traffic_bytes as f64) / (med_us * 1e-6) / 1e9;

    Ok(KernelBenchRow {
        backend: "cutile_rs".to_string(),
        kernel: "vector_add_f32".to_string(),
        shape: format!("N={n}"),
        rows: 1,
        cols: n,
        tile_size,
        traffic_bytes,
        max_abs_err,
        cold_first_ms: cold_ms,
        warmup_iters: warmup,
        measured_iters: iters,
        device_median_us: med_us,
        device_p95_us: p95_us,
        wall_median_us: wall_med_us,
        achieved_gb_s: gb_s,
    })
}

fn bench_rmsnorm(
    device: &Arc<Context>,
    stream: &Arc<Stream>,
    m: usize,
    h: usize,
    tile_size: usize,
    eps: f32,
    warmup: usize,
    iters: usize,
) -> Result<KernelBenchRow, Error> {
    let x_h = Arc::new(deterministic_vec(m * h, 17, 0.02, -2.0));
    let w_h = Arc::new(deterministic_vec(h, 31, 0.01, 0.5));
    let exp = cpu_rms_norm(&x_h, &w_h, m, h, eps);

    let mut x: Arc<Tensor<f32>> = copy_host_vec_to_device(&x_h)
        .sync_on(stream)?
        .reshape(&[m, h])
        .unwrap()
        .into();
    let mut w: Arc<Tensor<f32>> = copy_host_vec_to_device(&w_h).sync_on(stream)?.into();
    let mut out: Partition<Tensor<f32>> = zeros::<f32>(&[m, h])
        .sync_on(stream)?
        .partition([1, h]);

    let generics = vec![h.to_string(), tile_size.to_string()];

    let t0 = Instant::now();
    (x, w, out, _) = rms_norm(x, w, out, eps)
        .generics(generics.clone())
        .sync_on(stream)?;
    let cold_ms = t0.elapsed().as_secs_f64() * 1e3;

    for _ in 0..warmup {
        (x, w, out, _) = rms_norm(x, w, out, eps)
            .generics(generics.clone())
            .sync_on(stream)?;
    }

    let ev_start = device.new_event_with_flags(Some(0))?;
    let ev_stop = device.new_event_with_flags(Some(0))?;
    let mut dev_us = Vec::with_capacity(iters);
    let mut wall_us = Vec::with_capacity(iters);
    for _ in 0..iters {
        let w0 = Instant::now();
        ev_start.record(stream)?;
        (x, w, out, _) = rms_norm(x, w, out, eps)
            .generics(generics.clone())
            .sync_on(stream)?;
        ev_stop.record(stream)?;
        let elapsed_ms = ev_start.elapsed_ms(&ev_stop)?;
        let w_us = w0.elapsed().as_secs_f64() * 1e6;
        dev_us.push(f64::from(elapsed_ms) * 1e3);
        wall_us.push(w_us);
    }
    dev_us.sort_by(|a, b| a.total_cmp(b));
    wall_us.sort_by(|a, b| a.total_cmp(b));

    let got: Vec<f32> = out.unpartition().to_host_vec().sync_on(stream)?;
    let max_abs_err = got
        .iter()
        .zip(exp.iter())
        .map(|(&g, &e)| (g - e).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_abs_err <= 1e-5,
        "cutile rms_norm ({m},{h}) tile={tile_size} err={max_abs_err}"
    );

    let traffic_bytes = (2 * m * h + h) * 4;
    let med_us = percentile(&dev_us, 0.50);
    let p95_us = percentile(&dev_us, 0.95);
    let wall_med_us = percentile(&wall_us, 0.50);
    let gb_s = (traffic_bytes as f64) / (med_us * 1e-6) / 1e9;

    Ok(KernelBenchRow {
        backend: "cutile_rs".to_string(),
        kernel: "rms_norm_f32".to_string(),
        shape: format!("M={m},H={h}"),
        rows: m,
        cols: h,
        tile_size,
        traffic_bytes,
        max_abs_err,
        cold_first_ms: cold_ms,
        warmup_iters: warmup,
        measured_iters: iters,
        device_median_us: med_us,
        device_p95_us: p95_us,
        wall_median_us: wall_med_us,
        achieved_gb_s: gb_s,
    })
}

fn main() -> Result<(), Error> {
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

    let device = Context::new(0)?;
    let stream = device.new_stream()?;
    let warmup: usize = if smoke { 1 } else { 10 };
    let iters: usize = if smoke { 1 } else { 50 };
    let eps = 1e-6_f32;

    let mut rows = Vec::new();
    if smoke {
        rows.push(bench_vecadd(&device, &stream, 1024, 128, warmup, iters)?);
        rows.push(bench_rmsnorm(&device, &stream, 4, 896, 128, eps, warmup, iters)?);
        rows.push(bench_rmsnorm(&device, &stream, 4, 1024, 1024, eps, warmup, iters)?);
    } else {
        // P09-T01 sanity (N=1024) + P09-T02 L2-resident (1M) & DRAM-resident (16M) vector_add
        let _ = bench_vecadd(&device, &stream, 1024, 128, 2, 5)?;
        rows.push(bench_vecadd(&device, &stream, 1_048_576, 1024, warmup, iters)?);
        rows.push(bench_vecadd(&device, &stream, 16_777_216, 1024, warmup, iters)?);

        // P09-T02 RMSNorm across Qwen2.5-0.5B (H=896 -> 7 tiles of 128) & 7B/8B-class (H=1024, 4096)
        let rms_shapes = [
            (1usize, 896usize, 128usize),
            (8, 896, 128),
            (64, 896, 128),
            (512, 896, 128),
            (512, 1024, 1024),
            (512, 4096, 1024),
            (4096, 4096, 1024),
        ];
        for (m, h, tile_size) in rms_shapes {
            rows.push(bench_rmsnorm(&device, &stream, m, h, tile_size, eps, warmup, iters)?);
        }
    }

    let report = CutileBenchReport {
        phase: "P09-T02".to_string(),
        backend: "cutile_rs (cutile 0.6.0-dev + tileiras CUDA 13.5)".to_string(),
        pinned_rev: "92b68869333f8dc16146657942d95db292932b78".to_string(),
        rows,
    };

    let json = serde_json::to_string_pretty(&report).expect("serialize json");
    if let Some(path) = output_path {
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        fs::write(&path, &json).expect("write json");
    }
    println!("{json}");
    Ok(())
}
