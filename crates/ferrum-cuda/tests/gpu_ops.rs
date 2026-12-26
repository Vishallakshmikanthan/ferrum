//! Phase P02 GPU differential and systems integration tests.
//!
//! Only compiles and runs under `--features cuda`. Compares every GPU kernel and
//! `cuBLAS` GEMM directly against `ferrum-tensor`'s CPU reference ops and the
//! committed PyTorch fixtures (`tests/fixtures/p01_pytorch_reference.json`), and
//! verifies pinned async DMA, event-safe memory pooling, budget enforcement, and
//! CUDA event vs wall-clock timing.

#![cfg(feature = "cuda")]

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use ferrum_core::{CudaProbeStatus, FerrumError};
use ferrum_cuda::{
    CuBlasHandle, CudaContext, CudaKernels, CudaMemoryPool, DeviceBuffer, GpuTimer,
    PinnedHostBuffer, compiled_cuda_arch, probe_cuda,
};
use ferrum_tensor::{Backend, CpuBackend, Tensor};
use serde::Deserialize;

fn assert_gpu_close(label: &str, actual: &[f32], expected: &[f32], atol: f32, rtol: f32) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    let mut max_abs = 0.0_f32;
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(a.is_finite(), "{label}[{i}] was non-finite: {a}");
        let diff = (a - e).abs();
        if diff > max_abs {
            max_abs = diff;
        }
        let bound = atol + rtol * e.abs();
        assert!(
            diff <= bound,
            "{label}[{i}]: gpu={a}, ref={e}, diff={diff:.3e} > bound={bound:.3e} (atol={atol:.1e}, rtol={rtol:.1e})"
        );
    }
    let _ = max_abs;
}

fn require_live_gpu_ctx() -> Arc<CudaContext> {
    let report = probe_cuda();
    assert!(
        matches!(report.status, CudaProbeStatus::Available { .. }),
        "P02 GPU test requires a live NVIDIA GPU, got: {:?}",
        report.status
    );
    assert!(
        compiled_cuda_arch().is_some(),
        "expected build.rs to compile native CUBIN kernels"
    );
    CudaContext::new(0).expect("retain CUDA primary context on GPU 0")
}

#[test]
fn p02_t01_vector_add_handles_empty_non_multiple_and_large_lengths() {
    let ctx = require_live_gpu_ctx();
    let stream = ctx.create_stream().expect("create stream");
    let kernels = CudaKernels::load(Arc::clone(&ctx)).expect("load CUBINs");
    let cpu = CpuBackend::new();

    for &n in &[0usize, 1, 7, 255, 256, 257, 600, 16_387] {
        let a_host: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.13).sin() * 3.0).collect();
        let b_host: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.29).cos() * 2.5).collect();

        let a_dev = DeviceBuffer::from_host_slice(Arc::clone(&ctx), &a_host, &stream).expect("a");
        let b_dev = DeviceBuffer::from_host_slice(Arc::clone(&ctx), &b_host, &stream).expect("b");
        let mut out_dev = DeviceBuffer::alloc_zeros(Arc::clone(&ctx), n, &stream).expect("out");

        kernels
            .vector_add_f32(&a_dev, &b_dev, &mut out_dev, &stream)
            .expect("launch vector_add_f32");
        let gpu_out = out_dev.copy_to_host_vec(&stream).expect("D2H");

        let cpu_out = cpu
            .add(
                &Tensor::from_f32(a_host, [n]).expect("a cpu"),
                &Tensor::from_f32(b_host, [n]).expect("b cpu"),
            )
            .expect("cpu add");
        assert_gpu_close(
            &format!("vector_add(n={n})"),
            &gpu_out,
            cpu_out.as_f32_slice().expect("slice"),
            1e-6,
            1e-6,
        );
    }

    // Validate mismatched length error BEFORE FFI launch.
    let a = DeviceBuffer::from_host_slice(Arc::clone(&ctx), &[1.0_f32, 2.0], &stream).expect("a");
    let b = DeviceBuffer::from_host_slice(Arc::clone(&ctx), &[1.0_f32], &stream).expect("b");
    let mut out = DeviceBuffer::alloc_zeros(Arc::clone(&ctx), 2, &stream).expect("out");
    assert!(matches!(
        kernels.vector_add_f32(&a, &b, &mut out, &stream),
        Err(FerrumError::InvalidShape { .. })
    ));
}

#[test]
fn p02_t02_reduce_sum_softmax_and_rmsnorm_match_cpu_and_extreme_logits() {
    let ctx = require_live_gpu_ctx();
    let stream = ctx.create_stream().expect("create stream");
    let kernels = CudaKernels::load(Arc::clone(&ctx)).expect("load CUBINs");
    let cpu = CpuBackend::new();

    // 1. Parallel tree reduction across non-multiple sizes (including multi-block > 256).
    for &n in &[0usize, 1, 17, 255, 256, 257, 4099] {
        let data: Vec<f32> = (0..n).map(|i| ((i % 23) as f32 - 11.0) * 0.25).collect();
        let expected_sum: f32 = data.iter().sum();
        let dev = DeviceBuffer::from_host_slice(Arc::clone(&ctx), &data, &stream).expect("x");
        let gpu_sum = kernels.reduce_sum_f32(&dev, &stream).expect("reduce_sum");
        let diff = (gpu_sum - expected_sum).abs();
        assert!(
            diff <= 1e-3,
            "reduce_sum(n={n}): gpu={gpu_sum}, expected={expected_sum}, diff={diff}"
        );
    }

    // 2. Softmax across non-multiple widths and extreme logits (±1000.0).
    for &(rows, cols, scale) in &[
        (1usize, 1usize, 1.0_f32),
        (3, 5, 1.0),
        (4, 17, 3.0),
        (2, 255, 2.0),
        (2, 257, 2.0),
        (2, 1025, 2.0),
    ] {
        let data: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.17).sin() * scale)
            .collect();
        let x_dev = DeviceBuffer::from_host_slice(Arc::clone(&ctx), &data, &stream).expect("x");
        let mut out_dev =
            DeviceBuffer::alloc_zeros(Arc::clone(&ctx), rows * cols, &stream).expect("out");
        kernels
            .softmax_f32(&x_dev, &mut out_dev, rows, cols, &stream)
            .expect("softmax");
        let gpu_out = out_dev.copy_to_host_vec(&stream).expect("D2H");

        let cpu_out = cpu
            .softmax(&Tensor::from_f32(data, [rows, cols]).expect("cpu x"))
            .expect("cpu softmax");
        assert_gpu_close(
            &format!("softmax({rows}x{cols})"),
            &gpu_out,
            cpu_out.as_f32_slice().expect("slice"),
            1e-5,
            1e-5,
        );
    }

    // Extreme logits must produce finite exact probabilities (zero NaN/Inf).
    let extreme = vec![1000.0_f32, 1001.0, 1000.0, -1000.0, -999.0, -1000.0];
    let x_ext = DeviceBuffer::from_host_slice(Arc::clone(&ctx), &extreme, &stream).expect("ext");
    let mut y_ext = DeviceBuffer::alloc_zeros(Arc::clone(&ctx), 6, &stream).expect("out");
    kernels
        .softmax_f32(&x_ext, &mut y_ext, 2, 3, &stream)
        .expect("extreme softmax");
    let gpu_ext = y_ext.copy_to_host_vec(&stream).expect("D2H");
    let cpu_ext = cpu
        .softmax(&Tensor::from_f32(extreme, [2, 3]).expect("cpu ext"))
        .expect("cpu extreme softmax");
    assert_gpu_close(
        "softmax_extreme",
        &gpu_ext,
        cpu_ext.as_f32_slice().expect("slice"),
        1e-5,
        1e-5,
    );

    // 3. RMSNorm across non-multiple hidden sizes (including Qwen2.5 hidden=896!).
    for &(rows, hidden, eps) in &[
        (1usize, 2usize, 1e-5_f32),
        (3, 17, 1e-6),
        (4, 257, 1e-5),
        (2, 896, 1e-6),
    ] {
        let x_data: Vec<f32> = (0..rows * hidden)
            .map(|i| ((i as f32) * 0.11).cos() * 2.0)
            .collect();
        let w_data: Vec<f32> = (0..hidden)
            .map(|i| 0.5 + ((i as f32) * 0.23).sin() * 0.5)
            .collect();

        let x_dev = DeviceBuffer::from_host_slice(Arc::clone(&ctx), &x_data, &stream).expect("x");
        let w_dev = DeviceBuffer::from_host_slice(Arc::clone(&ctx), &w_data, &stream).expect("w");
        let mut out_dev =
            DeviceBuffer::alloc_zeros(Arc::clone(&ctx), rows * hidden, &stream).expect("out");

        kernels
            .rms_norm_f32(&x_dev, &w_dev, &mut out_dev, rows, hidden, eps, &stream)
            .expect("rms_norm");
        let gpu_out = out_dev.copy_to_host_vec(&stream).expect("D2H");

        let cpu_out = cpu
            .rms_norm(
                &Tensor::from_f32(x_data, [rows, hidden]).expect("cpu x"),
                &Tensor::from_f32(w_data, [hidden]).expect("cpu w"),
                eps,
            )
            .expect("cpu rms_norm");
        assert_gpu_close(
            &format!("rms_norm({rows}x{hidden})"),
            &gpu_out,
            cpu_out.as_f32_slice().expect("slice"),
            1e-5,
            1e-5,
        );
    }

    // 4. Invalid / zero-width inputs rejected cleanly before kernel launch.
    let dummy = DeviceBuffer::alloc_zeros(Arc::clone(&ctx), 4, &stream).expect("dummy");
    let mut dummy_out = DeviceBuffer::alloc_zeros(Arc::clone(&ctx), 4, &stream).expect("dummy_out");
    assert!(matches!(
        kernels.softmax_f32(&dummy, &mut dummy_out, 2, 0, &stream),
        Err(FerrumError::InvalidShape { .. })
    ));
    assert!(matches!(
        kernels.rms_norm_f32(&dummy, &dummy, &mut dummy_out, 1, 4, -1e-5, &stream),
        Err(FerrumError::InvalidInput { .. })
    ));
}

#[test]
fn p02_t03_rope_silu_mul_and_cublas_gemm_match_cpu_and_pytorch_fixtures() {
    let ctx = require_live_gpu_ctx();
    let stream = ctx.create_stream().expect("create stream");
    let kernels = CudaKernels::load(Arc::clone(&ctx)).expect("load CUBINs");
    let cublas = CuBlasHandle::new(Arc::clone(&ctx)).expect("create cuBLAS handle");
    let cpu = CpuBackend::new();

    // 1. Fused SiLU-Mul & standalone SiLU
    let n = 1029usize;
    let gate_data: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.07).sin() * 4.0).collect();
    let up_data: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.19).cos() * 3.0).collect();
    let g_dev = DeviceBuffer::from_host_slice(Arc::clone(&ctx), &gate_data, &stream).expect("g");
    let u_dev = DeviceBuffer::from_host_slice(Arc::clone(&ctx), &up_data, &stream).expect("u");
    let mut sm_out = DeviceBuffer::alloc_zeros(Arc::clone(&ctx), n, &stream).expect("sm_out");
    let mut s_out = DeviceBuffer::alloc_zeros(Arc::clone(&ctx), n, &stream).expect("s_out");

    kernels.silu_f32(&g_dev, &mut s_out, &stream).expect("silu");
    kernels
        .silu_mul_f32(&g_dev, &u_dev, &mut sm_out, &stream)
        .expect("silu_mul");

    let cpu_s = cpu
        .silu(&Tensor::from_f32(gate_data.clone(), [n]).expect("g cpu"))
        .expect("cpu silu");
    let cpu_sm = cpu
        .silu_mul(
            &Tensor::from_f32(gate_data, [n]).expect("g cpu"),
            &Tensor::from_f32(up_data, [n]).expect("u cpu"),
        )
        .expect("cpu silu_mul");
    assert_gpu_close(
        "silu_f32",
        &s_out.copy_to_host_vec(&stream).expect("D2H"),
        cpu_s.as_f32_slice().expect("slice"),
        1e-5,
        1e-5,
    );
    assert_gpu_close(
        "silu_mul_f32",
        &sm_out.copy_to_host_vec(&stream).expect("D2H"),
        cpu_sm.as_f32_slice().expect("slice"),
        1e-5,
        1e-5,
    );

    // 2. Half-split RoPE (including Qwen2.5 head_dim=64, rope_theta=1_000_000.0)
    let dims = [2usize, 4, 7, 64];
    let total: usize = dims.iter().product();
    let rope_x: Vec<f32> = (0..total)
        .map(|i| ((i as f32) * 0.03).sin() * 2.0)
        .collect();
    let positions: Vec<u32> = (10..17).collect();
    let rx_dev = DeviceBuffer::from_host_slice(Arc::clone(&ctx), &rope_x, &stream).expect("rx");
    let pos_dev =
        DeviceBuffer::from_host_slice(Arc::clone(&ctx), &positions, &stream).expect("pos");
    let mut ry_dev = DeviceBuffer::alloc_zeros(Arc::clone(&ctx), total, &stream).expect("ry");

    kernels
        .rope_f32(&rx_dev, &pos_dev, &mut ry_dev, dims, 1_000_000.0, &stream)
        .expect("rope_f32");
    let cpu_rope = cpu
        .rope(
            &Tensor::from_f32(rope_x, dims.to_vec()).expect("cpu rope x"),
            &positions,
            1_000_000.0,
        )
        .expect("cpu rope");
    assert_gpu_close(
        "rope_f32(qwen_theta)",
        &ry_dev.copy_to_host_vec(&stream).expect("D2H"),
        cpu_rope.as_f32_slice().expect("slice"),
        1e-5,
        1e-5,
    );

    // 3. Validate ALL committed PyTorch fixtures for add, matmul, softmax, rms_norm, silu, silu_mul, rope!
    let fixture_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("tests")
        .join("fixtures")
        .join("p01_pytorch_reference.json");
    let raw = fs::read_to_string(fixture_path).expect("read p01_pytorch_reference.json");

    #[derive(Deserialize)]
    struct FixtureFile {
        cases: Vec<FixtureCase>,
    }
    #[derive(Deserialize)]
    struct TensorPayload {
        shape: Vec<usize>,
        data: Vec<f32>,
    }
    #[derive(Deserialize)]
    struct FixtureCase {
        name: String,
        atol: f32,
        rtol: f32,
        expected: TensorPayload,
        #[serde(flatten)]
        spec: CaseSpec,
    }
    #[derive(Deserialize)]
    #[serde(tag = "op", rename_all = "snake_case")]
    enum CaseSpec {
        Add {
            a: TensorPayload,
            b: TensorPayload,
        },
        Matmul {
            a: TensorPayload,
            b: TensorPayload,
        },
        Softmax {
            x: TensorPayload,
        },
        RmsNorm {
            x: TensorPayload,
            weight: TensorPayload,
            eps: f32,
        },
        Silu {
            x: TensorPayload,
        },
        SiluMul {
            gate: TensorPayload,
            up: TensorPayload,
        },
        Rope {
            x: TensorPayload,
            positions: Vec<u32>,
            rope_theta: f32,
        },
        Attention {
            #[allow(dead_code)]
            q: TensorPayload,
            #[allow(dead_code)]
            k: TensorPayload,
            #[allow(dead_code)]
            v: TensorPayload,
            #[allow(dead_code)]
            causal: bool,
        },
    }

    let fixtures: FixtureFile = serde_json::from_str(&raw).expect("parse PyTorch fixtures");
    let mut verified_pytorch_gpu_cases = 0usize;

    for case in fixtures.cases {
        match case.spec {
            CaseSpec::Add { a, b } => {
                let da =
                    DeviceBuffer::from_host_slice(Arc::clone(&ctx), &a.data, &stream).expect("a");
                let db =
                    DeviceBuffer::from_host_slice(Arc::clone(&ctx), &b.data, &stream).expect("b");
                let mut dc =
                    DeviceBuffer::alloc_zeros(Arc::clone(&ctx), a.data.len(), &stream).expect("c");
                kernels
                    .vector_add_f32(&da, &db, &mut dc, &stream)
                    .expect("add");
                assert_gpu_close(
                    &case.name,
                    &dc.copy_to_host_vec(&stream).expect("D2H"),
                    &case.expected.data,
                    case.atol,
                    case.rtol,
                );
                verified_pytorch_gpu_cases += 1;
            }
            CaseSpec::Matmul { a, b } => {
                let rank = a.shape.len();
                let m = a.shape[rank - 2];
                let k = a.shape[rank - 1];
                let n = b.shape[rank - 1];
                let batch: usize = a.shape[..rank - 2].iter().product();
                let da =
                    DeviceBuffer::from_host_slice(Arc::clone(&ctx), &a.data, &stream).expect("a");
                let db =
                    DeviceBuffer::from_host_slice(Arc::clone(&ctx), &b.data, &stream).expect("b");
                let mut dc =
                    DeviceBuffer::alloc_zeros(Arc::clone(&ctx), batch * m * n, &stream).expect("c");
                if rank == 2 {
                    cublas
                        .gemm_f32(&da, &db, &mut dc, m, k, n, &stream)
                        .expect("2D gemm");
                } else {
                    cublas
                        .gemm_strided_batched_f32(&da, &db, &mut dc, batch, m, k, n, &stream)
                        .expect("batched gemm");
                }
                assert_gpu_close(
                    &case.name,
                    &dc.copy_to_host_vec(&stream).expect("D2H"),
                    &case.expected.data,
                    case.atol,
                    case.rtol,
                );
                verified_pytorch_gpu_cases += 1;
            }
            CaseSpec::Softmax { x } => {
                let cols = *x.shape.last().expect("cols");
                let rows = x.data.len() / cols;
                let dx =
                    DeviceBuffer::from_host_slice(Arc::clone(&ctx), &x.data, &stream).expect("x");
                let mut dy =
                    DeviceBuffer::alloc_zeros(Arc::clone(&ctx), x.data.len(), &stream).expect("y");
                kernels
                    .softmax_f32(&dx, &mut dy, rows, cols, &stream)
                    .expect("softmax");
                assert_gpu_close(
                    &case.name,
                    &dy.copy_to_host_vec(&stream).expect("D2H"),
                    &case.expected.data,
                    case.atol,
                    case.rtol,
                );
                verified_pytorch_gpu_cases += 1;
            }
            CaseSpec::RmsNorm { x, weight, eps } => {
                let hidden = *x.shape.last().expect("hidden");
                let rows = x.data.len() / hidden;
                let dx =
                    DeviceBuffer::from_host_slice(Arc::clone(&ctx), &x.data, &stream).expect("x");
                let dw = DeviceBuffer::from_host_slice(Arc::clone(&ctx), &weight.data, &stream)
                    .expect("w");
                let mut dy =
                    DeviceBuffer::alloc_zeros(Arc::clone(&ctx), x.data.len(), &stream).expect("y");
                kernels
                    .rms_norm_f32(&dx, &dw, &mut dy, rows, hidden, eps, &stream)
                    .expect("rms_norm");
                assert_gpu_close(
                    &case.name,
                    &dy.copy_to_host_vec(&stream).expect("D2H"),
                    &case.expected.data,
                    case.atol,
                    case.rtol,
                );
                verified_pytorch_gpu_cases += 1;
            }
            CaseSpec::Silu { x } => {
                let dx =
                    DeviceBuffer::from_host_slice(Arc::clone(&ctx), &x.data, &stream).expect("x");
                let mut dy =
                    DeviceBuffer::alloc_zeros(Arc::clone(&ctx), x.data.len(), &stream).expect("y");
                kernels.silu_f32(&dx, &mut dy, &stream).expect("silu");
                assert_gpu_close(
                    &case.name,
                    &dy.copy_to_host_vec(&stream).expect("D2H"),
                    &case.expected.data,
                    case.atol,
                    case.rtol,
                );
                verified_pytorch_gpu_cases += 1;
            }
            CaseSpec::SiluMul { gate, up } => {
                let dg = DeviceBuffer::from_host_slice(Arc::clone(&ctx), &gate.data, &stream)
                    .expect("g");
                let du =
                    DeviceBuffer::from_host_slice(Arc::clone(&ctx), &up.data, &stream).expect("u");
                let mut dy = DeviceBuffer::alloc_zeros(Arc::clone(&ctx), gate.data.len(), &stream)
                    .expect("y");
                kernels
                    .silu_mul_f32(&dg, &du, &mut dy, &stream)
                    .expect("silu_mul");
                assert_gpu_close(
                    &case.name,
                    &dy.copy_to_host_vec(&stream).expect("D2H"),
                    &case.expected.data,
                    case.atol,
                    case.rtol,
                );
                verified_pytorch_gpu_cases += 1;
            }
            CaseSpec::Rope {
                x,
                positions,
                rope_theta,
            } => {
                let dims = [x.shape[0], x.shape[1], x.shape[2], x.shape[3]];
                let dx =
                    DeviceBuffer::from_host_slice(Arc::clone(&ctx), &x.data, &stream).expect("x");
                let dp = DeviceBuffer::from_host_slice(Arc::clone(&ctx), &positions, &stream)
                    .expect("p");
                let mut dy =
                    DeviceBuffer::alloc_zeros(Arc::clone(&ctx), x.data.len(), &stream).expect("y");
                kernels
                    .rope_f32(&dx, &dp, &mut dy, dims, rope_theta, &stream)
                    .expect("rope");
                assert_gpu_close(
                    &case.name,
                    &dy.copy_to_host_vec(&stream).expect("D2H"),
                    &case.expected.data,
                    case.atol,
                    case.rtol,
                );
                verified_pytorch_gpu_cases += 1;
            }
            CaseSpec::Attention { .. } => {
                // Attention GPU kernel is built in P03 (contiguous) and P05 (paged attention).
            }
        }
    }

    assert_eq!(
        verified_pytorch_gpu_cases, 21,
        "all 7 P02 GPU ops x 3 PyTorch fixtures must run"
    );
}

#[test]
fn p02_t04_pinned_async_dma_event_safe_pool_and_dual_timing() {
    let ctx = require_live_gpu_ctx();
    let stream = ctx.create_stream().expect("create stream");
    let kernels = CudaKernels::load(Arc::clone(&ctx)).expect("load CUBINs");

    // 1. Pinned host buffer async H2D -> GPU vector_add -> async D2H with fence safety.
    let n = 8192usize;
    let a_vals: Vec<f32> = (0..n).map(|i| i as f32 * 0.5).collect();
    let b_vals: Vec<f32> = (0..n).map(|i| i as f32 * 1.5).collect();

    let mut pinned_a = PinnedHostBuffer::from_slice(Arc::clone(&ctx), &a_vals).expect("pinned_a");
    let mut pinned_b = PinnedHostBuffer::from_slice(Arc::clone(&ctx), &b_vals).expect("pinned_b");
    let mut pinned_out =
        PinnedHostBuffer::<f32>::alloc_zeros(Arc::clone(&ctx), n).expect("pinned_out");

    let mut dev_a = DeviceBuffer::<f32>::alloc_zeros(Arc::clone(&ctx), n, &stream).expect("dev_a");
    let mut dev_b = DeviceBuffer::<f32>::alloc_zeros(Arc::clone(&ctx), n, &stream).expect("dev_b");
    let mut dev_out =
        DeviceBuffer::<f32>::alloc_zeros(Arc::clone(&ctx), n, &stream).expect("dev_out");

    let timer = GpuTimer::new(&ctx).expect("create GpuTimer");
    let report = timer
        .measure(&stream, |s| {
            dev_a.copy_from_pinned_async(&mut pinned_a, s)?;
            dev_b.copy_from_pinned_async(&mut pinned_b, s)?;
            kernels.vector_add_f32(&dev_a, &dev_b, &mut dev_out, s)?;
            dev_out.copy_to_pinned_async(&mut pinned_out, s)?;
            Ok(())
        })
        .expect("timed GPU pipeline");

    assert!(report.device_elapsed_ms >= 0.0 && report.device_elapsed_ms.is_finite());
    assert!(report.wall_elapsed_ms >= 0.0 && report.wall_elapsed_ms.is_finite());
    println!(
        "p02_t04 timing (N={n} pinned H2D + vector_add + D2H): device={:.4} ms, wall={:.4} ms",
        report.device_elapsed_ms, report.wall_elapsed_ms
    );

    let host_out = pinned_out.as_slice().expect("wait fence & read pinned_out");
    for (i, &val) in host_out.iter().enumerate() {
        let expected = (i as f32) * 2.0;
        assert!(
            (val - expected).abs() <= 1e-5,
            "pinned_out[{i}]={val} != {expected}"
        );
    }

    // 2. Event-safe CudaMemoryPool: cache miss -> event-guarded release -> reclaim -> cache hit -> budget OOM.
    let mut pool = CudaMemoryPool::new(Arc::clone(&ctx), 2048);
    assert_eq!(CudaMemoryPool::align_bucket(500).expect("align"), 512);

    let b1 = pool
        .alloc_zeros::<f32>(100, &stream)
        .expect("alloc 400B -> 512B bucket");
    let ptr1 = b1.device_ptr();
    assert_eq!(b1.bucket_bytes(), 512);
    assert_eq!(pool.stats().cache_misses, 1);
    assert_eq!(pool.stats().in_use_bytes, 512);

    pool.release(b1, &stream).expect("event-guarded release");
    assert_eq!(pool.stats().in_use_bytes, 0);
    assert_eq!(pool.stats().pending_reclaim_bytes, 512);

    stream
        .synchronize()
        .expect("finish stream so release event completes");
    let reclaimed = pool.poll_reclaim().expect("poll reclaim");
    assert_eq!(reclaimed, 1);
    assert_eq!(pool.stats().pending_reclaim_bytes, 0);
    assert_eq!(pool.stats().cached_free_bytes, 512);

    let b2 = pool
        .alloc_zeros::<f32>(120, &stream)
        .expect("reuse 512B bucket");
    assert_eq!(
        b2.device_ptr(),
        ptr1,
        "pool must reuse exact VRAM address after completion event"
    );
    assert_eq!(pool.stats().cache_hits, 1);
    assert_eq!(pool.stats().cache_misses, 1);

    // Budget cap enforcement: 512 B is in use, requesting 2048 B exceeds 2048 B hard cap!
    let oom = pool.alloc_zeros::<f32>(512, &stream);
    assert!(
        matches!(oom, Err(FerrumError::InvalidInput { .. })),
        "pool must enforce max_budget_bytes cap and reject over-budget allocation"
    );

    pool.release(b2, &stream).expect("release b2");
    stream.synchronize().expect("sync before pool drop");
}
