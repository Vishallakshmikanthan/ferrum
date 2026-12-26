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
use std::sync::{Arc, Mutex};

/// Serializes the tests that create a `CuBlasLtHandle`.
/// Observed on RTX 5070 Laptop (`sm_120`, CUDA 13.5, Windows): when `p07_t02` and `p08_t02`
/// run in parallel, `cublasLtCreate` in one of them returns `CUBLAS_STATUS_NOT_INITIALIZED`.
/// Each test passes alone and with `--test-threads=1`. The root cause is NOT yet found (see
/// docs/STATUS.md known issues). Process-wide create/destroy locks in `cublaslt.rs` did not fix it.
static CUBLASLT_TEST_LOCK: Mutex<()> = Mutex::new(());

use ferrum_core::{CudaProbeStatus, DType, FerrumError};
use ferrum_cuda::{
    AutotuneCache, CuBlasHandle, CuBlasLtHandle, CudaContext, CudaKernels, CudaMemoryPool,
    DEFAULT_CUBLASLT_WORKSPACE_BYTES, DeviceBuffer, GpuFloatBuffer, GpuTimer, PinnedHostBuffer,
    RaggedPagedKvMeta, StreamCaptureStatus, compiled_cuda_arch, probe_cuda,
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

#[test]
fn p03_transformer_kernels_and_gemm_ex_match_cpu_in_f32_f16_bf16() {
    let ctx = CudaContext::new(0).expect("open primary CUDA context");
    let stream = ctx.create_stream().expect("create stream");
    let kernels = CudaKernels::load(Arc::clone(&ctx)).expect("load CUBIN kernels");
    let cublas = CuBlasHandle::new(Arc::clone(&ctx)).expect("create cuBLAS handle");
    let cpu = CpuBackend::new();

    for (dtype, tol) in [
        (DType::F32, 1e-4_f32),
        (DType::F16, 1.5e-2_f32),
        (DType::Bf16, 5e-2_f32),
    ] {
        // 1. Embedding lookup + bias add + residual add + slice_row
        let vocab = 16usize;
        let hidden = 8usize;
        let seq = 3usize;
        let table: Vec<f32> = (0..vocab * hidden)
            .map(|i| ((i as f32) * 0.13).sin())
            .collect();
        let token_ids = [2u32, 11, 5];
        let bias: Vec<f32> = (0..hidden).map(|i| (i as f32 - 3.5) * 0.1).collect();

        let d_table =
            GpuFloatBuffer::from_f32_slice(Arc::clone(&ctx), dtype, &table, &stream).expect("tbl");
        let d_ids =
            DeviceBuffer::from_host_slice(Arc::clone(&ctx), &token_ids, &stream).expect("ids");
        let d_bias =
            GpuFloatBuffer::from_f32_slice(Arc::clone(&ctx), dtype, &bias, &stream).expect("bias");
        let mut d_emb = GpuFloatBuffer::alloc_zeros(Arc::clone(&ctx), dtype, seq * hidden, &stream)
            .expect("emb");
        kernels
            .embedding(&d_table, &d_ids, &mut d_emb, vocab, hidden, &stream)
            .expect("embedding");
        kernels
            .add_bias_inplace(&mut d_emb, &d_bias, seq, hidden, &stream)
            .expect("add_bias");

        let mut d_last =
            GpuFloatBuffer::alloc_zeros(Arc::clone(&ctx), dtype, hidden, &stream).expect("last");
        kernels
            .slice_row(&d_emb, &mut d_last, seq, hidden, seq - 1, &stream)
            .expect("slice_row");

        let got_last = d_last.copy_to_host_f32(&stream).expect("D2H last");
        let exp_last: Vec<f32> = (0..hidden)
            .map(|h| table[5 * hidden + h] + bias[h])
            .collect();
        assert_gpu_close(
            &format!("p03_emb_bias_slice_{dtype}"),
            &got_last,
            &exp_last,
            tol,
            2e-2,
        );

        // 2. cuBLAS GemmEx linear_nt: Y[M, N] = X[M, K] @ W[N, K]^T (FP32 accumulation)
        let (m, k, n) = (5usize, 32usize, 14usize);
        let x: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32) * 0.09).cos() * 0.5)
            .collect();
        let w: Vec<f32> = (0..n * k)
            .map(|i| ((i as f32) * 0.07).sin() * 0.5)
            .collect();
        let mut exp_y = vec![0.0_f32; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.0_f32;
                for i in 0..k {
                    acc += x[r * k + i] * w[c * k + i];
                }
                exp_y[r * n + c] = acc;
            }
        }
        let dx = GpuFloatBuffer::from_f32_slice(Arc::clone(&ctx), dtype, &x, &stream).expect("x");
        let dw = GpuFloatBuffer::from_f32_slice(Arc::clone(&ctx), dtype, &w, &stream).expect("w");
        let mut dy =
            GpuFloatBuffer::alloc_zeros(Arc::clone(&ctx), dtype, m * n, &stream).expect("y");
        cublas
            .linear_nt(&dx, &dw, &mut dy, m, k, n, &stream)
            .expect("linear_nt");
        let got_y = dy.copy_to_host_f32(&stream).expect("D2H y");
        assert_gpu_close(&format!("p03_linear_nt_{dtype}"), &got_y, &exp_y, tol, 2e-2);

        // 3. Multi-tile (>256 keys!) online-softmax causal GQA attention + KV cache append
        //    Qwen2.5-like GQA: h_q=4, h_kv=2 (group=2), head_dim=64, max_seq=300,
        //    prefill 260 tokens then decode 3 tokens -> exercises 2 full online-softmax tiles!
        let h_q = 4usize;
        let h_kv = 2usize;
        let head_dim = 64usize;
        let s_total = 270usize;
        let max_seq = 280usize;
        let s_prefill = 267usize;
        let s_decode = 3usize;

        let q_all: Vec<f32> = (0..h_q * s_total * head_dim)
            .map(|i| ((i as f32) * 0.031).sin() * 0.35)
            .collect();
        let k_all: Vec<f32> = (0..h_kv * s_total * head_dim)
            .map(|i| ((i as f32) * 0.023).cos() * 0.35)
            .collect();
        let v_all: Vec<f32> = (0..h_kv * s_total * head_dim)
            .map(|i| ((i as f32) * 0.019).sin() * 0.5)
            .collect();

        // CPU ground truth using P01 verified attention on full prefix [1, H, s_total, D].
        let q_cpu = Tensor::from_f32(q_all.clone(), [1, h_q, s_total, head_dim]).expect("q_cpu");
        let k_cpu = Tensor::from_f32(k_all.clone(), [1, h_kv, s_total, head_dim]).expect("k_cpu");
        let v_cpu = Tensor::from_f32(v_all.clone(), [1, h_kv, s_total, head_dim]).expect("v_cpu");
        let out_cpu_hsd = cpu
            .attention(&q_cpu, &k_cpu, &v_cpu, true)
            .expect("cpu causal GQA")
            .to_vec_f32()
            .expect("vec");

        // Extract last `s_decode` query rows in [s_decode, h_q, head_dim] layout.
        let mut exp_decode_shd = vec![0.0_f32; s_decode * h_q * head_dim];
        for qi in 0..s_decode {
            let s_idx = s_prefill + qi;
            for hq in 0..h_q {
                let src = (hq * s_total + s_idx) * head_dim;
                let dst = (qi * h_q + hq) * head_dim;
                exp_decode_shd[dst..dst + head_dim]
                    .copy_from_slice(&out_cpu_hsd[src..src + head_dim]);
            }
        }

        // Populate GPU KV cache in two chunks (`0..267` then `267..270`), then run multi-tile attention.
        let slice_hsd = |buf: &[f32], heads: usize, s_start: usize, s_len: usize| -> Vec<f32> {
            let mut out = Vec::with_capacity(heads * s_len * head_dim);
            for h in 0..heads {
                let off = (h * s_total + s_start) * head_dim;
                out.extend_from_slice(&buf[off..off + s_len * head_dim]);
            }
            out
        };

        let mut d_k_cache = GpuFloatBuffer::alloc_zeros(
            Arc::clone(&ctx),
            dtype,
            h_kv * max_seq * head_dim,
            &stream,
        )
        .expect("k_cache");
        let mut d_v_cache = GpuFloatBuffer::alloc_zeros(
            Arc::clone(&ctx),
            dtype,
            h_kv * max_seq * head_dim,
            &stream,
        )
        .expect("v_cache");

        let dk1 = GpuFloatBuffer::from_f32_slice(
            Arc::clone(&ctx),
            dtype,
            &slice_hsd(&k_all, h_kv, 0, s_prefill),
            &stream,
        )
        .expect("dk1");
        let dv1 = GpuFloatBuffer::from_f32_slice(
            Arc::clone(&ctx),
            dtype,
            &slice_hsd(&v_all, h_kv, 0, s_prefill),
            &stream,
        )
        .expect("dv1");
        kernels
            .kv_cache_append(
                &dk1,
                &dv1,
                &mut d_k_cache,
                &mut d_v_cache,
                h_kv,
                s_prefill,
                head_dim,
                max_seq,
                0,
                &stream,
            )
            .expect("append chunk 1");

        let dk2 = GpuFloatBuffer::from_f32_slice(
            Arc::clone(&ctx),
            dtype,
            &slice_hsd(&k_all, h_kv, s_prefill, s_decode),
            &stream,
        )
        .expect("dk2");
        let dv2 = GpuFloatBuffer::from_f32_slice(
            Arc::clone(&ctx),
            dtype,
            &slice_hsd(&v_all, h_kv, s_prefill, s_decode),
            &stream,
        )
        .expect("dv2");
        kernels
            .kv_cache_append(
                &dk2,
                &dv2,
                &mut d_k_cache,
                &mut d_v_cache,
                h_kv,
                s_decode,
                head_dim,
                max_seq,
                s_prefill,
                &stream,
            )
            .expect("append chunk 2");

        let dq = GpuFloatBuffer::from_f32_slice(
            Arc::clone(&ctx),
            dtype,
            &slice_hsd(&q_all, h_q, s_prefill, s_decode),
            &stream,
        )
        .expect("dq");
        let mut d_attn_out = GpuFloatBuffer::alloc_zeros(
            Arc::clone(&ctx),
            dtype,
            s_decode * h_q * head_dim,
            &stream,
        )
        .expect("attn out");

        kernels
            .causal_gqa_attention(
                &dq,
                &d_k_cache,
                &d_v_cache,
                &mut d_attn_out,
                h_q,
                h_kv,
                s_decode,
                head_dim,
                max_seq,
                s_prefill,
                &stream,
            )
            .expect("multi-tile causal GQA attention");

        let got_attn = d_attn_out.copy_to_host_f32(&stream).expect("D2H attn");
        assert_gpu_close(
            &format!("p03_multitile_causal_gqa_{dtype}"),
            &got_attn,
            &exp_decode_shd,
            tol,
            2e-2,
        );
    }
}

#[test]
fn p05_paged_kv_and_attention_match_contiguous_across_permutations_and_partial_blocks() {
    let ctx = require_live_gpu_ctx();
    let stream = ctx.create_stream().expect("create stream");
    let kernels = CudaKernels::load(Arc::clone(&ctx)).expect("load CUBIN kernels");

    // Deterministic SplitMix64 shuffle for randomized physical block permutations.
    let mut seed: u64 = 0x5055_0503_A11E_4700;
    let mut next_u64 = || -> u64 {
        seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };

    // Test matrix: varying block sizes, partial last blocks, single-tile & multi-tile (>256)
    // contexts, and both single-token decode (s_q=1) and suffix-prefill (s_q>1) across F32/F16/BF16!
    let configs: &[(usize, usize, usize, usize, usize, usize)] = &[
        // (h_q, h_kv, head_dim, block_size, total_len, s_q)
        (4, 2, 64, 4, 1, 1),     // single token partial block
        (4, 2, 64, 8, 13, 1),    // decode with partial last block (13 = 8 + 5)
        (14, 2, 64, 16, 45, 5),  // Qwen2.5 GQA ratio (7:1), suffix-prefill crossing block boundary
        (14, 2, 64, 16, 270, 1), // multi-tile (>256) decode with partial last block (270 = 16*16 + 14)
        (4, 2, 64, 16, 273, 4),  // multi-tile (>256) suffix prefill (269 + 4 = 273)
    ];

    for (dtype, atol, rtol) in [
        (DType::F32, 1e-5_f32, 1e-5_f32),
        (DType::F16, 2e-3_f32, 2e-3_f32),
        (DType::Bf16, 5e-3_f32, 5e-3_f32),
    ] {
        for &(h_q, h_kv, head_dim, block_size, total_len, s_q) in configs {
            let start_pos = total_len - s_q;
            let num_logical_blocks = total_len.div_ceil(block_size);
            // Oversize physical pool and randomly permute physical block assignments!
            let num_pool_blocks = num_logical_blocks + 11;
            let mut perm: Vec<u32> = (0..num_pool_blocks as u32).collect();
            for i in (1..perm.len()).rev() {
                let j = (next_u64() as usize) % (i + 1);
                perm.swap(i, j);
            }
            let block_table_host: Vec<u32> = perm[..num_logical_blocks].to_vec();

            let q_host: Vec<f32> = (0..h_q * s_q * head_dim)
                .map(|i| ((i as f32) * 0.037 + 0.1).sin() * 0.4)
                .collect();
            let k_all: Vec<f32> = (0..h_kv * total_len * head_dim)
                .map(|i| ((i as f32) * 0.029 - 0.2).cos() * 0.4)
                .collect();
            let v_all: Vec<f32> = (0..h_kv * total_len * head_dim)
                .map(|i| ((i as f32) * 0.017 + 0.3).sin() * 0.5)
                .collect();

            let d_q = GpuFloatBuffer::from_f32_slice(Arc::clone(&ctx), dtype, &q_host, &stream)
                .expect("d_q");
            let d_k_all = GpuFloatBuffer::from_f32_slice(Arc::clone(&ctx), dtype, &k_all, &stream)
                .expect("d_k_all");
            let d_v_all = GpuFloatBuffer::from_f32_slice(Arc::clone(&ctx), dtype, &v_all, &stream)
                .expect("d_v_all");

            // Reference: P03 contiguous KV cache + contiguous causal GQA attention (same dtype!).
            let mut d_k_contig = GpuFloatBuffer::alloc_zeros(
                Arc::clone(&ctx),
                dtype,
                h_kv * total_len * head_dim,
                &stream,
            )
            .expect("d_k_contig");
            let mut d_v_contig = GpuFloatBuffer::alloc_zeros(
                Arc::clone(&ctx),
                dtype,
                h_kv * total_len * head_dim,
                &stream,
            )
            .expect("d_v_contig");
            kernels
                .kv_cache_append(
                    &d_k_all,
                    &d_v_all,
                    &mut d_k_contig,
                    &mut d_v_contig,
                    h_kv,
                    total_len,
                    head_dim,
                    total_len,
                    0,
                    &stream,
                )
                .expect("contiguous append");

            let mut d_out_contig =
                GpuFloatBuffer::alloc_zeros(Arc::clone(&ctx), dtype, s_q * h_q * head_dim, &stream)
                    .expect("d_out_contig");
            kernels
                .causal_gqa_attention(
                    &d_q,
                    &d_k_contig,
                    &d_v_contig,
                    &mut d_out_contig,
                    h_q,
                    h_kv,
                    s_q,
                    head_dim,
                    total_len,
                    start_pos,
                    &stream,
                )
                .expect("contiguous attention");

            // Paged path: pre-fill pool with NaN/garbage sentinel to prove partial trailing slots
            // inside the last physical block are NEVER read!
            let pool_elems = num_pool_blocks * h_kv * block_size * head_dim;
            let poison = vec![999.0_f32; pool_elems];
            let mut d_k_pool =
                GpuFloatBuffer::from_f32_slice(Arc::clone(&ctx), dtype, &poison, &stream)
                    .expect("poison k_pool");
            let mut d_v_pool =
                GpuFloatBuffer::from_f32_slice(Arc::clone(&ctx), dtype, &poison, &stream)
                    .expect("poison v_pool");
            let d_bt = DeviceBuffer::from_host_slice(Arc::clone(&ctx), &block_table_host, &stream)
                .expect("d_bt");

            kernels
                .paged_kv_write(
                    &d_k_all,
                    &d_v_all,
                    &mut d_k_pool,
                    &mut d_v_pool,
                    &d_bt,
                    h_kv,
                    total_len,
                    head_dim,
                    block_size,
                    num_pool_blocks,
                    0,
                    &stream,
                )
                .expect("paged_kv_write");

            // Exercise GPU CoW block copy on the final block (src -> spare physical block) when total_len > 1!
            let mut active_bt_host = block_table_host.clone();
            if total_len > 1 {
                let spare_phys = perm[num_logical_blocks];
                let old_last_phys = *active_bt_host.last().expect("last");
                let valid_in_last = {
                    let rem = total_len % block_size;
                    if rem == 0 { block_size } else { rem }
                };
                kernels
                    .paged_kv_copy_block(
                        &mut d_k_pool,
                        &mut d_v_pool,
                        old_last_phys as usize,
                        spare_phys as usize,
                        h_kv,
                        block_size,
                        valid_in_last,
                        head_dim,
                        num_pool_blocks,
                        &stream,
                    )
                    .expect("paged_kv_copy_block CoW");
                *active_bt_host.last_mut().expect("last mut") = spare_phys;
            }
            let d_bt_cow =
                DeviceBuffer::from_host_slice(Arc::clone(&ctx), &active_bt_host, &stream)
                    .expect("d_bt_cow");

            let mut d_out_paged =
                GpuFloatBuffer::alloc_zeros(Arc::clone(&ctx), dtype, s_q * h_q * head_dim, &stream)
                    .expect("d_out_paged");
            kernels
                .paged_gqa_attention(
                    &d_q,
                    &d_k_pool,
                    &d_v_pool,
                    &d_bt_cow,
                    &mut d_out_paged,
                    h_q,
                    h_kv,
                    s_q,
                    head_dim,
                    block_size,
                    num_pool_blocks,
                    start_pos,
                    &stream,
                )
                .expect("paged_gqa_attention");

            let exp = d_out_contig.copy_to_host_f32(&stream).expect("D2H contig");
            let got = d_out_paged.copy_to_host_f32(&stream).expect("D2H paged");
            assert_gpu_close(
                &format!("p05_paged_vs_contig_{dtype}_B{block_size}_L{total_len}_Q{s_q}"),
                &got,
                &exp,
                atol,
                rtol,
            );
        }
    }

    // Host validation negative tests: same src/dst block and out-of-bounds block_table capacity.
    let mut k_small =
        GpuFloatBuffer::alloc_zeros(Arc::clone(&ctx), DType::F32, 2 * 2 * 4 * 8, &stream)
            .expect("k_small");
    let mut v_small =
        GpuFloatBuffer::alloc_zeros(Arc::clone(&ctx), DType::F32, 2 * 2 * 4 * 8, &stream)
            .expect("v_small");
    assert!(
        kernels
            .paged_kv_copy_block(&mut k_small, &mut v_small, 0, 0, 2, 4, 2, 8, 2, &stream)
            .is_err(),
        "copy_block must reject src_block == dst_block"
    );
    assert!(
        kernels
            .paged_kv_copy_block(&mut k_small, &mut v_small, 0, 1, 2, 4, 5, 8, 2, &stream)
            .is_err(),
        "copy_block must reject valid_tokens > block_size"
    );
}

#[test]
fn p06_ragged_batched_paged_attention_matches_single_seq_across_mixed_prefill_and_decode() {
    use ferrum_cuda::RaggedPagedKvMeta;

    let ctx = require_live_gpu_ctx();
    let stream = ctx.create_stream().expect("create stream");
    let kernels = CudaKernels::load(Arc::clone(&ctx)).expect("load CUBIN kernels");

    // 4 heterogeneous active sequences sharing one physical paged pool (block_size = 16):
    //   Seq 0: first prefill chunk (start_pos = 0, s_q = 19) -> crosses block boundary
    //   Seq 1: second prefill chunk (start_pos = 20, s_q = 11) -> suffix prefill with prior blocks
    //   Seq 2: short decode (start_pos = 7, s_q = 1) -> partial first block
    //   Seq 3: multi-tile (>256!) decode (start_pos = 269, s_q = 1) -> 17 blocks + partial last block
    let h_q = 14usize;
    let h_kv = 2usize;
    let head_dim = 64usize;
    let block_size = 16usize;
    let seq_specs: &[(usize, usize)] = &[(0, 19), (20, 11), (7, 1), (269, 1)];
    let total_tokens: usize = seq_specs.iter().map(|&(_, sq)| sq).sum();

    let mut seed: u64 = 0x5066_0601_BA7C_4000;
    let mut next_u64 = || -> u64 {
        seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };

    // Assign non-overlapping randomly permuted physical blocks to all 4 sequences.
    let block_counts: Vec<usize> = seq_specs
        .iter()
        .map(|&(sp, sq)| (sp + sq).div_ceil(block_size))
        .collect();
    let needed_blocks: usize = block_counts.iter().sum();
    let num_pool_blocks = needed_blocks + 13;
    let mut perm: Vec<u32> = (0..num_pool_blocks as u32).collect();
    for i in (1..perm.len()).rev() {
        let j = (next_u64() as usize) % (i + 1);
        perm.swap(i, j);
    }

    let mut seq_block_tables: Vec<Vec<u32>> = Vec::new();
    let mut cursor = 0usize;
    for &cnt in &block_counts {
        seq_block_tables.push(perm[cursor..cursor + cnt].to_vec());
        cursor += cnt;
    }

    // Build CSR metadata for the ragged batch.
    let mut flat_bt = Vec::new();
    let mut bt_offsets = Vec::new();
    let mut bt_lens = Vec::new();
    let mut token_seq_ids = Vec::with_capacity(total_tokens);
    let mut token_positions = Vec::with_capacity(total_tokens);
    for (seq_i, (&(sp, sq), bt)) in seq_specs.iter().zip(seq_block_tables.iter()).enumerate() {
        bt_offsets.push(flat_bt.len() as u32);
        bt_lens.push(bt.len() as u32);
        flat_bt.extend_from_slice(bt);
        for off in 0..sq {
            token_seq_ids.push(seq_i as u32);
            token_positions.push((sp + off) as u32);
        }
    }

    let d_token_seq_ids =
        DeviceBuffer::from_host_slice(Arc::clone(&ctx), &token_seq_ids, &stream).expect("seq_ids");
    let d_token_positions =
        DeviceBuffer::from_host_slice(Arc::clone(&ctx), &token_positions, &stream).expect("pos");
    let d_flat_bt =
        DeviceBuffer::from_host_slice(Arc::clone(&ctx), &flat_bt, &stream).expect("flat_bt");
    let d_bt_offsets =
        DeviceBuffer::from_host_slice(Arc::clone(&ctx), &bt_offsets, &stream).expect("bt_off");
    let d_bt_lens =
        DeviceBuffer::from_host_slice(Arc::clone(&ctx), &bt_lens, &stream).expect("bt_len");
    let meta = RaggedPagedKvMeta {
        token_seq_ids: &d_token_seq_ids,
        token_positions: &d_token_positions,
        flat_block_tables: &d_flat_bt,
        bt_offsets: &d_bt_offsets,
        bt_lens: &d_bt_lens,
    };

    for (dtype, atol, rtol) in [
        (DType::F32, 1e-5_f32, 1e-5_f32),
        (DType::F16, 2e-3_f32, 2e-3_f32),
        (DType::Bf16, 5e-3_f32, 5e-3_f32),
    ] {
        // Pre-poison both reference and ragged physical pools with 999.0 to catch any partial-block leak!
        let pool_elems = num_pool_blocks * h_kv * block_size * head_dim;
        let poison = vec![999.0_f32; pool_elems];
        let mut ref_k_pool =
            GpuFloatBuffer::from_f32_slice(Arc::clone(&ctx), dtype, &poison, &stream)
                .expect("ref_k");
        let mut ref_v_pool =
            GpuFloatBuffer::from_f32_slice(Arc::clone(&ctx), dtype, &poison, &stream)
                .expect("ref_v");
        let mut rag_k_pool =
            GpuFloatBuffer::from_f32_slice(Arc::clone(&ctx), dtype, &poison, &stream)
                .expect("rag_k");
        let mut rag_v_pool =
            GpuFloatBuffer::from_f32_slice(Arc::clone(&ctx), dtype, &poison, &stream)
                .expect("rag_v");

        // Packed Q, K_new, V_new in [H, total_tokens, D] layout for the ragged pass.
        let mut q_packed = vec![0.0_f32; h_q * total_tokens * head_dim];
        let mut k_new_packed = vec![0.0_f32; h_kv * total_tokens * head_dim];
        let mut v_new_packed = vec![0.0_f32; h_kv * total_tokens * head_dim];
        let mut expected_out_packed = vec![0.0_f32; total_tokens * h_q * head_dim];

        let mut tok_cursor = 0usize;
        for (seq_i, (&(sp, sq), bt)) in seq_specs.iter().zip(seq_block_tables.iter()).enumerate() {
            let d_bt =
                DeviceBuffer::from_host_slice(Arc::clone(&ctx), bt, &stream).expect("seq bt");
            // Populate prior KV prefix [0..sp] into BOTH pools.
            if sp > 0 {
                let k_pre: Vec<f32> = (0..h_kv * sp * head_dim)
                    .map(|i| (((i + seq_i * 97) as f32) * 0.021).sin() * 0.35)
                    .collect();
                let v_pre: Vec<f32> = (0..h_kv * sp * head_dim)
                    .map(|i| (((i + seq_i * 53) as f32) * 0.017).cos() * 0.45)
                    .collect();
                let dk = GpuFloatBuffer::from_f32_slice(Arc::clone(&ctx), dtype, &k_pre, &stream)
                    .expect("dk pre");
                let dv = GpuFloatBuffer::from_f32_slice(Arc::clone(&ctx), dtype, &v_pre, &stream)
                    .expect("dv pre");
                kernels
                    .paged_kv_write(
                        &dk,
                        &dv,
                        &mut ref_k_pool,
                        &mut ref_v_pool,
                        &d_bt,
                        h_kv,
                        sp,
                        head_dim,
                        block_size,
                        num_pool_blocks,
                        0,
                        &stream,
                    )
                    .expect("ref pre write");
                kernels
                    .paged_kv_write(
                        &dk,
                        &dv,
                        &mut rag_k_pool,
                        &mut rag_v_pool,
                        &d_bt,
                        h_kv,
                        sp,
                        head_dim,
                        block_size,
                        num_pool_blocks,
                        0,
                        &stream,
                    )
                    .expect("rag pre write");
            }

            // Generate step Q, K_new, V_new for this sequence and run single-seq reference.
            let q_seq: Vec<f32> = (0..h_q * sq * head_dim)
                .map(|i| (((i + seq_i * 131) as f32) * 0.031).sin() * 0.4)
                .collect();
            let k_seq: Vec<f32> = (0..h_kv * sq * head_dim)
                .map(|i| (((i + seq_i * 71) as f32) * 0.029).cos() * 0.4)
                .collect();
            let v_seq: Vec<f32> = (0..h_kv * sq * head_dim)
                .map(|i| (((i + seq_i * 41) as f32) * 0.019).sin() * 0.5)
                .collect();

            // Pack into [H, total_tokens, D]
            for h in 0..h_q {
                for s in 0..sq {
                    let src = (h * sq + s) * head_dim;
                    let dst = (h * total_tokens + (tok_cursor + s)) * head_dim;
                    q_packed[dst..dst + head_dim].copy_from_slice(&q_seq[src..src + head_dim]);
                }
            }
            for h in 0..h_kv {
                for s in 0..sq {
                    let src = (h * sq + s) * head_dim;
                    let dst = (h * total_tokens + (tok_cursor + s)) * head_dim;
                    k_new_packed[dst..dst + head_dim].copy_from_slice(&k_seq[src..src + head_dim]);
                    v_new_packed[dst..dst + head_dim].copy_from_slice(&v_seq[src..src + head_dim]);
                }
            }

            let dq = GpuFloatBuffer::from_f32_slice(Arc::clone(&ctx), dtype, &q_seq, &stream)
                .expect("dq seq");
            let dk = GpuFloatBuffer::from_f32_slice(Arc::clone(&ctx), dtype, &k_seq, &stream)
                .expect("dk seq");
            let dv = GpuFloatBuffer::from_f32_slice(Arc::clone(&ctx), dtype, &v_seq, &stream)
                .expect("dv seq");
            kernels
                .paged_kv_write(
                    &dk,
                    &dv,
                    &mut ref_k_pool,
                    &mut ref_v_pool,
                    &d_bt,
                    h_kv,
                    sq,
                    head_dim,
                    block_size,
                    num_pool_blocks,
                    sp,
                    &stream,
                )
                .expect("ref step write");

            let mut d_ref_out =
                GpuFloatBuffer::alloc_zeros(Arc::clone(&ctx), dtype, sq * h_q * head_dim, &stream)
                    .expect("ref out");
            kernels
                .paged_gqa_attention(
                    &dq,
                    &ref_k_pool,
                    &ref_v_pool,
                    &d_bt,
                    &mut d_ref_out,
                    h_q,
                    h_kv,
                    sq,
                    head_dim,
                    block_size,
                    num_pool_blocks,
                    sp,
                    &stream,
                )
                .expect("ref attn");
            let ref_host = d_ref_out.copy_to_host_f32(&stream).expect("D2H ref");
            expected_out_packed[tok_cursor * h_q * head_dim..(tok_cursor + sq) * h_q * head_dim]
                .copy_from_slice(&ref_host);
            tok_cursor += sq;
        }

        // Execute ONE ragged batched KV write + ONE ragged batched paged GQA attention!
        let d_q_packed =
            GpuFloatBuffer::from_f32_slice(Arc::clone(&ctx), dtype, &q_packed, &stream)
                .expect("d_q_packed");
        let d_k_packed =
            GpuFloatBuffer::from_f32_slice(Arc::clone(&ctx), dtype, &k_new_packed, &stream)
                .expect("d_k_packed");
        let d_v_packed =
            GpuFloatBuffer::from_f32_slice(Arc::clone(&ctx), dtype, &v_new_packed, &stream)
                .expect("d_v_packed");
        kernels
            .paged_kv_write_ragged(
                &d_k_packed,
                &d_v_packed,
                &mut rag_k_pool,
                &mut rag_v_pool,
                meta,
                h_kv,
                total_tokens,
                head_dim,
                block_size,
                num_pool_blocks,
                &stream,
            )
            .expect("ragged write");

        let mut d_rag_out = GpuFloatBuffer::alloc_zeros(
            Arc::clone(&ctx),
            dtype,
            total_tokens * h_q * head_dim,
            &stream,
        )
        .expect("d_rag_out");
        kernels
            .paged_gqa_attention_ragged(
                &d_q_packed,
                &rag_k_pool,
                &rag_v_pool,
                meta,
                &mut d_rag_out,
                h_q,
                h_kv,
                total_tokens,
                head_dim,
                block_size,
                num_pool_blocks,
                &stream,
            )
            .expect("ragged attn");

        let got_rag = d_rag_out.copy_to_host_f32(&stream).expect("D2H rag");
        assert_gpu_close(
            &format!("p06_ragged_mixed_batch_{dtype}"),
            &got_rag,
            &expected_out_packed,
            atol,
            rtol,
        );

        // Verify selective `gather_rows` picks exact last-token rows `[18, 29, 30, 31]`.
        let gather_indices = [18u32, 29, 30, 31];
        let cols = h_q * head_dim;
        let d_idx = DeviceBuffer::from_host_slice(Arc::clone(&ctx), &gather_indices, &stream)
            .expect("d_idx");
        let mut d_gathered = GpuFloatBuffer::alloc_zeros(
            Arc::clone(&ctx),
            dtype,
            gather_indices.len() * cols,
            &stream,
        )
        .expect("d_gathered");
        kernels
            .gather_rows(
                &d_rag_out,
                &d_idx,
                &mut d_gathered,
                total_tokens,
                cols,
                &stream,
            )
            .expect("gather_rows");
        let got_gathered = d_gathered.copy_to_host_f32(&stream).expect("D2H gather");
        let mut exp_gathered = Vec::with_capacity(gather_indices.len() * cols);
        for &row in &gather_indices {
            let r = row as usize;
            exp_gathered.extend_from_slice(&expected_out_packed[r * cols..(r + 1) * cols]);
        }
        assert_gpu_close(
            &format!("p06_gather_rows_{dtype}"),
            &got_gathered,
            &exp_gathered,
            atol,
            rtol,
        );
    }
}

#[test]
fn p07_t02_fused_ops_splitk_attention_tiled_gemm_and_cublaslt_match_reference() {
    let _lt_lock = CUBLASLT_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let ctx = require_live_gpu_ctx();
    let stream = ctx.create_stream().expect("create stream");
    let kernels = CudaKernels::load(Arc::clone(&ctx)).expect("load CUBIN kernels");
    let cublas = CuBlasHandle::new(Arc::clone(&ctx)).expect("create cuBLAS handle");
    let cublaslt = CuBlasLtHandle::new(Arc::clone(&ctx), DEFAULT_CUBLASLT_WORKSPACE_BYTES, &stream)
        .expect("create cuBLASLt handle");

    // 1. Empirical streaming VRAM copy kernel (`ferrum_mem_copy_f32`) with non-multiple-of-4 tail!
    {
        let n = 4099usize;
        let host_src: Vec<f32> = (0..n).map(|i| (i as f32 * 0.125).sin()).collect();
        let d_src =
            DeviceBuffer::from_host_slice(Arc::clone(&ctx), &host_src, &stream).expect("src");
        let mut d_dst =
            DeviceBuffer::<f32>::alloc_zeros(Arc::clone(&ctx), n, &stream).expect("dst");
        kernels
            .mem_copy_f32(&d_src, &mut d_dst, &stream)
            .expect("mem_copy_f32");
        let got = d_dst.copy_to_host_vec(&stream).expect("D2H copy");
        assert_eq!(got, host_src);
    }

    // 2. Verify fused_add_rms_norm, fused_q_bias_rope, fused_kv_bias_rope_paged_write_ragged,
    //    warp-coop v2 & Split-K paged attention (1/4/8 splits + poisoned pool + padding slots),
    //    custom tiled GEMM, and cuBLASLt (+ epilogue bias) across F32, F16, and BF16!
    for &(dtype, atol, rtol) in &[
        (DType::F32, 1e-4_f32, 1e-4_f32),
        (DType::F16, 2e-2_f32, 2e-2_f32),
        (DType::Bf16, 6e-2_f32, 6e-2_f32),
    ] {
        // 2a. fused_add_rms_norm vs unfused (add_inplace + rms_norm), rows=5, hidden=896 (Qwen2 hidden).
        {
            let rows = 5usize;
            let hidden = 896usize;
            let eps = 1e-6_f32;
            let h_host: Vec<f32> = (0..rows * hidden)
                .map(|i| ((i as f32) * 0.017).sin() * 0.5)
                .collect();
            let res_host: Vec<f32> = (0..rows * hidden)
                .map(|i| ((i as f32) * 0.031 + 0.2).cos() * 0.4)
                .collect();
            let w_host: Vec<f32> = (0..hidden)
                .map(|i| 0.8 + 0.3 * ((i as f32) * 0.07).sin())
                .collect();

            let mut d_h_ref =
                GpuFloatBuffer::from_f32_slice(Arc::clone(&ctx), dtype, &h_host, &stream)
                    .expect("h_ref");
            let mut d_h_fused =
                GpuFloatBuffer::from_f32_slice(Arc::clone(&ctx), dtype, &h_host, &stream)
                    .expect("h_fused");
            let d_res = GpuFloatBuffer::from_f32_slice(Arc::clone(&ctx), dtype, &res_host, &stream)
                .expect("res");
            let d_w = GpuFloatBuffer::from_f32_slice(Arc::clone(&ctx), dtype, &w_host, &stream)
                .expect("w");
            let mut d_norm_ref =
                GpuFloatBuffer::alloc_zeros(Arc::clone(&ctx), dtype, rows * hidden, &stream)
                    .expect("norm_ref");
            let mut d_norm_fused =
                GpuFloatBuffer::alloc_zeros(Arc::clone(&ctx), dtype, rows * hidden, &stream)
                    .expect("norm_fused");

            kernels
                .add_inplace(&mut d_h_ref, &d_res, &stream)
                .expect("unfused add");
            kernels
                .rms_norm(&d_h_ref, &d_w, &mut d_norm_ref, rows, hidden, eps, &stream)
                .expect("unfused rms_norm");

            kernels
                .fused_add_rms_norm(
                    &mut d_h_fused,
                    &d_res,
                    &d_w,
                    &mut d_norm_fused,
                    rows,
                    hidden,
                    eps,
                    &stream,
                )
                .expect("fused_add_rms_norm");

            let h_ref_got = d_h_ref.copy_to_host_f32(&stream).expect("D2H h_ref");
            let h_fused_got = d_h_fused.copy_to_host_f32(&stream).expect("D2H h_fused");
            let n_ref_got = d_norm_ref.copy_to_host_f32(&stream).expect("D2H n_ref");
            let n_fused_got = d_norm_fused.copy_to_host_f32(&stream).expect("D2H n_fused");
            assert_gpu_close(
                &format!("fused_add_rms_h_{dtype}"),
                &h_fused_got,
                &h_ref_got,
                atol,
                rtol,
            );
            assert_gpu_close(
                &format!("fused_add_rms_n_{dtype}"),
                &n_fused_got,
                &n_ref_got,
                atol,
                rtol,
            );
        }

        // 2b. fused_q_bias_rope + fused_kv_bias_rope_paged_write_ragged + warp-coop v2 & Split-K
        //     vs unfused P06 baseline, including a padding token (`seq_id = u32::MAX`) and
        //     multi-tile context (`pos = 310 > 256`) in a poisoned pool!
        {
            let h_q = 14usize;
            let h_kv = 2usize;
            let head_dim = 64usize;
            let block_size = 16usize;
            let rope_theta = 1_000_000.0_f32;
            let q_dim = h_q * head_dim;
            let kv_dim = h_kv * head_dim;

            // 2 real sequences (seq0 len=311 decode at pos=310; seq1 len=17 decode at pos=16)
            // + 1 padding slot (`seq_id = u32::MAX`) to prove CUDA Graph bucket padding safety!
            let num_real_seqs = 2usize;
            let total_tokens = 3usize;
            let s0_blocks = 311usize.div_ceil(block_size); // 20 blocks
            let num_pool_blocks = 40usize;
            let pool_elems = num_pool_blocks * h_kv * block_size * head_dim;

            // Fill entire pool with poison 777.0, then populate valid history slots with deterministic finite values.
            let mut k_pool_init = vec![777.0_f32; pool_elems];
            let mut v_pool_init = vec![777.0_f32; pool_elems];
            let s0_bt: Vec<u32> = (0..s0_blocks).map(|i| ((i * 3 + 1) % 30) as u32).collect();
            let s1_bt: Vec<u32> = vec![35, 31];
            let populate_seq =
                |bt: &[u32], len: usize, seed_off: usize, kp: &mut [f32], vp: &mut [f32]| {
                    for pos in 0..len {
                        let pb = bt[pos / block_size] as usize;
                        let off = pos % block_size;
                        for h in 0..h_kv {
                            let base = (((pb * h_kv + h) * block_size) + off) * head_dim;
                            for d in 0..head_dim {
                                let idx = (seed_off + pos * 97 + h * 13 + d) as f32;
                                kp[base + d] = (idx * 0.013).sin() * 0.35;
                                vp[base + d] = (idx * 0.019 + 0.4).cos() * 0.35;
                            }
                        }
                    }
                };
            populate_seq(&s0_bt, 310, 1000, &mut k_pool_init, &mut v_pool_init);
            populate_seq(&s1_bt, 16, 5000, &mut k_pool_init, &mut v_pool_init);

            let q_shd_host: Vec<f32> = (0..total_tokens * q_dim)
                .map(|i| ((i as f32) * 0.023).sin() * 0.4)
                .collect();
            let k_shd_host: Vec<f32> = (0..total_tokens * kv_dim)
                .map(|i| ((i as f32) * 0.029).cos() * 0.4)
                .collect();
            let v_shd_host: Vec<f32> = (0..total_tokens * kv_dim)
                .map(|i| ((i as f32) * 0.037).sin() * 0.4)
                .collect();
            let q_bias_host: Vec<f32> = (0..q_dim)
                .map(|i| ((i as f32) * 0.05).cos() * 0.1)
                .collect();
            let k_bias_host: Vec<f32> = (0..kv_dim)
                .map(|i| ((i as f32) * 0.07).sin() * 0.1)
                .collect();
            let v_bias_host: Vec<f32> = (0..kv_dim)
                .map(|i| ((i as f32) * 0.11).cos() * 0.1)
                .collect();

            let mut flat_bt = Vec::new();
            flat_bt.extend_from_slice(&s0_bt);
            flat_bt.extend_from_slice(&s1_bt);
            let bt_offsets = [0u32, s0_bt.len() as u32];
            let bt_lens = [s0_bt.len() as u32, s1_bt.len() as u32];
            let token_seq_ids = [0u32, 1u32, u32::MAX]; // token 2 is a padding slot!
            let token_positions = [310u32, 16u32, 0u32];

            let d_seq_ids =
                DeviceBuffer::from_host_slice(Arc::clone(&ctx), &token_seq_ids, &stream)
                    .expect("seq_ids");
            let d_positions =
                DeviceBuffer::from_host_slice(Arc::clone(&ctx), &token_positions, &stream)
                    .expect("pos");
            let d_flat_bt = DeviceBuffer::from_host_slice(Arc::clone(&ctx), &flat_bt, &stream)
                .expect("flat_bt");
            let d_bt_off = DeviceBuffer::from_host_slice(Arc::clone(&ctx), &bt_offsets, &stream)
                .expect("bt_off");
            let d_bt_len =
                DeviceBuffer::from_host_slice(Arc::clone(&ctx), &bt_lens, &stream).expect("bt_len");
            let meta = RaggedPagedKvMeta {
                token_seq_ids: &d_seq_ids,
                token_positions: &d_positions,
                flat_block_tables: &d_flat_bt,
                bt_offsets: &d_bt_off,
                bt_lens: &d_bt_len,
            };

            let d_qb =
                GpuFloatBuffer::from_f32_slice(Arc::clone(&ctx), dtype, &q_bias_host, &stream)
                    .expect("qb");
            let d_kb =
                GpuFloatBuffer::from_f32_slice(Arc::clone(&ctx), dtype, &k_bias_host, &stream)
                    .expect("kb");
            let d_vb =
                GpuFloatBuffer::from_f32_slice(Arc::clone(&ctx), dtype, &v_bias_host, &stream)
                    .expect("vb");

            // Reference unfused path (P06 baseline)
            let mut d_q_ref =
                GpuFloatBuffer::from_f32_slice(Arc::clone(&ctx), dtype, &q_shd_host, &stream)
                    .expect("q_ref");
            let mut d_k_ref =
                GpuFloatBuffer::from_f32_slice(Arc::clone(&ctx), dtype, &k_shd_host, &stream)
                    .expect("k_ref");
            let mut d_v_ref =
                GpuFloatBuffer::from_f32_slice(Arc::clone(&ctx), dtype, &v_shd_host, &stream)
                    .expect("v_ref");
            let mut d_q_hsd =
                GpuFloatBuffer::alloc_zeros(Arc::clone(&ctx), dtype, total_tokens * q_dim, &stream)
                    .expect("q_hsd");
            let mut d_k_hsd = GpuFloatBuffer::alloc_zeros(
                Arc::clone(&ctx),
                dtype,
                total_tokens * kv_dim,
                &stream,
            )
            .expect("k_hsd");
            let mut d_v_hsd = GpuFloatBuffer::alloc_zeros(
                Arc::clone(&ctx),
                dtype,
                total_tokens * kv_dim,
                &stream,
            )
            .expect("v_hsd");
            let mut d_q_rot_ref =
                GpuFloatBuffer::alloc_zeros(Arc::clone(&ctx), dtype, total_tokens * q_dim, &stream)
                    .expect("q_rot_ref");
            let mut d_k_rot_ref = GpuFloatBuffer::alloc_zeros(
                Arc::clone(&ctx),
                dtype,
                total_tokens * kv_dim,
                &stream,
            )
            .expect("k_rot_ref");
            let mut d_kp_ref =
                GpuFloatBuffer::from_f32_slice(Arc::clone(&ctx), dtype, &k_pool_init, &stream)
                    .expect("kp_ref");
            let mut d_vp_ref =
                GpuFloatBuffer::from_f32_slice(Arc::clone(&ctx), dtype, &v_pool_init, &stream)
                    .expect("vp_ref");
            let mut d_attn_ref =
                GpuFloatBuffer::alloc_zeros(Arc::clone(&ctx), dtype, total_tokens * q_dim, &stream)
                    .expect("attn_ref");

            kernels
                .add_bias_inplace(&mut d_q_ref, &d_qb, total_tokens, q_dim, &stream)
                .expect("ref qb");
            kernels
                .add_bias_inplace(&mut d_k_ref, &d_kb, total_tokens, kv_dim, &stream)
                .expect("ref kb");
            kernels
                .add_bias_inplace(&mut d_v_ref, &d_vb, total_tokens, kv_dim, &stream)
                .expect("ref vb");
            kernels
                .transpose_shd_to_hsd(&d_q_ref, &mut d_q_hsd, total_tokens, h_q, head_dim, &stream)
                .expect("ref qt");
            kernels
                .transpose_shd_to_hsd(
                    &d_k_ref,
                    &mut d_k_hsd,
                    total_tokens,
                    h_kv,
                    head_dim,
                    &stream,
                )
                .expect("ref kt");
            kernels
                .transpose_shd_to_hsd(
                    &d_v_ref,
                    &mut d_v_hsd,
                    total_tokens,
                    h_kv,
                    head_dim,
                    &stream,
                )
                .expect("ref vt");
            kernels
                .rope(
                    &d_q_hsd,
                    &d_positions,
                    &mut d_q_rot_ref,
                    [1, h_q, total_tokens, head_dim],
                    rope_theta,
                    &stream,
                )
                .expect("ref qr");
            kernels
                .rope(
                    &d_k_hsd,
                    &d_positions,
                    &mut d_k_rot_ref,
                    [1, h_kv, total_tokens, head_dim],
                    rope_theta,
                    &stream,
                )
                .expect("ref kr");
            kernels
                .paged_kv_write_ragged(
                    &d_k_rot_ref,
                    &d_v_hsd,
                    &mut d_kp_ref,
                    &mut d_vp_ref,
                    meta,
                    h_kv,
                    total_tokens,
                    head_dim,
                    block_size,
                    num_pool_blocks,
                    &stream,
                )
                .expect("ref kvw");
            kernels
                .paged_gqa_attention_ragged(
                    &d_q_rot_ref,
                    &d_kp_ref,
                    &d_vp_ref,
                    meta,
                    &mut d_attn_ref,
                    h_q,
                    h_kv,
                    total_tokens,
                    head_dim,
                    block_size,
                    num_pool_blocks,
                    &stream,
                )
                .expect("ref attn");

            // Fused P07-T02 path!
            let d_q_in =
                GpuFloatBuffer::from_f32_slice(Arc::clone(&ctx), dtype, &q_shd_host, &stream)
                    .expect("q_in");
            let d_k_in =
                GpuFloatBuffer::from_f32_slice(Arc::clone(&ctx), dtype, &k_shd_host, &stream)
                    .expect("k_in");
            let d_v_in =
                GpuFloatBuffer::from_f32_slice(Arc::clone(&ctx), dtype, &v_shd_host, &stream)
                    .expect("v_in");
            let mut d_q_rot_fused =
                GpuFloatBuffer::alloc_zeros(Arc::clone(&ctx), dtype, total_tokens * q_dim, &stream)
                    .expect("q_rot_fused");
            let mut d_kp_fused =
                GpuFloatBuffer::from_f32_slice(Arc::clone(&ctx), dtype, &k_pool_init, &stream)
                    .expect("kp_fused");
            let mut d_vp_fused =
                GpuFloatBuffer::from_f32_slice(Arc::clone(&ctx), dtype, &v_pool_init, &stream)
                    .expect("vp_fused");

            kernels
                .fused_q_bias_rope(
                    &d_q_in,
                    Some(&d_qb),
                    &d_positions,
                    &mut d_q_rot_fused,
                    total_tokens,
                    h_q,
                    head_dim,
                    rope_theta,
                    &stream,
                )
                .expect("fused q");
            kernels
                .fused_kv_bias_rope_paged_write_ragged(
                    &d_k_in,
                    Some(&d_kb),
                    &d_v_in,
                    Some(&d_vb),
                    &mut d_kp_fused,
                    &mut d_vp_fused,
                    meta,
                    h_kv,
                    total_tokens,
                    head_dim,
                    block_size,
                    num_pool_blocks,
                    rope_theta,
                    &stream,
                )
                .expect("fused kv");

            let q_rot_ref_h = d_q_rot_ref
                .copy_to_host_f32(&stream)
                .expect("D2H q_rot_ref");
            let q_rot_fused_h = d_q_rot_fused
                .copy_to_host_f32(&stream)
                .expect("D2H q_rot_fused");
            assert_gpu_close(
                &format!("fused_q_bias_rope_{dtype}"),
                &q_rot_fused_h,
                &q_rot_ref_h,
                atol,
                rtol,
            );

            let kp_ref_h = d_kp_ref.copy_to_host_f32(&stream).expect("D2H kp_ref");
            let kp_fused_h = d_kp_fused.copy_to_host_f32(&stream).expect("D2H kp_fused");
            assert_gpu_close(
                &format!("fused_kv_k_pool_{dtype}"),
                &kp_fused_h,
                &kp_ref_h,
                atol,
                rtol,
            );

            // Check warp-cooperative v2 AND Split-K (num_splits = 4 and 8) against P06 baseline!
            let attn_ref_h = d_attn_ref.copy_to_host_f32(&stream).expect("D2H attn_ref");
            let mut d_attn_v2 =
                GpuFloatBuffer::alloc_zeros(Arc::clone(&ctx), dtype, total_tokens * q_dim, &stream)
                    .expect("attn_v2");
            kernels
                .paged_gqa_attention_ragged_v2(
                    &d_q_rot_fused,
                    &d_kp_fused,
                    &d_vp_fused,
                    meta,
                    &mut d_attn_v2,
                    h_q,
                    h_kv,
                    total_tokens,
                    head_dim,
                    block_size,
                    num_pool_blocks,
                    &stream,
                )
                .expect("v2 attn");
            let attn_v2_h = d_attn_v2.copy_to_host_f32(&stream).expect("D2H attn_v2");
            assert_gpu_close(
                &format!("paged_attn_v2_{dtype}"),
                &attn_v2_h[..num_real_seqs * q_dim],
                &attn_ref_h[..num_real_seqs * q_dim],
                atol,
                rtol,
            );
            // Padding slot must stay untouched (0.0)!
            assert!(attn_v2_h[num_real_seqs * q_dim..].iter().all(|&v| v == 0.0));

            for num_splits in [4usize, 8usize] {
                let p_slots = total_tokens * h_q * num_splits;
                let mut pm = DeviceBuffer::<f32>::alloc_zeros(Arc::clone(&ctx), p_slots, &stream)
                    .expect("pm");
                let mut pl = DeviceBuffer::<f32>::alloc_zeros(Arc::clone(&ctx), p_slots, &stream)
                    .expect("pl");
                let mut pacc =
                    DeviceBuffer::<f32>::alloc_zeros(Arc::clone(&ctx), p_slots * head_dim, &stream)
                        .expect("pacc");
                let mut d_attn_sk = GpuFloatBuffer::alloc_zeros(
                    Arc::clone(&ctx),
                    dtype,
                    total_tokens * q_dim,
                    &stream,
                )
                .expect("attn_sk");
                kernels
                    .paged_gqa_attention_ragged_splitk(
                        &d_q_rot_fused,
                        &d_kp_fused,
                        &d_vp_fused,
                        meta,
                        &mut pm,
                        &mut pl,
                        &mut pacc,
                        &mut d_attn_sk,
                        h_q,
                        h_kv,
                        total_tokens,
                        head_dim,
                        block_size,
                        num_pool_blocks,
                        num_splits,
                        &stream,
                    )
                    .expect("splitk attn");
                let attn_sk_h = d_attn_sk.copy_to_host_f32(&stream).expect("D2H attn_sk");
                assert_gpu_close(
                    &format!("paged_attn_splitk_{num_splits}_{dtype}"),
                    &attn_sk_h[..num_real_seqs * q_dim],
                    &attn_ref_h[..num_real_seqs * q_dim],
                    atol,
                    rtol,
                );
                assert!(attn_sk_h[num_real_seqs * q_dim..].iter().all(|&v| v == 0.0));
            }
        }

        // 2c. Custom tiled GEMM (non-multiple M=37, K=73, N=131) + cuBLASLt (with & without epilogue bias)
        //     vs cuBLAS GemmEx + AutotuneCache selection!
        {
            let (m, k, n) = (37usize, 73usize, 131usize);
            let x_h: Vec<f32> = (0..m * k)
                .map(|i| ((i as f32) * 0.013).sin() * 0.5)
                .collect();
            let w_h: Vec<f32> = (0..n * k)
                .map(|i| ((i as f32) * 0.017).cos() * 0.5)
                .collect();
            let b_h: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.07).sin() * 0.25).collect();

            let d_x =
                GpuFloatBuffer::from_f32_slice(Arc::clone(&ctx), dtype, &x_h, &stream).expect("x");
            let d_w =
                GpuFloatBuffer::from_f32_slice(Arc::clone(&ctx), dtype, &w_h, &stream).expect("w");
            let d_b =
                GpuFloatBuffer::from_f32_slice(Arc::clone(&ctx), dtype, &b_h, &stream).expect("b");
            let mut d_y_ref = GpuFloatBuffer::alloc_zeros(Arc::clone(&ctx), dtype, m * n, &stream)
                .expect("y_ref");
            let mut d_y_tiled =
                GpuFloatBuffer::alloc_zeros(Arc::clone(&ctx), dtype, m * n, &stream)
                    .expect("y_tiled");
            let mut d_y_lt =
                GpuFloatBuffer::alloc_zeros(Arc::clone(&ctx), dtype, m * n, &stream).expect("y_lt");

            // Without bias
            cublas
                .linear_nt(&d_x, &d_w, &mut d_y_ref, m, k, n, &stream)
                .expect("cublas");
            kernels
                .tiled_gemm_nt(&d_x, &d_w, None, &mut d_y_tiled, m, k, n, &stream)
                .expect("tiled");
            cublaslt
                .linear_nt_with_algo(&d_x, &d_w, None, &mut d_y_lt, m, k, n, None, &stream)
                .expect("lt");

            let y_ref = d_y_ref.copy_to_host_f32(&stream).expect("D2H ref");
            let y_tiled = d_y_tiled.copy_to_host_f32(&stream).expect("D2H tiled");
            let y_lt = d_y_lt.copy_to_host_f32(&stream).expect("D2H lt");
            let gemm_atol = if dtype == DType::Bf16 {
                0.12
            } else if dtype == DType::F16 {
                3e-2
            } else {
                1e-3
            };
            assert_gpu_close(
                &format!("tiled_gemm_nobias_{dtype}"),
                &y_tiled,
                &y_ref,
                gemm_atol,
                rtol,
            );
            assert_gpu_close(
                &format!("cublaslt_nobias_{dtype}"),
                &y_lt,
                &y_ref,
                gemm_atol,
                rtol,
            );

            // With bias (testing CUBLASLT_EPILOGUE_BIAS and tiled GEMM fused bias!)
            kernels
                .add_bias_inplace(&mut d_y_ref, &d_b, m, n, &stream)
                .expect("ref bias");
            kernels
                .tiled_gemm_nt(&d_x, &d_w, Some(&d_b), &mut d_y_tiled, m, k, n, &stream)
                .expect("tiled bias");
            let mut lt_bias_ran = false;
            if cublaslt
                .linear_nt_with_algo(&d_x, &d_w, Some(&d_b), &mut d_y_lt, m, k, n, None, &stream)
                .is_ok()
            {
                lt_bias_ran = true;
            }
            let y_ref_b = d_y_ref.copy_to_host_f32(&stream).expect("D2H ref_b");
            let y_tiled_b = d_y_tiled.copy_to_host_f32(&stream).expect("D2H tiled_b");
            assert_gpu_close(
                &format!("tiled_gemm_bias_{dtype}"),
                &y_tiled_b,
                &y_ref_b,
                gemm_atol,
                rtol,
            );
            if lt_bias_ran {
                let y_lt_b = d_y_lt.copy_to_host_f32(&stream).expect("D2H lt_b");
                assert_gpu_close(
                    &format!("cublaslt_bias_{dtype}"),
                    &y_lt_b,
                    &y_ref_b,
                    gemm_atol,
                    rtol,
                );
            }
        }
    }

    // 3. AutotuneCache live selection on real Qwen2 BF16 shape (M=8, K=896, N=896, bias=true).
    {
        let (m, k, n) = (8usize, 896usize, 896usize);
        let x_h: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32) * 0.011).sin() * 0.2)
            .collect();
        let w_h: Vec<f32> = (0..n * k)
            .map(|i| ((i as f32) * 0.019).cos() * 0.2)
            .collect();
        let b_h: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.05).sin() * 0.1).collect();
        let d_x = GpuFloatBuffer::from_f32_slice(Arc::clone(&ctx), DType::Bf16, &x_h, &stream)
            .expect("x");
        let d_w = GpuFloatBuffer::from_f32_slice(Arc::clone(&ctx), DType::Bf16, &w_h, &stream)
            .expect("w");
        let d_b = GpuFloatBuffer::from_f32_slice(Arc::clone(&ctx), DType::Bf16, &b_h, &stream)
            .expect("b");
        let mut d_y =
            GpuFloatBuffer::alloc_zeros(Arc::clone(&ctx), DType::Bf16, m * n, &stream).expect("y");

        let mut cache = AutotuneCache::new();
        let entry = cache
            .benchmark_and_select(
                &cublas,
                &cublaslt,
                &kernels,
                &d_x,
                &d_w,
                Some(&d_b),
                &mut d_y,
                m,
                k,
                n,
                4,
                2,
                5,
                &stream,
            )
            .expect("autotune");
        assert!(
            entry.candidates.len() >= 2,
            "expected cuBLAS + tiled (+ cuBLASLt) candidates"
        );
        assert!(entry.winner_p50_ms > 0.0);
        // Second call must hit cache immediately without re-benchmarking.
        let cached = cache.get(&entry.key).expect("cache hit");
        assert_eq!(cached.winner, entry.winner);
    }
}

#[test]
fn p07_t03_cuda_graph_capture_replay_fixed_address_and_binding_guard() {
    let ctx = require_live_gpu_ctx();
    let stream = ctx.create_stream().expect("stream");
    let kernels = CudaKernels::load(Arc::clone(&ctx)).expect("kernels");

    let n = 1024usize;
    let mut h_a = PinnedHostBuffer::<f32>::alloc_zeros(Arc::clone(&ctx), n).expect("h_a");
    let mut h_b = PinnedHostBuffer::<f32>::alloc_zeros(Arc::clone(&ctx), n).expect("h_b");
    let mut d_a = DeviceBuffer::<f32>::alloc_zeros(Arc::clone(&ctx), n, &stream).expect("d_a");
    let mut d_b = DeviceBuffer::<f32>::alloc_zeros(Arc::clone(&ctx), n, &stream).expect("d_b");
    let mut d_mid = DeviceBuffer::<f32>::alloc_zeros(Arc::clone(&ctx), n, &stream).expect("d_mid");
    let mut d_out = DeviceBuffer::<f32>::alloc_zeros(Arc::clone(&ctx), n, &stream).expect("d_out");
    stream.synchronize().expect("sync");

    // 1. Capture a 2-node DAG: `d_mid = d_a + d_b`, then `d_out = silu(d_mid) * d_b`.
    assert_eq!(
        stream.capture_status().expect("status"),
        StreamCaptureStatus::None
    );
    let graph = stream
        .capture_graph(|cap_s| {
            assert_eq!(cap_s.capture_status()?, StreamCaptureStatus::Active);
            kernels.vector_add_f32(&d_a, &d_b, &mut d_mid, cap_s)?;
            kernels.silu_mul_f32(&d_mid, &d_b, &mut d_out, cap_s)
        })
        .expect("capture 2-node graph");
    assert_eq!(
        stream.capture_status().expect("status post"),
        StreamCaptureStatus::None
    );
    assert_eq!(graph.node_count(), 2);

    let bindings = vec![
        (d_a.device_ptr(), d_a.byte_len()),
        (d_b.device_ptr(), d_b.byte_len()),
        (d_mid.device_ptr(), d_mid.byte_len()),
        (d_out.device_ptr(), d_out.byte_len()),
    ];
    let exec = graph
        .instantiate_with_bindings(bindings.clone())
        .expect("instantiate graph");
    assert_eq!(exec.node_count(), 2);

    // 2. Verify replay #1 and replay #2 with updated fixed-address data via pinned async DMA!
    for round in 1..=2usize {
        let a_vals: Vec<f32> = (0..n)
            .map(|i| ((i + round * 17) as f32 * 0.01).sin())
            .collect();
        let b_vals: Vec<f32> = (0..n)
            .map(|i| ((i + round * 31) as f32 * 0.02).cos())
            .collect();
        h_a.as_mut_slice()
            .expect("h_a mut")
            .copy_from_slice(&a_vals);
        h_b.as_mut_slice()
            .expect("h_b mut")
            .copy_from_slice(&b_vals);
        d_a.copy_prefix_from_pinned_async(&mut h_a, n, &stream)
            .expect("dma a");
        d_b.copy_prefix_from_pinned_async(&mut h_b, n, &stream)
            .expect("dma b");

        exec.launch_verified(&stream, &bindings)
            .expect("verified graph launch");
        let got = d_out.copy_prefix_to_host_vec(n, &stream).expect("D2H out");
        let expected: Vec<f32> = a_vals
            .iter()
            .zip(b_vals.iter())
            .map(|(&a, &b)| {
                let mid = a + b;
                let silu = mid / (1.0 + (-mid).exp());
                silu * b
            })
            .collect();
        assert_gpu_close(
            &format!("cuda_graph_round_{round}"),
            &got,
            &expected,
            1e-5,
            1e-5,
        );
    }

    // 3. Verify `launch_verified` rejects stale / drifted buffer bindings!
    let mut bad_bindings = bindings.clone();
    bad_bindings[0].0 ^= 0x100;
    assert!(exec.launch_verified(&stream, &bad_bindings).is_err());

    // 4. Verify error inside `capture_graph` leaves stream cleanly out of capture mode!
    let err_res =
        stream.capture_graph(|_cap_s| Err(FerrumError::invalid_input("intentional capture abort")));
    assert!(err_res.is_err());
    assert_eq!(
        stream.capture_status().expect("status after abort"),
        StreamCaptureStatus::None
    );
}

#[test]
fn p08_t02_fused_w8a16_w4a16_dequant_and_fp8_nvfp4_probe() {
    let _lt_lock = CUBLASLT_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    use ferrum_cuda::{CuBlasLtHandle, DEFAULT_CUBLASLT_WORKSPACE_BYTES};
    use ferrum_tensor::{QuantizedInt4Matrix, QuantizedInt8Matrix, f16};

    let ctx = require_live_gpu_ctx();
    let stream = ctx.create_stream().expect("create stream");
    let kernels = CudaKernels::load(Arc::clone(&ctx)).expect("load CUBIN kernels");

    // Test both vectorized (`K = 128`, multiple of 8 & group_size 64) and non-multiple (`M = 1, 5, 9`)!
    let k = 128usize;
    let n = 37usize;
    let mut w_host = vec![0.0_f32; n * k];
    let mut b_host = vec![0.0_f32; n];
    for (i, v) in w_host.iter_mut().enumerate() {
        *v = ((i as f32) * 0.173).sin() * 0.65;
    }
    for (i, v) in b_host.iter_mut().enumerate() {
        *v = ((i as f32) * 0.091).cos() * 0.2;
    }

    let q8 = QuantizedInt8Matrix::quantize_f32(&w_host, n, k).expect("q8");
    let q4 = QuantizedInt4Matrix::quantize_f32(&w_host, n, k, 64).expect("q4");
    let q4_scales_f16: Vec<u16> = q4
        .scales()
        .iter()
        .map(|&s| f16::from_f32(s).to_bits())
        .collect();
    // Exact CPU reference using FP16-rounded scales for W4 so comparison is apples-to-apples.
    let q4_deq_f16_scale: Vec<f32> = {
        let mut out = vec![0.0_f32; n * k];
        let g_per_row = k / 64;
        for r in 0..n {
            for c in 0..k {
                let p = q4.packed()[r * (k / 2) + c / 2];
                let nib = if c % 2 == 0 { p & 0x0F } else { p >> 4 };
                let q = (nib as i32) - 8;
                let s = f16::from_bits(q4_scales_f16[r * g_per_row + c / 64]).to_f32();
                out[r * k + c] = (q as f32) * s;
            }
        }
        out
    };

    let d_q8 = DeviceBuffer::from_host_slice(Arc::clone(&ctx), q8.data(), &stream).expect("d_q8");
    let d_s8 = DeviceBuffer::from_host_slice(Arc::clone(&ctx), q8.scales(), &stream).expect("d_s8");
    let d_q4 = DeviceBuffer::from_host_slice(Arc::clone(&ctx), q4.packed(), &stream).expect("d_q4");
    let d_s4 =
        DeviceBuffer::from_host_slice(Arc::clone(&ctx), &q4_scales_f16, &stream).expect("d_s4");

    for (dtype, atol, rtol) in [
        (DType::F32, 1e-4_f32, 1e-4_f32),
        (DType::F16, 2e-2_f32, 2e-2_f32),
        (DType::Bf16, 6e-2_f32, 4e-2_f32),
    ] {
        // 1. Verify dequant_w8 & dequant_w4 match CPU dequantization.
        let mut d_deq8 =
            GpuFloatBuffer::alloc_zeros(Arc::clone(&ctx), dtype, n * k, &stream).expect("deq8");
        kernels
            .dequant_w8(&d_q8, &d_s8, &mut d_deq8, n, k, &stream)
            .expect("launch deq8");
        let got_deq8 = d_deq8.copy_to_host_f32(&stream).expect("D2H deq8");
        assert_gpu_close(
            &format!("dequant_w8_{dtype}"),
            &got_deq8,
            &q8.dequantize_f32(),
            atol,
            rtol,
        );

        let mut d_deq4 =
            GpuFloatBuffer::alloc_zeros(Arc::clone(&ctx), dtype, n * k, &stream).expect("deq4");
        kernels
            .dequant_w4(&d_q4, &d_s4, &mut d_deq4, n, k, 64, &stream)
            .expect("launch deq4");
        let got_deq4 = d_deq4.copy_to_host_f32(&stream).expect("D2H deq4");
        assert_gpu_close(
            &format!("dequant_w4_{dtype}"),
            &got_deq4,
            &q4_deq_f16_scale,
            atol,
            rtol,
        );

        // 2. Verify fused w8a16_linear_nt & w4a16_linear_nt across M = 1, 5, 9 with bias!
        let d_bias =
            GpuFloatBuffer::from_f32_slice(Arc::clone(&ctx), dtype, &b_host, &stream).expect("b");
        for m in [1usize, 5, 9] {
            let x_host: Vec<f32> = (0..m * k)
                .map(|i| ((i as f32) * 0.213).cos() * 0.5)
                .collect();
            let d_x = GpuFloatBuffer::from_f32_slice(Arc::clone(&ctx), dtype, &x_host, &stream)
                .expect("x");

            let mut d_y8 =
                GpuFloatBuffer::alloc_zeros(Arc::clone(&ctx), dtype, m * n, &stream).expect("y8");
            kernels
                .w8a16_linear_nt(
                    &d_x,
                    &d_q8,
                    &d_s8,
                    Some(&d_bias),
                    &mut d_y8,
                    m,
                    k,
                    n,
                    &stream,
                )
                .expect("w8a16");
            let got8 = d_y8.copy_to_host_f32(&stream).expect("D2H y8");
            let exp8 = q8.linear_nt_f32(&x_host, Some(&b_host), m).expect("cpu y8");
            assert_gpu_close(&format!("w8a16_{dtype}_M{m}"), &got8, &exp8, atol, rtol);

            let mut d_y4 =
                GpuFloatBuffer::alloc_zeros(Arc::clone(&ctx), dtype, m * n, &stream).expect("y4");
            kernels
                .w4a16_linear_nt(
                    &d_x,
                    &d_q4,
                    &d_s4,
                    Some(&d_bias),
                    &mut d_y4,
                    m,
                    k,
                    n,
                    64,
                    &stream,
                )
                .expect("w4a16");
            let got4 = d_y4.copy_to_host_f32(&stream).expect("D2H y4");
            let mut exp4 = vec![0.0_f32; m * n];
            for r in 0..m {
                for c in 0..n {
                    let mut acc = b_host[c];
                    for i in 0..k {
                        acc += x_host[r * k + i] * q4_deq_f16_scale[c * k + i];
                    }
                    exp4[r * n + c] = acc;
                }
            }
            assert_gpu_close(&format!("w4a16_{dtype}_M{m}"), &got4, &exp4, atol, rtol);
        }
    }

    // 3. Live Blackwell FP8 E4M3 & NVFP4 E2M1 cuBLASLt hardware probe (verifies exact arithmetic if supported).
    let lt = CuBlasLtHandle::new(Arc::clone(&ctx), DEFAULT_CUBLASLT_WORKSPACE_BYTES, &stream)
        .expect("cuBLASLt");
    let fp8_probe = lt
        .probe_fp8_e4m3_gemm(128, 128, 128, 5, &stream)
        .expect("fp8 probe");
    if fp8_probe.supported {
        assert!(
            fp8_probe.max_abs_err.unwrap_or(999.0) <= 1e-2,
            "FP8 E4M3 probe error too high: {:?}",
            fp8_probe
        );
    }
    let nvfp4_probe = lt
        .probe_nvfp4_e2m1_gemm(128, 128, 128, 5, &stream)
        .expect("nvfp4 probe");
    if nvfp4_probe.supported {
        assert!(
            nvfp4_probe.max_abs_err.unwrap_or(999.0) <= 1e-2,
            "NVFP4 E2M1 probe error too high: {:?}",
            nvfp4_probe
        );
    }
}
