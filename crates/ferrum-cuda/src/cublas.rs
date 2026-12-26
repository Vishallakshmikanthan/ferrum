//! Dynamic `cuBLAS` wrapper providing row-major 2-D and strided-batched FP32 GEMM.
//!
//! Row-major to column-major mapping (zero transpose copies):
//! A row-major matrix `A` of shape `[M, K]` has the exact memory layout of
//! column-major `A^T` with leading dimension `K`. Because `(A * B)^T = B^T * A^T`,
//! invoking `cublasSgemm_v2(OP_N, OP_N, m=N, n=M, k=K, &1, B, ldb=N, A, lda=K, &0, C, ldc=N)`
//! computes row-major `C[M, N] = A[M, K] * B[K, N]` directly in place.

use std::env;
use std::ffi::{c_int, c_longlong, c_void};
use std::fmt;
use std::path::PathBuf;
use std::ptr;
use std::sync::Arc;

use ferrum_core::{DType, FerrumError, Result};
use libloading::Library;

use crate::context::{CudaContext, CudaStream};
use crate::ffi::{CuDevicePtr, CuStream};
use crate::memory::{DeviceBuffer, GpuFloatBuffer};

type CublasHandle = *mut c_void;
type CublasStatus = c_int;
type CublasOperation = c_int;
type CudaDataType = c_int;
type CublasComputeType = c_int;
type CublasGemmAlgo = c_int;

const CUBLAS_STATUS_SUCCESS: CublasStatus = 0;
const CUBLAS_OP_N: CublasOperation = 0;
const CUBLAS_OP_T: CublasOperation = 1;
const CUDA_R_32F: CudaDataType = 0;
const CUDA_R_16F: CudaDataType = 2;
const CUDA_R_16BF: CudaDataType = 14;
const CUBLAS_COMPUTE_32F: CublasComputeType = 68;
const CUBLAS_GEMM_DEFAULT: CublasGemmAlgo = -1;

type CublasCreateV2Fn = unsafe extern "system" fn(handle: *mut CublasHandle) -> CublasStatus;
type CublasDestroyV2Fn = unsafe extern "system" fn(handle: CublasHandle) -> CublasStatus;
type CublasSetStreamV2Fn =
    unsafe extern "system" fn(handle: CublasHandle, stream: CuStream) -> CublasStatus;
type CublasSgemmV2Fn = unsafe extern "system" fn(
    handle: CublasHandle,
    transa: CublasOperation,
    transb: CublasOperation,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: *const f32,
    a: CuDevicePtr,
    lda: c_int,
    b: CuDevicePtr,
    ldb: c_int,
    beta: *const f32,
    c: CuDevicePtr,
    ldc: c_int,
) -> CublasStatus;
type CublasSgemmStridedBatchedFn = unsafe extern "system" fn(
    handle: CublasHandle,
    transa: CublasOperation,
    transb: CublasOperation,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: *const f32,
    a: CuDevicePtr,
    lda: c_int,
    stride_a: c_longlong,
    b: CuDevicePtr,
    ldb: c_int,
    stride_b: c_longlong,
    beta: *const f32,
    c: CuDevicePtr,
    ldc: c_int,
    stride_c: c_longlong,
    batch_count: c_int,
) -> CublasStatus;
type CublasGemmExFn = unsafe extern "system" fn(
    handle: CublasHandle,
    transa: CublasOperation,
    transb: CublasOperation,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: *const c_void,
    a: CuDevicePtr,
    a_type: CudaDataType,
    lda: c_int,
    b: CuDevicePtr,
    b_type: CudaDataType,
    ldb: c_int,
    beta: *const c_void,
    c: CuDevicePtr,
    c_type: CudaDataType,
    ldc: c_int,
    compute_type: CublasComputeType,
    algo: CublasGemmAlgo,
) -> CublasStatus;

/// RAII wrapper around a dynamically loaded `cuBLAS` handle bound to a [`CudaContext`].
///
/// Field drop order: `handle` is destroyed in `Drop` BEFORE `_lib` and `ctx` drop.
pub struct CuBlasHandle {
    handle: CublasHandle,
    cublas_destroy_v2: CublasDestroyV2Fn,
    cublas_set_stream_v2: CublasSetStreamV2Fn,
    cublas_sgemm_v2: CublasSgemmV2Fn,
    cublas_sgemm_strided_batched: CublasSgemmStridedBatchedFn,
    cublas_gemm_ex: CublasGemmExFn,
    ctx: Arc<CudaContext>,
    _lib: Library,
}

// SAFETY: `CuBlasHandle` requires `&self` methods to bind context/stream explicitly and
// does not expose raw pointers outside controlled synchronized usage.
unsafe impl Send for CuBlasHandle {}

impl fmt::Debug for CuBlasHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CuBlasHandle")
            .field("device_ordinal", &self.ctx.ordinal())
            .finish()
    }
}

impl CuBlasHandle {
    /// Dynamically loads the platform `cuBLAS` shared library and creates a handle
    /// on `ctx`'s primary CUDA context.
    pub fn new(ctx: Arc<CudaContext>) -> Result<Self> {
        ctx.make_current()?;
        let lib = load_cublas_library()?;

        let cublas_create_v2: CublasCreateV2Fn = load_cublas_symbol(&lib, b"cublasCreate_v2\0")?;
        let cublas_destroy_v2: CublasDestroyV2Fn = load_cublas_symbol(&lib, b"cublasDestroy_v2\0")?;
        let cublas_set_stream_v2: CublasSetStreamV2Fn =
            load_cublas_symbol(&lib, b"cublasSetStream_v2\0")?;
        let cublas_sgemm_v2: CublasSgemmV2Fn = load_cublas_symbol(&lib, b"cublasSgemm_v2\0")?;
        let cublas_sgemm_strided_batched: CublasSgemmStridedBatchedFn =
            load_cublas_symbol(&lib, b"cublasSgemmStridedBatched\0")?;
        let cublas_gemm_ex: CublasGemmExFn = load_cublas_symbol(&lib, b"cublasGemmEx\0")?;

        let _cap_guard = crate::graph::acquire_non_capture_guard();
        let mut handle: CublasHandle = ptr::null_mut();
        // SAFETY: Primary context is active, `cublas_create_v2` is resolved from `lib`,
        // and `&mut handle` is a valid writable output pointer.
        let status = unsafe { cublas_create_v2(&mut handle) };
        check_cublas("cublasCreate_v2", status)?;

        Ok(Self {
            handle,
            cublas_destroy_v2,
            cublas_set_stream_v2,
            cublas_sgemm_v2,
            cublas_sgemm_strided_batched,
            cublas_gemm_ex,
            ctx,
            _lib: lib,
        })
    }

    /// Computes row-major 2-D FP32 matrix multiplication: `C[M, N] = A[M, K] * B[K, N]`.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_f32(
        &self,
        a: &DeviceBuffer<f32>,
        b: &DeviceBuffer<f32>,
        c: &mut DeviceBuffer<f32>,
        m: usize,
        k: usize,
        n: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        validate_gemm_buffers(1, m, k, n, a.len(), b.len(), c.len())?;
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }

        let m_i32 = checked_i32(m, "gemm_f32 M")?;
        let k_i32 = checked_i32(k, "gemm_f32 K")?;
        let n_i32 = checked_i32(n, "gemm_f32 N")?;

        let _cap_guard = crate::graph::acquire_non_capture_guard();
        self.bind_stream(stream)?;

        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;
        // SAFETY: Row-major `C[M,N] = A[M,K] * B[K,N]` equals column-major
        // `C^T[N,M] = B^T[N,K] * A^T[K,M]` with `lda=N`, `ldb=K`, `ldc=N`.
        // All buffer lengths and i32 dimensions are validated above.
        let status = unsafe {
            (self.cublas_sgemm_v2)(
                self.handle,
                CUBLAS_OP_N,
                CUBLAS_OP_N,
                n_i32,
                m_i32,
                k_i32,
                &alpha,
                b.device_ptr(),
                n_i32,
                a.device_ptr(),
                k_i32,
                &beta,
                c.device_ptr(),
                n_i32,
            )
        };
        check_cublas("cublasSgemm_v2", status)
    }

    /// Computes batched row-major FP32 GEMM: `C[B, M, N] = A[B, M, K] * B[B, K, N]`.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_strided_batched_f32(
        &self,
        a: &DeviceBuffer<f32>,
        b: &DeviceBuffer<f32>,
        c: &mut DeviceBuffer<f32>,
        batch: usize,
        m: usize,
        k: usize,
        n: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        validate_gemm_buffers(batch, m, k, n, a.len(), b.len(), c.len())?;
        if batch == 0 || m == 0 || n == 0 || k == 0 {
            return Ok(());
        }

        let batch_i32 = checked_i32(batch, "gemm_strided_batched batch")?;
        let m_i32 = checked_i32(m, "gemm_strided_batched M")?;
        let k_i32 = checked_i32(k, "gemm_strided_batched K")?;
        let n_i32 = checked_i32(n, "gemm_strided_batched N")?;

        let stride_a = checked_i64(
            m.checked_mul(k).ok_or(FerrumError::Overflow {
                context: "gemm stride_a",
            })?,
            "gemm stride_a",
        )?;
        let stride_b = checked_i64(
            k.checked_mul(n).ok_or(FerrumError::Overflow {
                context: "gemm stride_b",
            })?,
            "gemm stride_b",
        )?;
        let stride_c = checked_i64(
            m.checked_mul(n).ok_or(FerrumError::Overflow {
                context: "gemm stride_c",
            })?,
            "gemm stride_c",
        )?;

        let _cap_guard = crate::graph::acquire_non_capture_guard();
        self.bind_stream(stream)?;

        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;
        // SAFETY: Same row-major-to-column-major identity per batch slice:
        // operand 1 is B (`stride_b = K * N`, `lda = N`), operand 2 is A (`stride_a = M * K`, `ldb = K`),
        // output is C (`stride_c = M * N`, `ldc = N`). All bounds validated above.
        let status = unsafe {
            (self.cublas_sgemm_strided_batched)(
                self.handle,
                CUBLAS_OP_N,
                CUBLAS_OP_N,
                n_i32,
                m_i32,
                k_i32,
                &alpha,
                b.device_ptr(),
                n_i32,
                stride_b,
                a.device_ptr(),
                k_i32,
                stride_a,
                &beta,
                c.device_ptr(),
                n_i32,
                stride_c,
                batch_i32,
            )
        };
        check_cublas("cublasSgemmStridedBatched", status)
    }

    /// Computes linear projection `Y[M, N] = X[M, K] @ W[N, K]^T` in `F32`, `F16`, or `Bf16`
    /// with **FP32 accumulation** (`CUBLAS_COMPUTE_32F`) and zero weight transpose copies.
    ///
    /// Row-major `W[N, K]` equals column-major `W^T[K, N]` (`lda = K`). Passing
    /// `transa = CUBLAS_OP_T, transb = CUBLAS_OP_N` computes column-major
    /// `Y^T[N, M] = W[N, K] * X^T[K, M]`, which equals row-major `Y[M, N]`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_nt(
        &self,
        x: &GpuFloatBuffer,
        w: &GpuFloatBuffer,
        y: &mut GpuFloatBuffer,
        m: usize,
        k: usize,
        n: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let dtype = x.dtype();
        if w.dtype() != dtype {
            return Err(FerrumError::DTypeMismatch {
                expected: dtype,
                actual: w.dtype(),
            });
        }
        if y.dtype() != dtype {
            return Err(FerrumError::DTypeMismatch {
                expected: dtype,
                actual: y.dtype(),
            });
        }
        validate_gemm_buffers(1, m, k, n, x.len(), w.len(), y.len())?;
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }

        let m_i32 = checked_i32(m, "linear_nt M")?;
        let k_i32 = checked_i32(k, "linear_nt K")?;
        let n_i32 = checked_i32(n, "linear_nt N")?;
        let cuda_dtype = map_cublas_dtype(dtype)?;

        let _cap_guard = crate::graph::acquire_non_capture_guard();
        self.bind_stream(stream)?;

        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;
        // SAFETY: `W` is row-major `[N, K]` (= col-major `W^T[K, N]`, `lda = K`),
        // `X` is row-major `[M, K]` (= col-major `X^T[K, M]`, `ldb = K`), and
        // `Y` is row-major `[M, N]` (= col-major `Y^T[N, M]`, `ldc = N`).
        // With `CUBLAS_COMPUTE_32F`, `alpha` and `beta` are `const float*`.
        // All buffer lengths, dtypes, and i32 dims are validated above.
        let status = unsafe {
            (self.cublas_gemm_ex)(
                self.handle,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                n_i32,
                m_i32,
                k_i32,
                std::ptr::from_ref(&alpha).cast(),
                w.device_ptr(),
                cuda_dtype,
                k_i32,
                x.device_ptr(),
                cuda_dtype,
                k_i32,
                std::ptr::from_ref(&beta).cast(),
                y.device_ptr(),
                cuda_dtype,
                n_i32,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT,
            )
        };
        check_cublas("cublasGemmEx", status)
    }

    fn bind_stream(&self, stream: &CudaStream) -> Result<()> {
        self.ctx.make_current()?;
        // SAFETY: `self.handle` and `stream.raw()` are valid live handles on the active context.
        let status = unsafe { (self.cublas_set_stream_v2)(self.handle, stream.raw()) };
        check_cublas("cublasSetStream_v2", status)
    }
}

impl Drop for CuBlasHandle {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            let _cap_guard = crate::graph::acquire_non_capture_guard();
            let _ = self.ctx.make_current();
            // SAFETY: `self.handle` was created by `cublasCreate_v2` and `_lib` is still alive.
            let _ = unsafe { (self.cublas_destroy_v2)(self.handle) };
            self.handle = ptr::null_mut();
        }
    }
}

fn validate_gemm_buffers(
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    a_len: usize,
    b_len: usize,
    c_len: usize,
) -> Result<()> {
    let expected_a =
        batch
            .checked_mul(m)
            .and_then(|v| v.checked_mul(k))
            .ok_or(FerrumError::Overflow {
                context: "cuBLAS GEMM A length",
            })?;
    let expected_b =
        batch
            .checked_mul(k)
            .and_then(|v| v.checked_mul(n))
            .ok_or(FerrumError::Overflow {
                context: "cuBLAS GEMM B length",
            })?;
    let expected_c =
        batch
            .checked_mul(m)
            .and_then(|v| v.checked_mul(n))
            .ok_or(FerrumError::Overflow {
                context: "cuBLAS GEMM C length",
            })?;

    if a_len != expected_a || b_len != expected_b || c_len != expected_c {
        return Err(FerrumError::InvalidShape {
            message: format!(
                "cuBLAS GEMM buffer mismatch for batch={batch}, M={m}, K={k}, N={n}: expected (A={expected_a}, B={expected_b}, C={expected_c}), got ({a_len}, {b_len}, {c_len})"
            ),
        });
    }
    Ok(())
}

fn checked_i32(val: usize, context: &'static str) -> Result<c_int> {
    c_int::try_from(val).map_err(|_| FerrumError::Overflow { context })
}

fn checked_i64(val: usize, context: &'static str) -> Result<c_longlong> {
    c_longlong::try_from(val).map_err(|_| FerrumError::Overflow { context })
}

fn map_cublas_dtype(dtype: DType) -> Result<CudaDataType> {
    match dtype {
        DType::F32 => Ok(CUDA_R_32F),
        DType::F16 => Ok(CUDA_R_16F),
        DType::Bf16 => Ok(CUDA_R_16BF),
        other => Err(FerrumError::Unsupported {
            feature: format!("cuBLAS GemmEx does not support dtype {other}"),
        }),
    }
}

fn check_cublas(operation: &'static str, status: CublasStatus) -> Result<()> {
    if status == CUBLAS_STATUS_SUCCESS {
        return Ok(());
    }
    let name = match status {
        1 => "CUBLAS_STATUS_NOT_INITIALIZED",
        3 => "CUBLAS_STATUS_ALLOC_FAILED",
        7 => "CUBLAS_STATUS_INVALID_VALUE",
        8 => "CUBLAS_STATUS_ARCH_MISMATCH",
        11 => "CUBLAS_STATUS_MAPPING_ERROR",
        13 => "CUBLAS_STATUS_EXECUTION_FAILED",
        14 => "CUBLAS_STATUS_INTERNAL_ERROR",
        15 => "CUBLAS_STATUS_NOT_SUPPORTED",
        _ => "CUBLAS_STATUS_UNKNOWN",
    };
    Err(FerrumError::CudaDriver {
        operation,
        code: status,
        name: name.to_string(),
        description: format!("cuBLAS call failed with status {name} ({status})"),
    })
}

fn load_cublas_library() -> Result<Library> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if cfg!(target_os = "windows") {
        if let Ok(cuda_path) = env::var("CUDA_PATH") {
            let root = PathBuf::from(cuda_path);
            for sub in [
                r"bin\x64\cublas64_13.dll",
                r"bin\cublas64_13.dll",
                r"bin\cublas64_12.dll",
            ] {
                let p = root.join(sub);
                if p.is_file() {
                    candidates.push(p);
                }
            }
        }
        candidates.push(PathBuf::from("cublas64_13.dll"));
        candidates.push(PathBuf::from("cublas64_12.dll"));
    } else {
        candidates.push(PathBuf::from("libcublas.so.13"));
        candidates.push(PathBuf::from("libcublas.so.12"));
        candidates.push(PathBuf::from("libcublas.so"));
    }

    let mut last_err = String::new();
    for path in candidates {
        // SAFETY: Loading NVIDIA's standard vendor `cuBLAS` shared library from PATH
        // or `CUDA_PATH`. Failures are captured cleanly as typed errors.
        match unsafe { Library::new(&path) } {
            Ok(lib) => return Ok(lib),
            Err(err) => last_err = format!("{}: {err}", path.display()),
        }
    }

    Err(FerrumError::cuda_unavailable(
        format!("Failed to load cuBLAS library ({last_err})."),
        "Ensure NVIDIA CUDA Toolkit cuBLAS DLL/SO is installed and on PATH or under CUDA_PATH.",
    ))
}

fn load_cublas_symbol<T: Copy>(lib: &Library, symbol_with_nul: &[u8]) -> Result<T> {
    let name = String::from_utf8_lossy(
        symbol_with_nul
            .strip_suffix(b"\0")
            .unwrap_or(symbol_with_nul),
    );
    // SAFETY: Caller supplies function pointer type `T` verified against `cublas_api.h`.
    // Returned function pointer is stored strictly inside `CuBlasHandle` alongside `_lib`.
    let sym = unsafe { lib.get::<T>(symbol_with_nul) }.map_err(|err| {
        FerrumError::cuda_unavailable(
            format!("cuBLAS loaded, but symbol `{name}` was missing: {err}"),
            "Verify installed CUDA Toolkit cuBLAS version.",
        )
    })?;
    Ok(*sym)
}
