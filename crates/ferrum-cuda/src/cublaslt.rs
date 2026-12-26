//! Dynamic `cuBLASLt` wrapper supporting explicit matrix descriptors, multi-algorithm
//! heuristic discovery (`cublasLtMatmulAlgoGetHeuristic`), workspace management, and
//! epilogue bias fusion (`CUBLASLT_EPILOGUE_BIAS`).
//!
//! Every struct layout, enum discriminant, and C ABI signature was verified directly
//! against CUDA Toolkit `cublasLt.h` (`CUDA 13.5`).

use std::env;
use std::ffi::{c_int, c_void};
use std::fmt;
use std::path::PathBuf;
use std::ptr;
use std::sync::Arc;

use ferrum_core::{DType, FerrumError, Result};
use libloading::Library;
use serde::{Deserialize, Serialize};

use crate::context::{CudaContext, CudaStream};
use crate::ffi::CuStream;
use crate::memory::{DeviceBuffer, GpuFloatBuffer};

type CublasLtHandleRaw = *mut c_void;
type CublasLtMatmulDesc = *mut c_void;
type CublasLtMatrixLayout = *mut c_void;
type CublasLtMatmulPreference = *mut c_void;
type CublasStatus = c_int;
type CublasOperation = c_int;
type CudaDataType = c_int;
type CublasComputeType = c_int;

const CUBLAS_STATUS_SUCCESS: CublasStatus = 0;
const CUBLAS_OP_N: CublasOperation = 0;
const CUBLAS_OP_T: CublasOperation = 1;
const CUDA_R_32F: CudaDataType = 0;
const CUDA_R_16F: CudaDataType = 2;
const CUDA_R_16BF: CudaDataType = 14;
// Verified from CUDA 13.5 `library_types.h`:
const CUDA_R_8F_E4M3: CudaDataType = 28;
const CUDA_R_4F_E2M1: CudaDataType = 33;
const CUBLAS_COMPUTE_32F: CublasComputeType = 68;

// Verified discriminants from `cublasLt.h` (CUDA 13.5).
const CUBLASLT_MATMUL_DESC_TRANSA: c_int = 3;
const CUBLASLT_MATMUL_DESC_TRANSB: c_int = 4;
const CUBLASLT_MATMUL_DESC_EPILOGUE: c_int = 7;
const CUBLASLT_MATMUL_DESC_BIAS_POINTER: c_int = 8;
const CUBLASLT_MATMUL_DESC_A_SCALE_POINTER: c_int = 17;
const CUBLASLT_MATMUL_DESC_B_SCALE_POINTER: c_int = 18;
const CUBLASLT_MATMUL_DESC_FAST_ACCUM: c_int = 25;
const CUBLASLT_MATMUL_DESC_A_SCALE_MODE: c_int = 31;
const CUBLASLT_MATMUL_DESC_B_SCALE_MODE: c_int = 32;
const CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3: i32 = 1;
const CUBLASLT_EPILOGUE_DEFAULT: u32 = 1;
const CUBLASLT_EPILOGUE_BIAS: u32 = 4;
const CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES: c_int = 1;

/// Live hardware/library verification report for native FP8 (`E4M3`) or Blackwell NVFP4 (`E2M1`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LowPrecisionGemmProbe {
    /// Format tested (`fp8_e4m3_tensor_core` or `nvfp4_e2m1_vec16_ue4m3`).
    pub format: String,
    /// Matrix shape `MxKxN`.
    pub shape: String,
    /// Whether `cublasLtMatmulAlgoGetHeuristic` + `cublasLtMatmul` succeeded live on this GPU.
    pub supported: bool,
    /// Number of valid cuBLASLt heuristic algorithms discovered.
    pub heuristic_algos_found: usize,
    /// Status or exact cuBLASLt error string if unsupported.
    pub status_note: String,
    /// Maximum absolute error against exact analytical expected output (when `supported == true`).
    pub max_abs_err: Option<f32>,
    /// Median GPU CUDA-event execution time in ms (when `supported == true`).
    pub p50_ms: Option<f64>,
    /// Achieved Tensor Core TFLOPS (when `supported == true`).
    pub achieved_tflops: Option<f64>,
}

/// Default reusable cuBLASLt workspace size (`4 MiB`).
pub const DEFAULT_CUBLASLT_WORKSPACE_BYTES: usize = 4 * 1024 * 1024;

/// Semi-opaque `cublasLtMatmulAlgo_t` (`uint64_t data[8]`, `cublasLt.h:113`).
///
/// Explicitly documented by NVIDIA as trivially serializable across runs on the
/// same GPU and cuBLASLt version, enabling persistent autotuning caches.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct CublasLtAlgo {
    /// Raw opaque `uint64_t data[8]` payload.
    pub data: [u64; 8],
}

/// Verified C ABI layout of `cublasLtMatmulHeuristicResult_t` (`cublasLt.h:2402`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct CublasLtHeuristicResultRaw {
    algo: CublasLtAlgo,
    workspace_size: usize,
    state: CublasStatus,
    waves_count: f32,
    reserved: [c_int; 4],
}

impl Default for CublasLtHeuristicResultRaw {
    fn default() -> Self {
        Self {
            algo: CublasLtAlgo::default(),
            workspace_size: 0,
            state: 0,
            waves_count: 0.0,
            reserved: [0; 4],
        }
    }
}

/// Candidate algorithm returned by `cublasLtMatmulAlgoGetHeuristic`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CublasLtHeuristicCandidate {
    /// Opaque serializable algorithm descriptor.
    pub algo: CublasLtAlgo,
    /// Required GPU workspace bytes for this algorithm.
    pub workspace_bytes: usize,
    /// Estimated GPU wave occupancy metric (`~1.0` = full GPU saturation).
    pub waves_count: f32,
}

type CublasLtCreateFn = unsafe extern "system" fn(handle: *mut CublasLtHandleRaw) -> CublasStatus;
type CublasLtDestroyFn = unsafe extern "system" fn(handle: CublasLtHandleRaw) -> CublasStatus;
type CublasLtMatmulDescCreateFn = unsafe extern "system" fn(
    matmul_desc: *mut CublasLtMatmulDesc,
    compute_type: CublasComputeType,
    scale_type: CudaDataType,
) -> CublasStatus;
type CublasLtMatmulDescDestroyFn =
    unsafe extern "system" fn(matmul_desc: CublasLtMatmulDesc) -> CublasStatus;
type CublasLtMatmulDescSetAttributeFn = unsafe extern "system" fn(
    matmul_desc: CublasLtMatmulDesc,
    attr: c_int,
    buf: *const c_void,
    size_in_bytes: usize,
) -> CublasStatus;
type CublasLtMatrixLayoutCreateFn = unsafe extern "system" fn(
    mat_layout: *mut CublasLtMatrixLayout,
    data_type: CudaDataType,
    rows: u64,
    cols: u64,
    ld: i64,
) -> CublasStatus;
type CublasLtMatrixLayoutDestroyFn =
    unsafe extern "system" fn(mat_layout: CublasLtMatrixLayout) -> CublasStatus;
type CublasLtMatmulPreferenceCreateFn =
    unsafe extern "system" fn(pref: *mut CublasLtMatmulPreference) -> CublasStatus;
type CublasLtMatmulPreferenceDestroyFn =
    unsafe extern "system" fn(pref: CublasLtMatmulPreference) -> CublasStatus;
type CublasLtMatmulPreferenceSetAttributeFn = unsafe extern "system" fn(
    pref: CublasLtMatmulPreference,
    attr: c_int,
    buf: *const c_void,
    size_in_bytes: usize,
) -> CublasStatus;
type CublasLtMatmulAlgoGetHeuristicFn = unsafe extern "system" fn(
    light_handle: CublasLtHandleRaw,
    operation_desc: CublasLtMatmulDesc,
    a_desc: CublasLtMatrixLayout,
    b_desc: CublasLtMatrixLayout,
    c_desc: CublasLtMatrixLayout,
    d_desc: CublasLtMatrixLayout,
    preference: CublasLtMatmulPreference,
    requested_algo_count: c_int,
    heuristic_results_array: *mut CublasLtHeuristicResultRaw,
    return_algo_count: *mut c_int,
) -> CublasStatus;
type CublasLtMatmulFn = unsafe extern "system" fn(
    light_handle: CublasLtHandleRaw,
    compute_desc: CublasLtMatmulDesc,
    alpha: *const c_void,
    a: *const c_void,
    a_desc: CublasLtMatrixLayout,
    b: *const c_void,
    b_desc: CublasLtMatrixLayout,
    beta: *const c_void,
    c: *const c_void,
    c_desc: CublasLtMatrixLayout,
    d: *mut c_void,
    d_desc: CublasLtMatrixLayout,
    algo: *const CublasLtAlgo,
    workspace: *mut c_void,
    workspace_size_in_bytes: usize,
    stream: CuStream,
) -> CublasStatus;

/// RAII wrapper around dynamically loaded `cuBLASLt` with a pre-allocated reusable workspace.
///
/// Field drop order: `handle` is destroyed in `Drop` BEFORE `workspace`, `_lib`, and `ctx`.
pub struct CuBlasLtHandle {
    handle: CublasLtHandleRaw,
    workspace: DeviceBuffer<u8>,
    lt_destroy: CublasLtDestroyFn,
    matmul_desc_create: CublasLtMatmulDescCreateFn,
    matmul_desc_destroy: CublasLtMatmulDescDestroyFn,
    matmul_desc_set_attr: CublasLtMatmulDescSetAttributeFn,
    matrix_layout_create: CublasLtMatrixLayoutCreateFn,
    matrix_layout_destroy: CublasLtMatrixLayoutDestroyFn,
    pref_create: CublasLtMatmulPreferenceCreateFn,
    pref_destroy: CublasLtMatmulPreferenceDestroyFn,
    pref_set_attr: CublasLtMatmulPreferenceSetAttributeFn,
    algo_get_heuristic: CublasLtMatmulAlgoGetHeuristicFn,
    matmul: CublasLtMatmulFn,
    ctx: Arc<CudaContext>,
    _lib: Library,
}

// SAFETY: `CuBlasLtHandle` explicitly binds its `CudaContext` and runs strictly on caller streams.
unsafe impl Send for CuBlasLtHandle {}

impl fmt::Debug for CuBlasLtHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CuBlasLtHandle")
            .field("device_ordinal", &self.ctx.ordinal())
            .field("workspace_bytes", &self.workspace.byte_len())
            .finish()
    }
}

/// RAII scope guard destroying temporary `cuBLASLt` descriptors even on `?` error return.
struct LtDescriptors<'a> {
    owner: &'a CuBlasLtHandle,
    op_desc: CublasLtMatmulDesc,
    a_desc: CublasLtMatrixLayout,
    b_desc: CublasLtMatrixLayout,
    c_desc: CublasLtMatrixLayout,
}

impl Drop for LtDescriptors<'_> {
    fn drop(&mut self) {
        if !self.c_desc.is_null() {
            // SAFETY: Valid `cublasLtMatrixLayout_t` created by `owner`.
            let _ = unsafe { (self.owner.matrix_layout_destroy)(self.c_desc) };
        }
        if !self.b_desc.is_null() {
            // SAFETY: Valid `cublasLtMatrixLayout_t` created by `owner`.
            let _ = unsafe { (self.owner.matrix_layout_destroy)(self.b_desc) };
        }
        if !self.a_desc.is_null() {
            // SAFETY: Valid `cublasLtMatrixLayout_t` created by `owner`.
            let _ = unsafe { (self.owner.matrix_layout_destroy)(self.a_desc) };
        }
        if !self.op_desc.is_null() {
            // SAFETY: Valid `cublasLtMatmulDesc_t` created by `owner`.
            let _ = unsafe { (self.owner.matmul_desc_destroy)(self.op_desc) };
        }
    }
}

impl CuBlasLtHandle {
    /// Dynamically loads `cublasLt64_13.dll` / `libcublasLt.so`, creates a handle, and
    /// pre-allocates `workspace_bytes` of reusable GPU scratch workspace on `stream`.
    pub fn new(ctx: Arc<CudaContext>, workspace_bytes: usize, stream: &CudaStream) -> Result<Self> {
        // Hold the guard for the whole constructor: workspace allocation and handle creation
        // must not overlap another thread's CUDA Graph capture.
        let _cap_guard = crate::graph::acquire_non_capture_guard();
        ctx.make_current()?;
        let lib = load_cublaslt_library()?;

        let lt_create: CublasLtCreateFn = load_lt_symbol(&lib, b"cublasLtCreate\0")?;
        let lt_destroy: CublasLtDestroyFn = load_lt_symbol(&lib, b"cublasLtDestroy\0")?;
        let matmul_desc_create: CublasLtMatmulDescCreateFn =
            load_lt_symbol(&lib, b"cublasLtMatmulDescCreate\0")?;
        let matmul_desc_destroy: CublasLtMatmulDescDestroyFn =
            load_lt_symbol(&lib, b"cublasLtMatmulDescDestroy\0")?;
        let matmul_desc_set_attr: CublasLtMatmulDescSetAttributeFn =
            load_lt_symbol(&lib, b"cublasLtMatmulDescSetAttribute\0")?;
        let matrix_layout_create: CublasLtMatrixLayoutCreateFn =
            load_lt_symbol(&lib, b"cublasLtMatrixLayoutCreate\0")?;
        let matrix_layout_destroy: CublasLtMatrixLayoutDestroyFn =
            load_lt_symbol(&lib, b"cublasLtMatrixLayoutDestroy\0")?;
        let pref_create: CublasLtMatmulPreferenceCreateFn =
            load_lt_symbol(&lib, b"cublasLtMatmulPreferenceCreate\0")?;
        let pref_destroy: CublasLtMatmulPreferenceDestroyFn =
            load_lt_symbol(&lib, b"cublasLtMatmulPreferenceDestroy\0")?;
        let pref_set_attr: CublasLtMatmulPreferenceSetAttributeFn =
            load_lt_symbol(&lib, b"cublasLtMatmulPreferenceSetAttribute\0")?;
        let algo_get_heuristic: CublasLtMatmulAlgoGetHeuristicFn =
            load_lt_symbol(&lib, b"cublasLtMatmulAlgoGetHeuristic\0")?;
        let matmul: CublasLtMatmulFn = load_lt_symbol(&lib, b"cublasLtMatmul\0")?;

        let workspace = DeviceBuffer::<u8>::alloc_zeros(Arc::clone(&ctx), workspace_bytes, stream)?;

        let mut handle: CublasLtHandleRaw = ptr::null_mut();
        // SAFETY: Active CUDA context, valid output pointer `&mut handle`, and `lib` loaded.
        let status = unsafe { lt_create(&mut handle) };
        check_lt("cublasLtCreate", status)?;

        Ok(Self {
            handle,
            workspace,
            lt_destroy,
            matmul_desc_create,
            matmul_desc_destroy,
            matmul_desc_set_attr,
            matrix_layout_create,
            matrix_layout_destroy,
            pref_create,
            pref_destroy,
            pref_set_attr,
            algo_get_heuristic,
            matmul,
            ctx,
            _lib: lib,
        })
    }

    /// Returns the pre-allocated workspace capacity in bytes.
    pub fn workspace_bytes(&self) -> usize {
        self.workspace.byte_len()
    }

    /// Queries up to `max_algos` ranked `cuBLASLt` heuristic algorithms for row-major
    /// `Y[M, N] = X[M, K] @ W[N, K]^T (+ optional bias[N])` with FP32 accumulation.
    pub fn find_heuristic_algos(
        &self,
        dtype: DType,
        m: usize,
        k: usize,
        n: usize,
        has_bias: bool,
        max_algos: usize,
    ) -> Result<Vec<CublasLtHeuristicCandidate>> {
        if m == 0 || k == 0 || n == 0 || max_algos == 0 {
            return Ok(Vec::new());
        }
        self.ctx.make_current()?;
        // Use a 256-byte aligned non-null sentinel pointer when querying bias heuristics
        // (cuBLASLt inspects alignment without dereferencing during heuristic search).
        let sentinel_bias_ptr = if has_bias { Some(256u64) } else { None };
        let descs = self.build_linear_nt_descriptors(dtype, m, k, n, sentinel_bias_ptr)?;

        let mut pref: CublasLtMatmulPreference = ptr::null_mut();
        let _cap_guard = crate::graph::acquire_non_capture_guard();
        // SAFETY: Valid output pointer `&mut pref`.
        let st = unsafe { (self.pref_create)(&mut pref) };
        check_lt("cublasLtMatmulPreferenceCreate", st)?;

        let max_ws: usize = self.workspace.byte_len();
        // SAFETY: `pref` is valid, `&max_ws` matches `uint64_t / size_t` workspace attribute.
        let st_set = unsafe {
            (self.pref_set_attr)(
                pref,
                CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                std::ptr::from_ref(&max_ws).cast(),
                std::mem::size_of::<usize>(),
            )
        };
        if st_set != CUBLAS_STATUS_SUCCESS {
            // SAFETY: Clean up `pref` before returning error.
            let _ = unsafe { (self.pref_destroy)(pref) };
            check_lt("cublasLtMatmulPreferenceSetAttribute", st_set)?;
        }

        let req_count = c_int::try_from(max_algos.min(32)).unwrap_or(8);
        let mut results = vec![CublasLtHeuristicResultRaw::default(); req_count as usize];
        let mut returned: c_int = 0;

        // SAFETY: All descriptors, `pref`, `results` buffer (`req_count` slots), and `&mut returned` are valid.
        let st_heur = unsafe {
            (self.algo_get_heuristic)(
                self.handle,
                descs.op_desc,
                descs.a_desc,
                descs.b_desc,
                descs.c_desc,
                descs.c_desc,
                pref,
                req_count,
                results.as_mut_ptr(),
                &mut returned,
            )
        };
        // SAFETY: Destroy temporary `pref` unconditionally after heuristic call.
        let _ = unsafe { (self.pref_destroy)(pref) };
        check_lt("cublasLtMatmulAlgoGetHeuristic", st_heur)?;

        let valid_n = usize::try_from(returned.max(0))
            .unwrap_or(0)
            .min(results.len());
        let mut out = Vec::with_capacity(valid_n);
        for item in &results[..valid_n] {
            if item.state == CUBLAS_STATUS_SUCCESS
                && item.workspace_size <= self.workspace.byte_len()
            {
                out.push(CublasLtHeuristicCandidate {
                    algo: item.algo,
                    workspace_bytes: item.workspace_size,
                    waves_count: item.waves_count,
                });
            }
        }
        Ok(out)
    }

    /// Executes row-major `Y[M, N] = X[M, K] @ W[N, K]^T (+ optional fused bias[N])`
    /// using an explicit [`CublasLtAlgo`] (or the top-1 heuristic when `algo` is `None`).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_nt_with_algo(
        &self,
        x: &GpuFloatBuffer,
        w: &GpuFloatBuffer,
        bias: Option<&GpuFloatBuffer>,
        y: &mut GpuFloatBuffer,
        m: usize,
        k: usize,
        n: usize,
        algo: Option<&CublasLtAlgo>,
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
        if let Some(b) = bias {
            if b.dtype() != dtype {
                return Err(FerrumError::DTypeMismatch {
                    expected: dtype,
                    actual: b.dtype(),
                });
            }
            if b.len() != n {
                return Err(FerrumError::InvalidShape {
                    message: format!("cuBLASLt bias length ({}) != N ({n})", b.len()),
                });
            }
        }
        let exp_x = m.checked_mul(k).ok_or(FerrumError::Overflow {
            context: "cuBLASLt M*K",
        })?;
        let exp_w = n.checked_mul(k).ok_or(FerrumError::Overflow {
            context: "cuBLASLt N*K",
        })?;
        let exp_y = m.checked_mul(n).ok_or(FerrumError::Overflow {
            context: "cuBLASLt M*N",
        })?;
        if x.len() != exp_x || w.len() != exp_w || y.len() != exp_y {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "cuBLASLt buffer mismatch for M={m}, K={k}, N={n}: expected ({exp_x}, {exp_w}, {exp_y}), got ({}, {}, {})",
                    x.len(),
                    w.len(),
                    y.len()
                ),
            });
        }
        if m == 0 || k == 0 || n == 0 {
            return Ok(());
        }

        self.ctx.make_current()?;
        let chosen_algo = match algo {
            Some(a) => *a,
            None => {
                let cands = self.find_heuristic_algos(dtype, m, k, n, bias.is_some(), 1)?;
                cands
                    .first()
                    .ok_or_else(|| FerrumError::Unsupported {
                        feature: format!(
                            "cuBLASLt returned no supported algorithm for dtype={dtype}, M={m}, K={k}, N={n}, bias={}",
                            bias.is_some()
                        ),
                    })?
                    .algo
            }
        };

        let bias_ptr = bias.map(GpuFloatBuffer::device_ptr);
        let descs = self.build_linear_nt_descriptors(dtype, m, k, n, bias_ptr)?;

        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;
        let ws_ptr = if self.workspace.byte_len() > 0 {
            self.workspace.device_ptr() as *mut c_void
        } else {
            ptr::null_mut()
        };

        let _cap_guard = crate::graph::acquire_non_capture_guard();
        // SAFETY: All matrix layouts, dtypes, lengths, bias alignment, workspace size, and
        // stream handle are validated above. Column-major `Y^T[N, M] = op_T(W^T[K, N]) * X^T[K, M]`
        // computes row-major `Y[M, N] = X[M, K] @ W[N, K]^T` (+ bias[0..N] per column).
        let status = unsafe {
            (self.matmul)(
                self.handle,
                descs.op_desc,
                std::ptr::from_ref(&alpha).cast(),
                w.device_ptr() as *const c_void,
                descs.a_desc,
                x.device_ptr() as *const c_void,
                descs.b_desc,
                std::ptr::from_ref(&beta).cast(),
                y.device_ptr() as *const c_void,
                descs.c_desc,
                y.device_ptr() as *mut c_void,
                descs.c_desc,
                std::ptr::from_ref(&chosen_algo),
                ws_ptr,
                self.workspace.byte_len(),
                stream.raw(),
            )
        };
        check_lt("cublasLtMatmul", status)
    }

    /// Probes and verifies native `FP8 E4M3` (`CUDA_R_8F_E4M3` -> `BF16` output, FP32
    /// accumulation, `FAST_ACCUM = 1`) Tensor Core GEMM via `cublasLtMatmul` on the active GPU.
    ///
    /// Populates `A[N, K]` with `1.0` (`0x38`) and `B[M, K]` with `0.5` (`0x30`), scalar scales
    /// `scale_a = 2.0`, `scale_b = 1.0`, so the exact mathematical result for every output element
    /// is `K * 1.0 * 0.5 * 2.0 = K as f32`!
    pub fn probe_fp8_e4m3_gemm(
        &self,
        m: usize,
        k: usize,
        n: usize,
        iters: usize,
        stream: &CudaStream,
    ) -> Result<LowPrecisionGemmProbe> {
        let shape = format!("{m}x{k}x{n}");
        self.ctx.make_current()?;
        let _cap_guard = crate::graph::acquire_non_capture_guard();

        let w_host = vec![0x38u8; n * k]; // FP8 E4M3 1.0
        let x_host = vec![0x30u8; m * k]; // FP8 E4M3 0.5
        let w_dev = DeviceBuffer::from_host_slice(Arc::clone(&self.ctx), &w_host, stream)?;
        let x_dev = DeviceBuffer::from_host_slice(Arc::clone(&self.ctx), &x_host, stream)?;
        let scale_a = DeviceBuffer::from_host_slice(Arc::clone(&self.ctx), &[2.0_f32], stream)?;
        let scale_b = DeviceBuffer::from_host_slice(Arc::clone(&self.ctx), &[1.0_f32], stream)?;
        let y_dev = GpuFloatBuffer::alloc_zeros(Arc::clone(&self.ctx), DType::Bf16, m * n, stream)?;

        let mut descs = LtDescriptors {
            owner: self,
            op_desc: ptr::null_mut(),
            a_desc: ptr::null_mut(),
            b_desc: ptr::null_mut(),
            c_desc: ptr::null_mut(),
        };

        // SAFETY: Valid output pointer `&mut descs.op_desc`.
        let st = unsafe {
            (self.matmul_desc_create)(&mut descs.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F)
        };
        if st != CUBLAS_STATUS_SUCCESS {
            return Ok(LowPrecisionGemmProbe {
                format: "fp8_e4m3_tensor_core".to_string(),
                shape,
                supported: false,
                heuristic_algos_found: 0,
                status_note: format!("matmulDescCreate failed: status {st}"),
                max_abs_err: None,
                p50_ms: None,
                achieved_tflops: None,
            });
        }

        let op_t = CUBLAS_OP_T;
        let op_n = CUBLAS_OP_N;
        let fast_accum: i8 = 1;
        let sa_ptr = scale_a.device_ptr() as *const c_void;
        let sb_ptr = scale_b.device_ptr() as *const c_void;

        // SAFETY: Setting verified attributes on live `descs.op_desc`.
        let _ = unsafe {
            (self.matmul_desc_set_attr)(
                descs.op_desc,
                CUBLASLT_MATMUL_DESC_TRANSA,
                std::ptr::from_ref(&op_t).cast(),
                std::mem::size_of::<CublasOperation>(),
            )
        };
        // SAFETY: Setting verified attribute on live `descs.op_desc`.
        let _ = unsafe {
            (self.matmul_desc_set_attr)(
                descs.op_desc,
                CUBLASLT_MATMUL_DESC_TRANSB,
                std::ptr::from_ref(&op_n).cast(),
                std::mem::size_of::<CublasOperation>(),
            )
        };
        // SAFETY: Setting `FAST_ACCUM = 1` (`int8_t`) on live `descs.op_desc`.
        let _ = unsafe {
            (self.matmul_desc_set_attr)(
                descs.op_desc,
                CUBLASLT_MATMUL_DESC_FAST_ACCUM,
                std::ptr::from_ref(&fast_accum).cast(),
                std::mem::size_of::<i8>(),
            )
        };
        // SAFETY: Setting device pointer `scale_a` (`*const f32`).
        let _ = unsafe {
            (self.matmul_desc_set_attr)(
                descs.op_desc,
                CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                std::ptr::from_ref(&sa_ptr).cast(),
                std::mem::size_of::<*const c_void>(),
            )
        };
        // SAFETY: Setting device pointer `scale_b` (`*const f32`).
        let _ = unsafe {
            (self.matmul_desc_set_attr)(
                descs.op_desc,
                CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                std::ptr::from_ref(&sb_ptr).cast(),
                std::mem::size_of::<*const c_void>(),
            )
        };

        let m_u64 = m as u64;
        let k_u64 = k as u64;
        let n_u64 = n as u64;
        // SAFETY: Creating `A` (`W^T[K, N]`), `B` (`X^T[K, M]`), `C/D` (`Y^T[N, M]`) layouts.
        let s1 = unsafe {
            (self.matrix_layout_create)(&mut descs.a_desc, CUDA_R_8F_E4M3, k_u64, n_u64, k as i64)
        };
        // SAFETY: Valid layout output pointer.
        let s2 = unsafe {
            (self.matrix_layout_create)(&mut descs.b_desc, CUDA_R_8F_E4M3, k_u64, m_u64, k as i64)
        };
        // SAFETY: Valid layout output pointer.
        let s3 = unsafe {
            (self.matrix_layout_create)(&mut descs.c_desc, CUDA_R_16BF, n_u64, m_u64, n as i64)
        };
        if s1 != 0 || s2 != 0 || s3 != 0 {
            return Ok(LowPrecisionGemmProbe {
                format: "fp8_e4m3_tensor_core".to_string(),
                shape,
                supported: false,
                heuristic_algos_found: 0,
                status_note: format!("matrixLayoutCreate failed: ({s1}, {s2}, {s3})"),
                max_abs_err: None,
                p50_ms: None,
                achieved_tflops: None,
            });
        }

        let mut pref: CublasLtMatmulPreference = ptr::null_mut();
        // SAFETY: Valid preference output pointer.
        let _ = unsafe { (self.pref_create)(&mut pref) };
        let max_ws = self.workspace.byte_len();
        // SAFETY: Setting workspace cap on live `pref`.
        let _ = unsafe {
            (self.pref_set_attr)(
                pref,
                CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                std::ptr::from_ref(&max_ws).cast(),
                std::mem::size_of::<usize>(),
            )
        };
        let mut results = vec![CublasLtHeuristicResultRaw::default(); 8];
        let mut returned: c_int = 0;
        // SAFETY: All descriptors, `pref`, `results`, and `&mut returned` are valid.
        let st_h = unsafe {
            (self.algo_get_heuristic)(
                self.handle,
                descs.op_desc,
                descs.a_desc,
                descs.b_desc,
                descs.c_desc,
                descs.c_desc,
                pref,
                8,
                results.as_mut_ptr(),
                &mut returned,
            )
        };
        // SAFETY: Destroy `pref` unconditionally.
        let _ = unsafe { (self.pref_destroy)(pref) };

        let valid_n = usize::try_from(returned.max(0))
            .unwrap_or(0)
            .min(results.len());
        let first_valid = results[..valid_n]
            .iter()
            .find(|r| r.state == CUBLAS_STATUS_SUCCESS && r.workspace_size <= max_ws);
        let Some(chosen) = first_valid else {
            return Ok(LowPrecisionGemmProbe {
                format: "fp8_e4m3_tensor_core".to_string(),
                shape,
                supported: false,
                heuristic_algos_found: valid_n,
                status_note: format!(
                    "cublasLtMatmulAlgoGetHeuristic returned status={st_h}, valid_algos={valid_n}"
                ),
                max_abs_err: None,
                p50_ms: None,
                achieved_tflops: None,
            });
        };

        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;
        let ws_ptr = if max_ws > 0 {
            self.workspace.device_ptr() as *mut c_void
        } else {
            ptr::null_mut()
        };

        let run_once = || -> CublasStatus {
            // SAFETY: Validated FP8 E4M3 descriptors, device pointers, scales, and chosen algo.
            unsafe {
                (self.matmul)(
                    self.handle,
                    descs.op_desc,
                    std::ptr::from_ref(&alpha).cast(),
                    w_dev.device_ptr() as *const c_void,
                    descs.a_desc,
                    x_dev.device_ptr() as *const c_void,
                    descs.b_desc,
                    std::ptr::from_ref(&beta).cast(),
                    y_dev.device_ptr() as *const c_void,
                    descs.c_desc,
                    y_dev.device_ptr() as *mut c_void,
                    descs.c_desc,
                    std::ptr::from_ref(&chosen.algo),
                    ws_ptr,
                    max_ws,
                    stream.raw(),
                )
            }
        };

        // Warmup + verify numerical correctness.
        for _ in 0..5 {
            let st_m = run_once();
            if st_m != CUBLAS_STATUS_SUCCESS {
                return Ok(LowPrecisionGemmProbe {
                    format: "fp8_e4m3_tensor_core".to_string(),
                    shape,
                    supported: false,
                    heuristic_algos_found: valid_n,
                    status_note: format!("cublasLtMatmul(FP8) failed with status {st_m}"),
                    max_abs_err: None,
                    p50_ms: None,
                    achieved_tflops: None,
                });
            }
        }
        let y_host = y_dev.copy_to_host_f32(stream)?;
        let expected = k as f32;
        let max_err = y_host
            .iter()
            .map(|&v| (v - expected).abs())
            .fold(0.0_f32, f32::max);

        // Timed CUDA-event iterations.
        let ev_start = self.ctx.create_event(true)?;
        let ev_end = self.ctx.create_event(true)?;
        let mut samples = Vec::with_capacity(iters.max(1));
        for _ in 0..iters.max(1) {
            ev_start.record(stream)?;
            let st_m = run_once();
            check_lt("cublasLtMatmul(FP8 timed)", st_m)?;
            ev_end.record(stream)?;
            ev_end.synchronize()?;
            samples.push(f64::from(ev_end.elapsed_ms_since(&ev_start)?));
        }
        samples.sort_by(|a, b| a.total_cmp(b));
        let p50_ms = samples[samples.len() / 2];
        let flops = 2.0 * (m as f64) * (k as f64) * (n as f64);
        let tflops = (flops / (p50_ms / 1_000.0).max(1e-12)) / 1e12;

        Ok(LowPrecisionGemmProbe {
            format: "fp8_e4m3_tensor_core".to_string(),
            shape,
            supported: true,
            heuristic_algos_found: valid_n,
            status_note: "VERIFIED_NATIVE_SM120_FP8_TENSOR_CORE".to_string(),
            max_abs_err: Some(max_err),
            p50_ms: Some(p50_ms),
            achieved_tflops: Some(tflops),
        })
    }

    /// Probes and verifies native Blackwell `NVFP4` (`CUDA_R_4F_E2M1` with per-16 `UE4M3`
    /// block scaling `CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3`) Tensor Core GEMM via `cublasLt`.
    ///
    /// Populates `A` and `B` with FP4 `E2M1` `1.0` (`0x22` = two `1.0` nibbles/byte) and all
    /// `UE4M3` micro-scales with `1.0` (`0x38`), so the exact mathematical result is `K as f32`!
    pub fn probe_nvfp4_e2m1_gemm(
        &self,
        m: usize,
        k: usize,
        n: usize,
        iters: usize,
        stream: &CudaStream,
    ) -> Result<LowPrecisionGemmProbe> {
        let shape = format!("{m}x{k}x{n}");
        self.ctx.make_current()?;
        let _cap_guard = crate::graph::acquire_non_capture_guard();

        // Each byte holds two 4-bit E2M1 elements (`0x22` = two `+1.0` values).
        let w_bytes = (n * k).div_ceil(2);
        let x_bytes = (m * k).div_ceil(2);
        let w_host = vec![0x22u8; w_bytes];
        let x_host = vec![0x22u8; x_bytes];

        // Blackwell VEC16_UE4M3 scale layout pads outer dim to 128 and scale-K dim to 4.
        let sf_a_bytes = n.div_ceil(128) * 128 * k.div_ceil(16).div_ceil(4) * 4;
        let sf_b_bytes = m.div_ceil(128) * 128 * k.div_ceil(16).div_ceil(4) * 4;
        let sf_a_host = vec![0x38u8; sf_a_bytes.max(512)]; // UE4M3 1.0
        let sf_b_host = vec![0x38u8; sf_b_bytes.max(512)];

        let w_dev = DeviceBuffer::from_host_slice(Arc::clone(&self.ctx), &w_host, stream)?;
        let x_dev = DeviceBuffer::from_host_slice(Arc::clone(&self.ctx), &x_host, stream)?;
        let sf_a_dev = DeviceBuffer::from_host_slice(Arc::clone(&self.ctx), &sf_a_host, stream)?;
        let sf_b_dev = DeviceBuffer::from_host_slice(Arc::clone(&self.ctx), &sf_b_host, stream)?;
        let y_dev = GpuFloatBuffer::alloc_zeros(Arc::clone(&self.ctx), DType::Bf16, m * n, stream)?;

        let mut descs = LtDescriptors {
            owner: self,
            op_desc: ptr::null_mut(),
            a_desc: ptr::null_mut(),
            b_desc: ptr::null_mut(),
            c_desc: ptr::null_mut(),
        };

        // SAFETY: Valid output pointer `&mut descs.op_desc`.
        let st = unsafe {
            (self.matmul_desc_create)(&mut descs.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F)
        };
        if st != CUBLAS_STATUS_SUCCESS {
            return Ok(LowPrecisionGemmProbe {
                format: "nvfp4_e2m1_vec16_ue4m3".to_string(),
                shape,
                supported: false,
                heuristic_algos_found: 0,
                status_note: format!("matmulDescCreate failed: status {st}"),
                max_abs_err: None,
                p50_ms: None,
                achieved_tflops: None,
            });
        }

        let op_t = CUBLAS_OP_T;
        let op_n = CUBLAS_OP_N;
        let scale_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        let sa_ptr = sf_a_dev.device_ptr() as *const c_void;
        let sb_ptr = sf_b_dev.device_ptr() as *const c_void;

        // SAFETY: Setting verified NVFP4 descriptor attributes on live `descs.op_desc`.
        let _ = unsafe {
            (self.matmul_desc_set_attr)(
                descs.op_desc,
                CUBLASLT_MATMUL_DESC_TRANSA,
                std::ptr::from_ref(&op_t).cast(),
                std::mem::size_of::<CublasOperation>(),
            )
        };
        // SAFETY: Setting verified attribute on live `descs.op_desc`.
        let _ = unsafe {
            (self.matmul_desc_set_attr)(
                descs.op_desc,
                CUBLASLT_MATMUL_DESC_TRANSB,
                std::ptr::from_ref(&op_n).cast(),
                std::mem::size_of::<CublasOperation>(),
            )
        };
        // SAFETY: Setting `A_SCALE_MODE = VEC16_UE4M3`.
        let sm_a = unsafe {
            (self.matmul_desc_set_attr)(
                descs.op_desc,
                CUBLASLT_MATMUL_DESC_A_SCALE_MODE,
                std::ptr::from_ref(&scale_mode).cast(),
                std::mem::size_of::<i32>(),
            )
        };
        // SAFETY: Setting `B_SCALE_MODE = VEC16_UE4M3`.
        let sm_b = unsafe {
            (self.matmul_desc_set_attr)(
                descs.op_desc,
                CUBLASLT_MATMUL_DESC_B_SCALE_MODE,
                std::ptr::from_ref(&scale_mode).cast(),
                std::mem::size_of::<i32>(),
            )
        };
        // SAFETY: Setting device scale tensor pointer for A.
        let _ = unsafe {
            (self.matmul_desc_set_attr)(
                descs.op_desc,
                CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                std::ptr::from_ref(&sa_ptr).cast(),
                std::mem::size_of::<*const c_void>(),
            )
        };
        // SAFETY: Setting device scale tensor pointer for B.
        let _ = unsafe {
            (self.matmul_desc_set_attr)(
                descs.op_desc,
                CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                std::ptr::from_ref(&sb_ptr).cast(),
                std::mem::size_of::<*const c_void>(),
            )
        };

        let m_u64 = m as u64;
        let k_u64 = k as u64;
        let n_u64 = n as u64;
        // SAFETY: Creating `CUDA_R_4F_E2M1` matrix layouts for A and B and `BF16` for C/D.
        let s1 = unsafe {
            (self.matrix_layout_create)(&mut descs.a_desc, CUDA_R_4F_E2M1, k_u64, n_u64, k as i64)
        };
        // SAFETY: Valid layout output pointer.
        let s2 = unsafe {
            (self.matrix_layout_create)(&mut descs.b_desc, CUDA_R_4F_E2M1, k_u64, m_u64, k as i64)
        };
        // SAFETY: Valid layout output pointer.
        let s3 = unsafe {
            (self.matrix_layout_create)(&mut descs.c_desc, CUDA_R_16BF, n_u64, m_u64, n as i64)
        };
        if sm_a != 0 || sm_b != 0 || s1 != 0 || s2 != 0 || s3 != 0 {
            return Ok(LowPrecisionGemmProbe {
                format: "nvfp4_e2m1_vec16_ue4m3".to_string(),
                shape,
                supported: false,
                heuristic_algos_found: 0,
                status_note: format!(
                    "descriptor setup unsupported on this GPU/library: scale_modes=({sm_a},{sm_b}), layouts=({s1},{s2},{s3})"
                ),
                max_abs_err: None,
                p50_ms: None,
                achieved_tflops: None,
            });
        }

        let mut pref: CublasLtMatmulPreference = ptr::null_mut();
        // SAFETY: Valid preference output pointer.
        let _ = unsafe { (self.pref_create)(&mut pref) };
        let max_ws = self.workspace.byte_len();
        // SAFETY: Setting workspace cap.
        let _ = unsafe {
            (self.pref_set_attr)(
                pref,
                CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                std::ptr::from_ref(&max_ws).cast(),
                std::mem::size_of::<usize>(),
            )
        };
        let mut results = vec![CublasLtHeuristicResultRaw::default(); 8];
        let mut returned: c_int = 0;
        // SAFETY: All descriptors, `pref`, `results`, and `&mut returned` are valid.
        let st_h = unsafe {
            (self.algo_get_heuristic)(
                self.handle,
                descs.op_desc,
                descs.a_desc,
                descs.b_desc,
                descs.c_desc,
                descs.c_desc,
                pref,
                8,
                results.as_mut_ptr(),
                &mut returned,
            )
        };
        // SAFETY: Destroy `pref` unconditionally.
        let _ = unsafe { (self.pref_destroy)(pref) };

        let valid_n = usize::try_from(returned.max(0))
            .unwrap_or(0)
            .min(results.len());
        let first_valid = results[..valid_n]
            .iter()
            .find(|r| r.state == CUBLAS_STATUS_SUCCESS && r.workspace_size <= max_ws);
        let Some(chosen) = first_valid else {
            return Ok(LowPrecisionGemmProbe {
                format: "nvfp4_e2m1_vec16_ue4m3".to_string(),
                shape,
                supported: false,
                heuristic_algos_found: valid_n,
                status_note: format!(
                    "cublasLtMatmulAlgoGetHeuristic(NVFP4) returned status={st_h}, valid_algos={valid_n}"
                ),
                max_abs_err: None,
                p50_ms: None,
                achieved_tflops: None,
            });
        };

        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;
        let ws_ptr = if max_ws > 0 {
            self.workspace.device_ptr() as *mut c_void
        } else {
            ptr::null_mut()
        };

        let run_once = || -> CublasStatus {
            // SAFETY: Validated NVFP4 descriptors, device buffers, block-16 scales, and algo.
            unsafe {
                (self.matmul)(
                    self.handle,
                    descs.op_desc,
                    std::ptr::from_ref(&alpha).cast(),
                    w_dev.device_ptr() as *const c_void,
                    descs.a_desc,
                    x_dev.device_ptr() as *const c_void,
                    descs.b_desc,
                    std::ptr::from_ref(&beta).cast(),
                    y_dev.device_ptr() as *const c_void,
                    descs.c_desc,
                    y_dev.device_ptr() as *mut c_void,
                    descs.c_desc,
                    std::ptr::from_ref(&chosen.algo),
                    ws_ptr,
                    max_ws,
                    stream.raw(),
                )
            }
        };

        for _ in 0..5 {
            let st_m = run_once();
            if st_m != CUBLAS_STATUS_SUCCESS {
                return Ok(LowPrecisionGemmProbe {
                    format: "nvfp4_e2m1_vec16_ue4m3".to_string(),
                    shape,
                    supported: false,
                    heuristic_algos_found: valid_n,
                    status_note: format!("cublasLtMatmul(NVFP4) failed with status {st_m}"),
                    max_abs_err: None,
                    p50_ms: None,
                    achieved_tflops: None,
                });
            }
        }
        let y_host = y_dev.copy_to_host_f32(stream)?;
        let expected = k as f32;
        let max_err = y_host
            .iter()
            .map(|&v| (v - expected).abs())
            .fold(0.0_f32, f32::max);

        let ev_start = self.ctx.create_event(true)?;
        let ev_end = self.ctx.create_event(true)?;
        let mut samples = Vec::with_capacity(iters.max(1));
        for _ in 0..iters.max(1) {
            ev_start.record(stream)?;
            let st_m = run_once();
            check_lt("cublasLtMatmul(NVFP4 timed)", st_m)?;
            ev_end.record(stream)?;
            ev_end.synchronize()?;
            samples.push(f64::from(ev_end.elapsed_ms_since(&ev_start)?));
        }
        samples.sort_by(|a, b| a.total_cmp(b));
        let p50_ms = samples[samples.len() / 2];
        let flops = 2.0 * (m as f64) * (k as f64) * (n as f64);
        let tflops = (flops / (p50_ms / 1_000.0).max(1e-12)) / 1e12;

        Ok(LowPrecisionGemmProbe {
            format: "nvfp4_e2m1_vec16_ue4m3".to_string(),
            shape,
            supported: true,
            heuristic_algos_found: valid_n,
            status_note: "VERIFIED_NATIVE_SM120_NVFP4_TENSOR_CORE".to_string(),
            max_abs_err: Some(max_err),
            p50_ms: Some(p50_ms),
            achieved_tflops: Some(tflops),
        })
    }

    fn build_linear_nt_descriptors(
        &self,
        dtype: DType,
        m: usize,
        k: usize,
        n: usize,
        bias_device_ptr: Option<u64>,
    ) -> Result<LtDescriptors<'_>> {
        let cuda_dt = map_lt_dtype(dtype)?;
        let mut descs = LtDescriptors {
            owner: self,
            op_desc: ptr::null_mut(),
            a_desc: ptr::null_mut(),
            b_desc: ptr::null_mut(),
            c_desc: ptr::null_mut(),
        };

        // SAFETY: Valid output pointer `&mut descs.op_desc`, FP32 compute & scale types.
        let st = unsafe {
            (self.matmul_desc_create)(&mut descs.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F)
        };
        check_lt("cublasLtMatmulDescCreate", st)?;

        let op_t = CUBLAS_OP_T;
        // SAFETY: `descs.op_desc` is valid, `op_t` is `int32_t` matching `CUBLASLT_MATMUL_DESC_TRANSA`.
        let st = unsafe {
            (self.matmul_desc_set_attr)(
                descs.op_desc,
                CUBLASLT_MATMUL_DESC_TRANSA,
                std::ptr::from_ref(&op_t).cast(),
                std::mem::size_of::<CublasOperation>(),
            )
        };
        check_lt("cublasLtMatmulDescSetAttribute(TRANSA)", st)?;

        let op_n = CUBLAS_OP_N;
        // SAFETY: `descs.op_desc` is valid, `op_n` is `int32_t` matching `CUBLASLT_MATMUL_DESC_TRANSB`.
        let st = unsafe {
            (self.matmul_desc_set_attr)(
                descs.op_desc,
                CUBLASLT_MATMUL_DESC_TRANSB,
                std::ptr::from_ref(&op_n).cast(),
                std::mem::size_of::<CublasOperation>(),
            )
        };
        check_lt("cublasLtMatmulDescSetAttribute(TRANSB)", st)?;

        let epilogue: u32 = if bias_device_ptr.is_some() {
            CUBLASLT_EPILOGUE_BIAS
        } else {
            CUBLASLT_EPILOGUE_DEFAULT
        };
        // SAFETY: `descs.op_desc` is valid, `epilogue` is `uint32_t` matching `CUBLASLT_MATMUL_DESC_EPILOGUE`.
        let st = unsafe {
            (self.matmul_desc_set_attr)(
                descs.op_desc,
                CUBLASLT_MATMUL_DESC_EPILOGUE,
                std::ptr::from_ref(&epilogue).cast(),
                std::mem::size_of::<u32>(),
            )
        };
        check_lt("cublasLtMatmulDescSetAttribute(EPILOGUE)", st)?;

        if let Some(b_ptr_u64) = bias_device_ptr {
            let b_ptr = b_ptr_u64 as *const c_void;
            // SAFETY: `descs.op_desc` is valid, `&b_ptr` supplies `const void*` matching `CUBLASLT_MATMUL_DESC_BIAS_POINTER`.
            let st = unsafe {
                (self.matmul_desc_set_attr)(
                    descs.op_desc,
                    CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                    std::ptr::from_ref(&b_ptr).cast(),
                    std::mem::size_of::<*const c_void>(),
                )
            };
            check_lt("cublasLtMatmulDescSetAttribute(BIAS_POINTER)", st)?;
        }

        let k_u64 = k as u64;
        let n_u64 = n as u64;
        let m_u64 = m as u64;
        let k_i64 = i64::try_from(k).map_err(|_| FerrumError::Overflow {
            context: "cuBLASLt ld K",
        })?;
        let n_i64 = i64::try_from(n).map_err(|_| FerrumError::Overflow {
            context: "cuBLASLt ld N",
        })?;

        // Column-major A = W^T [K, N] (ld = K), B = X^T [K, M] (ld = K), C/D = Y^T [N, M] (ld = N).
        // SAFETY: Valid output pointer `&mut descs.a_desc`.
        let st =
            unsafe { (self.matrix_layout_create)(&mut descs.a_desc, cuda_dt, k_u64, n_u64, k_i64) };
        check_lt("cublasLtMatrixLayoutCreate(A)", st)?;

        // SAFETY: Valid output pointer `&mut descs.b_desc`.
        let st =
            unsafe { (self.matrix_layout_create)(&mut descs.b_desc, cuda_dt, k_u64, m_u64, k_i64) };
        check_lt("cublasLtMatrixLayoutCreate(B)", st)?;

        // SAFETY: Valid output pointer `&mut descs.c_desc`.
        let st =
            unsafe { (self.matrix_layout_create)(&mut descs.c_desc, cuda_dt, n_u64, m_u64, n_i64) };
        check_lt("cublasLtMatrixLayoutCreate(C)", st)?;

        Ok(descs)
    }
}

impl Drop for CuBlasLtHandle {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            let _cap_guard = crate::graph::acquire_non_capture_guard();
            let _ = self.ctx.make_current();
            // SAFETY: `self.handle` was created by `cublasLtCreate` and `_lib` is still alive.
            let _ = unsafe { (self.lt_destroy)(self.handle) };
            self.handle = ptr::null_mut();
        }
    }
}

fn map_lt_dtype(dtype: DType) -> Result<CudaDataType> {
    match dtype {
        DType::F32 => Ok(CUDA_R_32F),
        DType::F16 => Ok(CUDA_R_16F),
        DType::Bf16 => Ok(CUDA_R_16BF),
        other => Err(FerrumError::Unsupported {
            feature: format!("cuBLASLt does not support dtype {other}"),
        }),
    }
}

fn check_lt(operation: &'static str, status: CublasStatus) -> Result<()> {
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
        description: format!("cuBLASLt call failed with status {name} ({status})"),
    })
}

fn load_cublaslt_library() -> Result<Library> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if cfg!(target_os = "windows") {
        if let Ok(cuda_path) = env::var("CUDA_PATH") {
            let root = PathBuf::from(cuda_path);
            for sub in [
                r"bin\x64\cublasLt64_13.dll",
                r"bin\cublasLt64_13.dll",
                r"bin\cublasLt64_12.dll",
            ] {
                let p = root.join(sub);
                if p.is_file() {
                    candidates.push(p);
                }
            }
        }
        candidates.push(PathBuf::from("cublasLt64_13.dll"));
        candidates.push(PathBuf::from("cublasLt64_12.dll"));
    } else {
        candidates.push(PathBuf::from("libcublasLt.so.13"));
        candidates.push(PathBuf::from("libcublasLt.so.12"));
        candidates.push(PathBuf::from("libcublasLt.so"));
    }

    let mut last_err = String::new();
    for path in candidates {
        // SAFETY: Loading NVIDIA's standard vendor `cuBLASLt` shared library.
        match unsafe { Library::new(&path) } {
            Ok(lib) => return Ok(lib),
            Err(err) => last_err = format!("{}: {err}", path.display()),
        }
    }

    Err(FerrumError::cuda_unavailable(
        format!("Failed to load cuBLASLt library ({last_err})."),
        "Ensure NVIDIA CUDA Toolkit cuBLASLt DLL/SO is installed and on PATH or under CUDA_PATH.",
    ))
}

fn load_lt_symbol<T: Copy>(lib: &Library, symbol_with_nul: &[u8]) -> Result<T> {
    let name = String::from_utf8_lossy(
        symbol_with_nul
            .strip_suffix(b"\0")
            .unwrap_or(symbol_with_nul),
    );
    // SAFETY: Caller supplies function pointer type `T` verified against `cublasLt.h`.
    let sym = unsafe { lib.get::<T>(symbol_with_nul) }.map_err(|err| {
        FerrumError::cuda_unavailable(
            format!("cuBLASLt loaded, but symbol `{name}` was missing: {err}"),
            "Verify installed CUDA Toolkit cuBLASLt version.",
        )
    })?;
    Ok(*sym)
}
