//! Narrow, documented FFI bindings to the NVIDIA CUDA Driver API.
//!
//! Every function signature, flag, and `CUdevice_attribute` discriminant in this
//! module was verified directly against CUDA Toolkit `cuda.h` (`CUDA_VERSION 13050`).
//! All `unsafe` operations are isolated to single-op blocks obeying Clippy's
//! `undocumented_unsafe_blocks` and `multiple_unsafe_ops_per_block` deny lints.

use std::ffi::{CStr, c_char, c_int, c_uchar, c_uint, c_void};
use std::fmt;
use std::ptr;

use ferrum_core::{CudaDriverVersion, FerrumError, Result};
use libloading::Library;

use crate::probe::parse_c_string_buffer;

/// Raw `CUresult` status code (`0 == CUDA_SUCCESS`).
pub type CuResult = c_int;

/// Raw `CUdevice` handle (`typedef int CUdevice_v1; typedef CUdevice_v1 CUdevice;`).
pub type CuDevice = c_int;

/// Raw `CUdeviceptr` (64-bit GPU virtual address on 64-bit platforms).
pub type CuDevicePtr = u64;

/// Opaque `CUcontext` pointer handle.
pub type CuContext = *mut c_void;

/// Opaque `CUstream` pointer handle.
pub type CuStream = *mut c_void;

/// Opaque `CUevent` pointer handle.
pub type CuEvent = *mut c_void;

/// Opaque `CUmodule` pointer handle.
pub type CuModule = *mut c_void;

/// Opaque `CUfunction` pointer handle.
pub type CuFunction = *mut c_void;

/// Opaque `CUgraph` pointer handle.
pub type CuGraph = *mut c_void;

/// Opaque `CUgraphExec` pointer handle.
pub type CuGraphExec = *mut c_void;

/// Opaque `CUgraphNode` pointer handle.
pub type CuGraphNode = *mut c_void;

/// `CUDA_SUCCESS` from `cuda.h` line 2749.
pub const CUDA_SUCCESS: CuResult = 0;

/// `CUDA_ERROR_NOT_READY` from `cuda.h` line 3071 (returned by `cuEventQuery` while pending).
pub const CUDA_ERROR_NOT_READY: CuResult = 600;

/// `CU_STREAM_NON_BLOCKING` from `cuda.h` line 446.
pub const CU_STREAM_NON_BLOCKING: c_uint = 0x1;

/// `CU_STREAM_CAPTURE_MODE_THREAD_LOCAL` from `cuda.h` (capture does not restrict other threads).
pub const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_uint = 1;

/// `CU_STREAM_CAPTURE_STATUS_NONE` from `cuda.h`.
pub const CU_STREAM_CAPTURE_STATUS_NONE: c_int = 0;
/// `CU_STREAM_CAPTURE_STATUS_ACTIVE` from `cuda.h`.
pub const CU_STREAM_CAPTURE_STATUS_ACTIVE: c_int = 1;
/// `CU_STREAM_CAPTURE_STATUS_INVALIDATED` from `cuda.h`.
pub const CU_STREAM_CAPTURE_STATUS_INVALIDATED: c_int = 2;

/// `CU_EVENT_DEFAULT` from `cuda.h` line 473 (enables timing).
pub const CU_EVENT_DEFAULT: c_uint = 0x0;

/// `CU_EVENT_DISABLE_TIMING` from `cuda.h` line 475 (lower-overhead sync fence).
pub const CU_EVENT_DISABLE_TIMING: c_uint = 0x2;

/// `CU_MEMHOSTALLOC_PORTABLE` from `cuda.h` line 3480.
pub const CU_MEMHOSTALLOC_PORTABLE: c_uint = 0x1;

/// Verified `CUdevice_attribute` enum discriminants from `cuda.h`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum DeviceAttribute {
    MaxThreadsPerBlock = 1,
    MaxBlockDimX = 2,
    MaxBlockDimY = 3,
    MaxBlockDimZ = 4,
    MaxGridDimX = 5,
    MaxGridDimY = 6,
    MaxGridDimZ = 7,
    MaxSharedMemoryPerBlock = 8,
    WarpSize = 10,
    MaxRegistersPerBlock = 12,
    ClockRateKhz = 13,
    MultiprocessorCount = 16,
    PciBusId = 33,
    PciDeviceId = 34,
    TccDriver = 35,
    MemoryClockRateKhz = 36,
    GlobalMemoryBusWidthBits = 37,
    L2CacheSizeBytes = 38,
    MaxThreadsPerMultiprocessor = 39,
    AsyncEngineCount = 40,
    UnifiedAddressing = 41,
    ComputeCapabilityMajor = 75,
    ComputeCapabilityMinor = 76,
    MaxSharedMemoryPerMultiprocessor = 81,
    MaxRegistersPerMultiprocessor = 82,
    ManagedMemory = 83,
    ConcurrentManagedAccess = 89,
    ComputePreemptionSupported = 90,
    CooperativeLaunch = 95,
    MaxSharedMemoryPerBlockOptin = 97,
    VirtualMemoryManagementSupported = 102,
    MemoryPoolsSupported = 115,
}

type CuInitFn = unsafe extern "system" fn(flags: c_uint) -> CuResult;
type CuDriverGetVersionFn = unsafe extern "system" fn(driver_version: *mut c_int) -> CuResult;
type CuDeviceGetCountFn = unsafe extern "system" fn(count: *mut c_int) -> CuResult;
type CuDeviceGetFn = unsafe extern "system" fn(device: *mut CuDevice, ordinal: c_int) -> CuResult;
type CuDeviceGetNameFn =
    unsafe extern "system" fn(name: *mut c_char, len: c_int, dev: CuDevice) -> CuResult;
type CuDeviceTotalMemV2Fn = unsafe extern "system" fn(bytes: *mut usize, dev: CuDevice) -> CuResult;
type CuDeviceGetAttributeFn =
    unsafe extern "system" fn(pi: *mut c_int, attrib: c_int, dev: CuDevice) -> CuResult;
type CuGetErrorStrFn =
    unsafe extern "system" fn(error: CuResult, p_str: *mut *const c_char) -> CuResult;

// Primary context & synchronization
type CuDevicePrimaryCtxRetainFn =
    unsafe extern "system" fn(pctx: *mut CuContext, dev: CuDevice) -> CuResult;
type CuDevicePrimaryCtxReleaseV2Fn = unsafe extern "system" fn(dev: CuDevice) -> CuResult;
type CuCtxSetCurrentFn = unsafe extern "system" fn(ctx: CuContext) -> CuResult;
type CuCtxSynchronizeFn = unsafe extern "system" fn() -> CuResult;

// Device & pinned host memory
type CuMemAllocV2Fn = unsafe extern "system" fn(dptr: *mut CuDevicePtr, bytes: usize) -> CuResult;
type CuMemFreeV2Fn = unsafe extern "system" fn(dptr: CuDevicePtr) -> CuResult;
type CuMemHostAllocFn =
    unsafe extern "system" fn(pp: *mut *mut c_void, bytes: usize, flags: c_uint) -> CuResult;
type CuMemFreeHostFn = unsafe extern "system" fn(p: *mut c_void) -> CuResult;
type CuMemcpyHtoDV2Fn =
    unsafe extern "system" fn(dst: CuDevicePtr, src: *const c_void, bytes: usize) -> CuResult;
type CuMemcpyDtoHV2Fn =
    unsafe extern "system" fn(dst: *mut c_void, src: CuDevicePtr, bytes: usize) -> CuResult;
type CuMemcpyHtoDAsyncV2Fn = unsafe extern "system" fn(
    dst: CuDevicePtr,
    src: *const c_void,
    bytes: usize,
    stream: CuStream,
) -> CuResult;
type CuMemcpyDtoHAsyncV2Fn = unsafe extern "system" fn(
    dst: *mut c_void,
    src: CuDevicePtr,
    bytes: usize,
    stream: CuStream,
) -> CuResult;
type CuMemsetD8AsyncFn = unsafe extern "system" fn(
    dst: CuDevicePtr,
    uc: c_uchar,
    n: usize,
    stream: CuStream,
) -> CuResult;

// Streams & events
type CuStreamCreateFn =
    unsafe extern "system" fn(ph_stream: *mut CuStream, flags: c_uint) -> CuResult;
type CuStreamDestroyV2Fn = unsafe extern "system" fn(stream: CuStream) -> CuResult;
type CuStreamSynchronizeFn = unsafe extern "system" fn(stream: CuStream) -> CuResult;
type CuStreamWaitEventFn =
    unsafe extern "system" fn(stream: CuStream, event: CuEvent, flags: c_uint) -> CuResult;
type CuEventCreateFn = unsafe extern "system" fn(ph_event: *mut CuEvent, flags: c_uint) -> CuResult;
type CuEventDestroyV2Fn = unsafe extern "system" fn(event: CuEvent) -> CuResult;
type CuEventRecordFn = unsafe extern "system" fn(event: CuEvent, stream: CuStream) -> CuResult;
type CuEventSynchronizeFn = unsafe extern "system" fn(event: CuEvent) -> CuResult;
type CuEventQueryFn = unsafe extern "system" fn(event: CuEvent) -> CuResult;
type CuEventElapsedTimeV2Fn =
    unsafe extern "system" fn(ms: *mut f32, start: CuEvent, end: CuEvent) -> CuResult;

// Modules & kernel launch
type CuModuleLoadDataFn =
    unsafe extern "system" fn(module: *mut CuModule, image: *const c_void) -> CuResult;
type CuModuleUnloadFn = unsafe extern "system" fn(hmod: CuModule) -> CuResult;
type CuModuleGetFunctionFn = unsafe extern "system" fn(
    hfunc: *mut CuFunction,
    hmod: CuModule,
    name: *const c_char,
) -> CuResult;
type CuLaunchKernelFn = unsafe extern "system" fn(
    f: CuFunction,
    grid_dim_x: c_uint,
    grid_dim_y: c_uint,
    grid_dim_z: c_uint,
    block_dim_x: c_uint,
    block_dim_y: c_uint,
    block_dim_z: c_uint,
    shared_mem_bytes: c_uint,
    h_stream: CuStream,
    kernel_params: *mut *mut c_void,
    extra: *mut *mut c_void,
) -> CuResult;

// CUDA Graphs & Stream Capture (verified against CUDA 13.5 `cuda.h`)
type CuStreamBeginCaptureV2Fn =
    unsafe extern "system" fn(h_stream: CuStream, mode: c_uint) -> CuResult;
type CuStreamEndCaptureFn =
    unsafe extern "system" fn(h_stream: CuStream, ph_graph: *mut CuGraph) -> CuResult;
type CuStreamIsCapturingFn =
    unsafe extern "system" fn(h_stream: CuStream, capture_status: *mut c_int) -> CuResult;
type CuGraphGetNodesFn = unsafe extern "system" fn(
    h_graph: CuGraph,
    nodes: *mut CuGraphNode,
    num_nodes: *mut usize,
) -> CuResult;
type CuGraphInstantiateWithFlagsFn = unsafe extern "system" fn(
    ph_graph_exec: *mut CuGraphExec,
    h_graph: CuGraph,
    flags: u64,
) -> CuResult;
type CuGraphLaunchFn =
    unsafe extern "system" fn(h_graph_exec: CuGraphExec, h_stream: CuStream) -> CuResult;
type CuGraphExecDestroyFn = unsafe extern "system" fn(h_graph_exec: CuGraphExec) -> CuResult;
type CuGraphDestroyFn = unsafe extern "system" fn(h_graph: CuGraph) -> CuResult;

/// Owning wrapper around the dynamically loaded NVIDIA CUDA Driver API library.
///
/// Field drop order invariant: `_lib` is declared LAST so the shared library
/// stays loaded for the entire lifetime of every function pointer stored above it.
pub struct CudaDriverApi {
    cu_init: CuInitFn,
    cu_driver_get_version: CuDriverGetVersionFn,
    cu_device_get_count: CuDeviceGetCountFn,
    cu_device_get: CuDeviceGetFn,
    cu_device_get_name: CuDeviceGetNameFn,
    cu_device_total_mem_v2: CuDeviceTotalMemV2Fn,
    cu_device_get_attribute: CuDeviceGetAttributeFn,
    cu_get_error_name: CuGetErrorStrFn,
    cu_get_error_string: CuGetErrorStrFn,

    cu_device_primary_ctx_retain: CuDevicePrimaryCtxRetainFn,
    cu_device_primary_ctx_release_v2: CuDevicePrimaryCtxReleaseV2Fn,
    cu_ctx_set_current: CuCtxSetCurrentFn,
    cu_ctx_synchronize: CuCtxSynchronizeFn,

    cu_mem_alloc_v2: CuMemAllocV2Fn,
    cu_mem_free_v2: CuMemFreeV2Fn,
    cu_mem_host_alloc: CuMemHostAllocFn,
    cu_mem_free_host: CuMemFreeHostFn,
    cu_memcpy_htod_v2: CuMemcpyHtoDV2Fn,
    cu_memcpy_dtoh_v2: CuMemcpyDtoHV2Fn,
    cu_memcpy_htod_async_v2: CuMemcpyHtoDAsyncV2Fn,
    cu_memcpy_dtoh_async_v2: CuMemcpyDtoHAsyncV2Fn,
    cu_memset_d8_async: CuMemsetD8AsyncFn,

    cu_stream_create: CuStreamCreateFn,
    cu_stream_destroy_v2: CuStreamDestroyV2Fn,
    cu_stream_synchronize: CuStreamSynchronizeFn,
    cu_stream_wait_event: CuStreamWaitEventFn,
    cu_event_create: CuEventCreateFn,
    cu_event_destroy_v2: CuEventDestroyV2Fn,
    cu_event_record: CuEventRecordFn,
    cu_event_synchronize: CuEventSynchronizeFn,
    cu_event_query: CuEventQueryFn,
    cu_event_elapsed_time_v2: CuEventElapsedTimeV2Fn,

    cu_module_load_data: CuModuleLoadDataFn,
    cu_module_unload: CuModuleUnloadFn,
    cu_module_get_function: CuModuleGetFunctionFn,
    cu_launch_kernel: CuLaunchKernelFn,

    cu_stream_begin_capture_v2: CuStreamBeginCaptureV2Fn,
    cu_stream_end_capture: CuStreamEndCaptureFn,
    cu_stream_is_capturing: CuStreamIsCapturingFn,
    cu_graph_get_nodes: CuGraphGetNodesFn,
    cu_graph_instantiate_with_flags: CuGraphInstantiateWithFlagsFn,
    cu_graph_launch: CuGraphLaunchFn,
    cu_graph_exec_destroy: CuGraphExecDestroyFn,
    cu_graph_destroy: CuGraphDestroyFn,

    _lib: Library,
}

// SAFETY: `CudaDriverApi` only holds immutable function pointers and the loaded
// `Library` handle; NVIDIA documents CUDA Driver API entry points as thread-safe
// when contexts are managed properly.
unsafe impl Send for CudaDriverApi {}
// SAFETY: Shared references to `CudaDriverApi` only invoke thread-safe driver functions.
unsafe impl Sync for CudaDriverApi {}

impl fmt::Debug for CudaDriverApi {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaDriverApi")
            .field("loaded", &true)
            .finish()
    }
}

impl CudaDriverApi {
    /// Dynamically loads the OS NVIDIA CUDA driver library and resolves all
    /// required P00–P02 Driver API symbols.
    pub fn load() -> Result<Self> {
        let candidates: &[&str] = if cfg!(target_os = "windows") {
            &["nvcuda.dll"]
        } else {
            &["libcuda.so.1", "libcuda.so"]
        };

        let mut last_error = String::new();
        let mut loaded_lib = None;

        for &candidate in candidates {
            // SAFETY: Loading the standard OS NVIDIA CUDA driver library (`nvcuda.dll`
            // on Windows, `libcuda.so.1` / `libcuda.so` on Unix). Load failures are
            // returned cleanly as typed errors.
            match unsafe { Library::new(candidate) } {
                Ok(lib) => {
                    loaded_lib = Some(lib);
                    break;
                }
                Err(err) => {
                    last_error = format!("{candidate}: {err}");
                }
            }
        }

        let lib = loaded_lib.ok_or_else(|| {
            FerrumError::cuda_unavailable(
                format!("Failed to load the NVIDIA CUDA Driver library ({last_error})."),
                "Install or repair the NVIDIA GPU driver (nvcuda.dll on Windows, libcuda.so.1 on Linux), or run FERRUM in CPU-only mode without --features cuda.",
            )
        })?;

        Ok(Self {
            cu_init: load_symbol(&lib, b"cuInit\0")?,
            cu_driver_get_version: load_symbol(&lib, b"cuDriverGetVersion\0")?,
            cu_device_get_count: load_symbol(&lib, b"cuDeviceGetCount\0")?,
            cu_device_get: load_symbol(&lib, b"cuDeviceGet\0")?,
            cu_device_get_name: load_symbol(&lib, b"cuDeviceGetName\0")?,
            cu_device_total_mem_v2: load_symbol(&lib, b"cuDeviceTotalMem_v2\0")?,
            cu_device_get_attribute: load_symbol(&lib, b"cuDeviceGetAttribute\0")?,
            cu_get_error_name: load_symbol(&lib, b"cuGetErrorName\0")?,
            cu_get_error_string: load_symbol(&lib, b"cuGetErrorString\0")?,

            cu_device_primary_ctx_retain: load_symbol(&lib, b"cuDevicePrimaryCtxRetain\0")?,
            cu_device_primary_ctx_release_v2: load_symbol(&lib, b"cuDevicePrimaryCtxRelease_v2\0")?,
            cu_ctx_set_current: load_symbol(&lib, b"cuCtxSetCurrent\0")?,
            cu_ctx_synchronize: load_symbol(&lib, b"cuCtxSynchronize\0")?,

            cu_mem_alloc_v2: load_symbol(&lib, b"cuMemAlloc_v2\0")?,
            cu_mem_free_v2: load_symbol(&lib, b"cuMemFree_v2\0")?,
            cu_mem_host_alloc: load_symbol(&lib, b"cuMemHostAlloc\0")?,
            cu_mem_free_host: load_symbol(&lib, b"cuMemFreeHost\0")?,
            cu_memcpy_htod_v2: load_symbol(&lib, b"cuMemcpyHtoD_v2\0")?,
            cu_memcpy_dtoh_v2: load_symbol(&lib, b"cuMemcpyDtoH_v2\0")?,
            cu_memcpy_htod_async_v2: load_symbol(&lib, b"cuMemcpyHtoDAsync_v2\0")?,
            cu_memcpy_dtoh_async_v2: load_symbol(&lib, b"cuMemcpyDtoHAsync_v2\0")?,
            cu_memset_d8_async: load_symbol(&lib, b"cuMemsetD8Async\0")?,

            cu_stream_create: load_symbol(&lib, b"cuStreamCreate\0")?,
            cu_stream_destroy_v2: load_symbol(&lib, b"cuStreamDestroy_v2\0")?,
            cu_stream_synchronize: load_symbol(&lib, b"cuStreamSynchronize\0")?,
            cu_stream_wait_event: load_symbol(&lib, b"cuStreamWaitEvent\0")?,
            cu_event_create: load_symbol(&lib, b"cuEventCreate\0")?,
            cu_event_destroy_v2: load_symbol(&lib, b"cuEventDestroy_v2\0")?,
            cu_event_record: load_symbol(&lib, b"cuEventRecord\0")?,
            cu_event_synchronize: load_symbol(&lib, b"cuEventSynchronize\0")?,
            cu_event_query: load_symbol(&lib, b"cuEventQuery\0")?,
            cu_event_elapsed_time_v2: load_symbol(&lib, b"cuEventElapsedTime_v2\0")?,

            cu_module_load_data: load_symbol(&lib, b"cuModuleLoadData\0")?,
            cu_module_unload: load_symbol(&lib, b"cuModuleUnload\0")?,
            cu_module_get_function: load_symbol(&lib, b"cuModuleGetFunction\0")?,
            cu_launch_kernel: load_symbol(&lib, b"cuLaunchKernel\0")?,

            cu_stream_begin_capture_v2: load_symbol(&lib, b"cuStreamBeginCapture_v2\0")?,
            cu_stream_end_capture: load_symbol(&lib, b"cuStreamEndCapture\0")?,
            cu_stream_is_capturing: load_symbol(&lib, b"cuStreamIsCapturing\0")?,
            cu_graph_get_nodes: load_symbol(&lib, b"cuGraphGetNodes\0")?,
            cu_graph_instantiate_with_flags: load_symbol(&lib, b"cuGraphInstantiateWithFlags\0")?,
            cu_graph_launch: load_symbol(&lib, b"cuGraphLaunch\0")?,
            cu_graph_exec_destroy: load_symbol(&lib, b"cuGraphExecDestroy\0")?,
            cu_graph_destroy: load_symbol(&lib, b"cuGraphDestroy\0")?,

            _lib: lib,
        })
    }

    /// Calls `cuInit(0)` to initialize the CUDA Driver API for this process.
    pub fn init(&self) -> Result<()> {
        // SAFETY: `self.cu_init` is valid while `self._lib` is alive. Per `cuda.h`,
        // `flags` must be `0`, and repeated calls to `cuInit(0)` are safe and idempotent.
        let code = unsafe { (self.cu_init)(0) };
        self.check_result("cuInit", code)
    }

    /// Calls `cuDriverGetVersion` and decodes the raw integer into major/minor.
    pub fn driver_version(&self) -> Result<CudaDriverVersion> {
        let mut raw: c_int = 0;
        // SAFETY: `self.cu_driver_get_version` is valid while `self._lib` is alive,
        // and `&mut raw` is a valid, aligned, writable `c_int` pointer.
        let code = unsafe { (self.cu_driver_get_version)(&mut raw) };
        self.check_result("cuDriverGetVersion", code)?;
        CudaDriverVersion::from_raw(raw)
    }

    /// Calls `cuDeviceGetCount` and validates the returned count is non-negative.
    pub fn device_count(&self) -> Result<i32> {
        let mut count: c_int = 0;
        // SAFETY: `self.cu_device_get_count` is valid while `self._lib` is alive,
        // and `&mut count` is a valid, aligned, writable `c_int` pointer.
        let code = unsafe { (self.cu_device_get_count)(&mut count) };
        self.check_result("cuDeviceGetCount", code)?;
        if count < 0 {
            return Err(FerrumError::Internal {
                message: format!("cuDeviceGetCount returned negative device count: {count}"),
            });
        }
        Ok(count)
    }

    /// Calls `cuDeviceGet` for a validated device ordinal.
    pub fn device_get(&self, ordinal: i32) -> Result<CuDevice> {
        if ordinal < 0 {
            return Err(FerrumError::invalid_input(format!(
                "device ordinal must be non-negative, got {ordinal}"
            )));
        }
        let mut dev: CuDevice = 0;
        // SAFETY: `self.cu_device_get` is valid while `self._lib` is alive,
        // `&mut dev` is a valid writable `CUdevice` pointer, and `ordinal >= 0`.
        let code = unsafe { (self.cu_device_get)(&mut dev, ordinal) };
        self.check_result("cuDeviceGet", code)?;
        Ok(dev)
    }

    /// Calls `cuDeviceGetName` into a bounded zero-initialized stack buffer.
    pub fn device_name(&self, dev: CuDevice) -> Result<String> {
        let mut buf = [0u8; 256];
        let len = c_int::try_from(buf.len()).map_err(|_| FerrumError::Overflow {
            context: "cuDeviceGetName buffer length",
        })?;
        // SAFETY: `self.cu_device_get_name` is valid while `self._lib` is alive.
        // `buf.as_mut_ptr()` points to 256 writable bytes (`len == 256`), and `c_char`
        // has alignment 1 and size 1 matching `u8`.
        let code =
            unsafe { (self.cu_device_get_name)(buf.as_mut_ptr().cast::<c_char>(), len, dev) };
        self.check_result("cuDeviceGetName", code)?;
        Ok(parse_c_string_buffer(&buf))
    }

    /// Calls `cuDeviceTotalMem_v2` to query usable CUDA VRAM in bytes.
    pub fn device_total_mem(&self, dev: CuDevice) -> Result<u64> {
        let mut bytes: usize = 0;
        // SAFETY: `self.cu_device_total_mem_v2` is valid while `self._lib` is alive.
        // `&mut bytes` is a valid aligned `size_t` (`usize`) output pointer matching `cuda.h`.
        let code = unsafe { (self.cu_device_total_mem_v2)(&mut bytes, dev) };
        self.check_result("cuDeviceTotalMem_v2", code)?;
        u64::try_from(bytes).map_err(|_| FerrumError::Overflow {
            context: "cuDeviceTotalMem_v2 conversion to u64",
        })
    }

    /// Calls `cuDeviceGetAttribute` for a verified [`DeviceAttribute`].
    pub fn device_attribute(&self, dev: CuDevice, attr: DeviceAttribute) -> Result<i32> {
        let mut value: c_int = 0;
        // SAFETY: `self.cu_device_get_attribute` is valid while `self._lib` is alive.
        // `&mut value` is a valid aligned `c_int` output pointer and `attr as c_int`
        // is a verified `CUdevice_attribute` enum value from `cuda.h`.
        let code = unsafe { (self.cu_device_get_attribute)(&mut value, attr as c_int, dev) };
        self.check_result("cuDeviceGetAttribute", code)?;
        Ok(value)
    }

    /// Retains the device primary context (`cuDevicePrimaryCtxRetain`).
    pub fn primary_ctx_retain(&self, dev: CuDevice) -> Result<CuContext> {
        let _cap_guard = crate::graph::acquire_non_capture_guard();
        let mut ctx: CuContext = ptr::null_mut();
        // SAFETY: `self.cu_device_primary_ctx_retain` is valid while `self._lib` is alive,
        // and `&mut ctx` is a valid writable output pointer for `CUcontext`.
        let code = unsafe { (self.cu_device_primary_ctx_retain)(&mut ctx, dev) };
        self.check_result("cuDevicePrimaryCtxRetain", code)?;
        Ok(ctx)
    }

    /// Releases the device primary context (`cuDevicePrimaryCtxRelease_v2`).
    pub fn primary_ctx_release(&self, dev: CuDevice) -> Result<()> {
        let _cap_guard = crate::graph::acquire_non_capture_guard();
        // SAFETY: `self.cu_device_primary_ctx_release_v2` is valid while `self._lib` is alive.
        // Caller guarantees this matches a prior successful `primary_ctx_retain(dev)`.
        let code = unsafe { (self.cu_device_primary_ctx_release_v2)(dev) };
        self.check_result("cuDevicePrimaryCtxRelease_v2", code)
    }

    /// Binds `ctx` as the current thread's active CUDA context (`cuCtxSetCurrent`).
    ///
    /// # Safety
    /// `ctx` must be a valid retained `CUcontext` (or null to unbind).
    pub unsafe fn ctx_set_current(&self, ctx: CuContext) -> Result<()> {
        // SAFETY: Caller guarantees `ctx` is a live `CUcontext` handle or null.
        let code = unsafe { (self.cu_ctx_set_current)(ctx) };
        self.check_result("cuCtxSetCurrent", code)
    }

    /// Synchronizes all work on the current CUDA context (`cuCtxSynchronize`).
    pub fn ctx_synchronize(&self) -> Result<()> {
        let _cap_guard = crate::graph::acquire_non_capture_guard();
        // SAFETY: `self.cu_ctx_synchronize` is valid while `self._lib` is alive;
        // requires an active CUDA context on the calling thread.
        let code = unsafe { (self.cu_ctx_synchronize)() };
        self.check_result("cuCtxSynchronize", code)
    }

    /// Allocates `bytes` of device VRAM (`cuMemAlloc_v2`).
    pub fn mem_alloc(&self, bytes: usize) -> Result<CuDevicePtr> {
        if bytes == 0 {
            return Ok(0);
        }
        let _cap_guard = crate::graph::acquire_non_capture_guard();
        let mut dptr: CuDevicePtr = 0;
        // SAFETY: `self.cu_mem_alloc_v2` is valid while `self._lib` is alive,
        // `&mut dptr` is a valid aligned `CUdeviceptr` output pointer, and `bytes > 0`.
        let code = unsafe { (self.cu_mem_alloc_v2)(&mut dptr, bytes) };
        self.check_result("cuMemAlloc_v2", code)?;
        Ok(dptr)
    }

    /// Frees a device VRAM pointer (`cuMemFree_v2`).
    ///
    /// # Safety
    /// `dptr` must have been allocated by `mem_alloc` on the active context and must
    /// no longer be referenced by any in-flight kernel or async transfer.
    pub unsafe fn mem_free(&self, dptr: CuDevicePtr) -> Result<()> {
        if dptr == 0 {
            return Ok(());
        }
        let _cap_guard = crate::graph::acquire_non_capture_guard();
        // SAFETY: Caller guarantees `dptr` is a valid, unfreed device allocation
        // with no in-flight asynchronous accesses remaining.
        let code = unsafe { (self.cu_mem_free_v2)(dptr) };
        self.check_result("cuMemFree_v2", code)
    }

    /// Allocates `bytes` of page-locked (pinned) host memory (`cuMemHostAlloc`).
    pub fn mem_host_alloc(&self, bytes: usize, flags: c_uint) -> Result<*mut c_void> {
        if bytes == 0 {
            return Ok(ptr::null_mut());
        }
        let _cap_guard = crate::graph::acquire_non_capture_guard();
        let mut host_ptr: *mut c_void = ptr::null_mut();
        // SAFETY: `self.cu_mem_host_alloc` is valid while `self._lib` is alive,
        // `&mut host_ptr` is a valid writable output pointer, and `bytes > 0`.
        let code = unsafe { (self.cu_mem_host_alloc)(&mut host_ptr, bytes, flags) };
        self.check_result("cuMemHostAlloc", code)?;
        Ok(host_ptr)
    }

    /// Frees page-locked host memory (`cuMemFreeHost`).
    ///
    /// # Safety
    /// `host_ptr` must have been allocated by `mem_host_alloc` and have no in-flight DMA copies.
    pub unsafe fn mem_free_host(&self, host_ptr: *mut c_void) -> Result<()> {
        if host_ptr.is_null() {
            return Ok(());
        }
        let _cap_guard = crate::graph::acquire_non_capture_guard();
        // SAFETY: Caller guarantees `host_ptr` came from `mem_host_alloc` and is idle.
        let code = unsafe { (self.cu_mem_free_host)(host_ptr) };
        self.check_result("cuMemFreeHost", code)
    }

    /// Synchronous host-to-device copy (`cuMemcpyHtoD_v2`).
    ///
    /// # Safety
    /// `dst` must point to at least `bytes` valid device bytes, and `src` to at least
    /// `bytes` readable host bytes.
    pub unsafe fn memcpy_htod(
        &self,
        dst: CuDevicePtr,
        src: *const c_void,
        bytes: usize,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let _cap_guard = crate::graph::acquire_non_capture_guard();
        // SAFETY: Caller guarantees valid non-overlapping `dst` and `src` bounds of `bytes`.
        let code = unsafe { (self.cu_memcpy_htod_v2)(dst, src, bytes) };
        self.check_result("cuMemcpyHtoD_v2", code)
    }

    /// Synchronous device-to-host copy (`cuMemcpyDtoH_v2`).
    ///
    /// # Safety
    /// `dst` must point to at least `bytes` writable host bytes, and `src` to at least
    /// `bytes` readable device bytes.
    pub unsafe fn memcpy_dtoh(
        &self,
        dst: *mut c_void,
        src: CuDevicePtr,
        bytes: usize,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let _cap_guard = crate::graph::acquire_non_capture_guard();
        // SAFETY: Caller guarantees valid `dst` host and `src` device bounds of `bytes`.
        let code = unsafe { (self.cu_memcpy_dtoh_v2)(dst, src, bytes) };
        self.check_result("cuMemcpyDtoH_v2", code)
    }

    /// Asynchronous host-to-device copy (`cuMemcpyHtoDAsync_v2`).
    ///
    /// # Safety
    /// Both `dst` and `src` must remain valid and unmodified until `stream` completes
    /// this copy (for example, via a recorded `CudaEvent` or `cuStreamSynchronize`).
    pub unsafe fn memcpy_htod_async(
        &self,
        dst: CuDevicePtr,
        src: *const c_void,
        bytes: usize,
        stream: CuStream,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: Caller guarantees `dst`, `src`, and `stream` are valid for `bytes`
        // until stream completion.
        let code = unsafe { (self.cu_memcpy_htod_async_v2)(dst, src, bytes, stream) };
        self.check_result("cuMemcpyHtoDAsync_v2", code)
    }

    /// Asynchronous device-to-host copy (`cuMemcpyDtoHAsync_v2`).
    ///
    /// # Safety
    /// Both `dst` and `src` must remain valid and unaccessed by host until `stream` completes.
    pub unsafe fn memcpy_dtoh_async(
        &self,
        dst: *mut c_void,
        src: CuDevicePtr,
        bytes: usize,
        stream: CuStream,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: Caller guarantees `dst`, `src`, and `stream` are valid for `bytes`
        // until stream completion.
        let code = unsafe { (self.cu_memcpy_dtoh_async_v2)(dst, src, bytes, stream) };
        self.check_result("cuMemcpyDtoHAsync_v2", code)
    }

    /// Asynchronous byte memset on device memory (`cuMemsetD8Async`).
    ///
    /// # Safety
    /// `dst` must point to at least `bytes` valid writable device bytes on `stream`'s context.
    pub unsafe fn memset_d8_async(
        &self,
        dst: CuDevicePtr,
        value: u8,
        bytes: usize,
        stream: CuStream,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: Caller guarantees `dst` has at least `bytes` allocated device memory
        // and `stream` is valid.
        let code = unsafe { (self.cu_memset_d8_async)(dst, value, bytes, stream) };
        self.check_result("cuMemsetD8Async", code)
    }

    /// Creates a new CUDA stream (`cuStreamCreate`).
    pub fn stream_create(&self, flags: c_uint) -> Result<CuStream> {
        let _cap_guard = crate::graph::acquire_non_capture_guard();
        let mut stream: CuStream = ptr::null_mut();
        // SAFETY: `self.cu_stream_create` is valid while `self._lib` is alive,
        // and `&mut stream` is a valid writable `CUstream` output pointer.
        let code = unsafe { (self.cu_stream_create)(&mut stream, flags) };
        self.check_result("cuStreamCreate", code)?;
        Ok(stream)
    }

    /// Destroys a CUDA stream (`cuStreamDestroy_v2`).
    ///
    /// # Safety
    /// `stream` must be a valid stream handle not already destroyed.
    pub unsafe fn stream_destroy(&self, stream: CuStream) -> Result<()> {
        let _cap_guard = crate::graph::acquire_non_capture_guard();
        // SAFETY: Caller guarantees `stream` is a live `CUstream` handle.
        let code = unsafe { (self.cu_stream_destroy_v2)(stream) };
        self.check_result("cuStreamDestroy_v2", code)
    }

    /// Blocks host thread until all queued work on `stream` finishes (`cuStreamSynchronize`).
    ///
    /// # Safety
    /// `stream` must be a valid `CUstream` handle.
    pub unsafe fn stream_synchronize(&self, stream: CuStream) -> Result<()> {
        // SAFETY: Caller guarantees `stream` is a live `CUstream` handle.
        let code = unsafe { (self.cu_stream_synchronize)(stream) };
        self.check_result("cuStreamSynchronize", code)
    }

    /// Enqueues a GPU-side wait so `stream` waits for `event` without blocking CPU (`cuStreamWaitEvent`).
    ///
    /// # Safety
    /// Both `stream` and `event` must be valid handles on the same context.
    pub unsafe fn stream_wait_event(&self, stream: CuStream, event: CuEvent) -> Result<()> {
        // SAFETY: Caller guarantees `stream` and `event` are valid handles; flags must be 0.
        let code = unsafe { (self.cu_stream_wait_event)(stream, event, 0) };
        self.check_result("cuStreamWaitEvent", code)
    }

    /// Creates a new CUDA event (`cuEventCreate`).
    pub fn event_create(&self, flags: c_uint) -> Result<CuEvent> {
        let mut event: CuEvent = ptr::null_mut();
        // SAFETY: `self.cu_event_create` is valid while `self._lib` is alive,
        // and `&mut event` is a valid writable `CUevent` output pointer.
        let code = unsafe { (self.cu_event_create)(&mut event, flags) };
        self.check_result("cuEventCreate", code)?;
        Ok(event)
    }

    /// Destroys a CUDA event (`cuEventDestroy_v2`).
    ///
    /// # Safety
    /// `event` must be a live `CUevent` handle not already destroyed.
    pub unsafe fn event_destroy(&self, event: CuEvent) -> Result<()> {
        // SAFETY: Caller guarantees `event` is a live `CUevent` handle.
        let code = unsafe { (self.cu_event_destroy_v2)(event) };
        self.check_result("cuEventDestroy_v2", code)
    }

    /// Records `event` into `stream` (`cuEventRecord`).
    ///
    /// # Safety
    /// `event` and `stream` must be live handles on the active context.
    pub unsafe fn event_record(&self, event: CuEvent, stream: CuStream) -> Result<()> {
        // SAFETY: Caller guarantees `event` and `stream` are valid handles.
        let code = unsafe { (self.cu_event_record)(event, stream) };
        self.check_result("cuEventRecord", code)
    }

    /// Blocks host thread until `event` completes (`cuEventSynchronize`).
    ///
    /// # Safety
    /// `event` must be a live `CUevent` handle.
    pub unsafe fn event_synchronize(&self, event: CuEvent) -> Result<()> {
        // SAFETY: Caller guarantees `event` is a valid handle.
        let code = unsafe { (self.cu_event_synchronize)(event) };
        self.check_result("cuEventSynchronize", code)
    }

    /// Non-blocking completion check (`cuEventQuery`): `Ok(true)` if complete, `Ok(false)` if pending.
    ///
    /// # Safety
    /// `event` must be a live `CUevent` handle.
    pub unsafe fn event_query(&self, event: CuEvent) -> Result<bool> {
        // SAFETY: Caller guarantees `event` is a valid handle.
        let code = unsafe { (self.cu_event_query)(event) };
        if code == CUDA_SUCCESS {
            Ok(true)
        } else if code == CUDA_ERROR_NOT_READY {
            Ok(false)
        } else {
            self.check_result("cuEventQuery", code)?;
            Ok(false)
        }
    }

    /// Computes elapsed milliseconds between two completed timing events (`cuEventElapsedTime_v2`).
    ///
    /// # Safety
    /// Both `start` and `end` must be valid, completed timing-enabled `CUevent` handles.
    pub unsafe fn event_elapsed_ms(&self, start: CuEvent, end: CuEvent) -> Result<f32> {
        let mut ms: f32 = 0.0;
        // SAFETY: Caller guarantees `start` and `end` are valid completed timing events,
        // and `&mut ms` is a valid writable `f32` pointer.
        let code = unsafe { (self.cu_event_elapsed_time_v2)(&mut ms, start, end) };
        self.check_result("cuEventElapsedTime_v2", code)?;
        Ok(ms)
    }

    /// Loads a CUBIN binary image into the active CUDA context (`cuModuleLoadData`).
    pub fn module_load_data(&self, cubin_bytes: &[u8]) -> Result<CuModule> {
        if cubin_bytes.is_empty() {
            return Err(FerrumError::invalid_input(
                "CUBIN image slice must not be empty",
            ));
        }
        let _cap_guard = crate::graph::acquire_non_capture_guard();
        let mut module: CuModule = ptr::null_mut();
        // SAFETY: `cubin_bytes.as_ptr()` points to a valid embedded ELF CUBIN image
        // and `&mut module` is a valid writable `CUmodule` output pointer.
        let code = unsafe { (self.cu_module_load_data)(&mut module, cubin_bytes.as_ptr().cast()) };
        self.check_result("cuModuleLoadData", code)?;
        Ok(module)
    }

    /// Unloads a previously loaded CUDA module (`cuModuleUnload`).
    ///
    /// # Safety
    /// `module` must be a live `CUmodule` with no in-flight kernels from it.
    pub unsafe fn module_unload(&self, module: CuModule) -> Result<()> {
        let _cap_guard = crate::graph::acquire_non_capture_guard();
        // SAFETY: Caller guarantees `module` is live and idle.
        let code = unsafe { (self.cu_module_unload)(module) };
        self.check_result("cuModuleUnload", code)
    }

    /// Looks up a kernel entry point by C symbol name (`cuModuleGetFunction`).
    ///
    /// # Safety
    /// `module` must be a valid loaded `CUmodule`.
    pub unsafe fn module_get_function(&self, module: CuModule, name: &CStr) -> Result<CuFunction> {
        let mut func: CuFunction = ptr::null_mut();
        // SAFETY: Caller guarantees `module` is valid, `name.as_ptr()` is a valid
        // NUL-terminated C string, and `&mut func` is a valid writable output pointer.
        let code = unsafe { (self.cu_module_get_function)(&mut func, module, name.as_ptr()) };
        self.check_result("cuModuleGetFunction", code)?;
        Ok(func)
    }

    /// Launches a compiled CUDA kernel on `stream` (`cuLaunchKernel`).
    ///
    /// # Safety
    /// `func` and `stream` must belong to the active context, `grid`/`block` dimensions
    /// must satisfy device limits, and `params` must match the exact C ABI parameter
    /// list expected by `func`, with all device pointers valid until stream completion.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_kernel(
        &self,
        func: CuFunction,
        grid: [u32; 3],
        block: [u32; 3],
        shared_mem_bytes: u32,
        stream: CuStream,
        params: &mut [*mut c_void],
    ) -> Result<()> {
        // SAFETY: Caller guarantees valid function handle, grid/block dims, parameter
        // pointers matching the `.cu` kernel ABI, and device buffer lifetimes across async execution.
        let code = unsafe {
            (self.cu_launch_kernel)(
                func,
                grid[0],
                grid[1],
                grid[2],
                block[0],
                block[1],
                block[2],
                shared_mem_bytes,
                stream,
                params.as_mut_ptr(),
                ptr::null_mut(),
            )
        };
        self.check_result("cuLaunchKernel", code)
    }

    /// Begins CUDA Graph stream capture on `stream` (`cuStreamBeginCapture_v2`).
    ///
    /// # Safety
    /// `stream` must be a live non-default `CUstream` on the active context.
    pub unsafe fn stream_begin_capture(&self, stream: CuStream, mode: c_uint) -> Result<()> {
        // SAFETY: Caller guarantees `stream` is live and non-default.
        let code = unsafe { (self.cu_stream_begin_capture_v2)(stream, mode) };
        self.check_result("cuStreamBeginCapture_v2", code)
    }

    /// Ends CUDA Graph stream capture and returns the captured `CUgraph` (`cuStreamEndCapture`).
    ///
    /// # Safety
    /// `stream` must currently be in capture mode started by `stream_begin_capture`.
    pub unsafe fn stream_end_capture(&self, stream: CuStream) -> Result<CuGraph> {
        let mut graph: CuGraph = ptr::null_mut();
        // SAFETY: Caller guarantees `stream` is capturing; `&mut graph` is writable.
        let code = unsafe { (self.cu_stream_end_capture)(stream, &mut graph) };
        self.check_result("cuStreamEndCapture", code)?;
        Ok(graph)
    }

    /// Queries stream capture status (`cuStreamIsCapturing`).
    ///
    /// # Safety
    /// `stream` must be a live `CUstream`.
    pub unsafe fn stream_is_capturing(&self, stream: CuStream) -> Result<c_int> {
        let mut status: c_int = 0;
        // SAFETY: Caller guarantees `stream` is live; `&mut status` is writable.
        let code = unsafe { (self.cu_stream_is_capturing)(stream, &mut status) };
        self.check_result("cuStreamIsCapturing", code)?;
        Ok(status)
    }

    /// Queries the number of nodes captured inside `graph` (`cuGraphGetNodes(graph, NULL, &n)`).
    ///
    /// # Safety
    /// `graph` must be a live `CUgraph`.
    pub unsafe fn graph_node_count(&self, graph: CuGraph) -> Result<usize> {
        let mut count: usize = 0;
        // SAFETY: Passing `NULL` for `nodes` queries the exact node count per `cuda.h`.
        let code = unsafe { (self.cu_graph_get_nodes)(graph, ptr::null_mut(), &mut count) };
        self.check_result("cuGraphGetNodes", code)?;
        Ok(count)
    }

    /// Instantiates a captured `CUgraph` into an executable `CUgraphExec` (`cuGraphInstantiateWithFlags`).
    ///
    /// # Safety
    /// `graph` must be a live `CUgraph`.
    pub unsafe fn graph_instantiate(&self, graph: CuGraph, flags: u64) -> Result<CuGraphExec> {
        let _cap_guard = crate::graph::acquire_non_capture_guard();
        let mut exec: CuGraphExec = ptr::null_mut();
        // SAFETY: Caller guarantees `graph` is live; `&mut exec` is writable.
        let code = unsafe { (self.cu_graph_instantiate_with_flags)(&mut exec, graph, flags) };
        self.check_result("cuGraphInstantiateWithFlags", code)?;
        Ok(exec)
    }

    /// Launches an instantiated `CUgraphExec` onto `stream` (`cuGraphLaunch`).
    ///
    /// # Safety
    /// `exec` and `stream` must be live on the active context, and every device pointer
    /// captured inside `exec` must remain allocated and valid until `stream` completes.
    pub unsafe fn graph_launch(&self, exec: CuGraphExec, stream: CuStream) -> Result<()> {
        // SAFETY: Caller guarantees `exec`, `stream`, and all captured buffers remain live.
        let code = unsafe { (self.cu_graph_launch)(exec, stream) };
        self.check_result("cuGraphLaunch", code)
    }

    /// Destroys an instantiated `CUgraphExec` (`cuGraphExecDestroy`).
    ///
    /// # Safety
    /// `exec` must be live and have no in-flight launches remaining.
    pub unsafe fn graph_exec_destroy(&self, exec: CuGraphExec) -> Result<()> {
        let _cap_guard = crate::graph::acquire_non_capture_guard();
        // SAFETY: Caller guarantees `exec` is live and idle.
        let code = unsafe { (self.cu_graph_exec_destroy)(exec) };
        self.check_result("cuGraphExecDestroy", code)
    }

    /// Destroys a `CUgraph` (`cuGraphDestroy`).
    ///
    /// # Safety
    /// `graph` must be live and not already destroyed.
    pub unsafe fn graph_destroy(&self, graph: CuGraph) -> Result<()> {
        let _cap_guard = crate::graph::acquire_non_capture_guard();
        // SAFETY: Caller guarantees `graph` is live.
        let code = unsafe { (self.cu_graph_destroy)(graph) };
        self.check_result("cuGraphDestroy", code)
    }

    /// Converts a non-zero `CUresult` into a rich [`FerrumError::CudaDriver`].
    fn check_result(&self, operation: &'static str, code: CuResult) -> Result<()> {
        if code == CUDA_SUCCESS {
            return Ok(());
        }
        let name = self
            .lookup_error_string(self.cu_get_error_name, code)
            .unwrap_or_else(|| format!("CUDA_ERROR_{code}"));
        let description = self
            .lookup_error_string(self.cu_get_error_string, code)
            .unwrap_or_else(|| "unknown CUDA Driver API error".to_string());
        Err(FerrumError::CudaDriver {
            operation,
            code,
            name,
            description,
        })
    }

    fn lookup_error_string(&self, func: CuGetErrorStrFn, code: CuResult) -> Option<String> {
        let mut ptr: *const c_char = ptr::null();
        // SAFETY: `func` is a verified `cuGetErrorName` or `cuGetErrorString` symbol
        // kept alive by `self._lib`, and `&mut ptr` is a valid writable output pointer.
        let rc = unsafe { func(code, &mut ptr) };
        if rc != CUDA_SUCCESS || ptr.is_null() {
            return None;
        }
        // SAFETY: When `cuGetErrorName` / `cuGetErrorString` returns `CUDA_SUCCESS`
        // with a non-null pointer, CUDA guarantees `ptr` points to a static,
        // NUL-terminated ASCII C string inside the driver library (still loaded in `self._lib`).
        let cstr = unsafe { CStr::from_ptr(ptr) };
        Some(cstr.to_string_lossy().into_owned())
    }
}

fn load_symbol<T: Copy>(lib: &Library, symbol_with_nul: &[u8]) -> Result<T> {
    let display_name = String::from_utf8_lossy(
        symbol_with_nul
            .strip_suffix(b"\0")
            .unwrap_or(symbol_with_nul),
    );
    // SAFETY: Caller supplies a function pointer type `T` whose ABI and signature match
    // the corresponding CUDA Driver API entry point in `cuda.h`. The returned function
    // pointer is stored strictly inside `CudaDriverApi` alongside the owning `Library`.
    let symbol = unsafe { lib.get::<T>(symbol_with_nul) }.map_err(|err| {
        FerrumError::cuda_unavailable(
            format!("CUDA driver loaded, but symbol `{display_name}` was missing: {err}"),
            "Verify that your NVIDIA driver supports the CUDA Driver API.",
        )
    })?;
    Ok(*symbol)
}
