//! Narrow, documented FFI bindings to the NVIDIA CUDA Driver API.
//!
//! Every function signature and `CUdevice_attribute` discriminant in this module
//! was verified against CUDA Toolkit `cuda.h` (`CUDA_VERSION 13050`, lines 89,
//! 291, 816-821, and 5569-5955). All `unsafe` blocks are isolated here and obey
//! Clippy's `undocumented_unsafe_blocks` and `multiple_unsafe_ops_per_block`.

use std::ffi::{CStr, c_char, c_int, c_uint};
use std::fmt;
use std::ptr;

use ferrum_core::{CudaDriverVersion, FerrumError, Result};
use libloading::Library;

use crate::probe::parse_c_string_buffer;

/// Raw `CUresult` status code (`0 == CUDA_SUCCESS`).
pub type CuResult = c_int;

/// Raw `CUdevice` handle (`typedef int CUdevice_v1; typedef CUdevice_v1 CUdevice;`).
pub type CuDevice = c_int;

/// `CUDA_SUCCESS` from `cuda.h`.
pub const CUDA_SUCCESS: CuResult = 0;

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

/// Owning safe wrapper around the dynamically loaded CUDA Driver API library.
///
/// Field drop order matters: `_lib` is declared LAST so the shared library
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
    _lib: Library,
}

impl fmt::Debug for CudaDriverApi {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaDriverApi")
            .field("loaded", &true)
            .finish()
    }
}

impl CudaDriverApi {
    /// Dynamically loads the platform NVIDIA CUDA driver library and resolves
    /// all required P00 Driver API symbols.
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
            // on Windows, `libcuda.so.1` / `libcuda.so` on Unix). We only attempt known
            // vendor driver library names and handle load errors without panicking.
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

        let cu_init: CuInitFn = load_symbol(&lib, b"cuInit\0")?;
        let cu_driver_get_version: CuDriverGetVersionFn =
            load_symbol(&lib, b"cuDriverGetVersion\0")?;
        let cu_device_get_count: CuDeviceGetCountFn = load_symbol(&lib, b"cuDeviceGetCount\0")?;
        let cu_device_get: CuDeviceGetFn = load_symbol(&lib, b"cuDeviceGet\0")?;
        let cu_device_get_name: CuDeviceGetNameFn = load_symbol(&lib, b"cuDeviceGetName\0")?;
        let cu_device_total_mem_v2: CuDeviceTotalMemV2Fn =
            load_symbol(&lib, b"cuDeviceTotalMem_v2\0")?;
        let cu_device_get_attribute: CuDeviceGetAttributeFn =
            load_symbol(&lib, b"cuDeviceGetAttribute\0")?;
        let cu_get_error_name: CuGetErrorStrFn = load_symbol(&lib, b"cuGetErrorName\0")?;
        let cu_get_error_string: CuGetErrorStrFn = load_symbol(&lib, b"cuGetErrorString\0")?;

        Ok(Self {
            cu_init,
            cu_driver_get_version,
            cu_device_get_count,
            cu_device_get,
            cu_device_get_name,
            cu_device_total_mem_v2,
            cu_device_get_attribute,
            cu_get_error_name,
            cu_get_error_string,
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
        // and `&mut raw` is a valid, properly aligned, writable `c_int` pointer.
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
        // `&mut bytes` is a valid aligned `size_t` (`usize`) output pointer matching
        // `cuDeviceTotalMem_v2(size_t *bytes, CUdevice dev)` in `cuda.h`.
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
            "Verify that your NVIDIA driver supports the CUDA Driver API (cuInit, cuDeviceTotalMem_v2, cuDeviceGetAttribute).",
        )
    })?;
    Ok(*symbol)
}
