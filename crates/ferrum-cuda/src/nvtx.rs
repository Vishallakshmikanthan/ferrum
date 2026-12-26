//! Safe RAII NVIDIA Tools Extension (NVTX3) instrumentation for Nsight Systems
//! (`nsys profile --trace=cuda,nvtx`) and Nsight Compute (`ncu`).
//!
//! - When built with `--features cuda` and CUDA Toolkit NVTX3 headers, calls
//!   into the static `ferrum_nvtx` C shim wrapping `<nvtx3/nvToolsExt.h>`.
//! - When no profiler is attached, NVTX3 executes a single cached null check.
//! - In CPU-only builds (or when NVTX3 headers are unavailable), every type in
//!   this module compiles to a zero-cost no-op with **zero `unsafe` code**.

use std::ffi::CStr;

#[cfg(all(feature = "cuda", ferrum_nvtx))]
unsafe extern "C" {
    fn ferrum_nvtx_range_push(name: *const std::ffi::c_char);
    fn ferrum_nvtx_range_pop();
    fn ferrum_nvtx_mark(name: *const std::ffi::c_char);
}

/// Returns `true` if native NVTX3 instrumentation was linked into this build.
pub const fn is_nvtx_enabled() -> bool {
    cfg!(all(feature = "cuda", ferrum_nvtx))
}

/// Emits an instantaneous NVTX timeline marker (no-op when unprofiled or CPU-only).
pub fn nvtx_mark(name: &CStr) {
    #[cfg(all(feature = "cuda", ferrum_nvtx))]
    {
        // SAFETY: `name.as_ptr()` is a valid NUL-terminated C string for the
        // duration of this synchronous FFI call into `nvtxMarkA`.
        unsafe { ferrum_nvtx_mark(name.as_ptr()) };
    }
    #[cfg(not(all(feature = "cuda", ferrum_nvtx)))]
    {
        let _ = name;
    }
}

/// RAII NVTX3 range guard that pushes on construction and pops automatically on `Drop`.
///
/// Guarantees balanced `nvtxRangePushA` / `nvtxRangePop` pairs even when a
/// function exits early via `?`.
#[derive(Debug)]
pub struct NvtxRange {
    _private: (),
}

impl NvtxRange {
    /// Starts a named NVTX range on the calling OS thread.
    #[inline]
    pub fn new(name: &CStr) -> Self {
        #[cfg(all(feature = "cuda", ferrum_nvtx))]
        {
            // SAFETY: `name.as_ptr()` is a valid NUL-terminated C string for the
            // duration of `nvtxRangePushA` (NVTX copies the string if profiling).
            unsafe { ferrum_nvtx_range_push(name.as_ptr()) };
        }
        #[cfg(not(all(feature = "cuda", ferrum_nvtx)))]
        {
            let _ = name;
        }
        Self { _private: () }
    }
}

impl Drop for NvtxRange {
    #[inline]
    fn drop(&mut self) {
        #[cfg(all(feature = "cuda", ferrum_nvtx))]
        {
            // SAFETY: Matches the exact `ferrum_nvtx_range_push` executed in `NvtxRange::new`.
            unsafe { ferrum_nvtx_range_pop() };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nvtx_range_and_mark_are_safe_without_profiler() {
        nvtx_mark(c"ferrum::test_mark");
        {
            let _outer = NvtxRange::new(c"ferrum::outer");
            let _inner = NvtxRange::new(c"ferrum::inner");
        }
    }
}
