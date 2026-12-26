#![cfg_attr(not(feature = "cuda"), forbid(unsafe_code))]
//! CUDA Driver API execution layer, custom CUBIN kernels, cuBLAS GEMM, memory pool,
//! and live GPU hardware probe for FERRUM.
//!
//! When compiled without `--features cuda` (the default CPU build), this crate
//! compiles **zero `unsafe` code** and reports an actionable `Blocked` probe status.
//! When compiled with `--features cuda`, it unlocks live GPU probing, RAII contexts,
//! streams, events, device/pinned buffers, event-safe memory pooling, custom CUDA C++
//! kernels (`kernels/cuda/*.cu`), and dynamic `cuBLAS` GEMM.

#[cfg(feature = "cuda")]
pub mod context;
#[cfg(feature = "cuda")]
pub mod cublas;
#[cfg(feature = "cuda")]
pub mod ffi;
#[cfg(feature = "cuda")]
pub mod kernels;
#[cfg(feature = "cuda")]
pub mod memory;
pub mod probe;
#[cfg(feature = "cuda")]
pub mod timing;

#[cfg(feature = "cuda")]
pub use context::{CudaContext, CudaEvent, CudaStream};
#[cfg(feature = "cuda")]
pub use cublas::CuBlasHandle;
#[cfg(feature = "cuda")]
pub use kernels::{CudaKernels, RaggedPagedKvMeta, compiled_cuda_arch};
#[cfg(feature = "cuda")]
pub use memory::{
    CudaMemoryPool, DeviceBuffer, GpuFloatBuffer, POOL_BUCKET_ALIGNMENT, PinnedHostBuffer,
    PoolStats, PooledBuffer,
};
pub use probe::{is_cuda_feature_enabled, parse_c_string_buffer, probe_cuda};
#[cfg(feature = "cuda")]
pub use timing::{GpuTimer, TimingReport};
