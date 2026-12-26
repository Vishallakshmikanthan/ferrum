# ADR 0003: CUDA Primary Context, Native CUBIN Compilation, Dynamic cuBLAS, and Event-Safe Memory Pool

- **Status**: Accepted
- **Date**: 2026-12-26
- **Phase / Tasks**: P02-T01, P02-T02, P02-T03, P02-T04

## Context

Phase P02 introduces live NVIDIA GPU execution in `ferrum-cuda` and custom CUDA C++ kernels under `kernels/cuda/`. Probing the owner's machine uncovered two critical constraints:
1. Installed `nvcc` is CUDA Toolkit **13.5** (`V13.5.79`), which emits PTX ISA `9.5`, while installed NVIDIA Driver `616.56` supports CUDA Driver API **13.4** (`13040`). Loading PTX via `cuModuleLoadData` fails with `CUDA_ERROR_UNSUPPORTED_PTX_VERSION (222)`.
2. Compiling ahead-of-time native SASS **CUBIN** (`-arch=sm_120 -cubin`) loads via `cuModuleLoadData` with `CUDA_SUCCESS (0)`, and `cublas64_13.dll` runs `cublasSgemm_v2` cleanly on the device's primary context.

Additionally, CPU builds (`cargo test --workspace`) MUST remain 100% free of `nvcc`, `cuBLAS`, and `unsafe` code.

## Decision

1. **Primary Context Ownership (`cuDevicePrimaryCtxRetain`)**: `CudaContext` retains the GPU's primary context and wraps it in `Arc<CudaContext>`. Every child resource (`CudaStream`, `CudaEvent`, `DeviceBuffer`, `PinnedHostBuffer`, `CudaKernels`, `CuBlasHandle`, `CudaMemoryPool`) holds an `Arc<CudaContext>`, guaranteeing context lifetime exceeds all child resources and interoperating seamlessly with `cuBLAS`.
2. **Dynamic `sm_XY` Native CUBIN Build (`build.rs`)**: Under `--features cuda` only, `crates/ferrum-cuda/build.rs` discovers target `sm_XY` via `FERRUM_CUDA_ARCH` or `nvidia-smi` (never hardcoded), locates `nvcc` and MSVC `cl.exe` (`-ccbin`), compiles `kernels/cuda/{elementwise,reductions,rope}.cu` into native `.cubin` binaries, and embeds them via `include_bytes!`. CPU builds skip `nvcc` completely.
3. **Dynamic `cuBLAS` with Row-Major-to-Column-Major Zero-Copy Mapping**: `CuBlasHandle` dynamically loads `cublas64_13.dll` / `libcublas.so`, binds the caller's explicit `CudaStream` via `cublasSetStream_v2`, and computes row-major $C = AB$ via column-major $C^T = B^T A^T$ without transposing buffers.
4. **Fence-Guarded Pinned Host Buffers & Event-Safe Memory Pool**:
   - `PinnedHostBuffer<T>` attaches a completion `CudaEvent` fence during async H2D/D2H transfers and synchronizes before any host slice access or `Drop`.
   - `CudaMemoryPool` enforces a strict `max_budget_bytes` cap with 256-byte bucket alignment and quarantines released blocks in `pending_reclaim` until `cuEventQuery` confirms GPU completion.
5. **Strict Single-Op `unsafe` Discipline**: Every Driver API and cuBLAS FFI call sits inside `ferrum-cuda` under `#[cfg(feature = "cuda")]` with `clippy::undocumented_unsafe_blocks = "deny"` and `clippy::multiple_unsafe_ops_per_block = "deny"`.

## Alternatives Considered

- **Embed PTX instead of native CUBIN**: Rejected on this driver/toolkit pair because `nvcc 13.5` emits PTX 9.5 which Driver 13.4 rejects (`rc = 222`). Native CUBIN bypasses PTX JIT cleanly while remaining dynamically targeted to the host GPU.
- **Static link `cuda.lib` + `cublas.lib`**: Rejected so driver-less or toolkit-less hosts do not crash at OS loader startup and CPU builds require zero CUDA installation.
- **Unbounded `cuMemAlloc` per op**: Rejected due to synchronization overhead and inability to enforce hard VRAM caps.

## Consequences

- **Positive**: CPU builds compile zero `unsafe` code and need no CUDA Toolkit; GPU builds compile native `sm_120` CUBINs cleanly on MSVC 19.51 + CUDA 13.5 + Driver 13.4; `cuBLAS` and custom kernels share one primary context and stream; async DMA and pooled VRAM reuse are race-free and verified by `compute-sanitizer`.
- **Negative / Trade-offs**: Embedded CUBINs are architecture-specific (`sm_XY` detected at build time, overridable via `FERRUM_CUDA_ARCH`); multi-GPU binary distribution in later phases would compile a fatbin containing multiple `sm_XY` targets.
