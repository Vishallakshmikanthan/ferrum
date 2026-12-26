# P02-T01: CUDA Context, Memory, Streams, Events, RAII, and Vector Add
Status: verified

## What problem does this solve?

Phase P01 gave FERRUM a trusted CPU reference backend, but running an LLM on CPU is bound by host memory bandwidth and scalar/SIMD core counts. Our NVIDIA GeForce RTX 5070 Laptop GPU (`sm_120`, 36 SMs, 55,296 max resident threads) executes massively parallel tensor math—**if** we safely bridge Rust's ownership model to the GPU's asynchronous execution model.

GPU programming introduces four hazards that Rust's borrow checker alone cannot prove:
1. **Context ownership**: Every CUDA allocation, kernel launch, and copy runs against a thread-local current CUDA context. Calling `cuMemFree` or `cuLaunchKernel` without binding the right context fails or corrupts state.
2. **Asynchronous execution**: `cuLaunchKernel` and `cuMemcpyHtoDAsync` return to the CPU *before* the GPU finishes reading or writing the buffer. Dropping a host or device buffer too early causes silent memory corruption (GPU use-after-free).
3. **Driver vs. Toolkit PTX skew**: Probing confirmed that `nvcc 13.5` emits PTX ISA `9.5`, which Driver `616.56` (CUDA `13.4`) rejects with `CUDA_ERROR_UNSUPPORTED_PTX_VERSION (222)`. Compiling native SASS **CUBIN** (`-arch=sm_120 -cubin`, detected dynamically from hardware) loads cleanly with `CUDA_SUCCESS (0)`.
4. **Memory coalescing**: Poor thread-to-index mapping wastes GPU DRAM bandwidth by turning one 128-byte cache-line transaction into 32 separate memory requests.

In **P02-T01**, we build FERRUM's safe RAII CUDA foundation (`CudaContext`, `CudaStream`, `CudaEvent`, `DeviceBuffer<T>`) in `ferrum-cuda`, add `crates/ferrum-cuda/build.rs` to compile `kernels/cuda/*.cu` dynamically into native CUBINs under `--features cuda`, and launch our first real GPU kernel (`ferrum_vector_add_f32`).

## Prerequisites and glossary

Complete P00 and P01 first. See [GLOSSARY.md](GLOSSARY.md) for the cumulative glossary.

| Term | Acronym | Plain definition |
| :--- | :--- | :--- |
| Primary Context | — | Shared per-device CUDA context managed via `cuDevicePrimaryCtxRetain`/`Release`, guaranteeing seamless interoperability with `cuBLAS`. |
| CUDA Binary | CUBIN | Native GPU machine code (SASS) compiled ahead of time for a specific `sm_XY` architecture (loaded directly via `cuModuleLoadData` without PTX JIT). |
| Grid / Block / Thread | — | 3-level CUDA execution hierarchy: a **grid** launches many **blocks** across SMs; each **block** holds up to 1,024 **threads** sharing fast on-chip memory. |
| Coalesced Memory Access | — | Pattern where 32 consecutive threads in a warp access 32 consecutive 4-byte floats (128 contiguous bytes), merging into a single DRAM/L2 cache-line transaction. |
| Stream | `CUstream` | FIFO command queue on the GPU. Operations in one stream execute in order; operations across different streams can overlap. |
| Event | `CUevent` | Lightweight GPU marker recorded into a stream to query completion, synchronize host/streams, or measure exact device execution time. |
| Host-to-Device / Device-to-Host | H2D / D2H | Copying bytes from CPU RAM to GPU VRAM or from GPU VRAM back to CPU RAM. |

## Worked example (small numbers)

Adding two FP32 vectors `a` and `b` of length `N = 600` with `blockDim.x = 256`:

1. **Grid size (ceiling division)**:
   $$\text{gridDim.x} = \left\lceil \frac{600}{256} \right\rceil = \frac{600 + 256 - 1}{256} = 3\text{ blocks}$$
   Total launched threads = $3 \times 256 = 768$ threads (`168` extra guard threads in Block 2).
2. **Global thread index**:
   $$\text{idx} = \text{blockIdx.x} \times \text{blockDim.x} + \text{threadIdx.x}$$
   - Block 0: threads `0..255` -> indices `0..255` (active)
   - Block 1: threads `0..255` -> indices `256..511` (active)
   - Block 2: threads `0..87` -> indices `512..599` (active); threads `88..255` -> `idx >= 600` (**guarded by `if (idx < n)`** so they never write out of bounds!).
3. **Warp coalescing**: Warp 0 (`threadIdx.x = 0..31`) reads `a[0..31]` (`128` contiguous bytes), reads `b[0..31]` (`128` bytes), and writes `out[0..31]` (`128` bytes) — 100% coalesced!

## Architecture and data flow

```mermaid
flowchart LR
  Build["crates/ferrum-cuda/build.rs<br/>(detects sm_XY via FERRUM_CUDA_ARCH<br/>or nvidia-smi; nvcc -cubin -> OUT_DIR)"] --> Embed["Embedded CUBIN bytes<br/>(only under --features cuda)"]
  Host["Host Rust &[f32]"] -->|"H2D Copy (cuMemcpyHtoDAsync_v2 + sync)"| DevBuf["DeviceBuffer&lt;f32&gt;<br/>(CUdeviceptr + Arc&lt;CudaContext&gt;)"]
  DevBuf -->|"cuLaunchKernel on CudaStream"| Kernel["ferrum_vector_add_f32<br/>(grid = ceil(n/256), block = 256)"]
  Kernel -->|"stream-ordered"| OutBuf["Output DeviceBuffer&lt;f32&gt;"]
  OutBuf -->|"D2H Copy + sync"| Result["Host Vec&lt;f32&gt;<br/>(matched against ferrum-tensor CPU)"]
```

### Data-flow trace (`p02_t01_vector_add_handles_empty_non_multiple_and_large_lengths`)
1. `CudaContext::new(0)` (`crates/ferrum-cuda/src/context.rs:49`) loads `nvcuda.dll`, calls `cuInit(0)`, queries live device limits (`MAX_THREADS_PER_BLOCK`, `MAX_GRID_DIM_X`), retains the primary context (`cuDevicePrimaryCtxRetain`), and binds it (`cuCtxSetCurrent`).
2. `ctx.create_stream()` (`context.rs:110`) creates a non-blocking `CUstream` (`CU_STREAM_NON_BLOCKING = 0x1`) holding `Arc::clone(&ctx)`.
3. `CudaKernels::load(ctx)` (`crates/ferrum-cuda/src/kernels.rs:66`) loads the embedded `sm_120` CUBINs via `cuModuleLoadData` and resolves `ferrum_vector_add_f32`.
4. `DeviceBuffer::from_host_slice` (`crates/ferrum-cuda/src/memory.rs:68`) checks `len * 4` overflow, calls `cuMemAlloc_v2`, copies H2D on `stream`, and synchronizes `stream` before returning.
5. `kernels.vector_add_f32` (`kernels.rs:124`) verifies equal lengths and `grid_x <= max_grid_dim_x`, launches `ferrum_vector_add_f32`, and `out.copy_to_host_vec(&stream)` copies D2H and synchronizes.
6. On scope exit, `Drop` runs in reverse order: `DeviceBuffer` (`cuMemFree_v2`) -> `CudaKernels` (`cuModuleUnload`) -> `CudaStream` (`cuStreamDestroy_v2`) -> `CudaContext` (`cuDevicePrimaryCtxRelease_v2`).

## Implementation steps and code walkthrough

- [kernels/cuda/elementwise.cu](../../kernels/cuda/elementwise.cu): `ferrum_vector_add_f32` (`L9`), `ferrum_silu_f32` (`L23`), `ferrum_silu_mul_f32` (`L37`).
- [crates/ferrum-cuda/build.rs](../../crates/ferrum-cuda/build.rs): No-op in CPU builds; under `--features cuda`, detects `sm_XY` dynamically via `FERRUM_CUDA_ARCH` or `nvidia-smi`, finds `nvcc` and MSVC `cl.exe` (`-ccbin`), compiles `.cu` -> `.cubin`, and emits `kernels_manifest.rs`.
- [crates/ferrum-cuda/src/ffi.rs](../../crates/ferrum-cuda/src/ffi.rs): `CudaDriverApi` (`L187`) expanded with primary context, allocation, H2D/D2H, memset, stream, event, module, and kernel launch bindings; every `unsafe` block obeys single-op `// SAFETY:` Clippy rules.
- [crates/ferrum-cuda/src/context.rs](../../crates/ferrum-cuda/src/context.rs): `CudaContext` (`L21`, `Drop` at `L170`), `CudaStream` (`L177`, `Drop` at `L225`), `CudaEvent` (`L234`, `Drop` at `L291`).
- [crates/ferrum-cuda/src/memory.rs](../../crates/ferrum-cuda/src/memory.rs): `DeviceBuffer<T>` (`L23`, `Drop` at `L242`).
- [crates/ferrum-cuda/src/kernels.rs](../../crates/ferrum-cuda/src/kernels.rs): `CudaKernels` (`L36`, `vector_add_f32` at `L124`, `Drop` at `L567`).

#### Annotated excerpt — coalesced 64-bit indexed vector add (`kernels/cuda/elementwise.cu:9-21`)
```cpp
extern "C" __global__ void ferrum_vector_add_f32(
    const float* __restrict__ a,      // __restrict__ promises non-aliasing pointers for L1/load optimization
    const float* __restrict__ b,
    float* __restrict__ out,
    unsigned long long n              // 64-bit length avoids 32-bit int overflow on large buffers
) {
    unsigned long long idx =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x +
        (unsigned long long)threadIdx.x;
    if (idx < n) {                    // Guard inactive threads in the final block!
        out[idx] = a[idx] + b[idx];
    }
}
```

## Why this design? Alternatives and trade-offs

See [ADR 0003](../adr/0003-p02-cuda-primary-context-cubin-and-memory-pool.md).

| Decision | Chosen approach | Alternative considered | Trade-off |
| :--- | :--- | :--- | :--- |
| Context API | Primary context (`cuDevicePrimaryCtxRetain`) | Private `cuCtxCreate_v4` | Shares one context directly with `cuBLAS` without dual-context switches. |
| Kernel binary format | Native SASS `.cubin` for detected `sm_XY` | Embed `.ptx` | Bypasses Driver 13.4 rejecting `nvcc 13.5` PTX 9.5 (`rc = 222`); binary is tied to detected `sm_XY` unless overridden via `FERRUM_CUDA_ARCH`. |
| RAII ownership | Every GPU handle owns `Arc<CudaContext>` | Global raw context pointer | Compile-time guarantee that context outlives every buffer, stream, event, and module. |

## Safety, complexity and memory costs

- **Safety**: CPU builds (`cargo test --workspace`) compile **0 `unsafe` blocks** (`#![cfg_attr(not(feature = "cuda"), forbid(unsafe_code))]`). Under `--features cuda`, every `unsafe` FFI call is single-op and carries a verified `// SAFETY:` comment enforced by Clippy `-D warnings`.
- **Complexity**: $O(N)$ total work, $O(1)$ per thread, $12N$ bytes of VRAM traffic (read `a`, read `b`, write `out`).
- **Memory cost**: `3 * 4 * N` bytes of GPU VRAM freed deterministically on `Drop` (`0 bytes leaked` verified by `compute-sanitizer --tool memcheck --leak-check full`).

## Commands and actual test results

Ran on `2026-12-26`, `rustc 1.101.0`, RTX 5070 Laptop GPU (`sm_120`), Driver `616.56` (`13.4`), `nvcc 13.5.79`, MSVC `19.51.36248`:

```text
> cargo test --workspace --locked
CPU tests: 41 passed, 0 failed (ferrum-cuda CPU build compiles zero unsafe code and skips nvcc)

> cargo test --locked -p ferrum-cuda --features cuda --test gpu_ops
test p02_t01_vector_add_handles_empty_non_multiple_and_large_lengths ... ok
(verified n = 0, 1, 7, 255, 256, 257, 600, 16387 against ferrum-tensor CpuBackend at atol=1e-6, rtol=1e-6, plus mismatched-length error rejection)

> compute-sanitizer.exe --tool memcheck --leak-check full <gpu_ops.exe> --test-threads=1
========= LEAK SUMMARY: 0 bytes leaked in 0 allocations
========= ERROR SUMMARY: 0 errors
```

## Failures and debugging notes

1. **PTX ISA 9.5 rejected by CUDA Driver 13.4 (`CUDA_ERROR_UNSUPPORTED_PTX_VERSION = 222`)**: Probing `nvcc 13.5` before coding proved `-ptx` emits `.version 9.5`, which Driver `616.56` (CUDA `13.4`) rejects. Fix: `build.rs` compiles native SASS `-cubin` for dynamically detected `sm_120`, loading via `cuModuleLoadData` with `CUDA_SUCCESS (0)`.
2. **MSVC `cl.exe` outside default PowerShell `PATH`**: `build.rs` automatically locates Visual Studio Build Tools 2026 via `vswhere.exe` and passes `-ccbin <msvc_bin_dir>` to `nvcc`.

## Interview questions and answers

### Questions
1. Why must every `DeviceBuffer`, `CudaStream`, and `CudaEvent` hold an `Arc<CudaContext>` in Rust?
2. Why does a CUDA kernel with `gridDim.x = ceil(N / 256)` always need `if (idx < n)` inside the kernel?
3. What is **memory coalescing**, and what happens to GPU throughput if thread `t` reads `a[t * 32]` instead of `a[t]`?
4. Why did we use `cuDevicePrimaryCtxRetain` instead of `cuCtxCreate`?
5. Why does Rust ownership alone NOT prevent GPU use-after-free bugs when using asynchronous streams?

### Answers
1. Holding `Arc<CudaContext>` inside every child GPU resource guarantees at the type level that `cuDevicePrimaryCtxRelease_v2` can never run before all child buffers, streams, events, and modules have already dropped and freed their handles.
2. Unless `N` is an exact multiple of `blockDim.x` (256), the final block launches extra threads with `idx >= N`. Without `if (idx < n)`, those threads corrupt memory past the allocation boundary, triggering illegal memory access errors in `compute-sanitizer memcheck`.
3. Coalescing merges 32 consecutive 4-byte reads from a warp into one 128-byte cache-line transaction. Striding by 32 forces 32 separate cache lines per warp, multiplying DRAM traffic up to 32x and collapsing memory-bound throughput.
4. `cuBLAS` operates on the device's **primary context**. Retaining the primary context lets our Driver API kernels, buffers, streams, and `cuBLAS` GEMM calls share one address space and stream order seamlessly.
5. `cuLaunchKernel` returns immediately on the CPU while the GPU executes milliseconds later. Dropping a `DeviceBuffer` or modifying host memory before synchronizing a stream or completion event lets the GPU read freed or overwritten memory.

## Hands-on exercise

1. Open [kernels/cuda/elementwise.cu](../../kernels/cuda/elementwise.cu) and [crates/ferrum-cuda/build.rs](../../crates/ferrum-cuda/build.rs).
2. By hand, compute `gridDim.x` and the number of inactive guard threads for `N = 1000` with `blockDim.x = 256`.
3. Run `cargo test --locked -p ferrum-cuda --features cuda --test gpu_ops` and verify `p02_t01_vector_add_handles_empty_non_multiple_and_large_lengths` passes on your RTX 5070.

## Sources and next step

- NVIDIA CUDA C++ Programming Guide (Thread Hierarchy & Memory Coalescing): https://docs.nvidia.com/cuda/cuda-c-programming-guide/
- [ADR 0003: CUDA Primary Context, Native CUBIN Compilation, Dynamic cuBLAS, and Event-Safe Memory Pool](../adr/0003-p02-cuda-primary-context-cubin-and-memory-pool.md)
- Next step: [P02-T02: CUDA Reduction, Stable Softmax, and RMSNorm Kernels](P02-T02-cuda-reduction-softmax-and-rmsnorm.md).
