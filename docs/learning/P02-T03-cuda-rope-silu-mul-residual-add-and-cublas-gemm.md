# P02-T03: CUDA RoPE, Fused SiLU-Mul, Residual Add, and cuBLAS GEMM
Status: verified

## What problem does this solve?

With vector-add, parallel reduction, softmax, and RMSNorm running on GPU, four operators complete the core compute toolkit required for a real Transformer layer in Phase P03:
1. **Residual Add** (`ferrum_vector_add_f32`): adds attention and MLP outputs back into the residual stream.
2. **Fused SiLU Multiplication** (`ferrum_silu_mul_f32`, SwiGLU): computes `silu(gate) * up` in one kernel launch instead of two, cutting global VRAM traffic by 40% (`12N` bytes instead of `20N`).
3. **Half-Split RoPE** (`ferrum_rope_f32`): applies Qwen2.5/Llama rotary position embeddings across `[batch, heads, seq_len, head_dim]` on GPU with `double` angle precision.
4. **General Matrix Multiplication (GEMM)** via dynamic **`cuBLAS`** (`cublasSgemm_v2` and `cublasSgemmStridedBatched`): executes dense 2-D and batched 3-D/N-D row-major matrix multiplications on the RTX 5070 without physical transpose copies.

## Prerequisites and glossary

Read [P02-T01](P02-T01-cuda-context-memory-streams-and-vector-add.md), [P02-T02](P02-T02-cuda-reduction-softmax-and-rmsnorm.md), and [GLOSSARY.md](GLOSSARY.md) first.

| Term | Acronym | Plain definition |
| :--- | :--- | :--- |
| Column-Major Layout | — | Fortran / BLAS matrix layout where elements in the same column sit adjacent in memory. |
| General Matrix Multiply | GEMM | Matrix product $C = \alpha A B + \beta C$ (`cublasSgemm_v2` / `cublasSgemmStridedBatched`). |
| Kernel Fusion | — | Merging sequential memory-bound ops (`silu` + `mul`) into one kernel so intermediates stay in GPU registers instead of round-tripping through VRAM. |
| Leading Dimension | `lda`/`ldb`/`ldc` | Element stride between adjacent columns (column-major BLAS) or rows (row-major C/Rust). |
| Row-Major Layout | — | C / Rust / PyTorch layout where elements in the same row sit adjacent in memory. |

## Worked example (small numbers)

Computing row-major $C[2, 2] = A[2, 3] \cdot B[3, 2]$ via column-major `cublasSgemm_v2`:
- Row-major $A = [[1, 2, 3], [4, 5, 6]]$ has flat bytes `[1, 2, 3, 4, 5, 6]`, which is column-major $A^T[3, 2]$ with leading dimension `ldb = K = 3`.
- Row-major $B = [[7, 8], [9, 10], [11, 12]]$ has flat bytes `[7, 8, 9, 10, 11, 12]`, which is column-major $B^T[2, 3]$ with leading dimension `lda = N = 2`.
- Using $(AB)^T = B^T A^T$, calling `cublasSgemm_v2(handle, OP_N, OP_N, m=N=2, n=M=2, k=K=3, &1.0, B, 2, A, 3, &0.0, C, 2)` writes column-major $C^T[2, 2]$ = row-major $C[2, 2] = [58, 64, 139, 154]$ with **zero transpose copies**!

## Architecture and data flow

```mermaid
flowchart LR
  Rust["ferrum-cuda"] --> Kernels["Embedded sm_120 CUBIN Kernels<br/>(ferrum_vector_add_f32,<br/>ferrum_silu_f32, ferrum_silu_mul_f32,<br/>ferrum_rope_f32)"]
  Rust --> CuBlas["Dynamic cublas64_13.dll<br/>(CuBlasHandle -> cublasSetStream_v2<br/>-> cublasSgemm_v2 / StridedBatched)"]
  Kernels --> Stream["Shared Non-Blocking CudaStream<br/>on Primary Context"]
  CuBlas --> Stream
  Stream --> Verify["Verified vs ferrum-tensor CPU &<br/>21 PyTorch Reference Fixtures"]
```

## Implementation steps and code walkthrough

- [kernels/cuda/elementwise.cu](../../kernels/cuda/elementwise.cu): `ferrum_vector_add_f32` (`L9`), `ferrum_silu_f32` (`L23`), `ferrum_silu_mul_f32` (`L37`).
- [kernels/cuda/rope.cu](../../kernels/cuda/rope.cu): `ferrum_rope_f32` (`L11`) — 1 thread per rotated pair `(i, i + head_dim/2)`, angle computed in `double` for Qwen2.5 `rope_theta = 1_000_000.0`.
- [crates/ferrum-cuda/src/kernels.rs](../../crates/ferrum-cuda/src/kernels.rs): `silu_f32` (`L174`), `silu_mul_f32` (`L217`), `rope_f32` (`L454`).
- [crates/ferrum-cuda/src/cublas.rs](../../crates/ferrum-cuda/src/cublas.rs):
  - `CuBlasHandle` (`L74`, `Drop` at `L259`): dynamically loads `cublas64_13.dll` (checking `CUDA_PATH\bin\x64` first on Windows) via `libloading`, binds `Arc<CudaContext>`, creates handle via `cublasCreate_v2`.
  - `gemm_f32` (`L128`): 2-D row-major FP32 GEMM (`C^T = B^T * A^T`) with checked `i32` casts, buffer length validation, and `cublasSetStream_v2`.
  - `gemm_strided_batched_f32` (`L174`): batched N-D row-major FP32 GEMM (`stride_a = M*K`, `stride_b = K*N`, `stride_c = M*N`).
- [crates/ferrum-cuda/tests/gpu_ops.rs](../../crates/ferrum-cuda/tests/gpu_ops.rs): `p02_t03_rope_silu_mul_and_cublas_gemm_match_cpu_and_pytorch_fixtures` (`L202`) validates `silu`, `silu_mul`, Qwen2.5 `rope` (`head_dim = 64`, `theta = 1_000_000.0`), and **all 21 P02-covered PyTorch fixtures** (add, 2-D & 3-D matmul, softmax, rms_norm, silu, silu_mul, rope) on GPU!

#### Annotated excerpt — zero-copy row-major cuBLAS GEMM (`crates/ferrum-cuda/src/cublas.rs:148-168`)
```rust
let alpha: f32 = 1.0;
let beta: f32 = 0.0;
// SAFETY: Row-major `C[M,N] = A[M,K] * B[K,N]` equals column-major
// `C^T[N,M] = B^T[N,K] * A^T[K,M]` with `lda=N`, `ldb=K`, `ldc=N`.
// All buffer lengths and i32 dimensions are validated above.
let status = unsafe {
    (self.cublas_sgemm_v2)(
        self.handle,
        CUBLAS_OP_N, CUBLAS_OP_N,
        n_i32, m_i32, k_i32,
        &alpha,
        b.device_ptr(), n_i32,    // Operand 1 = B (col-major B^T, leading dim N)
        a.device_ptr(), k_i32,    // Operand 2 = A (col-major A^T, leading dim K)
        &beta,
        c.device_ptr(), n_i32,    // Output    = C (col-major C^T == row-major C, ld N)
    )
};
check_cublas("cublasSgemm_v2", status)
```

## Why this design? Alternatives and trade-offs

| Decision | Chosen approach | Alternative considered | Trade-off |
| :--- | :--- | :--- | :--- |
| GEMM library | Dynamic `cuBLAS` (`cublasSgemm_v2` / `StridedBatched`) | Naive custom GEMM kernel | Immediately delivers tuned Blackwell GEMM while teaching row/column-major layout; custom tiled/CUTLASS GEMM is explored in P07. |
| `cuBLAS` DLL search | Search `CUDA_PATH\bin\x64\cublas64_13.dll` then `PATH` | Static import `cublas.lib` | Adapts cleanly to CUDA 13's Windows `bin\x64\` layout without linker coupling in CPU builds. |
| RoPE thread mapping | 1 thread per `(b, h, s, pair_idx)` (`half = D/2`) | 1 thread per element | Halves `cos`/`sin`/`pow` evaluations while keeping warp accesses coalesced across `pair_idx`. |

## Safety, complexity and memory costs

- **Safety**: Every `cuBLAS` dimension (`m, n, k, batch`) and stride (`stride_a, stride_b, stride_c`) is range-checked via `i32::try_from` / `i64::try_from`, and buffer sizes are verified before FFI. `cublasSetStream_v2` keeps `cuBLAS` strictly stream-ordered with custom kernels.
- **Complexity**: `silu_mul`, `vector_add`, `rope`: $O(N)$ memory-bound; `gemm_f32`: $O(B \cdot M \cdot N \cdot K)$.
- **Memory cost**: `CuBlasHandle` workspace freed cleanly in `Drop` (`cublasDestroy_v2`, 0 bytes leaked in `memcheck`).

## Commands and actual test results

Ran on `2026-12-26`, RTX 5070 Laptop GPU (`sm_120`), `cublas64_13.dll` (CUDA Toolkit `13.5`), Driver `616.56` (`13.4`):

```text
> cargo test --locked -p ferrum-cuda --features cuda --test gpu_ops
test p02_t03_rope_silu_mul_and_cublas_gemm_match_cpu_and_pytorch_fixtures ... ok
(verified silu, silu_mul, Qwen2.5 rope [2,4,7,64] theta=1e6 vs CPU ref,
 plus 21/21 PyTorch fixtures across add, 2-D/3-D matmul, softmax, rms_norm, silu, silu_mul, rope)

> compute-sanitizer.exe --tool memcheck --leak-check full <gpu_ops.exe> --test-threads=1
========= LEAK SUMMARY: 0 bytes leaked in 0 allocations
========= ERROR SUMMARY: 0 errors
```

## Failures and debugging notes

1. **CUDA 13 Windows DLL subdirectory (`bin\x64\`)**: CUDA Toolkit 13.5 places `cublas64_13.dll` inside `CUDA\v13.5\bin\x64\` rather than `CUDA\v13.5\bin\`. `load_cublas_library()` in [crates/ferrum-cuda/src/cublas.rs](../../crates/ferrum-cuda/src/cublas.rs#L317) explicitly probes `CUDA_PATH\bin\x64\cublas64_13.dll` first before falling back to `bin\` and `PATH`, ensuring reliable loading even if `PATH` is trimmed.

## Interview questions and answers

### Questions
1. Explain how to compute row-major $C = A \cdot B$ (`A: [M, K]`, `B: [K, N]`) using column-major `cublasSgemm_v2` without physically transposing any matrix.
2. What is the **leading dimension** (`lda`, `ldb`, `ldc`) in BLAS, and why can `lda` be larger than the logical height of a sub-matrix?
3. Why does fusing `silu` and elementwise `mul` into `ferrum_silu_mul_f32` speed up an LLM MLP layer even though the FLOP count is unchanged?
4. Why does `ferrum_rope_f32` launch `batch * heads * seq_len * (head_dim / 2)` threads instead of `batch * heads * seq_len * head_dim` threads?
5. Why must we call `cublasSetStream_v2(handle, stream)` before launching `cublasSgemm_v2` when mixing `cuBLAS` with custom Driver API kernels?

### Answers
1. Row-major $X_{R \times C}$ has the exact bytes of column-major $X^T_{C \times R}$ with leading dimension $C$. Since $C^T = (AB)^T = B^T A^T$, passing `B` (`lda = N`) then `A` (`ldb = K`) with `m = N, n = M, k = K` writes column-major $C^T$, which equals row-major $C$.
2. The leading dimension is the stride in elements between consecutive columns (column-major) or rows (row-major). It can exceed the active sub-matrix height when multiplying a slice inside a larger buffer without copying.
3. Elementwise activations are memory-bandwidth bound. Fusing keeps `silu(gate)` in a register and immediately multiplies by `up`, saving one full VRAM write and read (40% less DRAM traffic) plus one launch overhead.
4. RoPE rotates pair `(i, i + head_dim / 2)` with the exact same angle. Launching 1 thread per pair halves `pow`/`cos`/`sin` work while keeping `i` contiguous across warp lanes.
5. By default, `cuBLAS` runs on stream 0, whereas our custom kernels run on a non-blocking `CudaStream`. Binding `cublasSetStream_v2` enforces stream ordering across custom kernels and GEMMs without global `cuCtxSynchronize` stalls.

## Hands-on exercise

1. For row-major `A: [4, 6]` and `B: [6, 3]`, write down the exact `(m, n, k, lda, ldb, ldc)` passed to `cublasSgemm_v2`.
2. Check your answer against `CuBlasHandle::gemm_f32` in [crates/ferrum-cuda/src/cublas.rs](../../crates/ferrum-cuda/src/cublas.rs#L128-L171).
3. Run `cargo test --locked -p ferrum-cuda --features cuda --test gpu_ops` and confirm `p02_t03_rope_silu_mul_and_cublas_gemm_match_cpu_and_pytorch_fixtures` passes.

## Sources and next step

- NVIDIA cuBLAS Library Documentation (`cublasSgemm_v2`, `cublasSgemmStridedBatched`): https://docs.nvidia.com/cuda/cublas/
- Next step: [P02-T04: Pinned Host Buffers, Event-Safe Memory Pool, Timing, and Compute Sanitizer](P02-T04-pinned-memory-pool-events-timing-and-sanitizer.md).
