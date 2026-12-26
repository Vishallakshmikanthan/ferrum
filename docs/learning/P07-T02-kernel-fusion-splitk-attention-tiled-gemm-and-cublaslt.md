# P07-T02: Kernel Fusion, Warp-Cooperative Split-K FlashDecoding, Tiled GEMM, and cuBLASLt Autotuning
Status: verified

## What problem does this solve?

In [P07-T01](P07-T01-profiling-nvtx-and-roofline-analysis.md), live Nsight Systems (`nsys`) profiling on our RTX 5070 Laptop GPU (`sm_120`, `36` SMs, `317.73 GB/s` empirical DRAM copy ceiling) exposed three concrete GPU execution bottlenecks in `Qwen2.5-0.5B-Instruct` (`BF16`):

1. **Uncoalesced, under-occupied ragged paged attention (`40.4%` of GPU time)**: `ferrum_paged_gqa_attention_ragged_bf16` ran at `0.746 ms/layer` (`1.40 GB/s`) at `B = 1, T = 2,048` due to stride-`128 B` uncoalesced K/V reads and `Grid = (1, 14)` leaving `22 / 36` SMs idle.
2. **FP64 RoPE bottleneck (`12.5%` of GPU time) and `264` launch-overhead-bound micro-kernels/step**: `ferrum_rope_bf16` executed `1/64`-rate FP64 `pow`/`cos`/`sin`, while `add_bias_inplace`, `transpose_shd_to_hsd`, `add_inplace`, and `rms_norm` spent `2.7–3.5x` more time in Windows WDDM CPU launch dispatch than GPU compute.
3. **Unexplored GEMM algorithm and epilogue space**: `cuBLAS GemmEx` uses a single heuristic algorithm (`CUBLAS_GEMM_DEFAULT`) without bias epilogue fusion or shape-specific empirical autotuning.

Solving these matters to AI infrastructure because vertical kernel fusion, warp-cooperative Split-K FlashDecoding, and shape-keyed `cuBLASLt` autotuning form the core GPU execution layer of modern inference runtimes.

## Prerequisites and glossary

Read [P07-T01](P07-T01-profiling-nvtx-and-roofline-analysis.md), [P02-T03](P02-T03-cuda-rope-silu-mul-residual-add-and-cublas-gemm.md), [P05-T03](P05-T03-paged-attention-kernel-and-engine-integration.md), and [GLOSSARY.md](GLOSSARY.md) first.

| Term | Acronym | Plain definition |
| :--- | :--- | :--- |
| Vertical Operator Fusion | — | Merging sequential memory-bound ops (`residual + RMSNorm`, `bias + transpose + RoPE + paged KV scatter`) into one CUDA kernel so intermediates remain in registers and launch count drops sharply. |
| Warp-Cooperative Coalescing | — | Assigning 32 warp lanes across contiguous `head_dim` elements (`d = lane + 32*i`) so K and V loads merge into 100% coalesced 64/128-byte transactions and dot products reduce via `__shfl_xor_sync`. |
| Split-K FlashDecoding | — | Splitting a sequence's KV history `[0, attended_len)` across `num_splits` parallel thread blocks (`blockIdx.z`), each producing partial online-softmax `(m, l, acc)` merged by an exact log-sum-exp reduce kernel. |
| Shared-Memory Tiled GEMM | — | Partitioning `Y = X @ W^T` into `(BM, BN, BK)` tiles staged in `+1`-padded SMEM (avoiding 32-bank conflicts) with per-thread `TM x TN` register blocking. |
| `cuBLASLt` | — | NVIDIA's descriptor-based GEMM library exposing ranked heuristic discovery (`cublasLtMatmulAlgoGetHeuristic`), serializable `cublasLtMatmulAlgo_t` descriptors, workspace control, and `CUBLASLT_EPILOGUE_BIAS`. |
| Autotuning Cache | — | Lookup table keyed by `(device_name, cc, dtype, M, K, N, has_bias)` that empirically benchmarks candidate GEMM backends/algorithms, verifies parity, and persists the winner as JSON. |

## Worked example (small numbers)

1. **Launch reduction per `Qwen2.5-0.5B-Instruct` decode step (`24` layers)**:
   - **P06 Unfused**: `1` embed + `24 * (7 GEMMs + 2 rms_norm + 2 add + 3 bias + 3 transpose + 2 rope + 1 kv_write + 1 attn + 1 silu_mul)` + `3` final = **`508` launches/step**.
   - **P07-T02 Fused**:
     - `fused_add_rms_norm` merges `add_inplace + next rms_norm` (`24` post-attn + `23` inter-layer + `1` final = **`48` launches saved**, `33%` less hidden-state DRAM traffic).
     - `fused_q_bias_rope` merges `Q bias + transpose + fast FP32 RoPE` (**`48` launches saved**).
     - `fused_kv_bias_rope_paged_write_ragged` merges `K/V bias + K/V transpose + fast FP32 K-RoPE + ragged KV scatter` (**`120` launches saved**, eliminating `k_hsd`, `v_hsd`, and `k_rot` DRAM traffic entirely).
     - Total launches drop from **`508` -> `292`** (`v2` attention) or **`316`** (`Split-K` 2-pass attention for `B = 1..2`) — cutting **`192–216` launches/step** before CUDA Graphs!
2. **Warp-cooperative Split-K FlashDecoding (`B = 1, H_q = 14, T = 2,048, D = 64`)**:
   - Baseline launches `1 * 14 = 14` blocks (`39%` of `36` SMs) with stride-`128 B` uncoalesced K loads -> **`0.746 ms`**.
   - `Split-K = 8` launches `1 * 14 * 8 = 112` blocks (`3.1` blocks/SM). Each block's `8` warps stream `32` keys/warp with `100%` coalesced 64-byte BF16 reads and **zero `__syncthreads()` inside the KV loop** -> **`0.078 ms`** (**`9.57x` faster**, `max_abs_diff = 1.53e-5`!).
3. **Why `Split-K` is gated by `total_tokens * h_q < sm_count`**:
   - At `B = 8, T = 256`, `8 * 14 = 112` blocks already saturate all `36` SMs! Single-pass `v2` (`0.074 ms`) beats `splitk4` (`0.078 ms`) and `splitk8` (`0.084 ms`) because it avoids the second reduce kernel launch.

## Architecture and data flow

```mermaid
flowchart TD
  subgraph FusedLayer["P07-T02 Fused Transformer Layer (9 fewer launches/layer)"]
    N["norm [T, H]<br/>(produced by prev fused_add_rms_norm)"]
    QKV["cuBLAS / cuBLASLt GEMMs<br/>Q[T, q_dim], K[T, kv_dim], V[T, kv_dim]"]
    FQ["ferrum_fused_q_bias_rope_*<br/>Q bias + transpose + fast FP32 sincosf -> q_rot"]
    FKV["ferrum_fused_kv_bias_rope_paged_write_ragged_*<br/>K/V bias + fast K-RoPE -> scatter directly into k_pool/v_pool"]
    ATTN["Warp-Coop Paged GQA Attention<br/>B*H_q &lt; SM: Split-K FlashDecoding (2-pass LSE)<br/>B*H_q &gt;= SM: Single-pass v2 (0 inner barriers)"]
    O["o_proj GEMM -> ferrum_fused_add_rms_norm_*"]
    MLP["gate/up GEMMs -> silu_mul -> down GEMM -> ferrum_fused_add_rms_norm_*<br/>(produces next layer norm or final_norm!)"]
  end

  subgraph Autotune["GEMM Autotuning Plane (ferrum-cuda)"]
    AT["AutotuneCache (device, cc, dtype, M, K, N, has_bias)<br/>Benchmarks: Custom Tiled 64x64x16 vs cuBLAS GemmEx vs cuBLASLt rank 0..5"]
    JSON["configs/gemm-autotune-rtx5070.json"]
  end

  N --> QKV
  QKV --> FQ --> ATTN
  QKV --> FKV --> ATTN
  ATTN --> O --> MLP
  AT <--> JSON
```

## Implementation steps and code walkthrough

1. **Fused Transformer CUDA Kernels ([`kernels/cuda/fused_ops.cu`](../../kernels/cuda/fused_ops.cu), lines `1–371`)**:
   - `ferrum_fused_add_rms_norm_{f32,f16,bf16}` (`fused_ops.cu:76–157`): updates `h[row, col] += residual[row, col]` in-place, caches up to `8` updated FP32 elements/thread in `float reg_vals[8]` (covering `hidden <= 2,048` at `blockDim.x = 256` with zero second-pass `h` reload), reduces `sum_sq` via 3-barrier `fo_block_reduce_sum`, and writes `norm_out`.
   - `ferrum_fused_q_bias_rope_{f32,f16,bf16}` (`fused_ops.cu:164–237`): 1-D thread mapping over `total_tokens * h_q * (head_dim / 2)` (`pair_i = idx % half` for coalesced reads/writes); applies optional bias, computes fast FP32 `expf((-2.0f * pair_i / head_dim) * log_rope_theta)` + `sincosf`, and writes transposed `[h_q, total_tokens, head_dim]`.
   - `ferrum_fused_kv_bias_rope_paged_write_ragged_{f32,f16,bf16}` (`fused_ops.cu:247–371`): reads `k_shd`/`v_shd` + optional biases, skips padding tokens (`if (seq_i >= num_seqs) return;`), rotates K with fast FP32 `sincosf`, and scatters K/V directly into physical blocks via CSR `(flat_block_tables, bt_offsets, bt_lens)`.

2. **Warp-Cooperative Coalesced & Split-K FlashDecoding ([`kernels/cuda/paged_attention.cu`](../../kernels/cuda/paged_attention.cu), lines `900–1370`)**:
   - `paged_gqa_attention_warp_coop_impl<T, SPLIT_K>` (`paged_attention.cu:922–1095`): `8` warps (`256` threads) per block; each thread caches its Q slice in `q_reg[8]` and V accumulator in `acc_reg[8]`. Each warp loops `k_pos += 8` across its `[k_begin, k_end)` partition with `100%` coalesced `d = lane + 32*i` K/V reads, 5-step `__shfl_xor_sync` dot reduction, and register-resident online softmax (**`0` `__syncthreads()` inside the KV loop**). A single disjoint-row SMEM write + `__syncthreads()` + read-only merge writes either final `out` (`SPLIT_K = false`) or `(partial_m, partial_l, partial_acc)` (`SPLIT_K = true`).
   - `ferrum_paged_gqa_splitk_reduce_{f32,f16,bf16}` (`paged_attention.cu:1291–1370`): zero-SMEM log-sum-exp combine over `0..num_splits` into `out[t, hq, d]` (handling empty splits cleanly via `partial_l > 0.0f` and padding slots via `token_seq_ids[t] >= num_seqs`).

3. **Custom Tiled Shared-Memory GEMM ([`kernels/cuda/gemm_tiled.cu`](../../kernels/cuda/gemm_tiled.cu), lines `1–169`)**:
   - `ferrum_tiled_gemm_nt_{f32,f16,bf16}`: `BM = 64, BN = 64, BK = 16`, `16x16` block (`256` threads), `TM = 4, TN = 4` (`16` FP32 register accumulators/thread), `+1`-padded `As[64][17]` & `Bs[64][17]` SMEM eliminating bank conflicts, full non-multiple bounds guards, optional fused bias epilogue, and uniform 2-barrier loop (`0` racecheck hazards).

4. **Host-Validated Launchers, Dynamic `cuBLASLt`, and `AutotuneCache` (`crates/ferrum-cuda`)**:
   - [`crates/ferrum-cuda/build.rs`](../../crates/ferrum-cuda/build.rs) (`lines 14–22`): compiles `fused_ops.cu` and `gemm_tiled.cu` into native `sm_120` CUBINs alongside existing modules.
   - [`crates/ferrum-cuda/src/kernels.rs`](../../crates/ferrum-cuda/src/kernels.rs) (`lines 2120–2660`): safe host-validated launchers `fused_add_rms_norm`, `fused_q_bias_rope`, `fused_kv_bias_rope_paged_write_ragged`, `paged_gqa_attention_ragged_v2`, `paged_gqa_attention_ragged_splitk`, and `tiled_gemm_nt`.
   - [`crates/ferrum-cuda/src/cublaslt.rs`](../../crates/ferrum-cuda/src/cublaslt.rs) (`CuBlasLtHandle`, `CublasLtAlgo`, `find_heuristic_algos`, `linear_nt_with_algo`, `lines 1–505`): dynamically loads `cublasLt64_13.dll`, pre-allocates a `4 MiB` reusable workspace, supports `CUBLASLT_EPILOGUE_BIAS` via column-major `Y^T[N, M]` row-bias broadcast, and destroys temporary descriptors via RAII `LtDescriptors`.
   - [`crates/ferrum-cuda/src/autotune.rs`](../../crates/ferrum-cuda/src/autotune.rs) (`AutotuneKey`, `GemmBackendChoice`, `AutotuneCache::benchmark_and_select`, `lines 1–374`): zero-`unsafe` shape-keyed cache that benchmarks all candidates, validates parity, picks the fastest valid algorithm, and persists JSON (`configs/gemm-autotune-rtx5070.json`).

5. **Zero-`unsafe` Engine Wiring ([`crates/ferrum-engine/src/forward_cuda.rs`](../../crates/ferrum-engine/src/forward_cuda.rs))**:
   - Added [`CudaOptimizationConfig`](../../crates/ferrum-engine/src/forward_cuda.rs) (defaulting to fused kernels + Split-K when `total_tokens * h_q < sm_count`) and pre-allocated Split-K partial buffers inside `GpuScratch` so zero per-step allocations occur and P07-T03 CUDA Graph capture works seamlessly.

## Why this design? Alternatives and trade-offs

- **Custom SIMT Tiled GEMM + Dynamic `cuBLASLt` vs full CUTLASS C++ templates**: Building our own `64x64x16` tiled GEMM teaches tiling, register blocking, and bank-conflict padding cleanly in `169` lines, while `cuBLASLt` unlocks NVIDIA's `sm_120` Blackwell Tensor Core kernels (including `CUBLASLT_EPILOGUE_BIAS`) without adding a 400 MB C++ template submodule. Our measurements honestly show SIMT tiled GEMM trails Tensor Core `cuBLASLt` by `4.1–6.8x`, validating why production runtimes rely on vendor/MMA GEMM kernels while authoring custom fused non-GEMM & attention kernels.
- **FP32 `expf`/`sincosf` RoPE vs FP64 `pow`/`cos`/`sin`**: Cuts RoPE latency by `>10x` while preserving `< 1e-4` FP32 accuracy and `4/4` exact BF16 greedy token parity on real `Qwen2.5-0.5B-Instruct`.
- **Adaptive Split-K (`total_tokens * h_q < sm_count`)**: Avoids paying the extra reduce launch when batch size already fills all `36` SMs (`B = 8`), while capturing the massive **`7.9–9.6x`** speedup at low batch / long context (`B = 1, T = 1024..2048`).

## Safety, complexity and memory costs

- **Unsafe boundary**: `ferrum-engine` and `autotune.rs` remain `#![forbid(unsafe_code)]`; all `unsafe` calls stay single-op and `// SAFETY:`-documented inside `ferrum-cuda` (`kernels.rs` launchers and `cublaslt.rs` FFI).
- **`compute-sanitizer` verification**: Both `memcheck --leak-check full` (`0` errors, `0` bytes leaked) and `racecheck` (`0` hazards) passed cleanly across every fused kernel, warp-coop v2, Split-K (`4` & `8` splits), custom tiled GEMM, and `cuBLASLt` in `F32`, `F16`, and `Bf16`.
- **Extra VRAM cost**: Split-K scratch in `GpuScratch` uses `seq_len * h_q * max_splits * (head_dim + 2) * 4 B` (`~119 KiB` for `B = 4, splits = 4, D = 64`), and `CuBlasLtHandle` pre-allocates a reusable `4 MiB` workspace.

## Commands and actual test results

Environment: Windows 11 Build 26300, RTX 5070 Laptop GPU (`sm_120`, `36` SMs, Driver `616.56`), `rustc 1.101.0`, `nvcc 13.5.79`, `compute-sanitizer 2026.4.0.0`, `cublasLt64_13.dll`, pinned `Qwen/Qwen2.5-0.5B-Instruct` (`BF16`).

```powershell
# 1. CPU & GPU differential tests (F32/F16/BF16) + compute-sanitizer memcheck & racecheck
cargo test -p ferrum-cuda --locked                                              # 7 passed, 0 failed
cargo test -p ferrum-cuda --features cuda --test gpu_ops --locked -- p07_t02   # 1 passed, 0 failed
compute-sanitizer --tool memcheck --leak-check full --error-exitcode 1 <gpu_ops.exe> p07_t02
# -> LEAK SUMMARY: 0 bytes leaked in 0 allocations; ERROR SUMMARY: 0 errors
compute-sanitizer --tool racecheck --error-exitcode 1 <gpu_ops.exe> p07_t02
# -> RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)

# 2. Full Qwen2 differential tests with fused + warp-coop/Split-K enabled by default
cargo test -p ferrum-engine --features cuda --test qwen2_inference --locked    # 7 passed, 0 failed

# 3. Release P07-T02 microbenchmark + autotune + end-to-end A/B ablation (30 iters)
cargo run --release --locked -p ferrum-engine --features cuda --example p07_t02_bench -- --model models/qwen2.5-0.5b-instruct --output benchmarks/results/p07_t02_optimization_bench.json --autotune-cache configs/gemm-autotune-rtx5070.json
```

### 1. Fused Residual + RMSNorm (`BF16`, `H = 896`, `30` CUDA-event iters)

| Rows | Unfused `add + rms_norm` (dev) | Fused `fused_add_rms_norm` (dev) | GPU Speedup | Wall Speedup |
| ---: | ---: | ---: | ---: | ---: |
| `1` | `17.63 us` | **`12.70 us`** | **`1.39x`** | `1.30x` |
| `8` | `17.41 us` | **`12.80 us`** | **`1.36x`** | `1.17x` |
| `128` | `17.95 us` | **`12.86 us`** | **`1.40x`** | `1.18x` |

### 2. Paged GQA Attention (`BF16`, `H_q = 14, H_kv = 2, D = 64, B_blk = 16`, `30` iters)

| Batch `B` | Context `T` | P06 Baseline | Warp-Coop `v2` | `Split-K = 4` | `Split-K = 8` | Best Speedup | Best Achieved BW | Max Diff vs Baseline |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1` | `64` | `0.0356 ms` | `0.0227 ms` | **`0.0207 ms`** | `0.0441 ms` | **`1.72x`** | `1.76 GB/s` | `0.0` |
| `1` | `256` | `0.1021 ms` | `0.0556 ms` | `0.0297 ms` | **`0.0270 ms`** | **`3.78x`** | `4.99 GB/s` | `3.05e-5` |
| `1` | `1,024` | `0.3766 ms` | `0.1832 ms` | `0.0621 ms` | **`0.0475 ms`** | **`7.94x`** | `11.12 GB/s` | `0.0` |
| `1` | `2,048` | `0.7460 ms` | `0.3584 ms` | `0.1086 ms` | **`0.0780 ms`** | **`9.57x`** | **`13.50 GB/s`** | `1.53e-5` |
| `8` | `256` | `0.1404 ms` | **`0.0741 ms`** | `0.0779 ms` | `0.0844 ms` | **`1.89x`** | `14.54 GB/s` | `1.91e-6` |
| `8` | `1,024` | `0.5053 ms` | `0.2442 ms` | `0.2178 ms` | **`0.2100 ms`** | **`2.41x`** | **`20.10 GB/s`** | `1.91e-6` |

### 3. GEMM Autotuning Leaderboard (`BF16`, `FP32` Accum, `30` iters; persisted in `configs/gemm-autotune-rtx5070.json`)

| Qwen2 Shape `(M, K, N, bias)` | `cuBLAS GemmEx` | Custom Tiled `64x64x16` (SIMT) | Best `cuBLASLt` (Rank) | Winner & Achieved Perf |
| :--- | ---: | ---: | ---: | :--- |
| `(1, 896, 896, bias=true)` | `21.12 us` | `79.65 us` *(honest negative: 5.9x slower)* | **`13.54 us`** (`rank 5`, fused bias) | **`cuBLASLt`** (**`1.56x`** vs cuBLAS) |
| `(8, 896, 896, bias=true)` | `18.66 us` | `79.68 us` | **`16.99 us`** (`rank 0`, fused bias) | **`cuBLASLt`** (`1.10x` vs cuBLAS) |
| `(1, 896, 4864, bias=false)` | `33.47 us` (`261 GB/s`) | `176.54 us` (`49 GB/s`) | **`27.87 us`** (`rank 1`, **`313 GB/s`**) | **`cuBLASLt`** (**`1.20x`** vs cuBLAS) |
| `(8, 896, 4864, bias=false)` | `27.58 us` (`319 GB/s`) | `177.44 us` (`50 GB/s`) | **`25.89 us`** (`rank 1`, **`340 GB/s`**) | **`cuBLASLt`** (`1.07x` vs cuBLAS) |
| `(128, 896, 4864, bias=false)` | **`68.45 us`** (`16.30 TFLOPS`) | `284.29 us` (`3.92 TFLOPS`) | `68.86 us` (`rank 1`, `16.20 TFLOPS`) | **`cuBLAS GemmEx`** (tie within `0.6%`) |
| `(128, 4864, 896, bias=false)` | `75.33 us` (`14.81 TFLOPS`) | `410.94 us` (`2.71 TFLOPS`) | **`70.94 us`** (`rank 1`, **`15.73 TFLOPS`**) | **`cuBLASLt`** (`1.06x` vs cuBLAS) |
| `(1, 896, 151936, bias=false)` | `813.79 us` (`335 GB/s`) | `5,455 us` *(SIMT)* | **`798.94 us`** (`rank 2`, **`341 GB/s`**) | **`cuBLASLt`** (`1.02x` vs cuBLAS) |

### 4. End-to-End `Qwen/Qwen2.5-0.5B-Instruct` (`BF16`) Ablation (`benchmarks/results/p07_t02_optimization_bench.json`)

| Workload | P06 Baseline `p50` | P07-T02 Fused + Split-K `p50` | Speedup | Throughput Change | Greedy Match |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `decode_b1_ctx128` | `9.840 ms` | **`6.399 ms`** | **`1.54x`** | `101.6 -> 156.3 tok/s` | **Yes** (`max_logit_diff = 0.14`) |
| `decode_b8_ctx128` | `12.031 ms` | **`8.265 ms`** | **`1.46x`** | **`665.0 -> 967.9 tok/s`** | **Yes** (`max_logit_diff = 0.14`) |
| `decode_b1_ctx1024` | `20.986 ms` | **`7.244 ms`** | **`2.90x`** | **`47.6 -> 138.0 tok/s`** | **Yes** (`max_logit_diff = 0.14`) |
| `prefill_b1_t128` | `17.492 ms` | **`11.923 ms`** | **`1.47x`** | **`7,318 -> 10,736 tok/s`** | **Yes** (`max_logit_diff = 0.22`) |

## Failures and debugging notes

1. **`DType: Ord` & `serde_json` dependency move**: Initial compile of `autotune.rs` failed because `DType` does not derive `Ord` and `serde_json` was in `ferrum-cuda`'s `[dev-dependencies]`. Fixed by removing unnecessary `Ord` on `AutotuneKey` (already keyed by `canonical_id()`) and moving `serde_json` to `[dependencies]`.
2. **Honest negative result on custom tiled SIMT GEMM**: Our hand-written `64x64x16` shared-memory + `4x4` register-blocked SIMT GEMM reaches `3.92 TFLOPS` on `(128, 896, 4864)` vs `16.30 TFLOPS` for `cuBLAS` / `cuBLASLt` Tensor Cores (`4.15x` gap) and `49 GB/s` vs `313 GB/s` at `M = 1` (`6.3x` gap) because `M = 1` wastes `63/64` rows of each `BM = 64` tile and SIMT FMA lacks Blackwell `mma` Tensor Core instructions. Keeping this result in the autotune cache demonstrates why empirical selection beats assumptions.

## Interview questions and answers

1. **Why did `ferrum_paged_gqa_attention_ragged_v2` + `Split-K = 8` run `9.57x` faster than P06 baseline at `B = 1, T = 2,048`?**
2. **Why does `ferrum_tiled_gemm_nt` pad shared memory as `As[64][17]` instead of `As[64][16]`?**
3. **Why did `Split-K = 8` beat `v2` at `B = 1, T = 1,024` (`7.94x` vs `2.06x`), yet lose to `v2` at `B = 8, T = 256`?**
4. **How does `cuBLASLt`'s `CUBLASLT_EPILOGUE_BIAS` add row-major `bias[0..N]` without transposing any tensors?**
5. **Why can `cuBLASLt` heuristic rank `1`, `2`, or `5` beat `rank 0` on real hardware?**

### Answers
1. Two compounding hardware fixes: (a) mapping 32 warp lanes across contiguous `head_dim` turns stride-`128 B` uncoalesced loads into 100% coalesced cache-line transactions with zero `__syncthreads()` inside the KV loop, and (b) `Split-K = 8` scales grid blocks from `14` (`39%` of 36 SMs) to `112` (`3.1` blocks/SM), saturating every SM on the RTX 5070.
2. NVIDIA shared memory has `32` 4-byte banks. With stride `16`, threads reading along a column (`As[r][kk]` across `r`) hit the same banks repeatedly (16-way bank conflicts); padding to `17` (`gcd(17, 32) = 1`) shifts every row by one bank so column accesses are conflict-free.
3. At `B = 8, H_q = 14`, `112` blocks already fill all `36` SMs; splitting `T = 256` into 8 tiny 32-token slices adds global write+read traffic for `(partial_m, partial_l, partial_acc)` and a second reduce launch without unlocking idle SMs.
4. Row-major `Y[M, N]` has the exact memory layout of column-major `Y^T[N, M]`. `CUBLASLT_EPILOGUE_BIAS` adds `bias[row]` to every column of column-major `D[N, M]`, which corresponds directly to adding `bias[col]` to every row of row-major `Y[M, N]`.
5. `cublasLtMatmulAlgoGetHeuristic` ranks algorithms using a static analytical cost model; actual laptop GPU clock throttling, L2 cache residency, and driver/WDDM launch latencies vary per exact `(device, shape)`, so live empirical benchmarking in `AutotuneCache` finds faster winners (`1.56x` on `1x896x896` with bias!).

## Hands-on exercise

1. Inspect [`configs/gemm-autotune-rtx5070.json`](../../configs/gemm-autotune-rtx5070.json) and compare the winning `cuBLASLt` rank and achieved bandwidth on `1x896x4864` (`313 GB/s`) against `custom_tiled_64x64x16` (`49 GB/s`).
2. Re-run `p07_t02_bench` and edit `splitk_partitions` in `CudaOptimizationConfig` from `4` to `8` for `decode_b1_ctx1024` to see how much additional latency drops at `T = 1,024` vs `T = 128`!

## Sources and next step

- FlashDecoding blog (Stanford HazyResearch): *Flash-Decoding for long-context inference*.
- NVIDIA `cuBLASLt` API reference: `CUDA\v13.5\include\cublasLt.h`.
- Raw P07-T02 benchmark & autotune artifacts: [`benchmarks/results/p07_t02_optimization_bench.json`](../../benchmarks/results/p07_t02_optimization_bench.json) and [`configs/gemm-autotune-rtx5070.json`](../../configs/gemm-autotune-rtx5070.json).
- **Next step**: [P07-T03](P07-T03-persistent-metadata-and-cuda-graphs-for-decode-buckets.md) — eliminate the remaining `~3 ms` of host launch & metadata alloc/sync overhead by adding persistent fixed-address metadata buffers and **CUDA Graphs** for stable decode shape buckets (`B = 1, 2, 4, 8`) with safe eager fallback and cancellation verification!
