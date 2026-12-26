# P05-T03: Custom Paged Attention Kernel and Paged KV Engine Integration
Status: verified

## What problem does this solve?

The P05-T02 block allocator eliminates KV memory fragmentation by scattering a sequence's tokens across non-contiguous physical blocks (`block_table[logical_block] -> physical_block_id`). However, our Phase P03 attention kernel (`ferrum_causal_gqa_attention_*`) requires every token's Keys and Values to live inside one contiguous `[H_kv, max_seq_len, head_dim]` buffer.

To execute real Qwen2 prefill, prefix-cached suffix prefill (`start_pos > 0`), and autoregressive decode directly against a paged physical KV block pool without copying blocks into a contiguous slab, we need three custom CUDA C++ kernels (plus matching `#![forbid(unsafe_code)]` CPU reference routines and Rust engine integration):

1. **Paged KV Write (`ferrum_paged_kv_write_{f32,f16,bf16}`)**: Scatters newly projected `K` and `V` (`[H_kv, seq_len, head_dim]`) directly into physical blocks via `block_table` starting at `start_pos`.
2. **Paged KV Copy-on-Write (`ferrum_paged_kv_copy_block_{f32,f16,bf16}`)**: Copies `valid_tokens` (`1..block_size`) of K and V from `src_block` to `dst_block` across all KV heads on the GPU stream before mutating a shared or sealed partial tail block.
3. **Tiled Online-Softmax Paged Causal GQA Attention (`ferrum_paged_gqa_attention_{f32,f16,bf16}`)**: Computes causal Grouped Query Attention over non-contiguous physical blocks for both decode (`s_q = 1`) and suffix prefill (`s_q >= 1`) starting at any `start_pos >= 0`, handling partial trailing blocks cleanly and accumulating all dot products and softmax sums in `FP32`.

This matters to AI infrastructure because PagedAttention bridges virtual-memory-style KV management directly into GPU execution: zero VRAM defragmentation copies, zero wasted capacity, and exact numerical agreement with contiguous attention.

## Prerequisites and glossary

Read [P03-T02](P03-T02-qwen2-forward-pass-cpu-fp32-and-gpu-fp16-bf16.md), [P05-T01](P05-T01-kv-memory-math-and-fragmentation.md), [P05-T02](P05-T02-block-allocator-tables-cow-and-event-reclaim.md), and [GLOSSARY.md](GLOSSARY.md) first.

| Term | Acronym | Plain definition |
| :--- | :--- | :--- |
| Block Indirection Table | `block_table` | 1-D `u32` GPU buffer mapping logical block index `0..num_logical_blocks` to physical block IDs in the KV pool. |
| Coalesced Head-Dim Stride | — | Placing `head_dim` as the innermost stride (`1`) in `[num_pool_blocks, H_kv, block_size, head_dim]` so consecutive elements along `d` sit adjacent in VRAM. |
| Partial Last Block | — | Final logical block containing `1..(block_size - 1)` valid tokens (`seq_len % block_size != 0`), where attention strictly stops at `attended_len = start_pos + qi + 1` so unpopulated tail slots are never read. |
| Paged Attention | — | Attention kernel translating every logical key position `k_pos` through `block_table[k_pos / block_size]` and `k_pos % block_size` to gather K and V from arbitrary physical blocks. |
| Physical KV Pool | — | Pre-allocated per-layer `[num_blocks, H_kv, block_size, head_dim]` K and V slabs (`CpuPagedKvPool` / `GpuPagedKvPool`) shared across all sequences. |
| Suffix Prefill | — | Running prefill only over uncached trailing prompt tokens starting at `start_pos = cached_prefix_tokens > 0` while attending to all cached prefix blocks `0..start_pos`. |

## Worked example (small numbers)

Suppose `block_size = 4`, `num_pool_blocks = 8`, `H_kv = 2`, `head_dim = 4`, and a sequence currently has `9` tokens (`start_pos = 8`, decode query `s_q = 1`, `attended_len = 9`) stored across a **permuted** block table:

$$\text{block\_table} = [5,\; 2,\; 7]$$

- Logical block `0` (tokens `0..4`) lives in **physical block `5`**.
- Logical block `1` (tokens `4..8`) lives in **physical block `2`**.
- Logical block `2` (token `8`, **partial last block with 1 valid token**) lives in **physical block `7`**.

To read key position `k_pos = 6` for KV head `h_kv = 1`:
1. `logical_blk = 6 / 4 = 1`, `blk_off = 6 % 4 = 2`.
2. `phys_blk = block_table[1] = 2`.
3. Flat pool index into `k_pool[layer]`:
   $$\text{idx}(2, 1, 2, d) = \bigl((2 \times 2 + 1) \times 4 + 2\bigr) \times 4 + d = 22 \times 4 + d = 88 + d$$
4. Slots `9, 10, 11` inside physical block `7` are poisoned with `999.0` in our GPU differential tests to prove the kernel never touches past `attended_len = 9`!

## Architecture and data flow

```mermaid
flowchart TD
  BT["BlockTable (ferrum-kv)<br/>physical_block_ids() -> [u32]"]
  Plan["AppendPlan + retired_cow<br/>(ferrum-kv)"]
  subgraph CUDA_Layer["ferrum-cuda + kernels/cuda/paged_attention.cu (native sm_120 CUBIN)"]
    CoW["ferrum_paged_kv_copy_block_*<br/>Grid=(ceil(H_kv*valid*D/256)), Block=256"]
    Write["ferrum_paged_kv_write_*<br/>Grid=(ceil(H_kv*S*D/256)), Block=256"]
    Attn["ferrum_paged_gqa_attention_*<br/>Grid=(S_q, H_q), Block=256, SMEM=3.2 KiB + 2*D*4 B"]
  end
  Pool["GpuPagedKvPool (per-layer)<br/>[num_blocks, H_kv, block_size, head_dim]"]
  Fence["CudaEventFence (cuEventQuery / cuEventSynchronize)"]

  Plan -->|"if cow_copy"| CoW
  CoW --> Pool
  CoW -->|"record_kv_fence -> release_handle"| Fence
  BT -->|"validated u32 upload"| Write
  BT -->|"same block_table_gpu"| Attn
  Write --> Pool
  Pool --> Attn
  Attn -->|"on release / cancel"| Fence
```

## Implementation steps and code walkthrough

### 1. CUDA C++ kernels ([`kernels/cuda/paged_attention.cu`](../../kernels/cuda/paged_attention.cu), `482` lines)
Compiled ahead-of-time into a native `sm_120` CUBIN via [`crates/ferrum-cuda/build.rs:14-20`](../../crates/ferrum-cuda/build.rs):

- **FP32 accumulation & race-free 3-barrier reductions (`paged_attention.cu:19-105`)**:
  `pa_to_f32` / `pa_from_f32<T>` convert `float`, `__half`, and `__nv_bfloat16` cleanly; `pa_block_reduce_max` and `pa_block_reduce_sum` use `__shfl_down_sync` + `reduce_smem[32]` with **three uniform `__syncthreads()` barriers** (after warp write, after warp-0 reduction, and after every thread reads `smem[0]`) to eliminate shared-memory WAR/WAW hazards.
- **`ferrum_paged_kv_write_{f32,f16,bf16}` (`paged_attention.cu:111-214`)**:
  1-D thread mapping (`idx -> (hkv, s, d)`), computes `pos = start_pos + s`, `logical_blk = pos / block_size`, `blk_off = pos % block_size`, loads `phys_blk = block_table[logical_blk]` with explicit bounds guards (`logical_blk < num_logical_blocks`, `phys_blk < num_pool_blocks`), and writes both `k_pool[dst_idx]` and `v_pool[dst_idx]`.
- **`ferrum_paged_kv_copy_block_{f32,f16,bf16}` (`paged_attention.cu:221-297`)**:
  1-D thread mapping over `num_kv_heads * valid_tokens * head_dim`, copying only `0..valid_tokens` from `src_block` into `dst_block` inside `k_pool` and `v_pool` (disjoint blocks enforced on host).
- **`ferrum_paged_gqa_attention_{f32,f16,bf16}` (`paged_attention.cu:308-482`)**:
  - **Grid / Block**: `Grid = (s_q, h_q, 1)`, `Block = (256, 1, 1)`. Each thread block computes one `(query_pos qi, query_head hq)` output vector of length `head_dim`, mapping `hkv = hq / (h_q / h_kv)`.
  - **Shared memory**: Dynamic `2 * head_dim * 4 B` (`q_smem[D]`, `acc_smem[D]`) + static `3,200 B` (`tile_scores[256]`, `tile_phys_blocks[256]`, `tile_block_offsets[256]`, `reduce_smem[32]`).
  - **Tile loop (`TILE_K = 256`, `paged_attention.cu:349-410`)**:
    1. Thread `tid < tile_len` translates `k_pos = k_start + tid` once through `block_table`, caches `(phys_blk, blk_off)` in shared memory, computes FP32 `dot(q_smem, k_vec) * rsqrtf(head_dim)`, and stores `tile_scores[tid]`.
    2. Runs `pa_block_reduce_max`, computes `m_new` and `rescale_prev = expf(m_prev - m_new)`, exponentiates `p = expf(tile_scores[tid] - m_new)`, and runs `pa_block_reduce_sum` to update running normalizer `l_new`.
    3. Threads stride across `d = tid; d < head_dim; d += 256`, reusing cached `(tile_phys_blocks[j], tile_block_offsets[j])` with zero repeated integer divisions or `block_table` loads to accumulate `acc_smem[d] = acc_smem[d] * rescale_prev + pv`.
    4. Ends every tile with `__syncthreads()` before advancing `k_start += 256`.
    5. Normalizes `out_vec[d] = pa_from_f32<T>(acc_smem[d] / l_prev)`.

### 2. Host-validated Rust FFI wrappers ([`crates/ferrum-cuda/src/kernels.rs`](../../crates/ferrum-cuda/src/kernels.rs))
- `CudaKernels::load` (`kernels.rs:111`) loads `PAGED_ATTENTION_CUBIN` into `mod_paged_attention` and resolves all 9 typed functions (`fn_paged_kv_write`, `fn_paged_kv_copy_block`, `fn_paged_gqa_attention`); `Drop` (`kernels.rs:1732`) synchronizes and unloads `mod_paged_attention`.
- `paged_kv_write` (`kernels.rs:1339`), `paged_kv_copy_block` (`kernels.rs:1462`), and `paged_gqa_attention` (`kernels.rs:1567`) validate matching dtypes, positive dimensions, GQA divisibility (`h_q % h_kv == 0`), `src_block != dst_block`, `valid_tokens <= block_size`, `end_pos <= block_table.len() * block_size`, checked buffer element counts, shared-memory device limit (`dyn_smem + 3200 <= max_shared_memory_per_block`), and grid limits BEFORE every `unsafe { launch_kernel(...) }`.

### 3. Zero-`unsafe` Engine Pools, Event Fences & Forward Passes (`crates/ferrum-engine`)
- [`crates/ferrum-engine/src/paged_kv.rs`](../../crates/ferrum-engine/src/paged_kv.rs) (`426` lines, `#![forbid(unsafe_code)]`):
  - `CpuPagedKvPool` (`paged_kv.rs:22`): per-layer `Vec<Vec<f32>>` with `apply_cow_copy` (`copy_within`) and `write_layer`.
  - `CudaEventFence` (`paged_kv.rs:232`): wraps `Mutex<CudaEvent>` implementing `ferrum_kv::CompletionFence` (`is_complete` -> `cuEventQuery`, `wait` -> `cuEventSynchronize`) with **zero `unsafe`**!
  - `GpuPagedKvPool` (`paged_kv.rs:272`): pre-allocates zeroed per-layer `GpuFloatBuffer` pools in `F32`/`F16`/`Bf16`, provides `record_completion_fence(&stream)` and `apply_cow_copy(&kernels, cow, &stream)`.
- [`crates/ferrum-engine/src/forward_cpu.rs:124-345`](../../crates/ferrum-engine/src/forward_cpu.rs) (`CpuQwen2Engine::forward_paged` + `causal_gqa_attention_from_paged_pool` at `forward_cpu.rs:815-884`) and [`crates/ferrum-engine/src/forward_cuda.rs:321-674`](../../crates/ferrum-engine/src/forward_cuda.rs) (`CudaQwen2Engine::forward_paged`):
  Validate every physical block ID in `block_table` on host BEFORE uploading `block_table_gpu`, execute suffix prefill (`start_pos >= 0`) or single-token decode across all layers, and keep temporary GPU buffers alive until `copy_to_host_f32(&self.stream)` synchronizes the stream.

## Why this design? Alternatives and trade-offs

- **One unified tiled online-softmax kernel for both decode and suffix prefill**: Reuses our proven race-free 3-barrier online softmax pattern from P03 and handles arbitrary context lengths (`> 256` tiles) with $O(1)$ extra VRAM (`3.2 KiB + 2*D*4 B` SMEM).
- **Honest measured trade-off & P07 optimization target**: Our 30-iteration RTX 5070 microbenchmark (`benchmarks/results/p05_paged_kv_bench.json`) shows **`max_abs_diff = 0.0`** (bit-exact BF16 parity with contiguous attention!), but reveals a real decode kernel latency overhead on randomly permuted blocks as context length grows (`0.057 ms` vs `0.022 ms` p50 at `T = 256`; `0.200 ms` vs `0.058 ms` at `T = 1024`; `0.405 ms` vs `0.112 ms` at `T = 2048`, achieving `2.40 GB/s` vs `7.80 GB/s`). Why?
  1. `Grid = (1, 14)` launches only `14` blocks on our `36`-SM RTX 5070 (`39%` SM occupancy, zero split-K parallelism across KV tiles).
  2. In `Q·K`, adjacent threads in a warp process adjacent `k_pos` values — across randomly permuted physical blocks (`B = 16`), each half-warp jumps to a different physical block and strides across `d` in an inner loop (`64` scalar loads), hurting L1/L2 coalescing.
  3. **Decision**: Keep this clean, 100% `racecheck`-verified kernel for P05 correctness & P06 batching, and target split-K FlashDecoding + warp-cooperative `d`-coalesced vectorized loads (`uint4`) guided by Nsight Compute in **P07**!

## Safety, complexity and memory costs

- **Unsafe boundary**: Zero `unsafe` in `ferrum-kv` and `ferrum-engine`; only 3 single-call `launch_kernel` `unsafe` blocks inside `ferrum-cuda/src/kernels.rs` (each host-validated and `// SAFETY:` documented).
- **Compute & VRAM complexity**:
  - Attention FLOPs per decode step: $O(H_q \cdot T \cdot D)$.
  - Extra VRAM per forward call: only `block_table_gpu` (`4 B * ceil(T / B)` — just `512 B` for `T = 2048, B = 16`).
  - Shared memory per block for `D = 64`: `3,200 + 512 = 3,712 B` (`< 8%` of the `48 KiB` default block SMEM limit).
- **Common bugs prevented**:
  1. Reading uninitialized/poisoned slots past `seq_len % block_size` in partial last blocks -> verified by pre-filling pools with `999.0` sentinel in `gpu_ops.rs:970-976`.
  2. Shared-memory data races between consecutive tiles or reductions -> verified by `compute-sanitizer --tool racecheck` (`0 hazards`).
  3. Out-of-bounds physical block IDs in GPU `block_table` -> validated both on host (`forward_cuda.rs:384-393`) and inside CUDA kernels (`phys_blk < num_pool_blocks`).

## Commands and actual test results

Environment: Windows 11 Build 26300, RTX 5070 Laptop GPU (`sm_120`), Driver `616.56`, `nvcc 13.5.79`, `compute-sanitizer 2026.4.0.0`.

```powershell
# 1. GPU paged kernel differential tests (permuted blocks, partial tails, CoW, F32/F16/BF16)
cargo test -p ferrum-cuda --features cuda --test gpu_ops --locked -- p05
# 2. CPU + CUDA end-to-end paged Qwen2 parity, CoW fork, and event fence tests
cargo test -p ferrum-engine --features cuda --test qwen2_inference --locked -- paged
# 3. Hardware memory & shared-memory race verification (4 sanitizer passes)
compute-sanitizer --tool memcheck --leak-check full target\debug\build\ferrum-cuda\9d49a2c7377875c8\out\gpu_ops-9d49a2c7377875c8.exe p05 --nocapture
compute-sanitizer --tool racecheck target\debug\build\ferrum-cuda\9d49a2c7377875c8\out\gpu_ops-9d49a2c7377875c8.exe p05 --nocapture
compute-sanitizer --tool memcheck --leak-check full target\debug\build\ferrum-engine\5d0cbee7524913b0\out\qwen2_inference-5d0cbee7524913b0.exe paged --nocapture
compute-sanitizer --tool racecheck target\debug\build\ferrum-engine\5d0cbee7524913b0\out\qwen2_inference-5d0cbee7524913b0.exe paged --nocapture
```

Actual results (recorded 2026-12-26):
- `gpu_ops p05`: `1 passed; 0 failed` (15 dtype × shape cases across `F32`/`F16`/`Bf16`, `B = 4, 8, 16`, `L = 1, 13, 45, 270, 273`, plus CoW and negative validation tests).
- `qwen2_inference paged`: `3 passed; 0 failed` (`cpu_paged_prefill_decode_and_cow_fork_match_contiguous_reference`, `cuda_paged_prefill_decode_cow_and_event_fence_match_contiguous`, `paged_prefix_cached_generation_matches_contiguous_isolates_tenants_and_cleans_up_on_cancel`).
- `compute-sanitizer memcheck --leak-check full` (`gpu_ops p05` & `qwen2_inference paged`): **`0 bytes leaked in 0 allocations`**, **`0 errors`**.
- `compute-sanitizer racecheck` (`gpu_ops p05` & `qwen2_inference paged`): **`0 hazards displayed (0 errors, 0 warnings)`**.

### Measured Decode Attention Microbenchmark (`Qwen2.5-0.5B` BF16, `H_q=14, H_kv=2, D=64, B=16`, 10 warmup + 30 CUDA-event iters)

| Context `T` | Permuted Blocks | Contiguous p50 (ms) | Paged p50 (ms) | Mean Ratio (`paged/contig`) | Max Abs Diff | Paged Eff. BW |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `64` | `4` | `0.0147` | `0.0243` | `0.69x` (WDDM jitter) | `0.0` | `0.88 GB/s` |
| `256` | `16` | `0.0218` | `0.0574` | `1.78x` | `0.0` | `2.28 GB/s` |
| `512` | `32` | `0.0340` | `0.1052` | `2.77x` | `0.0` | `2.48 GB/s` |
| `1024` | `64` | `0.0582` | `0.2001` | `3.80x` | `0.0` | `2.38 GB/s` |
| `2048` | `128` | `0.1120` | `0.4048` | `3.25x` | `0.0` | `2.40 GB/s` |

Raw JSON: [`benchmarks/results/p05_paged_kv_bench.json`](../../benchmarks/results/p05_paged_kv_bench.json).

## Failures and debugging notes

No kernel crashes or sanitizer findings occurred. Two honest performance regressions/trade-offs were measured and recorded as P07 targets:
1. **Paged decode attention kernel latency (`2.8x–3.8x` at `T = 512..2048`)**: Launching `Grid = (1, 14)` on a `36`-SM GPU with per-thread `d`-loop striding over randomly permuted blocks reaches `2.40 GB/s` vs `7.80 GB/s` contiguous.
2. **End-to-end eager decode TPOT (`13.26–13.85 ms` paged vs `7.93–8.95 ms` contiguous P03/P04)**: In `forward_cuda.rs:407-412`, allocating and freeing a fresh `block_table_gpu` (`cuMemAlloc` + H2D + `stream.synchronize()` + `cuMemFree`) alongside `token_ids_gpu` and `positions_gpu` on every decode token adds WDDM driver overhead on Windows. Reusing pre-allocated device scratch buffers + CUDA Graphs in P07 will eliminate this overhead completely.

## Interview questions and answers

### Questions
1. Why is `head_dim` placed as the innermost dimension in `[num_pool_blocks, H_kv, block_size, head_dim]`?
2. How does `ferrum_paged_gqa_attention_*` avoid recomputing `k_pos / block_size` and reloading `block_table` during the `V` accumulation loop?
3. Why does `p05_paged_kv_and_attention_match_contiguous_across_permutations_and_partial_blocks` fill the entire GPU KV pool with `999.0` before calling `paged_kv_write`?
4. Why does `pa_block_reduce_max` need a **third** `__syncthreads()` after every thread reads `smem[0]`?
5. Why did our `T = 2048` paged decode kernel achieve only `2.40 GB/s` effective KV bandwidth on RTX 5070, and what two changes in P07 will speed it up?

### Answers
1. Keeping `head_dim` at stride `1` ensures all `D = 64` elements of one token's K or V vector lie in a single contiguous `128`-byte (`BF16`/`FP16`) or `256`-byte (`FP32`) memory segment, aligning with GPU cache lines and enabling vectorized loads.
2. During the `Q·K` phase of each `256`-key tile, thread `tid < tile_len` computes `(phys_blk, blk_off)` once and stores them in static shared arrays `tile_phys_blocks[256]` and `tile_block_offsets[256]`, which the `V` loop reads from on-chip SRAM.
3. To catch off-by-one bugs on partial last blocks (`total_len % block_size != 0`) or wrong block-table lookups: if the kernel ever reads one slot past `attended_len = start_pos + qi + 1`, the `999.0` poison value blows up the softmax score and immediately fails the differential assertion!
4. Without the trailing barrier, a fast warp returning from `pa_block_reduce_max` could enter the very next `pa_block_reduce_sum` and overwrite `reduce_smem[warp_id]` while a slow warp is still reading `reduce_smem[0]` from the previous reduction (a WAR race that `compute-sanitizer --tool racecheck` flags).
5. First, launching `Grid = (1, 14)` activates only `14` of `36` SMs (`39%` occupancy) with no split-K parallelism across the `2,048` keys. Second, mapping one thread per `k_pos` causes each thread to loop sequentially over `d = 0..64` across scattered physical blocks rather than having a warp cooperatively coalesce `128`-byte loads along `d`. P07 will address both with split-K FlashDecoding and warp-cooperative vectorized loads.

## Hands-on exercise

1. Read `kernels/cuda/paged_attention.cu` lines `349-410` and trace by hand what `tile_len`, `logical_blk`, and `blk_off` equal on tile 0 and tile 1 when `attended_len = 270` and `block_size = 16`.
2. Re-run `compute-sanitizer --tool racecheck` on `gpu_ops p05` after building tests (`cargo test -p ferrum-cuda --features cuda --test gpu_ops --no-run`) to confirm `0 hazards displayed` on your own terminal.

## Sources and next step

- PagedAttention paper (Kwon et al., SOSP 2023): https://arxiv.org/abs/2309.06180
- FlashAttention online softmax (Dao et al., 2022): https://arxiv.org/abs/2205.14135
- `IMPLEMENTATION.md` Section 5 (P05-T03)
- Next step: [P05-T04](P05-T04-tenant-prefix-cache-lru-eviction-and-metrics.md) — Tenant-scoped Automatic Prefix Cache, exact collision verification, LRU eviction, live server integration, and CPU offload cost analysis.
