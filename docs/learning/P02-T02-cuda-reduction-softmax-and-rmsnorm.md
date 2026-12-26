# P02-T02: CUDA Reduction, Stable Softmax, and RMSNorm Kernels
Status: verified

## What problem does this solve?

Elementwise kernels like vector-add require zero communication between threads. Real LLM layers, however, rely heavily on **parallel reductions** combining hundreds or thousands of elements into one scalar per row:
- **Softmax** needs two row-wide reductions: `max(x)` (numerical stability) and `sum(exp(x - max))` (normalization).
- **RMSNorm** needs one row-wide reduction: `sum(x_j^2)` to compute `rsqrt(mean_sq + eps)`.

Running reductions on 1 GPU thread per row leaves 97% of every warp idle, while careless parallel reductions introduce **shared-memory data races** (RAW/WAR hazards) or **deadlocks** if `__syncthreads()` is placed inside a divergent `if (tid < cols)` branch.

In **P02-T02**, we implemented three verified CUDA C++ kernels in [kernels/cuda/reductions.cu](../../kernels/cuda/reductions.cu) (`ferrum_reduce_sum_f32`, `ferrum_softmax_f32`, `ferrum_rms_norm_f32`), validated them against both `ferrum-tensor` CPU reference and PyTorch fixtures across non-multiple widths and extreme logits (`±1000.0`), and verified **0 hazards** under NVIDIA `compute-sanitizer --tool racecheck`!

## Prerequisites and glossary

Read [P02-T01](P02-T01-cuda-context-memory-streams-and-vector-add.md), [P01-T02](P01-T02-cpu-reference-ops-and-pytorch-differential-tests.md), and [GLOSSARY.md](GLOSSARY.md) first.

| Term | Acronym | Plain definition |
| :--- | :--- | :--- |
| Block-Stride Loop | — | Loop `for (col = threadIdx.x; col < cols; col += blockDim.x)` allowing a 256-thread block to process rows of any width (`1` to `151,936+`) while keeping all threads alive for barriers. |
| Parallel Reduction | — | Combining $N$ values into 1 summary value (`sum` or `max`) in $O(\log N)$ parallel tree steps. |
| Shared Memory | SMEM | Fast on-chip SRAM (`48 KiB` default / `99 KiB` opt-in per block on RTX 5070) shared by all threads in a block. |
| Thread Synchronization | `__syncthreads()` | Block-wide barrier ensuring shared-memory visibility; MUST be reached uniformly by every thread in the block. |
| Warp Shuffle | `__shfl_down_sync` | Register-to-register lane exchange inside a 32-thread warp without touching shared memory. |

## Worked example (small numbers)

Two-stage reduction with `blockDim.x = 256` (`8` warps) summing `cols = 5` values `[1, 2, 3, 4, 5]`:
1. **Block-stride load**: Threads `0..4` hold `1..5`; threads `5..255` hold identity `0.0` (or `-INFINITY` for `max`). Zero early returns!
2. **Stage 1 (Warp shuffle)**: 5 register-only `__shfl_down_sync` steps (`offset = 16, 8, 4, 2, 1`) put `15.0` in lane 0 of warp 0 and `0.0` in lane 0 of warps `1..7`.
3. **Stage 2 (Shared memory `smem[32]`)**: Lane 0 of each warp writes `smem[warp_id]`; **Barrier 1** (`__syncthreads()`); warp 0 reduces `smem[0..7]` and writes `smem[0] = 15.0`; **Barrier 2** broadcasts `smem[0]` to all 256 threads; **Barrier 3** guarantees every thread finishes reading `smem[0]` before a subsequent reduction (`softmax` pass 2!) overwrites `smem[]`.

## Architecture and data flow

```mermaid
flowchart LR
  Row["1 Block = 1 Row (blockIdx.x = row)<br/>256 threads (8 warps)"] --> Stride["Block-Stride Pass<br/>col = tid, tid+256, ..."]
  Stride --> Warp["Stage 1: Warp Shuffle<br/>__shfl_down_sync(0xffffffff, val, 16..1)"]
  Warp --> Smem["Stage 2: smem[warp_id] + Barrier 1 +<br/>Warp 0 Shuffle + Barrier 2"]
  Smem --> Guard["Read total = smem[0] + Barrier 3<br/>(prevents WAR racecheck hazard!)"]
  Guard --> Write["Coalesced Output Write<br/>(softmax / rms_norm)"]
```

## Implementation steps and code walkthrough

- [kernels/cuda/reductions.cu](../../kernels/cuda/reductions.cu):
  - `warp_reduce_sum` (`L11`), `warp_reduce_max` (`L18`).
  - `block_reduce_sum` (`L25`), `block_reduce_max` (`L50`) — 3-barrier race-free shared-memory handoff (`128` bytes static SMEM per block).
  - `ferrum_reduce_sum_f32` (`L75`) — grid-stride per-block sum writing `block_sums[blockIdx.x]`.
  - `ferrum_softmax_f32` (`L98`) — 3-pass stable row softmax (`max` -> `exp & sum` -> `normalize`).
  - `ferrum_rms_norm_f32` (`L137`) — 2-pass row RMSNorm (`sum_sq` -> `rsqrtf` + weight scale).
- [crates/ferrum-cuda/src/kernels.rs](../../crates/ferrum-cuda/src/kernels.rs):
  - `reduce_sum_f32` (`L267`) — two-pass GPU tree reduction handling arbitrary input lengths `0..N` (syncs before dropping intermediate `partials` buffer!).
  - `softmax_f32` (`L326`) — validates `cols > 0`, `rows * cols` overflow, exact buffer lengths, and `grid_x <= max_grid_dim_x`.
  - `rms_norm_f32` (`L378`) — validates `hidden > 0`, finite `eps >= 0.0`, `weight.len() == hidden`, and exact buffer lengths.
- [crates/ferrum-cuda/tests/gpu_ops.rs](../../crates/ferrum-cuda/tests/gpu_ops.rs): `p02_t02_reduce_sum_softmax_and_rmsnorm_match_cpu_and_extreme_logits` (`L95`) tests non-multiple sizes (`1, 5, 17, 255, 256, 257, 896, 1025, 4099`), extreme logits `±1000.0`, and invalid inputs (`cols = 0`, negative `eps`).

#### Annotated excerpt — race-free 3-barrier block reduction (`kernels/cuda/reductions.cu:25-48`)
```cpp
__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    int num_warps = blockDim.x >> 5;

    val = warp_reduce_sum(val);
    if (lane == 0) {
        smem[warp_id] = val;
    }
    __syncthreads();                       // Barrier 1: all warp totals visible to warp 0

    if (warp_id == 0) {
        float warp_val = (lane < num_warps) ? smem[lane] : 0.0f;
        warp_val = warp_reduce_sum(warp_val);
        if (lane == 0) {
            smem[0] = warp_val;
        }
    }
    __syncthreads();                       // Barrier 2: smem[0] visible to all 256 threads

    float total = smem[0];
    __syncthreads();                       // Barrier 3: all threads read smem[0] before reuse (0 WAR hazards!)
    return total;
}
```

## Why this design? Alternatives and trade-offs

| Decision | Chosen approach | Alternative considered | Trade-off |
| :--- | :--- | :--- | :--- |
| Intra-warp reduction | `__shfl_down_sync` | Shared-memory tree across 256 threads | Uses only 128 B SMEM per block and removes 5 barriers per reduction. |
| Row mapping | 1 block per row + block-stride loop | Require `cols <= 1024` | Works unchanged for Qwen2.5 `hidden = 896`, MLP `4864`, and vocab `151,936`. |
| Barrier 3 in `block_reduce_*` | Extra `__syncthreads()` after reading `smem[0]` | Reuse `smem` without post-read barrier | Tiny ~10 ns barrier cost eliminates WAR hazards when `softmax` calls `block_reduce_max` then `block_reduce_sum` back-to-back. |

## Safety, complexity and memory costs

- **Safety**: Zero divergent barriers, uniform block-level `if (row >= rows) return;`, verified **0 memory errors** (`memcheck`) and **0 shared-memory hazards** (`racecheck`) on RTX 5070.
- **Complexity**: $O(\text{rows} \cdot \text{cols})$ total work, $O(\text{cols} / 256 + \log 256)$ parallel depth per block.
- **Memory cost**: `128` bytes static shared memory per block; one output `DeviceBuffer<f32>`.

## Commands and actual test results

Ran on `2026-12-26`, RTX 5070 Laptop GPU (`sm_120`), CUDA Driver `13.4`, `nvcc 13.5.79`, `compute-sanitizer 2026.4.0.0`:

```text
> cargo test --locked -p ferrum-cuda --features cuda --test gpu_ops
test p02_t02_reduce_sum_softmax_and_rmsnorm_match_cpu_and_extreme_logits ... ok
(verified reduce_sum n=0..4099; softmax 1x1, 3x5, 4x17, 2x255, 2x257, 2x1025, extreme ±1000.0;
 rms_norm 1x2, 3x17, 4x257, 2x896; plus 6 PyTorch softmax/rms_norm fixtures at atol=1e-5, rtol=1e-5)

> compute-sanitizer.exe --tool memcheck --leak-check full <gpu_ops.exe> --test-threads=1
========= LEAK SUMMARY: 0 bytes leaked in 0 allocations
========= ERROR SUMMARY: 0 errors

> compute-sanitizer.exe --tool racecheck <gpu_ops.exe> --test-threads=1
========= RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)
```

## Failures and debugging notes

- **Proactive WAR hazard prevention**: During kernel design before compiling, we identified that calling `block_reduce_max` immediately followed by `block_reduce_sum` on the same `__shared__ float smem[32]` would allow a fast warp to overwrite `smem[0]` before slower warps finished reading `row_max` from `smem[0]`. Adding Barrier 3 after `float total = smem[0]` produced **0 hazards (0 errors, 0 warnings)** on the very first `racecheck` run.

## Interview questions and answers

### Questions
1. Why is putting `if (threadIdx.x >= cols) return;` before `__syncthreads()` a catastrophic GPU bug?
2. How does `__shfl_down_sync` reduce 32 values without touching shared memory?
3. Why must we pass `-INFINITY` (not `0.0f`) as the identity element for `block_reduce_max`?
4. In `ferrum_softmax_f32` with `cols = 151,936` (Qwen2.5 vocab size) and `blockDim.x = 256`, how many loop iterations does each thread run?
5. Why did `block_reduce_max` need a third `__syncthreads()` *after* reading `smem[0]`?

### Answers
1. `__syncthreads()` is a block-wide barrier: if some threads return early while others wait, the block deadlocks permanently (or triggers UB under independent thread scheduling). Block-stride loops keep all 256 threads alive through every barrier.
2. `__shfl_down_sync` reads another lane's register directly across the SM's intra-warp shuffle network in one instruction without shared-memory loads/stores or barriers.
3. If every real logit in a row is negative (e.g., `[-10.0, -5.0, -8.0]`), initializing `local_max = 0.0f` produces the wrong maximum `0.0f`, destroying stability and underflowing probabilities.
4. $\lceil 151{,}936 / 256 \rceil = 594$ coalesced iterations per thread (`col = tid, tid+256, ...`).
5. Without the third barrier, warp 0 could finish reading `smem[0]`, loop over a short row in pass 2, and write the new warp-0 sum into `smem[0]` before warp 7 has finished reading the old `row_max` from `smem[0]`—a classic Write-After-Read (WAR) race caught by `compute-sanitizer --tool racecheck`.

## Hands-on exercise

1. Inspect [kernels/cuda/reductions.cu](../../kernels/cuda/reductions.cu#L25-L73) and trace all 3 `__syncthreads()` barriers.
2. Run `compute-sanitizer.exe --tool racecheck` yourself on the compiled `gpu_ops` binary (exact command in P02-T04) and confirm `0 hazards displayed (0 errors, 0 warnings)`.

## Sources and next step

- Mark Harris (NVIDIA), *Optimizing Parallel Reduction in CUDA*.
- NVIDIA CUDA C++ Programming Guide — Warp Shuffle Functions.
- Next step: [P02-T03: CUDA RoPE, Fused SiLU-Mul, Residual Add, and cuBLAS GEMM](P02-T03-cuda-rope-silu-mul-residual-add-and-cublas-gemm.md).
