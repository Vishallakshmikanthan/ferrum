# P09-T02: Porting RMSNorm and Vector-Add to `cuda-oxide` & `cutile-rs` and Comparing Against CUDA C++
Status: verified

## What problem does this solve?

Vector addition proves a GPU compiler works, but real transformer inference depends on **block-level reductions** (`RMSNorm`, `Softmax`, `Attention`). In FERRUM, `RMSNorm` runs **48 times per step** across Qwen2.5-0.5B's 24 decoder layers.

In this task, we ported FERRUM's verified `ferrum_rms_norm_f32` (and `ferrum_vector_add_f32`) to BOTH experimental NVIDIA CUDA Rust tracks—**`cuda-oxide` (`v0.5.0`, SIMT Rust)** and **`cutile-rs` (`0.6.0-dev` @ `92b6886933`, Tile IR Rust)**—and benchmarked all three backends head-to-head on the exact same inputs, shapes, and GPU (`RTX 5070 Laptop GPU`, `sm_120`, CUDA `13.5`).

**Why this matters to AI infrastructure**: Real kernel engineering weighs five concrete dimensions simultaneously—numerical parity, steady-state GPU latency/bandwidth, cold compile/JIT cost, code complexity, and the exact safety boundary—rather than picking a toolchain on marketing claims.

## Prerequisites and glossary

Read [P02-T02](P02-T02-cuda-reduction-softmax-and-rmsnorm.md), [P07-T01](P07-T01-profiling-nvtx-and-roofline-analysis.md), [P09-T01](P09-T01-cuda-rust-releases-toolchain-and-hello-kernels.md), and [GLOSSARY.md](GLOSSARY.md) first.

| Term | Acronym | Plain definition |
| :--- | :--- | :--- |
| Root Mean Square Normalization | RMSNorm | `y[r, c] = x[r, c] * rsqrt(mean_j(x[r, j]^2) + eps) * weight[c]` (no mean subtraction). |
| Two-Phase Block Reduction | — | Phase 0 reduces across each 32-lane warp with shuffle instructions (`__shfl_down_sync` / `warp::reduce_sum_f32`) and writes 1 sum per warp to shared memory; Phase 1 sums across warp leaders after a block barrier. |
| L2-Resident vs DRAM-Resident | — | Our RTX 5070 has a `32 MiB` L2 cache. Buffers smaller than `32 MiB` (`N = 1M`, `512x4096`) achieve `470–694 GB/s` from L2; buffers exceeding `2x L2` (`N = 16M` = `201 MB`, `4096x4096` = `134 MB`) measure true GDDR7 DRAM bandwidth (`~340–349 GB/s`). |
| Safety Boundary | — | Exact division between compiler-checked invariants and `unsafe` code that a human must audit. |
| Cold JIT Latency | — | First-launch compilation overhead (`cutile-rs` Tile IR -> `tileiras.exe` -> CUBIN: `167–334 ms`) vs steady-state cached launch (`16–586 us`). |

## Worked example (small numbers)

Take `M = 1`, `H = 4`, `eps = 1e-6`, `x = [1.0, -2.0, 3.0, -2.0]`, `weight = [1.0, 0.5, 2.0, 1.5]`:
- `sum_sq = 1 + 4 + 9 + 4 = 18.0`, `mean_sq = 4.5`, `inv_rms = 1 / sqrt(4.5 + 1e-6) = 0.47140447`.
- `y = [0.471404, -0.471404, 2.828427, -1.414213]`.

For Qwen2.5-0.5B (`H = 896`, `eps = 1e-6`):
- **`CUDA C++` & `cuda-oxide` (SIMT)**: Launch `grid = (M, 1, 1)`, `block = (256, 1, 1)` (`8` warps). Each thread accumulates `3–4` strided columns (`896 / 256 = 3.5`), runs `warp_reduce_sum` (5 `shfl.sync` instructions), writes 8 warp sums to shared memory (`lane == 0`), syncs, sums `0..8`, computes `inv_rms`, and writes normalized outputs.
- **`cutile-rs` (Tile IR)**: Tile widths must be powers of two. Because `896 = 7 * 128`, `rms_norm<896, 128>` partitions each row into `7` tiles of `128` elements, accumulates `sq_acc` across `0..7`, calls `reduce_sum(sq_acc, 1)`, broadcasts `inv_rms`, and stores `7` normalized tiles (`H = 1024` uses 1 tile of `1024`; `H = 4096` uses 4 tiles of `1024`).

## Architecture and data flow

```mermaid
flowchart TD
  Inputs["Identical Deterministic FP32 Inputs (9 shapes, eps=1e-6, 10 warmup + 50 CUDA-event iters)"]
  Inputs --> CPP["CUDA C++ (crates/ferrum-cuda/examples/p09_cpp_baseline.rs)<br/>nvcc sm_120 CUBIN, unsafe FFI"]
  Inputs --> OX["cuda-oxide v0.5.0 (experiments/cuda-rust/oxide-exp)<br/>rustc 1.99.1 -> Pliron -> LLVM 23 PTX 8.7"]
  Inputs --> CT["cutile-rs 0.6.0-dev (experiments/cuda-rust/cutile-exp)<br/>Rust 1.101.0 -> Tile IR -> tileiras 13.5 CUBIN"]
  CPP --> CPU["FP64-accumulated CPU FP32 Oracle (max_abs_err <= 1e-5)"]
  OX --> CPU
  CT --> CPU
  CPU --> JSON["benchmarks/results/p09_cuda_rust_bench.json"]
```

## Implementation steps and code walkthrough

1. **CUDA C++ Baseline** ([p09_cpp_baseline.rs](../../crates/ferrum-cuda/examples/p09_cpp_baseline.rs), `#![forbid(unsafe_code)]`):
   - Benchmarks FERRUM's existing `ferrum_vector_add_f32` ([elementwise.cu](../../kernels/cuda/elementwise.cu#L9-L20)) and `ferrum_rms_norm_f32` ([reductions.cu](../../kernels/cuda/reductions.cu#L138-L167)) via `GpuTimer` CUDA events across 9 shapes (`vector_add N = 1M, 16M`; `rms_norm M = 1, 8, 64, 512 x H = 896`, `512 x 1024`, `512 x 4096`, `4096 x 4096`).
2. **`cuda-oxide` SIMT Port** ([oxide-exp/src/main.rs](../../experiments/cuda-rust/oxide-exp/src/main.rs)):
   - `kernels::vecadd` uses `DisjointSlice<f32>` + `#[launch_contract]` (`0` unsafe in kernel, `0` unsafe at launch).
   - `kernels::rms_norm_f32` ports FERRUM's exact 2-phase block reduction using `static mut WARP_SUMS: SharedArray<f32, 8>`, `warp::lane_id()`, `warp::reduce_sum_f32()`, and two `thread::sync_threads()` barriers (preventing WAR hazards on back-to-back launches).
   - **Important safety observation**: Without Lean 4 `#[verify(...)]`, Rust's `E0133` rule **forces** explicit `unsafe` blocks around `WARP_SUMS[tid / 32]` and `WARP_SUMS[w]` (and `unsafe` at the raw `LaunchConfig` launch site because `out: &mut [f32]` is 2-D row-major rather than 1-D `DisjointSlice`). P09-T03 removes those `unsafe` blocks with Lean 4 proofs!
   - Inspecting `ferrum_oxide_exp.ptx` (`8,207` bytes): emits `5` `shfl.sync` instructions, `2` `bar.sync` instructions, and `6` runtime `trap;` bounds-check blocks (2 in `vecadd`, 4 in `rms_norm_f32`).
3. **`cutile-rs` Tile IR Port** ([cutile-exp/src/main.rs](../../experiments/cuda-rust/cutile-exp/src/main.rs)):
   - `ferrum_cutile_kernels::vector_add<const B: i32>` and `ferrum_cutile_kernels::rms_norm<const N: i32, const BLOCK_SIZE: i32>`.
   - Zero `unsafe` blocks anywhere in host or device code. Uses `Context::new_event_with_flags(Some(0))` (`CU_EVENT_DEFAULT`) and `ev_start.elapsed_ms(&ev_stop)` for identical GPU event timing.

## Measured 3-Way Comparison (RTX 5070 Laptop GPU, `sm_120`, CUDA `13.5`)

Raw data: [p09_cuda_rust_bench.json](../../benchmarks/results/p09_cuda_rust_bench.json) (`10` warmup + `50` CUDA-event-timed iterations per shape, exact same deterministic FP32 inputs, `eps = 1e-6`).

| Kernel & Shape | Traffic | Max Err (C++ / Oxide / cuTile) | **CUDA C++** Med (`GB/s`) | **`cuda-oxide`** Med (`GB/s`) | **`cutile-rs`** Med (`GB/s`) | Oxide / C++ | cuTile / C++ |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `vector_add N=1M` (L2) | `12.58 MB` | `0.0 / 0.0 / 0.0` | `18.14 us` (`693.5`) | `19.36 us` (`649.9`) | `20.67 us` (`608.7`) | `1.07x` | `1.14x` |
| `vector_add N=16M` (**DRAM**) | `201.3 MB` | `0.0 / 0.0 / 0.0` | `577.41 us` (`348.7`) | **`576.74 us` (`349.1`)** | **`585.63 us` (`343.8`)** | **`1.00x`** | **`1.01x`** |
| `rms_norm 1x896` (Qwen `B=1`) | `10.75 KB` | `2.4e-7 / 4.8e-7 / 4.8e-7` | `12.96 us` (`0.83`) | `9.95 us` (`1.08`) | `16.99 us` (`0.63`) | `0.77x` | `1.31x` |
| `rms_norm 8x896` (Qwen `B=8`) | `60.93 KB` | `4.8e-7 / 4.8e-7 / 4.8e-7` | `9.86 us` (`6.18`) | `9.34 us` (`6.52`) | `16.42 us` (`3.71`) | `0.95x` | `1.67x` |
| `rms_norm 64x896` (Chunk 64) | `462.3 KB` | `4.8e-7 / 7.2e-7 / 4.8e-7` | `10.85 us` (`42.6`) | `9.70 us` (`47.7`) | `17.98 us` (`25.7`) | `0.89x` | `1.66x` |
| `rms_norm 512x896` (7 tiles) | `3.67 MB` | `4.8e-7 / 7.2e-7 / 4.8e-7` | `14.69 us` (`250.1`) | **`14.98 us` (`245.3`)** | `58.27 us` (`63.0`) | **`1.02x`** | `3.97x` |
| `rms_norm 512x1024` (1 tile) | `4.20 MB` | `4.8e-7 / 7.2e-7 / 4.8e-7` | `15.20 us` (`276.2`) | **`15.30 us` (`274.5`)** | `42.05 us` (`99.8`) | **`1.01x`** | `2.77x` |
| `rms_norm 512x4096` (L2) | `16.79 MB` | `4.8e-7 / 7.2e-7 / 4.8e-7` | `35.33 us` (`475.4`) | **`35.84 us` (`468.6`)** | `68.03 us` (`246.8`) | **`1.01x`** | `1.93x` |
| `rms_norm 4096x4096` (**DRAM**) | `134.2 MB` | `4.8e-7 / 7.2e-7 / 4.8e-7` | `393.95 us` (`340.7`) | **`393.44 us` (`341.2`)** | **`543.39 us` (`247.0`)** | **`1.00x`** | `1.38x` |

### Code Complexity, Cold Latency, and Safety Boundary Matrix

| Dimension | **CUDA C++ (`ferrum-cuda`)** | **`cuda-oxide v0.5.0` (SIMT)** | **`cutile-rs 0.6.0-dev` (Tile IR)** |
| :--- | :--- | :--- | :--- |
| Kernel LOC (`vecadd` / `rmsnorm`) | `15` / `69` (`.cu`) + `~100` FFI glue | `16` / `45` (single-source Rust) | `10` / `34` (declarative tiles) |
| `unsafe` in kernel code | Entire `.cu` file is untrusted C++ | `0` (`vecadd`), `2` (`SharedArray` without `#[verify]`) | **`0`** |
| `unsafe` at host launch site | Every `cuLaunchKernel` FFI call | `0` (`vecadd` w/ contract), `1` (`rmsnorm` raw config) | **`0`** |
| Bounds checks in device code | None (silent OOB corruption if bug) | Checked by default (`6` PTX `trap;` blocks; elidable via Lean 4) | Enforced by tile partitions + Tile IR |
| Cold first-launch latency | `5.35 ms` (CUBIN load) / `0.02–2.4 ms` | `40.8 ms` (PTX JIT by driver) / `0.02–0.4 ms` | **`166–334 ms`** (`tileiras` JIT per specialization; `0.06–0.6 ms` on cache hit) |
| Toolchain maturity | Stable (`nvcc` + Rust `1.101.0`) | **Alpha** (pinned Rust `1.99.1`, `rustc-dev`, LLVM 23, `libffi`) | **Alpha** (stable Rust `1.101.0`, `libclang`, CUDA 13.2+ `tileiras`) |
| `compute-sanitizer` (`memcheck` + `racecheck`) | `0` errors / `0` leaks / `0` hazards (P02–P08) | **`0` errors / `0` leaks / `0` hazards** | **`0` errors / `0` leaks / `0` hazards** |

## Why this design? Alternatives and trade-offs

1. **Key positive finding (`cuda-oxide`)**: Pure Rust SIMT (`cuda-oxide`) matches `nvcc` CUDA C++ within **0.1%–2%** across every bandwidth-bound shape (`349.1 vs 348.7 GB/s` DRAM `vector_add`; `341.2 vs 340.7 GB/s` DRAM `4096x4096` `rms_norm`), even **before** eliding its 6 runtime bounds checks—because both lower to the exact same `sm_120` warp-shuffle + coalesced global load/store instructions.
2. **Honest negative finding (`cutile-rs` on multi-tile `RMSNorm`)**: While `cutile-rs` achieves **`98.6%` of CUDA C++ DRAM speed** (`343.8 GB/s`) on `vector_add` with **zero `unsafe`**, its straightforward 2-pass Tile IR `rms_norm` is **`1.38x–3.97x` slower** than SIMT (`247.0 GB/s` vs `340.7 GB/s` at `4096x4096`; `58.3 us` vs `14.7 us` at Qwen2.5 `512x896` across 7 tiles of 128), AND incurs `167–334 ms` cold JIT compilation per distinct specialization (`M=1,8,64` even re-JITed when `M` changed the runtime shape!). For latency-sensitive LLM decode (`B = 1..8`), AOT SIMT remains superior; `cutile-rs` shines on large dense tile ops (GEMM, FlashAttention, elementwise) where zero-`unsafe` portability outweighs cold JIT cost.
3. **Why not optimize `cutile-rs` `rms_norm` into a single-pass register-cached kernel for `H=1024`?** Keeping the exact same 2-pass algorithm across all 3 backends measures the compiler abstraction cost honestly instead of changing the algorithm for only one backend.

## Safety, complexity and memory costs

- Time complexity: `O(M * H)` FLOPs and `(2 * M * H + H) * 4` bytes ideal DRAM traffic for all three backends (`rms_norm_f32`).
- Space complexity: `O(1)` device scratch (`32` bytes `SharedArray<f32, 8>` in `cuda-oxide`, `128` bytes `__shared__ float smem[32]` in CUDA C++, compiler-managed in `cutile-rs`).
- All 4 P09-T02 `compute-sanitizer` runs (`memcheck --leak-check full` + `racecheck` on both `ferrum-oxide-exp.exe --smoke` and `ferrum-cutile-exp.exe --smoke`) reported **`0 bytes leaked`, `0 errors`, `0 hazards`**.

## Commands and actual test results

```powershell
# 1. CUDA C++ baseline
cargo run --release --locked -p ferrum-cuda --features cuda --example p09_cpp_baseline -- --output benchmarks/results/p09_cpp_baseline.json

# 2. cutile-rs 9-shape benchmark
. .\experiments\cuda-rust\scripts\env.ps1
Push-Location experiments\cuda-rust\cutile-exp
cargo run --release -- --output ..\..\..\benchmarks\results\p09_cutile_bench.json
Pop-Location

# 3. cuda-oxide 9-shape benchmark
Push-Location experiments\cuda-rust\oxide-exp
cargo oxide run --arch sm_120 -- --output ..\..\..\benchmarks\results\p09_oxide_bench.json
Pop-Location

# 4. compute-sanitizer memcheck & racecheck on both Rust GPU binaries
$cs = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\compute-sanitizer\compute-sanitizer.exe"
& $cs --tool memcheck --leak-check full experiments\cuda-rust\oxide-exp\target\release\ferrum-oxide-exp.exe --smoke
& $cs --tool racecheck experiments\cuda-rust\oxide-exp\target\release\ferrum-oxide-exp.exe --smoke
& $cs --tool memcheck --leak-check full experiments\cuda-rust\cutile-exp\target\release\ferrum-cutile-exp.exe --smoke
& $cs --tool racecheck experiments\cuda-rust\cutile-exp\target\release\ferrum-cutile-exp.exe --smoke
```
All 4 sanitizer passes exited `0` with `0 bytes leaked`, `0 errors`, and `0 hazards displayed (0 errors, 0 warnings)`.

## Failures and debugging notes

1. **`cutile-rs` move semantics on `ToHostVec::to_host_vec(self)`**: Calling `z.unpartition().to_host_vec()` consumes the `Tensor<f32>`, preventing reuse for timed iterations. Fix: run warmup + 50 CUDA-event iterations first, then call `unpartition().to_host_vec()` once at the end to verify accuracy against the CPU FP64 oracle.
2. **`cuda-oxide` `E0133` on `static mut WARP_SUMS: SharedArray<f32, 8>`**: Without `#[verify(...)]`, Rust rejects unsafely indexing `static mut` shared memory. Fix: wrap the two `WARP_SUMS` accesses in documented `unsafe` blocks for unverified P09-T02, highlighting the exact safety boundary that P09-T03's Lean 4 verification removes.
3. **`LaunchConfig` construction in `cuda-core`**: `LaunchConfig` is a plain struct `{ grid_dim, block_dim, shared_mem_bytes }` with `LaunchConfig::for_num_elems(n)` rather than `LaunchConfig::new(...)`.

## Interview questions and answers

1. **Q: Why did `vector_add` (`N = 1M`) report `693 GB/s` on a GPU whose datasheet GDDR7 bandwidth is `384 GB/s`?**
   A: `12.58 MB` fits completely inside the RTX 5070's `32 MiB` L2 cache, so steady-state iterations read/write L2 instead of DRAM. Increasing to `N = 16M` (`201.3 MB > 2x L2`) drops achieved bandwidth to the true GDDR7 DRAM ceiling (`348.7–349.1 GB/s`, `91%` of theoretical).
2. **Q: Why did `cuda-oxide` match CUDA C++ (`341.2 vs 340.7 GB/s`) even with 6 extra PTX `trap;` bounds checks?**
   A: `RMSNorm` at `4096x4096` is heavily memory-bandwidth-bound. The GPU hides the few extra ALU compare/branch instructions behind DRAM load latency.
3. **Q: Why was `cutile-rs` `3.97x` slower on `512x896` `RMSNorm` (`58.3 us` vs `14.7 us`) yet within `1.4%` on `vector_add`?**
   A: `H = 896` is not a power of two (`7 * 128`), forcing a 7-tile loop with 2 passes and tile-level reductions/broadcasts, whereas `cuda-oxide` and CUDA C++ fuse a single strided warp-shuffle reduction directly in registers with minimal overhead.
4. **Q: Why did `rms_norm_f32` in `cuda-oxide` need a second `thread::sync_threads()` after reading `WARP_SUMS`?**
   A: If the block runs back-to-back reductions or a loop iteration reuses `WARP_SUMS`, fast warps could overwrite `WARP_SUMS[w]` while slower warps are still reading Phase 1 (a WAR shared-memory hazard caught by `compute-sanitizer --tool racecheck`).
5. **Q: How does `cutile-rs`'s cold JIT latency (`~167–334 ms`) affect LLM serving design?**
   A: A `300 ms` JIT stall on a new sequence length or batch bucket violates TTFT/TPOT SLOs if triggered on live requests. Production use of Tile IR requires pre-warming fixed shape buckets at startup—just like FERRUM's P07-T03 CUDA Graph buckets.

## Hands-on exercise

1. In `experiments/cuda-rust/cutile-exp/src/main.rs`, add a specialized single-tile `rms_norm_single_tile<const N: i32>` for `H = 1024` that loads `tx = x_part.load([row, 0])` **once** and reuses `tx` for both `tx * tx` and `tx * inv_rms_bcast * tw` without a second global load. Re-run `512x1024` and measure how much latency drops compared to `42.05 us`.
2. In `experiments/cuda-rust/oxide-exp/src/main.rs`, inspect `ferrum_oxide_exp.ptx` and trace how `warp::reduce_sum_f32` compiles down to the 5 `shfl.sync.bfly.b32` instructions.

## Sources and next step

- Raw data: [benchmarks/results/p09_cuda_rust_bench.json](../../benchmarks/results/p09_cuda_rust_bench.json) (`p09_cpp_baseline.json`, `p09_oxide_bench.json`, `p09_cutile_bench.json`).
- Next step: [P09-T03](P09-T03-lean-verification-and-cute-rs-preview.md) — Test compile-time Lean 4 formal kernel verification (`#[verify(...)]`, bounds-check elision, and compile-fail bug catching) and audit `cute-rs-preview` on Windows.
