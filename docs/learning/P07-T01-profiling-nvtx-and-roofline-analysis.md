# P07-T01: Nsight Systems/Compute Profiling, NVTX3 Instrumentation, and Roofline Analysis
Status: verified

## What problem does this solve?

Optimizing GPU code without hardware profiling is guesswork. At the end of Phase P06, `Qwen/Qwen2.5-0.5B-Instruct` (`BF16`) on our RTX 5070 Laptop GPU (`sm_120`, `36` SMs, `32 MiB` L2, `128`-bit GDDR7) runs at:
- `TPOT p50 = 8.70 ms` (`111.1 out/s`) at live concurrency `C = 1`,
- `TPOT p50 = 12.12 ms` (`637.3 out/s`) at live concurrency `C = 8`,
- `9.79 ms/step` (`101.3 GB/s`) for standalone steady-state `B = 1` decode at `ctx = 128`,
- `0.749 ms/layer` (`1.40 GB/s`) for single-sequence ragged paged GQA attention at `T = 2,048`.

Before writing a single fused kernel or CUDA Graph, we must answer three concrete questions from real measurements:
1. What is the **actual sustained DRAM bandwidth** of this RTX 5070 Laptop GPU above its `32 MiB` L2 cache?
2. Which kernels dominate **GPU execution time**, and which operators are **memory-bandwidth bound**, **compute bound**, or **launch-overhead bound** on the Roofline model?
3. How much time is lost to **host-side CUDA Driver API overhead** (`cuLaunchKernel`, `cuMemAlloc_v2`, `cuStreamSynchronize`, `cuMemFree_v2`) per decode iteration on Windows WDDM?

Solving this matters to AI infrastructure because real inference engineering is hypothesis-driven: our Nsight Systems (`nsys`) trace exposed a surprise bottleneck (`ferrum_rope_bf16` consuming **`12.5%`** of GPU time due to FP64 `pow`/`cos`/`sin` on a `1/64`-rate consumer GPU!) alongside **`40.4%`** in uncoalesced ragged paged attention and **`~3.5 ms/step`** in pure host kernel-launch overhead across `~508` launches per decode token.

## Prerequisites and glossary

Read [P02-T04](P02-T04-pinned-memory-pool-events-timing-and-sanitizer.md), [P05-T03](P05-T03-paged-attention-kernel-and-engine-integration.md), [P06-T01](P06-T01-iteration-level-continuous-batching-and-budgets.md), and [GLOSSARY.md](GLOSSARY.md) first.

| Term | Acronym | Plain definition |
| :--- | :--- | :--- |
| Arithmetic Intensity | AI | Ratio of floating-point operations to minimum memory traffic (`FLOPs / Byte`); determines whether a kernel hits the DRAM bandwidth ceiling or compute ceiling first. |
| Roofline Model | — | Upper bound on attainable compute throughput: $\text{Attainable FLOP/s} = \min(\text{Peak Compute},\; \text{Peak BW} \times \text{AI})$. |
| Ridge Point | $\text{AI}^*$ | Critical arithmetic intensity $\text{AI}^* = \text{Peak Compute} / \text{Peak BW}$ separating memory-bound ($\text{AI} < \text{AI}^*$) and compute-bound ($\text{AI} \ge \text{AI}^*$) regimes. |
| Empirical DRAM Bandwidth | — | Measured streaming VRAM throughput using a buffer strictly larger than L2 (`64 MiB` read + `64 MiB` write = `128 MiB` > `32 MiB` L2), revealing real controller/ECC efficiency below the theoretical GDDR bus ceiling. |
| NVIDIA Tools Extension | NVTX3 | Header-only C/C++ instrumentation library (`<nvtx3/nvToolsExt.h>`) that attaches named timeline ranges to `nsys` via `NVTX_INJECTION64_PATH` and executes a single cached null check when unprofiled. |
| Nsight Systems | `nsys` | System timeline profiler capturing CUDA Driver API latency, GPU kernel durations, memory copies, and NVTX3 ranges (`nsys profile --trace=cuda,nvtx`). |
| Nsight Compute | `ncu` | Hardware performance counter profiler for individual CUDA kernels (requires GPU performance-counter access permissions; returns `ERR_NVGPUCTRPERM` in non-elevated Windows sessions). |
| Launch Overhead Bound | — | Regime where small GPU kernels execute in `1–2 us` while Windows WDDM `cuLaunchKernel` CPU dispatch takes `~3.7–5.4 us`, making launch overhead larger than GPU compute. |

## Worked example (small numbers)

Consider our RTX 5070 Laptop GPU (`sm_120`, `36` SMs, `32 MiB` L2, `12,001 MHz` memory clock, `128`-bit GDDR7 bus):

1. **Theoretical peak DRAM bandwidth** (assuming standard `2x` DDR/GDDR transfer rate):
   $$\text{BW}_{\text{theoretical}} = \frac{2 \times 12.001 \times 10^9\text{ Hz} \times (128 / 8)\text{ B}}{10^9} = \mathbf{384.032\text{ GB/s}}$$
2. **Measured empirical DRAM bandwidth** (`ferrum_mem_copy_f32` vectorized `float4` copy over `64 MiB` src + `64 MiB` dst = `134,217,728 B`, `p50 = 0.4224 ms` across `30` CUDA-event iterations):
   $$\text{BW}_{\text{empirical}} = \frac{134{,}217{,}728\text{ B}}{0.000422432\text{ s} \times 10^9} = \mathbf{317.73\text{ GB/s}} \quad (82.7\%\text{ of theoretical peak})$$
3. **Stated Roofline ridge point** (assuming `40.0 TFLOPS` dense BF16 FP32-accum Tensor Core sustained under laptop TDP):
   $$\text{AI}^* = \frac{40.0 \times 10^{12}\text{ FLOP/s}}{317.73 \times 10^9\text{ B/s}} = \mathbf{125.9\text{ FLOP/byte}}$$
4. **Workload Roofline placement for `Qwen2.5-0.5B-Instruct` (`BF16`, `494M` params $\approx 988\text{ MB}$)**:
   - **Decode `B = 1` (`ctx = 128`)**: `0.999 GFLOP` / `990.9 MB` -> $\text{AI} = \mathbf{1.01\text{ FLOP/B}} \ll 125.9$ -> strictly **Memory-Bound**. Physical streaming lower bound is $990.9\text{ MB} / 317.73\text{ GB/s} = \mathbf{3.12\text{ ms}}$. Measured baseline is **`9.79 ms`** (`101.3 GB/s`, `31.9%` of empirical BW) -> **`6.67 ms` of optimization headroom!**
   - **Decode `B = 8` (`ctx = 128`)**: `7.99 GFLOP` / `1,011.8 MB` -> $\text{AI} = \mathbf{7.90\text{ FLOP/B}} \ll 125.9$ -> still **Memory-Bound** (`8x` more work for only `+2.1%` more bytes!).
   - **Prefill `B = 1, T = 128`**: `91.88 GFLOP` / `1,129.0 MB` -> $\text{AI} = \mathbf{81.38\text{ FLOP/B}}$ -> approaching the Tensor Core ridge (`4.83 TFLOPS` achieved).

## Architecture and data flow

```mermaid
flowchart TD
  subgraph Instrumentation["P07-T01 Profiling & Roofline Infrastructure"]
    SHIM["crates/ferrum-cuda/csrc/nvtx_shim.c<br/>(&lt;nvtx3/nvToolsExt.h&gt;, compiled via nvcc -x c /MD)"]
    NVTX["ferrum-cuda::nvtx<br/>(Safe RAII NvtxRange &amp; nvtx_mark; ZST no-op on CPU)"]
    ROOF["ferrum-cuda::roofline<br/>(GpuHardwareSpec, RooflineSample, BottleneckRegime)"]
    COPY["kernels/cuda/elementwise.cu<br/>(ferrum_mem_copy_f32 float4 empirical BW probe)"]
  end

  subgraph Workload["Baseline Profiling Target"]
    ENG["CudaQwen2Engine::forward_paged_batch<br/>(NVTX ranges: metadata_upload, embedding, decoder_layers, lm_head, logits_d2h)"]
    BIN["crates/ferrum-engine/examples/p07_profile.rs<br/>(Empirical BW + B=1/B=8 decode + T=128 prefill + paged attn sweep)"]
  end

  subgraph Profilers["External Hardware Profilers"]
    NSYS["Nsight Systems 2026.5.2 (LIVE PASS)<br/>nsys profile --trace=cuda,nvtx -> nvtx_sum, cuda_api_sum, cuda_gpu_kern_sum"]
    NCU["Nsight Compute 2026.4.1 (BLOCKED: ERR_NVGPUCTRPERM)<br/>Requires elevated Windows perf-counter permission"]
  end

  SHIM --> NVTX --> ENG --> BIN
  COPY --> BIN
  ROOF --> BIN
  BIN --> NSYS
  BIN -.-> NCU
```

## Implementation steps and code walkthrough

1. **Header-Only NVTX3 C Shim & Safe RAII Rust Wrapper**:
   - [`crates/ferrum-cuda/csrc/nvtx_shim.c`](../../crates/ferrum-cuda/csrc/nvtx_shim.c) (`lines 1–20`): wraps `<nvtx3/nvToolsExt.h>` (`nvtxRangePushA`, `nvtxRangePop`, `nvtxMarkA`) in 3 plain C functions.
   - [`crates/ferrum-cuda/build.rs`](../../crates/ferrum-cuda/build.rs) (`try_build_nvtx_shim`, `lines 118–194`): compiles `nvtx_shim.c` with `nvcc -x c -c -Xcompiler /MD` (matching Rust's dynamic `MSVCRT` CRT so there are zero `LNK4098` linker warnings and zero `cudart` dependencies), archives `ferrum_nvtx.lib` (`libferrum_nvtx.a` on Unix), and emits `cargo:rustc-cfg=ferrum_nvtx`. Falls back silently to a no-op if NVTX3 headers are absent.
   - [`crates/ferrum-cuda/src/nvtx.rs`](../../crates/ferrum-cuda/src/nvtx.rs) (`NvtxRange`, `nvtx_mark`, `is_nvtx_enabled`, `lines 1–85`): RAII guard pushing on construction and popping on `Drop` so early `?` returns never corrupt NVTX nesting stacks. Compiles with `#![forbid(unsafe_code)]` in CPU builds.

2. **Live Hardware Spec & Roofline Analyzer**:
   - [`crates/ferrum-cuda/src/context.rs`](../../crates/ferrum-cuda/src/context.rs) (`CudaContext::hardware_spec`, `lines 198–218`): queries `MultiprocessorCount`, `L2CacheSizeBytes`, `ClockRateKhz`, `MemoryClockRateKhz`, and `GlobalMemoryBusWidthBits` live from the CUDA Driver API (never hardcoded).
   - [`crates/ferrum-cuda/src/roofline.rs`](../../crates/ferrum-cuda/src/roofline.rs) (`GpuHardwareSpec`, `BottleneckRegime`, `RooflineSample::compute`, `linear_flops_and_bytes`, `lines 1–189`): zero-`unsafe` checked Roofline model classifying workloads as `LaunchOverheadBound`, `MemoryBound`, or `ComputeBound`.

3. **Vectorized `float4` Empirical VRAM Bandwidth Probe**:
   - [`kernels/cuda/elementwise.cu`](../../kernels/cuda/elementwise.cu) (`ferrum_mem_copy_f32`, `lines 53–74`): grid-stride loop copying `float4` (`16` bytes/thread = `512` bytes/warp) with scalar tail, launched via [`CudaKernels::mem_copy_f32`](../../crates/ferrum-cuda/src/kernels.rs) (`lines 321–363`).

4. **Engine NVTX Ranges & Profiling Driver**:
   - [`crates/ferrum-engine/src/forward_cuda.rs`](../../crates/ferrum-engine/src/forward_cuda.rs) (`forward_paged_batch`, `lines 681–1153`): annotated with zero-`unsafe` `NvtxRange::new(...)` spans covering `forward_paged_batch`, `metadata_upload`, `embedding`, `decoder_layers`, `lm_head`, and `logits_d2h`.
   - [`crates/ferrum-engine/examples/p07_profile.rs`](../../crates/ferrum-engine/examples/p07_profile.rs): drives `64 MiB` copy bandwidth (`30` iters), `Qwen2.5-0.5B-Instruct` `BF16` steady-state `B = 1` decode, `B = 8` decode, `T = 128` prefill, and isolated ragged paged GQA attention (`T = 64..2048`), saving [`benchmarks/results/p07_baseline_profile.json`](../../benchmarks/results/p07_baseline_profile.json).

## Why this design? Alternatives and trade-offs

- **Official CUDA Toolkit `<nvtx3/nvToolsExt.h>` shim vs third-party Rust `nvtx` crate**: Avoids unmaintained crates, guarantees ABI parity with Nsight Systems `2026.5.2`, and keeps CPU builds dependency-free and `#![forbid(unsafe_code)]`.
- **Empirical DRAM copy ceiling (`317.73 GB/s`) alongside theoretical GDDR7 ceiling (`384.03 GB/s`)**: Honest utilization reporting — real DRAM controllers lose ~15–20% to refresh, ECC/protocol framing, and WDDM scheduling, so `317.73 GB/s` is the true achievable ceiling.
- **Explicit `ncu` `BLOCKED` recording**: Rather than elevating privileges or fabricating counter metrics, we record `ERR_NVGPUCTRPERM` verbatim and extract full per-kernel/per-API nanosecond timing directly from live `nsys` + CUDA events.

## Safety, complexity and memory costs

- **Unsafe boundary**: Only `3` single-op `unsafe` FFI calls inside [`crates/ferrum-cuda/src/nvtx.rs`](../../crates/ferrum-cuda/src/nvtx.rs) (`#[cfg(all(feature = "cuda", ferrum_nvtx))]`), plus `1` validated `launch_kernel` in `mem_copy_f32` (relying on `cuMemAlloc`'s guaranteed $\ge 256$-byte alignment for `float4`). `ferrum-engine` remains strictly `#![forbid(unsafe_code)]`.
- **Profiling overhead**: Zero-overhead when unprofiled (one null pointer check per NVTX push/pop); `p07_profile` temporarily allocates `128 MiB` VRAM for the `64 MiB` streaming copy test and drops it before model runs.

## Commands and actual test results

Environment: Windows 11 Build 26300, RTX 5070 Laptop GPU (`sm_120`, `36` SMs, `32 MiB` L2, Driver `616.56`), `rustc 1.101.0`, `nvcc 13.5.79`, Nsight Systems `2026.5.2`, Nsight Compute `2026.4.1`, pinned `Qwen/Qwen2.5-0.5B-Instruct` (`rev 7ae55760...`, `BF16`).

```powershell
# 1. CPU & CUDA unit tests (NVTX3 + Roofline formulas)
cargo test -p ferrum-cuda --locked
# -> 6 passed; 0 failed
cargo test -p ferrum-cuda --features cuda --lib --locked
# -> 6 passed; 0 failed

# 2. Standalone unprofiled P07-T01 baseline profile (30 steady-state iters)
cargo build --release --locked -p ferrum-engine --features cuda --example p07_profile
.\target\release\examples\p07_profile.exe --model models/qwen2.5-0.5b-instruct --dtype bf16 --iters 30 --output benchmarks/results/p07_baseline_profile.json

# 3. Live Nsight Systems (nsys) CUDA + NVTX3 timeline trace
& "C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.5.2\target-windows-x64\nsys.exe" profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --force-overwrite=true -o scratch\p07_t01_baseline .\target\release\examples\p07_profile.exe --model models/qwen2.5-0.5b-instruct --dtype bf16 --iters 10
& "C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.5.2\target-windows-x64\nsys.exe" stats --report nvtx_sum,cuda_api_sum,cuda_gpu_kern_sum,cuda_gpu_mem_time_sum scratch\p07_t01_baseline.nsys-rep

# 4. Nsight Compute (ncu) hardware counter permission check
& "C:\Program Files\NVIDIA Corporation\Nsight Compute 2026.4.1\target\windows-desktop-win7-x64\ncu.exe" --launch-count 1 --kernel-name ferrum_paged_gqa_attention_ragged_bf16 .\target\release\examples\p07_profile.exe --model models/qwen2.5-0.5b-instruct --dtype bf16 --iters 1
# -> ==ERROR== ERR_NVGPUCTRPERM (exit 1) — marked BLOCKED in non-admin Windows session
```

### Measured Baseline Roofline Summary (`benchmarks/results/p07_baseline_profile.json`, unprofiled)

| Workload (`BF16`) | FLOPs | Bytes | AI (FLOP/B) | Median Latency | Achieved BW | % Empirical BW (`317.7 GB/s`) | Achieved TFLOPS | Regime |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `empirical_dram_copy_64mib` | — | `134.2 MB` | — | `0.422 ms` | **`317.73 GB/s`** | `100.0%` (`82.7%` peak) | — | Ceiling |
| `qwen2_decode_b1_ctx128_e2e` | `0.999 G` | `990.9 MB` | `1.01` | **`9.786 ms`** | `101.26 GB/s` | `31.9%` | `0.102` | Memory-bound + launch overhead |
| `qwen2_decode_b8_ctx128_e2e` | `7.992 G` | `1,011.8 MB` | `7.90` | **`12.713 ms`** | `79.59 GB/s` | `25.1%` | `0.629` | Memory-bound + attn/launch |
| `qwen2_prefill_b1_t128_e2e` | `91.88 G` | `1,129.0 MB` | `81.38` | **`19.018 ms`** | `59.37 GB/s` | `18.7%` | `4.831` | Memory/compute transition |
| `paged_attn_baseline_b1_t64` | `0.229 M` | `36.4 KB` | `6.31` | `0.034 ms` dev / `0.062 ms` wall | `1.06 GB/s` | `0.34%` | `0.007` | Uncoalesced + low SM occ |
| `paged_attn_baseline_b1_t256` | `0.918 M` | `134.7 KB` | `6.81` | `0.100 ms` dev | `1.35 GB/s` | `0.42%` | `0.009` | Uncoalesced + low SM occ |
| `paged_attn_baseline_b1_t1024` | `3.670 M` | `527.9 KB` | `6.95` | `0.378 ms` dev | `1.39 GB/s` | `0.44%` | `0.010` | Uncoalesced + low SM occ |
| `paged_attn_baseline_b1_t2048` | `7.340 M` | `1,052.2 KB` | `6.98` | **`0.749 ms`** dev | **`1.40 GB/s`** | **`0.44%`** | `0.010` | Uncoalesced + low SM occ |
| `paged_attn_baseline_b8_t256` | `7.340 M` | `1,077.2 KB` | `6.81` | `0.138 ms` dev | `7.80 GB/s` | `2.46%` | `0.053` | Uncoalesced K/V inner loop |
| `paged_attn_baseline_b8_t1024` | `29.36 M` | `4,223.0 KB` | `6.95` | `0.505 ms` dev | `8.36 GB/s` | `2.63%` | `0.058` | Uncoalesced K/V inner loop |

### Four Concrete Bottlenecks Diagnosed by Live Nsight Systems (`nsys`)

| Rank | Bottleneck (Exact `nsys` Evidence) | Root Cause | Targeted P07 Fix |
| :--- | :--- | :--- | :--- |
| **1** | **`ferrum_paged_gqa_attention_ragged_bf16` = `40.4%`** of total GPU kernel time (`283.3 ms`, `1.40 GB/s` at `B=1, T=2048`) | Adjacent threads step across `k_pos` with stride-`128 B` uncoalesced loads over `head_dim=64`, and `Grid=(1,14)` leaves `22 / 36` SMs (`61%`) idle. | **P07-T02**: Warp-cooperative coalesced KV loads + Split-K FlashDecoding (`paged_attention.cu`). |
| **2** | **`ferrum_rope_bf16` = `12.5%`** of total GPU kernel time (`87.5 ms`, `13.6 us` med, `563 us` max!) | Computes `pow(double)` + `cos(double)` + `sin(double)` in **FP64** (`1/64` rate on consumer GeForce) redundantly for every head & pair! | **P07-T02**: Fast FP32 `expf`/`sincosf` fused directly into Q/K bias + transpose + RoPE + paged KV write. |
| **3** | **Host dispatch & launch overhead (`:ferrum::decoder_layers` = `3.49 ms` CPU med; `25,270` `cuLaunchKernel` @ `3.7–5.4 us` each)** | `~508` separate kernels per decode step; tiny ops (`add_bias 1.34 us`, `transpose 1.25 us`, `add_inplace 1.06 us`, `silu_mul 1.38 us`) spend `2.7–3.5x` more time in CPU launch than GPU execution! | **P07-T02** (fusion cuts ~216 launches/step) + **P07-T03** (CUDA Graphs collapse entire decode pass into `1` `cuGraphLaunch`!). |
| **4** | **Per-step metadata alloc/sync (`:ferrum::metadata_upload` = `106 us` med; `871` `cuMemAlloc_v2` / `cuMemFree_v2`, `788` `cuStreamSynchronize`)** | `forward_paged_batch` calls `DeviceBuffer::from_host_slice` `7` times per step (each calling `cuMemAlloc` + `cuMemcpyHtoDAsync` + `cuStreamSynchronize` + `cuMemFree`). | **P07-T03**: Persistent fixed-address metadata buffers + pinned async staging (`0` allocs & `0` mid-step syncs). |

## Failures and debugging notes

1. **Linker warning `LNK4098: defaultlib 'LIBCMT' conflicts with use of other libs`**: Occurred on the initial compile of `nvtx_shim.c` because `nvcc` defaults to MSVC static CRT (`/MT`) whereas `rustc` links dynamic CRT (`/MD`). Fixed by passing `-Xcompiler /MD` on Windows in `crates/ferrum-cuda/build.rs`, achieving `0` warnings.
2. **Nsight Compute (`ncu`) `ERR_NVGPUCTRPERM`**: Confirmed live on Windows 11 in non-elevated mode (`exit 1`). Documented honestly as **BLOCKED** for hardware perf counters; all timing/bottleneck evidence comes directly from verified `nsys` (`exit 0`) and synchronized CUDA events.

## Interview questions and answers

1. **Why is single-batch (`B = 1`) LLM decode memory-bandwidth bound while `T = 128` prefill moves toward compute-bound?**
2. **Why did we measure empirical VRAM copy bandwidth (`317.73 GB/s`) with a `64 MiB` buffer instead of a `4 MiB` buffer?**
3. **Why did `ferrum_rope_bf16` unexpectedly consume `12.5%` of total GPU kernel time on RTX 5070?**
4. **How do you tell from a timeline profiler (`nsys`) that a kernel is launch-overhead bound rather than memory-bound?**
5. **Why does NVTX3 add near-zero overhead when no profiler is attached, and why wrap `nvtxRangePushA`/`Pop` in a Rust RAII struct?**

### Answers
1. At `B = 1`, each weight matrix `W[N, K]` is streamed once from DRAM (`2*N*K` bytes in BF16) to do only `2*N*K` FLOPs, giving $\text{AI} \approx 1.0\text{ FLOP/byte} \ll \text{AI}^* \approx 126$. At `T = 128`, the exact same weights are reused across `128` tokens, raising $\text{AI}$ to `~81–110 FLOP/byte`.
2. Our RTX 5070 Laptop GPU has a **`32 MiB` L2 cache**. A `4 MiB` copy fits entirely in on-chip L2 SRAM and would report artificially high L2 bandwidth instead of off-chip GDDR7 DRAM bandwidth; `64 MiB` read + `64 MiB` write (`128 MiB` = `4x` L2) forces true DRAM traffic.
3. Consumer GeForce GPUs (`sm_120`) provide FP64 ALU throughput at `1/64`th of FP32 throughput. Calling `pow(double)` + `cos(double)` + `sin(double)` inside every thread turns a tiny elementwise op into an FP64 transcendental bottleneck.
4. Compare kernel duration in `cuda_gpu_kern_sum` (`1.0–1.4 us` for `add_inplace`/`add_bias`/`transpose`) against `cuLaunchKernel` CPU duration in `cuda_api_sum` (`3.7–5.4 us` per launch). When CPU launch time exceeds GPU execution time, the GPU sits starved between kernels.
5. NVTX3 stores an internal function pointer initialized once from `NVTX_INJECTION64_PATH`; when unset, calls branch around a null pointer. Wrapping push/pop in `NvtxRange` guarantees `Drop` always pops the range even on early `?` error returns, preventing corrupted nested profiler timelines.

## Hands-on exercise

1. Reproduce the baseline profile JSON without the agent:
   ```powershell
   cargo run --release --locked -p ferrum-engine --features cuda --example p07_profile -- --model models/qwen2.5-0.5b-instruct --dtype bf16 --iters 30 --output benchmarks/results/p07_baseline_profile.json
   ```
2. Capture a timeline in Nsight Systems and inspect `nvtx_sum` and `cuda_gpu_kern_sum`, or open the generated `.nsys-rep` file in the Nsight Systems GUI to visually inspect the idle gaps between `cuLaunchKernel` calls.
3. *(Optional, requires Administrator / NVIDIA Control Panel -> Developer -> Manage GPU Performance Counters -> Allow access to all users)*: Re-run the `ncu` command above on `ferrum_paged_gqa_attention_ragged_bf16` and inspect `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum` vs requests to see the exact 32-sector uncoalesced penalty before P07-T02!

## Sources and next step

- Roofline model: Williams, Waterman & Patterson (2009), *Roofline: An Insightful Visual Performance Model for Multicore Architectures*.
- NVIDIA Nsight Systems & NVTX3 documentation: `CUDA\v13.5\include\nvtx3\nvToolsExt.h`.
- Raw baseline artifact: [`benchmarks/results/p07_baseline_profile.json`](../../benchmarks/results/p07_baseline_profile.json).
- **Next step**: [P07-T02](P07-T02-kernel-fusion-splitk-attention-tiled-gemm-and-cublaslt.md) — eliminate every GPU bottleneck we just proved with Nsight Systems: fused residual+RMSNorm, fused Q/K/V bias+transpose+fast-RoPE+paged-KV-write, warp-cooperative Split-K FlashDecoding paged attention, custom tiled shared-memory GEMM, and `cuBLASLt` with persistent autotuning cache!
