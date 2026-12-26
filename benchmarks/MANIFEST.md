# FERRUM Benchmark Manifest

This manifest tracks verified hardware baselines, benchmark protocols, and recorded raw benchmark artifacts under `benchmarks/results/` and `tests/fixtures/`.

**Current Status (Phase P06)**: Baseline hardware environment, P02/P03/P05/P06 `compute-sanitizer` runs, P03 single-request engine baselines, P04 HTTP/SSE serial baselines, P05 RTX 5070 PagedAttention VRAM/kernel/prefix/PCIe-DMA measurements, and **P06 fixed-trace scheduling comparisons (`Sequential` vs `StaticBatch` vs `Continuous + Chunked Prefill`) plus live `ferrum serve` HTTP/SSE concurrency scaling (`C = 1, 2, 4, 8`)** are recorded. Nsight Compute kernel profiling, split-K FlashDecoding, and CUDA Graphs arrive in P07.

## Baseline Machine Profile (P00–P06)
Source of truth: [configs/environment-manifest.json](../configs/environment-manifest.json) (schema v1, probed 2026-12-26).

| Field | Measured Value |
| :--- | :--- |
| Host OS | Windows 11 Build 26300 (`x86_64`) |
| CPU | Intel Core Ultra 7 255HX (20 cores / 20 threads) |
| Host RAM | 31.43 GiB (`33,752,997,888` bytes) |
| GPU | NVIDIA GeForce RTX 5070 Laptop GPU (`sm_120`, CC 12.0, 36 SMs, 32 MiB L2) |
| Usable CUDA VRAM | 7.93 GiB (`8,518,041,600` bytes / `8123.44 MiB`) |
| Driver / CUDA API | NVIDIA Driver `616.56` (WDDM), CUDA Driver API `13.4` (`13040`) |
| CUDA Toolkit | `nvcc` release `13.5`, `V13.5.79` (native `sm_120` CUBIN + `cublas64_13.dll`) |
| Rust Toolchain | `rustc 1.101.0`, `cargo 1.101.0`, LLVM `23.1.8` |
| Pinned Model (P03–P06) | `Qwen/Qwen2.5-0.5B-Instruct`, rev `7ae557604adf67be50417f59c2c2f167def9a775` (Apache-2.0, `494,032,768` params, `988,097,824` B `model.safetensors`, SHA-256 `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`) |
| Python Oracles / Client | `transformers 5.27.1`, PyTorch `2.12.0.dev20260408+cu128`, `openai 3.76.1`, Python `3.13.14` |

## Recorded Timing & Verification Measurements

| ID | Phase | Workload | Shape / Config | Precision | Measured Result | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| P00-base | P00 | Environment probe | N/A | N/A | [configs/environment-manifest.json](../configs/environment-manifest.json) | Verified |
| P02-sanity | P02 | Pinned H2D + `vector_add` + Pinned D2H (single sanity run) | `N = 8,192` (`32 KiB`/buf) | FP32 | `device = 0.0645 ms`, `wall = 0.0966 ms` (`+0.0321 ms` WDDM/sync) | Verified |
| P02-san | P02 | `compute-sanitizer` (`memcheck` & `racecheck`) on P02 kernels + pool | Full `gpu_ops` (`sm_120`) | FP32 | `0 bytes leaked`, `0 errors`, `0 hazards` | Verified |
| P03-san | P03 | `compute-sanitizer` (`memcheck --leak-check full` & `racecheck`) on P03 kernels (`transformer.cu`, multi-tile `270>256` attention, `cublasGemmEx`) + end-to-end `CudaQwen2Engine` | `gpu_ops` + `qwen2_inference` (`sm_120`) | FP32 / FP16 / BF16 | `0 bytes leaked`, `0 errors`, `0 hazards` (all 4 runs) | Verified |
| P03-cpu | P03 | `Qwen2.5-0.5B-Instruct` greedy (`short_capital`, 5 prompt -> 12 gen, single cold run) | `max_seq = 512`, KV `12.0 MiB` | CPU FP32 | `TTFT = 981.07 ms`, `TPOT = 242.25 ms`, **`4.13 tok/s`** (`logits_max = 1.03e-4` vs HF FP32) | Verified |
| P03-gpu-f32 | P03 | `Qwen2.5-0.5B-Instruct` greedy (`medium_cuda`, 30 prompt -> 16 gen, single cold run) | Weights `1,884.6 MiB`, KV `12.0 MiB` | CUDA FP32 | `TTFT = 108.44 ms`, `TPOT = 11.63 ms`, **`85.96 tok/s`** (`logits_max = 3.86e-5` vs HF FP32) | Verified |
| P03-gpu-f16 | P03 | `Qwen2.5-0.5B-Instruct` greedy (`medium_cuda`, 30 prompt -> 16 gen, single cold run) | Weights `942.3 MiB`, KV `6.0 MiB` | CUDA FP16 (FP32 accum) | `TTFT = 112.09 ms`, `TPOT = 10.89 ms`, **`91.80 tok/s`** (`logits_max = 5.03e-2` vs HF FP32) | Verified |
| P03-gpu-bf16 | P03 | `Qwen2.5-0.5B-Instruct` greedy (`chat` 40 prompt -> 35 gen EOS, single cold run) | Weights `942.3 MiB`, KV `6.0 MiB` | CUDA BF16 (FP32 accum) | `TTFT = 146.31 ms`, `TPOT = 8.95 ms`, **`111.78 tok/s`** (`logits_cos = 0.9999243` vs HF FP32) | Verified |
| P03-gpu-bf16-s | P03 | `Qwen2.5-0.5B-Instruct` seeded sampling (`T=0.7, k=20, p=0.8, seed=42`, 35 prompt -> 32 gen) | Weights `942.3 MiB`, KV `6.0 MiB` | CUDA BF16 (FP32 accum) | `TTFT = 142.03 ms`, `TPOT = 11.90 ms`, **`84.06 tok/s`** (`+2.95 ms/tok` CPU full-vocab sort) | Verified |
| P04-run-bf16 | P04 | Offline `ferrum run --stream` (`Qwen2.5-0.5B-Instruct`, 40 prompt -> 35 gen EOS, release build) | Weights `942.3 MiB`, KV `6.0 MiB` | CUDA BF16 (FP32 accum) | `TTFT = 152.9 ms` (cold CUDA first-run), `TPOT = 7.22 ms`, **`138.5 tok/s`** | Verified |
| P04-serve-c1 | P04 | Live `ferrum serve` + `ferrum bench` SSE (`concurrency = 1`, `4` reqs, `max_tokens = 32`, contiguous KV) | `127.0.0.1:18081`, serial worker | CUDA BF16 (FP32 accum) | `4/4` OK (`0.0%` err), `TTFT p50 = 10.9 ms`, `TPOT p50 = 7.93 ms`, `E2E p50 = 254.0 ms`, **`131.7 out/s`** | Verified |
| P04-serve-c2 | P04 | Live `ferrum serve` + `ferrum bench` SSE (`concurrency = 2`, `4` reqs, `max_tokens = 32`, contiguous KV) | `127.0.0.1:18081`, serial worker | CUDA BF16 (FP32 accum) | `4/4` OK (`0.0%` err), `TTFT p50 = 285.5 ms` (serial FIFO wait), `TPOT p50 = 8.59 ms`, **`115.9 out/s`** | Verified |
| P05-san | P05 | `compute-sanitizer` (`memcheck --leak-check full` & `racecheck`) on `paged_attention.cu` + end-to-end paged CUDA Qwen2 (`gpu_ops p05` & `qwen2_inference paged`) | `sm_120`, 4 sanitizer passes | FP32 / FP16 / BF16 | **`0 bytes leaked`**, **`0 errors`**, **`0 hazards`** (all 4 runs) | Verified |
| P05-mem | P05 | Exact KV utilization & capacity vs contiguous baseline (`Qwen2.5-0.5B-Instruct`, `B=16`, `max_seq=2048`) | `4 / 16 / 64` seqs; `512 MiB` budget (`2,730` blocks) | BF16 (`12 KiB/tok`) | Util: `6.9%–19.0%` contig -> **`92.9%–98.1%`** paged (**`5.17x–13.47x`** savings; **`13.04x–16.00x`** w/ prefix); `512 MiB` cap: `21` -> **`170`** paged (`8.10x`) / **`340`** prefix (`16.19x`) | Verified |
| P05-attn-kern | P05 | Decode GQA attention microbenchmark (permuted paged vs contiguous, `10` warmup + `30` CUDA-event iters) | `H_q=14, H_kv=2, D=64, B=16`, `T=64..2048` | CUDA BF16 (FP32 accum) | **`max_abs_diff = 0.0`** at all lengths; `T=256`: `0.057 ms` vs `0.022 ms` p50 (`1.78x` mean); `T=1024`: `0.200 ms` vs `0.058 ms` (`3.80x` mean); `T=2048`: `0.405 ms` vs `0.112 ms` (`3.25x` mean, `2.40 GB/s`) — honest P07 target | Verified |
| P05-prefix-e2e | P05 | Real `Qwen2.5-0.5B-Instruct` cold vs warm prefix-cached generation (`10` steady-state runs each, greedy `32` tok) | `186` prompt tok (`160` reused = `86.0%`), `256` blocks (`48 MiB`) | CUDA BF16 (FP32 accum) | `100%` greedy parity vs contiguous; `0` cross-tenant hits; `0` leaks; Prefill `24.37 ms -> 17.11 ms` (**`1.42x`**); TTFT `24.76 ms -> 17.50 ms` (**`1.41x`**) | Verified |
| P05-dma-vs-rec | P05 | Pinned host RAM (`PinnedHostBuffer`) PCIe D2H/H2D DMA (`30` CUDA-event iters) vs real GPU prefill recompute (`10` runs) | `1..32` blocks (`16..512` tok, `192 KiB..6.0 MiB`) | CUDA BF16 | Coalesced DMA sustains **`26.5 GB/s`** (`0.238 ms` H2D @ `512` tok vs `77.53 ms` GPU recompute = **`326x`** faster); CPU offload deferred in ADR 0006 until P06/larger models | Verified |
| P05-serve-smoke | P05 | Live P05 `ferrum serve` (paged KV + prefix cache) + `scripts/smoke_test.ps1` (`openai 3.76.1` + `ferrum bench`) | `127.0.0.1:18082`, `C=1,2`, `max_tokens=24` | CUDA BF16 (FP32 accum) | All OpenAI SDK checks pass; `TTFT p50 = 19.7 ms` (`C=1`), `TPOT p50 = 13.85 ms` (`72.7 out/s`, serial worker) | Verified |
| P06-san | P06 | `compute-sanitizer` (`memcheck --leak-check full` & `racecheck`) on ragged paged CUDA kernels + batched `CudaQwen2Engine` + `ContinuousScheduler` (`gpu_ops p06`, `qwen2_inference ragged`, `ferrum_scheduler`) | `sm_120`, 6 sanitizer passes | FP32 / FP16 / BF16 | **`0 bytes leaked`**, **`0 errors`**, **`0 hazards`** (all 6 runs) | Verified |
| P06-trace-bf16 | P06 | Fixed 16-request heterogeneous trace (`1,080` prompt / `286` output tok, staggered `0..220 ms`, `16` tenants, SLO `<=500ms TTFT / <=40ms TPOT`) on `Qwen2.5-0.5B-Instruct` | `B=16`, `512` blocks (`96 MiB`), `max_active=8`, `budget=256`, `chunk=64` | CUDA BF16 (FP32 accum) | **Sequential**: `111.8 out/s`, `TTFT p95=2,127.7 ms`, `TPOT p50=8.51 ms`, `25%` SLO (`1.56 good req/s`); **StaticBatch**: `249.1 out/s`, `TTFT p95=607.3 ms`, `TPOT p50=11.42 ms`, `75%` SLO (`10.45 good req/s`); **Continuous**: **`433.4 out/s`** (**`3.88x`** vs Seq / **`1.74x`** vs Static), **`TTFT p95=149.7 ms`** (**`14.21x`** lower vs Seq), `TPOT p50=13.48 ms`, **`100%` SLO (`24.24 good req/s` = `15.50x`!)**, `0` leaks | Verified |
| P06-trace-f32 | P06 | Controlled FP32 parity run on identical 16-request `Qwen2.5-0.5B-Instruct` trace (`Sequential` vs `StaticBatch` vs `Continuous`) | `B=16`, `512` blocks (`192 MiB`), `max_active=8`, `chunk=64` | CUDA FP32 | **`16/16` (`100%`) exact greedy token parity across all 3 modes** (`Continuous 273.5 out/s` = `3.35x` vs Seq `81.6 out/s`, `TTFT p95 473.5 ms` vs `3,030.2 ms`, `93.75%` SLO, `0` leaks); isolates `15/16` BF16 continuous diff to BF16 cuBLAS batch non-associativity | Verified |
| P06-serve-sweep | P06 | Live continuous-batching `ferrum serve` + `ferrum bench` SSE sweep (`C=1,2,4,8`, `8` reqs/level, `max_tokens=32`) + official Python `openai 3.76.1` SDK smoke test | `127.0.0.1:18083`, `max_active=8`, `budget=256`, `chunk=64`, `512` blocks | CUDA BF16 (FP32 accum) | `0.0%` err across all levels: `C=1`: **`111.1 out/s`** (`TTFT p50=9.5ms`, `TPOT p50=8.70ms`); `C=2`: **`219.2 out/s`** (`TTFT p50=18.0ms` = **`15.9x`** lower than P04!); `C=4`: **`380.5 out/s`** (`TPOT p50=10.18ms`); `C=8`: **`637.3 out/s`** (**`5.74x`** scaling, `TTFT p95=27.4ms`, `TPOT p50=12.12ms`); post-drain `kv_blocks_allocated=0`, `active_requests=0` | Verified |
| Planned | P07 | Nsight Compute profiling, split-K FlashDecoding, reusable device metadata buffers, kernel fusion, decode CUDA Graphs | `Qwen2.5-0.5B-Instruct` | BF16 / FP16 | TBD | Not yet implemented |

Raw verification & benchmark artifacts preserved in:
- [tests/fixtures/p03_qwen2_verification_summary.json](../tests/fixtures/p03_qwen2_verification_summary.json)
- [benchmarks/results/p04_bench_sanity.json](results/p04_bench_sanity.json)
- [benchmarks/results/p05_paged_kv_bench.json](results/p05_paged_kv_bench.json)
- [benchmarks/results/p06_scheduling_bench.json](results/p06_scheduling_bench.json)
- [benchmarks/results/p06_serve_concurrency.json](results/p06_serve_concurrency.json)

> **Honest Regression & Bottleneck Notes (P05–P06 -> P07)**:
> 1. **Resolved in P06**: Serial FIFO head-of-line queueing (`TTFT p50 = 285.5 ms` at `C = 2` in P04; `346.2 ms` in P05) is eliminated — `C = 2` `TTFT p50` dropped to **`18.0 ms`** and `C = 8` scales to **`637.3 out/s`**. Reusing `GpuScratch` in `forward_paged_batch` also recovered single-stream `TPOT p50` from `13.85 ms` (P05) down to **`8.70 ms`** (P06).
> 2. **Honest P06 batching TPOT trade-off & P07 optimization targets**: Under `C = 8` batching, per-stream `TPOT p50` rises from `8.70 ms` to `12.12 ms` (`13.48 ms` on mixed prefill+decode traces), and ragged paged attention still uploads compact host metadata (`seq_ids`, `positions`, `block_tables`) per step and runs without split-K FlashDecoding or CUDA Graphs. P07 Nsight Compute profiling will target persistent device metadata buffers, split-K FlashDecoding, fused kernels, and decode CUDA Graphs.

## Mandatory Protocol Reminders (from `IMPLEMENTATION.md` Section 7)
- Always record exact git commit, `configs/environment-manifest.json` snapshot, power/thermal state, model revision, prompt token IDs, and seed.
- Synchronize GPU timings with CUDA events for kernels and wall clock for end-to-end serving.
- Separate cold load, warmup, and steady-state iterations (`30` measured iterations for P05 kernel and PCIe DMA microbenchmarks; `10` steady-state runs for real-model E2E prefill/TTFT comparisons; warmup pass before fixed-trace P06 modes).
- Preserve raw JSON/CSV results and report negative results, sample-size `p99` limits, and regressions honestly.
