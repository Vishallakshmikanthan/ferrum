# FERRUM Benchmark Manifest

This manifest tracks verified hardware baselines, benchmark protocols, and recorded raw benchmark artifacts under `benchmarks/results/` and `tests/fixtures/`.

**Current Status (Phase P05)**: Baseline hardware environment, P02/P03/P05 `compute-sanitizer` runs, P03 single-request engine baselines, P04 HTTP/SSE concurrency baselines, and P05 RTX 5070 PagedAttention VRAM utilization, 30-iteration CUDA-event paged vs contiguous decode kernel latency, real `Qwen2.5-0.5B-Instruct` cold vs warm prefix-cached TTFT, and 30-iteration pinned PCIe DMA vs GPU prefill recompute measurements are recorded. Continuous batching concurrency scaling and Nsight kernel profiling arrive in P06–P07.

## Baseline Machine Profile (P00–P05)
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
| Pinned Model (P03–P05) | `Qwen/Qwen2.5-0.5B-Instruct`, rev `7ae557604adf67be50417f59c2c2f167def9a775` (Apache-2.0, `494,032,768` params, `988,097,824` B `model.safetensors`, SHA-256 `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`) |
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
| P05-serve-smoke | P05 | Live P05 `ferrum serve` (paged KV + prefix cache) + `scripts/smoke_test.ps1` (`openai 3.76.1` + `ferrum bench`) | `127.0.0.1:18082`, `C=1,2`, `max_tokens=24` | CUDA BF16 (FP32 accum) | All OpenAI SDK checks pass; `TTFT p50 = 19.7 ms` (`C=1`), `TPOT p50 = 13.85 ms` (`72.7 out/s` — `+5.9 ms` eager per-step `block_table_gpu` alloc/sync + paged attn vs P04 `7.93 ms`, queued for P07) | Verified |
| Planned | P06–P07 | Continuous batching concurrency scaling (`C=1..16`), Nsight Compute profiling, split-K FlashDecoding, CUDA Graphs | `Qwen2.5-0.5B-Instruct` | BF16 / FP16 | TBD | Not yet implemented |

Raw verification & benchmark artifacts preserved in:
- [tests/fixtures/p03_qwen2_verification_summary.json](../tests/fixtures/p03_qwen2_verification_summary.json)
- [benchmarks/results/p04_bench_sanity.json](results/p04_bench_sanity.json)
- [benchmarks/results/p05_paged_kv_bench.json](results/p05_paged_kv_bench.json)

> **Honest Regression & Bottleneck Notes (P04–P05 -> P06–P07)**:
> 1. **Serial FIFO head-of-line queueing (P04/P05 -> P06)**: Because `ferrum-server` runs one serial worker thread until P06, raising concurrency from `1` to `2` raises `TTFT p50` by one full request duration (`10.9 ms -> 285.5 ms` in P04; `19.7 ms -> 346.2 ms` in P05 smoke).
> 2. **Eager paged decode latency overhead (P05 -> P07)**: Moving `ferrum serve` from contiguous KV (`7.93 ms` TPOT in P04) to eager paged KV (`13.26–13.85 ms` TPOT in P05) adds `~5–6 ms/token` on Windows WDDM due to per-step `block_table_gpu` `cuMemAlloc`/`stream.synchronize()`/`cuMemFree` plus the `Grid=(1, 14)` non-coalesced paged attention kernel (`0.405 ms` vs `0.112 ms` at `T=2048`). Reusing pre-allocated device buffers, implementing split-K FlashDecoding, and capturing decode CUDA Graphs in P07 directly target this measured regression.

## Mandatory Protocol Reminders (from `IMPLEMENTATION.md` Section 7)
- Always record exact git commit, `configs/environment-manifest.json` snapshot, power/thermal state, model revision, prompt token IDs, and seed.
- Synchronize GPU timings with CUDA events for kernels and wall clock for end-to-end serving.
- Separate cold load, warmup, and steady-state iterations (`30` measured iterations for P05 kernel and PCIe DMA microbenchmarks; `10` steady-state runs for real-model E2E prefill/TTFT comparisons).
- Preserve raw JSON/CSV results and report negative results and regressions honestly.
