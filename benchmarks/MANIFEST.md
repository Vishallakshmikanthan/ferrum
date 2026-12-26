# FERRUM Benchmark Manifest

This manifest tracks verified hardware baselines, benchmark protocols, and recorded raw benchmark artifacts under `benchmarks/results/` and `tests/fixtures/`.

**Current Status (Phase P03)**: Baseline hardware environment, P02 sanitizer/timing sanity check, and P03 real `Qwen/Qwen2.5-0.5B-Instruct` single-request latency/throughput/VRAM baselines recorded on RTX 5070 (`sm_120`). Full 30-iteration steady-state operator microbenchmarks, concurrency sweeps, and Nsight profiling arrive in P04–P07.

## Baseline Machine Profile (P00–P03)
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
| Pinned Model (P03) | `Qwen/Qwen2.5-0.5B-Instruct`, rev `7ae557604adf67be50417f59c2c2f167def9a775` (Apache-2.0, `494,032,768` params, `988,097,824` B `model.safetensors`, SHA-256 `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`) |
| Differential Oracle | `transformers 5.27.1`, PyTorch `2.12.0.dev20260408+cu128`, Python `3.13.14` |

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
| Planned | P04–P07 | Multi-iteration steady-state concurrency sweeps, PagedAttention VRAM utilization, Nsight profiling | `Qwen2.5-0.5B-Instruct` | BF16 / FP16 | TBD | Not yet implemented |

Raw P03 verification summary preserved in [tests/fixtures/p03_qwen2_verification_summary.json](../tests/fixtures/p03_qwen2_verification_summary.json).

## Mandatory Protocol Reminders (from `IMPLEMENTATION.md` Section 7)
- Always record exact git commit, `configs/environment-manifest.json` snapshot, power/thermal state, model revision, prompt token IDs, and seed.
- Synchronize GPU timings with CUDA events for kernels and wall clock for end-to-end serving.
- Separate cold load, warmup, and steady-state iterations (at least 30 measured iterations for microbenchmarks where practical). Note: P03 measurements above are single-run cold-start verification runs, not 30-iteration steady-state benchmarks.
- Preserve raw JSON/CSV results and report negative results and regressions honestly.
