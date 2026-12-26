# FERRUM Benchmark Manifest

This manifest tracks verified hardware baselines, benchmark protocols, and recorded raw benchmark artifacts under `benchmarks/results/`.

**Current Status (Phase P02)**: Baseline hardware environment and initial P02-T04 dual timing sanity measurement recorded. Full 30-iteration steady-state operator microbenchmarks and end-to-end LLM inference benchmarks arrive in P03–P07.

## Baseline Machine Profile (P00–P02)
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

## Recorded Timing & Verification Measurements

| ID | Phase | Workload | Shape / Config | Precision | Measured Result | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| P00-base | P00 | Environment probe | N/A | N/A | [configs/environment-manifest.json](../configs/environment-manifest.json) | Verified |
| P02-sanity | P02 | Pinned H2D + `vector_add` + Pinned D2H (single cold/warm integration check, not 30-iter bench) | `N = 8,192` (`32 KiB` per buffer) | FP32 | `device = 0.0645 ms`, `wall = 0.0966 ms` (`+0.0321 ms` WDDM/sync overhead) | Verified (sanity timing) |
| P02-san | P02 | `compute-sanitizer` (`memcheck --leak-check full` & `racecheck`) on all 7 kernels + `cuBLAS` + pool | Full `gpu_ops` suite (`sm_120`) | FP32 | `0 bytes leaked`, `0 errors`, `0 hazards` | Verified |
| Planned | P03–P07 | End-to-end LLM inference (TTFT, TPOT, throughput, VRAM) & Nsight profiling | `Qwen2.5-0.5B-Instruct` (pinned revision) | FP32 / FP16 | TBD | Not yet implemented |

## Mandatory Protocol Reminders (from `IMPLEMENTATION.md` Section 7)
- Always record exact git commit, `configs/environment-manifest.json` snapshot, power/thermal state, model revision, prompt token IDs, and seed.
- Synchronize GPU timings with CUDA events for kernels and wall clock for end-to-end serving.
- Separate cold load, warmup, and steady-state iterations (at least 30 measured iterations for microbenchmarks where practical).
- Preserve raw JSON/CSV results and report negative results and regressions honestly.
