# FERRUM Benchmark Manifest

This manifest tracks verified hardware baselines, benchmark protocols, and recorded raw benchmark artifacts under `benchmarks/results/`.

**Current Status (Phase P00)**: Baseline hardware environment recorded. **No operator microbenchmarks or end-to-end inference benchmarks have been run yet.** No synthetic or placeholder performance numbers are reported here.

## Baseline Machine Profile (P00)
Source of truth: [configs/environment-manifest.json](../configs/environment-manifest.json) (schema v1, probed 2026-12-26).

| Field | Measured Value |
| :--- | :--- |
| Host OS | Windows 11 Build 26300 (`x86_64`) |
| CPU | Intel Core Ultra 7 255HX (20 cores / 20 threads) |
| Host RAM | 31.43 GiB (`33,752,997,888` bytes) |
| GPU | NVIDIA GeForce RTX 5070 Laptop GPU (`sm_120`, CC 12.0, 36 SMs, 32 MiB L2) |
| Usable CUDA VRAM | 7.93 GiB (`8,518,041,600` bytes / `8123.44 MiB`) |
| Driver / CUDA API | NVIDIA Driver `616.56` (WDDM), CUDA Driver API `13.4` (`13040`) |
| CUDA Toolkit | `nvcc` release `13.5`, `V13.5.79` (minor skew warning recorded) |
| Rust Toolchain | `rustc 1.101.0`, `cargo 1.101.0`, LLVM `23.1.8` |

## Recorded Benchmark Runs

| ID | Phase | Workload | Model / Shape | Precision | Raw Result File | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| — | P00 | Environment probe only | N/A | N/A | [configs/environment-manifest.json](../configs/environment-manifest.json) | Baseline recorded |
| Planned | P02 | CUDA microbenchmarks (vector add, softmax, RMSNorm, cuBLAS GEMM) | TBD in P02 | FP32 / FP16 | TBD | Not yet implemented |
| Planned | P03–P07 | End-to-end LLM inference (TTFT, TPOT, throughput, VRAM) | `Qwen2.5-0.5B-Instruct` (pinned revision) | FP32 / FP16 | TBD | Not yet implemented |

## Mandatory Protocol Reminders (from `IMPLEMENTATION.md` Section 7)
- Always record exact git commit, `configs/environment-manifest.json` snapshot, power/thermal state, model revision, prompt token IDs, and seed.
- Synchronize GPU timings with CUDA events for kernels and wall clock for end-to-end serving.
- Separate cold load, warmup, and steady-state iterations (at least 30 measured iterations for microbenchmarks where practical).
- Preserve raw JSON/CSV results and report negative results and regressions honestly.
