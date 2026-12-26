# FERRUM Project Status

Last updated: 2026-12-26  
Current phase: **P02 — CUDA execution layer** (STOPPED AT P02 GATE FOR OWNER REVIEW)

## Verified Baseline Environment
Recorded live in [configs/environment-manifest.json](../configs/environment-manifest.json):
- **OS**: Windows 11 Build 26300 (`x86_64-pc-windows-msvc`)
- **CPU / RAM**: Intel Core Ultra 7 255HX (20 physical / 20 logical cores), 31.43 GiB RAM
- **Rust**: `rustc 1.101.0`, `cargo 1.101.0`, `rustfmt 1.12.0-stable`, `clippy 0.1.101` (pinned in [rust-toolchain.toml](../rust-toolchain.toml))
- **Host C++ / Build**: MSVC `cl.exe 19.51.36248` (Visual Studio Build Tools 2026), Windows SDK `10.0.26100.0`, CMake `4.5.2`
- **GPU**: `NVIDIA GeForce RTX 5070 Laptop GPU` — Compute Capability `12.0` (`sm_120`), `8123.44 MiB` (`7.93 GiB`) usable CUDA VRAM, `36` SMs, warp size `32`, `32 MiB` L2 cache, WDDM driver model
- **NVIDIA Driver / CUDA**: Driver `616.56` (CUDA Driver API `13.4` / `13040`), CUDA Toolkit `13.5.79` (`nvcc` compiling native `sm_120` CUBINs + `cublas64_13.dll`)
- **Sanitizer / Oracle**: `compute-sanitizer 2026.4.0.0`, PyTorch `2.12.0.dev20260408+cu128` (Python `3.13.14`)

## Phase Gate Summary

| Phase | Gate Status | Summary |
| :--- | :--- | :--- |
| **P00** — Environment & Reproducibility | **PASSED** (owner approved) | Hardware probe, Cargo workspace, `ferrum doctor --json`, live RTX 5070 Driver API manifest, CPU CI. |
| **P01** — Tensor & Rust Fundamentals | **PASSED** (owner approved) | Checked shapes/strides/overflow, RAII `CpuBuffer`/`Arc<Storage>`, 8 CPU reference ops, 200-case live PyTorch differential tests, object-safe `Backend` trait + `CpuBackend`. |
| **P02** — CUDA Execution Layer | **PASSED** (awaiting owner review) | Primary context, streams/events, RAII device & pinned buffers, event-safe memory pool, 7 custom `sm_120` CUBIN kernels, dynamic `cuBLAS` 2-D/batched GEMM, dual timing, **0 memcheck errors/leaks & 0 racecheck hazards**. |

## P02 Gate Checklist

| Requirement | Status | Evidence |
| :--- | :--- | :--- |
| RAII primary context, streams, events, H2D/D2H, and `vector_add` kernel (`sm_120` dynamic CUBIN build) | **PASS** | `p02_t01_vector_add_handles_empty_non_multiple_and_large_lengths` (n = 0..16,387 vs CPU ref at `1e-6`) |
| Parallel reduction, stable softmax, and RMSNorm CUDA kernels (non-multiples, zero/invalid inputs, extreme `±1000` logits) | **PASS** | `p02_t02_reduce_sum_softmax_and_rmsnorm_match_cpu_and_extreme_logits` (including Qwen2.5 `hidden = 896`) |
| RoPE, fused `silu_mul`, residual add, and dynamic `cuBLAS` 2-D + strided-batched row-major GEMM | **PASS** | `p02_t03_rope_silu_mul_and_cublas_gemm_match_cpu_and_pytorch_fixtures` (all 21/21 P02 PyTorch fixtures + Qwen2.5 `theta = 1e6` RoPE) |
| Pinned host buffers, event-safe memory pool with hard budget cap, and CUDA event + wall-clock timing | **PASS** | `p02_t04_pinned_async_dma_event_safe_pool_and_dual_timing` (`device=0.0645 ms`, `wall=0.0966 ms`, cache hit reuse + budget OOM rejection) |
| NVIDIA `compute-sanitizer` (`memcheck --leak-check full` & `racecheck`) on live RTX 5070 | **PASS** | **0 bytes leaked, 0 memory errors, 0 shared-memory hazards** |
| CPU build stays 100% `unsafe`-free and `nvcc`-free (`cargo test --workspace --locked`) | **PASS** | 41 CPU tests passed; 44 CUDA tests passed; CPU & CUDA Clippy `-D warnings` exited `0` |
| Owner review and explanation in own words before P03 | **PENDING** | Awaiting owner review at P02 gate |

## Resolved & Open Engineering Notes
- **Resolved in P02**: `nvcc 13.5` PTX ISA 9.5 vs Driver `13.4` (`CUDA_ERROR_UNSUPPORTED_PTX_VERSION = 222`) was resolved cleanly by compiling native SASS `.cubin` (`-arch=sm_120 -cubin`, dynamically detected via `nvidia-smi` / `FERRUM_CUDA_ARCH`), and `cublas64_13.dll` loaded cleanly from `CUDA_PATH\bin\x64\`.
- **Open for P03**: GPU causal/GQA attention kernel (or cuBLAS-composed attention) plus FP16/BF16 GPU paths will be added alongside Safetensors weight loading and Qwen2.5-0.5B-Instruct forward pass in Phase P03.

## Next Approved Milestone
After owner review of P02: **P03 — Real transformer inference** (load pinned Safetensors weights & tokenizer for `Qwen2.5-0.5B-Instruct`, implement full decoder-only forward pass on CPU FP32 reference and GPU, contiguous KV cache prefill + decode, sampling, and exact layer/logit comparison against HuggingFace Transformers).
