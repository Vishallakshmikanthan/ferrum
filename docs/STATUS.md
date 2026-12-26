# FERRUM Project Status

Last updated: 2026-12-26  
Current phase: **P05 — Paged KV cache and prefix reuse** (STOPPED AT P05 GATE FOR OWNER REVIEW)

## Verified Baseline Environment
Recorded live in [configs/environment-manifest.json](../configs/environment-manifest.json):
- **OS**: Windows 11 Build 26300 (`x86_64-pc-windows-msvc`)
- **CPU / RAM**: Intel Core Ultra 7 255HX (20 physical / 20 logical cores), 31.43 GiB RAM
- **Rust**: `rustc 1.101.0`, `cargo 1.101.0`, `rustfmt 1.12.0-stable`, `clippy 0.1.101` (pinned in [rust-toolchain.toml](../rust-toolchain.toml))
- **Host C++ / Build**: MSVC `cl.exe 19.51.36248` (Visual Studio Build Tools 2026), Windows SDK `10.0.26100.0`, CMake `4.5.2`
- **GPU**: `NVIDIA GeForce RTX 5070 Laptop GPU` — Compute Capability `12.0` (`sm_120`), `8123.44 MiB` (`7.93 GiB`) usable CUDA VRAM, `36` SMs, warp size `32`, `32 MiB` L2 cache, WDDM driver model
- **NVIDIA Driver / CUDA**: Driver `616.56` (CUDA Driver API `13.4` / `13040`), CUDA Toolkit `13.5.79` (`nvcc` compiling native `sm_120` CUBINs + `cublas64_13.dll`)
- **Sanitizer / Oracles / SDK**: `compute-sanitizer 2026.4.0.0`, PyTorch `2.12.0.dev20260408+cu128`, HuggingFace `transformers 5.27.1`, official `openai 3.76.1` SDK (Python `3.13.14`)
- **Container Runtime**: Docker CLI `29.6.1` installed, daemon offline (`npipe:////./pipe/dockerDesktopLinuxEngine` unavailable) — GPU container build remains **BLOCKED**
- **Pinned Model (local gitignored `models/`)**: `Qwen/Qwen2.5-0.5B-Instruct`, rev `7ae557604adf67be50417f59c2c2f167def9a775`, **Apache-2.0**, `988,097,824` B `model.safetensors` (`494,032,768` params, `290` BF16 tensors, SHA-256 `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`)

## Phase Gate Summary

| Phase | Gate Status | Summary |
| :--- | :--- | :--- |
| **P00** — Environment & Reproducibility | **PASSED** (owner approved) | Hardware probe, Cargo workspace, `ferrum doctor --json`, live RTX 5070 Driver API manifest, CPU CI. |
| **P01** — Tensor & Rust Fundamentals | **PASSED** (owner approved) | Checked shapes/strides/overflow, RAII `CpuBuffer`/`Arc<Storage>`, 8 CPU reference ops, 200-case live PyTorch differential tests, object-safe `Backend` trait + `CpuBackend`. |
| **P02** — CUDA Execution Layer | **PASSED** (owner approved) | Primary context, streams/events, RAII device & pinned buffers, event-safe memory pool, 7 custom `sm_120` CUBIN kernels, dynamic `cuBLAS` 2-D/batched GEMM, dual timing, **0 memcheck/racecheck findings**. |
| **P03** — Real Transformer Inference | **PASSED** (owner approved) | Zero-`unsafe` `ferrum-model` & `ferrum-engine`, strict 290-tensor Safetensors validator, `tokenizers 1.0.1` + Qwen2.5 ChatML, CPU FP32 + GPU `F32`/`BF16`/`F16`, contiguous KV cache, greedy + seeded sampling, **0 sanitizer findings**, verified layer/logit/greedy parity vs HuggingFace Transformers. |
| **P04** — Usable Developer Product | **PASSED** (owner approved) | Unified `#![forbid(unsafe_code)]` CLI (`doctor`, `model fetch`/`inspect`, `run`, `serve`, `bench`), offline local model execution, loopback-default Axum HTTP/SSE `ferrum-server`, dedicated OS worker thread, bounded queues (`503`), timeouts (`504`), RAII disconnect cancellation, Bearer auth (`401`), token-bucket rate limits (`429`), official Python `openai 3.76.1` SDK smoke test + `ferrum bench`. Docker GPU build honestly marked **BLOCKED** and omitted. |
| **P05** — Paged KV Cache & Prefix Reuse | **PASSED** (awaiting owner review) | Zero-`unsafe` `ferrum-kv` crate (exact checked KV memory/fragmentation model, generational `BlockAllocator`, `BlockTable`, refcounts, Copy-on-Write, fence-safe reclamation, tenant-scoped `PagedKvManager` prefix cache with exact collision checks & LRU eviction), 3 custom `sm_120` paged CUDA kernels (`paged_attention.cu`) with **0 memcheck/racecheck findings**, CPU+CUDA `GpuPagedKvPool` + `CudaEventFence` integration, `ferrum serve` `X-Ferrum-Tenant` isolation + 10 Prometheus KV/prefix metrics, and full RTX 5070 benchmark (`benchmarks/results/p05_paged_kv_bench.json`). |

## P05 Gate Checklist

| Requirement | Status | Evidence |
| :--- | :--- | :--- |
| Exact KV memory derivation (`2 * L * H_kv * D * T * sizeof(dtype)`, `24 KiB/tok` spec example & `12 KiB/tok` Qwen2.5-0.5B BF16) + internal & external fragmentation analysis | **PASS** | `ferrum-kv::memory::tests` (4/4), `ContiguousSlabSimulator` external fragmentation proof, `p05_paged_kv_bench.json` (`6.9%–19.0%` contiguous util -> `92.9%–98.1%` paged util; `512 MiB` cap `21` -> `170` paged / `340` prefix seqs) |
| Block allocator, logical-to-physical block tables, generation IDs (ABA prevention), refcounts, event-safe reclaim, Copy-on-Write, and randomized property tests (zero leaks / double-frees) | **PASS** | `ferrum-kv::allocator::tests` (4/4 incl. 2,500-step shadow-oracle property test) + `prefix_cache::tests` (5/5 incl. deferred-CoW fence test & 1,500-step 4-tenant shadow-oracle property test): `0` leaks, `0` corruptions, `assert_invariants()` passed at every step |
| Custom CUDA paged attention kernel (`ferrum_paged_gqa_attention_*`, `paged_kv_write_*`, `paged_kv_copy_block_*`) verified against contiguous attention across randomized permutations & partial last blocks (`F32`/`F16`/`Bf16`) + zero sanitizer findings | **PASS** | `gpu_ops::p05_paged_kv_and_attention_match_contiguous_across_permutations_and_partial_blocks` (15 dtype×shape configs + poisoned tails + CoW), `qwen2_inference` paged CPU+CUDA parity (3/3), `p05_bench` `max_abs_diff = 0.0` at `T=64..2048`, **4/4 `compute-sanitizer` (`memcheck --leak-check full` & `racecheck`) runs: `0 bytes leaked`, `0 errors`, `0 hazards`** |
| Tenant-scoped prefix cache (`model_revision`, `adapter_id`, `dtype`, `tokenizer_config_hash`, exact token prefix, `tenant_id`), collision verification, LRU eviction, zero cross-tenant reuse, Prometheus metrics, and measured CPU offload transfer-cost analysis | **PASS** | `ferrum-kv::prefix_cache::tests` (5/5 incl. forced hash collision & 5-axis namespace isolation), `ferrum-server::paged_prefix_cache_enforces_cross_tenant_isolation_and_exposes_metrics`, live RTX 5070 `Qwen2.5-0.5B-Instruct` (`BF16`): `100%` greedy parity, `86.0%` prefix reuse (`1.42x` prefill / `1.41x` TTFT speedup), `0` cross-tenant hits, `0` leaks, `30`-iter PCIe DMA (`26.5 GB/s`, `0.238 ms` @ `512` tok vs `77.53 ms` recompute) -> offload deferred honestly in ADR 0006 |
| Live P05 `ferrum serve` + Python official `openai 3.76.1` SDK smoke test + zero `unsafe` outside `ferrum-cuda` + CPU & CUDA Clippy/tests pass with `-D warnings` | **PASS** | `scripts/smoke_test.ps1 -Backend cuda -Dtype bf16` passed live on RTX 5070; `cargo fmt --check`, CPU & CUDA `clippy -D warnings` exit `0`; **`82`** CPU tests & **`89`** CUDA tests passed, `0` failed |
| Owner review and explanation in own words before P06 | **PENDING** | Awaiting owner review at P05 gate |

## Resolved & Open Engineering Notes
- **Resolved in P05**: Built `#![forbid(unsafe_code)]` `ferrum-kv`, added `prepare_append_deferred_cow` + `release_handle` so async GPU CoW source blocks remain pinned until `CudaEventFence` records copy completion, compiled native `sm_120` `paged_attention.cu` with `0` sanitizer findings, upgraded `ferrum-server` to paged KV + `X-Ferrum-Tenant` prefix isolation + 10 Prometheus KV/prefix metrics, and measured real RTX 5070 VRAM savings, kernel latency, TTFT speedup, and PCIe DMA vs recompute costs.
- **Open for P06**: Implement `ferrum-scheduler` with iteration-level continuous batching, chunked prefill, bounded token/VRAM budgets, fair queueing, and overload rejection so concurrent requests batch together instead of waiting behind serial FIFO head-of-line delay.
- **Open for P07**: Eliminate the honest P05 eager paged decode TPOT regression (`13.85 ms` vs P04 `7.93 ms`) by reusing pre-allocated device `block_table`/`positions`/`token_ids` buffers, capturing decode CUDA Graphs, and optimizing `ferrum_paged_gqa_attention_*` with split-K FlashDecoding + warp-cooperative coalesced loads guided by Nsight Compute.

## Next Approved Milestone
After owner review of P05: **P06 — Continuous batching and scheduling** (iteration-level decode batching, chunked prefill, fair queueing, backpressure, and fixed-trace TTFT/TPOT/goodput comparisons).
