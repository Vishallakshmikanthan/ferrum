# FERRUM

A research-grade local LLM inference runtime built from first principles in **Rust** (host control plane, safety, scheduling, serving) and **CUDA C++** (custom GPU kernels), with **Python** used strictly as a differential test oracle and optional client.

> **Current Maturity**: Phases **P00 (Environment)** through **P08 (Quantization and Speculative Decoding)** are implemented and verified on RTX 5070 (`sm_120`), awaiting P08 gate review. P08 adds weight-only `INT8`/`INT4` (`W4A16` decode `B = 1`: `249.6 -> 423.3 tok/s`, `1.70x`), live Blackwell `FP8`/`NVFP4` probes, and lossless speculative decoding (`W8A16` draft: up to `1.18x`; `W4A16` draft is an honest negative at `0.73x-0.86x`). FERRUM serves concurrent multi-tenant OpenAI-compatible HTTP/SSE clients on local `Qwen/Qwen2.5-0.5B-Instruct` (`BF16`) with vertical kernel fusion, warp-cooperative Split-K FlashDecoding, `cuBLASLt` autotuning, fixed-bucket `[1, 2, 4, 8]` decode CUDA Graphs, continuous batching, chunked prefill, and Automatic Prefix Caching — achieving **`191.1 tok/s`** standalone `B = 1` decode (**`1.82x`** vs P06, **`3.23x`** at `ctx = 1024`, **`4.93x`** vs HuggingFace Transformers eager), **`1,024.3 tok/s`** at `B = 8` (**`max_logit_diff = 0.0`** graph vs eager, **`147x`** lower host dispatch on `nsys`), **`604.1 out/s`** on the 16-request heterogeneous scheduling trace (**`5.40x`** vs P06 Sequential, `TTFT p95 = 71.4 ms`, `100%` SLO), **`895.2 out/s`** at `C = 8` live HTTP/SSE (`201.9 out/s` / `4.91 ms` TPOT at `C = 1`, `0.0%` errors), **`0` KV leaks**, and **`0` `compute-sanitizer` memcheck/racecheck findings**.

## Feature Matrix (Honest Status)

| Phase | Capability | Status | Notes |
| :--- | :--- | :--- | :--- |
| **P00** | Hardware/toolchain probe & CUDA Driver API query | **Implemented & Verified** | Live RTX 5070 (`sm_120`) probe via dynamic `nvcuda.dll` / `libcuda.so.1`; CPU builds compile zero `unsafe` code and report actionable `BLOCKED` status. |
| **P00** | Cargo workspace, typed errors, `ferrum doctor --json`, CPU CI | **Implemented & Verified** | `ferrum-core`, `ferrum-cuda`, `ferrum-cli`, pinned `rust-toolchain.toml` (`1.101.0`), committed `Cargo.lock`, GitHub Actions CPU CI. |
| **P01** | Checked shapes/strides, RAII CPU buffers, zero-copy views (`ferrum-tensor`) | **Implemented & Verified** | `#![forbid(unsafe_code)]`; `DType` (`F32`/`F16`/`Bf16`/`I32`/`U32`/`U8`), `Device`, `Shape`, `Strides`, `TensorLayout`, `Arc<Storage>`, `reshape`/`transpose`/`narrow`/`contiguous`. |
| **P01** | CPU reference ops (`add`, `matmul`, `softmax`, `rms_norm`, `silu`, `silu_mul`, `rope`, `attention`) & PyTorch differential oracle | **Implemented & Verified** | 24 deterministic PyTorch fixtures in `cargo test --workspace` + 200/200 randomized PyTorch `2.12.0` differential cases passing within declared tolerances. |
| **P01** | Object-safe `Backend` trait & typed `CpuBackend` dispatch | **Implemented & Verified** | `F32`, `F16`, `Bf16` compute dispatch; strict rejection of non-contiguous layouts, dtype mismatches, and silent fallbacks. |
| **P02** | CUDA primary context, streams, events, RAII device & pinned host buffers, event-safe memory pool | **Implemented & Verified** | Opt-in `--features cuda`; hard byte budget cap + `cuEventQuery` deferred reclamation + paired CUDA-event & wall-clock `GpuTimer`. |
| **P02** | Custom CUDA C++ CUBIN kernels (`vector_add`, `reduce_sum`, `softmax`, `rms_norm`, `silu`, `silu_mul`, `rope`) & dynamic `cuBLAS` GEMM | **Implemented & Verified** | Dynamic `sm_XY` native CUBIN build via `build.rs`; all 21 P02 PyTorch fixtures pass on GPU; **0 memcheck errors/leaks & 0 racecheck hazards**. |
| **P03** | Safetensors weight loader, strict Qwen2 schema validator, tokenizer, ChatML formatter (`ferrum-model`) | **Implemented & Verified** | `#![forbid(unsafe_code)]`, zero remote code execution; loads pinned `Qwen/Qwen2.5-0.5B-Instruct` (`rev 7ae55760...`, Apache-2.0, 290 BF16 tensors, `494,032,768` params) with 4/4 exact tokenization parity vs HuggingFace `AutoTokenizer`. |
| **P03** | Real Qwen2 decoder-only forward pass (CPU FP32 & GPU FP32/FP16/BF16), contiguous KV cache, greedy & seeded top-k/top-p sampling (`ferrum-engine`) | **Implemented & Verified** | `#![forbid(unsafe_code)]`; `cublasGemmEx` (`CUBLAS_COMPUTE_32F`) + tiled online-softmax causal GQA attention CUBIN; **0 sanitizer findings** and `3.86e-5` GPU FP32 max logit diff (`cosine = 1.0000000`) vs HuggingFace Transformers. |
| **P04** | Unified developer CLI (`doctor`, `model fetch`/`inspect`, `run`, `serve`, `bench`) & offline model management (`ferrum-cli`) | **Implemented & Verified** | `#![forbid(unsafe_code)]`; pinned 40-char SHA + `sha2` atomic downloads, offline inspection & streaming generation (`138.5 tok/s` BF16), async SSE concurrency sweep benchmark. |
| **P04** | Loopback-default Axum HTTP/SSE server (`ferrum-server`), documented OpenAI subset, cancellation/backpressure, auth, rate-limits, Python `openai` SDK client | **Implemented & Verified** | `#![forbid(unsafe_code)]`; dedicated OS worker thread, `/health`, `/ready`, `/v1/models`, `/metrics`, `/v1/chat/completions` (`finish_reason` + `[DONE]`), bounded `503` queue, `504` timeouts, RAII cancel-on-drop, `401` auth, `429` token-bucket, fail-closed non-loopback guard, verified live with Python `openai 3.76.1`. |
| **P04** | Docker GPU container build | **BLOCKED (Omitted)** | Local Docker daemon offline (`npipe:////./pipe/dockerDesktopLinuxEngine` unavailable); omitted until GPU container runtime is verified. |
| **P05** | Paged KV memory/fragmentation model, generational `BlockAllocator`, `BlockTable`, refcounts, CoW, event-safe reclaim (`ferrum-kv`) | **Implemented & Verified** | `#![forbid(unsafe_code)]`; `12 KiB/tok` Qwen2.5-0.5B BF16 (`92.9%–98.1%` util; `8.1x–16.2x` concurrency capacity in `512 MiB`), ABA-safe `BlockHandle`, deferred-CoW fence release, 4,000 randomized property-test steps with `0` leaks. |
| **P05** | Custom CUDA paged KV write, CoW block copy & tiled online-softmax paged GQA attention kernels (`paged_attention.cu`) + `GpuPagedKvPool` | **Implemented & Verified** | Native `sm_120` CUBIN (`F32`/`F16`/`Bf16`); `max_abs_diff = 0.0` vs contiguous BF16 across `T = 64..2048` permuted blocks & partial tails; **0 `compute-sanitizer` memcheck/racecheck findings**. |
| **P05** | Tenant-scoped Automatic Prefix Caching (`PagedKvManager`, `X-Ferrum-Tenant`), exact collision check, LRU eviction, Prometheus KV/prefix metrics | **Implemented & Verified** | Exact `(rev, adapter, dtype, tok_cfg_hash, tenant_id, tokens)` keys, `0` cross-tenant reuse, `1.42x` prefill / `1.41x` TTFT speedup on real `Qwen2.5-0.5B-Instruct` (`86%` shared prefix), `26.5 GB/s` pinned PCIe DMA measured vs GPU recompute (CPU offload deferred in ADR 0006). |
| **P06** | Ragged batched paged CUDA kernels (`paged_kv_write_ragged`, `paged_gqa_attention_ragged`, `gather_rows`) + CPU/CUDA `BatchedPagedRunner` | **Implemented & Verified** | Packs mixed prefill chunks + decode tokens into `[T_batch, hidden]`, skips LM head on intermediate chunks, **0 `compute-sanitizer` memcheck/racecheck findings** across `6/6` passes, `16/16` (`100%`) FP32 greedy parity across all scheduling modes. |
| **P06** | Iteration-level continuous batching, chunked prefill, fair multi-tenant queueing, starvation aging, cancellation & backpressure (`ferrum-scheduler` + `ferrum-server`) | **Implemented & Verified** | `#![forbid(unsafe_code)]`; strict `Queued -> Prefill -> Decode -> Finished/Cancelled/Failed` state machine, bounded token & KV budgets, `--max-active` / `--max-batch-tokens` / `--prefill-chunk-size`, 8 `ferrum_scheduler_*` Prometheus metrics, **`3.88x`** trace throughput & **`15.50x`** SLO goodput vs Sequential, **`637.3 out/s`** at `C = 8` live SSE (`5.74x` scaling, `0` KV leaks). |
| **P07** | NVTX3 profiling, Roofline analysis, kernel fusion, warp-coop Split-K FlashDecoding, tiled GEMM & `cuBLASLt` autotuning, decode CUDA Graphs (`[1,2,4,8]`), external PyTorch comparison | **Implemented & Verified** | `317.73 GB/s` empirical DRAM BW; `nsys 2026.5.2` live trace (`147x` host dispatch reduction via `cuGraphLaunch`); `9.57x` paged Split-K (`B=1, T=2048`); `191.1 tok/s` (`B=1`) & `1,024.3 tok/s` (`B=8`, `max_logit_diff=0.0`); live `ferrum serve` `201.9 -> 895.2 out/s` (`C=1..8`, `0` KV leaks); **0 `compute-sanitizer` findings**; `ncu` (`ERR_NVGPUCTRPERM`) & `triton` (Windows Py3.13) honestly marked **BLOCKED**. |
| **P08** | Weight-only INT8/INT4 quantization, fused `W8A16`/`W4A16` CUDA kernels, Blackwell `FP8`/`NVFP4` `cuBLASLt` probes, speculative decoding (greedy + exact rejection sampling), paged KV rollback, adaptive draft length | **Implemented & Verified** | BF16 PPL `104.34` (HF `104.57`); `W8` `103.51`; `W4 G64` `131.29`; fused `W4A16` `1.98x` linear / `2.18x` LM head at `M=1`; E2E `B=1` `423.3 tok/s`; `W8A16` draft `1.12x-1.18x` lossless; `W4A16` draft and `B=8` `W4A16` honest negatives; `0` KV leaks; **0 `compute-sanitizer` findings**. |
| P09–P10 | Experimental CUDA Rust, distributed research | Planned | Next milestone (P09) after P08 gate review. |
| P11 | Release hardening, benchmark report, threat model, interview guide | Planned | Mandatory before public release. |

## Quick Start (Available Commands in P00–P08)

```powershell
# 1. Run all CPU checks (format, lint, 93 CPU tests)
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --locked

# 2. Run live RTX 5070 CUDA checks (lint + 104 CUDA tests incl. fused ops, Split-K, cuBLASLt, CUDA Graphs, scheduler, server)
cargo clippy --workspace --all-targets --features ferrum-cli/cuda -- -D warnings
cargo test --workspace --features ferrum-cli/cuda --locked

# 3. Run P07 optimization benchmarks (Roofline baseline, fusion + cuBLASLt autotune, P06 -> T02 -> T03 CUDA Graph ladder)
cargo run --release --locked -p ferrum-engine --features cuda --example p07_profile -- --model models/qwen2.5-0.5b-instruct --output benchmarks/results/p07_baseline_profile.json
cargo run --release --locked -p ferrum-engine --features cuda --example p07_t02_bench -- --model models/qwen2.5-0.5b-instruct --output benchmarks/results/p07_t02_optimization_bench.json --cache-out configs/gemm-autotune-rtx5070.json
cargo run --release --locked -p ferrum-engine --features cuda --example p07_t03_bench -- --model models/qwen2.5-0.5b-instruct --iters 30 --output benchmarks/results/p07_t03_cuda_graphs_bench.json

# 4. Run optional external PyTorch / HuggingFace / Triton comparison (strictly external, zero runtime dependency)
py -3.13 python/bench/p07_triton_pytorch_compare.py --model models/qwen2.5-0.5b-instruct --output benchmarks/results/p07_external_triton_pytorch_compare.json

# 4b. Run P08 quantization and speculative decoding evaluations
cargo run --release --locked -p ferrum-engine --example p08_t01_quant_eval -- --model models/qwen2.5-0.5b-instruct --output benchmarks/results/p08_t01_quant_perplexity.json
cargo run --release --locked -p ferrum-engine --features cuda --example p08_t02_quant_gpu_bench -- --model models/qwen2.5-0.5b-instruct --output benchmarks/results/p08_t02_quant_gpu_bench.json
cargo run --release --locked -p ferrum-engine --features cuda --example p08_t03_t04_speculative_bench > benchmarks/results/p08_speculative_bench.json

# 5. Serve concurrent OpenAI-compatible HTTP/SSE locally on 127.0.0.1:8080 (with P07 fusion + Split-K + CUDA Graphs active)
cargo build --release --locked -p ferrum-cli --features cuda
.\target\release\ferrum.exe serve --model models/qwen2.5-0.5b-instruct --backend cuda --dtype bf16 --block-size 16 --kv-blocks 512 --max-active 8 --max-batch-tokens 256 --prefill-chunk-size 64 --port 8080

# 6. Sweep live HTTP/SSE concurrency (C = 1, 2, 4, 8) against the running server
.\target\release\ferrum.exe bench --url http://127.0.0.1:8080 --model ferrum-local --concurrency 1,2,4,8 --requests-per-level 8 --max-tokens 32 --output benchmarks/results/p07_serve_concurrency.json
```

## Documentation and Learning Path
- [docs/STATUS.md](docs/STATUS.md) — Current milestone status, gate checklists, and known warnings.
- [docs/API.md](docs/API.md) — Documented OpenAI-compatible HTTP/SSE subset, `X-Ferrum-Tenant`, continuous batching defaults, `curl` & Python `openai` SDK examples.
- [docs/learning/INDEX.md](docs/learning/INDEX.md) — Lesson index and cumulative progress table.
- P00: [P00-T01](docs/learning/P00-T01-environment-and-hardware-probe.md), [P00-T02](docs/learning/P00-T02-workspace-doctor-and-manifest.md)
- P01: [P01-T01](docs/learning/P01-T01-tensor-metadata-and-cpu-buffers.md), [P01-T02](docs/learning/P01-T02-cpu-reference-ops-and-pytorch-differential-tests.md), [P01-T03](docs/learning/P01-T03-backend-trait-and-typed-dispatch.md)
- P02: [P02-T01](docs/learning/P02-T01-cuda-context-memory-streams-and-vector-add.md), [P02-T02](docs/learning/P02-T02-cuda-reduction-softmax-and-rmsnorm.md), [P02-T03](docs/learning/P02-T03-cuda-rope-silu-mul-residual-add-and-cublas-gemm.md), [P02-T04](docs/learning/P02-T04-pinned-memory-pool-events-timing-and-sanitizer.md)
- P03: [P03-T01](docs/learning/P03-T01-safetensors-weights-tokenizer-and-qwen2-schema.md), [P03-T02](docs/learning/P03-T02-qwen2-forward-pass-cpu-fp32-and-gpu-fp16-bf16.md), [P03-T03](docs/learning/P03-T03-prefill-decode-contiguous-kv-cache-and-sampling.md), [P03-T04](docs/learning/P03-T04-transformers-differential-verification-and-p03-gate.md)
- P04: [P04-T01](docs/learning/P04-T01-developer-cli-and-offline-model-management.md), [P04-T02](docs/learning/P04-T02-axum-http-sse-openai-subset-api.md), [P04-T03](docs/learning/P04-T03-backpressure-cancellation-auth-rate-limits-and-clients.md)
- P05: [P05-T01](docs/learning/P05-T01-kv-memory-math-and-fragmentation.md), [P05-T02](docs/learning/P05-T02-block-allocator-tables-cow-and-event-reclaim.md), [P05-T03](docs/learning/P05-T03-paged-attention-kernel-and-engine-integration.md), [P05-T04](docs/learning/P05-T04-tenant-prefix-cache-lru-eviction-and-metrics.md)
- P06: [P06-T01](docs/learning/P06-T01-iteration-level-continuous-batching-and-budgets.md), [P06-T02](docs/learning/P06-T02-chunked-prefill-fair-queueing-cancellation-and-backpressure.md), [P06-T03](docs/learning/P06-T03-fixed-trace-scheduling-comparison-and-slo-goodput.md)
- P07: [P07-T01](docs/learning/P07-T01-profiling-nvtx-and-roofline-analysis.md), [P07-T02](docs/learning/P07-T02-kernel-fusion-splitk-attention-tiled-gemm-and-cublaslt.md), [P07-T03](docs/learning/P07-T03-persistent-metadata-and-cuda-graphs-for-decode-buckets.md), [P07-T04](docs/learning/P07-T04-external-triton-pytorch-comparison-and-p07-gate.md)
- P08: [P08-T01](docs/learning/P08-T01-weight-only-int8-int4-quantization-and-perplexity.md), [P08-T02](docs/learning/P08-T02-fused-dequant-gemm-and-blackwell-fp8-nvfp4.md), [P08-T03](docs/learning/P08-T03-speculative-decoding-rejection-sampling-and-kv-rollback.md), [P08-T04](docs/learning/P08-T04-adaptive-drafting-and-p08-gate.md)
- [GLOSSARY.md](docs/learning/GLOSSARY.md), [ARCHITECTURE.md](docs/learning/ARCHITECTURE.md), [benchmarks/MANIFEST.md](benchmarks/MANIFEST.md)
- ADRs: [0001](docs/adr/0001-p00-workspace-and-dynamic-cuda-driver-probe.md), [0002](docs/adr/0002-p01-tensor-storage-and-backend-trait.md), [0003](docs/adr/0003-p02-cuda-primary-context-cubin-and-memory-pool.md), [0004](docs/adr/0004-p03-qwen2-safetensors-tiled-online-softmax-and-mixed-precision.md), [0005](docs/adr/0005-p04-dedicated-worker-bounded-channels-and-openai-subset.md), [0006](docs/adr/0006-p05-paged-kv-block-allocator-attention-and-prefix-cache.md), [0007](docs/adr/0007-p06-ragged-batched-paged-attention-continuous-scheduler-and-chunked-prefill.md), [0008](docs/adr/0008-p07-hardware-aware-optimization-fusion-cublaslt-and-cuda-graphs.md), [0009](docs/adr/0009-p08-quantization-blackwell-fp8-nvfp4-and-speculative-decoding.md)

## License
Dual-licensed under MIT or Apache-2.0 (see workspace `Cargo.toml`).
