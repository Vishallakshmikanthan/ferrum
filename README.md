# FERRUM

A research-grade local LLM inference runtime built from first principles in **Rust** (host control plane, safety, scheduling, serving) and **CUDA C++** (custom GPU kernels), with **Python** used strictly as a differential test oracle and optional client.

> **Current Maturity**: Phases **P00 (Environment)**, **P01 (Tensor & CPU Reference)**, **P02 (CUDA Execution Layer)**, **P03 (Real Transformer Inference)**, **P04 (Usable Developer Product)**, and **P05 (Paged KV Cache & Prefix Reuse)** are implemented and verified on RTX 5070 (`sm_120`), awaiting P05 gate review. FERRUM serves offline local `Qwen/Qwen2.5-0.5B-Instruct` over a paged KV block pool with tenant-scoped Automatic Prefix Caching (`X-Ferrum-Tenant`), achieving **`92.9%–98.1%` KV VRAM utilization** (`5.2x–16.0x` VRAM reduction vs contiguous caches), **`1.42x` prefill / `1.41x` TTFT speedup** on `86%` shared prefixes with `100%` greedy parity, **`0` cross-tenant hits**, and **`0` `compute-sanitizer` memcheck/racecheck findings**.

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
| **P05** | Custom CUDA paged KV write, CoW block copy & tiled online-softmax paged GQA attention kernels (`paged_attention.cu`) + `GpuPagedKvPool` | **Implemented & Verified** | Native `sm_120` CUBIN (`F32`/`F16`/`Bf16`); `max_abs_diff = 0.0` vs contiguous BF16 across `T = 64..2048` permuted blocks & partial tails; **0 `compute-sanitizer` memcheck/racecheck findings**; decode latency overhead documented for P07. |
| **P05** | Tenant-scoped Automatic Prefix Caching (`PagedKvManager`, `X-Ferrum-Tenant`), exact collision check, LRU eviction, Prometheus KV/prefix metrics, CPU offload transfer benchmark | **Implemented & Verified** | Exact `(rev, adapter, dtype, tok_cfg_hash, tenant_id, tokens)` keys, `0` cross-tenant reuse, `1.42x` prefill / `1.41x` TTFT speedup on real `Qwen2.5-0.5B-Instruct` (`86%` shared prefix), `26.5 GB/s` pinned PCIe DMA measured vs GPU recompute (CPU offload deferred in ADR 0006). |
| P06–P07 | Continuous batching, chunked prefill, Nsight optimization, split-K FlashDecoding, CUDA Graphs | Planned | Next milestone after P05 gate review. |
| P08–P10 | Quantization (INT8/INT4), speculative decoding, experimental CUDA Rust, distributed research | Planned | Research extensions. |
| P11 | Release hardening, benchmark report, threat model, interview guide | Planned | Mandatory before public release. |

## Quick Start (Available Commands in P00–P05)

```powershell
# 1. Run all CPU checks (format, lint, unit + property + synthetic Qwen2 + HTTP/SSE + CLI + PyTorch fixture tests)
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --locked

# 2. Run live RTX 5070 CUDA kernel, paged attention, cuBLAS GemmEx, GPU Qwen2, server, and CLI tests
cargo clippy --workspace --all-targets --features ferrum-cli/cuda -- -D warnings
cargo test --workspace --features ferrum-cli/cuda --locked

# 3. Run the P05 RTX 5070 Paged KV, Prefix Cache, Attention Microbenchmark, and PCIe Offload Cost Suite
cargo run --release --locked -p ferrum-engine --features cuda --example p05_bench -- --model models/qwen2.5-0.5b-instruct --warmup 10 --iters 30 --output benchmarks/results/p05_paged_kv_bench.json

# 4. Serve OpenAI-compatible HTTP/SSE locally on 127.0.0.1:8080 with Paged KV + X-Ferrum-Tenant prefix caching
cargo build --release --locked -p ferrum-cli --features cuda
.\target\release\ferrum.exe serve --model models/qwen2.5-0.5b-instruct --backend cuda --dtype bf16 --block-size 16 --kv-blocks 256 --port 8080

# 5. Or run the one-command Windows end-to-end smoke test (curl + official Python openai SDK + ferrum bench)
powershell -ExecutionPolicy Bypass -File scripts/smoke_test.ps1 -Backend cuda -Dtype bf16
```

## Documentation and Learning Path
- [docs/STATUS.md](docs/STATUS.md) — Current milestone status, gate checklists, and known warnings.
- [docs/API.md](docs/API.md) — Documented OpenAI-compatible HTTP/SSE subset, `X-Ferrum-Tenant`, security defaults, `curl` & Python `openai` SDK examples.
- [docs/learning/INDEX.md](docs/learning/INDEX.md) — Lesson index and cumulative progress table.
- P00: [P00-T01](docs/learning/P00-T01-environment-and-hardware-probe.md), [P00-T02](docs/learning/P00-T02-workspace-doctor-and-manifest.md)
- P01: [P01-T01](docs/learning/P01-T01-tensor-metadata-and-cpu-buffers.md), [P01-T02](docs/learning/P01-T02-cpu-reference-ops-and-pytorch-differential-tests.md), [P01-T03](docs/learning/P01-T03-backend-trait-and-typed-dispatch.md)
- P02: [P02-T01](docs/learning/P02-T01-cuda-context-memory-streams-and-vector-add.md), [P02-T02](docs/learning/P02-T02-cuda-reduction-softmax-and-rmsnorm.md), [P02-T03](docs/learning/P02-T03-cuda-rope-silu-mul-residual-add-and-cublas-gemm.md), [P02-T04](docs/learning/P02-T04-pinned-memory-pool-events-timing-and-sanitizer.md)
- P03: [P03-T01](docs/learning/P03-T01-safetensors-weights-tokenizer-and-qwen2-schema.md), [P03-T02](docs/learning/P03-T02-qwen2-forward-pass-cpu-fp32-and-gpu-fp16-bf16.md), [P03-T03](docs/learning/P03-T03-prefill-decode-contiguous-kv-cache-and-sampling.md), [P03-T04](docs/learning/P03-T04-transformers-differential-verification-and-p03-gate.md)
- P04: [P04-T01](docs/learning/P04-T01-developer-cli-and-offline-model-management.md), [P04-T02](docs/learning/P04-T02-axum-http-sse-openai-subset-api.md), [P04-T03](docs/learning/P04-T03-backpressure-cancellation-auth-rate-limits-and-clients.md)
- P05: [P05-T01](docs/learning/P05-T01-kv-memory-math-and-fragmentation.md), [P05-T02](docs/learning/P05-T02-block-allocator-tables-cow-and-event-reclaim.md), [P05-T03](docs/learning/P05-T03-paged-attention-kernel-and-engine-integration.md), [P05-T04](docs/learning/P05-T04-tenant-prefix-cache-lru-eviction-and-metrics.md)
- [GLOSSARY.md](docs/learning/GLOSSARY.md), [ARCHITECTURE.md](docs/learning/ARCHITECTURE.md), [benchmarks/MANIFEST.md](benchmarks/MANIFEST.md)
- ADRs: [0001](docs/adr/0001-p00-workspace-and-dynamic-cuda-driver-probe.md), [0002](docs/adr/0002-p01-tensor-storage-and-backend-trait.md), [0003](docs/adr/0003-p02-cuda-primary-context-cubin-and-memory-pool.md), [0004](docs/adr/0004-p03-qwen2-safetensors-tiled-online-softmax-and-mixed-precision.md), [0005](docs/adr/0005-p04-dedicated-worker-bounded-channels-and-openai-subset.md), [0006](docs/adr/0006-p05-paged-kv-block-allocator-attention-and-prefix-cache.md)

## License
Dual-licensed under MIT or Apache-2.0 (see workspace `Cargo.toml`).
