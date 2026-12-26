# FERRUM

A research-grade local LLM inference runtime built from first principles in **Rust** (host control plane, safety, scheduling, serving) and **CUDA C++** (custom GPU kernels), with **Python** used strictly as a differential test oracle and optional client.

> **Current Maturity**: Phases **P00 (Environment)**, **P01 (Tensor & CPU Reference)**, **P02 (CUDA Execution Layer)**, **P03 (Real Transformer Inference)**, and **P04 (Usable Developer Product)** are implemented and verified on RTX 5070 (`sm_120`), awaiting P04 gate review. FERRUM runs offline local `Qwen/Qwen2.5-0.5B-Instruct` via `ferrum model`/`run`/`serve`/`bench` and serves live OpenAI-compatible HTTP/SSE requests verified with the official Python `openai 3.76.1` SDK at up to **`138.5 tok/s`** CLI / **`131.7 out/s`** SSE (`TTFT p50 = 10.9 ms` @ C=1).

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
| P05–P07 | Paged KV cache, prefix reuse, continuous batching, Nsight optimization | Planned | Next milestone after P04 gate review. |
| P08–P10 | Quantization (INT8/INT4), speculative decoding, experimental CUDA Rust, distributed research | Planned | Research extensions. |
| P11 | Release hardening, benchmark report, threat model, interview guide | Planned | Mandatory before public release. |

## Quick Start (Available Commands in P00–P04)

```powershell
# 1. Run all CPU checks (format, lint, unit + synthetic Qwen2 + HTTP/SSE + CLI + PyTorch fixture tests)
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --locked

# 2. Run live RTX 5070 CUDA kernel, cuBLAS GemmEx, GPU Qwen2, server, and CLI tests
cargo clippy --workspace --all-targets --features ferrum-cli/cuda -- -D warnings
cargo test --workspace --features ferrum-cli/cuda --locked

# 3. Build release CLI with CUDA and inspect / run a local offline model
cargo build --release --locked -p ferrum-cli --features cuda
.\target\release\ferrum.exe model inspect models/qwen2.5-0.5b-instruct
.\target\release\ferrum.exe run --model models/qwen2.5-0.5b-instruct --backend cuda --dtype bf16 --prompt "Explain what a CUDA warp is in one sentence." --max-tokens 48 --temperature 0.0 --stream

# 4. Serve OpenAI-compatible HTTP/SSE locally on 127.0.0.1:8080 (loopback by default)
.\target\release\ferrum.exe serve --model models/qwen2.5-0.5b-instruct --backend cuda --dtype bf16 --port 8080

# 5. In a second terminal: run official Python OpenAI SDK client or HTTP/SSE concurrency benchmark
& "C:\Users\Lenovo\AppData\Local\Programs\Python\Python313\python.exe" python/client/ferrum_client.py --url http://127.0.0.1:8080 --smoke-test
.\target\release\ferrum.exe bench --url http://127.0.0.1:8080 --model ferrum-local --concurrency 1,2 --requests-per-level 4 --max-tokens 32 --output benchmarks/results/p04_bench_sanity.json

# 6. Or run the one-command Windows end-to-end smoke test
powershell -ExecutionPolicy Bypass -File scripts/smoke_test.ps1 -Backend cuda -Dtype bf16
```

## Documentation and Learning Path
- [docs/STATUS.md](docs/STATUS.md) — Current milestone status, gate checklists, and known warnings.
- [docs/API.md](docs/API.md) — Documented OpenAI-compatible HTTP/SSE subset, security defaults, `curl` & Python `openai` SDK examples.
- [docs/learning/INDEX.md](docs/learning/INDEX.md) — Lesson index and cumulative progress table.
- P00: [P00-T01](docs/learning/P00-T01-environment-and-hardware-probe.md), [P00-T02](docs/learning/P00-T02-workspace-doctor-and-manifest.md)
- P01: [P01-T01](docs/learning/P01-T01-tensor-metadata-and-cpu-buffers.md), [P01-T02](docs/learning/P01-T02-cpu-reference-ops-and-pytorch-differential-tests.md), [P01-T03](docs/learning/P01-T03-backend-trait-and-typed-dispatch.md)
- P02: [P02-T01](docs/learning/P02-T01-cuda-context-memory-streams-and-vector-add.md), [P02-T02](docs/learning/P02-T02-cuda-reduction-softmax-and-rmsnorm.md), [P02-T03](docs/learning/P02-T03-cuda-rope-silu-mul-residual-add-and-cublas-gemm.md), [P02-T04](docs/learning/P02-T04-pinned-memory-pool-events-timing-and-sanitizer.md)
- P03: [P03-T01](docs/learning/P03-T01-safetensors-weights-tokenizer-and-qwen2-schema.md), [P03-T02](docs/learning/P03-T02-qwen2-forward-pass-cpu-fp32-and-gpu-fp16-bf16.md), [P03-T03](docs/learning/P03-T03-prefill-decode-contiguous-kv-cache-and-sampling.md), [P03-T04](docs/learning/P03-T04-transformers-differential-verification-and-p03-gate.md)
- P04: [P04-T01](docs/learning/P04-T01-developer-cli-and-offline-model-management.md), [P04-T02](docs/learning/P04-T02-axum-http-sse-openai-subset-api.md), [P04-T03](docs/learning/P04-T03-backpressure-cancellation-auth-rate-limits-and-clients.md)
- [GLOSSARY.md](docs/learning/GLOSSARY.md), [ARCHITECTURE.md](docs/learning/ARCHITECTURE.md), [benchmarks/MANIFEST.md](benchmarks/MANIFEST.md)
- ADRs: [0001](docs/adr/0001-p00-workspace-and-dynamic-cuda-driver-probe.md), [0002](docs/adr/0002-p01-tensor-storage-and-backend-trait.md), [0003](docs/adr/0003-p02-cuda-primary-context-cubin-and-memory-pool.md), [0004](docs/adr/0004-p03-qwen2-safetensors-tiled-online-softmax-and-mixed-precision.md), [0005](docs/adr/0005-p04-dedicated-worker-bounded-channels-and-openai-subset.md)

## License
Dual-licensed under MIT or Apache-2.0 (see workspace `Cargo.toml`).
