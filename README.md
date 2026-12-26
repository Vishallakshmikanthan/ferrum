# FERRUM

A research-grade local LLM inference runtime built from first principles in **Rust** (host control plane, safety, scheduling, serving) and **CUDA C++** (custom GPU kernels), with **Python** used strictly as a differential test oracle and optional client.

> **Current Maturity**: Phases **P00 (Environment & Reproducibility)** and **P01 (Tensor & Rust Fundamentals)** are implemented and verified, awaiting P01 gate review. CUDA kernels, model loading, and HTTP serving arrive in phases P02–P04.

## Feature Matrix (Honest Status)

| Phase | Capability | Status | Notes |
| :--- | :--- | :--- | :--- |
| **P00** | Hardware/toolchain probe & CUDA Driver API query | **Implemented & Verified** | Live RTX 5070 (`sm_120`) probe via dynamic `nvcuda.dll` / `libcuda.so.1`; CPU builds compile zero `unsafe` code and report actionable `BLOCKED` status. |
| **P00** | Cargo workspace, typed errors, `ferrum doctor --json`, CPU CI | **Implemented & Verified** | `ferrum-core`, `ferrum-cuda`, `ferrum-cli`, pinned `rust-toolchain.toml` (`1.101.0`), committed `Cargo.lock`, GitHub Actions CPU CI. |
| **P01** | Checked shapes/strides, RAII CPU buffers, zero-copy views (`ferrum-tensor`) | **Implemented & Verified** | `#![forbid(unsafe_code)]`; `DType` (`F32`/`F16`/`Bf16`/`I32`/`U32`/`U8`), `Device`, `Shape`, `Strides`, `TensorLayout`, `Arc<Storage>`, `reshape`/`transpose`/`narrow`/`contiguous`. |
| **P01** | CPU reference ops (`add`, `matmul`, `softmax`, `rms_norm`, `silu`, `silu_mul`, `rope`, `attention`) & PyTorch differential oracle | **Implemented & Verified** | 24 deterministic PyTorch fixtures in `cargo test --workspace` + 200/200 randomized PyTorch `2.12.0` differential cases passing within declared tolerances. |
| **P01** | Object-safe `Backend` trait & typed `CpuBackend` dispatch | **Implemented & Verified** | `F32`, `F16`, `Bf16` compute dispatch; strict rejection of non-contiguous layouts, dtype mismatches, and `Device::Cuda(_)` until P02. |
| P02 | CUDA contexts, buffers, streams, events, custom `.cu` kernels, cuBLAS | Planned | Next phase after P01 gate review (will verify `nvcc 13.5` vs Driver `13.4` kernel loading first). |
| P03 | Safetensors loader, tokenizer, Qwen2.5-0.5B-Instruct forward pass | Planned | Differential logits validation against PyTorch/Transformers. |
| P04 | CLI (`model`, `run`, `serve`, `bench`), Axum HTTP/SSE API, Python client | Planned | Loopback bind by default; OpenAI-compatible subset. |
| P05–P07 | Paged KV cache, prefix reuse, continuous batching, Nsight optimization | Planned | Flagship systems release. |
| P08–P10 | Quantization (INT8/INT4), speculative decoding, experimental CUDA Rust, distributed research | Planned | Research extensions. |
| P11 | Release hardening, benchmark report, threat model, interview guide | Planned | Mandatory before public release. |

## Quick Start (Available Commands in P00–P01)

```powershell
# 1. Run all CPU checks (format, lint, unit + PyTorch fixture tests — no GPU required)
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --locked

# 2. Run live randomized PyTorch differential tests (200 cases across all 8 ops)
cargo build --locked -p ferrum-tensor --example op_eval
& "C:\Users\Lenovo\AppData\Local\Programs\Python\Python313\python.exe" python/oracle/p01_oracle.py --diff --cases 25 --seed 2026

# 3. Run doctor in CPU mode vs live CUDA Driver API mode
cargo run --locked -p ferrum-cli -- doctor
cargo run --locked -p ferrum-cli --features cuda -- doctor --require-gpu --write-manifest configs/environment-manifest.json
```

## Documentation and Learning Path
- [docs/STATUS.md](docs/STATUS.md) — Current milestone status, gate checklists, and known warnings.
- [docs/learning/INDEX.md](docs/learning/INDEX.md) — Lesson index and cumulative progress table.
- [docs/learning/P00-T01-environment-and-hardware-probe.md](docs/learning/P00-T01-environment-and-hardware-probe.md) & [P00-T02](docs/learning/P00-T02-workspace-doctor-and-manifest.md)
- [docs/learning/P01-T01-tensor-metadata-and-cpu-buffers.md](docs/learning/P01-T01-tensor-metadata-and-cpu-buffers.md), [P01-T02](docs/learning/P01-T02-cpu-reference-ops-and-pytorch-differential-tests.md), & [P01-T03](docs/learning/P01-T03-backend-trait-and-typed-dispatch.md)
- [docs/learning/GLOSSARY.md](docs/learning/GLOSSARY.md) & [ARCHITECTURE.md](docs/learning/ARCHITECTURE.md)
- [ADR 0001](docs/adr/0001-p00-workspace-and-dynamic-cuda-driver-probe.md) & [ADR 0002](docs/adr/0002-p01-tensor-storage-and-backend-trait.md)

## License
Dual-licensed under MIT or Apache-2.0 (see workspace `Cargo.toml`).
