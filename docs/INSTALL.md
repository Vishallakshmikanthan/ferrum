# FERRUM Installation and CLI Reference

This guide covers reproducible installation from a fresh checkout on **CPU-only** hosts (Windows 11 or Linux) and **NVIDIA CUDA** hosts (verified on Windows 11 + RTX 5070 Laptop GPU `sm_120`, CUDA `13.5`).

> **Scope notice**: FERRUM is a research-grade local LLM inference runtime built from first principles in Rust and CUDA C++. It is not a production replacement for vLLM, TensorRT-LLM, or SGLang.

## 1. Prerequisites

### Required (CPU-Only Build & Tests)
- **Git**
- **Rustup** (automatically reads pinned [rust-toolchain.toml](../rust-toolchain.toml): `rustc 1.101.0`, `cargo 1.101.0`, `rustfmt`, `clippy`)
- **Host C linker**:
  - Windows 11: Visual Studio 2022/2026 Build Tools (`MSVC x64` + Windows SDK)
  - Linux: `build-essential` / `gcc` + `pkg-config` + OpenSSL dev headers (`libssl-dev` for `reqwest` native-tls)

### Optional (CUDA GPU Backend `--features cuda`)
- **NVIDIA GPU** with supported driver (`nvcuda.dll` on Windows / `libcuda.so.1` on Linux)
- **NVIDIA CUDA Toolkit** (`nvcc`, `cublas`, `cublasLt`, optional `nvtx3` headers; verified with CUDA `13.5.79` + Driver `616.56`)
- Note: `crates/ferrum-cuda/build.rs` auto-detects the local GPU compute capability (`sm_XY`) via `nvidia-smi` (or `FERRUM_CUDA_ARCH=sm_120` override) and compiles native CUBINs with `nvcc`. Never assume a hardcoded GPU capability.

### Optional (Differential Oracles, Benchmark Report Scripts & Python Client)
- **Python 3.13+** (for `scripts/generate_benchmark_report.py`, `scripts/dependency_audit.py`, and `python/client/ferrum_client.py`)
- Optional Python packages (strictly external; NEVER part of the runtime execution path): `openai`, `torch`, `transformers`.

## 2. Fresh-Checkout Installation & Verification

```powershell
# 1. Clone and enter repository
git clone https://github.com/Vishallakshmikanthan/ferrum.git
cd ferrum

# 2. Verify pinned toolchain (rustup honors rust-toolchain.toml -> 1.101.0)
rustc -Vv
cargo -V

# 3. CPU-only verification (works on ANY machine without an NVIDIA GPU)
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --locked
cargo run --locked -p ferrum-cli -- doctor --json

# 4. CUDA GPU build & verification (requires NVIDIA GPU + CUDA Toolkit)
cargo clippy --workspace --all-targets --features ferrum-cli/cuda -- -D warnings
cargo test --workspace --features ferrum-cli/cuda --locked
cargo build --release --locked -p ferrum-cli --features cuda
.\target\release\ferrum.exe doctor --require-gpu
```

On Linux, replace `.\target\release\ferrum.exe` with `./target/release/ferrum`.

## 3. Fetching & Inspecting a Pinned Local Model (Zero Untrusted Code)

FERRUM refuses unpinned branch/tag downloads by default and validates Safetensors metadata strictly before loading (never executes Python `pickle` or remote model code).

```powershell
# Download pinned Qwen/Qwen2.5-0.5B-Instruct (Apache-2.0, ~988 MB model.safetensors)
# Verified SHA-256 of model.safetensors: fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe
.\target\release\ferrum.exe model fetch Qwen/Qwen2.5-0.5B-Instruct `
  --revision 7ae557604adf67be50417f59c2c2f167def9a775 `
  --output models/qwen2.5-0.5b-instruct

# Inspect offline (zero network calls)
.\target\release\ferrum.exe model inspect models/qwen2.5-0.5b-instruct
```

## 4. Complete Verified CLI Help Reference

Every command below is verified against `ferrum --help` (`ferrum 0.1.0`):

| Subcommand | Purpose | Key Flags & Verified Defaults |
| :--- | :--- | :--- |
| `ferrum doctor` | Probe OS, CPU, RAM, Rust, `nvcc`, and dynamic CUDA Driver API (`nvcuda.dll` / `libcuda.so.1`) | `--json`, `--write-manifest <PATH>`, `--require-gpu` (non-zero exit when GPU probe is `BLOCKED`) |
| `ferrum model fetch` | Atomic `.part` download + SHA-256 verification of pinned HuggingFace checkpoint | `<REPO_ID> --revision <40-hex-SHA> [--output <DIR>] [--allow-unpinned] [--json]` |
| `ferrum model inspect` | Offline Safetensors schema, tensor count, config & tokenizer validation (zero network calls) | `<PATH> [--json]` |
| `ferrum run` | Offline single-prompt inference on CPU or CUDA (zero PyTorch) | `--model <DIR> --prompt <TEXT> [--system <TEXT>] [--raw] [--backend auto\|cpu\|cuda] [--dtype auto\|f32\|bf16\|f16] [--max-tokens 64] [--max-seq 512] [--temperature 0] [--top-k 0] [--top-p 1] [--seed 42] [--stream] [--json]` |
| `ferrum serve` | Loopback-default Axum HTTP/SSE OpenAI-subset server with continuous batching & paged prefix cache | `--model <DIR> [--host 127.0.0.1] [--port 8080] [--backend auto\|cpu\|cuda] [--dtype auto\|f32\|bf16\|f16] [--model-id <ID>] [--model-alias ferrum-local] [--max-seq 512] [--max-tokens 256] [--block-size 16] [--kv-blocks <N>] [--max-active 8] [--max-batch-tokens 256] [--prefill-chunk-size 64] [--default-max-tokens 64] [--max-queue 16] [--timeout-secs 60] [--api-key <KEY>] [--rate-limit-rpm <N>]` |
| `ferrum bench` | Concurrent HTTP/SSE benchmark sweep against a running `ferrum serve` instance | `[--url http://127.0.0.1:8080] [--model ferrum-local] [--prompt <TEXT>] [--max-tokens 32] [--temperature 0] [--concurrency 1,2] [--requests-per-level 4] [--no-stream] [--api-key <KEY>] [--timeout-secs 60] [--output <PATH>] [--json]` |

## 5. Isolated Research Workspaces (Opt-In, Never Required for Stable Builds)
- **Phase P09 (`experiments/cuda-rust/`)**: Experimental native CUDA Rust (`cutile-rs`, `cuda-oxide v0.5.0`, Lean 4 `#[verify]`). See [experiments/cuda-rust/README.md](../experiments/cuda-rust/README.md).
- **Phase P10 (`experiments/distributed/`)**: Isolated disaggregated loopback TCP KV transfer, cache-aware routing, labeled `3P + 3D` simulator, and multi-GPU readiness audit. See [experiments/distributed/README.md](../experiments/distributed/README.md).
