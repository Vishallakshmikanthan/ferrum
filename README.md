<div align="center">

<img src="docs/media/ferrum-hero-banner.jpg" alt="FERRUM — Run LLMs on raw metal" width="100%" />

# FERRUM

**A research-grade local LLM inference runtime built from first principles in Rust and CUDA C++.**

[![Release](https://img.shields.io/badge/release-v0.1.0-C34B27?style=flat-square)](https://github.com/Vishallakshmikanthan/ferrum/releases/tag/v0.1.0)
[![Launch Site](https://img.shields.io/badge/launch%20site-live-D6E84B?style=flat-square&labelColor=20211F)](https://vishallakshmikanthan.github.io/ferrum/)
[![Rust](https://img.shields.io/badge/Rust-1.101.0-20211F?style=flat-square&logo=rust&logoColor=EDEAE2)](rust-toolchain.toml)
[![CUDA](https://img.shields.io/badge/CUDA-13.5%20%7C%20sm__120-76B900?style=flat-square&logo=nvidia&logoColor=white)](benchmarks/REPORT.md)
[![Tests](https://img.shields.io/badge/tests-243%20passed%20%7C%200%20sanitizer%20findings-D6E84B?style=flat-square&labelColor=20211F)](docs/STATUS.md)
[![License](https://img.shields.io/badge/license-MIT%20%2F%20Apache--2.0-A8ADA3?style=flat-square&labelColor=20211F)](LICENSE-MIT)

*Intelligence. Forged in Rust.*  
**Zero Python in the execution path · `#![forbid(unsafe_code)]` across 8/9 Rust crates · Custom `sm_120` CUDA kernels · OpenAI-compatible local SSE API**

[Launch Website](https://vishallakshmikanthan.github.io/ferrum/) · [v0.1.0 Release](https://github.com/Vishallakshmikanthan/ferrum/releases/tag/v0.1.0) · [Watch Launch Film](#-launch-film) · [Core Features](#-core-features-explained) · [Benchmarks](#-measured-benchmarks--honest-negatives) · [Setup Plan](#-step-by-step-setup-plan) · [Architecture](#-architecture--crate-map)

</div>

---

> **Honest Scope Statement (`v0.1.0`)**: FERRUM is a research-grade, single-node local LLM inference runtime and first-principles systems curriculum (**Phases P00–P11 implemented, verified, and tagged `v0.1.0`**). It is **not** a production replacement for vLLM, TensorRT-LLM, or SGLang. Every metric below is backed by raw JSON artifacts in `benchmarks/results/`, and every negative result and hardware blocker is reported transparently.

---

## 🎬 Launch Film

FERRUM ships with its own original Swiss-industrial motion launch film built programmatically in **Remotion + React Three Fiber + procedural 120 BPM electronic audio** ([launch-video/](launch-video/)).

<div align="center">

[![FERRUM Launch Film — Click to Watch Full Video with Audio](docs/media/ferrum-film-preview.gif)](docs/media/ferrum-launch-film.mp4)

**[▶ Watch Full 42-Second Launch Film with 120 BPM Audio (`docs/media/ferrum-launch-film.mp4`)](docs/media/ferrum-launch-film.mp4)**

</div>

| Deliverable | Format | Duration | Where to Find / Render |
| :--- | :--- | :---: | :--- |
| **Interactive Launch Website** | Live GitHub Pages + standalone single-file HTML (`372 KB`, zero external assets) | Interactive | [vishallakshmikanthan.github.io/ferrum](https://vishallakshmikanthan.github.io/ferrum/) · [`docs/index.html`](docs/index.html) |
| **GitHub Release (`v0.1.0`)** | Official release notes, Windows `sm_120` CUDA binary, film & CSV | `v0.1.0` | [github.com/Vishallakshmikanthan/ferrum/releases/tag/v0.1.0](https://github.com/Vishallakshmikanthan/ferrum/releases/tag/v0.1.0) |
| **Web Launch Film (Tracked)** | `1280×720` · `30 FPS` · `H.264` + `AAC` | `42.0s` | [`docs/media/ferrum-launch-film.mp4`](docs/media/ferrum-launch-film.mp4) |
| **4K Master Launch Film** | `3840×2160` · `60 FPS` · `H.264` + `AAC 256k` | `42.0s` | `cd launch-video && npm run render:4k` |
| **1080p Launch Film** | `1920×1080` · `60 FPS` · `H.264` + `AAC 256k` | `42.0s` | `cd launch-video && npm run render:preview` |
| **LinkedIn Social Cut** | `1920×1080` · `60 FPS` (muted-autoplay cut) | `30.0s` | `cd launch-video && npm run render:linkedin` |
| **Vertical 9:16 Mobile Cut** | `1080×1920` · `60 FPS` (vertically re-architected) | `26.0s` | `cd launch-video && npm run render:vertical` |
| **4K Brand Stinger & Thumbnail** | `3840×2160` · `60 FPS` / `PNG` | `5.0s` / Still | `npm run render:wordmark` · `npm run render:thumbnail` |

---

## ✨ Core Features Explained

### 1. Zero-Glue Rust Control Plane & Audited CUDA Boundary
| Exploded 5-Layer Physical Stack | How It Works |
| :---: | :--- |
| <img src="docs/media/screen-05-architecture.jpg" alt="FERRUM 5-Layer Architecture Stack" width="520" /> | • **Strict Safety Separation**: Eight of nine workspace crates enforce `#![forbid(unsafe_code)]`. All raw CUDA Driver API, `cuBLAS`, `cuBLASLt`, and CUBIN launch FFI calls live behind audited RAII wrappers in `ferrum-cuda` with explicit `// SAFETY:` proofs.<br>• **Zero Python in Runtime**: Rust owns tensor shapes, checked stride arithmetic, KV memory budgets, scheduling, and HTTP streaming. CUDA C++ (`kernels/cuda/*.cu`) compiles dynamically for your local GPU (`sm_XY`) via `build.rs`. Python is used **strictly** as an external PyTorch differential oracle and optional OpenAI SDK client.<br>• **Safe Model Loading**: Reads pinned `Safetensors` weights only (validates all 290 tensor names, shapes, and dtypes). Never executes untrusted Python `pickle` or remote model code. |

### 2. One Binary, Local OpenAI-Compatible API & CUDA Graphs
| Local Server & CUDA Graphs Focus | How It Works |
| :---: | :--- |
| <img src="docs/media/screen-06-local-api.jpg" alt="FERRUM Local API and CUDA Graphs" width="520" /> | • **Loopback-Default Axum Server**: `ferrum serve` binds to `127.0.0.1:8080` by default (fail-closed guard for non-loopback exposure) and exposes `/health`, `/ready`, `/v1/models`, `/metrics` (Prometheus), and `/v1/chat/completions` (non-streaming and Server-Sent Events streaming with `finish_reason` and `[DONE]`).<br>• **Drop-In Python `openai` SDK**: Point the official `openai` client at `http://127.0.0.1:8080/v1` with zero cloud keys and zero telemetry. Includes bounded `503` queue backpressure, `504` timeouts, RAII cancel-on-disconnect, Bearer auth, and token-bucket rate limits.<br>• **Fixed-Bucket `[1, 2, 4, 8]` Decode CUDA Graphs**: Captures 340–388 kernel nodes into a single `cuGraphLaunch`, collapsing host dispatch overhead by **`147×`** (`3,494.8 µs → 23.8 µs` median on live `nsys 2026.5.2`) with **`0.0` max logit diff**. |

### 3. Paged KV-Cache, Copy-on-Write & Tenant-Isolated Prefix Reuse
| Paged KV Block Pool & Utilization | How It Works |
| :---: | :--- |
| <img src="docs/media/screen-08-paged-kv.jpg" alt="FERRUM Paged KV-Cache and Brand Lockup" width="520" /> | • **Eliminates VRAM Fragmentation**: Stores KV tensors in fixed **16-token physical blocks** (`12 KiB/token` for `Qwen2.5-0.5B` BF16), lifting usable memory efficiency to **`92.9%–98.1%`** (`8.1×–16.2×` concurrency capacity in `512 MiB`).<br>• **ABA-Safe, Event-Safe Reclamation**: Generational `BlockHandle` IDs, reference counts, deferred Copy-on-Write (`CoW`), and CUDA event `CompletionFence` guards prevent freeing GPU memory while kernels are in flight (**`0` KV leaks** across 4,000 randomized property-test steps and 128-request stress runs).<br>• **Tenant-Scoped Automatic Prefix Caching**: Keys every full block by `(revision, adapter, dtype, tokenizer_hash, tenant_id, exact_tokens)` via `X-Ferrum-Tenant` with LRU eviction — yielding **`1.42×` warm prefill / `1.41×` TTFT speedup** (`86%` shared prefix) and **`0` cross-tenant reuse**. |

### 4. Engineering, Measured: Kernel Fusion, Split-K, Quantization & Speculative Decoding
| Verified Benchmarks & Optimization Ladder | How It Works |
| :---: | :--- |
| <img src="docs/media/screen-07-benchmarks.jpg" alt="FERRUM Measured Benchmarks" width="520" /> | • **Continuous Batching + Chunked Prefill**: Iteration-level scheduler packs ragged prefill chunks and decode tokens into `[T_batch, hidden]` without blocking active decodes, delivering **`895.2 out/s`** live HTTP/SSE at `C = 8` (`0.0%` errors) and **`100%` SLO attainment** (`33.79 req/s` goodput vs `1.56` P06 Sequential).<br>• **Warp-Cooperative Split-K FlashDecoding**: Splits long KV histories across GPU SMs for **`9.57×` paged GQA speedup** (`0.746 → 0.078 ms` at `B=1, T=2048`), paired with vertical RMSNorm/residual/SwiGLU fusion and JSON-cached `cuBLASLt` GEMM autotuning.<br>• **Weight-Only `W8A16` / `W4A16` & Adaptive Speculative Decoding**: Fused `W4A16` dequant-GEMV breaks the ~321 tok/s BF16 DRAM ceiling at **`423.3 tok/s`** (`B=1`, `1.70×`), while lossless adaptive `W8A16` speculative decoding reaches **`1.18×`** (`274.9 tok/s`, `0` KV leaks). Both honest crossover negatives (`W4A16` at `B=8`, `W4` draft) are explicitly documented. |

### Visual Identity & Design Showcase
| Opening Hardware Module | Hidden Runtime Bottlenecks | Signature Brand Identity |
| :---: | :---: | :---: |
| <img src="docs/media/screen-01-opening.jpg" alt="FERRUM Tactile GPU Module" width="100%" /> | <img src="docs/media/screen-02-bottleneck.jpg" alt="Pre-Optimization Stalls" width="100%" /> | <img src="docs/media/screen-04-identity.jpg" alt="FERRUM Oxide Brand Identity" width="100%" /> |

---

## 🏗 Architecture & Crate Map

```mermaid
flowchart TD
  CLI[ferrum-cli] --> API[ferrum-server · Axum HTTP / SSE]
  SDK[Python OpenAI SDK Client] --> API
  API --> S[ferrum-scheduler · Continuous Batching & Chunked Prefill]
  CLI --> S
  S --> E[ferrum-engine · Qwen2 Forward, Graphs, Quant & Speculative]
  E --> M[ferrum-model · Strict Safetensors & ChatML Tokenizer]
  E --> K[ferrum-kv · Paged Block Pool, CoW & Tenant Prefix Cache]
  E --> T[ferrum-tensor · Views, Backend Trait & CPU Reference]
  K --> T
  T --> C[CpuBackend · #!forbid unsafe_code]
  T --> G[ferrum-cuda · RAII Streams, Events, Graphs & cuBLASLt]
  G --> N[kernels/cuda/*.cu · Native sm_XY CUBINs]
  S --> O[Prometheus /metrics & NVTX3]
  G --> O
```

| Path | Role & Safety Boundary |
| :--- | :--- |
| `crates/ferrum-core` | Typed `FerrumError`, `DType` (`F32`/`F16`/`Bf16`/`I32`/`U32`/`U8`), checked `Shape`/`Strides`/`TensorLayout` (`#![forbid(unsafe_code)]`) |
| `crates/ferrum-tensor` | `Arc<Storage>` zero-copy views, object-safe `Backend` trait, 8 deterministic CPU FP32 ops, `INT8`/`INT4` packing (`#![forbid(unsafe_code)]`) |
| `crates/ferrum-cuda` | Opt-in `--features cuda` primary context, streams, events, pinned pool, `cuBLAS`/`cuBLASLt` autotune, RAII `CudaGraph`, NVTX3 |
| `kernels/cuda/` | Custom CUDA C++ kernels: `elementwise.cu`, `reductions.cu`, `rope.cu`, `transformer.cu`, `paged_attention.cu` (Split-K + ragged), `fused_ops.cu`, `gemm_tiled.cu`, `quant_gemm.cu` |
| `crates/ferrum-model` | Strict 290-tensor `Safetensors` loader, Qwen2 schema validator, `tokenizers 1.0.1` + ChatML formatter, zero remote code (`#![forbid(unsafe_code)]`) |
| `crates/ferrum-kv` | Generational `BlockAllocator`, `BlockTable`, refcounts, Copy-on-Write, `CompletionFence`, tenant LRU prefix cache (`#![forbid(unsafe_code)]`) |
| `crates/ferrum-engine` | `CpuQwen2Engine`, `CudaQwen2Engine`, `QuantizedCudaQwen2Engine`, `BatchedPagedRunner`, greedy & `Xoshiro256++` sampling, speculative rollback (`#![forbid(unsafe_code)]`) |
| `crates/ferrum-scheduler` | `Queued → Prefill → Decode → Finished/Cancelled/Failed` state machine, token/KV budgets, fair queueing, starvation aging (`#![forbid(unsafe_code)]`) |
| `crates/ferrum-server` | Loopback-default Axum HTTP/SSE server, OpenAI-subset validator, `X-Ferrum-Tenant`, auth, rate-limits, Prometheus metrics (`#![forbid(unsafe_code)]`) |
| `crates/ferrum-cli` | Unified developer CLI: `doctor`, `model fetch`, `model inspect`, `run`, `serve`, `bench` (`#![forbid(unsafe_code)]`) |
| `experiments/cuda-rust/` | **Isolated P09 alpha research**: `cuda-oxide v0.5.0`, `cutile-rs`, and Lean 4 `#[verify]` compile-time proofs (excluded from stable workspace) |
| `experiments/distributed/` | **Isolated P10 research**: Disaggregated P/D loopback TCP KV transfer, cache-aware routing, labeled `3P+3D` simulator, multi-GPU audit |
| `launch-video/` | Programmatic Remotion + React Three Fiber + procedural 120 BPM audio studio for all FERRUM launch films & style frames |

---

## 📊 Measured Benchmarks & Honest Negatives

All numbers below come strictly from preserved raw JSON artifacts in `benchmarks/results/` (summarized automatically in [benchmarks/REPORT.md](benchmarks/REPORT.md) and [p11_summary_metrics.csv](benchmarks/results/p11_summary_metrics.csv)).

- **Verified Hardware**: `NVIDIA GeForce RTX 5070 Laptop GPU` (`sm_120`, `8,123 MiB` usable VRAM, `36` SMs, `317.73 GB/s` empirical DRAM copy BW), `Intel Core Ultra 7 255HX`, `31.43 GiB` RAM, Windows 11 (`26300`), CUDA `13.5.79` / Driver `616.56`, `rustc 1.101.0`.
- **Pinned Model**: `Qwen/Qwen2.5-0.5B-Instruct` (`rev 7ae557604adf67be50417f59c2c2f167def9a775`, Apache-2.0, `494,032,768` params, `290` BF16 tensors).

| Benchmark Workload | Measured Result | Baseline / Reference | Notes & Verification |
| :--- | :---: | :---: | :--- |
| **Standalone BF16 CUDA Graph Decode (`B=1, ctx=128`)** | **`191.1 tok/s`** (`5.23 ms` p50) | `38.7 tok/s` HF Transformers eager (`4.93×`) | `max_logit_diff = 0.0`, `147×` lower host dispatch (`3,494.8 → 23.8 µs`) |
| **Standalone BF16 CUDA Graph Decode (`B=8, ctx=128`)** | **`1,024.3 tok/s`** (`7.81 ms` p50) | `327.2 tok/s` HF Transformers eager (`3.13×`) | `max_logit_diff = 0.0`, fixed-bucket `[1, 2, 4, 8]` graph replay |
| **Live `ferrum serve` HTTP/SSE (`C=1 → C=8`)** | **`201.9 → 895.2 out/s`** | `111.1 → 637.3 out/s` P06 baseline (`1.40×–1.82×`) | `6.3 ms` p50 TTFT (`C=1`), `23.3 ms` (`C=8`), `0.0%` errors, `0` KV leaks |
| **Split-K Paged FlashDecoding (`B=1, T=2048`)** | **`0.078 ms`** | `0.746 ms` single-CTA paged GQA (**`9.57×`**) | `0` `compute-sanitizer` memcheck/racecheck findings |
| **Continuous Batching Trace (16-req heterogeneous)** | **`604.1 out/s` · `100%` SLO** | `111.8 out/s` / `25%` SLO P06 Sequential | `33.79 req/s` goodput (`71.4 ms` TTFT p95) |
| **Fused Weight-Only `W4A16` Decode (`B=1`)** | **`423.3 tok/s`** (`1.70×` vs BF16 Graph) | `249.6 tok/s` BF16 Graph | Breaks ~321 tok/s BF16 DRAM ceiling; **honest negative at `B=8` (`0.75×`, `879.5 tok/s`)** |
| **Adaptive `W8A16` Speculative Decoding (`B=1`)** | **`274.9 tok/s`** (**`1.18×`** lossless) | `233.0 tok/s` target baseline | `100%` accept on technical prompt, `0` KV leaks; **honest negative for `W4A16` draft (`0.73×–0.86×`) & CPU-softmax stochastic (`0.74×–0.77×`)** |
| **Verification & Security Suite** | **`243` tests passed** | `108` CPU + `122` CUDA + `13` distributed | `0` Clippy warnings, `0` sanitizer findings, `0` KV leaks, `270` crates audited |

### Explicitly Blocked Items (Zero Fabricated Claims)
- **Nsight Compute (`ncu`) hardware counters**: `BLOCKED` (`ERR_NVGPUCTRPERM` in non-admin Windows session; live `nsys 2026.5.2` + NVTX3 verified).
- **Docker GPU container build**: `BLOCKED` (local Docker Desktop daemon offline; omitted rather than shipping an untested container).
- **OpenAI Triton comparison**: `BLOCKED` (`ModuleNotFoundError` on native Windows Python 3.13).
- **`cute-rs-preview` CUTLASS compiler (P09)**: `BLOCKED` (`libCutlassCompiler.so 4.8.1` is Linux-only).
- **Real Multi-GPU Disaggregation, NIXL RDMA & NCCL Tensor Parallel (P10-T03)**: `BLOCKED` on single-GPU Windows (`1` GPU, `nccl=False`, `0` RDMA HCAs; loopback TCP and labeled discrete-event simulation are verified honestly).

---

## 🛠 Step-by-Step Setup Plan

Follow this exact setup sequence from a fresh checkout. You can stop at **Step 2** on any CPU-only laptop or continue through **Step 7** on an NVIDIA CUDA workstation.

### Step 1 — Install Prerequisites
- **CPU-Only Path (Windows 11 or Linux)**:
  - `Git` and `rustup` (automatically selects pinned `rustc 1.101.0` from [rust-toolchain.toml](rust-toolchain.toml)).
  - C linker: Visual Studio Build Tools (`MSVC x64` + Windows SDK) on Windows, or `build-essential pkg-config libssl-dev` on Linux.
- **CUDA GPU Path (Optional)**:
  - NVIDIA GPU driver (`nvcuda.dll` / `libcuda.so.1`) + NVIDIA CUDA Toolkit (`nvcc`, `cublas`, `cublasLt`; verified on CUDA `13.5`).
  - `crates/ferrum-cuda/build.rs` auto-detects your GPU's `sm_XY` via `nvidia-smi` (override with `FERRUM_CUDA_ARCH=sm_XX`).
- **Optional Python Tooling & Launch Video Studio**:
  - `Python 3.13+` (`openai` for client testing; `numpy`, `scipy` for procedural audio synthesis).
  - `Node.js 20+` / `npm` (only if previewing or rendering `launch-video/`).

### Step 2 — Clone & Run CPU-Only Verification (Works Everywhere)
```powershell
git clone https://github.com/Vishallakshmikanthan/ferrum.git
cd ferrum

# Confirm pinned Rust toolchain (1.101.0)
rustc -Vv
cargo -V

# Format, zero-warning Clippy lint, and all 108 CPU tests (incl. parser fuzz & 128-req stress)
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --locked

# Probe local hardware & toolchain safely (reports actionable BLOCKED status if no GPU)
cargo run --locked -p ferrum-cli -- doctor --json
```

### Step 3 — Build & Verify the CUDA GPU Backend (`--features cuda`)
```powershell
# Lint + run all 122 CUDA tests (custom CUBIN kernels, cuBLASLt, paged KV, CUDA Graphs, quant, speculative)
cargo clippy --workspace --all-targets --features ferrum-cli/cuda -- -D warnings
cargo test --workspace --features ferrum-cli/cuda --locked

# Build optimized release binary with CUDA enabled
cargo build --release --locked -p ferrum-cli --features cuda

# Confirm live GPU detection (on Linux, use ./target/release/ferrum)
.\target\release\ferrum.exe doctor --require-gpu
```

### Step 4 — Download & Inspect the Pinned Model (Zero Untrusted Code)
FERRUM refuses unpinned branch downloads by default and verifies SHA-256 checksums before exposing weights.
```powershell
# Fetch pinned Qwen/Qwen2.5-0.5B-Instruct (Apache-2.0, ~988 MB Safetensors)
.\target\release\ferrum.exe model fetch Qwen/Qwen2.5-0.5B-Instruct `
  --revision 7ae557604adf67be50417f59c2c2f167def9a775 `
  --output models/qwen2.5-0.5b-instruct

# Validate 290 Safetensors offline (zero network calls)
.\target\release\ferrum.exe model inspect models/qwen2.5-0.5b-instruct
```

### Step 5 — Run Inference, Serve the Local API & Benchmark
```powershell
# A. Direct offline CLI streaming generation
.\target\release\ferrum.exe run `
  --model models/qwen2.5-0.5b-instruct `
  --backend cuda --dtype bf16 `
  --prompt "Explain GPU programming." --max-tokens 64 --stream

# B. Start the loopback-default OpenAI-compatible HTTP/SSE server
.\target\release\ferrum.exe serve `
  --model models/qwen2.5-0.5b-instruct `
  --backend cuda --dtype bf16 `
  --block-size 16 --kv-blocks 512 --max-active 8 `
  --max-batch-tokens 256 --prefill-chunk-size 64 --port 8080
```

In a second terminal, connect with the official **Python `openai` SDK** or run the built-in concurrency sweeper:
```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
stream = client.chat.completions.create(
    model="ferrum-local",
    messages=[{"role": "user", "content": "Explain GPU programming."}],
    max_tokens=64,
    temperature=0.0,
    stream=True,
    extra_headers={"X-Ferrum-Tenant": "alice"},
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```
```powershell
# Sweep live HTTP/SSE concurrency (C = 1, 2, 4, 8)
.\target\release\ferrum.exe bench `
  --url http://127.0.0.1:8080 --model ferrum-local `
  --concurrency 1,2,4,8 --requests-per-level 8 --max-tokens 32 `
  --output benchmarks/results/local_bench.json

# Or run the automated one-command live end-to-end demo (Windows RTX GPU)
powershell -ExecutionPolicy Bypass -File scripts/demo.ps1
```

### Step 6 — Run Isolated Research Workspaces & Reports (Optional)
```powershell
# Regenerate consolidated benchmark report (MD + CSV) & dependency/license/unsafe audit
py -3.13 scripts/generate_benchmark_report.py
py -3.13 scripts/dependency_audit.py --strict --output benchmarks/results/p11_dependency_audit.json

# P07 optimization ladder & P08 quantization / speculative benchmarks
cargo run --release --locked -p ferrum-engine --features cuda --example p07_t03_bench -- --model models/qwen2.5-0.5b-instruct --iters 30 --output benchmarks/results/p07_t03_cuda_graphs_bench.json
cargo run --release --locked -p ferrum-engine --features cuda --example p08_t02_quant_gpu_bench -- --model models/qwen2.5-0.5b-instruct --output benchmarks/results/p08_t02_quant_gpu_bench.json

# P09 isolated native CUDA Rust + Lean 4 proofs (see experiments/cuda-rust/README.md)
# P10 isolated disaggregated loopback TCP, routing simulator & multi-GPU audit
Push-Location experiments/distributed
cargo test --locked
cargo run --release --locked --bin p10_t01_bench -- --output ../../benchmarks/results/p10_t01_loopback_tcp_kv_bench.json
cargo run --release --locked --bin p10_t02_sim -- --output ../../benchmarks/results/p10_t02_routing_simulation.json
cargo run --release --locked --bin p10_t03_audit -- --output ../../benchmarks/results/p10_t03_hardware_audit.json
Pop-Location
```

### Step 7 — Preview or Render the Launch Film Locally (`launch-video/`)
```powershell
cd launch-video
npm install
npm run typecheck

# Synthesize all 4 deterministic 120 BPM stereo WAV soundtracks
python scripts/generate_audio.py

# Open interactive Remotion Studio (all 8 animated scenes + 8 style frames + multi-format cuts)
npm run studio

# Or render style frames, 4K thumbnail, 1080p/4K masters, LinkedIn & 9:16 vertical cuts
npm run render:styleframes
npm run render:thumbnail
npm run render:preview
npm run render:4k
npm run render:linkedin
npm run render:vertical
npm run render:wordmark
python scripts/verify_renders.py
```

---

## ✅ Complete Feature Matrix (Phases P00–P11)

| Phase | Capability | Status | Key Verification Evidence |
| :---: | :--- | :--- | :--- |
| **P00** | Hardware probe, dynamic CUDA Driver API, Cargo workspace, `ferrum doctor --json`, CPU CI | **Verified** | Live RTX 5070 `sm_120` probe; CPU builds compile zero `unsafe` code; pinned `rustc 1.101.0` + `Cargo.lock`. |
| **P01** | Checked shapes/strides, RAII CPU buffers, 8 FP32 ops, object-safe `Backend` trait | **Verified** | `#![forbid(unsafe_code)]`; 24 fixed + 200/200 randomized PyTorch `2.12.0` differential cases pass. |
| **P02** | Primary context, streams, events, pinned pool, custom CUBIN kernels & dynamic `cuBLAS` | **Verified** | Native `sm_XY` CUBIN build; 21/21 GPU fixtures pass; **0 `compute-sanitizer` memcheck/racecheck findings**. |
| **P03** | Safetensors loader, Qwen2 validator, ChatML tokenizer, real CPU/GPU forward pass & sampling | **Verified** | `Qwen2.5-0.5B-Instruct` (290 BF16 tensors, 494M params); `3.86e-5` max logit diff (`cosine = 1.0000000`) vs HF FP32. |
| **P04** | Unified CLI (`doctor`/`model`/`run`/`serve`/`bench`), loopback Axum HTTP/SSE, auth, rate limits, Python SDK | **Verified** | Live Python `openai 3.76.1` streaming, `503` backpressure, cancel-on-drop. Docker GPU build **BLOCKED** (daemon offline). |
| **P05** | Paged KV allocator, generational handles, CoW, custom paged GQA kernel, tenant LRU prefix cache | **Verified** | `12 KiB/tok`, `92.9%–98.1%` util, `max_abs_diff = 0.0` vs contiguous, `1.42×` warm prefill, `0` cross-tenant hits, `0` leaks. |
| **P06** | Ragged batched paged CUDA kernels, iteration-level continuous batching, chunked prefill, fair queueing | **Verified** | `6/6` sanitizer passes `0` findings, `16/16` greedy parity, `3.88×` trace throughput / `15.50×` SLO goodput vs Sequential. |
| **P07** | NVTX3/Roofline profiling, kernel fusion, Split-K FlashDecoding, `cuBLASLt` autotune, decode CUDA Graphs | **Verified** | `9.57×` Split-K (`T=2048`), `147×` lower dispatch (`nsys`), `1,024.3 tok/s` (`B=8`), `895.2 out/s` live SSE (`C=8`). `ncu` & `triton` **BLOCKED**. |
| **P08** | Weight-only `W8A16`/`W4A16` fused GEMV, Blackwell `FP8`/`NVFP4` probes, adaptive speculative decoding | **Verified** | `423.3 tok/s` `W4A16` (`B=1`), `1.18×` lossless `W8A16` draft; honest negatives at `B=8` `W4A16` & `W4` draft documented. |
| **P09** | Experimental native CUDA Rust (`cuda-oxide v0.5.0`, `cutile-rs`, Lean 4 `#[verify]` proofs) | **Verified (Alpha)** | Isolated under `experiments/cuda-rust/`; `cuda-oxide` `341.2 GB/s` RMSNorm; `6/6` sanitizer clean; `cute-rs` **BLOCKED** on Windows. |
| **P10** | Disaggregated P/D loopback TCP KV transfer, cache-aware routing, labeled `3P+3D` DES simulator | **Verified (T03 BLOCKED)** | Isolated under `experiments/distributed/` (`13/13` tests, `0` leaks); real multi-GPU / NIXL / NCCL **BLOCKED** on 1-GPU Windows. |
| **P11** | Threat model, licenses/NOTICE, benchmark report, parser fuzzing, 128-req stress, CI, demo, `v0.1.0` tag | **Verified & Tagged** | `270` crates audited (`0` violations), parser fuzz caught real `usize::MAX` config bug, `128`-req stress `0` leaks, live `demo.ps1` PASS. |

---

## 📚 Documentation & First-Principles Curriculum

Every phase of FERRUM includes a written first-principles engineering lesson, worked examples, diagrams, actual command outputs, and Architecture Decision Records (ADRs).

### Core Engineering & Release Docs
- [docs/INSTALL.md](docs/INSTALL.md) — Complete installation guide and verified CLI help reference.
- [docs/API.md](docs/API.md) — Documented OpenAI-compatible HTTP/SSE subset, `X-Ferrum-Tenant`, `curl`, and Python `openai` SDK examples.
- [docs/MODEL_SUPPORT.md](docs/MODEL_SUPPORT.md) — Verified model/precision matrix and honest Known Limitations ledger.
- [docs/THREAT_MODEL.md](docs/THREAT_MODEL.md) — STRIDE threat model, trust boundaries, mitigations, and residual risks.
- [benchmarks/REPORT.md](benchmarks/REPORT.md) — Script-generated consolidated benchmark report ([CSV](benchmarks/results/p11_summary_metrics.csv), [MANIFEST.md](benchmarks/MANIFEST.md)).
- [docs/CASE_STUDY.md](docs/CASE_STUDY.md) — Engineering case study (profiler-proven bottleneck, 3 honest negative results, measured speedups, and trade-offs).
- [docs/INTERVIEW_GUIDE.md](docs/INTERVIEW_GUIDE.md) — Systems Q&A and 10-minute live demo runbook.
- [docs/STATUS.md](docs/STATUS.md) — Cumulative milestone status, gate checklists, and verification logs.
- [docs/learning/INDEX.md](docs/learning/INDEX.md) · [GLOSSARY.md](docs/learning/GLOSSARY.md) · [ARCHITECTURE.md](docs/learning/ARCHITECTURE.md)

### Launch Film Studio Docs
- [launch-video/docs/CREATIVE_DIRECTION.md](launch-video/docs/CREATIVE_DIRECTION.md) — Original Swiss-industrial visual identity, 5-color system, typography, and 3D materials.
- [launch-video/docs/STORYBOARD.md](launch-video/docs/STORYBOARD.md) — Scene-by-scene `42.0s` / `120 BPM` choreography breakdown.
- [launch-video/docs/AUDIO_CUES.md](launch-video/docs/AUDIO_CUES.md) — Procedural funk-electro groove & mechanical foley cue map.
- [launch-video/docs/FACT_CHECK.md](launch-video/docs/FACT_CHECK.md) — Line-by-line factual verification ledger.
- [launch-video/docs/RENDER_GUIDE.md](launch-video/docs/RENDER_GUIDE.md) — Multi-format Remotion rendering & FFprobe QA guide.

### Phase Lessons & ADRs (`P00`–`P11`)
<details>
<summary>Expand all 33 first-principles engineering lessons and 12 ADRs</summary>

- **P00**: [P00-T01](docs/learning/P00-T01-environment-and-hardware-probe.md), [P00-T02](docs/learning/P00-T02-workspace-doctor-and-manifest.md)
- **P01**: [P01-T01](docs/learning/P01-T01-tensor-metadata-and-cpu-buffers.md), [P01-T02](docs/learning/P01-T02-cpu-reference-ops-and-pytorch-differential-tests.md), [P01-T03](docs/learning/P01-T03-backend-trait-and-typed-dispatch.md)
- **P02**: [P02-T01](docs/learning/P02-T01-cuda-context-memory-streams-and-vector-add.md), [P02-T02](docs/learning/P02-T02-cuda-reduction-softmax-and-rmsnorm.md), [P02-T03](docs/learning/P02-T03-cuda-rope-silu-mul-residual-add-and-cublas-gemm.md), [P02-T04](docs/learning/P02-T04-pinned-memory-pool-events-timing-and-sanitizer.md)
- **P03**: [P03-T01](docs/learning/P03-T01-safetensors-weights-tokenizer-and-qwen2-schema.md), [P03-T02](docs/learning/P03-T02-qwen2-forward-pass-cpu-fp32-and-gpu-fp16-bf16.md), [P03-T03](docs/learning/P03-T03-prefill-decode-contiguous-kv-cache-and-sampling.md), [P03-T04](docs/learning/P03-T04-transformers-differential-verification-and-p03-gate.md)
- **P04**: [P04-T01](docs/learning/P04-T01-developer-cli-and-offline-model-management.md), [P04-T02](docs/learning/P04-T02-axum-http-sse-openai-subset-api.md), [P04-T03](docs/learning/P04-T03-backpressure-cancellation-auth-rate-limits-and-clients.md)
- **P05**: [P05-T01](docs/learning/P05-T01-kv-memory-math-and-fragmentation.md), [P05-T02](docs/learning/P05-T02-block-allocator-tables-cow-and-event-reclaim.md), [P05-T03](docs/learning/P05-T03-paged-attention-kernel-and-engine-integration.md), [P05-T04](docs/learning/P05-T04-tenant-prefix-cache-lru-eviction-and-metrics.md)
- **P06**: [P06-T01](docs/learning/P06-T01-iteration-level-continuous-batching-and-budgets.md), [P06-T02](docs/learning/P06-T02-chunked-prefill-fair-queueing-cancellation-and-backpressure.md), [P06-T03](docs/learning/P06-T03-fixed-trace-scheduling-comparison-and-slo-goodput.md)
- **P07**: [P07-T01](docs/learning/P07-T01-profiling-nvtx-and-roofline-analysis.md), [P07-T02](docs/learning/P07-T02-kernel-fusion-splitk-attention-tiled-gemm-and-cublaslt.md), [P07-T03](docs/learning/P07-T03-persistent-metadata-and-cuda-graphs-for-decode-buckets.md), [P07-T04](docs/learning/P07-T04-external-triton-pytorch-comparison-and-p07-gate.md)
- **P08**: [P08-T01](docs/learning/P08-T01-weight-only-int8-int4-quantization-and-perplexity.md), [P08-T02](docs/learning/P08-T02-fused-dequant-gemm-and-blackwell-fp8-nvfp4.md), [P08-T03](docs/learning/P08-T03-speculative-decoding-rejection-sampling-and-kv-rollback.md), [P08-T04](docs/learning/P08-T04-adaptive-drafting-and-p08-gate.md)
- **P09**: [P09-T01](docs/learning/P09-T01-cuda-rust-releases-toolchain-and-hello-kernels.md), [P09-T02](docs/learning/P09-T02-rmsnorm-port-and-cuda-cpp-comparison.md), [P09-T03](docs/learning/P09-T03-lean-verification-and-cute-rs-preview.md)
- **P10**: [P10-T01](docs/learning/P10-T01-disaggregated-prefill-decode-and-tcp-kv-transfer.md), [P10-T02](docs/learning/P10-T02-cache-aware-routing-health-retries-and-simulation.md), [P10-T03](docs/learning/P10-T03-multi-gpu-nixl-nccl-readiness-and-p10-gate.md)
- **P11**: [P11-T01](docs/learning/P11-T01-release-docs-threat-model-license-and-limitations.md), [P11-T02](docs/learning/P11-T02-benchmark-report-ci-dependency-audit-fuzzing-and-stress.md), [P11-T03](docs/learning/P11-T03-case-study-interview-guide-and-release-gate.md)
- **ADRs**: [0001](docs/adr/0001-p00-workspace-and-dynamic-cuda-driver-probe.md), [0002](docs/adr/0002-p01-tensor-storage-and-backend-trait.md), [0003](docs/adr/0003-p02-cuda-primary-context-cubin-and-memory-pool.md), [0004](docs/adr/0004-p03-qwen2-safetensors-tiled-online-softmax-and-mixed-precision.md), [0005](docs/adr/0005-p04-dedicated-worker-bounded-channels-and-openai-subset.md), [0006](docs/adr/0006-p05-paged-kv-block-allocator-attention-and-prefix-cache.md), [0007](docs/adr/0007-p06-ragged-batched-paged-attention-continuous-scheduler-and-chunked-prefill.md), [0008](docs/adr/0008-p07-hardware-aware-optimization-fusion-cublaslt-and-cuda-graphs.md), [0009](docs/adr/0009-p08-quantization-blackwell-fp8-nvfp4-and-speculative-decoding.md), [0010](docs/adr/0010-p09-experimental-cuda-rust-isolation-and-verification.md), [0011](docs/adr/0011-p10-disaggregated-kv-transfer-routing-and-multi-gpu-blockers.md), [0012](docs/adr/0012-p11-release-hardening-threat-model-and-verification-gate.md)

</details>

---

## 📄 License & Attribution

Dual-licensed under **[MIT](LICENSE-MIT)** or **[Apache-2.0](LICENSE-APACHE)** at your option. See [NOTICE](NOTICE) for third-party Rust crate, pinned model (`Qwen/Qwen2.5-0.5B-Instruct`, Apache-2.0), and NVIDIA tooling attributions.
