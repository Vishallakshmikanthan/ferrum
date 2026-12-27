# FERRUM Factual Product Manifest & Fact-Check Ledger

> **Source of Truth**: Inspected directly from repository commit `9321683` (`v0.1.0`, 2026-12-27), `README.md`, `docs/STATUS.md`, `docs/MODEL_SUPPORT.md`, `docs/API.md`, `docs/INSTALL.md`, `docs/CASE_STUDY.md`, `configs/environment-manifest.json`, `benchmarks/REPORT.md`, raw `benchmarks/results/*.json`, Rust crates (`crates/*`), CUDA kernels (`kernels/cuda/*`), and live `target/release/ferrum.exe` captures.
> Every number, command, code excerpt, and capability claim in the launch film is verified below. Nothing is fabricated or conflated across workloads.

---

## 1. Repository Identity & Maturity

- **Product Name**: FERRUM (`v0.1.0`)
- **Repository URL**: `https://github.com/Vishallakshmikanthan/ferrum`
- **License**: Dual-licensed `MIT` / `Apache-2.0` (`270` Cargo crates audited, `0` policy violations)
- **Maturity**: Research-grade local LLM inference runtime (all Phases **P00–P11** implemented, verified, and tagged `v0.1.0`). Explicitly **not** a production replacement for vLLM, TensorRT-LLM, or SGLang.
- **Core Language Boundary**:
  - **Rust (`rustc 1.101.0`)**: Host control plane, tensor metadata, paged KV allocator, continuous scheduler, Axum HTTP/SSE server, CLI (`#![forbid(unsafe_code)]` enforced on all 8 non-CUDA workspace crates).
  - **CUDA C++ (`nvcc 13.5.79`, native `sm_120` CUBINs)**: Custom GPU kernels (`kernels/cuda/*.cu`) + dynamic `cuBLAS` / `cuBLASLt` + RAII CUDA Graphs inside `ferrum-cuda` (single-op documented `// SAFETY:` blocks).
  - **Python (`3.13+`)**: Strictly differential test oracle (`PyTorch 2.12`, `transformers 5.27.1`) and optional `openai 3.76.1` SDK client — **zero Python in the inference runtime path**.

---

## 2. Verified Hardware & Software Configuration

From `configs/environment-manifest.json` and live `ferrum doctor`:
- **OS**: Windows 11 Build `26300` (`x86_64-pc-windows-msvc`)
- **CPU / RAM**: Intel Core Ultra 7 255HX (`20` physical / `20` logical cores), `31.43 GiB` host RAM
- **GPU**: `NVIDIA GeForce RTX 5070 Laptop GPU` — Compute Capability `12.0` (`sm_120`, Blackwell), `8,123.44 MiB` (`7.93 GiB`) usable CUDA VRAM, `36` SMs, warp size `32`, `32 MiB` L2 cache, `128`-bit `12,001 MHz` GDDR7 (`384.03 GB/s` theoretical / `317.73 GB/s` empirical `float4` streaming copy bandwidth), `WDDM/Standard`
- **Driver / Toolkit**: NVIDIA Driver `616.56` (CUDA Driver API `13.4`), CUDA Toolkit `13.5.79`
- **Profilers & Sanitizer**: `nsys 2026.5.2` (verified live), `compute-sanitizer 2026.4.0.0` (verified live), `ncu 2026.4.1` (**BLOCKED**: `ERR_NVGPUCTRPERM` on non-admin Windows)

---

## 3. Supported Models & Real Tokenization Capture

- **Primary Verified Model**: `Qwen/Qwen2.5-0.5B-Instruct`
  - Pinned revision: `7ae557604adf67be50417f59c2c2f167def9a775` (Apache-2.0)
  - Safetensors weights: `988,097,824 B` (`942.32 MiB`), `290` BF16 tensors, **`494,032,768` parameters** (`494M`)
  - Architecture: `24` layers, `hidden_size = 896`, `intermediate_size = 4864`, `vocab_size = 151,936`, `14` Q heads, `2` KV heads (`GQA` group `7`, `head_dim = 64`), `rms_norm_eps = 1e-6`, `rope_theta = 1,000,000`, tied `lm_head`
  - KV cost per token: `12,288 B` (`12 KiB/token` BF16; `24 KiB/token` FP32)
  - Differential parity vs HuggingFace Transformers: `3.86e-5` max logit diff (`cosine = 1.0000000`) on GPU FP32; `cosine = 0.9999243` on BF16
- **Real Tokenization Captured from `models/qwen2.5-0.5b-instruct/tokenizer.json`**:
  - Prompt `"Explain GPU programming."` -> `['Ex', 'plain', ' GPU', ' programming', '.']` -> IDs `[840, 20772, 22670, 15473, 13]`
  - Real greedy `ferrum run` CUDA BF16 output: `"GPU programming refers to the use of graphics processing units (GPUs) to perform tasks that would be computationally intensive on a CPU..."`
  - First 10 output token IDs: `[49891, 15473, 19257, 311, 279, 990, 315, 14181, 8692, 8153]`
- **Schema-Supported (Unverified Locally)**: Compatible Qwen2 / Qwen2.5 1.5B Safetensors checkpoints
- **Explicitly Unsupported (Rejected Fail-Closed)**: Llama 3, Mistral, Gemma, Phi, MoE, VLMs, GGUF, PyTorch `.bin`/`.pt` pickle checkpoints

---

## 4. Implemented Architecture (9 Workspace Crates + Custom CUDA Kernels)

1. **Developer Interface**: `ferrum-cli` (`doctor`, `model fetch/inspect`, `run`, `serve`, `bench`) + official Python `openai` SDK client (`python/client/ferrum_client.py`)
2. **Rust API Server**: `ferrum-server` (loopback-default Axum HTTP/SSE on `127.0.0.1:8080`, `/health`, `/ready`, `/v1/models`, `/metrics`, `/v1/chat/completions`, `X-Ferrum-Tenant`, bounded `503` backpressure, `504` timeouts, RAII disconnect cancellation, Bearer auth, token-bucket rate limits)
3. **Continuous Scheduler & Paged KV**: `ferrum-scheduler` (iteration-level continuous batching, chunked prefill, tenant round-robin fairness, starvation aging) + `ferrum-kv` (generational `BlockAllocator`, `BlockTable`, refcounts, Copy-on-Write, `CompletionFence`, tenant-scoped LRU prefix cache)
4. **Transformer Execution Engine**: `ferrum-engine` (`CpuQwen2Engine`, `CudaQwen2Engine`, `QuantizedCudaQwen2Engine`, adaptive speculative decoding, KV rollback, seeded `Xoshiro256++` sampling)
5. **Model & Tokenizer**: `ferrum-model` (strict 290-tensor Safetensors validator, `tokenizers 1.0.1`, Qwen2.5 ChatML, zero remote code execution)
6. **Tensor Engine & Core**: `ferrum-tensor` (`Arc<Storage>`, zero-copy views, `Backend` trait, 8 CPU FP32 ops, INT8/INT4 packing) + `ferrum-core` (`FerrumError`, `DType`, `Shape`, `Strides`, `TensorLayout`)
7. **CUDA Execution Backend & Custom Kernels**: `ferrum-cuda` + `kernels/cuda/` (`elementwise.cu`, `reductions.cu`, `rope.cu`, `transformer.cu`, `paged_attention.cu` [v2 + Split-K FlashDecoding], `fused_ops.cu`, `gemm_tiled.cu`, `quant_gemm.cu` [fused W8A16/W4A16 GEMV], RAII `CudaGraph`/`CudaGraphExec`, `cuBLAS`/`cuBLASLt` + JSON `AutotuneCache`, NVTX3)
8. **Hardware**: NVIDIA GeForce RTX 5070 Laptop GPU (`sm_120`, 36 SMs, 8 GiB GDDR7)

---

## 5. Verified Benchmark & Verification Results (Exact Workloads Labeled)

| Metric | Verified Value | Exact Workload & Source Artifact |
| :--- | :--- | :--- |
| Model Parameters | **494,032,768 (494M)** | `Qwen/Qwen2.5-0.5B-Instruct`, 290 BF16 Safetensors (`ferrum model inspect`) |
| Test & Verification Suite | **243 Tests Passed** (`108` CPU + `122` CUDA + `13` isolated distributed), **0 Clippy warnings**, **0 `compute-sanitizer` findings**, **0 KV leaks** | `docs/STATUS.md`, `README.md` (P11 gate) |
| Split-K Paged FlashDecoding | **9.57x speedup** (`0.746 -> 0.078 ms`) | `B = 1, T = 2048` paged GQA attention (`p07_t02_optimization_bench.json`) |
| CUDA Graph Host Dispatch Collapse | **147x lower** (`3,494.8 -> 23.8 us` median) | Live `nsys 2026.5.2` trace, `340–388` nodes replayed via single `cuGraphLaunch` (`p07_baseline_profile.json`, `p07_t03_cuda_graphs_bench.json`) |
| Standalone BF16 CUDA Graph Decode (`B=1`) | **191.1 tok/s** (`5.23 ms` p50, `max_logit_diff = 0.0`) | `decode_b1_ctx128`, `Qwen2.5-0.5B` BF16, RTX 5070 (`p07_t03_cuda_graphs_bench.json`); `1.82x` vs P06 (`3.23x` at `ctx=1024`), `4.93x` vs HuggingFace Transformers 5.27 eager (`38.7 tok/s`) |
| Standalone BF16 CUDA Graph Decode (`B=8`) | **1,024.3 tok/s** (`7.81 ms` p50, `max_logit_diff = 0.0`) | `decode_b8_ctx128`, `Qwen2.5-0.5B` BF16, RTX 5070 (`p07_t03_cuda_graphs_bench.json`); `3.13x` vs HF eager (`327.2 tok/s`) |
| Live HTTP/SSE Serving (`C=1..8`) | **201.9 -> 895.2 out/s** (`6.3 ms` p50 TTFT at `C=1`, `23.3 ms` at `C=8`, `0.0%` err, `0` KV leaks) | Live `ferrum serve` + `ferrum bench` concurrency sweep, `max_tokens=32` (`p07_serve_concurrency.json`) |
| Direct CLI Generation (`ferrum run`) | **140.9 tok/s** live capture (`138.5 tok/s` P04 recorded) | `ferrum run --backend cuda --dtype bf16 --prompt "Explain GPU programming."` (live capture 2026-12-27; P04 README) |
| P04 Single-Concurrency HTTP Baseline | **10.87 ms** median TTFT | `p04_bench_sanity.json` (`C=1`, pre-P07 baseline) — later cut to **6.3 ms** in P07 (`p07_serve_concurrency.json`) |
| Continuous Batching Trace | **604.1 out/s**, **100% SLO attainment**, **33.79 req/s** goodput | Fixed 16-req heterogeneous trace, P07 Continuous (`p07_scheduling_bench.json`, `5.40x` vs P06 Sequential `111.8 out/s`) |
| Fused `W4A16` Quantized Decode (`B=1`) | **423.3 tok/s** (`1.70x` vs BF16 Graph `249.6 tok/s`, breaking ~321 tok/s BF16 DRAM wall) | `w4a16_g128_lm_w4_graph`, `B=1` (`p08_t02_quant_gpu_bench.json`). **Honest negative**: regresses to `0.75x` (`879.5 tok/s`) at `B=8` vs Tensor Core BF16! |
| Adaptive `W8A16` Speculative Decoding | **1.18x lossless** (`274.9 tok/s`, `100%` accept on technical prompt, `0` KV leaks) | `p08_speculative_bench.json`. **Honest negative**: `W4A16` draft is `0.73x–0.86x`; CPU-softmax stochastic is `0.74x–0.77x`. |
| Paged KV Utilization & Prefix Cache | **92.9%–98.1%** util (`8.1x–16.2x` concurrency capacity in `512 MiB`), **1.42x** prefill speedup | `p05_paged_kv_bench.json` (`86%` shared prefix, `0` cross-tenant hits) |
| Blackwell Native `FP8` / `NVFP4` Micro-Probes | **94.52 TFLOPS** (`FP8 E4M3`) / **129.06 TFLOPS** (`NVFP4 E2M1`) | Live `sm_120` `cuBLASLt` microbenchmark probes only — **not yet wired into Qwen2 model path** |

---

## 6. Implemented vs Experimental vs Planned / Blocked Status (Critical for Scene 09)

### Shipped in `v0.1.0` Stable Runtime (P00–P08)
- Paged KV-cache management (`ferrum-kv`, generational allocator, CoW, event-safe reclaim)
- Tenant-scoped Automatic Prefix Caching (`X-Ferrum-Tenant`, LRU eviction, exact collision check)
- Iteration-level Continuous Batching & Chunked Prefill (`ferrum-scheduler`, ragged paged CUDA kernels)
- Vertical Kernel Fusion, Warp-Coop Split-K FlashDecoding, `cuBLASLt` Autotuning, Fixed-Bucket `[1,2,4,8]` Decode CUDA Graphs
- Weight-Only `W8A16` / `W4A16` Quantization & Lossless Adaptive `W8A16` Speculative Decoding

### Verified Isolated Alpha Research (Excluded from Stable Build, P09–P10)
- **Native CUDA Rust (`experiments/cuda-rust/`)**: `cuda-oxide v0.5.0` (matches CUDA C++ within `0.1%–2%`, `341.2 GB/s` RMSNorm), `cutile-rs` (`0` unsafe, `343.8 GB/s` `vector_add`, honest `1.38x–3.97x` slower RMSNorm), live **Lean 4 `v4.33.1` `#[verify]`** compile-time proofs (`0 sorryAx`, `0` PTX `trap;` blocks).
- **Disaggregated P/D Protocol & Routing (`experiments/distributed/`)**: Loopback TCP `FKVT`/`FAKV` KV transfer with SHA-256 & cancellation (`0` KV leaks), circuit breakers, `IdempotencyLedger`, labeled `3P+3D` discrete-event simulation (`2.62x` simulated prefix hit rate).

### Planned / Hardware-Gated Next Frontier (NOT YET IMPLEMENTED / BLOCKED)
- **Real Multi-GPU Disaggregated Serving, NVIDIA NIXL RDMA & NCCL Tensor Parallelism**: **BLOCKED** on single-GPU Windows (`1` GPU, `nccl=False`, `0` RDMA HCAs) — target for Linux multi-GPU clusters.
- **Native Blackwell FP8 / NVFP4 Model Execution & Batch-Adaptive Quantization Routing**: Probed via `cuBLASLt`, not yet integrated into the Qwen2 forward pass.
- **Broader Model Families & Large Checkpoints**: Llama 3, Mistral, Gemma, 7B+ multi-shard models.
- **Verified Linux Docker GPU Container, `ncu` Hardware Counter Profiling & `cute-rs` CUTLASS Backend**: Currently **BLOCKED** on local Windows host.
- **Known Open Issue**: Parallel `cublasLtCreate` in one process can return `CUBLAS_STATUS_NOT_INITIALIZED` (serialized via `CUBLASLT_TEST_LOCK` in tests).
