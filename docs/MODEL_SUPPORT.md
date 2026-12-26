# FERRUM Model Support Table and Known Limitations

FERRUM strictly validates model architecture, tensor names, shapes, dtypes, and tokenizer metadata before loading. Unsupported model families or malformed checkpoints are rejected with typed `FerrumError` responses rather than guessed or silently truncated.

## 1. Model Support Matrix

| Model / Family | Revision / Provenance | License | CPU FP32 | CUDA FP32 | CUDA FP16 / BF16 | Weight-Only `W8A16` / `W4A16` | Verification Status |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`Qwen/Qwen2.5-0.5B-Instruct`** | `7ae557604adf67be50417f59c2c2f167def9a775` (`988,097,824` B, `290` BF16 tensors, `494,032,768` params) | Apache-2.0 | **Verified** | **Verified** (`3.86e-5` max logit diff vs HF FP32) | **Verified** (`BF16` cosine `0.9999243` vs HF; `191.1 tok/s` B=1, `1,024.3 tok/s` B=8 CUDA Graphs) | **Verified** (`W4A16` `423.3 tok/s` B=1; `W8A16` PPL `103.51`, `W4 G64` PPL `131.29`) | **Primary verified model** (differential logits, greedy tokens, serving, sanitizer) |
| **Synthetic Qwen2 Test Fixtures** (`ferrum-model::fixture`) | Deterministic PRNG checkpoints (`L=2`, `GQA=4/2`, `D=4`, `vocab=32`) | MIT / Apache-2.0 | **Verified** | **Verified** | **Verified** | **Verified** | Runs in CI & offline unit/integration/fuzz/stress tests |
| Compatible Qwen2 / Qwen2.5 `1.5B` checkpoints (`Qwen2ForCausalLM`, GQA, QKV bias, SwiGLU, half-split RoPE, single or sharded Safetensors) | User-pinned SHA | Check upstream license | **Schema-supported (Unverified locally)** | **Schema-supported (Unverified locally)** | **Schema-supported (Unverified locally)** | **Schema-supported (Unverified locally)** | Loader supports sharded Safetensors + untied `lm_head`, but **not benchmarked on this 8 GB laptop** |
| Llama 3, Mistral, Gemma, Phi, MoE models, Vision-Language models, GGUF, PyTorch `.bin`/`.pt` pickle files | — | — | **Rejected** | **Rejected** | **Rejected** | **Rejected** | Explicitly unsupported; rejected fail-closed with typed errors |

## 2. Precision & Hardware Support

| Capability | Status | Notes |
| :--- | :--- | :--- |
| CPU Reference (`F32` native, `F16`/`Bf16` via `CpuBackend`) | **Supported & Verified** | `#![forbid(unsafe_code)]`, 200/200 randomized PyTorch differential cases pass. |
| CUDA `F32`, `F16`, `Bf16` (`sm_120` native CUBIN + dynamic `cuBLAS` / `cuBLASLt`) | **Supported & Verified** | Verified on RTX 5070 Laptop GPU (`8,123 MiB` usable VRAM, CUDA `13.5`, Driver `616.56`) with `0` `compute-sanitizer` memcheck/racecheck findings. |
| Weight-Only `INT8` (`W8A16`) & Groupwise `INT4` (`W4A16`, `G=64/128`) | **Supported & Verified** | Custom fused dequant-GEMV CUDA kernels; wins at `M = 1` (`1.70x` E2E), honest crossover loss at `M >= 8` vs BF16 Tensor Core `cuBLAS`. |
| Blackwell Native `FP8 E4M3` & `NVFP4 E2M1` (`cuBLASLt`) | **Probed Only (Not in Model Path)** | Microbenchmark probes verified live on `sm_120` (`94.52` / `129.06 TFLOPS`), not wired into the Qwen2 forward pass. |
| Speculative Decoding (`Greedy` & Exact `StochasticRejection`) | **Verified (Research Feature)** | `W8A16` adaptive draft reaches `1.18x` (`274.9 tok/s`) lossless on `B = 1`; `W4A16` draft (`0.73x–0.86x`) and stochastic CPU-softmax path (`0.74x–0.77x`) are honest negatives. |

## 3. Known Limitations, Open Issues & Blocked Items (Honest Ledger)

| Area | Status | Concrete Technical Detail |
| :--- | :--- | :--- |
| **Open Bug: Parallel `cublasLtCreate` in single process** | **Known Issue (Workaround in tests)** | Running `p07_t02` and `p08_t02` GPU tests concurrently in one process returns `CUBLAS_STATUS_NOT_INITIALIZED` ~80% of runs; each test passes alone. Serialized with `CUBLASLT_TEST_LOCK` in `crates/ferrum-cuda/tests/gpu_ops.rs`. Do not construct two `CuBlasLtHandle` instances concurrently from parallel threads. |
| **Nsight Compute (`ncu`) Hardware Counters** | **BLOCKED (Windows Permissions)** | `ncu 2026.4.1` returns `ERR_NVGPUCTRPERM` in non-admin Windows sessions; `nsys 2026.5.2` + NVTX3 + empirical `float4` bandwidth ceiling are verified instead. |
| **Docker GPU Container Build** | **BLOCKED (Omitted)** | Local Docker daemon (`dockerDesktopLinuxEngine`) offline; GPU Dockerfile omitted rather than shipping an untested container. |
| **OpenAI Triton Kernel Comparison** | **BLOCKED (Windows Py 3.13)** | `triton` raises `ModuleNotFoundError` on native Windows Python 3.13; external comparison covers PyTorch `2.12.0+cu128` + HuggingFace `transformers 5.27.1`. |
| **Experimental Native CUDA Rust (`experiments/cuda-rust/`)** | **Alpha / Isolated (`cute-rs` BLOCKED)** | `cutile-rs` & `cuda-oxide v0.5.0` + Lean 4 `#[verify]` are early alpha software excluded from stable builds; `cute-rs-preview` `libCutlassCompiler 4.8.1` is Linux-only (**BLOCKED** on Windows). |
| **Multi-GPU, NIXL & NCCL Tensor Parallel (`experiments/distributed/`)** | **BLOCKED (1-GPU Windows Host)** | Host has `1` GPU (`RTX 5070 Laptop`), Windows OS (`nccl = False`, `nixl = False`, `0` RDMA HCAs). P10 validates loopback TCP transfer and labeled discrete-event simulation only — zero multi-GPU/RDMA speedup claimed. |
| **BF16 Speculative Batch Non-Associativity** | **Documented Numerical Bound** | On BF16 near-tie tokens, `M = 1` decode and `M = K + 1` verification GEMMs reduce in different order, causing divergence on 1 prompt after token 10. FP32 speculative tests match `100%`. |
| **OpenAI API Compatibility** | **Documented Subset Only** | Tools/function calling, structured `response_format`, `logprobs`, `logit_bias`, `stop` sequences, `n > 1`, and non-zero penalties are explicitly rejected (`400 Bad Request`). See [docs/API.md](API.md). |
| **Production Readiness** | **Research-Grade Only** | Built as a single-node learning and systems-engineering runtime; lacks multi-key RBAC, built-in TLS termination, LoRA hot-swapping, and multi-node GPU cluster orchestration. |
