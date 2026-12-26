# FERRUM Project Status

Last updated: 2026-12-26  
Current phase: **P03 — Real transformer inference** (STOPPED AT P03 GATE FOR OWNER REVIEW)

## Verified Baseline Environment
Recorded live in [configs/environment-manifest.json](../configs/environment-manifest.json):
- **OS**: Windows 11 Build 26300 (`x86_64-pc-windows-msvc`)
- **CPU / RAM**: Intel Core Ultra 7 255HX (20 physical / 20 logical cores), 31.43 GiB RAM
- **Rust**: `rustc 1.101.0`, `cargo 1.101.0`, `rustfmt 1.12.0-stable`, `clippy 0.1.101` (pinned in [rust-toolchain.toml](../rust-toolchain.toml))
- **Host C++ / Build**: MSVC `cl.exe 19.51.36248` (Visual Studio Build Tools 2026), Windows SDK `10.0.26100.0`, CMake `4.5.2`
- **GPU**: `NVIDIA GeForce RTX 5070 Laptop GPU` — Compute Capability `12.0` (`sm_120`), `8123.44 MiB` (`7.93 GiB`) usable CUDA VRAM, `36` SMs, warp size `32`, `32 MiB` L2 cache, WDDM driver model
- **NVIDIA Driver / CUDA**: Driver `616.56` (CUDA Driver API `13.4` / `13040`), CUDA Toolkit `13.5.79` (`nvcc` compiling native `sm_120` CUBINs + `cublas64_13.dll`)
- **Sanitizer / Oracle**: `compute-sanitizer 2026.4.0.0`, PyTorch `2.12.0.dev20260408+cu128`, HuggingFace `transformers 5.27.1` (Python `3.13.14`)
- **Pinned Model (local gitignored `models/`)**: `Qwen/Qwen2.5-0.5B-Instruct`, rev `7ae557604adf67be50417f59c2c2f167def9a775`, **Apache-2.0**, `988,097,824` B `model.safetensors` (`494,032,768` params, `290` BF16 tensors, SHA-256 `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`)

## Phase Gate Summary

| Phase | Gate Status | Summary |
| :--- | :--- | :--- |
| **P00** — Environment & Reproducibility | **PASSED** (owner approved) | Hardware probe, Cargo workspace, `ferrum doctor --json`, live RTX 5070 Driver API manifest, CPU CI. |
| **P01** — Tensor & Rust Fundamentals | **PASSED** (owner approved) | Checked shapes/strides/overflow, RAII `CpuBuffer`/`Arc<Storage>`, 8 CPU reference ops, 200-case live PyTorch differential tests, object-safe `Backend` trait + `CpuBackend`. |
| **P02** — CUDA Execution Layer | **PASSED** (owner approved) | Primary context, streams/events, RAII device & pinned buffers, event-safe memory pool, 7 custom `sm_120` CUBIN kernels, dynamic `cuBLAS` 2-D/batched GEMM, dual timing, **0 memcheck/racecheck findings**. |
| **P03** — Real Transformer Inference | **PASSED** (awaiting owner review) | Zero-`unsafe` `ferrum-model` & `ferrum-engine`, strict 290-tensor Safetensors validator, `tokenizers 1.0.1` + Qwen2.5 ChatML, CPU FP32 + GPU `F32`/`BF16`/`F16` (`cublasGemmEx` FP32-accum + tiled online-softmax causal GQA attention), contiguous KV cache, greedy + seeded top-k/top-p sampling, up to `111.8 tok/s` local zero-PyTorch BF16 decode, **0 sanitizer errors/leaks/hazards**, and verified layer/logit/greedy parity vs HuggingFace Transformers. |

## P03 Gate Checklist

| Requirement | Status | Evidence |
| :--- | :--- | :--- |
| Load pinned Safetensors weights & tokenizer with strict name/shape/dtype validation, zero remote code execution, recorded license & download size | **PASS** | `ferrum-model` (7/7 unit tests) + `real_qwen2_5_schema_tokenizer_and_chat_template_when_local_model_present` (290 BF16 tensors, `494,032,768` params, Apache-2.0, SHA-256 verified) |
| Full Qwen2 forward pass (embeddings, RMSNorm, Q/K/V + biases, GQA, RoPE, causal attention, O-proj, SwiGLU MLP, residuals, tied LM head) on CPU FP32 and GPU FP32/FP16/BF16 with FP32 accumulation | **PASS** | `p03_transformer_kernels_and_gemm_ex_match_cpu_in_f32_f16_bf16` (including multi-tile `270 > 256` online-softmax attention) + `cuda_f32_bf16_and_f16_match_cpu_reference_and_kv_decode_equivalence` |
| Prefill + single-token decode with contiguous KV cache, greedy & seeded temperature/top-k/top-p sampling, EOS & max-token stopping | **PASS** | `cpu_prefill_matches_incremental_kv_cached_decode_and_handles_stopping`, 4 `ferrum-engine` unit tests, standalone `qwen_eval.exe` greedy (`EosToken(151645)`, `111.78 tok/s`) & seeded sampling (`84.06 tok/s`) |
| Layer-by-layer (0..23), full 151,936-logit, tokenization, and greedy-generation comparison vs HuggingFace Transformers on pinned revision | **PASS** | `python/oracle/p03_oracle.py` -> 4/4 exact tokenization match; `cuda-f32` `3.86e-5` max logit diff (`cosine = 1.0000000`), `cpu-f32` `1.03e-4` (`1.0000000`), `cuda-f16` `5.03e-2` (`0.9999963`), `cuda-bf16` `2.61e-1` (`0.9999243`); 100% greedy match on all non-tie fixtures & documented BF16 near-tie margin `0.0435` ([p03_qwen2_verification_summary.json](../tests/fixtures/p03_qwen2_verification_summary.json)) |
| NVIDIA `compute-sanitizer` (`memcheck --leak-check full` & `racecheck`) on all new P03 CUDA kernels & `CudaQwen2Engine` | **PASS** | **0 bytes leaked, 0 errors, 0 shared-memory hazards** across all 4 sanitizer runs |
| CPU build stays 100% `unsafe`-free (`ferrum-core`, `ferrum-tensor`, `ferrum-model`, `ferrum-engine`, `ferrum-cli`) and passes CI checks with 0 warnings | **PASS** | `cargo clippy -- -D warnings` exit `0` (CPU & CUDA); `54` CPU tests & `59` CUDA tests passed |
| Owner review and explanation in own words before P04 | **PENDING** | Awaiting owner review at P03 gate |

## Resolved & Open Engineering Notes
- **Resolved in P03**: Upgraded cleanly to pure-Rust `tokenizers 1.0.1` (`convert` + `regex` features, zero C `onig`), verified `cublasGemmEx` constants directly against CUDA 13.5 headers, documented BF16 7-bit mantissa behavior on near-tie `0.0435` logit margin, and eliminated all Cargo unused-optional-dependency warnings in CPU builds.
- **Open for P04**: Wire `ferrum model`, `ferrum run`, `ferrum serve`, and `ferrum bench` into `ferrum-cli`, build the loopback-default Axum HTTP/SSE OpenAI-compatible subset server (`ferrum-server`) with bounded channels, timeouts, disconnect cancellation, optional auth/rate-limits, and add a Python HTTP client example.

## Next Approved Milestone
After owner review of P03: **P04 — Usable developer product** (`ferrum-cli` subcommands, `ferrum-server` Axum HTTP/SSE API, cancellation/backpressure, and Python OpenAI-compatible client integration tests).
