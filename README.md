# FERRUM

A research-grade local LLM inference runtime built from first principles in **Rust** (host control plane, safety, scheduling, serving) and **CUDA C++** (custom GPU kernels), with **Python** used strictly as a differential test oracle and optional client.

> **Current Maturity**: Phases **P00 (Environment)** through **P11 (Release & Recruitment Evidence)** are implemented and verified (`108` CPU tests, `122` CUDA tests, `13` isolated P10 distributed tests, `0` Clippy warnings, `0` `compute-sanitizer` findings, `0` KV leaks), stopped at the final **P11 Release Gate** awaiting owner fresh-checkout reproduction and explicit approval before tagging `v0.1.0`. Read the script-generated [benchmarks/REPORT.md](benchmarks/REPORT.md), [docs/CASE_STUDY.md](docs/CASE_STUDY.md), [docs/THREAT_MODEL.md](docs/THREAT_MODEL.md), [docs/MODEL_SUPPORT.md](docs/MODEL_SUPPORT.md), [docs/INSTALL.md](docs/INSTALL.md), and [docs/INTERVIEW_GUIDE.md](docs/INTERVIEW_GUIDE.md). FERRUM is a research-grade local runtime (not a production replacement for vLLM) serving concurrent multi-tenant OpenAI-compatible HTTP/SSE clients on pinned `Qwen/Qwen2.5-0.5B-Instruct` (`BF16`) with vertical kernel fusion, warp-cooperative Split-K FlashDecoding (`9.57x` at `B=1, T=2048`), `cuBLASLt` autotuning, fixed-bucket `[1, 2, 4, 8]` decode CUDA Graphs (`191.1 tok/s` `B=1`, `1,024.3 tok/s` `B=8`, `4.93x` vs HuggingFace eager, `147x` lower host dispatch on `nsys`), continuous batching + chunked prefill (`895.2 out/s` live HTTP/SSE at `C=8`, `0.0%` errors), weight-only `W4A16` decode (`423.3 tok/s` `B=1`; honest negative at `B=8`), lossless adaptive `W8A16` speculative decoding (`1.18x`), isolated P09 native CUDA Rust (`experiments/cuda-rust/`), and isolated P10 disaggregated loopback TCP / routing research (`experiments/distributed/`, with real multi-GPU/NIXL/NCCL honestly marked **BLOCKED** on single-GPU Windows).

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
| **P09** | Experimental native CUDA Rust (`cutile-rs`, `cuda-oxide v0.5.0`, Lean 4 `#[verify]` preview) isolated under `experiments/cuda-rust/` | **Implemented & Verified** (Alpha / Isolated) | Strictly excluded from stable build (`exclude = ["experiments"]`); `cuda-oxide` matches CUDA C++ within `0.1%–2%` (`341.2` vs `340.7 GB/s` DRAM `RMSNorm`); `cutile-rs` (`0` unsafe) `343.8 GB/s` `vector_add` / honest `1.38x–3.97x` slower `RMSNorm` + `167–334 ms` cold JIT; Lean 4 `v4.33.1` positive proofs (`0` PTX `trap;`) & compile-fail bug rejections; `6/6` sanitizer runs `0` findings; `cute-rs` CUTLASS compiler honestly **BLOCKED** on Windows. Not production-ready. |
| **P10** | Disaggregated P/D loopback TCP KV transfer, cache-aware routing, health/retries/idempotency, labeled multi-worker simulation, multi-GPU/NIXL/NCCL audit (`experiments/distributed/`) | **Implemented & Verified** (T03 Hardware **BLOCKED**) | Strictly isolated `#![forbid(unsafe_code)]` workspace (`13/13` tests, `0` KV leaks); bit-for-bit greedy & seeded parity across independent physical block IDs; loopback TCP KV microbenchmark (`0.87 ms` @ `0.75 MiB` -> `22.23 ms` @ `12 MiB`, CPU loopback only); live failover + `IdempotencyLedger` + labeled `3P+3D` DES simulation (`2.62x` simulated prefix hit rate); real two-GPU, NIXL & NCCL TP honestly **BLOCKED** on single-GPU Windows (`p10_t03_hardware_audit.json`). |
| **P11** | Release hardening, threat model, licenses/NOTICE, script-generated report & CSV, fuzz/stress suites, CPU+GPU CI, case study, interview guide, live demo (`scripts/demo.ps1`) | **Implemented & Verified** (Tag `v0.1.0` Withheld Pending Owner Gate) | `LICENSE-MIT`, `LICENSE-APACHE`, `NOTICE` (`270` crates audited, `0` policy violations), `docs/{INSTALL,MODEL_SUPPORT,THREAT_MODEL,CASE_STUDY,INTERVIEW_GUIDE,RELEASE_CHECKLIST}.md`, `benchmarks/REPORT.md` + `p11_summary_metrics.csv`, deterministic Safetensors/JSON fuzz (`parser_fuzz`, `protocol_fuzz` — caught real `usize::MAX` config overflow bug!), `128`-req `stress_scheduler` (`0` leaks), live RTX 5070 `scripts/demo.ps1` PASS. |

## Quick Start (Available Commands in P00–P11)

```powershell
# 1. Run all CPU checks (format, lint, 108 CPU tests incl. parser fuzz & 128-req scheduler stress)
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --locked

# 2. Run live RTX 5070 CUDA checks (lint + 122 CUDA tests)
cargo clippy --workspace --all-targets --features ferrum-cli/cuda -- -D warnings
cargo test --workspace --features ferrum-cli/cuda --locked

# 2b. Run one-command live RTX 5070 end-to-end demo (doctor -> inspect -> run -> serve -> OpenAI SDK -> bench -> 0 KV leaks)
powershell -ExecutionPolicy Bypass -File scripts/demo.ps1

# 2c. Regenerate consolidated benchmark report (MD + CSV) & dependency/license/unsafe policy audit
py -3.13 scripts/generate_benchmark_report.py
py -3.13 scripts/dependency_audit.py --strict --output benchmarks/results/p11_dependency_audit.json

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

# 4c. Run isolated P09 experimental native CUDA Rust benchmarks & Lean 4 proofs (see experiments/cuda-rust/README.md)
cargo run --release --locked -p ferrum-cuda --features cuda --example p09_cpp_baseline -- --output benchmarks/results/p09_cpp_baseline.json

# 4d. Run isolated P10 distributed inference research tests, loopback TCP bench, labeled simulator & hardware audit (see experiments/distributed/README.md)
Push-Location experiments/distributed
cargo test --locked
cargo run --release --locked --bin p10_t01_bench -- --output ../../benchmarks/results/p10_t01_loopback_tcp_kv_bench.json
cargo run --release --locked --bin p10_t02_sim -- --output ../../benchmarks/results/p10_t02_routing_simulation.json
cargo run --release --locked --bin p10_t03_audit -- --output ../../benchmarks/results/p10_t03_hardware_audit.json
Pop-Location

# 5. Serve concurrent OpenAI-compatible HTTP/SSE locally on 127.0.0.1:8080 (with P07 fusion + Split-K + CUDA Graphs active)
cargo build --release --locked -p ferrum-cli --features cuda
.\target\release\ferrum.exe serve --model models/qwen2.5-0.5b-instruct --backend cuda --dtype bf16 --block-size 16 --kv-blocks 512 --max-active 8 --max-batch-tokens 256 --prefill-chunk-size 64 --port 8080

# 6. Sweep live HTTP/SSE concurrency (C = 1, 2, 4, 8) against the running server
.\target\release\ferrum.exe bench --url http://127.0.0.1:8080 --model ferrum-local --concurrency 1,2,4,8 --requests-per-level 8 --max-tokens 32 --output benchmarks/results/p07_serve_concurrency.json
```

## Documentation and Learning Path
- [docs/INSTALL.md](docs/INSTALL.md) — Fresh-checkout reproducible installation (CPU & CUDA) and verified CLI reference.
- [docs/API.md](docs/API.md) — Documented OpenAI-compatible HTTP/SSE subset, `X-Ferrum-Tenant`, continuous batching defaults, `curl` & Python `openai` SDK examples.
- [docs/MODEL_SUPPORT.md](docs/MODEL_SUPPORT.md) — Verified model/precision matrix and honest Known Limitations ledger.
- [docs/THREAT_MODEL.md](docs/THREAT_MODEL.md) — STRIDE threat model, trust boundaries, concrete mitigations, and residual risks.
- [benchmarks/REPORT.md](benchmarks/REPORT.md) — Script-generated consolidated benchmark report + [p11_summary_metrics.csv](benchmarks/results/p11_summary_metrics.csv).
- [docs/CASE_STUDY.md](docs/CASE_STUDY.md) — Engineering case study (profiler-proven bottleneck, 3 failed/negative approaches, measured speedups, and trade-offs).
- [docs/INTERVIEW_GUIDE.md](docs/INTERVIEW_GUIDE.md) — Technical systems Q&A and 10-minute owner-led live demo runbook.
- [docs/RELEASE_CHECKLIST.md](docs/RELEASE_CHECKLIST.md) — Owner fresh-checkout verification checklist and pre-tag `v0.1.0` release gate.
- [docs/STATUS.md](docs/STATUS.md) — Current milestone status, gate checklists, and known warnings.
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
- P09: [P09-T01](docs/learning/P09-T01-cuda-rust-releases-toolchain-and-hello-kernels.md), [P09-T02](docs/learning/P09-T02-rmsnorm-port-and-cuda-cpp-comparison.md), [P09-T03](docs/learning/P09-T03-lean-verification-and-cute-rs-preview.md)
- P10: [P10-T01](docs/learning/P10-T01-disaggregated-prefill-decode-and-tcp-kv-transfer.md), [P10-T02](docs/learning/P10-T02-cache-aware-routing-health-retries-and-simulation.md), [P10-T03](docs/learning/P10-T03-multi-gpu-nixl-nccl-readiness-and-p10-gate.md)
- P11: [P11-T01](docs/learning/P11-T01-release-docs-threat-model-license-and-limitations.md), [P11-T02](docs/learning/P11-T02-benchmark-report-ci-dependency-audit-fuzzing-and-stress.md), [P11-T03](docs/learning/P11-T03-case-study-interview-guide-and-release-gate.md)
- [GLOSSARY.md](docs/learning/GLOSSARY.md), [ARCHITECTURE.md](docs/learning/ARCHITECTURE.md), [benchmarks/MANIFEST.md](benchmarks/MANIFEST.md)
- ADRs: [0001](docs/adr/0001-p00-workspace-and-dynamic-cuda-driver-probe.md), [0002](docs/adr/0002-p01-tensor-storage-and-backend-trait.md), [0003](docs/adr/0003-p02-cuda-primary-context-cubin-and-memory-pool.md), [0004](docs/adr/0004-p03-qwen2-safetensors-tiled-online-softmax-and-mixed-precision.md), [0005](docs/adr/0005-p04-dedicated-worker-bounded-channels-and-openai-subset.md), [0006](docs/adr/0006-p05-paged-kv-block-allocator-attention-and-prefix-cache.md), [0007](docs/adr/0007-p06-ragged-batched-paged-attention-continuous-scheduler-and-chunked-prefill.md), [0008](docs/adr/0008-p07-hardware-aware-optimization-fusion-cublaslt-and-cuda-graphs.md), [0009](docs/adr/0009-p08-quantization-blackwell-fp8-nvfp4-and-speculative-decoding.md), [0010](docs/adr/0010-p09-experimental-cuda-rust-isolation-and-verification.md), [0011](docs/adr/0011-p10-disaggregated-kv-transfer-routing-and-multi-gpu-blockers.md), [0012](docs/adr/0012-p11-release-hardening-threat-model-and-verification-gate.md)

## License & Attribution
Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE) (see [NOTICE](NOTICE) for third-party crate, pinned model, and NVIDIA tooling notices).
