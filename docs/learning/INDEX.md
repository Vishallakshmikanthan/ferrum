# FERRUM Learning Index

This index tracks every phase, task lesson, architecture reference, and decision record in FERRUM.

## Reference Documents
- [Cumulative Glossary](GLOSSARY.md)
- [Cumulative Architecture Map](ARCHITECTURE.md)
- [Project Status and Phase Gates](../STATUS.md)
- [Documented OpenAI-Compatible API Subset](../API.md)
- [Reproducible Installation & Verified CLI Reference](../INSTALL.md)
- [Model Support Table & Known Limitations](../MODEL_SUPPORT.md)
- [STRIDE Threat Model](../THREAT_MODEL.md)
- [Engineering Case Study](../CASE_STUDY.md)
- [Technical Interview Guide & Owner-Led Demo](../INTERVIEW_GUIDE.md)
- [v0.1.0 Pre-Tag Release Checklist](../RELEASE_CHECKLIST.md)
- [Consolidated Benchmark Report (Script-Generated)](../../benchmarks/REPORT.md)
- [Benchmark Manifest](../../benchmarks/MANIFEST.md)
- [ADR 0001: Workspace Layout and Dynamic CUDA Driver API Probing](../adr/0001-p00-workspace-and-dynamic-cuda-driver-probe.md)
- [ADR 0002: Tensor Storage Ownership, Contiguous-First Layout, and Backend Trait](../adr/0002-p01-tensor-storage-and-backend-trait.md)
- [ADR 0003: CUDA Primary Context, Native CUBIN Compilation, Dynamic cuBLAS, and Event-Safe Memory Pool](../adr/0003-p02-cuda-primary-context-cubin-and-memory-pool.md)
- [ADR 0004: Qwen2 Safetensors Loading, Tiled Online-Softmax GQA Attention, and Mixed-Precision GPU Execution](../adr/0004-p03-qwen2-safetensors-tiled-online-softmax-and-mixed-precision.md)
- [ADR 0005: Dedicated Inference Worker Thread, Bounded Backpressure Channels, Fail-Closed Security, and Documented OpenAI Subset](../adr/0005-p04-dedicated-worker-bounded-channels-and-openai-subset.md)
- [ADR 0006: Safe Paged KV Control Plane, Custom Paged GQA Attention Kernels, Tenant-Scoped Prefix Caching, and Deferred CPU Offload](../adr/0006-p05-paged-kv-block-allocator-attention-and-prefix-cache.md)
- [ADR 0007: Ragged Batched Paged Attention, Continuous Scheduler, Chunked Prefill, and Multi-Tenant Fair Queueing](../adr/0007-p06-ragged-batched-paged-attention-continuous-scheduler-and-chunked-prefill.md)
- [ADR 0008: NVTX3 Profiling, Kernel Fusion, Split-K Paged Attention, `cuBLASLt` Autotuning, and Decode CUDA Graphs](../adr/0008-p07-hardware-aware-optimization-fusion-cublaslt-and-cuda-graphs.md)
- [ADR 0009: Weight-Only Quantization, Fused Dequant GEMM, Blackwell FP8/NVFP4 Probes, and Speculative Decoding](../adr/0009-p08-quantization-blackwell-fp8-nvfp4-and-speculative-decoding.md)
- [ADR 0010: Isolating Experimental Native CUDA Rust (`cutile-rs`, `cuda-oxide`, Lean 4 Preview) from FERRUM's Stable Runtime](../adr/0010-p09-experimental-cuda-rust-isolation-and-verification.md)
- [ADR 0011: Isolating Phase P10 Disaggregated Inference Research, 2-Step Versioned KV Protocol, and Honest Multi-GPU/NIXL/NCCL Gate](../adr/0011-p10-disaggregated-kv-transfer-routing-and-multi-gpu-blockers.md)
- [ADR 0012: Release Hardening, In-Repo Deterministic Fuzz/Stress Gates, Automated Benchmark Reporting, and Owner Tag Gate](../adr/0012-p11-release-hardening-threat-model-and-verification-gate.md)

## Progress Table

| Phase | Task | Topic | Lesson | Status | Gate Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| P00 | T01 | Environment and hardware probe | [P00-T01](P00-T01-environment-and-hardware-probe.md) | verified | Passed (approved by owner) |
| P00 | T02 | Workspace, doctor CLI, and manifest | [P00-T02](P00-T02-workspace-doctor-and-manifest.md) | verified | Passed (approved by owner) |
| P01 | T01 | Tensor metadata and CPU buffers | [P01-T01](P01-T01-tensor-metadata-and-cpu-buffers.md) | verified | Passed (approved by owner) |
| P01 | T02 | CPU reference ops and PyTorch differential tests | [P01-T02](P01-T02-cpu-reference-ops-and-pytorch-differential-tests.md) | verified | Passed (approved by owner) |
| P01 | T03 | Backend trait and typed device/dtype dispatch | [P01-T03](P01-T03-backend-trait-and-typed-dispatch.md) | verified | Passed (approved by owner) |
| P02 | T01 | CUDA context, memory, streams, events, and vector add | [P02-T01](P02-T01-cuda-context-memory-streams-and-vector-add.md) | verified | Passed (approved by owner) |
| P02 | T02 | CUDA reduction, stable softmax, and RMSNorm kernels | [P02-T02](P02-T02-cuda-reduction-softmax-and-rmsnorm.md) | verified | Passed (approved by owner) |
| P02 | T03 | CUDA RoPE, fused SiLU-mul, residual add, and cuBLAS GEMM | [P02-T03](P02-T03-cuda-rope-silu-mul-residual-add-and-cublas-gemm.md) | verified | Passed (approved by owner) |
| P02 | T04 | Pinned buffers, event-safe memory pool, timing, and sanitizer | [P02-T04](P02-T04-pinned-memory-pool-events-timing-and-sanitizer.md) | verified | Passed (approved by owner) |
| P03 | T01 | Pinned Safetensors weights, tokenizer, and Qwen2 schema | [P03-T01](P03-T01-safetensors-weights-tokenizer-and-qwen2-schema.md) | verified | Passed (approved by owner) |
| P03 | T02 | Qwen2 forward pass (CPU FP32 & GPU FP32/FP16/BF16) | [P03-T02](P03-T02-qwen2-forward-pass-cpu-fp32-and-gpu-fp16-bf16.md) | verified | Passed (approved by owner) |
| P03 | T03 | Prefill, single-token decode, contiguous KV cache, and sampling | [P03-T03](P03-T03-prefill-decode-contiguous-kv-cache-and-sampling.md) | verified | Passed (approved by owner) |
| P03 | T04 | HuggingFace Transformers differential verification & P03 gate | [P03-T04](P03-T04-transformers-differential-verification-and-p03-gate.md) | verified | Passed (approved by owner) |
| P04 | T01 | Developer CLI (`doctor`, `model`, `run`, `serve`, `bench`) & offline models | [P04-T01](P04-T01-developer-cli-and-offline-model-management.md) | verified | Passed (approved by owner) |
| P04 | T02 | Axum HTTP/SSE server & documented OpenAI-compatible subset API | [P04-T02](P04-T02-axum-http-sse-openai-subset-api.md) | verified | Passed (approved by owner) |
| P04 | T03 | Bounded channels, timeouts, disconnect cancellation, auth, rate limits & clients | [P04-T03](P04-T03-backpressure-cancellation-auth-rate-limits-and-clients.md) | verified | Passed (approved by owner) |
| P05 | T01 | KV cache memory derivation and fragmentation modeling | [P05-T01](P05-T01-kv-memory-math-and-fragmentation.md) | verified | Passed (approved by owner) |
| P05 | T02 | Block allocator, block tables, generation IDs, refcounts, CoW & event reclaim | [P05-T02](P05-T02-block-allocator-tables-cow-and-event-reclaim.md) | verified | Passed (approved by owner) |
| P05 | T03 | Custom CUDA paged attention kernel and paged KV engine integration | [P05-T03](P05-T03-paged-attention-kernel-and-engine-integration.md) | verified | Passed (approved by owner) |
| P05 | T04 | Tenant-scoped prefix cache, LRU eviction, metrics & offload cost analysis | [P05-T04](P05-T04-tenant-prefix-cache-lru-eviction-and-metrics.md) | verified | Passed (approved by owner) |
| P06 | T01 | Iteration-level continuous batching, sequence state machine, budgets & ragged paged kernels | [P06-T01](P06-T01-iteration-level-continuous-batching-and-budgets.md) | verified | Passed (approved by owner) |
| P06 | T02 | Chunked prefill, fair multi-tenant queueing, starvation aging, cancellation & backpressure | [P06-T02](P06-T02-chunked-prefill-fair-queueing-cancellation-and-backpressure.md) | verified | Passed (approved by owner) |
| P06 | T03 | Fixed-trace comparison (`Sequential` vs `StaticBatch` vs `Continuous`), SLO goodput & concurrency sweep | [P06-T03](P06-T03-fixed-trace-scheduling-comparison-and-slo-goodput.md) | verified | Passed (approved by owner) |
| P07 | T01 | Nsight Systems/Compute profiling, NVTX3 instrumentation & Roofline analysis | [P07-T01](P07-T01-profiling-nvtx-and-roofline-analysis.md) | verified | Passed (owner approved) |
| P07 | T02 | Vertical kernel fusion, warp-coop Split-K FlashDecoding, tiled GEMM & `cuBLASLt` autotuning | [P07-T02](P07-T02-kernel-fusion-splitk-attention-tiled-gemm-and-cublaslt.md) | verified | Passed (owner approved) |
| P07 | T03 | Persistent pinned metadata, fixed-bucket `[1,2,4,8]` decode CUDA Graphs & `pool_id` guard | [P07-T03](P07-T03-persistent-metadata-and-cuda-graphs-for-decode-buckets.md) | verified | Passed (owner approved) |
| P07 | T04 | External Triton/PyTorch CUDA comparison, serving re-benchmarks & P07 gate | [P07-T04](P07-T04-external-triton-pytorch-comparison-and-p07-gate.md) | verified | Passed (owner approved) |
| P08 | T01 | Weight-only INT8/INT4 quantization, reference matmul & perplexity | [P08-T01](P08-T01-weight-only-int8-int4-quantization-and-perplexity.md) | verified | Passed (owner approved) |
| P08 | T02 | Fused W8A16/W4A16 CUDA kernels & Blackwell FP8/NVFP4 probes | [P08-T02](P08-T02-fused-dequant-gemm-and-blackwell-fp8-nvfp4.md) | verified | Passed (owner approved) |
| P08 | T03 | Speculative decoding, rejection sampling & KV rollback | [P08-T03](P08-T03-speculative-decoding-rejection-sampling-and-kv-rollback.md) | verified | Passed (owner approved) |
| P08 | T04 | Adaptive draft length, E2E benchmarks & P08 gate | [P08-T04](P08-T04-adaptive-drafting-and-p08-gate.md) | verified | Passed (owner approved) |
| P09 | T01 | NVIDIA CUDA Rust releases, isolated workspaces, `cutile-rs` & `cuda-oxide` vector-add | [P09-T01](P09-T01-cuda-rust-releases-toolchain-and-hello-kernels.md) | verified | Passed (owner approved) |
| P09 | T02 | Porting `RMSNorm` to `cuda-oxide` & `cutile-rs` and 3-way GPU benchmark vs CUDA C++ | [P09-T02](P09-T02-rmsnorm-port-and-cuda-cpp-comparison.md) | verified | Passed (owner approved) |
| P09 | T03 | Compile-time Lean 4 `#[verify]` proofs, PTX trap elision & `cute-rs` Windows audit | [P09-T03](P09-T03-lean-verification-and-cute-rs-preview.md) | verified | Passed (owner approved) |
| P10 | T01 | Disaggregated prefill/decode worker interfaces & versioned loopback TCP KV transfer | [P10-T01](P10-T01-disaggregated-prefill-decode-and-tcp-kv-transfer.md) | verified | Passed (owner approved) |
| P10 | T02 | Cache-aware routing, worker health circuit breakers, bounded retries, idempotency & labeled simulation | [P10-T02](P10-T02-cache-aware-routing-health-retries-and-simulation.md) | verified | Passed (owner approved) |
| P10 | T03 | Multi-GPU deployment, NIXL & NCCL Tensor Parallel readiness audit & P10 gate | [P10-T03](P10-T03-multi-gpu-nixl-nccl-readiness-and-p10-gate.md) | blocked (audit verified) | Passed w/ honest hardware BLOCKED (owner approved) |
| P11 | T01 | Reproducible installation, CLI help, API & model matrices, threat model, license/NOTICE & limitations | [P11-T01](P11-T01-release-docs-threat-model-license-and-limitations.md) | verified | Passed (awaiting owner review) |
| P11 | T02 | Benchmark report (MD+CSV), live demo script, CI CPU+GPU jobs, dependency audit, parser fuzzing & scheduler stress | [P11-T02](P11-T02-benchmark-report-ci-dependency-audit-fuzzing-and-stress.md) | verified | Passed (awaiting owner review) |
| P11 | T03 | Engineering case study, interview guide, owner-led demo & pre-tag release gate (`v0.1.0` withheld) | [P11-T03](P11-T03-case-study-interview-guide-and-release-gate.md) | verified (tag withheld) | Awaiting owner fresh-checkout & tag approval |
