# FERRUM Learning Index

This index tracks every phase, task lesson, architecture reference, and decision record in FERRUM.

## Reference Documents
- [Cumulative Glossary](GLOSSARY.md)
- [Cumulative Architecture Map](ARCHITECTURE.md)
- [Project Status and Phase Gates](../STATUS.md)
- [Benchmark Manifest](../../benchmarks/MANIFEST.md)
- [ADR 0001: Workspace Layout and Dynamic CUDA Driver API Probing](../adr/0001-p00-workspace-and-dynamic-cuda-driver-probe.md)
- [ADR 0002: Tensor Storage Ownership, Contiguous-First Layout, and Backend Trait](../adr/0002-p01-tensor-storage-and-backend-trait.md)

## Progress Table

| Phase | Task | Topic | Lesson | Status | Gate Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| P00 | T01 | Environment and hardware probe | [P00-T01](P00-T01-environment-and-hardware-probe.md) | verified | Passed (approved by owner) |
| P00 | T02 | Workspace, doctor CLI, and manifest | [P00-T02](P00-T02-workspace-doctor-and-manifest.md) | verified | Passed (approved by owner) |
| P01 | T01 | Tensor metadata and CPU buffers | [P01-T01](P01-T01-tensor-metadata-and-cpu-buffers.md) | verified | Passed (awaiting owner review) |
| P01 | T02 | CPU reference ops and PyTorch differential tests | [P01-T02](P01-T02-cpu-reference-ops-and-pytorch-differential-tests.md) | verified | Passed (awaiting owner review) |
| P01 | T03 | Backend trait and typed device/dtype dispatch | [P01-T03](P01-T03-backend-trait-and-typed-dispatch.md) | verified | Passed (awaiting owner review) |
| P02 | T01–T04 | CUDA execution layer, kernels, cuBLAS, memory pool | — | planned | Not started |
| P03 | T01–T04 | Real transformer inference (Qwen2.5-0.5B-Instruct) | — | planned | Not started |
| P04 | T01–T03 | Usable developer product (CLI, Axum HTTP/SSE, Python SDK) | — | planned | Not started |
| P05 | T01–T04 | Paged KV cache and prefix reuse | — | planned | Not started |
| P06 | T01–T03 | Continuous batching and scheduling | — | planned | Not started |
| P07 | T01–T04 | Hardware-aware optimization (Nsight, fusion, CUDA Graphs) | — | planned | Not started |
| P08 | T01–T04 | Quantization and speculative decoding | — | planned | Not started |
| P09 | T01–T03 | Experimental native CUDA Rust (`cuda-oxide`, `cutile-rs`) | — | planned | Not started |
| P10 | T01–T03 | Distributed inference research (optional) | — | planned | Not started |
| P11 | T01–T03 | Release and recruitment evidence | — | planned | Not started |
