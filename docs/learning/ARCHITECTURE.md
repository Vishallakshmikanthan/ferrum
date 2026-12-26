# FERRUM Cumulative Architecture Map

This document tracks the implemented crate topology and runtime data flow as each phase completes. Planned phases are labeled clearly so implemented modules are never confused with future design proposals.

## Implemented Topology (Phase P06)

```mermaid
flowchart TD
  subgraph Clients_and_Scripts["Developer Clients & Smoke Harness (P04–P06)"]
    PYCLIENT["python/client/ferrum_client.py<br/>(Official Python openai 3.76.1 SDK client + --smoke-test)"]
    SMOKE["scripts/smoke_test.ps1 & docs/API.md<br/>(One-command Windows smoke check + curl / X-Ferrum-Tenant)"]
  end

  subgraph Implemented_P00_P06["Implemented in P00–P06"]
    CLI["ferrum-cli (`#![forbid(unsafe_code)]`)<br/>(`doctor`, `model fetch/inspect`, `run`,<br/>`serve --max-active/--max-batch-tokens/--prefill-chunk-size`, `bench`)"]
    SERVER["ferrum-server (`#![forbid(unsafe_code)]`)<br/>(Axum HTTP/SSE `/health`, `/ready`, `/v1/models`,<br/>`/metrics` + KV/prefix/scheduler counters, `X-Ferrum-Tenant`,<br/>dedicated OS worker running ContinuousScheduler loop)"]
    SCHED["ferrum-scheduler (`#![forbid(unsafe_code)]`)<br/>(`Sequence` state machine, `SchedulerConfig`, `SchedulingMode`,<br/>`ContinuousScheduler`, chunked prefill, Tenant RR fairness,<br/>starvation aging boost, `run_fixed_trace` SLO goodput, `p06_bench`)"]
    ENGINE["ferrum-engine (`#![forbid(unsafe_code)]`)<br/>(`CpuQwen2Engine`, `CudaQwen2Engine`, `BatchedPagedRunner`,<br/>`forward_paged_batch` ragged packed pass, `CpuPagedKvPool`/`GpuPagedKvPool`,<br/>`CudaEventFence`, `p05_bench`)"]
    KV["ferrum-kv (`#![forbid(unsafe_code)]`)<br/>(`KvCacheGeometry`, `KvMemoryBudget`, `FragmentationComparison`,<br/>`BlockAllocator`, `BlockTable`, `BlockGeneration`, CoW, `CompletionFence`,<br/>`PagedKvManager`, `PrefixNamespace`, exact collision check, LRU)"]
    MODEL["ferrum-model (`#![forbid(unsafe_code)]`)<br/>(`Qwen2Config`, strict 290-tensor Safetensors loader,<br/>`FerrumTokenizer`, Qwen2.5 ChatML, synthetic fixtures)"]
    CUDA["ferrum-cuda (`--features cuda`)<br/>(`CudaContext`, `CudaStream`, `CudaEvent`, `DeviceBuffer`,<br/>`GpuFloatBuffer`, `PinnedHostBuffer`, `CudaMemoryPool`,<br/>`CudaKernels` incl. ragged paged write/GQA + gather_rows, `CuBlasHandle`, `GpuTimer`)"]
    KERNELS["kernels/cuda/<br/>(`elementwise.cu`, `reductions.cu`, `rope.cu`,<br/>`transformer.cu`, `paged_attention.cu` -> native sm_120 CUBINs)"]
    TENSOR["ferrum-tensor (`#![forbid(unsafe_code)]`)<br/>(`CpuBuffer`, `Arc&lt;Storage&gt;`, `Tensor` views,<br/>8 CPU FP32 ops, `trait Backend`, `CpuBackend`)"]
    CORE["ferrum-core (`#![forbid(unsafe_code)]`)<br/>(`FerrumError`, `Result`, `DType`, `Device`,<br/>`Shape`, `Strides`, `TensorLayout`, `EnvironmentManifest`)"]
  end

  subgraph Test_Oracles["Differential Test Oracles Only (Not Runtime Path)"]
    PY1["python/oracle/p01_oracle.py<br/>(PyTorch 2.12 operator oracle)"]
    PY3["python/oracle/p03_oracle.py<br/>(Transformers 5.27.1 layer/logit/greedy oracle on<br/>pinned Qwen2.5-0.5B-Instruct rev 7ae55760...)"]
  end

  PYCLIENT -.->|"HTTP/SSE + X-Ferrum-Tenant"| SERVER
  SMOKE -.->|"runs"| CLI
  SMOKE -.->|"runs"| PYCLIENT
  CLI --> SERVER
  CLI --> ENGINE
  CLI --> MODEL
  CLI --> CUDA
  CLI --> CORE
  SERVER --> SCHED
  SERVER --> ENGINE
  SERVER --> KV
  SERVER --> MODEL
  SERVER --> CORE
  SERVER -.->|"optional `--features cuda`"| CUDA
  SCHED --> ENGINE
  SCHED --> KV
  SCHED --> CORE
  ENGINE --> KV
  ENGINE --> MODEL
  ENGINE --> TENSOR
  ENGINE --> CORE
  ENGINE -.->|"optional `--features cuda`"| CUDA
  KV --> CORE
  MODEL --> TENSOR
  MODEL --> CORE
  CUDA --> CORE
  CUDA --> KERNELS
  TENSOR --> CORE
  PY1 -.->|"differential tests"| TENSOR
  PY3 -.->|"differential verification"| ENGINE
```

## Crate Ownership and Safety Boundaries (P00–P06)

| Crate / Dir | Path | `unsafe` Policy | Dependencies (Workspace) | Responsibility |
| :--- | :--- | :--- | :--- | :--- |
| `ferrum-core` | `crates/ferrum-core` | `#![forbid(unsafe_code)]` | None | `FerrumError`, `Result<T>`, `DType`, `Device`, `Shape`, `Strides`, `TensorLayout`, `EnvironmentManifest`. |
| `ferrum-tensor` | `crates/ferrum-tensor` | `#![forbid(unsafe_code)]` | `ferrum-core` | `CpuBuffer`, `Storage`, `Tensor` zero-copy views, 8 CPU reference ops, `Backend` trait, `CpuBackend`. |
| `ferrum-kv` | `crates/ferrum-kv` | `#![forbid(unsafe_code)]` | `ferrum-core` | Checked KV memory math & fragmentation model, generational `BlockAllocator`, `BlockTable`, refcounts, CoW, `CompletionFence`, tenant-scoped `PagedKvManager` prefix cache & LRU eviction. |
| `ferrum-cuda` | `crates/ferrum-cuda` | `#![forbid(unsafe_code)]` in CPU mode; single-op documented `// SAFETY:` blocks under `--features cuda` | `ferrum-core` (`ferrum-tensor` dev-dep) | Hardware probe, RAII contexts/streams/events, device/typed-float/pinned buffers, event-safe memory pool, P02+P03+P05+P06 CUBIN launchers (including `paged_kv_write_ragged`, `paged_gqa_attention_ragged`, `gather_rows`), dynamic `cuBLAS` + `cublasGemmEx`, dual timing. |
| `kernels/cuda` | `kernels/cuda` | CUDA C++ (`nvcc -cubin`, `compute-sanitizer` verified) | None | Custom C ABI GPU kernels (`elementwise`, `reductions`, `rope`, `transformer`, and single-seq + ragged batched `paged_attention` FP32/FP16/BF16). |
| `ferrum-model` | `crates/ferrum-model` | `#![forbid(unsafe_code)]` | `ferrum-core`, `ferrum-tensor` | Pinned Safetensors weight loader (single & sharded), strict Qwen2 schema validation, `tokenizers 1.0.1` wrapper, Qwen2.5 ChatML formatter, synthetic checkpoint fixtures. |
| `ferrum-engine` | `crates/ferrum-engine` | `#![forbid(unsafe_code)]` (both CPU & CUDA modes) | `ferrum-core`, `ferrum-tensor`, `ferrum-kv`, `ferrum-model`, optional `ferrum-cuda` | `CpuQwen2Engine` (FP32), `CudaQwen2Engine` (`F32`/`Bf16`/`F16`), `BatchedPagedRunner` ragged batched forward pass, contiguous & paged KV pools, `CudaEventFence`, seeded sampling, `qwen_eval`, `p05_bench`. |
| `ferrum-scheduler` | `crates/ferrum-scheduler` | `#![forbid(unsafe_code)]` (both CPU & CUDA modes) | `ferrum-core`, `ferrum-kv`, `ferrum-engine`, optional `ferrum-cuda` | Strict `Sequence` state machine, `SchedulingMode` (`Sequential`/`StaticBatch`/`Continuous`), iteration-level `ContinuousScheduler`, chunked prefill, Tenant RR fair queueing, starvation aging boost, bounded overload rejection, cancellation, `run_fixed_trace` SLO goodput harness, `p06_bench`. |
| `ferrum-server` | `crates/ferrum-server` | `#![forbid(unsafe_code)]` (both CPU & CUDA modes) | `ferrum-core`, `ferrum-kv`, `ferrum-model`, `ferrum-engine`, `ferrum-scheduler`, optional `ferrum-cuda` | Loopback-default Axum HTTP/SSE server, strict OpenAI subset validation, `X-Ferrum-Tenant` fairness + prefix isolation, dedicated OS worker running concurrent `ContinuousScheduler`, bounded queues (`503`), timeouts (`504`), RAII cancel-on-drop, Bearer auth (`401`), rate limits (`429`), Prometheus KV/prefix/scheduler metrics. |
| `ferrum-cli` | `crates/ferrum-cli` | `#![forbid(unsafe_code)]` (both CPU & CUDA modes) | `ferrum-core`, `ferrum-cuda`, `ferrum-model`, `ferrum-engine`, `ferrum-server` | Unified `ferrum` binary: `doctor`, `model fetch`/`inspect`, `run`, `serve` (`--block-size`, `--kv-blocks`, `--max-active`, `--max-batch-tokens`, `--prefill-chunk-size`), and `bench`. |
| `python/client` | `python/client/ferrum_client.py` | Python client (non-runtime) | `openai 3.76.1` | Official Python OpenAI SDK client example and automated `--smoke-test` suite. |
