# FERRUM Cumulative Architecture Map

This document tracks the implemented crate topology and runtime data flow as each phase completes. Planned phases are labeled clearly so implemented modules are never confused with future design proposals.

## Implemented Topology (Phase P05)

```mermaid
flowchart TD
  subgraph Clients_and_Scripts["Developer Clients & Smoke Harness (P04–P05)"]
    PYCLIENT["python/client/ferrum_client.py<br/>(Official Python openai 3.76.1 SDK client + --smoke-test)"]
    SMOKE["scripts/smoke_test.ps1 & docs/API.md<br/>(One-command Windows smoke check + curl / X-Ferrum-Tenant)"]
  end

  subgraph Implemented_P00_P05["Implemented in P00–P05"]
    CLI["ferrum-cli (`#![forbid(unsafe_code)]`)<br/>(`doctor`, `model fetch/inspect`,<br/>`run`, `serve --block-size/--kv-blocks`, `bench`)"]
    SERVER["ferrum-server (`#![forbid(unsafe_code)]`)<br/>(Axum HTTP/SSE `/health`, `/ready`, `/v1/models`,<br/>`/metrics` + KV/prefix counters, `X-Ferrum-Tenant`,<br/>dedicated worker owning `PagedKvManager`, auth, rate-limit)"]
    ENGINE["ferrum-engine (`#![forbid(unsafe_code)]`)<br/>(`CpuQwen2Engine`, `CudaQwen2Engine`,<br/>contiguous & paged KV pools `CpuPagedKvPool`/`GpuPagedKvPool`,<br/>`CudaEventFence`, `generate_tokens_paged_streaming`, `p05_bench`)"]
    KV["ferrum-kv (`#![forbid(unsafe_code)]`)<br/>(`KvCacheGeometry`, `KvMemoryBudget`, `FragmentationComparison`,<br/>`BlockAllocator`, `BlockTable`, `BlockGeneration`, CoW, `CompletionFence`,<br/>`PagedKvManager`, `PrefixNamespace`, exact collision check, LRU)"]
    MODEL["ferrum-model (`#![forbid(unsafe_code)]`)<br/>(`Qwen2Config`, strict 290-tensor Safetensors loader,<br/>`FerrumTokenizer`, Qwen2.5 ChatML, synthetic fixtures)"]
    CUDA["ferrum-cuda (`--features cuda`)<br/>(`CudaContext`, `CudaStream`, `CudaEvent`, `DeviceBuffer`,<br/>`GpuFloatBuffer`, `PinnedHostBuffer`, `CudaMemoryPool`,<br/>`CudaKernels` incl. paged write/CoW/GQA, `CuBlasHandle`, `GpuTimer`)"]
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
  SERVER --> ENGINE
  SERVER --> KV
  SERVER --> MODEL
  SERVER --> CORE
  SERVER -.->|"optional `--features cuda`"| CUDA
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

  subgraph Planned_Future["Planned in P06–P10 (Not Yet Implemented)"]
    SCHED["ferrum-scheduler continuous batching & chunked prefill (P06)"]
  end

  SCHED -.-> ENGINE
  SCHED -.-> KV
  SERVER -.->|"future upgrade"| SCHED
```

## Crate Ownership and Safety Boundaries (P00–P05)

| Crate / Dir | Path | `unsafe` Policy | Dependencies (Workspace) | Responsibility |
| :--- | :--- | :--- | :--- | :--- |
| `ferrum-core` | `crates/ferrum-core` | `#![forbid(unsafe_code)]` | None | `FerrumError`, `Result<T>`, `DType`, `Device`, `Shape`, `Strides`, `TensorLayout`, `EnvironmentManifest`. |
| `ferrum-tensor` | `crates/ferrum-tensor` | `#![forbid(unsafe_code)]` | `ferrum-core` | `CpuBuffer`, `Storage`, `Tensor` zero-copy views, 8 CPU reference ops, `Backend` trait, `CpuBackend`. |
| `ferrum-kv` | `crates/ferrum-kv` | `#![forbid(unsafe_code)]` | `ferrum-core` | Checked KV memory math & fragmentation model, generational `BlockAllocator`, `BlockTable`, refcounts, CoW, `CompletionFence`, tenant-scoped `PagedKvManager` prefix cache & LRU eviction. |
| `ferrum-cuda` | `crates/ferrum-cuda` | `#![forbid(unsafe_code)]` in CPU mode; single-op documented `// SAFETY:` blocks under `--features cuda` | `ferrum-core` (`ferrum-tensor` dev-dep) | Hardware probe, RAII contexts/streams/events, device/typed-float/pinned buffers, event-safe memory pool, P02+P03+P05 CUBIN launchers (`paged_kv_write`, `paged_kv_copy_block`, `paged_gqa_attention`), dynamic `cuBLAS` + `cublasGemmEx`, dual timing. |
| `kernels/cuda` | `kernels/cuda` | CUDA C++ (`nvcc -cubin`, `compute-sanitizer` verified) | None | Custom C ABI GPU kernels (`elementwise`, `reductions`, `rope`, `transformer`, and `paged_attention` FP32/FP16/BF16). |
| `ferrum-model` | `crates/ferrum-model` | `#![forbid(unsafe_code)]` | `ferrum-core`, `ferrum-tensor` | Pinned Safetensors weight loader (single & sharded), strict Qwen2 schema validation, `tokenizers 1.0.1` wrapper, Qwen2.5 ChatML formatter, synthetic checkpoint fixtures. |
| `ferrum-engine` | `crates/ferrum-engine` | `#![forbid(unsafe_code)]` (both CPU & CUDA modes) | `ferrum-core`, `ferrum-tensor`, `ferrum-kv`, `ferrum-model`, optional `ferrum-cuda` | `CpuQwen2Engine` (FP32), `CudaQwen2Engine` (`F32`/`Bf16`/`F16`), contiguous & paged KV pools, `CudaEventFence`, seeded sampling, `generate_tokens_paged_streaming`, `qwen_eval`, `p05_bench`. |
| `ferrum-server` | `crates/ferrum-server` | `#![forbid(unsafe_code)]` (both CPU & CUDA modes) | `ferrum-core`, `ferrum-kv`, `ferrum-model`, `ferrum-engine`, optional `ferrum-cuda` | Loopback-default Axum HTTP/SSE server, strict OpenAI subset validation, `X-Ferrum-Tenant` prefix isolation, dedicated OS worker owning `PagedKvManager`, bounded queues (`503`), timeouts (`504`), RAII cancel-on-drop, Bearer auth (`401`), rate limits (`429`), Prometheus KV & prefix metrics. |
| `ferrum-cli` | `crates/ferrum-cli` | `#![forbid(unsafe_code)]` (both CPU & CUDA modes) | `ferrum-core`, `ferrum-cuda`, `ferrum-model`, `ferrum-engine`, `ferrum-server` | Unified `ferrum` binary: `doctor`, `model fetch`/`inspect`, `run`, `serve` (`--block-size`, `--kv-blocks`), and `bench`. |
| `python/client` | `python/client/ferrum_client.py` | Python client (non-runtime) | `openai 3.76.1` | Official Python OpenAI SDK client example and automated `--smoke-test` suite. |
