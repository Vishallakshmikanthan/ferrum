# FERRUM Cumulative Architecture Map

This document tracks the implemented crate topology and runtime data flow as each phase completes. Planned phases are labeled clearly so implemented modules are never confused with future design proposals.

## Implemented Topology (Phase P04)

```mermaid
flowchart TD
  subgraph Clients_and_Scripts["Developer Clients & Smoke Harness (P04)"]
    PYCLIENT["python/client/ferrum_client.py<br/>(Official Python openai 3.76.1 SDK client + --smoke-test)"]
    SMOKE["scripts/smoke_test.ps1 & docs/API.md<br/>(One-command Windows smoke check + curl examples)"]
  end

  subgraph Implemented_P00_P04["Implemented in P00–P04"]
    CLI["ferrum-cli (`#![forbid(unsafe_code)]`)<br/>(`doctor`, `model fetch/inspect`,<br/>`run`, `serve`, `bench`)"]
    SERVER["ferrum-server (`#![forbid(unsafe_code)]`)<br/>(Axum HTTP/SSE `/health`, `/ready`, `/v1/models`,<br/>`/metrics`, `/v1/chat/completions`, dedicated worker,<br/>bounded queues, cancel-on-drop, auth, rate-limit)"]
    ENGINE["ferrum-engine (`#![forbid(unsafe_code)]`)<br/>(`CpuQwen2Engine`, `CudaQwen2Engine`,<br/>`CpuKvCache`, `GpuKvCache`, `DeterministicRng`,<br/>`sample_next_token`, `generate_tokens_streaming`)"]
    MODEL["ferrum-model (`#![forbid(unsafe_code)]`)<br/>(`Qwen2Config`, strict 290-tensor Safetensors loader,<br/>`FerrumTokenizer`, Qwen2.5 ChatML, synthetic fixtures)"]
    CUDA["ferrum-cuda (`--features cuda`)<br/>(`CudaContext`, `CudaStream`, `CudaEvent`,<br/>`DeviceBuffer`, `GpuFloatBuffer`, `PinnedHostBuffer`,<br/>`CudaMemoryPool`, `CudaKernels`, `CuBlasHandle` + `GemmEx`, `GpuTimer`)"]
    KERNELS["kernels/cuda/<br/>(`elementwise.cu`, `reductions.cu`, `rope.cu`,<br/>`transformer.cu` -> native sm_120 CUBINs via build.rs)"]
    TENSOR["ferrum-tensor (`#![forbid(unsafe_code)]`)<br/>(`CpuBuffer`, `Arc&lt;Storage&gt;`, `Tensor` views,<br/>8 CPU FP32 ops, `trait Backend`, `CpuBackend`)"]
    CORE["ferrum-core (`#![forbid(unsafe_code)]`)<br/>(`FerrumError`, `Result`, `DType`, `Device`,<br/>`Shape`, `Strides`, `TensorLayout`, `EnvironmentManifest`)"]
  end

  subgraph Test_Oracles["Differential Test Oracles Only (Not Runtime Path)"]
    PY1["python/oracle/p01_oracle.py<br/>(PyTorch 2.12 operator oracle)"]
    PY3["python/oracle/p03_oracle.py<br/>(Transformers 5.27.1 layer/logit/greedy oracle on<br/>pinned Qwen2.5-0.5B-Instruct rev 7ae55760...)"]
  end

  PYCLIENT -.->|"HTTP/SSE"| SERVER
  SMOKE -.->|"runs"| CLI
  SMOKE -.->|"runs"| PYCLIENT
  CLI --> SERVER
  CLI --> ENGINE
  CLI --> MODEL
  CLI --> CUDA
  CLI --> CORE
  SERVER --> ENGINE
  SERVER --> MODEL
  SERVER --> CORE
  SERVER -.->|"optional `--features cuda`"| CUDA
  ENGINE --> MODEL
  ENGINE --> TENSOR
  ENGINE --> CORE
  ENGINE -.->|"optional `--features cuda`"| CUDA
  MODEL --> TENSOR
  MODEL --> CORE
  CUDA --> CORE
  CUDA --> KERNELS
  TENSOR --> CORE
  PY1 -.->|"differential tests"| TENSOR
  PY3 -.->|"differential verification"| ENGINE

  subgraph Planned_Future["Planned in P05–P10 (Not Yet Implemented)"]
    KV["ferrum-kv paged pool & prefix cache (P05)"]
    SCHED["ferrum-scheduler continuous batching (P06)"]
  end

  KV -.-> TENSOR
  SCHED -.-> ENGINE
  SCHED -.-> KV
  SERVER -.->|"future upgrade"| SCHED
```

## Crate Ownership and Safety Boundaries (P00–P04)

| Crate / Dir | Path | `unsafe` Policy | Dependencies (Workspace) | Responsibility |
| :--- | :--- | :--- | :--- | :--- |
| `ferrum-core` | `crates/ferrum-core` | `#![forbid(unsafe_code)]` | None | `FerrumError`, `Result<T>`, `DType`, `Device`, `Shape`, `Strides`, `TensorLayout`, `EnvironmentManifest`. |
| `ferrum-tensor` | `crates/ferrum-tensor` | `#![forbid(unsafe_code)]` | `ferrum-core` | `CpuBuffer`, `Storage`, `Tensor` zero-copy views, 8 CPU reference ops, `Backend` trait, `CpuBackend`. |
| `ferrum-cuda` | `crates/ferrum-cuda` | `#![forbid(unsafe_code)]` in CPU mode; single-op documented `// SAFETY:` blocks under `--features cuda` | `ferrum-core` (`ferrum-tensor` dev-dep) | Hardware probe, RAII contexts/streams/events, device/typed-float/pinned buffers, event-safe memory pool, P02+P03 CUBIN kernel launchers, dynamic `cuBLAS` + `cublasGemmEx`, dual timing. |
| `kernels/cuda` | `kernels/cuda` | CUDA C++ (`nvcc -cubin`, `compute-sanitizer` verified) | None | Custom C ABI GPU kernels (`elementwise`, `reductions`, `rope`, `transformer` FP32/FP16/BF16 including tiled online-softmax causal GQA attention). |
| `ferrum-model` | `crates/ferrum-model` | `#![forbid(unsafe_code)]` | `ferrum-core`, `ferrum-tensor` | Pinned Safetensors weight loader (single & sharded), strict Qwen2 schema validation, `tokenizers 1.0.1` wrapper, Qwen2.5 ChatML formatter, synthetic checkpoint fixtures. |
| `ferrum-engine` | `crates/ferrum-engine` | `#![forbid(unsafe_code)]` (both CPU & CUDA modes) | `ferrum-core`, `ferrum-tensor`, `ferrum-model`, optional `ferrum-cuda` | `CpuQwen2Engine` (FP32), `CudaQwen2Engine` (`F32`/`Bf16`/`F16`), contiguous `CpuKvCache`/`GpuKvCache`, `DeterministicRng` + greedy/top-k/top-p sampling, `generate_tokens_streaming` (`StreamControl`), `qwen_eval`. |
| `ferrum-server` | `crates/ferrum-server` | `#![forbid(unsafe_code)]` (both CPU & CUDA modes) | `ferrum-core`, `ferrum-model`, `ferrum-engine`, optional `ferrum-cuda` | Loopback-default Axum HTTP/SSE server (`/health`, `/ready`, `/v1/models`, `/metrics`, `/v1/chat/completions`), strict OpenAI subset validation, dedicated OS worker thread, bounded queues (`503`), timeouts (`504`), RAII cancel-on-drop, constant-time Bearer auth (`401`), token-bucket rate limiter (`429`). |
| `ferrum-cli` | `crates/ferrum-cli` | `#![forbid(unsafe_code)]` (both CPU & CUDA modes) | `ferrum-core`, `ferrum-cuda`, `ferrum-model`, `ferrum-engine`, `ferrum-server` | Unified `ferrum` binary: `doctor`, `model fetch` (pinned 40-hex SHA + SHA-256 atomic write), `model inspect` (offline), `run` (offline CPU/CUDA streaming & JSON), `serve`, and `bench` (async HTTP/SSE concurrency sweep). |
| `python/client` | `python/client/ferrum_client.py` | Python client (non-runtime) | `openai 3.76.1` | Official Python OpenAI SDK client example and automated `--smoke-test` suite. |
