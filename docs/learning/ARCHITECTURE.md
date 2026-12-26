# FERRUM Cumulative Architecture Map

This document tracks the implemented crate topology and runtime data flow as each phase completes. Planned phases are labeled clearly so implemented modules are never confused with future design proposals.

## Implemented Topology (Phase P03)

```mermaid
flowchart TD
  subgraph Implemented_P00_P03["Implemented in P00–P03"]
    CLI["ferrum-cli<br/>(`ferrum doctor`, `--json`,<br/>`--write-manifest`, `--require-gpu`)"]
    ENGINE["ferrum-engine (`#![forbid(unsafe_code)]`)<br/>(`CpuQwen2Engine`, `CudaQwen2Engine`,<br/>`CpuKvCache`, `GpuKvCache`, `DeterministicRng`,<br/>`sample_next_token`, `generate_tokens`, `qwen_eval`)"]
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

  CLI --> CUDA
  CLI --> CORE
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

  subgraph Planned_Future["Planned in P04–P10 (Not Yet Implemented)"]
    SERVER["ferrum-server (P04)"]
    KV["ferrum-kv paged pool & prefix cache (P05)"]
    SCHED["ferrum-scheduler continuous batching (P06)"]
  end

  KV -.-> TENSOR
  SCHED -.-> ENGINE
  SCHED -.-> KV
  SERVER -.-> SCHED
```

## Crate Ownership and Safety Boundaries (P00–P03)

| Crate / Dir | Path | `unsafe` Policy | Dependencies (Workspace) | Responsibility |
| :--- | :--- | :--- | :--- | :--- |
| `ferrum-core` | `crates/ferrum-core` | `#![forbid(unsafe_code)]` | None | `FerrumError`, `Result<T>`, `DType`, `Device`, `Shape`, `Strides`, `TensorLayout`, `EnvironmentManifest`. |
| `ferrum-tensor` | `crates/ferrum-tensor` | `#![forbid(unsafe_code)]` | `ferrum-core` | `CpuBuffer`, `Storage`, `Tensor` zero-copy views, 8 CPU reference ops, `Backend` trait, `CpuBackend`. |
| `ferrum-cuda` | `crates/ferrum-cuda` | `#![forbid(unsafe_code)]` in CPU mode; single-op documented `// SAFETY:` blocks under `--features cuda` | `ferrum-core` (`ferrum-tensor` dev-dep) | Hardware probe, RAII contexts/streams/events, device/typed-float/pinned buffers, event-safe memory pool, P02+P03 CUBIN kernel launchers, dynamic `cuBLAS` + `cublasGemmEx`, dual timing. |
| `kernels/cuda` | `kernels/cuda` | CUDA C++ (`nvcc -cubin`, `compute-sanitizer` verified) | None | Custom C ABI GPU kernels (`elementwise`, `reductions`, `rope`, `transformer` FP32/FP16/BF16 including tiled online-softmax causal GQA attention). |
| `ferrum-model` | `crates/ferrum-model` | `#![forbid(unsafe_code)]` | `ferrum-core`, `ferrum-tensor` | Pinned Safetensors weight loader (single & sharded), strict Qwen2 schema validation, `tokenizers 1.0.1` wrapper, Qwen2.5 ChatML formatter, synthetic checkpoint fixtures. |
| `ferrum-engine` | `crates/ferrum-engine` | `#![forbid(unsafe_code)]` (both CPU & CUDA modes!) | `ferrum-core`, `ferrum-tensor`, `ferrum-model`, optional `ferrum-cuda` | `CpuQwen2Engine` (FP32), `CudaQwen2Engine` (`F32`/`Bf16`/`F16`), contiguous `CpuKvCache`/`GpuKvCache`, `DeterministicRng` + greedy/top-k/top-p sampling, `generate_tokens`, `qwen_eval`. |
| `ferrum-cli` | `crates/ferrum-cli` | `#![forbid(unsafe_code)]` | `ferrum-core`, `ferrum-cuda` | CLI entrypoint (`ferrum doctor`); `model`/`run`/`serve`/`bench` arrive in P04. |
