# FERRUM Cumulative Architecture Map

This document tracks the implemented crate topology and runtime data flow as each phase completes. Planned phases are labeled clearly so implemented modules are never confused with future design proposals.

## Implemented Topology (Phase P02)

```mermaid
flowchart TD
  subgraph Implemented_P00_P02["Implemented in P00–P02"]
    CLI["ferrum-cli<br/>(`ferrum doctor`, `--json`,<br/>`--write-manifest`, `--require-gpu`)"]
    CUDA["ferrum-cuda (`--features cuda`)<br/>(`CudaContext`, `CudaStream`, `CudaEvent`,<br/>`DeviceBuffer`, `PinnedHostBuffer`, `CudaMemoryPool`,<br/>`CudaKernels`, `CuBlasHandle`, `GpuTimer`)"]
    KERNELS["kernels/cuda/<br/>(`elementwise.cu`, `reductions.cu`, `rope.cu`<br/>compiled to native sm_120 CUBIN via build.rs)"]
    TENSOR["ferrum-tensor<br/>(`CpuBuffer`, `Arc&lt;Storage&gt;`, `Tensor` views,<br/>8 CPU FP32 ops, `trait Backend`, `CpuBackend`)"]
    CORE["ferrum-core<br/>(`FerrumError`, `Result`, `DType`, `Device`,<br/>`Shape`, `Strides`, `TensorLayout`,<br/>`EnvironmentManifest` schema v1)"]
  end

  subgraph Test_Oracle["Test Oracle Only (Not Runtime Path)"]
    PY["python/oracle/p01_oracle.py<br/>(PyTorch 2.12 CPU differential oracle +<br/>tests/fixtures/p01_pytorch_reference.json)"]
  end

  CLI --> CUDA
  CLI --> CORE
  CUDA --> CORE
  CUDA --> KERNELS
  TENSOR --> CORE
  PY -.->|"differential tests (CPU & GPU)"| TENSOR
  CUDA -.->|"dev-dep differential verification"| TENSOR

  subgraph Planned_Future["Planned in P03–P10 (Not Yet Implemented)"]
    MODEL["ferrum-model (P03)"]
    KV["ferrum-kv (P05)"]
    ENGINE["ferrum-engine (P03)"]
    SCHED["ferrum-scheduler (P06)"]
    SERVER["ferrum-server (P04)"]
  end

  MODEL -.-> TENSOR
  KV -.-> TENSOR
  ENGINE -.-> MODEL
  ENGINE -.-> KV
  ENGINE -.-> CUDA
  SCHED -.-> ENGINE
  SERVER -.-> SCHED
```

## Crate Ownership and Safety Boundaries (P00–P02)

| Crate / Dir | Path | `unsafe` Policy | Dependencies (Workspace) | Responsibility |
| :--- | :--- | :--- | :--- | :--- |
| `ferrum-core` | `crates/ferrum-core` | `#![forbid(unsafe_code)]` | None | `FerrumError`, `Result<T>`, `DType`, `Device`, `Shape`, `Strides`, `TensorLayout`, `EnvironmentManifest`. |
| `ferrum-tensor` | `crates/ferrum-tensor` | `#![forbid(unsafe_code)]` | `ferrum-core` | `CpuBuffer`, `Storage`, `Tensor` zero-copy views, 8 CPU reference ops, `Backend` trait, `CpuBackend`. |
| `ferrum-cuda` | `crates/ferrum-cuda` | `#![forbid(unsafe_code)]` in CPU mode; single-op documented `// SAFETY:` blocks under `--features cuda` | `ferrum-core` (`ferrum-tensor` dev-dep) | Hardware probe, RAII contexts/streams/events, device & pinned buffers, event-safe memory pool, CUBIN kernel launchers, dynamic `cuBLAS` GEMM, dual timing. |
| `kernels/cuda` | `kernels/cuda` | CUDA C++ (`nvcc -cubin`, `compute-sanitizer` verified) | None | Custom C ABI GPU kernels (`vector_add`, `silu`, `silu_mul`, `reduce_sum`, `softmax`, `rms_norm`, `rope`). |
| `ferrum-cli` | `crates/ferrum-cli` | `#![forbid(unsafe_code)]` | `ferrum-core`, `ferrum-cuda` | CLI entrypoint (`ferrum`), host/toolchain probing, human & JSON doctor reports, manifest export. |
