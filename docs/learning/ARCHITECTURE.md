# FERRUM Cumulative Architecture Map

This document tracks the implemented crate topology and runtime data flow as each phase completes. Planned phases are labeled clearly so implemented modules are never confused with future design proposals.

## Implemented Topology (Phase P01)

```mermaid
flowchart TD
  subgraph Implemented_P00_P01["Implemented in P00–P01"]
    CLI["ferrum-cli<br/>(`ferrum doctor`, `--json`,<br/>`--write-manifest`, `--require-gpu`)"]
    CUDA["ferrum-cuda<br/>(opt-in `cuda` feature,<br/>dynamic `nvcuda.dll`/`libcuda.so.1` FFI,<br/>live device attribute probe)"]
    TENSOR["ferrum-tensor<br/>(`CpuBuffer`, `Arc&lt;Storage&gt;`, `Tensor` views,<br/>8 CPU FP32 ops, `trait Backend`, `CpuBackend`)"]
    CORE["ferrum-core<br/>(`FerrumError`, `Result`, `DType`, `Device`,<br/>`Shape`, `Strides`, `TensorLayout`,<br/>`EnvironmentManifest` schema v1)"]
  end

  subgraph Test_Oracle["Test Oracle Only (Not Runtime Path)"]
    PY["python/oracle/p01_oracle.py<br/>(PyTorch 2.12 CPU differential oracle +<br/>tests/fixtures/p01_pytorch_reference.json)"]
  end

  CLI --> CUDA
  CLI --> CORE
  CUDA --> CORE
  TENSOR --> CORE
  PY -.->|"differential tests via op_eval"| TENSOR

  subgraph Planned_Future["Planned in P02–P10 (Not Yet Implemented)"]
    CUDABACK["CudaBackend + kernels/cuda/ (P02)"]
    MODEL["ferrum-model (P03)"]
    KV["ferrum-kv (P05)"]
    ENGINE["ferrum-engine (P03)"]
    SCHED["ferrum-scheduler (P06)"]
    SERVER["ferrum-server (P04)"]
  end

  CUDABACK -.-> TENSOR
  CUDABACK -.-> CUDA
  MODEL -.-> TENSOR
  KV -.-> TENSOR
  ENGINE -.-> MODEL
  ENGINE -.-> KV
  SCHED -.-> ENGINE
  SERVER -.-> SCHED
```

## Crate Ownership and Safety Boundaries (P00–P01)

| Crate | Path | `unsafe` Policy | Dependencies (Workspace) | Responsibility |
| :--- | :--- | :--- | :--- | :--- |
| `ferrum-core` | `crates/ferrum-core` | `#![forbid(unsafe_code)]` | None | `FerrumError`, `Result<T>`, `DType`, `Device`, `Shape`, `Strides`, `TensorLayout`, `EnvironmentManifest`. |
| `ferrum-tensor` | `crates/ferrum-tensor` | `#![forbid(unsafe_code)]` | `ferrum-core` | `CpuBuffer`, `Storage`, `Tensor` zero-copy views, 8 CPU reference ops, `Backend` trait, `CpuBackend` (`F32`/`F16`/`Bf16` dispatch). |
| `ferrum-cuda` | `crates/ferrum-cuda` | `#![forbid(unsafe_code)]` in CPU mode; isolated in `src/ffi.rs` under `--features cuda` | `ferrum-core` | Dynamic CUDA Driver API loading (`nvcuda.dll` / `libcuda.so.1`), live GPU device probe, actionable `Blocked` diagnostics. |
| `ferrum-cli` | `crates/ferrum-cli` | `#![forbid(unsafe_code)]` | `ferrum-core`, `ferrum-cuda` | CLI entrypoint (`ferrum`), host/toolchain probing, human & JSON doctor reports, manifest export. |
