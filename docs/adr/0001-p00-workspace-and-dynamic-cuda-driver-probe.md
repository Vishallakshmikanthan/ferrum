# ADR 0001: Cargo Workspace Layout and Dynamic CUDA Driver API Probing

- **Status**: Accepted
- **Date**: 2026-12-26
- **Phase / Tasks**: P00-T01, P00-T02

## Context

FERRUM must satisfy two strict requirements from day one:
1. CPU-only tests (`cargo test --workspace`) must compile and pass on machines without an NVIDIA GPU or CUDA Toolkit, including standard GitHub Actions CI runners.
2. On NVIDIA GPU hosts, `ferrum doctor` must query actual GPU capabilities dynamically from the CUDA Driver API without hardcoding GPU architecture or VRAM assumptions, and without crashing if the NVIDIA driver is missing or broken.

We also follow a strict vertical-slice policy (`AGENTS.md`): no fake stubs, minimal `unsafe` code, and acyclic crate dependencies.

## Decision

1. **Incremental Cargo workspace**: Start in P00 with only the three active crates (`ferrum-core`, `ferrum-cuda`, `ferrum-cli`) and a strict one-way dependency graph (`ferrum-cli -> ferrum-cuda -> ferrum-core`). Add subsequent crates (`ferrum-tensor`, `ferrum-model`, `ferrum-kv`, `ferrum-engine`, `ferrum-scheduler`, `ferrum-server`, etc.) only when their phase begins.
2. **CPU-only default feature**: Keep `default = []` in `ferrum-cuda` and `ferrum-cli`, gating GPU driver code behind an explicit `--features cuda` Cargo feature. Enforce `#![forbid(unsafe_code)]` in `ferrum-core`, `ferrum-cli`, and CPU builds of `ferrum-cuda`.
3. **Dynamic loading of the CUDA Driver API**: Under `--features cuda`, `ferrum-cuda` loads `nvcuda.dll` (Windows) or `libcuda.so.1` / `libcuda.so` (Linux) dynamically at runtime via `libloading` instead of import-linking `cuda.lib` at compile time.
4. **Workspace-wide `unsafe` lints**: Enable `unsafe_op_in_unsafe_fn = "deny"`, `clippy::undocumented_unsafe_blocks = "deny"`, and `clippy::multiple_unsafe_ops_per_block = "deny"` at the workspace root so every `unsafe` operation requires its own documented `// SAFETY:` invariant.

## Alternatives Considered

- **Static / import linking `cuda.lib` via `build.rs`**: Rejected for the P00 driver probe because it requires `CUDA_PATH` at compile time and causes the OS loader to abort the binary before `main()` runs if `nvcuda.dll` is absent. (In P02, custom `.cu` kernels compiled with `nvcc` will use a separate build step behind `--features cuda`, while the driver probe remains resilient.)
- **Third-party wrapper (`cudarc`) in P00**: Deferred because P00 is designed to teach the CUDA Driver API C ABI, calling conventions (`CUDAAPI` / `extern "system"`), NUL-terminated buffer parsing, and safe RAII boundaries from first principles.
- **Creating all 11 workspace crates as empty placeholders**: Rejected because empty crates violate the vertical-slice rule and slow down early builds without adding verified functionality.

## Consequences

- **Positive**: `cargo test --workspace` compiles zero `unsafe` code and passes on any CPU host or CI runner; `ferrum doctor --features cuda` gracefully reports `Blocked` with remediation instructions even if a driver is missing or reports 0 devices; every `unsafe` block is compiler-checked for safety documentation.
- **Negative / Trade-offs**: Dynamic symbol loading checks C signatures manually against `cuda.h` (mitigated by verifying every signature and `CUdevice_attribute` enum value directly against installed `cuda.h` and testing live on the RTX 5070 Laptop GPU). Later phases that add CUDA C++ kernels (`kernels/cuda/`) will introduce a `build.rs` / `nvcc` compilation step gated behind `--features cuda`.
