# ADR 0002: Tensor Storage Ownership, Contiguous-First Layout, and Backend Trait

- **Status**: Accepted
- **Date**: 2026-12-26
- **Phase / Tasks**: P01-T01, P01-T02, P01-T03

## Context

Phase P01 establishes FERRUM's tensor representation, CPU reference operators, and backend dispatch boundary. Every higher layer (`ferrum-model`, `ferrum-kv`, `ferrum-engine` in P03–P06) and every future execution backend (`CudaBackend` in P02) depends on these invariants.

We need a design that:
1. Prevents integer overflow, alignment UB, out-of-bounds views, and memory leaks in pure safe Rust (`#![forbid(unsafe_code)]`).
2. Enables zero-copy views (`reshape`, `transpose`, `narrow`) without hidden data copies or mutex lock contention.
3. Enforces explicit device transfers (`upload`/`download`), explicit dtype matching, and explicit contiguous materialization (`.contiguous()`).
4. Allows differential testing against PyTorch without introducing Python into FERRUM's runtime crates.

## Decision

1. **Checked metadata in `ferrum-core`**: Place `DType`, `Device`, `Shape`, `Strides`, and `TensorLayout` in `ferrum-core`. All element counts, byte lengths, strides, and linear index calculations use `checked_mul` and `checked_add`.
2. **Typed `CpuBuffer` + immutable `Arc<Storage>` in `ferrum-tensor`**: Represent CPU memory as `enum CpuBuffer { F32(Vec<f32>), F16(Vec<f16>), Bf16(Vec<bf16>), I32(Vec<i32>), U32(Vec<u32>), U8(Vec<u8>) }` wrapped in `Arc<Storage>`. Views clone the `Arc` in $O(1)$ after validating `TensorLayout::validate_bounds(storage.len())`.
3. **Contiguous-first compute contract**: Views may be non-contiguous (such as `transpose`), but every compute op rejects non-contiguous inputs with `FerrumError::Unsupported` unless the caller explicitly calls `.contiguous()`.
4. **Object-safe `Backend` trait (`Send + Sync`)**: Define `trait Backend: Send + Sync` with `allocate`, `upload`, `download`, `add`, `matmul`, `rms_norm`, `rope`, `softmax`, `silu`, `silu_mul`, and `attention`. Implement `CpuBackend` for `F32` (native) and `F16`/`Bf16` (explicit FP32 accumulation + cast back). Reject `Device::Cuda(_)` explicitly in `select_backend` until Phase P02 (no silent CPU fallback).
5. **PyTorch oracle via isolated stdin/stdout harness + tiny JSON fixtures**: Use `crates/ferrum-tensor/examples/op_eval.rs` driven by `python/oracle/p01_oracle.py` for live randomized differential tests, plus committed tiny deterministic fixtures (`tests/fixtures/p01_pytorch_reference.json`) validated on every `cargo test --workspace` CI run.

## Alternatives Considered

- **Raw `Vec<u8>` buffer with `unsafe` slice casts**: Rejected because `Vec<u8>` has alignment 1 (casting to `&[f32]` risks UB) and violates our goal of keeping `ferrum-core` and `ferrum-tensor` completely `#![forbid(unsafe_code)]`.
- **Automatic `.contiguous()` copy inside operators**: Rejected because hidden allocations inside inference loops mask layout bugs and violate `IMPLEMENTATION.md` ("Start contiguous; reject unsupported layouts").
- **Embedding PyO3 inside `ferrum-tensor` tests**: Rejected because it would couple Rust unit tests and CI builds to a specific Python/PyTorch shared library.

## Consequences

- **Positive**: Zero `unsafe` code across all tensor metadata, CPU buffers, operators, and dispatch; deterministic PyTorch fixture verification in GPU-less CI; clean object-safe `&dyn Backend` boundary ready for `CudaBackend` in P02.
- **Negative / Trade-offs**: Functional immutable views allocate a fresh output buffer per operator call (acceptable for CPU reference; P02/P05 will add GPU memory pools and explicit KV block mutation in `ferrum-cuda` / `ferrum-kv`).
