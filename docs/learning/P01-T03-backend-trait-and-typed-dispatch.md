# P01-T03: Backend Trait and Typed Device/DType Dispatch
Status: verified

## What problem does this solve?

An inference engine (`ferrum-engine` in P03) should run the exact same Transformer layer logic regardless of whether tensors live on CPU (for reference tests and debugging) or on an NVIDIA GPU (via CUDA kernels and `cuBLAS` in P02). If model code directly calls CPU loops or CUDA FFI functions, every layer has to be duplicated and tested twice.

At the same time, hiding hardware boundaries behind magical implicit behavior causes severe production bugs:
- **Hidden device transfers**: Silently copying a GPU tensor to CPU to run an unimplemented op destroys throughput and masks missing CUDA kernels.
- **Hidden precision casts**: Silently mixing `F32` weights with `F16` activations hides dtype mismatches and causes subtle accuracy regressions.
- **Hidden contiguous copies**: Silently allocating and copying a transposed tensor inside every op spikes memory usage and causes unexpected OOM errors.

In **P01-T03**, we define FERRUM's object-safe **`Backend` trait** (`allocate`, `upload`, `download`, `add`, `matmul`, `rms_norm`, `rope`, `softmax`, `silu`, `silu_mul`, `attention`), implement `CpuBackend` with **typed device and dtype dispatch** (`F32`, `F16`, `Bf16` compute paths + explicit integer/layout rejection), and enforce strict no-hidden-fallback selection via `select_backend(Device)`.

## Prerequisites and glossary

Read [P01-T01](P01-T01-tensor-metadata-and-cpu-buffers.md), [P01-T02](P01-T02-cpu-reference-ops-and-pytorch-differential-tests.md), and [GLOSSARY.md](GLOSSARY.md) first.

| Term | Acronym | Plain definition |
| :--- | :--- | :--- |
| Backend Trait | `trait Backend` | Rust interface specifying every storage transfer and tensor math operation that a compute backend (CPU, CUDA) must implement. |
| Dependency Injection | DI | Passing `&dyn Backend` (or generic `B: Backend`) into higher layers so the inference engine never hardcodes a single hardware backend. |
| Dynamic Dispatch | `&dyn Backend` | Calling trait methods through a vtable pointer at runtime, allowing backend selection from CLI flags (`--device cpu` vs `--device cuda:0`). |
| Explicit Accumulation Precision | — | Converting `F16`/`Bf16` inputs to `F32` for numerically sensitive reductions (`softmax`, `rms_norm`, `attention`, `matmul`), then converting outputs back to the target 16-bit dtype. |
| Half Precision | `F16` / `Bf16` | 16-bit floating-point formats: IEEE `f16` (5 exponent bits, 10 mantissa bits) and Google `bf16` (8 exponent bits, 7 mantissa bits). |
| Zero-Sized Type | ZST | Rust struct with no fields (`struct CpuBackend;`, `size_of::<CpuBackend>() == 0`) that carries behavior via traits with zero runtime memory overhead. |

## Worked example (small numbers)

Tracing `backend.rms_norm(&x, &weight, 1e-5)` through `CpuBackend`:

1. **Device check**: Verify `x.device() == Device::Cpu` and `weight.device() == Device::Cpu`. Any `Device::Cuda(_)` input fails immediately with `Err(FerrumError::DeviceMismatch)`.
2. **Layout check**: Verify `x.is_contiguous()` and `weight.is_contiguous()`. Any transposed or inner-narrowed view fails immediately with `Err(FerrumError::Unsupported)`.
3. **DType check**: Verify `x.dtype() == weight.dtype()` and `supports_compute_dtype(dtype)` (`F32`, `F16`, or `Bf16`). Mismatched dtypes fail with `FerrumError::DTypeMismatch`; integer dtypes (`U32`, `I32`, `U8`) fail with `FerrumError::Unsupported`.
4. **Typed DType dispatch**:
   - `DType::F32` -> runs `ops::rms_norm_f32` directly on `&[f32]`.
   - `DType::F16` -> converts `f16 -> f32`, computes in `f32`, rounds back `f32 -> f16`, returns an `F16` `Tensor`.
   - `DType::Bf16` -> converts `bf16 -> f32`, computes in `f32`, rounds back `f32 -> bf16`, returns a `Bf16` `Tensor`.

## Architecture and data flow

```mermaid
flowchart TD
  Caller["Caller / Future ferrum-engine<br/>(depends only on `&dyn Backend`)"]
  Factory["select_backend(Device)<br/>Cpu -> Ok(Box&lt;CpuBackend&gt;)<br/>Cuda(_) -> Err(Unsupported) in P01"]
  Trait["trait Backend: Send + Sync<br/>allocate, upload, download,<br/>add, matmul, rms_norm, rope,<br/>softmax, silu, silu_mul, attention"]
  Cpu["CpuBackend (ZST)<br/>1. Validate Device == Cpu<br/>2. Validate Contiguous Layout<br/>3. Validate Matching Float DType<br/>4. Dispatch F32 / F16 / Bf16"]
  Cuda["CudaBackend (Planned P02)<br/>Explicit H2D/D2H, CUDA kernels, cuBLAS"]

  Caller --> Factory
  Factory --> Trait
  Trait --> Cpu
  Trait -.-> Cuda
```

### Supported vs unsupported matrix (P01 `CpuBackend`)

| Operation / Case | `F32` | `F16` | `Bf16` | `I32` / `U32` / `U8` | Non-contiguous | `Device::Cuda(_)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `allocate`, `upload`, `download` | Supported | Supported | Supported | Supported (IDs/masks) | Materialized by `upload`/`download` | `Err(Unsupported)` / `Err(DeviceMismatch)` |
| `add`, `matmul`, `rms_norm`, `rope`, `softmax`, `silu`, `silu_mul`, `attention` | Native FP32 | FP32-accum -> F16 | FP32-accum -> Bf16 | `Err(Unsupported)` | `Err(Unsupported)` (call `.contiguous()`) | `Err(DeviceMismatch)` |

## Implementation steps and code walkthrough

- [crates/ferrum-tensor/src/backend.rs](../../crates/ferrum-tensor/src/backend.rs):
  - `Backend` trait (`L19`): Object-safe, `Send + Sync`, defining `name`, `device`, `supports_compute_dtype`, `allocate`, `upload`, `download`, `add`, `matmul`, `rms_norm`, `rope`, `softmax`, `silu`, `silu_mul`, and `attention`.
  - `CpuBackend` (`L69`): Zero-sized struct with validation helpers (`validate_input`, `validate_float_dtype`, `validate_matching_float_inputs`, `convert_to_f32`, `build_float_result`, `L71`–`L133`) and `impl Backend for CpuBackend` (`L135`–`L292`).
  - `select_backend` (`L298`): Returns `Box<dyn Backend>` for `Device::Cpu` and explicit `Err(FerrumError::Unsupported)` for `Device::Cuda(_)` (zero silent CPU fallback).
  - Unit tests (`L311`–`L408`): Composes a multi-op Transformer sub-block (`rms_norm -> silu_mul -> add`) through `&dyn Backend` across `F32`, `F16`, and `Bf16`, and tests every error contract (`DTypeMismatch`, integer math rejection, non-contiguous rejection, `Cuda(0)` unsupported).
- [crates/ferrum-tensor/tests/pytorch_reference.rs](../../crates/ferrum-tensor/tests/pytorch_reference.rs): Integration test `cpu_f16_and_bf16_dispatch_stays_within_half_precision_bounds` verifies `F16` (`atol=2e-2, rtol=2e-2`) and `Bf16` (`atol=6e-2, rtol=5e-2`) across all 8 operators against PyTorch reference values.

#### Annotated excerpt — unified input validation (`crates/ferrum-tensor/src/backend.rs:97-118`)
```rust
fn validate_matching_float_inputs(&self, tensors: &[&Tensor], op: &str) -> Result<DType> {
    let first = tensors.first().ok_or_else(|| FerrumError::Internal {
        message: format!("{op} called with zero input tensors"),
    })?;
    self.validate_input(first)?;            // Device == Cpu && contiguous layout
    let expected_dtype = first.dtype();
    self.validate_float_dtype(expected_dtype, op)?; // F32, F16, or Bf16 only

    for &t in &tensors[1..] {
        self.validate_input(t)?;
        if t.dtype() != expected_dtype {    // No hidden mixed-precision cast
            return Err(FerrumError::DTypeMismatch {
                expected: expected_dtype,
                actual: t.dtype(),
            });
        }
    }
    Ok(expected_dtype)
}
```

## Why this design? Alternatives and trade-offs

See [ADR 0002](../adr/0002-p01-tensor-storage-and-backend-trait.md).

| Decision | Chosen approach | Alternative considered | Trade-off |
| :--- | :--- | :--- | :--- |
| Object safety | `trait Backend: Send + Sync` (`&dyn Backend`, `Box<dyn Backend>`) | Generic associated types (`type Storage`) | Runtime backend selection with clean function signatures; negligible vtable call overhead compared to tensor compute time. |
| Half-precision CPU reference | Upcast `F16`/`Bf16` -> `F32` compute -> round back | Restrict CPU to `F32` only | Validates typed `F16`/`Bf16` dispatch before GPU kernels exist and mirrors Tensor Core FP32-accumulation math; allocates temporary `Vec<f32>` on CPU reference path. |
| No hidden fallback | `select_backend(Device::Cuda(_))` returns `Err(Unsupported)` in P01 | Silently return `CpuBackend` | Prevents fake GPU test passes or unexpected slow CPU runs. |

## Safety, complexity and memory costs

- **Safety**: `#![forbid(unsafe_code)]`; `Send + Sync` prepares `Backend` for Tokio serving and dedicated GPU worker threads in P02–P04.
- **Complexity**: Validation is $O(R)$ per input tensor; `F16`/`Bf16` CPU reference conversion adds $O(N)$ linear conversion work.
- **Memory cost**: `CpuBackend` is a ZST (`0` bytes). `F16`/`Bf16` CPU dispatch allocates temporary `Vec<f32>` buffers during reference execution; Phase P02 CUDA kernels will operate directly on 16-bit VRAM buffers.

## Commands and actual test results

Ran on `2026-12-26`, `rustc 1.101.0`, Windows 11 Build 26300:

| Check | Exact Command | Result | Summary |
| :--- | :--- | :--- | :--- |
| Format check | `cargo fmt --all -- --check` | **PASS** (exit 0) | 0 diffs |
| Clippy (CPU) | `cargo clippy --workspace --all-targets -- -D warnings` | **PASS** (exit 0) | 0 warnings |
| Clippy (CUDA) | `cargo clippy --workspace --all-targets --features ferrum-cli/cuda -- -D warnings` | **PASS** (exit 0) | 0 warnings |
| Workspace Tests (CPU) | `cargo test --workspace --locked` | **PASS** (exit 0) | **41 passed, 0 failed** (`ferrum-core`: 18, `ferrum-cuda`: 3, `ferrum-tensor` unit: 12, `pytorch_reference`: 2, `ferrum-cli` unit: 3, `doctor_cli`: 3) |
| Workspace Tests (CUDA) | `cargo test --workspace --features ferrum-cli/cuda --locked` | **PASS** (exit 0) | **40 passed, 0 failed** (live RTX 5070 Driver API probe + all P01 tests) |

## Failures and debugging notes

1. **Clippy `clippy::wrong_self_convention` on `Copy` ZST `CpuBackend`**: Helper methods `fn to_f32_data(&self, ...)` and `fn from_f32_result(&self, ...)` tripped Clippy `-D warnings` because Rust convention expects `to_*` on `Copy` types to take `self` by value and `from_*` to take no `self`. Fix: turned them into clean associated helpers `Self::convert_to_f32(tensor)` and `Self::build_float_result(data, dims, dtype)` (`crates/ferrum-tensor/src/backend.rs:120-132`).

## Interview questions and answers

### Questions
1. Why must the `Backend` trait require explicit `upload()` and `download()` methods instead of letting `matmul()` automatically copy tensors between CPU and GPU?
2. What does it mean for a Rust trait to be **object-safe** (`dyn Backend`), and why is `Send + Sync` important on `Backend`?
3. Why does `CpuBackend` accumulate `F16` and `Bf16` reductions (like `softmax` and `rms_norm`) in `F32` before casting back to 16-bit?
4. What are all four contract checks `CpuBackend` performs before executing any floating-point operator?
5. Why should `select_backend(Device::Cuda(0))` return `Err(FerrumError::Unsupported)` in P01 rather than falling back to `CpuBackend`?

### Answers
1. PCIe host-to-device and device-to-host copies are orders of magnitude slower than GPU compute and require synchronization. Making transfers explicit forces every copy to be visible, measurable, and intentional rather than hiding 100x slowdowns inside decode loops.
2. An object-safe trait avoids generic methods and `Self`-by-value returns, allowing Rust to construct a vtable for `&dyn Backend` or `Box<dyn Backend>` so the runtime picks CPU or CUDA from runtime flags. `Send + Sync` allows safely sharing or moving the backend handle across async server tasks and worker threads.
3. In `F16`, values overflow above `65,504`, and `Bf16` has only 7 mantissa bits. Summing squares or dot products directly in 16-bit overflows or loses precision; accumulating in `F32` preserves accuracy and matches NVIDIA Tensor Core FP16/BF16-with-FP32-accumulation hardware.
4. (1) Device equals `self.device()` (`Cpu`), (2) every input has contiguous row-major layout, (3) all inputs share the same supported float dtype (`F32`/`F16`/`Bf16`), and (4) operator-specific shape and scalar invariants hold.
5. Silent fallback misleads users and invalidates GPU tests and benchmarks. Explicit errors guarantee an unimplemented CUDA backend is reported honestly until P02 delivers verified GPU execution.

## Hands-on exercise

1. Inspect `run_block_via_dyn_backend` in [crates/ferrum-tensor/src/backend.rs](../../crates/ferrum-tensor/src/backend.rs#L314-L323).
2. Add a new test helper that chains `rope` -> `attention(..., causal = true)` using ONLY `&dyn Backend` (no direct mention of `CpuBackend`).
3. Pass a transposed `q` tensor into your helper and assert it fails with `FerrumError::Unsupported`, then call `q.contiguous()?` and verify the call succeeds for both `F32` and `F16`.
4. Run `cargo test -p ferrum-tensor` to verify your test passes.

## Sources and next step

- The Rust Book — Trait Objects (`dyn Trait`, `Send`, `Sync`): https://doc.rust-lang.org/book/ch17-02-trait-objects.html
- `half` crate (`f16` / `bf16`): https://docs.rs/half/2.7.1/
- [ADR 0002: Tensor Storage Ownership, Contiguous-First Layout, and Backend Trait](../adr/0002-p01-tensor-storage-and-backend-trait.md)
- Next step: **Stop at the P01 gate** for owner review and explanation in your own words before starting **P02 — CUDA execution layer**.
