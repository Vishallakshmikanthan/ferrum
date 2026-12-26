# P01-T01: Tensor Metadata and CPU Buffers
Status: verified

## What problem does this solve?

Every neural network operation reads and writes multi-dimensional arrays called **tensors**. A GPU kernel, however, only sees a flat 1-D array of bytes in memory. The runtime must bridge those two worlds by storing exact tensor metadata—**dtype**, **shape**, **strides**, **storage offset**, and **device**—alongside safe memory ownership.

In AI inference systems, bugs in tensor metadata cause severe failures:
- **Integer overflow** when computing `numel * dtype_size` wraps a huge dimension into a tiny buffer allocation, leading to out-of-bounds memory writes in later CUDA kernels.
- **Dangling pointers or double frees** when multiple tensor views (such as a reshaped or sliced weight matrix) share the same memory buffer without reference-counted ownership.
- **Unaligned pointer casts** when raw byte arrays (`Vec<u8>`) are unsafely cast to `&[f32]`.
- **Silent out-of-bounds reads** when a view's `storage_offset` or `strides` reaches past the end of its backing storage.

In **P01-T01**, we apply core Rust foundations (**ownership**, **borrowing**, **RAII**, **`Result`**, **`Arc`**, and **checked arithmetic**) to build FERRUM's pure-safe (`#![forbid(unsafe_code)]`) tensor metadata layer in `ferrum-core` and owned/shared CPU tensor buffers in `ferrum-tensor`.

## Prerequisites and glossary

Complete [P00-T01](P00-T01-environment-and-hardware-probe.md) and [P00-T02](P00-T02-workspace-doctor-and-manifest.md) first. See [GLOSSARY.md](GLOSSARY.md) for the cumulative glossary.

| Term | Acronym | Plain definition |
| :--- | :--- | :--- |
| Atomic Reference Counting | `Arc<T>` | Thread-safe smart pointer in Rust that shares read-only ownership of heap data and drops it when the last handle disappears. |
| Borrowing | `&T` / `&mut T` | Temporarily lending access to data without transferring ownership; Rust enforces either many shared reads (`&T`) or one exclusive write (`&mut T`). |
| Checked Arithmetic | — | Math methods (`checked_mul`, `checked_add`) that return `Option<T>` (`None` on overflow) instead of silently wrapping in release builds. |
| Contiguous (Row-Major) Layout | — | Memory layout where the rightmost axis changes fastest (`stride[last] == 1`) and elements sit back-to-back with no gaps. |
| Data Type | `DType` | Numeric representation of each tensor element (`F32`, `F16`, `Bf16`, `I32`, `U32`, `U8`). |
| Ownership | — | Rust rule that every value has one owner; when the owner goes out of scope, Rust runs its destructor automatically. |
| Resource Acquisition Is Initialization | RAII | Pattern where acquiring a resource (heap buffer, later GPU memory) ties its lifetime to an object whose `Drop` implementation always releases it. |
| Shape | — | Ordered list of axis lengths (for example, `[2, 3, 4]` has rank 3 and `24` elements). |
| Storage Offset | — | Number of elements to skip from the start of backing storage before element `(0, 0, ...)` of a tensor view. |
| Stride | — | Number of elements to step forward in flat backing storage when incrementing an index along a given axis by `1`. |

## Worked example (small numbers)

Consider a 2-D matrix `A` with shape `[2, 3]` stored in flat row-major memory:

```text
Flat storage (6 elements): [10, 20, 30, 40, 50, 60]
Index in flat storage:       0   1   2   3   4   5
```

1. **Row-major contiguous strides**:
   - Last axis (columns, length `3`): `stride[1] = 1`.
   - First axis (rows, length `2`): `stride[0] = stride[1] * dim[1] = 1 * 3 = 3`.
   - So `shape = [2, 3]`, `strides = [3, 1]`, `storage_offset = 0`.
2. **Linear index formula** for coordinate `(r, c)`:
   $$\text{flat\_index}(r, c) = \text{storage\_offset} + r \cdot \text{stride}[0] + c \cdot \text{stride}[1]$$
   - For `(1, 2)`: $0 + 1 \cdot 3 + 2 \cdot 1 = 5 \rightarrow \text{value } 60$.
3. **Zero-copy transpose (`A.transpose(0, 1)`)**:
   - Swap `shape` and `strides`: `shape = [3, 2]`, `strides = [1, 3]`, `storage_offset = 0`.
   - Shares the exact same `Arc<Storage>` (refcount becomes `2`, zero bytes copied).
   - Element `(2, 1)` maps to $0 + 2 \cdot 1 + 1 \cdot 3 = 5 \rightarrow 60$, equal to `A[1, 2]`.
   - Expected contiguous strides for `[3, 2]` are `[2, 1]`, which does not match `[1, 3]`, so `is_contiguous() == false`.
4. **Zero-copy narrow (`A.narrow(0, 1, 1)`)** (slice row `1` only):
   - `shape = [1, 3]`, `strides = [3, 1]`, `storage_offset = 0 + 1 * 3 = 3`.
   - Required backing elements = `(3 + 0*3 + 2*1) + 1 = 6 <= 6` (in bounds!).
   - Contiguous? Yes (`dim[0] == 1`, `dim[1] == 3` with `stride[1] == 1`), so `as_f32_slice()` returns `&[40.0, 50.0, 60.0]` with zero copy!
5. **Byte length & overflow check**:
   - For `DType::F32` (`4` bytes): `6 * 4 = 24` bytes.
   - For `Shape::new([usize::MAX, 2])` and `Shape::new([0, usize::MAX, 2])`: checked multiplication returns `Err(FerrumError::Overflow)`.

## Architecture and data flow

```mermaid
flowchart LR
  Core["ferrum-core<br/>dtype.rs, device.rs, shape.rs, error.rs<br/>(DType, Device, Shape, Strides,<br/>TensorLayout, FerrumError)"]
  Storage["ferrum-tensor::storage<br/>(CpuBuffer enum, Storage,<br/>Arc&lt;Storage&gt; RAII ownership)"]
  Tensor["ferrum-tensor::tensor<br/>(Tensor view: dtype + layout +<br/>device + Arc&lt;Storage&gt;)"]

  Core --> Storage
  Core --> Tensor
  Storage --> Tensor
```

### Data-flow trace (`a.transpose(0, 1)?.contiguous()?`)
1. `Tensor::from_f32` (`crates/ferrum-tensor/src/tensor.rs:43`) validates `Shape::new([2, 3])`, confirms `data.len() == 6`, builds `TensorLayout::contiguous`, wraps `CpuBuffer::F32(data)` in `Arc::new(Storage::Cpu(...))`, and validates bounds (`required_storage_elements() <= 6`).
2. `a.transpose(0, 1)` (`tensor.rs:264`) swaps axes and strides in `TensorLayout::transpose` (`crates/ferrum-core/src/shape.rs:299`) and clones `Arc<Storage>` in $O(1)$ (strong refcount `1 -> 2`).
3. Calling `t.as_f32_slice()` (`tensor.rs:191`) calls `layout.require_contiguous()` (`shape.rs:226`), returning `Err(FerrumError::Unsupported)` because `strides [1, 3]` is non-contiguous.
4. Calling `t.contiguous()` (`tensor.rs:278`) walks coordinates in row-major order via `collect_row_major_indices` (`tensor.rs:352`) using `layout.checked_linear_index`, allocates a fresh contiguous `CpuBuffer::F32` with `[10, 40, 20, 50, 30, 60]`, and returns an offset-0 contiguous `Tensor`.

## Implementation steps and code walkthrough

### `ferrum-core` (`#![forbid(unsafe_code)]`)
- [crates/ferrum-core/src/dtype.rs](../../crates/ferrum-core/src/dtype.rs): `DType` (`L12`), `size_bytes`, `alignment_bytes`, `is_float`, `name`, `checked_byte_len` (`L27`–`L67`).
- [crates/ferrum-core/src/device.rs](../../crates/ferrum-core/src/device.rs): `Device` (`L10`) with `Cpu` and `Cuda(usize)`, helpers (`L17`–`L35`).
- [crates/ferrum-core/src/shape.rs](../../crates/ferrum-core/src/shape.rs): `Shape` (`L19`), `Strides` (`L128`), and `TensorLayout` (`L158`) implementing `contiguous`, `with_strides`, `is_contiguous`, `require_contiguous`, `required_storage_elements`, `validate_bounds`, `checked_linear_index`, `transpose`, and `narrow`.
- [crates/ferrum-core/src/error.rs](../../crates/ferrum-core/src/error.rs): Added `OutOfBounds`, `DeviceMismatch`, and `DTypeMismatch` variants inside `FerrumError` (`L16`).

### `ferrum-tensor` (`#![forbid(unsafe_code)]`)
- [crates/ferrum-tensor/Cargo.toml](../../crates/ferrum-tensor/Cargo.toml): Depends on `ferrum-core` and `half 2.7.1`.
- [crates/ferrum-tensor/src/storage.rs](../../crates/ferrum-tensor/src/storage.rs): `CpuBuffer` (`L11`) with typed `Vec<T>` variants (`F32`, `F16`, `Bf16`, `I32`, `U32`, `U8`), `zeros`, `from_f32_slice`, and typed slice borrow helpers; `Storage` (`L168`) wrapping `Cpu(CpuBuffer)`.
- [crates/ferrum-tensor/src/tensor.rs](../../crates/ferrum-tensor/src/tensor.rs): `Tensor` (`L15`), checked constructors (`zeros`, `from_f32`, `from_f16`, `from_bf16`, `from_i32`, `from_u32`, `from_u8`, `from_f32_with_dtype`, `from_storage`), metadata inspectors, slice borrow methods (`as_f32_slice`, etc.), `to_vec_f32`, zero-copy views (`reshape`, `transpose`, `narrow`), and `contiguous`.

#### Annotated excerpt — checked bounds calculation (`crates/ferrum-core/src/shape.rs:240-260`)
```rust
pub fn required_storage_elements(&self) -> Result<usize> {
    if self.shape.is_empty() {
        return Ok(self.storage_offset); // Empty view only needs offset <= storage.len()
    }

    let mut max_index = self.storage_offset;
    for (&dim, &stride) in self.shape.dims().iter().zip(self.strides.as_slice().iter()) {
        let max_coord = dim - 1;        // Safe: non-empty guarantees every dim >= 1
        let span = max_coord.checked_mul(stride).ok_or(FerrumError::Overflow {
            context: "tensor layout span calculation",
        })?;
        max_index = max_index.checked_add(span).ok_or(FerrumError::Overflow {
            context: "tensor layout max index calculation",
        })?;
    }

    max_index.checked_add(1).ok_or(FerrumError::Overflow {
        context: "tensor required storage elements",
    })
}
```

## Why this design? Alternatives and trade-offs

See [ADR 0002](../adr/0002-p01-tensor-storage-and-backend-trait.md).

| Decision | Chosen approach | Alternative considered | Trade-off |
| :--- | :--- | :--- | :--- |
| CPU backing buffer | Typed enum `CpuBuffer { F32(Vec<f32>), F16(Vec<f16>), ... }` | Raw `Vec<u8>` with `unsafe` slice casts | Guarantees element alignment at compile time with zero `unsafe`; requires matching enum variants when adding new dtypes. |
| Shared storage | Immutable `Arc<Storage>` | Copy `Vec<T>` on every view or `Arc<Mutex<...>>` | Zero-copy views (`reshape`, `transpose`, `narrow`) with `Send + Sync` safety and zero lock contention; mutations produce new outputs. |
| Offset units | Element offset (`usize`) | Byte offset | Keeps `offset + idx * stride` uniform and prevents misaligned element offsets. |
| Contiguous-first rule | Allow creating non-contiguous views, reject them in compute ops unless `.contiguous()` is called | Silently copy inside every op | Eliminates hidden allocations in decode loops; callers explicitly decide where layout materialization occurs. |

## Safety, complexity and memory costs

- **Safety**: `#![forbid(unsafe_code)]` in both `ferrum-core` and `ferrum-tensor`. Every `Shape`, `TensorLayout`, and `Tensor` enforces checked overflow and bounds at construction time.
- **Time complexity**:
  - `Shape::new`, `TensorLayout::contiguous`, `is_contiguous`, `transpose`, `narrow`, `reshape`: $O(R)$ where $R$ is rank (typically $\le 4$).
  - `Tensor::clone`: $O(1)$ atomic reference count increment; `0` bytes copied.
  - `contiguous()`: $O(N \cdot R)$ time where $N$ is `numel`.
- **Memory cost**: Each `Tensor` handle holds ~80–120 bytes of metadata plus one `Arc` pointer. Backing heap storage is freed automatically by RAII (`Drop`) when `storage_ref_count()` hits `0`.

## Commands and actual test results

Ran on `2026-12-26`, `rustc 1.101.0`, Windows 11 Build 26300 (`x86_64-pc-windows-msvc`):

| Check | Exact Command | Result | Summary |
| :--- | :--- | :--- | :--- |
| Core & Tensor unit tests | `cargo test --workspace --locked` | **PASS** (exit 0) | `ferrum-core`: **18 passed** (including `dtype`, `device`, `shape` overflow/transpose/narrow/bounds tests); `ferrum-tensor::tensor`: **3 passed** (refcounts, zero-copy views, `contiguous`, CUDA rejection) |
| Formatting & Clippy | `cargo fmt --all -- --check` & `cargo clippy --workspace --all-targets -- -D warnings` | **PASS** (exit 0) | 0 diffs, 0 warnings |

## Failures and debugging notes

1. **Cargo `unused_workspace_dependencies` warning in Rust `1.101.0`**: Adding `ferrum-tensor = { path = "crates/ferrum-tensor" }` to `[workspace.dependencies]` in root `Cargo.toml` before any sibling crate depended on `ferrum-tensor` triggered a manifest warning (`cargo::unused_workspace_dependencies`). Fix: removed the unused `[workspace.dependencies]` entry while keeping `"crates/ferrum-tensor"` in `[workspace.members]`; we will add it back in P02/P03 when another crate consumes `ferrum-tensor`.

## Interview questions and answers

### Questions
1. Why must a tensor library use checked arithmetic (`checked_mul`, `checked_add`) when calculating `numel` and byte lengths from user or model-file dimensions?
2. How does Rust's `Arc<Storage>` let `transpose()` and `narrow()` avoid copying data while still guaranteeing memory safety?
3. Why is a typed `enum CpuBuffer` (`Vec<f32>`, `Vec<f16>`, ...) safer than storing `Vec<u8>` and casting pointers to `&[f32]`?
4. Given a contiguous tensor of shape `[2, 3, 4]`, what are its strides, and what flat index corresponds to coordinate `(1, 2, 3)`?
5. Why does a dimension of size `1` (for example shape `[1, 4]` with strides `[99, 1]`) still count as contiguous in row-major memory?

### Answers
1. In Rust release builds, unchecked `usize` multiplication wraps silently. A malformed header with huge dimensions could wrap to a tiny byte count, allocate an undersized buffer, and cause out-of-bounds memory corruption in later CUDA FFI kernels. Checked arithmetic converts overflow into a deterministic `Err(FerrumError::Overflow)` before allocation.
2. `Arc<Storage>` gives shared read-only ownership with an atomic reference count. `transpose()` and `narrow()` compute a new `TensorLayout`, validate `required_storage_elements <= storage.len()`, and clone the `Arc`. Because `Storage` is immutable behind `Arc`, no view can race or dangle, and RAII frees the heap buffer when the final `Tensor` drops.
3. `Vec<u8>` has alignment `1`, whereas `f32` requires alignment `4`. Casting an unaligned `*const u8` to `&[f32]` is undefined behavior in Rust. Storing typed `Vec<T>` variants in `CpuBuffer` guarantees proper alignment with `#![forbid(unsafe_code)]`.
4. Strides are `[3 * 4, 4, 1] = [12, 4, 1]`. Coordinate `(1, 2, 3)` maps to $1 \cdot 12 + 2 \cdot 4 + 3 \cdot 1 = 23$.
5. An axis of length `1` only permits index `0`, so its stride is always multiplied by `0` in `idx * stride`, meaning iteration visits consecutive addresses with stride `1`.

## Hands-on exercise

You can perform this exercise independently without the coding agent:
1. Open [crates/ferrum-core/src/shape.rs](../../crates/ferrum-core/src/shape.rs) and inspect `TensorLayout::narrow` (`L321`).
2. By hand, calculate `shape`, `strides`, `storage_offset`, `required_storage_elements`, and `is_contiguous()` for a `[4, 5]` tensor narrowed along axis `1` with `start = 2`, `len = 3`.
3. Add a unit test in [crates/ferrum-tensor/src/tensor.rs](../../crates/ferrum-tensor/src/tensor.rs) constructing that narrowed view, assert `is_contiguous() == false`, call `.contiguous()`, and assert the output contains columns `2, 3, 4` of each of the 4 rows.
4. Run `cargo test -p ferrum-tensor` to verify your test passes.

## Sources and next step

- The Rust Programming Language — Ownership, Borrowing, `Result`, Smart Pointers (`Arc`, `Drop`): https://doc.rust-lang.org/book/
- PyTorch Tensor Strides & Contiguity Semantics: https://pytorch.org/docs/stable/tensor_attributes.html
- [ADR 0002: Tensor Storage Ownership, Contiguous-First Layout, and Backend Trait](../adr/0002-p01-tensor-storage-and-backend-trait.md)
- Next step: [P01-T02: CPU Reference Operators and PyTorch Differential Tests](P01-T02-cpu-reference-ops-and-pytorch-differential-tests.md).
