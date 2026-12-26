# ADR 0010: Isolating Experimental Native CUDA Rust (`cutile-rs`, `cuda-oxide`, Lean 4 Preview) from FERRUM's Stable Runtime

- **Status**: Accepted (Phase P09, verified 2026-12-26)
- **Date**: 2026-12-26
- **Deciders**: FERRUM engineering & learning contract (`AGENTS.md`, `IMPLEMENTATION.md`)

## Context

Through Phase P08, FERRUM's stable execution path uses safe host Rust (`rustc 1.101.0`, zero `bindgen`, `#![forbid(unsafe_code)]` across 8 of 9 crates) paired with `nvcc`-compiled CUDA C++ kernels inside `crates/ferrum-cuda/`. Phase P09 evaluates NVIDIA's official experimental native CUDA Rust platform (`NVIDIA/cuda-rust`, Apache-2.0):
- **`cutile-rs`** (Tile IR model, JIT via `tileiras.exe`, stable Rust `1.89+`, `0` `unsafe`).
- **`cuda-oxide`** (SIMT model, custom `rustc_codegen_cuda.dll` backend pinned to Rust `1.99.1`, AOT PTX via Pliron + LLVM 23, plus preview compile-time Lean 4 `#[verify]` proofs and Linux-only `cute-rs-preview`).

Both tracks are explicitly labeled early-stage alpha research software by NVIDIA, require `libclang.dll` (`bindgen`), and in `cuda-oxide`'s case require a pinned older compiler (`1.99.1` with `rustc-dev`), `LLVM 23.1.6`, and `libffi 3.8.2`.

## Decision

1. **Strict workspace isolation (`exclude = ["experiments"]` in root `Cargo.toml`)**:
   - Place all native CUDA Rust experiments under `experiments/cuda-rust/` in three standalone pinned sub-workspaces, each with its own `rust-toolchain.toml` and committed `Cargo.lock`:
     - `experiments/cuda-rust/cutile-exp/` (stable Rust `1.101.0`, pinned to `NVIDIA/cuda-rust` commit `92b68869333f8dc16146657942d95db292932b78`).
     - `experiments/cuda-rust/oxide-exp/` (pinned Rust `1.99.1`, pinned to tag `cuda-oxide/v0.5.0` commit `32b93c104dc6e6445a9884f8e16f4862f2da951f`).
     - `experiments/cuda-rust/oxide-verify-exp/` (pinned Rust `1.99.1`, Lean 4 `v4.33.1` `#[verify]` positive & compile-fail proof experiments).
   - Never add `cutile` or `cuda-oxide` dependencies to any stable crate in `crates/`.
2. **SHA-256 verified user-local Windows provisioning (`experiments/cuda-rust/scripts/`)**:
   - Store downloaded LLVM 23.1.6 (`263 MB`) and `libffi 3.8.2` outside the git repository (`%LOCALAPPDATA%\ferrum-cuda-rust-deps`) with exact SHA-256 digests matching NVIDIA's Windows CI, plus `env.ps1` auto-discovering MSVC/Windows SDK UCRT headers for `bindgen`.
3. **Pin `cutile-exp` to commit `92b6886933` instead of crates.io `0.5.1`**:
   - Published crates.io `cuda-bindings 0.5.1` fails to compile on Windows MSVC with 15 `E0308` signed-vs-unsigned C enum mismatches (`i32` vs `u32`) in `cuda-core 0.5.1`. Commit `92b6886933` includes upstream's `positive_enums` MSVC fix.
4. **Honest verification & platform boundaries**:
   - Document `cute-rs-preview` GPU codegen (`libCutlassCompiler.so 4.8.1`) honestly as **BLOCKED on native Windows** (`windows x86_64` rejected by `cargo oxide toolchain install cutlass`), while reporting pure-Rust `cute-layout` (`67/67` unit tests passing on Windows).
   - Document precisely what Lean 4 `#[verify]` proves (bounds, race freedom, disjoint writes, coverage, uniform barriers, PTX `trap;` elision) vs what it does **not** prove (math formula correctness, FP rounding, TCB).

## Consequences

### Measured Results (RTX 5070 Laptop GPU, `sm_120`, CUDA `13.5`, Windows 11)
- **Performance (`benchmarks/results/p09_cuda_rust_bench.json`, `50` CUDA-event iters)**:
  - `cuda-oxide` SIMT Rust matches `nvcc` CUDA C++ within **`0.1%–2%`** across all bandwidth-bound shapes (`vector_add N=16M`: `349.1` vs `348.7 GB/s`; `rms_norm 4096x4096`: `341.2` vs `340.7 GB/s`; Qwen2.5 `512x896`: `14.98` vs `14.69 us`).
  - `cutile-rs` Tile IR hits **`98.6%`** of CUDA C++ on DRAM `vector_add` (`343.8 GB/s`) with **zero `unsafe`**, but trails SIMT by **`1.38x–3.97x`** on 2-pass multi-tile `RMSNorm` (`247.0 GB/s` at `4096x4096`; `58.3 us` vs `14.7 us` at `512x896`) and pays `167–334 ms` cold JIT latency per new specialization.
- **Safety & Formal Verification**:
  - `6/6` `compute-sanitizer` runs across all three experiment binaries (`memcheck --leak-check full` + `racecheck`) reported **`0 bytes leaked`, `0 errors`, `0 hazards`**.
  - Live Lean 4 `v4.33.1` verification proved both `vecadd_verified` and zero-`unsafe` shared-memory `block_sq_sum_verified` with `0 sorryAx`, elided all `4` `mir.assert` checks (`0` PTX `trap;` blocks), and rejected both deliberate shared-memory data race (`omega` counterexample) and divergent barrier bugs at compile time.
- **Production Readiness Decision**:
  - **Keep CUDA C++ (`nvcc`) as FERRUM's stable kernel backend.** Neither `cutile-rs` nor `cuda-oxide` is production-ready today (`cuda-bindings 0.5.1` Windows breakage, pinned `rustc 1.99.1` / `rustc-dev` requirement, alpha API churn, and `cutile-rs` cold JIT / multi-tile reduction overhead). Re-evaluate once `cuda-oxide` tracks stable Rust or `cutile-rs` ships stable Windows crates.

## Alternatives Considered
- **Integrating `cuda-oxide` behind a Cargo feature in `crates/ferrum-cuda`**: Rejected; breaks stable `rustc 1.101.0` builds because `cuda-oxide` requires `rustc 1.99.1` + custom codegen backend.
- **Using WSL2 Linux to unblock `cute-rs-preview`**: Out of scope for native Windows reproducibility; keeping `cute-rs-preview` honestly marked `BLOCKED` on Windows accurately reflects upstream binary support.

## References
- [P09-T01](../learning/P09-T01-cuda-rust-releases-toolchain-and-hello-kernels.md), [P09-T02](../learning/P09-T02-rmsnorm-port-and-cuda-cpp-comparison.md), [P09-T03](../learning/P09-T03-lean-verification-and-cute-rs-preview.md)
- `https://github.com/NVIDIA/cuda-rust` (`Apache-2.0`)
