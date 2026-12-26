# FERRUM Phase P09 — Experimental Native CUDA Rust Workspace

> **Experimental / Alpha Warning**: NVIDIA CUDA Rust (`cutile-rs`, `cuda-oxide v0.5.0`, Lean 4 `#[verify]` preview, `cute-rs-preview`) is early-stage research software. It is **not** production-ready and is **strictly isolated** from FERRUM's stable runtime (`exclude = ["experiments"]` in the root `Cargo.toml`).

## Pinned Versions & Commits

| Track | Sub-workspace | Upstream Release / Pinned Commit | Rust Toolchain | License |
| :--- | :--- | :--- | :--- | :--- |
| **cuTile Rust** (Tile IR model) | [`cutile-exp/`](cutile-exp/) | `NVIDIA/cuda-rust` commit `92b68869333f8dc16146657942d95db292932b78` (`cutile 0.6.0-dev`; includes Windows MSVC `cuda-bindings` enum fix missing in crates.io `0.5.1`) | Stable `1.101.0` (`cutile-exp/rust-toolchain.toml`) | Apache-2.0 |
| **cuda-oxide** (SIMT model) | [`oxide-exp/`](oxide-exp/) | Tag `cuda-oxide/v0.5.0` (commit `32b93c104dc6e6445a9884f8e16f4862f2da951f`) | Pinned `1.99.1` with `rust-src`, `rustc-dev`, `llvm-tools` (`oxide-exp/rust-toolchain.toml`) | Apache-2.0 |
| **Lean 4 `#[verify]` preview** | [`oxide-verify-exp/`](oxide-verify-exp/) | Tag `cuda-oxide/v0.5.0` (commit `32b93c104dc6e6445a9884f8e16f4862f2da951f`) + `leanprover/lean4:v4.33.1` | Pinned `1.99.1` + Lean `v4.33.1` (`elan`) | Apache-2.0 |

## Windows 11 (`x86_64-pc-windows-msvc`) Setup & Reproduction

1. **Provision SHA-256 verified Windows build dependencies** (installs LLVM `23.1.6` + `libffi 3.8.2` into `%LOCALAPPDATA%\ferrum-cuda-rust-deps`, outside the repository, and installs Rust `1.99.1` via `rustup`):
   ```powershell
   powershell -ExecutionPolicy Bypass -File experiments\cuda-rust\scripts\setup_windows_deps.ps1
   ```
2. **Activate environment variables** in your PowerShell session (sets `CUDA_TOOLKIT_PATH`, `LIBCLANG_PATH`, `CUDA_OXIDE_LLC`, `LIBFFI_*`, and MSVC/Windows SDK `INCLUDE`/`LIB`/`BINDGEN_EXTRA_CLANG_ARGS`):
   ```powershell
   . .\experiments\cuda-rust\scripts\env.ps1
   ```
3. **Run `cutile-rs` vector-add & RMSNorm benchmark** (uses stable Rust `1.101.0` + CUDA `13.5` `tileiras.exe`):
   ```powershell
   Push-Location experiments\cuda-rust\cutile-exp
   cargo run --release -- --output ..\..\..\benchmarks\results\p09_cutile_bench.json
   Pop-Location
   ```
4. **Install `cargo-oxide` (pinned to `cuda-oxide/v0.5.0`) and run `cuda-oxide` benchmark**:
   ```powershell
   cargo +1.99.1 install --locked --git https://github.com/NVIDIA/cuda-rust.git --rev 32b93c104dc6e6445a9884f8e16f4862f2da951f cargo-oxide
   Push-Location experiments\cuda-rust\oxide-exp
   cargo oxide setup
   cargo oxide doctor
   cargo oxide run --arch sm_120 -- --output ..\..\..\benchmarks\results\p09_oxide_bench.json
   Pop-Location
   ```
5. **Run Lean 4 `#[verify]` positive & negative compile-fail proofs** (requires `elan` with `leanprover/lean4:v4.33.1`):
   ```powershell
   Push-Location experiments\cuda-rust\oxide-verify-exp
   cargo oxide run --arch sm_120                                            # Positive proofs (0 sorryAx, 0 PTX trap;)
   cargo oxide build --arch sm_120 -- --release --features buggy_race       # Rejected by Lean 4 omega (shared race)
   cargo oxide build --arch sm_120 -- --release --features buggy_divergent_barrier # Rejected by Lean 4 (divergent barrier)
   Pop-Location
   ```
6. **Note on `cute-rs-preview`**: `cargo oxide toolchain install cutlass` fails closed on Windows because NVIDIA's pinned `libCutlassCompiler.so 4.8.1` is Linux-only (`x86_64`/`aarch64`). Pure-Rust `cute-layout` unit tests (`67/67`) pass natively on Windows.
