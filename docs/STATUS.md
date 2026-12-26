# FERRUM Project Status

Last updated: 2026-12-26  
Current phase: **P01 — Tensor and Rust fundamentals** (STOPPED AT P01 GATE FOR OWNER REVIEW)

## Verified Baseline Environment
Recorded live in [configs/environment-manifest.json](../configs/environment-manifest.json):
- **OS**: Windows 11 Build 26300 (`x86_64-pc-windows-msvc`)
- **CPU / RAM**: Intel Core Ultra 7 255HX (20 physical / 20 logical cores), 31.43 GiB RAM
- **Rust**: `rustc 1.101.0`, `cargo 1.101.0`, `rustfmt 1.12.0-stable`, `clippy 0.1.101` (pinned in [rust-toolchain.toml](../rust-toolchain.toml))
- **Host C++ / Build**: MSVC `cl.exe 19.51.36248` (Visual Studio Build Tools 2026), Windows SDK `10.0.26100.0`, CMake `4.5.2`
- **GPU**: `NVIDIA GeForce RTX 5070 Laptop GPU` — Compute Capability `12.0` (`sm_120`), `8123.44 MiB` (`7.93 GiB`) usable CUDA VRAM, `36` SMs, warp size `32`, `32 MiB` L2 cache, WDDM driver model
- **NVIDIA Driver / CUDA**: Driver `616.56` (CUDA Driver API `13.4` / `13040`), CUDA Toolkit `13.5.79` (`nvcc` supports `compute_120`)
- **PyTorch Oracle (test-only)**: Python `3.13.14` (`C:\Users\Lenovo\AppData\Local\Programs\Python\Python313\python.exe`), PyTorch `2.12.0.dev20260408+cu128`

## Phase Gate Summary

| Phase | Gate Status | Summary |
| :--- | :--- | :--- |
| **P00** — Environment & Reproducibility | **PASSED** (owner approved) | Hardware probe, Cargo workspace, `ferrum doctor --json`, live RTX 5070 Driver API manifest, CPU CI. |
| **P01** — Tensor & Rust Fundamentals | **PASSED** (awaiting owner review) | Checked shapes/strides/overflow, RAII `CpuBuffer`/`Arc<Storage>`, 8 CPU reference ops, 200-case live PyTorch differential tests, object-safe `Backend` trait + `CpuBackend`. |

## P01 Gate Checklist

| Requirement | Status | Evidence |
| :--- | :--- | :--- |
| `DType`, `Device`, `Shape`, `Strides`, `TensorLayout` with checked overflow & bounds | **PASS** | `ferrum-core` 18 unit tests (`dtype`, `device`, `shape`, `error`, `manifest`) |
| Owned CPU buffers (`CpuBuffer`), shared `Arc<Storage>`, zero-copy views (`reshape`, `transpose`, `narrow`), `.contiguous()` | **PASS** | `ferrum-tensor` unit tests + `#![forbid(unsafe_code)]` |
| CPU reference `add`, `matmul`, `softmax`, `rms_norm`, `silu`, `silu_mul`, `rope`, `attention` (GQA + causal) with hand-computed fixtures | **PASS** | `crates/ferrum-tensor/src/ops.rs` unit tests + extreme logit & malformed input tests |
| Deterministic PyTorch fixtures (`cargo test --workspace`) + live 200-case randomized PyTorch differential tests | **PASS** | 24 fixtures (`pytorch_reference.rs`) + 200/200 random cases (`p01_oracle.py --diff --cases 25 --seed 2026`, max abs err $\le 2.06 \times 10^{-6}$, 0 failures) |
| Object-safe `Backend` trait, `CpuBackend` (`F32`/`F16`/`Bf16` dispatch), contiguous-layout & no-hidden-fallback enforcement | **PASS** | `crates/ferrum-tensor/src/backend.rs` + `pytorch_reference.rs` F16/Bf16 tests |
| Formatting, Clippy (CPU & CUDA `-D warnings`), full workspace CPU & CUDA tests | **PASS** | `fmt`: exit 0; `clippy` CPU/CUDA: exit 0; `cargo test --workspace --locked`: 41 passed; CUDA feature tests: 40 passed |
| Owner review and explanation in own words before P02 | **PENDING** | Awaiting owner review at P01 gate |

## Known Warnings and Risks Before P02
1. **CUDA Toolkit `13.5.79` vs Driver API `13.4` minor version skew**: In P02-T01, before assuming compiled `.cu` kernels load on Driver `616.56`, we must verify `nvcc 13.5` PTX/cubin loading (e.g., `-arch=sm_120` cubin vs PTX) on our actual RTX 5070 GPU.
2. **Windows WDDM overhead & background GPU apps**: Close unrelated GPU apps before P02 timing and `compute-sanitizer` runs.
3. **Git working tree**: Local `main` repo is initialized with `origin` configured (`https://github.com/Vishallakshmikanthan/ferrum.git`), awaiting owner approval to commit/push.

## Next Approved Milestone
After owner review of P01: **P02 — CUDA execution layer** (CUDA context, device buffers, H2D/D2H copies, streams/events, RAII lifetimes, vector-add/reduction/softmax/RMSNorm/RoPE/SwiGLU kernels, `cuBLAS` GEMM, `compute-sanitizer`, and differential validation against our P01 CPU reference ops).
