# P09-T01: Inspecting NVIDIA CUDA Rust Releases, Isolating the Workspace, and Building `cutile-rs` & `cuda-oxide` Vector-Add Kernels
Status: verified

## What problem does this solve?

In Phases P00–P08, FERRUM enforced a strict two-language split:
- **Safe Rust (`#![forbid(unsafe_code)]`)** owns the runtime, tensor metadata, KV block allocator, scheduler, server, and CLI.
- **CUDA C++ (`.cu` compiled by `nvcc`)** owns every custom GPU kernel behind a narrow `extern "C"` ABI and `unsafe` FFI wrappers inside `crates/ferrum-cuda/`.

Every CUDA C++ kernel launch crosses an untyped FFI wall: Rust's borrow checker cannot inspect `.cu` pointer arithmetic, grid/block geometry, or shared-memory barriers, and host Rust must manually validate shapes and stream lifetimes before `unsafe { cuLaunchKernel(...) }`.

In late 2026, NVIDIA published [`NVIDIA/cuda-rust`](https://github.com/NVIDIA/cuda-rust) (Apache-2.0, alpha research software) combining a shared Rust CUDA host runtime (`cuda-bindings`, `cuda-core`, `cuda-async`) with two native Rust GPU kernel tracks:
1. **`cutile-rs` (Tile IR model)**: Procedural macro (`#[cutile::module]`) running on **stable Rust (1.89+)** that compiles tile-level tensor operations to NVIDIA CUDA Tile IR bytecode and JIT-assembles CUBIN via `tileiras.exe` (CUDA `13.2+`; tested on our CUDA `13.5`).
2. **`cuda-oxide` (SIMT model)**: Custom `rustc` codegen backend (`rustc_codegen_cuda.dll`) pinned to Rust `1.99.1` that lowers Rust MIR through Pliron IR and LLVM 23 NVPTX to PTX ahead of time—with native Windows `x86_64-pc-windows-msvc` support added in `cuda-oxide/v0.5.0`.

**Why this matters to AI infrastructure**: Evaluating both tracks inside an **isolated** workspace lets us test native Rust GPU safety guarantees on real Blackwell (`sm_120`) hardware without risking FERRUM's stable `rustc 1.101.0` production path.

## Prerequisites and glossary

Read [P02-T01](P02-T01-cuda-context-memory-streams-and-vector-add.md), [P07-T02](P07-T02-kernel-fusion-splitk-attention-tiled-gemm-and-cublaslt.md), and [GLOSSARY.md](GLOSSARY.md) first.

| Term | Acronym | Plain definition |
| :--- | :--- | :--- |
| CUDA Rust | — | NVIDIA's unified experimental Rust GPU repository (`NVIDIA/cuda-rust`, Apache-2.0) housing shared host crates, `cutile-rs`, and `cuda-oxide`. Early-stage alpha software, not production-ready. |
| `cutile-rs` (Tile Model) | — | Stable-Rust macro DSL compiling tile operations (`Tile<T, S>`, `Partition`) into CUDA Tile IR bytecode, JIT-assembled to `sm_120` CUBIN by `tileiras.exe`. |
| CUDA Tile IR | — | Architecture-agnostic tile intermediate representation shipped with CUDA 13.2+ (`tileiras.exe` reports bytecode versions `13.1..13.5` on our CUDA `13.5`). |
| `cuda-oxide` (SIMT Model) | — | Custom `rustc` codegen backend (`Rust MIR -> Pliron IR -> LLVM IR -> PTX`) supporting explicit threads, blocks, warps, and shared memory in pure Rust. |
| `DisjointSlice<T>` | — | Device slice wrapper in `cuda-oxide` that restricts each thread to write only through its unique `ThreadIndex`, enforcing disjoint 1-D writes in the type system. |
| Launch Contract | — | `#[launch_contract(...)]` attribute that checks launch dimensions and buffer preconditions on the CPU before submission, turning an `unsafe` launch into a safe `PreparedLaunch` call. |
| Isolated Experiment Workspace | — | Separate Cargo workspaces under `experiments/cuda-rust/`, excluded from root `Cargo.toml` (`exclude = ["experiments"]`), so alpha toolchains never affect stable FERRUM builds. |

## Hardware, release, and toolchain audit

| Component | Verified Value | Source |
| :--- | :--- | :--- |
| GPU & Driver | NVIDIA GeForce RTX 5070 Laptop GPU (`sm_120`, `8,151 MiB` VRAM, driver `616.56`) | `cargo oxide doctor` / `configs/environment-manifest.json` |
| CUDA Toolkit | CUDA `13.5` (`V13.5.79`): `nvcc.exe`, `ptxas.exe`, `tileiras.exe` (`13.1..13.5`), `libNVVM 2.0`, `nvJitLink 13.5`, `compute-sanitizer 2026.4.0.0` | Local probe |
| Host OS & MSVC | Windows 11 Build 26300 (`x86_64-pc-windows-msvc`), VS 18 BuildTools (`MSVC 14.51.36231`), Windows SDK `10.0.26100.0` | Local probe |
| Stable FERRUM Toolchain | `rustc 1.101.0` (`rust-toolchain.toml`, completely untouched) | `rustc --version` |
| `cutile-rs` pin | `NVIDIA/cuda-rust` commit `92b68869333f8dc16146657942d95db292932b78` (`cutile 0.6.0` pre-release; pinned over crates.io `0.5.1` due to Windows MSVC enum bug documented below) | `experiments/cuda-rust/cutile-exp/Cargo.toml` + `Cargo.lock` |
| `cuda-oxide` pin | Tag `cuda-oxide/v0.5.0` (`2026-12-01`, commit `32b93c104dc6e6445a9884f8e16f4862f2da951f`), pinned Rust `1.99.1` (`58cf8f9c3`), `cargo-oxide v0.5.0` | `experiments/cuda-rust/oxide-exp/Cargo.toml` + `Cargo.lock` |
| External Windows build deps | `LLVM 23.1.6` (`libclang.dll`, `llc.exe` with `nvptx64`, `opt.exe`, `lld-link.exe`) + `libffi 3.8.2` (`ffi.lib`, `libffi-8.dll`) installed outside repo in `%LOCALAPPDATA%\ferrum-cuda-rust-deps` with exact SHA-256 verification | `experiments/cuda-rust/scripts/setup_windows_deps.ps1` |

## Worked example (small numbers)

Add two `N = 8` FP32 vectors `a = [0, 1, 2, 3, 4, 5, 6, 7]` and `b = [0, 2, 4, 6, 8, 10, 12, 14]`:
- **Expected**: `c = [0, 3, 6, 9, 12, 15, 18, 21]`.
- **`cutile-rs` (`tile_size = 4`)**: Host partitions mutable output `z` into `8 / 4 = 2` disjoint tiles (`grid = (2, 1, 1)`). Tile `0` owns `z[0..4]`, loads `tx = x.load_like(z)` and `ty = y.load_like(z)`, and stores `tx + ty`. Zero thread indices, zero `unsafe`.
- **`cuda-oxide` (`block = 256`)**: Kernel takes `a: &[f32]`, `b: &[f32]`, `mut c: DisjointSlice<f32>`, computes `let idx = thread::index_1d();`, and writes only through `if let Some(slot) = c.get_mut(idx) { *slot = a[idx.get()] + b[idx.get()]; }`. Host validates `a.len() >= c.len() && b.len() >= c.len()` via `#[launch_contract]` before launching.

## Architecture and data flow

```mermaid
flowchart LR
  subgraph Stable ["Stable FERRUM Workspace (Rust 1.101.0)"]
    Root["Cargo.toml (exclude = experiments)"] --> Crates["crates/ferrum-* (nvcc CUBIN, zero bindgen)"]
  end
  subgraph Exp ["Isolated experiments/cuda-rust/"]
    CuTile["cutile-exp (Rust 1.101.0)"] -->|"#[cutile::module] -> Tile IR"| Tileiras["tileiras.exe (CUDA 13.5)"]
    Tileiras -->|"JIT sm_120 CUBIN"| GPU["RTX 5070 (sm_120)"]
    Oxide["oxide-exp (Rust 1.99.1)"] -->|"rustc_codegen_cuda.dll -> Pliron -> LLVM 23"| PTX["AOT PTX 8.7 (sm_120)"]
    PTX -->|"embedded COFF .oxart"| GPU
  end
```

## Implementation steps and code walkthrough

1. **Workspace isolation** ([Cargo.toml](../../Cargo.toml#L1-L4)): Added `exclude = ["experiments"]` to `[workspace]` so `cargo test --workspace`, `cargo clippy --workspace`, and `cargo fmt --all` never touch experimental crates. Verified with `cargo metadata --no-deps`: still lists only the 9 stable `ferrum-*` crates.
2. **Reproducible Windows dependency scripts**:
   - [setup_windows_deps.ps1](../../experiments/cuda-rust/scripts/setup_windows_deps.ps1): Downloads and SHA-256 verifies `libffi 3.8.2` (`1c1e4f61...`) and `LLVM 23.1.6` (`7623f582...`) matching NVIDIA's `.github/workflows/windows.yml`, decompresses with zstd `windowLog = 31` (`zstd.exe --long=31` or Python 3.14 `compression.zstd`), extracts to `%LOCALAPPDATA%\ferrum-cuda-rust-deps`, and installs Rust `1.99.1` with `rust-src`, `rustc-dev`, `llvm-tools`, `clippy`, `rustfmt`.
   - [env.ps1](../../experiments/cuda-rust/scripts/env.ps1): Configures `CUDA_TOOLKIT_PATH`, `LIBCLANG_PATH`, `CUDA_OXIDE_LLC`, `CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER` (`lld-link.exe`), `LIBFFI_*`, and MSVC + Windows SDK `10.0.26100.0` `INCLUDE`/`LIB`/`BINDGEN_EXTRA_CLANG_ARGS` so builds work from any standard PowerShell.
3. **`cutile-rs` vector-add** ([cutile-exp/src/main.rs](../../experiments/cuda-rust/cutile-exp/src/main.rs)):
   - `#[cutile::module] mod vecadd_module` defines `vector_add<const B: i32>(z: &mut Tensor<f32, { [B] }>, x: &Tensor<f32, { [-1] }>, y: &Tensor<f32, { [-1] }>)`.
   - Host uses `copy_host_vec_to_device(&a_host).sync_on(stream)?` and `zeros::<f32>(&[n]).sync_on(stream)?.partition([tile_size])`, runs cold JIT launch and warm cached launch, and verifies `max_abs_err <= 1e-6` across `N = 1,024` (`B = 128`) and `N = 1,048,576` (`B = 1024`).
4. **`cuda-oxide` vector-add** ([oxide-exp/src/main.rs](../../experiments/cuda-rust/oxide-exp/src/main.rs)):
   - `#[cuda_module] mod kernels` defines `vecadd` with `#[kernel]`, `#[launch_bounds(256)]`, `#[launch_contract(domain = 1, block = (256, 1, 1), requires = (a.len() >= c.len(), b.len() >= c.len()))]`, and `DisjointSlice<f32>`.
   - Host tests non-multiple tail (`N = 1000`, `grid = 4`) and large (`N = 1,048,576`, `grid = 4096`) shapes plus negative host contract enforcement (`short_a.len() = 128 < full_c.len() = 256` -> `Err(LaunchContractError::SizeRequirementViolated)` before any GPU launch!).

### Key PTX inspection finding (why P09-T03 matters)
Inspecting `ferrum_oxide_exp.ptx` (`.version 8.7`, `.target sm_120`, `.reqntid 256, 1, 1`) reveals two runtime bounds checks that Rust inserted for `a[i]` and `b[i]` even though `#[launch_contract]` guaranteed `a.len() >= c.len()` on the host:
```ptx
$L__BB0_1:                              // bounds check on a[i]
    ld.param.b64    %rd5, [vecadd_param_1];
    setp.ge.u64     %p4, %rd3, %rd5;
    @%p4 bra        $L__BB0_5;          // -> trap;
$L__BB0_2:                              // bounds check on b[i]
    ld.param.b64    %rd6, [vecadd_param_3];
    setp.ge.u64     %p5, %rd3, %rd6;
    @%p5 bra        $L__BB0_6;          // -> trap;
```
In P09-T03, compile-time Lean 4 verification (`#[verify(no_oob_idx(a, b, c), ...)]`) will prove these checks redundant and erase both `trap;` blocks from PTX!

## Why this design? Alternatives and trade-offs

- **Two sub-workspaces (`cutile-exp/` vs `oxide-exp/`)**: `cutile-rs` runs on stable Rust `1.101.0`, whereas `cuda-oxide v0.5.0` strictly requires `rustc 1.99.1` with `rustc-dev`. Separating them lets each pin its exact `rust-toolchain.toml` and `Cargo.lock`.
- **External user-local deps (`%LOCALAPPDATA%\ferrum-cuda-rust-deps`)**: Keeps 263 MB of LLVM binaries out of git while remaining 100% reproducible via SHA-256 digests.
- **No integration into `crates/ferrum-cuda/`**: Both `cutile-rs` and `cuda-oxide` require `libclang.dll` (`bindgen`) at build time and are explicitly alpha (`0.5.x`/`0.6.0-dev`). Keeping them in `experiments/` protects FERRUM's zero-`bindgen` stable runtime.

## Safety, complexity and memory costs

- `cutile-exp`: **0 `unsafe` blocks** in user code; data-race freedom guaranteed by tile partitioning; cold JIT costs `~200 ms` per unique `(kernel, tile_size)` specialization (cached afterward).
- `oxide-exp`: **1 `unsafe` block** (`unsafe { kernels::load(&ctx)? }` to trust the embedded device artifact); **0 `unsafe` blocks** inside the kernel or at the launch site (`PreparedLaunch`); AOT compilation embeds `2,089`-byte PTX into the Windows COFF binary (zero runtime JIT latency).
- Both binaries passed `compute-sanitizer --tool memcheck --leak-check full` with **`0 bytes leaked in 0 allocations`** and **`0 errors`**.

## Commands and actual test results

```powershell
# 1. Verify cargo-oxide environment on Windows 11 + RTX 5070
. .\experiments\cuda-rust\scripts\env.ps1
Push-Location experiments\cuda-rust\oxide-exp
cargo oxide setup
cargo oxide doctor
```
Actual output (excerpt):
```text
Rust toolchain... ✓ rustc 1.99.1 (58cf8f9c3 2026-10-13)
Codegen backend... ✓ C:\Users\Lenovo\.cargo\cuda-oxide\rustc_codegen_cuda.dll
CUDA toolkit (nvcc)... ✓ Cuda compilation tools, release 13.5, V13.5.79
llc (LLVM)... ✓ LLVM version 23.1.6
NVIDIA driver / GPU... ✓ NVIDIA GeForce RTX 5070 Laptop GPU (compute capability 12.0, driver 616.56)
compute-sanitizer (optional)... ✓ Version 2026.4.0.0
✅ Environment looks good!
```

```powershell
# 2. Run cutile-rs vector-add + compute-sanitizer
Push-Location experiments\cuda-rust\cutile-exp
cargo run --release
Pop-Location
& "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\compute-sanitizer\compute-sanitizer.exe" `
  --tool memcheck --leak-check full experiments\cuda-rust\cutile-exp\target\release\ferrum-cutile-exp.exe
```
Actual output:
```text
[PASS] cutile-rs vector_add: N=1024, tile_size=128, grid=(8,1,1), max_abs_err=0.00e0, cold_jit_ms=200.11, warm_ms=0.019
[PASS] cutile-rs vector_add: N=1048576, tile_size=1024, grid=(1024,1,1), max_abs_err=0.00e0, cold_jit_ms=211.31, warm_ms=0.036
========= LEAK SUMMARY: 0 bytes leaked in 0 allocations
========= ERROR SUMMARY: 0 errors
```

```powershell
# 3. Run cuda-oxide vector-add + compute-sanitizer
Push-Location experiments\cuda-rust\oxide-exp
cargo oxide run --arch sm_120
Pop-Location
& "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\compute-sanitizer\compute-sanitizer.exe" `
  --tool memcheck --leak-check full experiments\cuda-rust\oxide-exp\target\release\ferrum-oxide-exp.exe
```
Actual output:
```text
[PASS] cuda-oxide vecadd: N=1000, grid=(4,1,1), block=(256,1,1), max_abs_err=0.00e0
[PASS] cuda-oxide vecadd: N=1048576, grid=(4096,1,1), block=(256,1,1), max_abs_err=0.00e0
[PASS] Launch contract rejected undersized input before GPU launch: Err(SizeRequirementViolated { kernel: "vecadd", relation: "a.len() >= c.len()", lhs: 128, rhs: 256 })
========= LEAK SUMMARY: 0 bytes leaked in 0 allocations
========= ERROR SUMMARY: 0 errors
```

## Failures and debugging notes

1. **Windows `bsdtar` failed to decompress LLVM 23.1.6 `.tar.zst`**: `Zstd decompression failed: Frame requires too much memory for decoding`. Cause: official LLVM 23.1.6 archives use zstd `--long=31` (`2 GiB` window log), exceeding `bsdtar`'s default memory cap. Fix: decompress via `zstd.exe --long=31` or Python 3.14 `compression.zstd` with `DecompressionParameter.window_log_max: 31`, then extract the `.tar` with `tar.exe`.
2. **`bindgen` could not find `stdlib.h` when parsing `cuda.h`**: Running outside Visual Studio Developer PowerShell omits MSVC and Windows SDK UCRT `include` directories. Fix: `env.ps1` discovers `MSVC\*\include` and `Windows Kits\10\Include\10.0.26100.0\{ucrt,shared,um,winrt}` and exports `INCLUDE`, `LIB`, and `BINDGEN_EXTRA_CLANG_ARGS`.
3. **Published crates.io `cutile 0.5.1` / `cuda-bindings 0.5.1` fails to compile on Windows MSVC (15 `E0308` errors)**: On MSVC, Clang maps C enums to signed `c_int` (`i32`) instead of Linux's unsigned `c_uint` (`u32`), breaking `cuda-core 0.5.1`. Upstream `NVIDIA/cuda-rust` fixed this in `cuda-bindings/build.rs` (`positive_enums` rewrite) after `v0.5.1`. Fix: pinned `cutile-exp` to exact commit `92b68869333f8dc16146657942d95db292932b78` (verified compiling and passing `compute-sanitizer` on Windows).
4. **`cargo oxide run` does not take `--release`**: `cargo oxide run` compiles in release mode automatically (`--arch sm_120`). Passing `--release` fails argument parsing.
5. **`cargo oxide inspect` looks for `<dir_name>.ptx`**: Because our directory is `oxide-exp` while package name is `ferrum-oxide-exp`, the compiler wrote `ferrum_oxide_exp.ptx` directly in `experiments/cuda-rust/oxide-exp/`, which we inspected directly.

## Interview questions and answers

1. **Q: What is the architectural difference between `cutile-rs` and `cuda-oxide`?**
   A: `cutile-rs` is a stable-Rust proc-macro DSL targeting NVIDIA's Tile IR (`tileiras` JIT -> CUBIN) where programmers write tile-level tensor math with no thread indexing; `cuda-oxide` is a custom `rustc` codegen backend (`MIR -> Pliron -> LLVM NVPTX -> PTX` AOT) for explicit SIMT thread/block/warp/shared-memory kernels.
2. **Q: Why did crates.io `cuda-bindings 0.5.1` fail on Windows MSVC even though `cuda.h` was found?**
   A: Under the MSVC C ABI, `clang`/`bindgen` emits signed `i32` (`c_int`) for non-negative C enums whereas Linux emits unsigned `u32` (`c_uint`), causing type mismatches in `cuda-core`. Upstream fixed this on `main` (`92b6886933`) by normalizing `positive_enums` to `c_uint`.
3. **Q: Why are runtime `trap;` instructions still present in `cuda-oxide`'s `vecadd` PTX when `#[launch_contract]` checked `a.len() >= c.len()` on the host?**
   A: `#[launch_contract]` checks preconditions on the CPU at launch time, but without compile-time formal verification (`#[verify]`), `rustc`'s MIR still emits standard slice bounds checks (`a[i]`, `b[i]`) inside device code, lowering panic paths to PTX `trap;`.
4. **Q: Why must `experiments/cuda-rust/` stay excluded from FERRUM's root Cargo workspace?**
   A: `cuda-oxide` requires a pinned older Rust compiler (`1.99.1`) with `rustc-dev`, `libclang`, `libffi`, and alpha compiler APIs. Isolating it ensures stable FERRUM builds (`rustc 1.101.0`, zero `bindgen`) stay reproducible and unaffected.
5. **Q: How does `cutile-rs` prevent output data races without thread indices or locks?**
   A: The host partitions the mutable output tensor (`z.partition([tile_size])`) into disjoint non-overlapping chunks before launch; each tile block gets exclusive mutable access to its own partition while inputs remain shared read-only references.

## Hands-on exercise

1. In `experiments/cuda-rust/oxide-exp/src/main.rs`, change `let short_a = DeviceBuffer::from_host(&stream, &[1.0_f32; 128])?;` to `256` and confirm the negative contract test fails its assertion because the launch now succeeds. Revert afterward.
2. Run `ferrum-cutile-exp.exe` twice and inspect why `cold_jit_ms` (`~200 ms`) drops to `warm_ms` (`~0.02–0.04 ms`) on the second launch of the same specialization.

## Sources and next step

- NVIDIA CUDA Rust repository (`Apache-2.0`): `https://github.com/NVIDIA/cuda-rust` (`cuda-oxide/v0.5.0` @ `32b93c104d`, `cutile-rs` @ `92b6886933`).
- Next step: [P09-T02](P09-T02-rmsnorm-port-and-cuda-cpp-comparison.md) — Port `RMSNorm` (and `vector_add`) to both `cutile-rs` and `cuda-oxide` and run a 3-way head-to-head CUDA-event benchmark against FERRUM's CUDA C++ baseline.
