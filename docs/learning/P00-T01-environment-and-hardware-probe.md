# P00-T01: Environment and Hardware Probe
Status: verified

## What problem does this solve?

An **inference runtime** is a program that loads trained neural network weights, manages host and GPU memory, schedules user requests, and executes tensor math to generate output tokens. In production AI systems, runtime correctness and speed depend directly on the exact software toolchain and GPU hardware underneath.

If an engineer assumes a GPU feature exists without checking, the runtime fails in hard-to-debug ways:
- A kernel compiled for the wrong **compute capability** fails to launch or falls back to slow just-in-time (JIT) compilation.
- A **CUDA Toolkit** newer than the installed **NVIDIA Display Driver** can produce binaries that the driver refuses to load.
- A model or **KV cache** (Key-Value cache) sized for 24 GiB of video RAM (**VRAM**) crashes with out-of-memory (**OOM**) errors on an 8 GiB laptop GPU.
- A missing host compiler or profiler blocks kernel compilation and performance debugging later.

Why do we separate **Rust** and **CUDA C++** into two layers in FERRUM?
1. **Rust owns the host control plane**: CLI parsing, HTTP/SSE serving, request scheduling, tensor shape/stride validation, memory budget accounting, and safe lifetimes. Rust catches use-after-free, data races, and unhandled errors at compile time with zero garbage-collection pauses.
2. **CUDA C++ owns custom GPU kernels**: NVIDIA's `nvcc` compiler, `cuBLAS`, `compute-sanitizer`, and Nsight profilers treat CUDA C++ as the first-class stable target across GPU generations (including Blackwell `sm_120`). Keeping a narrow C **ABI** (Application Binary Interface) boundary lets Rust manage safety and scheduling while CUDA C++ runs dense parallel math on the GPU.

In **P00-T01**, we probe the actual host operating system, CPU, RAM, compilers, profilers, and GPU properties through the **CUDA Driver API** before writing any tensor or kernel code. We record every real version and hardware capability so every later phase builds on measured facts, not guesses.

## Prerequisites and glossary

No prior Rust or CUDA code is required for this task. You only need a terminal shell on the target machine. See [GLOSSARY.md](GLOSSARY.md) for the cumulative repository glossary.

| Term | Acronym | Plain definition |
| :--- | :--- | :--- |
| Application Binary Interface | ABI | Low-level rules for how compiled code calls functions across languages (calling convention, struct layout, symbol names). |
| Compute Capability | CC (`sm_XY`) | NVIDIA architecture version (`major.minor`, such as `12.0` for Blackwell RTX 50-series) that defines supported GPU instructions and limits. |
| CUDA Driver API | — | Low-level C interface exported by the installed NVIDIA driver (`nvcuda.dll` on Windows, `libcuda.so.1` on Linux). Entry points begin with `cu...`. |
| CUDA Toolkit | — | Developer package containing `nvcc` (the CUDA compiler), headers (`cuda.h`), libraries (`cuBLAS`), and tools (`compute-sanitizer`). |
| Foreign Function Interface | FFI | Mechanism that lets Rust call functions compiled in C or C++ across the ABI boundary. |
| Inference Runtime | — | Software system that turns model weights + prompt tokens into generated output tokens using CPU/GPU execution and memory management. |
| Streaming Multiprocessor | SM | Core parallel execution unit inside an NVIDIA GPU. A GPU contains many SMs (36 SMs on our RTX 5070 Laptop GPU). |
| Video Random Access Memory | VRAM | Dedicated high-bandwidth memory on the GPU that stores model weights, activations, and the KV cache. |
| Warp | — | Group of 32 GPU threads that execute instructions in lockstep on an SM. |
| Windows Display Driver Model | WDDM | Standard Windows GPU driver mode shared with desktop graphics (contrast with TCC, Tesla Compute Cluster mode on workstation/datacenter GPUs). |

## Worked example (small numbers)

Let us hand-calculate what the CUDA Driver API returned on this machine and verify what those numbers mean for our hardware budget.

### 1. Decoding `cuDriverGetVersion`
`cuDriverGetVersion` writes a single integer using the formula:

$$\text{raw} = 1000 \times \text{major} + 10 \times \text{minor}$$

Our driver returned `13040`:
- $\text{major} = \lfloor 13040 / 1000 \rfloor = 13$
- $\text{minor} = \lfloor (13040 \bmod 1000) / 10 \rfloor = \lfloor 40 / 10 \rfloor = 4$
- Result: **CUDA Driver API 13.4**.

Compare that with `nvcc --version` reporting **CUDA Toolkit 13.5** (`V13.5.79`, `CUDA_VERSION = 13050` in `cuda.h` line 273):
- Both share major version `13`, but the toolkit minor (`5`) is newer than the driver minor (`4`).
- Therefore our probe explicitly flags a **CUDA minor version skew warning**: Driver API 13.4 calls work, while PTX or runtime calls exclusive to 13.5 may fail in P02 until the driver matches or kernels target compatible PTX.

### 2. Converting VRAM bytes to MiB and GiB
`cuDeviceTotalMem_v2` returned `8,518,041,600` bytes:
- $\text{MiB} = 8{,}518{,}041{,}600 / 1024^2 = 8{,}518{,}041{,}600 / 1{,}048{,}576 \approx 8{,}123.44\text{ MiB}$
- $\text{GiB} = 8{,}518{,}041{,}600 / 1024^3 = 8{,}518{,}041{,}600 / 1{,}073{,}741{,}824 \approx 7.93\text{ GiB}$

Why did `nvidia-smi` show `8151 MiB` while `cuDeviceTotalMem_v2` showed `8123.44 MiB`? The Windows WDDM display driver reserves ~27.5 MiB of board memory for display/page-table management before exposing usable VRAM to CUDA contexts.

### 3. Maximum resident threads and model budget sanity check
Our GPU reports `36` SMs and `1,536` max resident threads per SM:
- Total resident threads = $36 \times 1{,}536 = 55{,}296$ threads across the GPU.
- Each warp has `32` threads, so max resident warps per SM = $1{,}536 / 32 = 48$ warps.
- A 0.5B parameter model (`500,000,000` parameters) in FP16 (`2` bytes/parameter) requires roughly $500{,}000{,}000 \times 2 \approx 1.0\text{ GB} \approx 0.93\text{ GiB}$ for weights alone, leaving ~7 GiB of usable VRAM for activations, KV cache, and Windows desktop overhead.

## Architecture and data flow

```mermaid
flowchart LR
  User["Engineer / CI"] --> Script["scripts/probe_env.ps1<br/>or ferrum doctor --features cuda"]
  Script --> OS["OS / CPU / RAM Probe"]
  Script --> Tools["CLI Tool Probes<br/>rustc, cargo, nvcc, nvidia-smi,<br/>MSVC cl, cmake, profilers"]
  Script --> Driver["CUDA Driver API<br/>(nvcuda.dll / libcuda.so.1)"]
  Driver --> Attrs["cuInit -> cuDriverGetVersion<br/>-> cuDeviceGetCount -> cuDeviceGet<br/>-> cuDeviceGetName / TotalMem / GetAttribute"]
  OS --> Manifest["Structured Report +<br/>configs/environment-manifest.json"]
  Tools --> Manifest
  Attrs --> Manifest
```

### Data-flow trace (actual execution on this machine)
1. `scripts/probe_env.ps1` queries Windows CIM (`Win32_OperatingSystem`, `Win32_Processor`, `Win32_ComputerSystem`), runs `rustc -Vv`, `cargo -V`, `nvcc --version`, `cmake --version`, `nvidia-smi`, locates MSVC `cl.exe` via `vswhere.exe`, and checks `compute-sanitizer`, `ncu`, and `nsys`.
2. In parallel (codified in Rust in P00-T02), `crates/ferrum-cuda/src/ffi.rs` opens `nvcuda.dll`, resolves 9 verified C ABI symbols, executes `cuInit(0)` -> `cuDriverGetVersion` (`13040`) -> `cuDeviceGetCount` (`1`) -> `cuDeviceGet(0)`, and queries 27 `CUdevice_attribute` values plus `cuDeviceGetName` and `cuDeviceTotalMem_v2`.
3. `crates/ferrum-core/src/manifest.rs` decodes `13040` -> `13.4`, converts `8,518,041,600` bytes -> `8123.44 MiB` / `7.93 GiB`, computes `sm_120` dynamically from `(12, 0)`, and runs `detect_driver_toolkit_warnings` against parsed `nvcc` `13.5.79`.

## Implementation steps and code walkthrough

### Files created or pinned in P00-T01
- [rust-toolchain.toml](../../rust-toolchain.toml) (lines 1–4): Pins `channel = "1.101.0"` with `components = ["rustfmt", "clippy"]` after installing and verifying `rustc 1.101.0`.
- [scripts/probe_env.ps1](../../scripts/probe_env.ps1) (lines 1–116): Standalone Windows PowerShell probe so the owner can verify OS, CPU, RAM, Rust, MSVC, CMake, CUDA Toolkit, profilers, and `nvidia-smi` without needing Rust built first.
- [configs/environment-manifest.json](../../configs/environment-manifest.json) (lines 1–164): Machine-readable snapshot generated directly by `ferrum doctor --features cuda --write-manifest configs/environment-manifest.json`.

### Annotated excerpt — pinning the verified Rust toolchain (`rust-toolchain.toml:1-4`)
```toml
[toolchain]
channel = "1.101.0"      # Exact rustc version probed after installing rustup (not a floating "stable" tag)
components = ["rustfmt", "clippy"]
profile = "default"
```

### Verified machine inventory (probed 2026-12-26)

| Category | Measured Value |
| :--- | :--- |
| Operating System | Microsoft Windows 11 Home Single Language, 10.0.26300 (Build 26300), x86_64 |
| CPU | Intel(R) Core(TM) Ultra 7 255HX — 20 physical cores / 20 logical threads |
| Host RAM | 31.43 GiB (`33,752,997,888` bytes) |
| Rust Toolchain | `rustc 1.101.0 (4fe83d837 2026-12-22)`, `cargo 1.101.0 (6b5fa4792 2026-12-16)`, LLVM `23.1.8`, `rustfmt 1.12.0-stable`, `clippy 0.1.101` |
| Host C/C++ Compiler | Visual Studio Build Tools 2026 (18.7.3), MSVC `cl.exe 19.51.36248` for x64 (toolset `14.51.36231`), Windows SDK `10.0.26100.0` |
| Build Tool | CMake `4.5.2` |
| CUDA Toolkit | Release `13.5`, `V13.5.79` (`CUDA_VERSION = 13050`), `nvcc` supports `compute_120`; headers and `cuda.lib`/`cudart.lib`/`cublas.lib`/`cublasLt.lib` present |
| NVIDIA Profilers & Sanitizers | `compute-sanitizer 2026.4.0.0`, `ncu 2026.4.1.0`, `nsys 2026.5.2.448` |
| GPU (CUDA Device 0) | `NVIDIA GeForce RTX 5070 Laptop GPU` (PCI `02:00.0`), NVIDIA Driver `616.56`, WDDM (`TCC_DRIVER = 0`) |
| CUDA Driver API | `13.4` (`cuDriverGetVersion = 13040`) — **minor skew vs Toolkit 13.5** |
| Compute Capability | `12.0` (`sm_120`, Blackwell) |
| Usable CUDA VRAM | `8,518,041,600` bytes (`8123.44 MiB` / `7.93 GiB`; `nvidia-smi` board total: `8151 MiB`) |
| SMs / Threads / Warp | `36` SMs, `1,536` max threads/SM (`55,296` max resident threads), `1,024` max threads/block, warp size `32` |
| Shared Memory & Registers | `49,152` B default / `101,376` B opt-in per block; `102,400` B per SM; `65,536` 32-bit registers per block & per SM |
| Cache & Clocks | L2 cache `33,554,432` B (`32 MiB`), base clock `1,425 MHz`, memory clock `12,001 MHz`, `128-bit` bus, `1` async copy engine |
| Driver Features | Unified addressing `true`, managed memory `true`, concurrent managed access `false` (WDDM), compute preemption `true`, cooperative launch `true`, memory pools `true`, VMM `true` |

## Why this design? Alternatives and trade-offs

| Option | Pros | Cons | Decision |
| :--- | :--- | :--- | :--- |
| Parse `nvidia-smi` text only | Easy to script; no FFI needed | Does not expose SM count, shared memory per SM, warp size, L2 size, or Driver API feature flags; text format can vary | Rejected as primary GPU probe (kept only as a supplementary tool check) |
| Query CUDA Runtime API (`cudart`) | Familiar `cudaGetDeviceProperties` struct | Ties binary to a specific toolkit DLL (`cudart64_13.dll`); fails immediately if toolkit != driver or toolkit missing | Rejected for P00 probe |
| Query CUDA Driver API (`nvcuda.dll` / `libcuda.so.1`) | Ships with display driver; stable ABI (`cuDeviceGetAttribute`); returns exact driver version and per-device attributes | Slightly more verbose C FFI calls (`cuInit` + attribute queries) | **Chosen** — aligns with `IMPLEMENTATION.md` ("query device properties using driver API") |
| Hardcode RTX 5070 assumptions | Zero probe code | Violates P00 gate ("No hardcoded GPU capability") and breaks on other machines or CI | Rejected |

## Safety, complexity and memory costs

- **Safety**: Querying the CUDA Driver API is read-only. Every FFI signature and `CUdevice_attribute` enum value was verified directly against `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\include\cuda.h` (lines 89, 273–291, 816–821, 5569–5955). All `CUresult` codes are checked against `CUDA_SUCCESS (0)`.
- **Time complexity**: $O(D \times A)$ where $D = 1$ GPU and $A = 27$ queried attributes. Total Rust probe time measured in `ferrum-cuda` unit test: `0.02s`.
- **Memory cost**: Under 4 KiB of host stack memory (integers + 256-byte device name buffer) and `0` bytes of GPU VRAM allocations.

## Commands and actual test results

All commands ran on Windows 11 Build 26300 (`x86_64-pc-windows-msvc`), RTX 5070 Laptop GPU, Driver `616.56`, CUDA Toolkit `13.5.79`, Rust `1.101.0`.

### 1. Reproducible standalone environment probe (`.\scripts\probe_env.ps1`)
```text
> .\scripts\probe_env.ps1
================ FERRUM P00-T01 ENVIRONMENT PROBE ================
Timestamp (UTC): 2026-12-26T07:13:41Z
Caption      : Microsoft Windows 11 Home Single Language
Version      : 10.0.26300 (Build 26300)
CPU          : Intel(R) Core(TM) Ultra 7 255HX (Cores/Threads: 20 / 20)
Total RAM    : 31.43 GiB (33752997888 bytes)
rustc 1.101.0 (4fe83d837 2026-12-22) | LLVM version: 23.1.8
cargo 1.101.0 (6b5fa4792 2026-12-16)
MSVC cl.exe  : ...\VC\Tools\MSVC\14.51.36231\bin\Hostx64\x64\cl.exe (19.51.36248 for x64)
cmake version 4.5.2
nvcc: Cuda compilation tools, release 13.5, V13.5.79
compute-sanitizer: Version 2026.4.0.0 (build 39431206) (public-release)
ncu: Version 2026.4.1.0 (build 39427039) (public-release)
nsys (not on PATH): NVIDIA Nsight Systems version 2026.5.2.448-265239295993v0
nvidia-smi: NVIDIA GeForce RTX 5070 Laptop GPU, 616.56, 8151 MiB, 12.0
Exit code: 0
```

### 2. Live CUDA Driver API probe (`cargo run --locked -p ferrum-cli --features cuda -- doctor --require-gpu --write-manifest configs/environment-manifest.json`)
```text
[CUDA Driver API]
  Status    : AVAILABLE (Driver API 13.4, 1 device(s))
  GPU 0     : NVIDIA GeForce RTX 5070 Laptop GPU | CC 12.0 (sm_120) | VRAM 7.93 GiB (8123.44 MiB) | 36 SMs | warp 32 | L2 32 MiB | WDDM/Standard

[Warnings]
  ! CUDA minor version skew: installed toolkit (13.5.79) is newer than NVIDIA driver CUDA API (13.4). Driver API 13.4 calls work, but P02 custom kernels compiled with nvcc 13.5.79 may fail to load if they emit PTX ISA or runtime calls exclusive to 13.5.79. Verify PTX/cubin loading or align driver and toolkit before P02.

Manifest written to: configs/environment-manifest.json
Exit code: 0
```

## Failures and debugging notes

1. **Missing Rust toolchain at start of P00-T01**: `rustc`, `cargo`, and `rustup` were not installed. After owner approval, we installed official `Rustlang.Rustup` (1.29.3) for `x86_64-pc-windows-msvc`, verified `rustc 1.101.0`, and pinned `channel = "1.101.0"` in [rust-toolchain.toml](../../rust-toolchain.toml).
2. **CUDA Toolkit `13.5` vs Driver API `13.4` minor version skew**: Probing caught that `nvcc` is `13.5.79` (`CUDA_VERSION = 13050`) while installed driver `616.56` exposes Driver API `13.4` (`cuDriverGetVersion = 13040`). Remedy: we did NOT touch system drivers without permission; instead `ferrum doctor` detects and reports this warning clearly so we test PTX/cubin loading before P02.
3. **Tools installed outside default `PATH` (`cl.exe`, `nsys.exe`)**: Both Visual Studio Build Tools 2026 and Nsight Systems 2026.5.2 were installed outside the default PowerShell `PATH`. Remedy: both `scripts/probe_env.ps1` and `ferrum doctor` resolve `cl.exe` via `vswhere.exe` and `nsys.exe` under `C:\Program Files\NVIDIA Corporation\Nsight Systems*`.
4. **Active background GPU processes**: `nvidia-smi` showed `llama-server.exe` and `Unity Hub.exe` attached to GPU 0 (~308 MiB in use during the probe). Before running P02+ VRAM tests or benchmarks, close unrelated GPU processes to keep VRAM measurements clean and reproducible.

## Interview questions and answers

### Questions
1. Why does FERRUM separate the host runtime (Rust) from custom GPU kernels (CUDA C++) instead of writing everything in Python or everything in C++?
2. What is the difference between the **CUDA Driver API** and the **CUDA Toolkit**, and what happens when the toolkit version is newer than the driver version?
3. Why did `nvidia-smi` report `8151 MiB` of VRAM while `cuDeviceTotalMem_v2` reported `8123.44 MiB`?
4. What does `compute capability 12.0` (`sm_120`) tell the compiler and the inference runtime?
5. Why does `CONCURRENT_MANAGED_ACCESS = 0` and `TCC_DRIVER = 0` appear on a Windows laptop GPU, and how does that affect runtime design?

### Answers
1. Python adds interpreter overhead and Global Interpreter Lock (GIL) contention to token-level scheduling, while raw C++ makes memory safety bugs (dangling pointers, data races across async HTTP and GPU worker threads) easy to introduce. Rust gives zero-cost host safety and concurrency for scheduling, validation, and serving, while CUDA C++ remains the mature, first-class compiler target for GPU kernels and vendor libraries (`cuBLAS`, Nsight profilers, `compute-sanitizer`).
2. The **CUDA Driver API** ships inside the OS graphics/compute driver (`nvcuda.dll` / `libcuda.so.1`) and controls the actual hardware. The **CUDA Toolkit** provides developer compilers (`nvcc`), headers, and libraries (`cudart`, `cuBLAS`). If the toolkit is newer than the driver (here 13.5 vs 13.4), binaries using newer PTX ISA features or newer runtime calls may fail to load with `CUDA_ERROR_UNSUPPORTED_PTX_VERSION` or driver-insufficient errors unless you target compatible PTX or update the driver.
3. `nvidia-smi` reports the physical board memory visible to the display driver, whereas `cuDeviceTotalMem_v2` reports the memory exposed to CUDA applications after WDDM driver/page-table reservations. An inference runtime must budget VRAM using the usable CUDA total (and live free memory), leaving headroom for OS desktop compositing.
4. Compute capability (`major.minor`, here `12.0` for NVIDIA Blackwell consumer GPUs) specifies the hardware instruction set, warp/SM resource limits, Tensor Core formats, and PTX/SASS compilation target (`compute_120` / `sm_120`). The runtime should query it dynamically rather than hardcoding flags.
5. On Windows consumer GPUs, the GPU runs under **WDDM** (`TCC_DRIVER = 0`) so it can drive both the desktop display and compute workloads. WDDM imposes higher kernel-launch overhead (batched command submission) and disables hardware-coherent concurrent CPU+GPU access to managed memory (`CONCURRENT_MANAGED_ACCESS = 0`). Therefore FERRUM should use explicit device allocations, pinned host buffers, and explicit asynchronous copies rather than relying on Unified/Managed Memory page faulting.

## Hands-on exercise

You can reproduce this entire probe without the coding agent:
1. Open a fresh PowerShell terminal in `c:\Users\Lenovo\Downloads\ferrum`.
2. Run `.\scripts\probe_env.ps1` and `cargo run --locked -p ferrum-cli --features cuda -- doctor --json`.
3. Look up two numbers in `configs/environment-manifest.json`: `multiprocessor_count` (`36`) and `max_shared_memory_per_multiprocessor_bytes` (`102400`).
4. By hand, compute:
   - Total on-chip shared memory across the entire GPU in MiB.
   - How many 16 KiB (`16,384` byte) shared-memory thread blocks could theoretically fit on a single SM at the same time (ignoring register and warp limits).
5. Check whether `max_shared_memory_per_block_bytes` (`49,152`) or `max_shared_memory_per_block_optin_bytes` (`101,376`) changes how large a single block's shared-memory tile can be in P02/P07.

## Sources and next step

- NVIDIA CUDA Driver API Reference (`C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\include\cuda.h`, verified lines 89, 273–291, 816–821, 5569–5955).
- NVIDIA CUDA Minor Version Compatibility Guide: https://docs.nvidia.com/deploy/cuda-compatibility/
- FERRUM Specification: [IMPLEMENTATION.md](../../IMPLEMENTATION.md) (Sections 1 and 5, P00-T01).
- Next step: Review [P00-T02: Workspace, Doctor CLI, and Machine-Readable Manifest](P00-T02-workspace-doctor-and-manifest.md).
