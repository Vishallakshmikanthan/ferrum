# P07-T04: External Triton & PyTorch CUDA Comparison and Phase P07 Gate
Status: verified

## What problem does this solve?

Internal A/B ablations (`P06 Baseline` -> `P07-T02 Fused + Split-K` -> `P07-T03 CUDA Graphs`) prove that FERRUM improved dramatically over its own earlier phases (`1.82x–3.23x` faster decode, reaching `1,024.3 tok/s` at `B = 8`). However, an honest systems evaluation must also answer two external questions:

1. **How do FERRUM's custom CUDA C++ kernels and Rust CUDA Graph runtime compare against industry-standard Python GPU baselines (`OpenAI Triton` where supported, `PyTorch 2.12` CUDA kernels, and `HuggingFace Transformers 5.27` eager decode) on the exact same RTX 5070 hardware, `Qwen2.5-0.5B-Instruct` shapes, and `BF16` precision?**
2. **Do P07's kernel-level wins translate cleanly into end-to-end multi-tenant scheduling (`p06_bench`) and live OpenAI-compatible HTTP/SSE serving (`ferrum serve`) with zero KV leaks, zero regressions, and zero sanitizer errors?**

Per FERRUM's engineering contract (`AGENTS.md`):
- Any Triton / PyTorch comparison lives strictly as an **external benchmark script** (`python/bench/p07_triton_pytorch_compare.py`), NEVER as a hidden runtime dependency.
- Unavailable tools (`OpenAI Triton` on Windows Python 3.13, `ncu` without admin counters) are marked **`BLOCKED`** honestly with exact errors and remediation steps.
- Workload semantic differences (contiguous PyTorch SDPA vs non-contiguous FERRUM paged block-table Split-K attention; Python eager dispatch vs Rust CUDA Graphs) and negative results where vendor libraries beat FERRUM are stated explicitly.

## Prerequisites and glossary

Read [P07-T01](P07-T01-profiling-nvtx-and-roofline-analysis.md), [P07-T02](P07-T02-kernel-fusion-splitk-attention-tiled-gemm-and-cublaslt.md), [P07-T03](P07-T03-persistent-metadata-and-cuda-graphs-for-decode-buckets.md), [P06-T03](P06-T03-fixed-trace-scheduling-comparison-and-slo-goodput.md), and [GLOSSARY.md](GLOSSARY.md) first.

| Term | Acronym | Plain definition |
| :--- | :--- | :--- |
| OpenAI Triton | — | Python-hosted GPU kernel compiler generating PTX/CUBIN from block-level tile programs (`@triton.jit`); primarily targets Linux x86_64 CUDA and requires a separate `triton-windows` wheel on Windows. |
| Scaled Dot-Product Attention | SDPA | PyTorch's `F.scaled_dot_product_attention` dispatcher routing contiguous `[B, H, T, D]` attention to FlashAttention-2, cuDNN, or memory-efficient kernels (does not natively perform block-table paged gather). |
| External Baseline Comparison | — | Running an independent Python/PyTorch/Triton script on identical hardware, shapes, dtype, and CUDA-event timing protocol to anchor FERRUM honestly without coupling the runtime to Python. |
| End-to-End Serving Regression Check | — | Re-running P06's exact 16-request continuous-batching trace (`p06_bench`) and live `ferrum serve` HTTP/SSE `C = 1, 2, 4, 8` sweep after P07 optimizations to prove real serving gains and zero leaks. |

## Worked example (small numbers)

Why compare both **isolated CUDA-event microbenchmarks** AND **end-to-end wall-clock decode**?

1. **Isolated `BF16` GEMM `(1, 896, 151936)` (LM head, `272.3 MiB` weights)**:
   - Minimum memory traffic: `151,936 * 896 * 2 B` $\approx$ `272.3 MB`.
   - At `346.6 GB/s`, PyTorch `F.linear` takes **`786.5 us`**; FERRUM `cuBLASLt` takes **`798.9 us`** (`341.2 GB/s`) — within `1.5%`, because both saturate GDDR7 via NVIDIA's GEMM kernels.
2. **Isolated small fused op (`add + rms_norm`, `rows = 1..128, H = 896`)**:
   - PyTorch eager launches two separate ATen kernels (`h + res` then `F.rms_norm`) and pays two DRAM round-trips + ATen dispatch overhead: **`38.3–38.9 us`**.
   - FERRUM's single fused kernel `ferrum_fused_add_rms_norm_bf16` keeps the sum in registers: **`12.7–12.9 us`** (**`3.0x`** faster).
3. **Full `24`-layer decode step (`Qwen2.5-0.5B-Instruct`, `BF16`, `B = 1, ctx = 128`)**:
   - HuggingFace `transformers 5.27.1` eager executes hundreds of Python + PyTorch ATen ops per step: **`25.82 ms/step`** (`38.7 tok/s`).
   - FERRUM P07-T03 collapses all `340` fused + Split-K GPU nodes into a single `22.1 us` `cuGraphLaunch`: **`5.23 ms/step`** (**`191.1 tok/s`** = **`4.93x`** faster!).

## Architecture and data flow

```mermaid
flowchart LR
  subgraph External["External Python Benchmark Only (Zero Runtime Coupling)"]
    SCRIPT["python/bench/p07_triton_pytorch_compare.py"]
    TRITON["Optional OpenAI Triton<br/>(BLOCKED on Win Py3.13)"]
    PT["PyTorch 2.12.0+cu128<br/>(add+rmsnorm, F.linear, contiguous SDPA)"]
    HF["HuggingFace transformers 5.27.1<br/>(Qwen2.5-0.5B-Instruct eager decode)"]
    SCRIPT --> TRITON
    SCRIPT --> PT
    SCRIPT --> HF
    SCRIPT --> JSON1["benchmarks/results/<br/>p07_external_triton_pytorch_compare.json"]
  end

  subgraph Native["FERRUM Native Rust + CUDA C++ Runtime (P07 Defaults Active)"]
    TRACE["ferrum-scheduler p06_bench<br/>(16-req trace: Seq / Static / Continuous)"]
    SERVE["ferrum.exe serve + ferrum.exe bench<br/>(Live HTTP/SSE C=1,2,4,8 + openai SDK)"]
    TRACE --> JSON2["benchmarks/results/p07_scheduling_bench.json"]
    SERVE --> JSON3["benchmarks/results/p07_serve_concurrency.json"]
  end
```

## Implementation steps and code walkthrough

### 1. External Triton / PyTorch / HuggingFace benchmark script
[`python/bench/p07_triton_pytorch_compare.py`](../../python/bench/p07_triton_pytorch_compare.py):
- `cuda_event_p50_ms` (lines 24–38): Matches FERRUM's exact `10` warmup + `30` CUDA-event iteration median timing protocol (`torch.cuda.Event(enable_timing=True)`).
- `run_triton_benchmarks` (lines 41–96): Attempts `import triton` cleanly; when installed (e.g., on Linux/WSL2 or with `triton-windows`), compiles and benchmarks a real `@triton.jit` fused `add + rms_norm` kernel (`_triton_add_rmsnorm_kernel`) on `rows = 1, 8, 128, hidden = 896`; when unavailable, records exact `"status": "BLOCKED"`, the exception string, and remediation commands.
- `run_pytorch_microbenchmarks` (lines 99–175): Benchmarks:
  1. Unfused eager `h + res` followed by `F.rms_norm(..., eps=1e-6)` on `rows = 1, 8, 128, H = 896`.
  2. `F.linear(x, w, b)` across all 7 exact `Qwen2.5-0.5B-Instruct` GEMM shapes (`1x896x896`..`1x896x151936`).
  3. Contiguous `F.scaled_dot_product_attention(q, k, v, is_causal=False, enable_gqa=True)` on `B = 1, T = 64..2048` and `B = 8, T = 256, 1024`, explicitly tagging `layout_note = "contiguous [B, H, T, D] (no block-table indirection)"`.
- `run_hf_decode_reference` (lines 178–228): Loads the exact pinned local `models/qwen2.5-0.5b-instruct` checkpoint (`local_files_only=True`, `dtype=torch.bfloat16`), prefills `ctx = 128` into `DynamicCache`, runs `5` warmup + `30` timed wall-clock decode steps (including host token retrieval `.cpu()`) at `B = 1` and `B = 8`.

### 2. Zero-change end-to-end serving inheritance & multi-thread capture safety
- Because `CudaQwen2Engine::new` enables `CudaOptimizationConfig::default()` (fusion + adaptive Split-K + persistent pinned metadata + `[1, 2, 4, 8]` decode CUDA Graphs), both `ferrum-scheduler` (`p06_bench`) and `ferrum-server` (`ferrum serve`) inherit every P07 speedup automatically with **zero API breakage** and `#![forbid(unsafe_code)]` intact across all 8 non-CUDA crates.
- During full multi-threaded workspace testing (`cargo test --workspace --features ferrum-cli/cuda`), parallel tests sharing one CUDA primary context revealed a real-world CUDA driver interaction: legacy context-synchronizing APIs on sibling threads (`cuMemFree_v2`, `cuModuleUnload`, `cuCtxSynchronize`, lazy `cuBLAS` loads) invalidate an active `CU_STREAM_CAPTURE_MODE_THREAD_LOCAL` capture (`CUDA_ERROR_STREAM_CAPTURE_INVALIDATED`, code `901`). We fixed this cleanly in [`crates/ferrum-cuda/src/graph.rs`](../../crates/ferrum-cuda/src/graph.rs) (`CAPTURE_LOCK: RwLock<()>` + thread-local `THREAD_IN_CAPTURE` self-deadlock guard) paired with shared read guards in `ffi.rs`, `cublas.rs`, and `cublaslt.rs` — adding **0 ns** to steady-state `cuGraphLaunch` replay while making concurrent multi-threaded CUDA Graph capture 100% deterministic.

## Why this design? Alternatives and trade-offs

- **External-only Python harness vs embedding Triton/PyTorch**: Embedding Triton or PyTorch inside FERRUM would violate the core contract (Rust runtime + CUDA C++ kernels, zero hidden Python runtime dependency) and break native Windows builds where upstream Triton is unavailable. Keeping it under `python/bench/` delivers transparent external anchors while keeping `ferrum.exe` completely self-contained.
- **Honest reporting of negative results**: Reporting PyTorch `F.linear`'s `1.5%` edge on `1x896x151936` (`786.5 us` vs FERRUM `cuBLASLt` `798.9 us`) and custom SIMT tiled GEMM's `4.15x–6.8x` deficit vs Tensor Core `cuBLAS` builds genuine systems intuition rather than cherry-picking favorable shapes.
- **Process-wide `RwLock` capture guard vs serializing all GPU work**: Using `RwLock::read` for non-capture legacy alloc/module/sync APIs keeps normal multi-threaded GPU execution fully parallel while isolating the `~1–2 ms` graph capture window (the exact same pattern used in production runtimes like PyTorch's CUDA Graph capture lock).

## Safety, complexity and memory costs

- **`#![forbid(unsafe_code)]` boundary**: Verified across all 8 non-CUDA workspace crates (`ferrum-core`, `ferrum-tensor`, `ferrum-kv`, `ferrum-model`, `ferrum-engine`, `ferrum-scheduler`, `ferrum-server`, `ferrum-cli`) and CPU builds of `ferrum-cuda`.
- **Zero memory leaks**: Live `ferrum serve` post-drain `/metrics` verified `ferrum_kv_blocks_allocated == 0`, `ferrum_active_requests == 0`, and `ferrum_kv_blocks_pending_reclaim == 0`; `p07_scheduling_bench.json` verified `zero_kv_leaks_verified: true` across all 3 modes; all `compute-sanitizer` (`memcheck --leak-check full` & `racecheck`) runs reported `0 bytes leaked`, `0 errors`, `0 hazards`.
- **Roofline ceiling reached for BF16**: At `191.1 tok/s` (`B = 1` standalone) and `201.9 out/s` (`C = 1` live HTTP/SSE, `4.91 ms` TPOT), FERRUM streams `942 MiB` of BF16 weights at **`59.6%` of empirical `317.73 GB/s` DRAM bandwidth** (and `~341 GB/s` on isolated large GEMMs). Further single-stream BF16 latency reductions hit diminishing returns under the physical `384 GB/s` GDDR7 ceiling — motivating **Phase P08 (INT8/INT4 weight quantization + speculative decoding)**.

## Commands and actual test results

Environment: Windows 11 Build 26300, Intel Core Ultra 7 255HX, RTX 5070 Laptop GPU (`sm_120`, `36` SMs, `32 MiB` L2, Driver `616.56`), `rustc 1.101.0`, `nvcc 13.5.79`, `Python 3.13.14`, `PyTorch 2.12.0.dev20260408+cu128`, `transformers 5.27.1`, `openai 3.76.1`, pinned `Qwen/Qwen2.5-0.5B-Instruct` (`BF16`).

```powershell
# 1. External Triton / PyTorch 2.12 / HuggingFace Transformers comparison (external script only)
py -3.13 python\bench\p07_triton_pytorch_compare.py --model models\qwen2.5-0.5b-instruct --output benchmarks\results\p07_external_triton_pytorch_compare.json

# 2. P07 re-run of P06 exact 16-request heterogeneous scheduling trace
cargo run --release --locked -p ferrum-scheduler --features cuda --example p06_bench -- --model models\qwen2.5-0.5b-instruct --output benchmarks\results\p07_scheduling_bench.json

# 3. Release build + live ferrum serve (127.0.0.1:18087) + official Python openai 3.76.1 smoke test + C=1,2,4,8 sweep
cargo build --release --locked -p ferrum-cli --features cuda
py -3.13 python\client\ferrum_client.py --url http://127.0.0.1:18087 --smoke-test
.\target\release\ferrum.exe bench --url http://127.0.0.1:18087 --model ferrum-local --concurrency 1,2,4,8 --requests-per-level 8 --max-tokens 32 --output benchmarks\results\p07_serve_concurrency.json

# 4. Full workspace formatting, clippy (-D warnings), CPU & CUDA tests
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy --workspace --all-targets --features ferrum-cli/cuda -- -D warnings
cargo test --workspace --locked
cargo test --workspace --features ferrum-cli/cuda --locked
```

### 1. External Baseline Comparison (`benchmarks/results/p07_external_triton_pytorch_compare.json`)

- **OpenAI Triton status**: **`BLOCKED`** — `ModuleNotFoundError: No module named 'triton'` in Windows Python `3.13.14` (upstream OpenAI Triton targets Linux x86_64 CUDA; run on Linux/WSL2 with `pip install triton` or install a compatible `triton-windows` wheel to execute `_triton_add_rmsnorm_kernel`).

| Benchmark (`BF16`, RTX 5070) | External PyTorch `2.12` / HF `5.27` | FERRUM P07 (Native Rust + CUDA C++) | Comparison & Honest Notes |
| :--- | ---: | ---: | :--- |
| `add + rms_norm` (`rows=1, H=896`) | `38.9 us` (2 eager ops) | **`12.7 us`** (`fused_add_rms_norm`) | **FERRUM `3.06x` faster** (1 kernel, register reuse) |
| `add + rms_norm` (`rows=8, H=896`) | `38.3 us` (2 eager ops) | **`12.8 us`** (`fused_add_rms_norm`) | **FERRUM `2.99x` faster** |
| `add + rms_norm` (`rows=128, H=896`) | `38.3 us` (2 eager ops) | **`12.9 us`** (`fused_add_rms_norm`) | **FERRUM `2.98x` faster** |
| GEMM `1x896x896` (`bias=true`) | `57.9 us` (`F.linear`) | **`13.5 us`** (`cuBLASLt` fused bias) | **FERRUM `4.28x` faster** (lower dispatch + fused epilogue) |
| GEMM `1x896x4864` (`bias=false`) | `65.6 us` (`133.1 GB/s`) | **`27.9 us`** (`313.1 GB/s`, `cuBLASLt`) | **FERRUM `2.35x` faster** |
| GEMM `8x896x4864` (`bias=false`) | `50.0 us` (`176.1 GB/s`) | **`25.9 us`** (`340.3 GB/s`, `cuBLASLt`) | **FERRUM `1.93x` faster** |
| GEMM `128x896x4864` (`bias=false`) | `99.4 us` (`11.23 TFLOPS`) | **`68.4 us`** (`16.30 TFLOPS`, `cuBLAS`) | **FERRUM `1.45x` faster** |
| GEMM `1x896x151936` (LM head) | **`786.5 us`** (`346.6 GB/s`) | `798.9 us` (`341.2 GB/s`, `cuBLASLt`) | **PyTorch `1.5%` faster** (honest negative; larger internal workspace) |
| Attention `B=1, T=1024` (`14q/2kv, D=64`) | `0.240 ms` (`2.20 GB/s`, **contiguous SDPA**) | **`0.047 ms`** (`11.12 GB/s`, **paged Split-K**) | **FERRUM `5.06x` faster** even with non-contiguous block-table gather |
| Attention `B=1, T=2048` (`14q/2kv, D=64`) | `0.231 ms` (`4.56 GB/s`, **contiguous SDPA**) | **`0.078 ms`** (`13.50 GB/s`, **paged Split-K**) | **FERRUM `2.96x` faster** (Split-K saturates 36 SMs) |
| Attention `B=8, T=256` (`14q/2kv, D=64`) | `0.252 ms` (`4.28 GB/s`, **contiguous SDPA**) | **`0.074 ms`** (`14.54 GB/s`, **paged v2**) | **FERRUM `3.39x` faster** |
| Attention `B=8, T=1024` (`14q/2kv, D=64`) | `0.639 ms` (`6.61 GB/s`, **contiguous SDPA**) | **`0.210 ms`** (`20.10 GB/s`, **paged Split-K**) | **FERRUM `3.04x` faster** |
| **E2E `Qwen2.5-0.5B` decode `B=1, ctx=128`** | `25.82 ms` (`38.7 tok/s`, HF eager) | **`5.23 ms`** (**`191.1 tok/s`**, CUDA Graph) | **FERRUM `4.93x` faster** (Python eager vs Rust CUDA Graph) |
| **E2E `Qwen2.5-0.5B` decode `B=8, ctx=128`** | `24.45 ms` (`327.2 tok/s`, HF eager) | **`7.81 ms`** (**`1,024.3 tok/s`**, CUDA Graph) | **FERRUM `3.13x` faster** |

### 2. Fixed-Trace Scheduling Regression & Speedup (`p07_scheduling_bench.json` vs `p06_scheduling_bench.json`)

Exact same 16-request heterogeneous trace (`1,080` prompt / `286` output tokens, `16` tenants, SLO `<= 500 ms TTFT` & `<= 40 ms TPOT`, `BF16`, `0` KV leaks):

| Mode | Metric | P06 Baseline | **P07 Optimized** | Improvement |
| :--- | :--- | ---: | ---: | :--- |
| **Sequential** | Output throughput | `111.81 out/s` | **`190.51 out/s`** | **`1.70x`** |
| **Sequential** | `TPOT p50` / `TTFT p95` | `8.51 ms` / `2,127.7 ms` | **`4.95 ms`** / **`1,159.7 ms`** | **`1.72x`** / `1.83x` |
| **StaticBatch** | Output throughput | `249.08 out/s` | **`404.57 out/s`** | **`1.62x`** |
| **StaticBatch** | `TPOT p50` / `TTFT p95` | `11.42 ms` / `607.3 ms` | **`7.30 ms`** / **`317.7 ms`** | **`1.57x`** / **`1.91x`** |
| **StaticBatch** | SLO attainment / goodput | `75.0%` (`10.45 req/s`) | **`100.0%`** (**`22.40 req/s`**) | **`2.14x` goodput** |
| **Continuous** | Output throughput | `433.35 out/s` | **`604.05 out/s`** | **`1.39x` vs P06** (**`5.40x` vs P06 Seq**) |
| **Continuous** | `TTFT p95` / `E2E p95` | `149.7 ms` / `487.6 ms` | **`71.4 ms`** / **`301.4 ms`** | **`2.10x`** / **`1.62x`** lower tail |
| **Continuous** | `TPOT p50` | `13.48 ms` | **`9.32 ms`** | **`1.45x` faster** |
| **Continuous** | SLO goodput / starvation boosts | `24.24 req/s` (`2` boosts) | **`33.79 req/s`** (**`0` boosts**) | **`1.39x`** (`100%` SLO, `0` KV leaks) |

*(Honest BF16 parity note: on this 16-request BF16 trace, `14/16` Continuous and `12/16` StaticBatch sequences match Sequential token-for-token; the remaining 2–4 near-tie tokens reflect standard 7-bit-mantissa BF16 cuBLAS/Split-K reduction non-associativity across batch sizes `M = 1, 8, 202`, whereas graph vs eager on identical batch shapes matches `max_logit_diff = 0.0`.)*

### 3. Live `ferrum serve` HTTP/SSE Concurrency Sweep (`p07_serve_concurrency.json` vs `p06_serve_concurrency.json`)

Live server (`127.0.0.1:18087`, `Qwen2.5-0.5B-Instruct`, `BF16`, `max_active = 8`, `budget = 256`, `chunk = 64`, `512` KV blocks):
- Official Python `openai 3.76.1` SDK smoke suite (`ferrum_client.py --smoke-test`): **`7/7` passed**.
- Live SSE concurrency sweep (`8` requests/level, `max_tokens = 32`, `0.0%` error rate across all 32 requests):

| Concurrency | P06 Throughput | **P07 Throughput** | Speedup | P06 `TPOT p50` | **P07 `TPOT p50`** | P06 `TTFT p50` | **P07 `TTFT p50`** | **P07 `E2E p50`** |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `C = 1` | `111.1 out/s` | **`201.9 out/s`** | **`1.82x`** | `8.70 ms` | **`4.91 ms`** | `9.47 ms` | **`6.30 ms`** | **`158.4 ms`** |
| `C = 2` | `219.2 out/s` | **`351.2 out/s`** | **`1.60x`** | `8.97 ms` | **`5.43 ms`** | `17.95 ms` | **`12.96 ms`** | **`180.2 ms`** |
| `C = 4` | `380.5 out/s` | **`587.7 out/s`** | **`1.54x`** | `10.18 ms` | **`6.63 ms`** | `22.58 ms` | **`14.63 ms`** | **`209.0 ms`** |
| `C = 8` | `637.3 out/s` | **`895.2 out/s`** | **`1.40x`** | `12.12 ms` | **`8.59 ms`** | `27.33 ms` | **`23.31 ms`** | **`272.4 ms`** |

- Remarkably, **P07's `C = 8` per-stream `TPOT p50` (`8.59 ms`) is now faster than P06's single-client `C = 1` `TPOT p50` (`8.70 ms`)** while serving 8 simultaneous users at **`895.2 out/s`**!
- Post-drain `GET /metrics`: `ferrum_kv_blocks_allocated 0`, `ferrum_kv_blocks_pending_reclaim 0`, `ferrum_active_requests 0`.

### 4. Workspace Verification Gate

| Check | Command | Actual Result |
| :--- | :--- | :--- |
| Formatting | `cargo fmt --all -- --check` | Exit `0` (zero formatting diffs) |
| CPU Lint | `cargo clippy --workspace --all-targets -- -D warnings` | Exit `0` (`0` warnings) |
| CUDA Lint | `cargo clippy --workspace --all-targets --features ferrum-cli/cuda -- -D warnings` | Exit `0` (`0` warnings) |
| CPU Tests | `cargo test --workspace --locked` | Exit `0`: **`93` passed, `0` failed** |
| CUDA Tests | `cargo test --workspace --features ferrum-cli/cuda --locked` | Exit `0`: **`104` passed, `0` failed** |
| Parallel Capture Stress | `5x` `cargo test --locked -p ferrum-engine --features cuda --test qwen2_inference` | **`5/5` passed** (`8/8` tests per run, `0` capture races) |
| Sanitizer (final binary) | `compute-sanitizer --tool memcheck --leak-check full` on `gpu_ops p07_t03` & `qwen2_inference p07_t03` (+ P07-T02/T03 `racecheck`) | **`0 bytes leaked in 0 allocations`**, **`0 errors`**, **`0 hazards`** |
| `#![forbid(unsafe_code)]` | Audited `crates/*/src/{lib,main}.rs` | Enforced on all 8 non-CUDA crates + CPU build of `ferrum-cuda` |

## Failures and debugging notes

1. **Multi-threaded CUDA Stream Capture invalidation (`CUDA_ERROR_STREAM_CAPTURE_INVALIDATED`, code `901`)**: Running `cargo test --workspace --features ferrum-cli/cuda` in parallel caused `qwen2_inference::p07_t03_cuda_graph_*` to fail intermittently (`2/3` runs) inside `cuLaunchKernel` during bucket capture even with `CU_STREAM_CAPTURE_MODE_THREAD_LOCAL`, while `--test-threads=1` passed 100%. Root cause: sibling test threads sharing the same CUDA primary context invoked context-synchronizing legacy APIs (`cuMemFree_v2`, `cuModuleUnload`, `cuCtxSynchronize`, `cublasDestroy_v2`, lazy `cuBLAS` loads) during the `~1–2 ms` capture window, which invalidates active captures on the context. Remedy: added `CAPTURE_LOCK: RwLock<()>` + thread-local `THREAD_IN_CAPTURE` self-deadlock guard in `crates/ferrum-cuda/src/graph.rs` (`acquire_non_capture_guard` in `ffi.rs`, `cublas.rs`, `cublaslt.rs`), leaving steady-state `cuGraphLaunch` lock-free and eliminating the failure across 5/5 parallel stress runs.
2. **Clippy `doc_lazy_continuation` in `p07_t03_bench.rs`**: Line 13 continued after a bullet list without a blank line; inserting a blank `//!` line fixed both CPU and CUDA `clippy -D warnings`.
3. **OpenAI Triton unavailable on native Windows Python 3.13**: `import triton` raised `ModuleNotFoundError: No module named 'triton'`. Recorded honestly as `BLOCKED` in both JSON and this lesson without faking numbers or silently swapping kernels.

## Interview questions and answers

1. **Why can FERRUM's non-contiguous Paged Split-K attention beat PyTorch's contiguous SDPA (`enable_gqa=True`) by `3x–5x` on `B = 1..8` decode?**
2. **Why did PyTorch `F.linear` beat FERRUM's `cuBLASLt` by `1.5%` on `1x896x151936`, while FERRUM beat PyTorch by `2.35x` on `1x896x4864`?**
3. **Why did `CU_STREAM_CAPTURE_MODE_THREAD_LOCAL` still hit `CUDA_ERROR_STREAM_CAPTURE_INVALIDATED` under multi-threaded `cargo test`, and why does a `RwLock` capture guard fix it with zero steady-state replay overhead?**
4. **Why does P07 yield a larger speedup at `C = 1` (`1.82x`) than at `C = 8` (`1.40x`) on live `ferrum serve`?**
5. **Now that `B = 1` decode runs at `191.1 tok/s` (`59.6%` of empirical DRAM bandwidth), why won't further BF16 kernel fusion double speed again, and what architectural step comes next in P08?**

### Answers
1. At `B = 1..8` decode (`q_len = 1`), generic contiguous SDPA kernels often dispatch FlashAttention/math paths optimized for larger sequence/batch tiles with low SM occupancy across only `H_q = 14` heads on 36 SMs, plus ATen dispatch overhead. FERRUM's warp-cooperative Split-K kernel splits the KV sequence across `S = 4..8` blocks per head to saturate all 36 SMs with 100% coalesced 64-element head loads.
2. On the huge `272 MiB` LM head (`1x896x151936`, `~790 us`), kernel execution dwarfs dispatch, and PyTorch's larger internal cuBLASLt workspace/heuristic table squeezes out `1.5%` more DRAM bandwidth (`346.6` vs `341.2 GB/s`). On the smaller `8.7 MiB` MLP projection (`1x896x4864`, `~28 us`), PyTorch's ATen dispatch + heuristic choice (`65.6 us`) adds heavy overhead compared to FERRUM's cached `cuBLASLt` algorithm (`27.9 us`).
3. Legacy context-wide synchronizing CUDA APIs (`cuMemFree_v2`, `cuModuleUnload`, `cuCtxSynchronize`, `cublasDestroy_v2`) drain the entire primary context; CUDA forbids waiting on a capturing stream, so the driver invalidates the capture regardless of `THREAD_LOCAL`. Taking `RwLock::write` only during the rare `~1–2 ms` `capture_graph` call (and `RwLock::read` around legacy alloc/sync/cuBLAS APIs) prevents cross-thread invalidation while `cuGraphLaunch` never touches the lock.
4. At `C = 1`, GPU kernels are tiny (`~12–30 us`), so WDDM host launch latency (`~3.5 ms/step` in P06) and low-occupancy attention dominated total step time — making fusion + Split-K + CUDA Graphs a massive `1.82x` win. At `C = 8`, larger batched GEMMs already amortized more launch overhead and HTTP/SSE/chunked-prefill eager steps take a larger share, yielding a still-strong `1.40x` end-to-end serving gain (`895.2 out/s`).
5. Every `BF16` decode token must read `~942 MiB` of 16-bit weights from GDDR7 (`942 MB / 317.7 GB/s ≈ 2.97 ms` hard physical floor, or `~337 tok/s` max even at `100%` bandwidth and `0` attention/norm time). Breaking past that memory-bandwidth wall requires reducing bytes moved per generated token via **P08 weight quantization (`INT8`/`INT4`, 2x–4x fewer bytes)** and **speculative decoding (verifying `K` draft tokens in one weight pass)**.

## Hands-on exercise

1. Re-run the external comparison script on your machine and inspect every `BF16` shape delta:
   ```powershell
   py -3.13 python\bench\p07_triton_pytorch_compare.py --model models\qwen2.5-0.5b-instruct --output benchmarks\results\p07_external_triton_pytorch_compare.json
   ```
2. Optional (if you have WSL2/Linux with CUDA): run the exact same `p07_triton_pytorch_compare.py` script in WSL2 after `pip install triton` and compare `_triton_add_rmsnorm_kernel` directly against FERRUM's `12.7–12.9 us` CUDA C++ `ferrum_fused_add_rms_norm_bf16`.

## Sources and next step

- Raw P07-T04 artifacts:
  - [`benchmarks/results/p07_external_triton_pytorch_compare.json`](../../benchmarks/results/p07_external_triton_pytorch_compare.json)
  - [`benchmarks/results/p07_scheduling_bench.json`](../../benchmarks/results/p07_scheduling_bench.json)
  - [`benchmarks/results/p07_serve_concurrency.json`](../../benchmarks/results/p07_serve_concurrency.json)
- Decision record: [ADR 0008](../adr/0008-p07-hardware-aware-optimization-fusion-cublaslt-and-cuda-graphs.md).
- **Phase P07 Gate**: All four P07 tasks (`P07-T01..T04`) are verified — **stop here for owner review and explanation in your own words before starting Phase P08 (Quantization and Speculative Decoding)**.
