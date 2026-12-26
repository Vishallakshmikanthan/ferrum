# FERRUM Cumulative Architecture Map

This document tracks the implemented crate topology and runtime data flow as each phase completes. Planned phases are labeled clearly so implemented modules are never confused with future design proposals.

## Implemented Topology (Phases P00–P11)

```mermaid
flowchart TD
  subgraph Clients_and_Scripts["Developer Clients, Smoke Harness & External Benchmarks (P04–P08)"]
    PYCLIENT["python/client/ferrum_client.py<br/>(Official Python openai 3.76.1 SDK client + --smoke-test)"]
    SMOKE["scripts/smoke_test.ps1 & docs/API.md<br/>(One-command Windows smoke check + curl / X-Ferrum-Tenant)"]
    PYBENCH["python/bench/p07_triton_pytorch_compare.py<br/>(External-only PyTorch 2.12 / HF Transformers / optional Triton bench)"]
  end

  subgraph Implemented_P00_P08["Implemented in P00–P08"]
    CLI["ferrum-cli (`#![forbid(unsafe_code)]`)<br/>(`doctor`, `model fetch/inspect`, `run`,<br/>`serve --max-active/--max-batch-tokens/--prefill-chunk-size`, `bench`)"]
    SERVER["ferrum-server (`#![forbid(unsafe_code)]`)<br/>(Axum HTTP/SSE `/health`, `/ready`, `/v1/models`,<br/>`/metrics` + KV/prefix/scheduler counters, `X-Ferrum-Tenant`,<br/>dedicated OS worker running ContinuousScheduler loop)"]
    SCHED["ferrum-scheduler (`#![forbid(unsafe_code)]`)<br/>(`Sequence` state machine, `SchedulerConfig`, `SchedulingMode`,<br/>`ContinuousScheduler`, chunked prefill, Tenant RR fairness,<br/>starvation aging boost, `run_fixed_trace` SLO goodput, `p06_bench`)"]
    ENGINE["ferrum-engine (`#![forbid(unsafe_code)]`)<br/>(`CpuQwen2Engine`, `CudaQwen2Engine`, `QuantizedCpuQwen2Engine`,<br/>`QuantizedCudaQwen2Engine` [W8A16/W4A16 + CUDA Graphs],<br/>`speculative` [Greedy, Exact Rejection Sampling, KV Rollback, Adaptive K],<br/>perplexity evaluator, `p07_*`, `p08_*`)"]
    KV["ferrum-kv (`#![forbid(unsafe_code)]`)<br/>(`KvCacheGeometry`, `KvMemoryBudget`, `FragmentationComparison`,<br/>`BlockAllocator` incl. `rollback_table`, `BlockTable`, `BlockGeneration`,<br/>CoW, `CompletionFence`, `PagedKvManager` LRU prefix cache)"]
    MODEL["ferrum-model (`#![forbid(unsafe_code)]`)<br/>(`Qwen2Config`, strict 290-tensor Safetensors loader,<br/>`FerrumTokenizer`, Qwen2.5 ChatML, synthetic fixtures)"]
    CUDA["ferrum-cuda (`--features cuda`)<br/>(`CudaContext`, `CudaStream`, `CudaEvent`, `DeviceBuffer`, `PinnedHostBuffer`,<br/>`CudaMemoryPool`, `NvtxRange`, `roofline`, `CuBlasHandle`,<br/>`CuBlasLtHandle` [incl. native sm_120 FP8 & NVFP4 probes],<br/>`AutotuneCache`, `CudaGraph`/`CudaGraphExec` + `CAPTURE_LOCK`, `CudaKernels`)"]
    KERNELS["kernels/cuda/ & csrc/<br/>(`elementwise.cu`, `reductions.cu`, `rope.cu`, `transformer.cu`,<br/>`paged_attention.cu` [v2 + Split-K], `fused_ops.cu`, `gemm_tiled.cu`,<br/>`quant_gemm.cu` [W8A16/W4A16 fused GEMV + dequant], `nvtx_shim.c`)"]
    TENSOR["ferrum-tensor (`#![forbid(unsafe_code)]`)<br/>(`CpuBuffer`, `Arc&lt;Storage&gt;`, `Tensor` views, 8 CPU FP32 ops,<br/>`trait Backend`, `CpuBackend`, `quant` [INT8 per-row & INT4 groupwise])"]
    CORE["ferrum-core (`#![forbid(unsafe_code)]`)<br/>(`FerrumError`, `Result`, `DType`, `Device`,<br/>`Shape`, `Strides`, `TensorLayout`, `EnvironmentManifest`)"]
  end

  subgraph Test_Oracles["Differential Test Oracles Only (Not Runtime Path)"]
    PY1["python/oracle/p01_oracle.py<br/>(PyTorch 2.12 operator oracle)"]
    PY3["python/oracle/p03_oracle.py<br/>(Transformers 5.27.1 layer/logit/greedy oracle on<br/>pinned Qwen2.5-0.5B-Instruct rev 7ae55760...)"]
  end

  PYCLIENT -.->|"HTTP/SSE + X-Ferrum-Tenant"| SERVER
  SMOKE -.->|"runs"| CLI
  SMOKE -.->|"runs"| PYCLIENT
  PYBENCH -.->|"external comparison only"| ENGINE
  CLI --> SERVER
  CLI --> ENGINE
  CLI --> MODEL
  CLI --> CUDA
  CLI --> CORE
  SERVER --> SCHED
  SERVER --> ENGINE
  SERVER --> KV
  SERVER --> MODEL
  SERVER --> CORE
  SERVER -.->|"optional `--features cuda`"| CUDA
  SCHED --> ENGINE
  SCHED --> KV
  SCHED --> CORE
  ENGINE --> KV
  ENGINE --> MODEL
  ENGINE --> TENSOR
  ENGINE --> CORE
  ENGINE -.->|"optional `--features cuda`"| CUDA
  KV --> CORE
  MODEL --> TENSOR
  MODEL --> CORE
  CUDA --> CORE
  CUDA --> KERNELS
  TENSOR --> CORE
  PY1 -.->|"differential tests"| TENSOR
  PY3 -.->|"differential verification"| ENGINE
```

## Crate Ownership and Safety Boundaries (P00–P11)

| Crate / Dir | Path | `unsafe` Policy | Dependencies (Workspace) | Responsibility |
| :--- | :--- | :--- | :--- | :--- |
| `ferrum-core` | `crates/ferrum-core` | `#![forbid(unsafe_code)]` | None | `FerrumError`, `Result<T>`, `DType`, `Device`, `Shape`, `Strides`, `TensorLayout`, `EnvironmentManifest`. |
| `ferrum-tensor` | `crates/ferrum-tensor` | `#![forbid(unsafe_code)]` | `ferrum-core` | `CpuBuffer`, `Storage`, `Tensor` zero-copy views, 8 CPU reference ops, `Backend` trait, `CpuBackend`, plus P08 weight-only `QuantizedInt8Matrix` & `QuantizedInt4Matrix` packing/dequant/reference matmul. |
| `ferrum-kv` | `crates/ferrum-kv` | `#![forbid(unsafe_code)]` | `ferrum-core` | Checked KV memory math & fragmentation model, generational `BlockAllocator` (incl. `rollback_table`), `BlockTable`, refcounts, CoW, `CompletionFence`, tenant-scoped `PagedKvManager` prefix cache & LRU eviction. |
| `ferrum-cuda` | `crates/ferrum-cuda` | `#![forbid(unsafe_code)]` in CPU mode; single-op documented `// SAFETY:` blocks under `--features cuda` | `ferrum-core` (`ferrum-tensor` dev-dep) | Hardware probe, RAII contexts/streams/events, device/typed-float/pinned buffers, event-safe memory pool, NVTX3 RAII ranges, Roofline analyzer, dynamic `cuBLAS` + `cuBLASLt` (incl. native `sm_120` FP8 & NVFP4 Tensor Core probes) + `AutotuneCache`, RAII `CudaGraph`/`CudaGraphExec` + multi-thread `CAPTURE_LOCK`, all P02–P08 CUBIN launchers (incl. fused `W8A16`/`W4A16` GEMV & dequant), dual timing. |
| `kernels/cuda` | `kernels/cuda` + `crates/ferrum-cuda/csrc` | CUDA C++ (`nvcc -cubin`, `compute-sanitizer` verified) + C NVTX3 shim | None | Custom C ABI GPU kernels (`elementwise`, `reductions`, `rope`, `transformer`, `paged_attention` [single-seq, ragged, `v2`, Split-K], `fused_ops`, `gemm_tiled`, `quant_gemm` [coalesced dequant + vectorized fused `W8A16`/`W4A16` GEMV]), plus `nvtx_shim.c`. |
| `ferrum-model` | `crates/ferrum-model` | `#![forbid(unsafe_code)]` | `ferrum-core`, `ferrum-tensor` | Pinned Safetensors weight loader (single & sharded), strict Qwen2 schema validation, `tokenizers 1.0.1` wrapper, Qwen2.5 ChatML formatter, synthetic checkpoint fixtures. |
| `ferrum-engine` | `crates/ferrum-engine` | `#![forbid(unsafe_code)]` (both CPU & CUDA modes) | `ferrum-core`, `ferrum-tensor`, `ferrum-kv`, `ferrum-model`, optional `ferrum-cuda` | `CpuQwen2Engine`, `CudaQwen2Engine` (P07 fused/Split-K/CUDA Graphs + `forward_all_logits`/`forward_paged_all_logits`), `QuantizedCpuQwen2Engine`, `QuantizedCudaQwen2Engine` (`W8A16`/`W4A16` hybrid + CUDA Graphs), `speculative` (`Greedy`, exact `StochasticRejection`, KV rollback, `AdaptiveDraftController`), perplexity evaluator, contiguous/paged KV pools (`truncate`), seeded sampling, `p05..p08` benchmarks. |
| `ferrum-scheduler` | `crates/ferrum-scheduler` | `#![forbid(unsafe_code)]` (both CPU & CUDA modes) | `ferrum-core`, `ferrum-kv`, `ferrum-engine`, optional `ferrum-cuda` | Strict `Sequence` state machine, `SchedulingMode` (`Sequential`/`StaticBatch`/`Continuous`), iteration-level `ContinuousScheduler`, chunked prefill, Tenant RR fair queueing, starvation aging boost, bounded overload rejection, cancellation, `run_fixed_trace` SLO goodput harness, `p06_bench`. |
| `ferrum-server` | `crates/ferrum-server` | `#![forbid(unsafe_code)]` (both CPU & CUDA modes) | `ferrum-core`, `ferrum-kv`, `ferrum-model`, `ferrum-engine`, `ferrum-scheduler`, optional `ferrum-cuda` | Loopback-default Axum HTTP/SSE server, strict OpenAI subset validation, `X-Ferrum-Tenant` fairness + prefix isolation, dedicated OS worker running concurrent `ContinuousScheduler` (inheriting P07 CUDA Graphs & fused ops), bounded queues (`503`), timeouts (`504`), RAII cancel-on-drop, Bearer auth (`401`), rate limits (`429`), Prometheus KV/prefix/scheduler metrics. |
| `ferrum-cli` | `crates/ferrum-cli` | `#![forbid(unsafe_code)]` (both CPU & CUDA modes) | `ferrum-core`, `ferrum-cuda`, `ferrum-model`, `ferrum-engine`, `ferrum-server` | Unified `ferrum` binary: `doctor`, `model fetch`/`inspect`, `run`, `serve` (`--block-size`, `--kv-blocks`, `--max-active`, `--max-batch-tokens`, `--prefill-chunk-size`), and `bench`. |
| `python/client` & `python/bench` | `python/client/ferrum_client.py`, `python/bench/p07_triton_pytorch_compare.py` | Python client & external benchmark (non-runtime) | `openai 3.76.1`, `torch 2.12`, `transformers 5.27.1` (optional `triton`) | Official Python OpenAI SDK client + `--smoke-test` suite, and external PyTorch/HF/Triton P07-T04 benchmark harness. |
| `experiments/cuda-rust` | `experiments/cuda-rust/{cutile-exp,oxide-exp,oxide-verify-exp}` | **Excluded from root workspace** (`exclude = ["experiments"]`); experimental alpha research only | Pinned `NVIDIA/cuda-rust` (`cutile-exp` @ `92b6886933` on Rust `1.101.0`; `oxide-exp` & `oxide-verify-exp` @ `cuda-oxide/v0.5.0` `32b93c104d` on Rust `1.99.1` + Lean `v4.33.1`) | Isolated native CUDA Rust evaluation: Tile IR (`cutile-rs`), SIMT Rust (`cuda-oxide`), 3-way `vector_add` & `RMSNorm` CUDA-event benchmarks vs CUDA C++, and compile-time Lean 4 `#[verify]` positive & negative proofs (`cute-rs` CUTLASS compiler honestly **BLOCKED** on Windows). |
| `experiments/distributed` | `experiments/distributed/` (`ferrum-distributed`) | **Excluded from root workspace** (`exclude = ["experiments"]`); `#![forbid(unsafe_code)]`; research only | Pinned Rust `1.101.0`, path deps on `ferrum-core`/`kv`/`model`/`engine`, `tokio`, `sha2`, `serde` | Isolated Phase P10 distributed inference research: `PrefillWorker`/`DecodeWorker` interfaces, 2-step versioned `FKVT`/`FAKV` loopback TCP KV transfer with SHA-256 & cancellation, tenant-scoped `CacheAwareRouter`, `WorkerHealthTracker` circuit breakers, bounded retries, `IdempotencyLedger`, labeled `3P+3D` discrete-event simulator, and automated P10-T03 multi-GPU/NIXL/NCCL hardware audit (honestly **BLOCKED** on 1-GPU Windows). |
| `scripts` & `.github/workflows` | `scripts/{demo.ps1,generate_benchmark_report.py,dependency_audit.py}`, `.github/workflows/{ci,gpu-optional}.yml` | Release automation, audit & CI | Python `3.13+` stdlib, PowerShell, GitHub Actions | Phase P11 release hardening: script-generated `benchmarks/REPORT.md` + `p11_summary_metrics.csv`, `Cargo.lock` dependency/license/`forbid(unsafe_code)` policy audit, owner-led live demo script, CPU CI (incl. parser fuzz, scheduler stress, P10 distributed, RustSec) + optional self-hosted GPU CI. |
