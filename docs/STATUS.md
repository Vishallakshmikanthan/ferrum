# FERRUM Project Status

Last updated: 2026-12-26  
Current phase: **P04 — Usable developer product** (STOPPED AT P04 GATE FOR OWNER REVIEW)

## Verified Baseline Environment
Recorded live in [configs/environment-manifest.json](../configs/environment-manifest.json):
- **OS**: Windows 11 Build 26300 (`x86_64-pc-windows-msvc`)
- **CPU / RAM**: Intel Core Ultra 7 255HX (20 physical / 20 logical cores), 31.43 GiB RAM
- **Rust**: `rustc 1.101.0`, `cargo 1.101.0`, `rustfmt 1.12.0-stable`, `clippy 0.1.101` (pinned in [rust-toolchain.toml](../rust-toolchain.toml))
- **Host C++ / Build**: MSVC `cl.exe 19.51.36248` (Visual Studio Build Tools 2026), Windows SDK `10.0.26100.0`, CMake `4.5.2`
- **GPU**: `NVIDIA GeForce RTX 5070 Laptop GPU` — Compute Capability `12.0` (`sm_120`), `8123.44 MiB` (`7.93 GiB`) usable CUDA VRAM, `36` SMs, warp size `32`, `32 MiB` L2 cache, WDDM driver model
- **NVIDIA Driver / CUDA**: Driver `616.56` (CUDA Driver API `13.4` / `13040`), CUDA Toolkit `13.5.79` (`nvcc` compiling native `sm_120` CUBINs + `cublas64_13.dll`)
- **Sanitizer / Oracles / SDK**: `compute-sanitizer 2026.4.0.0`, PyTorch `2.12.0.dev20260408+cu128`, HuggingFace `transformers 5.27.1`, official `openai 3.76.1` SDK (Python `3.13.14`)
- **Container Runtime**: Docker CLI `29.6.1` installed, daemon offline (`npipe:////./pipe/dockerDesktopLinuxEngine` unavailable) — GPU container build **BLOCKED**
- **Pinned Model (local gitignored `models/`)**: `Qwen/Qwen2.5-0.5B-Instruct`, rev `7ae557604adf67be50417f59c2c2f167def9a775`, **Apache-2.0**, `988,097,824` B `model.safetensors` (`494,032,768` params, `290` BF16 tensors, SHA-256 `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`)

## Phase Gate Summary

| Phase | Gate Status | Summary |
| :--- | :--- | :--- |
| **P00** — Environment & Reproducibility | **PASSED** (owner approved) | Hardware probe, Cargo workspace, `ferrum doctor --json`, live RTX 5070 Driver API manifest, CPU CI. |
| **P01** — Tensor & Rust Fundamentals | **PASSED** (owner approved) | Checked shapes/strides/overflow, RAII `CpuBuffer`/`Arc<Storage>`, 8 CPU reference ops, 200-case live PyTorch differential tests, object-safe `Backend` trait + `CpuBackend`. |
| **P02** — CUDA Execution Layer | **PASSED** (owner approved) | Primary context, streams/events, RAII device & pinned buffers, event-safe memory pool, 7 custom `sm_120` CUBIN kernels, dynamic `cuBLAS` 2-D/batched GEMM, dual timing, **0 memcheck/racecheck findings**. |
| **P03** — Real Transformer Inference | **PASSED** (owner approved) | Zero-`unsafe` `ferrum-model` & `ferrum-engine`, strict 290-tensor Safetensors validator, `tokenizers 1.0.1` + Qwen2.5 ChatML, CPU FP32 + GPU `F32`/`BF16`/`F16`, contiguous KV cache, greedy + seeded sampling, **0 sanitizer findings**, verified layer/logit/greedy parity vs HuggingFace Transformers. |
| **P04** — Usable Developer Product | **PASSED** (awaiting owner review) | Unified `#![forbid(unsafe_code)]` CLI (`doctor`, `model fetch`/`inspect`, `run`, `serve`, `bench`), offline local model execution, loopback-default Axum HTTP/SSE `ferrum-server`, dedicated OS worker thread, bounded queues (`503`), timeouts (`504`), RAII disconnect cancellation, Bearer auth (`401`), token-bucket rate limits (`429`), official Python `openai 3.76.1` SDK smoke test + `ferrum bench` (`131.7 out/s` @ C=1 on RTX 5070). Docker GPU build honestly marked **BLOCKED** and omitted. |

## P04 Gate Checklist

| Requirement | Status | Evidence |
| :--- | :--- | :--- |
| CLI subcommands `doctor`, `model fetch`/`inspect`, `run`, `serve`, `bench` with clear errors, JSON output, and offline local directory support | **PASS** | `ferrum-cli` unit tests (5/5), `tests/cli_integration.rs` (2/2), `tests/doctor_cli.rs` (3/3 CPU, 2/2 CUDA), live offline `ferrum model inspect` & `ferrum run --backend cuda --dtype bf16 --stream` (`138.5 tok/s`) |
| Axum HTTP/SSE server (`GET /health`, `/ready`, `/v1/models`, `/metrics`; `POST /v1/chat/completions` non-stream + SSE with `finish_reason` and `data: [DONE]`), dedicated worker thread, strict unsupported-field rejection | **PASS** | `ferrum-server` unit tests (4/4), `real_synthetic_qwen2_endpoints_streaming_and_strict_validation`, live RTX 5070 verification rejecting `tools` with HTTP `400` and emitting terminal `finish_reason` + `[DONE]` |
| Bounded queues (`503`), bounded streams, per-request timeouts (`504`), disconnect cancellation releasing worker & metrics cleanly, optional API key (`401`) + rate limit (`429`), loopback bind default refusing non-loopback without auth+rate-limit, no prompt logging by default | **PASS** | `client_disconnect_mid_sse_cancels_worker_and_releases_resources`, `enforces_api_key_rate_limit_timeout_and_bounded_queue_overload`, `rejects_unpinned_fetch_and_remote_serve_without_auth_and_rate_limit`; post-traffic `/metrics` verified `ferrum_active_requests == 0` and `ferrum_queued_requests == 0` |
| Python OpenAI-compatible client, `curl` examples, documented API subset, one-command smoke test, and HTTP/SSE concurrency benchmark | **PASS** | `python/client/ferrum_client.py --smoke-test` passed live against `ferrum serve` with official **`openai 3.76.1`** SDK; `docs/API.md`; `scripts/smoke_test.ps1`; `ferrum bench` saved [benchmarks/results/p04_bench_sanity.json](../benchmarks/results/p04_bench_sanity.json) (`C=1`: `131.7 out/s`, `TTFT p50 = 10.9 ms`; `C=2`: `115.9 out/s`, `TTFT p50 = 285.5 ms`) |
| Docker GPU container build (only if GPU runtime is verified) | **BLOCKED (Omitted)** | Local Docker daemon is offline (`npipe:////./pipe/dockerDesktopLinuxEngine` unreachable) and no GPU container runtime is available; per `IMPLEMENTATION.md`, no unverified `Dockerfile` was committed |
| Zero `unsafe` outside `ferrum-cuda`; CPU & CUDA Clippy/tests pass with `-D warnings` | **PASS** | `cargo clippy --workspace --all-targets -- -D warnings` (CPU & CUDA) exit `0`; `66` CPU tests & `71` CUDA tests passed, `0` failed |
| Owner review and explanation in own words before P05 | **PENDING** | Awaiting owner review at P04 gate |

## Resolved & Open Engineering Notes
- **Resolved in P04**: Async `InferenceWorker::spawn_qwen2` startup (preventing Tokio runtime blocking panic), boxed `RealEngine` variants and compact `SubmitError` enum for zero Clippy warnings, `sha2 0.11.3` streaming hex digest helper, and deduplicated `GLOSSARY.md` P03 rows.
- **Open for P05**: Replace per-request contiguous KV cache (`CpuKvCache`/`GpuKvCache`) with fixed-size KV block pools, block tables, copy-on-write prefix sharing, and paged GQA attention kernels (`ferrum-kv`), then compare fragmentation and VRAM headroom against P03/P04 baselines.

## Next Approved Milestone
After owner review of P04: **P05 — Paged KV cache and prefix reuse** (block allocator, block tables, paged attention kernel, prefix caching, and VRAM fragmentation benchmarks).
