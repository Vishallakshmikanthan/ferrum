# ADR 0005: Dedicated Inference Worker Thread, Bounded Backpressure Channels, Fail-Closed Security, and Documented OpenAI Subset

- **Status**: Accepted (Phase P04, verified 2026-12-26)
- **Date**: 2026-12-26
- **Deciders**: FERRUM engineering & learning contract (`AGENTS.md`, `IMPLEMENTATION.md`)

## Context

Phase P04 turns FERRUM's verified Qwen2 inference engine into a developer-facing CLI (`ferrum`) and local HTTP/SSE serving runtime (`ferrum-server`) usable from `curl`, `ferrum bench`, and the official Python `openai` SDK. Five architectural decisions govern safety, tail latency, API honesty, and clean upgrade paths into P05/P06:

1. How to bridge asynchronous Tokio/Axum HTTP I/O with synchronous CPU/CUDA transformer execution without stalling health checks or migrating CUDA contexts across OS threads.
2. How to enforce bounded memory and stop GPU work immediately when a client disconnects mid-stream or hits a deadline.
3. How to handle OpenAI Chat Completions features that FERRUM does not implement yet (`tools`, `response_format`, `logprobs`, `n > 1`).
4. How to prevent accidental LAN/WAN GPU exposure and private prompt leaks by default.
5. How to guarantee reproducible offline-first model management (`model fetch` / `model inspect`).

## Decision

1. **Dedicated OS inference worker thread (`ferrum-server/src/worker.rs`) + synchronous engine callback (`ferrum-engine/src/generate.rs`)**:
   - Keep `ferrum-engine` strictly synchronous, `#![forbid(unsafe_code)]`, and free of Tokio/HTTP dependencies by exposing `generate_tokens_streaming(..., on_token: impl FnMut(TokenEvent) -> StreamControl)`.
   - Run all model loading and inference on one dedicated OS thread (`"ferrum-inference-worker"`) owning `Box<CpuQwen2Engine>` or `Box<CudaQwen2Engine>`, communicating with Axum over bounded `tokio::sync::mpsc` queues and reporting startup readiness over an awaited `tokio::sync::oneshot` channel.
   - Keep `ferrum-server` and `ferrum-cli` strictly `#![forbid(unsafe_code)]`.
2. **Bounded backpressure, deadlines, and RAII disconnect cancellation**:
   - Bound pending requests with `max_queue_depth` (`try_send` -> immediate HTTP `503 Service Unavailable` via compact 1-byte `SubmitError`) and per-request deltas with `stream_channel_capacity`.
   - Attach an RAII `ActiveRequestGuard` to both non-streaming futures and `SseCompletionStream`. On abrupt client disconnect or timeout expiry, `Drop` flips a shared `AtomicBool` (`Release`), decrements `ferrum_active_requests`, and closes the stream channel; the worker checks both on every decode step and halts cooperatively via `StreamControl::Cancel`, dropping the KV cache cleanly.
3. **Strict, fail-closed OpenAI-compatible subset (`crates/ferrum-server/src/protocol.rs`, `docs/API.md`)**:
   - Apply `#[serde(deny_unknown_fields)]` on `ChatCompletionRequest` and explicitly reject unsupported OpenAI parameters (`tools`, `tool_choice`, `response_format`, `logprobs`, `logit_bias`, `stop`, `n > 1`) with HTTP `400 Bad Request`.
   - Implement exact OpenAI SSE framing (`chat.completion.chunk`, terminal `finish_reason`, literal `data: [DONE]`) verified live against the official Python `openai 3.76.1` SDK.
4. **Loopback-by-default security and zero prompt logging (`crates/ferrum-server/src/config.rs`, `rate_limit.rs`)**:
   - Default bind address is `127.0.0.1:8080`. `ServerConfig::validate()` refuses startup on any non-loopback host unless BOTH `--api-key` (verified via constant-time comparison) AND `--rate-limit-rpm` (token-bucket returning `429` + `Retry-After`) are explicitly configured.
   - Disable prompt content logging by default (`log_prompts = false`), logging only request ID, model, stream flag, message count, and `max_tokens`.
5. **Pinned atomic model fetch and offline-first execution (`crates/ferrum-cli/src/model_cmd.rs`)**:
   - Require a 40-character hexadecimal HuggingFace commit SHA by default (explicit `--allow-unpinned` override), stream downloads to `<file>.part`, verify LFS SHA-256 digests via `sha2 0.11.3`, and rename atomically into place.
   - Keep `model inspect`, `run`, and `serve` 100% offline against local directories.
   - Omit Docker packaging until a local GPU container runtime is available and verified (currently marked `BLOCKED`).

## Consequences

### Positive
- **Zero-`unsafe` control plane**: `ferrum-core`, `ferrum-tensor`, `ferrum-model`, `ferrum-engine`, `ferrum-server`, and `ferrum-cli` all enforce `#![forbid(unsafe_code)]`.
- **Verified interoperability & resilience**: Passes `66` CPU tests and `71` CUDA tests (`0` warnings under `-D warnings`), plus live RTX 5070 verification with the official Python `openai 3.76.1` SDK (`non-stream`, `stream=True`, `400` validation) and `ferrum bench` (`131.7 out/s`, `TTFT p50 = 10.9 ms` at concurrency 1; `0%` error rate; `active_requests == 0` after all runs).
- **Clean upgrade path to P05/P06**: `WorkerExecutor` and the bounded request queue separate HTTP/SSE transport from execution so Phase P05 (Paged KV Cache) and Phase P06 (Continuous Batching Scheduler) can replace the serial worker interior without breaking the HTTP API or clients.

### Negative / Trade-offs
- **Serial FIFO head-of-line queueing in P04**: Because one worker executes one request to completion at a time, concurrency `2` measured `TTFT p50 = 285.5 ms` vs `10.9 ms` at concurrency `1` (`benchmarks/results/p04_bench_sanity.json`). This honest negative/baseline result directly motivates Phase P06 continuous batching.
- **Cooperative cancellation granularity**: Stopping an in-flight decode takes up to one decode step (`~7–9 ms` in BF16) rather than preempting mid-kernel, which is a deliberate safety trade-off to keep CUDA stream and VRAM RAII intact.
- **No Docker GPU image yet**: Omitting an unverified `Dockerfile` delays containerized deployment until a Linux/WSL2 Docker GPU host is verified.
