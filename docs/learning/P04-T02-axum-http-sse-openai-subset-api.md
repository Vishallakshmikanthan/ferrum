# P04-T02: Axum HTTP/SSE Server and Documented OpenAI-Compatible Subset API
Status: verified

## What problem does this solve?

CLI execution serves one terminal invocation at a time, whereas applications, SDKs, and load generators talk over HTTP with live token streaming. Serving an LLM cleanly over HTTP requires solving three systems problems:

1. **Async I/O must never block on compute**: Running CPU or GPU inference inside Tokio async worker threads stalls TCP accepts, `/health` checks, `/metrics` scrapes, and SSE flushes for every other connection.
2. **Honest API subset instead of silent no-ops**: OpenAI's full Chat Completions specification includes function `tools`, `tool_choice`, `response_format`, `logprobs`, `logit_bias`, and `n > 1`. Silently ignoring unsupported fields hides bugs when clients assume tool calling or JSON schema enforcement is active. FERRUM validates every field strictly and returns HTTP `400 Bad Request` with a clear error message for any unsupported feature.
3. **Wire-accurate SSE streaming**: Clients such as the official Python `openai` SDK expect `Content-Type: text/event-stream` carrying `chat.completion.chunk` JSON objects, a terminal chunk setting `finish_reason` (`"stop"` or `"length"`), and a final `data: [DONE]` frame.

In P04-T02, we implemented `ferrum-server` (`#![forbid(unsafe_code)]`) exposing `GET /health`, `GET /ready`, `GET /v1/models`, `GET /metrics`, and `POST /v1/chat/completions` (non-streaming JSON and SSE streaming) backed by a dedicated OS inference worker thread.

## Prerequisites and glossary

Read [P04-T01](P04-T01-developer-cli-and-offline-model-management.md) and [GLOSSARY.md](GLOSSARY.md) first.

| Term | Acronym | Plain definition |
| :--- | :--- | :--- |
| Liveness vs Readiness | `/health` vs `/ready` | `/health` returns `200` whenever the HTTP server process is alive; `/ready` returns `200` only when the model and inference worker are ready (`503` otherwise). |
| OpenAI-Compatible Subset | — | Explicitly documented subset of `/v1/models` and `/v1/chat/completions` where unsupported parameters fail closed with HTTP `400`. |
| Prometheus Exposition Format | — | Plain-text telemetry format (`# HELP`, `# TYPE`, counters, gauges) served on `GET /metrics` with `text/plain; version=0.0.4; charset=utf-8`. |
| Server-Sent Events | SSE | Unidirectional HTTP streaming protocol (`text/event-stream`) delivering `data: <payload>\n\n` frames terminated by `data: [DONE]\n\n`. |
| Tokio Async Runtime | — | Cooperative multi-threaded Rust async executor handling concurrent network sockets without spawning one OS thread per connection. |

## Worked example (small numbers)

Tracing a live streaming request (`POST /v1/chat/completions` with `model: "ferrum-local"`, `stream: true`, `max_tokens: 48`, `temperature: 0.0`):

1. `chat_completions_handler` checks optional auth and rate limit, parses `ChatCompletionRequest`, validates every field against `ServerConfig`, and creates a per-request bounded `mpsc::channel::<WorkerStreamEvent>(32)` plus `cancel_flag: Arc<AtomicBool>`.
2. The handler submits `WorkerJob` via non-blocking `worker.try_submit(job)` into the bounded queue (`max_queue_depth`).
3. `SseCompletionStream` begins polling immediately:
   - Frame 1 (`SsePhase::EmitRole`): `data: {"id":"chatcmpl-ferrum-2","object":"chat.completion.chunk","created":...,"model":"ferrum-local","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}\n\n`
   - Frames 2..N (`SsePhase::Streaming`): each `WorkerStreamEvent::Delta` becomes `data: {...,"choices":[{"index":0,"delta":{"content":"A"},"finish_reason":null}]}\n\n`
   - Terminal finish frame: `WorkerStreamEvent::Finished { finish_reason: "stop", .. }` transitions to `SsePhase::EmitDone` and emits `data: {...,"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n`
   - Final sentinel (`SsePhase::EmitDone`): `data: [DONE]\n\n`, marks `ActiveRequestGuard` completed, and transitions to `SsePhase::Done`.

## Architecture and data flow

```mermaid
flowchart LR
  Client["OpenAI Python SDK / curl / ferrum bench"] --> Axum["Axum Router (router.rs)<br/>Tokio Async Worker Pool"]
  Axum --> Health["GET /health, /ready, /v1/models, /metrics<br/>(Never waits on inference worker)"]
  Axum --> Chat["POST /v1/chat/completions<br/>Auth -> RateLimit -> Strict DTO Validation"]
  Chat -->|"try_send (bounded queue)"| Queue["tokio::sync::mpsc<WorkerJob><br/>cap = max_queue_depth"]
  Queue --> Worker["Dedicated OS Thread: ferrum-inference-worker<br/>Owns Box<CpuQwen2Engine> / Box<CudaQwen2Engine>"]
  Worker -->|"blocking_send (bounded stream)"| Events["tokio::sync::mpsc<WorkerStreamEvent><br/>cap = stream_channel_capacity"]
  Events --> Resp["handle_non_streaming (JSON)<br/>or SseCompletionStream (SSE)"]
  Resp --> Client
```

### Data-flow trace
1. `InferenceWorker::spawn_qwen2` (`crates/ferrum-server/src/worker.rs:369`) spawns OS thread `"ferrum-inference-worker"` (`line 402`), loads the Qwen2 checkpoint inside that thread so any CUDA context stays pinned to one OS thread, sends readiness over a `tokio::sync::oneshot` channel, and awaits initialization asynchronously (`init_rx.await` at `line 432`).
2. `build_router` (`crates/ferrum-server/src/router.rs:82`) mounts `/health`, `/ready`, `/v1/models`, `/metrics`, and `/v1/chat/completions` on shared `Arc<AppState>` (`line 41`) with `DefaultBodyLimit::max(config.max_request_bytes)`.
3. `/health`, `/ready`, `/v1/models`, and `/metrics` read only lock-free atomics and immutable config metadata, returning immediately even while the GPU is busy decoding.
4. `POST /v1/chat/completions` (`line 212`) validates the JSON body (`ChatCompletionRequest::validate` at `crates/ferrum-server/src/protocol.rs:198`), logs metadata only (never prompt content when `log_prompts == false`), submits the job, and returns either a single `ChatCompletionResponse` (`handle_non_streaming` at `line 400`) or an `Sse<SseCompletionStream>` (`line 511`).

## Implementation steps and code walkthrough

`crates/ferrum-server` compiles with `#![forbid(unsafe_code)]` in both CPU and CUDA builds.

### 1. Strict OpenAI-compatible subset DTOs (`crates/ferrum-server/src/protocol.rs`)
- `ChatCompletionRequest` (`line 106`): uses `#[serde(deny_unknown_fields)]` so typos or undocumented fields fail immediately with HTTP `400`. Known-but-unsupported OpenAI parameters (`tools`, `tool_choice`, `response_format`, `logprobs`, `top_logprobs`, `logit_bias`, `stop`, `presence_penalty`, `frequency_penalty`, `stream_options`, `user`) are explicitly modeled as `Option<serde_json::Value>` so `validate` (`line 198`) emits targeted messages like `unsupported parameter 'tools': not part of FERRUM's documented OpenAI-compatible subset`.
- `ValidatedChatRequest` (`line 168`): holds validated `Vec<ChatMessage>`, `SamplingParams`, `stream: bool`, and `model: String`. Enforces `n == 1`, non-empty `messages`, supported roles (`system`, `user`, `assistant`), `max_messages`, `max_prompt_chars`, `1 <= max_tokens <= max_tokens_limit`, finite `temperature >= 0`, `0 < top_p <= 1`, and model name match (`404` on unknown model).
- Response types (`ChatUsage` line `341`, `ChatCompletionResponse` line `363`, `ChatCompletionChunk` line `402`, `ApiErrorResponse` line `66`): use owned `String` fields so both server serialization and client `DeserializeOwned` work cleanly.

### 2. Dedicated OS worker thread (`crates/ferrum-server/src/worker.rs`)
- `WorkerExecutor` trait (`line 119`): abstracts `Qwen2WorkerExecutor` (`line 139`, owning `Box<CpuQwen2Engine>` or `Box<CudaQwen2Engine>`) and deterministic test executors (`SlowTestExecutor`). Boxing both variants keeps enum stack size uniform (`8` bytes pointer) and satisfies Clippy's `large_enum_variant` lint.
- `Qwen2WorkerExecutor::execute` (`line 197`): tokenizes the ChatML prompt, clamps `max_new_tokens` to remaining `max_seq_len` capacity, calls `generate_tokens_streaming`, sends incremental UTF-8 deltas over the bounded per-request channel using `blocking_send`, records prefill/decode microseconds into `ServerMetrics`, and emits `WorkerStreamEvent::Finished` with `"stop"` or `"length"`.
- `InferenceWorker` (`line 349`): wraps `Option<mpsc::Sender<WorkerJob>>` and `Option<JoinHandle<()>>`. Its `Drop` impl (`line 479`) drops `tx`, causing `rx.blocking_recv()` on the worker thread to return `None`, and joins the OS thread cleanly on server shutdown.

```rust
// crates/ferrum-server/src/worker.rs:416-434 (dedicated thread loop + async startup)
while let Some(job) = rx.blocking_recv() {
    metrics_worker.queued_requests.fetch_sub(1, Ordering::Relaxed);
    let was_cancelled = executor.execute(job, &metrics_worker);
    if was_cancelled {
        metrics_worker.requests_cancelled.fetch_add(1, Ordering::Relaxed);
    }
}
ready_worker.store(false, Ordering::Release);
```

### 3. Prometheus metrics (`crates/ferrum-server/src/metrics.rs`)
- `ServerMetrics` (`line 38`): uses `AtomicU64` counters and gauges (`requests_total`, `requests_succeeded`, `requests_cancelled`, `requests_timed_out`, `requests_rejected_overload`, `requests_rejected_rate_limit`, `requests_rejected_auth`, `requests_rejected_invalid`, `requests_failed`, `active_requests`, `queued_requests`, `prompt_tokens_total`, `completion_tokens_total`, `prefill_micros_total`, `decode_micros_total`).
- `render_prometheus` (`line 92`): formats valid Prometheus exposition text with `# HELP` and `# TYPE` lines without any external metrics registry bloat.

### 4. Axum router & custom `Stream` state machine (`crates/ferrum-server/src/router.rs`)
- `health_handler` (`line 128`), `ready_handler` (`line 135`), `models_handler` (`line 150`), `metrics_handler` (`line 168`).
- `SseCompletionStream` (`line 511`) implements `futures_util::Stream` (`line 561`) directly over `SsePhase::{EmitRole, Streaming, EmitDone, Done}` (`line 504`), avoiding extra boxed stream allocations while combining per-token events, `tokio::time::Sleep` deadlines, and RAII `ActiveRequestGuard` cleanup in one small state machine.
- `serve_until` (`line 96`): binds `TcpListener`, invokes `on_bound(local_addr)` (supporting ephemeral port `:0` in tests), and runs `axum::serve(...).with_graceful_shutdown(shutdown_signal)`.

## Why this design? Alternatives and trade-offs

| Decision | Chosen approach | Alternative considered | Trade-off |
| :--- | :--- | :--- | :--- |
| Inference thread model | One dedicated `std::thread` owning the engine & CUDA stream | `tokio::task::spawn_blocking` per request | Pins the CUDA primary context and model weights to one OS thread with zero cross-thread contention; serializes requests in P04, preparing cleanly for P06 continuous batching. |
| Strict schema validation | `#[serde(deny_unknown_fields)]` + explicit unsupported-field rejection (`400`) | Ignoring unknown JSON keys | Prevents silent API mismatches for callers using `tools` or `response_format`; requires updating `protocol.rs` whenever new subset fields are added intentionally. |
| Prompt privacy | `log_prompts = false` by default; logs only `request_id`, `model`, `stream`, `message_count`, `max_tokens` | Logging full prompt text | Protects sensitive local prompts by default per `AGENTS.md`. |
| Custom `SseCompletionStream` | Direct `impl Stream` state machine (`4` enum states) | `async_stream` proc-macro or `tokio_stream` wrapper | Zero extra dependencies, explicit `Pin` lifecycle, and guaranteed `ActiveRequestGuard::drop` ordering on client disconnect. |

## Safety, complexity and memory costs

- **Unsafe code**: `0` `unsafe` blocks (`#![forbid(unsafe_code)]`).
- **Per-request HTTP memory**: `O(max_request_bytes)` input buffer (capped by Axum `DefaultBodyLimit`, default `1 MiB`) + bounded stream channel of `32` `WorkerStreamEvent` slots.
- **Telemetry overhead**: $O(1)$ lock-free `Relaxed` atomic increments per request/token; `GET /metrics` allocates one `~1 KiB` Prometheus text string.
- **Serving serialization in P04**: With one serial worker thread, concurrency `1` achieves `TTFT p50 = 10.9 ms` and `131.7 out/s`, while concurrency `2` queues the second request behind the first (`TTFT p50 = 285.5 ms`). This measured baseline directly motivates P05 Paged KV Cache and P06 Continuous Batching.

## Commands and actual test results

```powershell
# Unit & loopback HTTP/SSE integration tests (CPU + CUDA)
cargo test -p ferrum-server
cargo test -p ferrum-server --features cuda
```

Actual output:
- `ferrum-server` unit tests: **4 passed, 0 failed** (`default_config_is_loopback_and_valid`, `refuses_non_loopback_bind_without_auth_and_rate_limit`, `validates_supported_subset_and_rejects_unsupported_fields`, `token_bucket_enforces_burst_limit_and_reports_retry_after`).
- `ferrum-server` `tests/server_integration.rs`: **3 passed, 0 failed** (`real_synthetic_qwen2_endpoints_streaming_and_strict_validation`, `client_disconnect_mid_sse_cancels_worker_and_releases_resources`, `enforces_api_key_rate_limit_timeout_and_bounded_queue_overload`).

Live RTX 5070 endpoints verified against `ferrum.exe serve --model models/qwen2.5-0.5b-instruct --backend cuda --dtype bf16 --port 18081`:
```text
GET /health     -> {"status":"ok","version":"0.1.0"}
GET /ready      -> {"status":"ready","model":"qwen2.5-0.5b-instruct","backend":"cuda:0-bf16"}
GET /v1/models  -> {"object":"list","data":[{"id":"qwen2.5-0.5b-instruct",...},{"id":"ferrum-local",...}]}
POST /v1/chat/completions (non-stream) -> finish_reason=stop usage=(26p/9c) text='2 + 2 equals 4.'
POST /v1/chat/completions (stream=True) -> chunks=30 finish_reason=stop + data: [DONE]
POST /v1/chat/completions (with tools) -> HTTP 400: unsupported parameter `tools`: not part of FERRUM's documented OpenAI-compatible subset
```

## Failures and debugging notes

1. **Tokio panic: `Cannot block the current thread from within a runtime` (`worker.rs:432`)**:
   - *Symptom*: `InferenceWorker::spawn_with_factory` initially called `init_rx.blocking_recv()` while invoked inside `#[tokio::test]` and `async fn execute_serve`, causing Tokio to panic immediately.
   - *Fix*: Made `spawn_qwen2` and `spawn_with_factory` `async fn` and awaited `init_rx.await`, while keeping `rx.blocking_recv()` and `event_tx.blocking_send()` strictly inside the dedicated `std::thread` (`ferrum-inference-worker`).
2. **`DeserializeOwned` failure on `&'static str` response DTOs (`protocol.rs`)**:
   - *Symptom*: Using `&'static str` for `object` / `role` in `ChatCompletionResponse` prevented `reqwest::Response::json::<ChatCompletionResponse>()` from compiling because `DeserializeOwned` requires `for<'de> Deserialize<'de>`.
   - *Fix*: Changed response DTO string fields to owned `String`.
3. **Clippy `large_enum_variant` (`worker.rs`) and `never_loop` (`router.rs`)**:
   - *Symptom*: Under `--features cuda`, `RealEngine::Cuda(CudaQwen2Engine)` was `1,480` bytes vs `320` bytes for `Cpu`; `SseCompletionStream::poll_next` had a redundant `loop {}` around a returning `match`.
   - *Fix*: Boxed both `RealEngine` variants (`Box<CpuQwen2Engine>`, `Box<CudaQwen2Engine>`) and removed the redundant `loop {}`.
4. **Unused `tokio-stream` dependency**:
   - *Symptom*: Implementing `Stream` directly on `SseCompletionStream` made `tokio-stream` unused.
   - *Fix*: Removed `tokio-stream` from workspace `Cargo.toml` and `crates/ferrum-server/Cargo.toml`.

## Interview questions and answers

1. Why must GPU/CPU model inference run on a dedicated OS thread rather than directly inside an `async fn` Axum handler?
2. What is the operational difference between `GET /health` and `GET /ready` in an inference server?
3. Why does `ChatCompletionRequest` use `#[serde(deny_unknown_fields)]` AND explicitly reject `tools` and `response_format` with HTTP `400`?
4. Why did `init_rx.blocking_recv()` panic inside `#[tokio::test]`, whereas `rx.blocking_recv()` works safely inside `"ferrum-inference-worker"`?
5. What sequence of SSE frames does the official OpenAI Python SDK expect at the end of a streaming completion?

### Answers

1. Tokio worker threads are cooperative and small in number (typically one per CPU core). Blocking one with synchronous inference stalls all other async tasks scheduled on that worker, freezing `/health`, `/metrics`, TCP accepts, and SSE flushes. A dedicated OS thread also keeps CUDA context ownership on one thread.
2. `/health` (liveness) verifies that the HTTP process event loop is alive and responsive. `/ready` (readiness) verifies that model weights are loaded and the inference worker is accepting traffic (`200` when ready, `503` while loading or draining), telling load balancers whether to route inference requests to this instance.
3. Ignoring unsupported parameters silently tricks clients into believing tool calls, JSON mode, or `n=4` took effect when they did not. Failing closed with HTTP `400` makes FERRUM's documented subset explicit and catches integration mistakes immediately.
4. Tokio forbids calling `blocking_recv()` from a thread currently executing a Tokio runtime context (like `#[tokio::test]`) because it can deadlock the executor. Inside a plain OS thread created with `std::thread::Builder::new().spawn(...)`, there is no Tokio runtime context, so `blocking_recv()` and `blocking_send()` are explicitly supported.
5. Token deltas arrive as `data: <ChatCompletionChunk JSON>\n\n` with `finish_reason: null`, followed by a terminal chunk containing `delta: {}` and `finish_reason: "stop"` (or `"length"`), followed by the literal sentinel frame `data: [DONE]\n\n`.

## Hands-on exercise

1. Start the server locally: `.\target\release\ferrum.exe serve --model models/qwen2.5-0.5b-instruct --backend cuda --dtype bf16 --port 18081`.
2. In a second terminal, call `curl.exe -s http://127.0.0.1:18081/v1/chat/completions -H "Content-Type: application/json" -d "{\"model\":\"ferrum-local\",\"messages\":[{\"role\":\"user\",\"content\":\"Say hi\"}],\"tools\":[]}"` and observe the exact HTTP `400` JSON error body.
3. Then send a valid streaming request with `"stream":true` and `"max_tokens":12` using `curl.exe -N` and verify that the final two lines are a `finish_reason` chunk and `data: [DONE]`.

## Sources and next step
- Axum `Sse` documentation: https://docs.rs/axum/latest/axum/response/sse/index.html
- Documented FERRUM API subset: [docs/API.md](../API.md)
- Next step: [P04-T03](P04-T03-backpressure-cancellation-auth-rate-limits-and-clients.md).
