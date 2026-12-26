# P04-T03: Bounded Channels, Timeouts, Disconnect Cancellation, Auth, Rate Limits, and Clients (P04 Gate)
Status: verified

## What problem does this solve?

An HTTP inference server without admission limits, deadlines, cancellation, and network-exposure guards fails unsafely under real traffic:

1. **Unbounded queues**: When requests arrive faster than the GPU finishes them, unbounded queues grow in host RAM until OOM and spike wait times to minutes.
2. **Zombie GPU compute after disconnect or timeout**: If a client closes its socket mid-stream or hits a request timeout, continuing to decode 256 tokens wastes GPU cycles and holds KV cache memory on a dead request.
3. **Accidental LAN/WAN exposure**: Binding `0.0.0.0` without authentication or quotas exposes a local GPU to arbitrary callers.
4. **Unverified client compatibility**: Claiming "OpenAI-compatible" means nothing until the real official Python `openai` SDK, `curl`, and a reproducible concurrency benchmark pass against the live server.

In P04-T03, we hardened `ferrum-server` with bounded worker/stream channels (`503` overload rejection), per-request deadlines (`504` on non-stream; clean termination on SSE), RAII disconnect cancellation propagating immediately to `StreamControl::Cancel`, constant-time Bearer API key auth (`401`), a thread-safe token-bucket rate limiter (`429` + `Retry-After`), fail-closed non-loopback bind checks, the official Python `openai 3.76.1` client (`python/client/ferrum_client.py`), `docs/API.md`, and a one-command smoke test (`scripts/smoke_test.ps1`). Docker GPU container builds are explicitly documented as **BLOCKED** and omitted because no Docker daemon or GPU container runtime is running on this host.

## Prerequisites and glossary

Read [P04-T01](P04-T01-developer-cli-and-offline-model-management.md), [P04-T02](P04-T02-axum-http-sse-openai-subset-api.md), and [GLOSSARY.md](GLOSSARY.md) first.

| Term | Acronym | Plain definition |
| :--- | :--- | :--- |
| Backpressure | — | Bounded channel capacity forcing upstream callers to slow down or receive `503 Service Unavailable` rather than buffering unbounded memory. |
| Cancel-on-Drop Guard | — | RAII struct (`ActiveRequestGuard`) attached to both non-stream futures and SSE streams whose `Drop` flips an `AtomicBool` cancel flag and decrements `active_requests` the instant a client disconnects. |
| Constant-Time Comparison | — | Byte-wise XOR loop (`constant_time_eq`) comparing API keys without short-circuiting on the first differing byte. |
| Loopback Interface | `127.0.0.1` / `::1` | Host-only network interface reachable strictly from the local machine, preventing accidental remote exposure. |
| Token-Bucket Rate Limiter | — | Admission control algorithm refilling permits at `rpm / 60` tokens per second up to burst capacity and returning HTTP `429` with `Retry-After` when empty. |

## Worked example (small numbers)

Tracing **mid-stream disconnect cancellation** (verified directly in `client_disconnect_mid_sse_cancels_worker_and_releases_resources`):

1. Server runs with `max_new_tokens = 256` and `stream_channel_capacity = 4`.
2. Client opens `POST /v1/chat/completions` (`stream: true`). `ActiveRequestGuard::enter` increments `ferrum_active_requests`: `0 -> 1`.
3. Worker emits chunk 0 (`"tok0"`), chunk 1 (`"tok1"`), and client reads the first SSE bytes, then drops its TCP connection abruptly.
4. Hyper/Axum detects the closed socket and drops `SseCompletionStream`, which drops `ActiveRequestGuard` with `completed_normally == false`:
   - `cancel_flag.store(true, Ordering::Release)`
   - `metrics.active_requests.fetch_sub(1, Ordering::Relaxed)` (`1 -> 0`)
   - `mpsc::Receiver<WorkerStreamEvent>` drops, closing the per-request stream channel.
5. On the very next token step, the worker's `on_token` callback observes `cancel_flag.load(Ordering::Acquire) == true || event_tx.is_closed()`, returns `StreamControl::Cancel`, breaks out of the decode loop without running the remaining `~250` steps, drops the KV cache via RAII, and increments `ferrum_requests_outcome_total{outcome="cancelled"}` (`0 -> 1`).

## Architecture and data flow

```mermaid
flowchart TD
  Start["Startup: ServerConfig::validate()"] --> Host{"is_loopback_host(host)?"}
  Host -->|"No, missing api_key OR rate_limit_rpm"| Refuse["Fail Closed at Startup (Typed Error)"]
  Host -->|"Yes, or BOTH auth + quota set"| Listen["Bind TcpListener"]
  Listen --> Req["POST /v1/chat/completions"]
  Req --> Auth{"api_key configured?"}
  Auth -->|"Mismatch"| E401["401 Unauthorized"]
  Auth -->|"OK"| RL{"RateLimiter permit?"}
  RL -->|"Empty"| E429["429 Too Many Requests + Retry-After"]
  RL -->|"OK"| Val["Strict OpenAI Subset Validation"]
  Val -->|"Invalid / Unknown model"| E400["400 / 404 JSON Error"]
  Val -->|"Valid"| TryQ["worker.try_submit(job)<br/>Bounded mpsc(max_queue_depth)"]
  TryQ -->|"QueueFull"| E503["503 Service Unavailable"]
  TryQ -->|"Queued"| Guard["Enter ActiveRequestGuard<br/>active_requests += 1"]
  Guard --> Exec["Worker runs generate_tokens_streaming<br/>Checks cancel_flag & event_tx.is_closed()"]
  Exec -->|"Client drops socket"| Drop["Drop ActiveRequestGuard -> cancel_flag = true<br/>active_requests -= 1 -> StreamControl::Cancel"]
  Exec -->|"Deadline expires"| E504["504 Gateway Timeout (non-stream)<br/>or Stream Abort + cancel_flag = true"]
  Exec -->|"EOS or MaxTokens"| Done["Single Terminal Outcome + Metrics Updated"]
```

### Data-flow trace (Admission Control & Cancellation)
1. **Startup fail-closed check**: `ServerConfig::validate` (`crates/ferrum-server/src/config.rs:75`) verifies `is_loopback_host(&self.host)` (`line 181`). If non-loopback (such as `0.0.0.0`), startup fails immediately unless BOTH `api_key` and `rate_limit_rpm` are configured (`lines 130-138`).
2. **Auth & rate limit**: `chat_completions_handler` (`crates/ferrum-server/src/router.rs:212`) checks `verify_bearer_auth` (`line 644`, using `constant_time_eq` at `line 657`) and `RateLimiter::check_and_consume` (`crates/ferrum-server/src/rate_limit.rs:35`), returning `401` or `429` + `Retry-After` before touching the worker queue.
3. **Bounded queue overload**: `InferenceWorker::try_submit` (`crates/ferrum-server/src/worker.rs:464`) uses non-blocking `tx.try_send(job)`. If full, it returns compact 1-byte `Err(SubmitError::QueueFull)` (`line 341`), and the router immediately returns HTTP `503 Service Unavailable`.
4. **Timeout & disconnect**: `handle_non_streaming` (`crates/ferrum-server/src/router.rs:400`) wraps `rx.recv()` inside `tokio::time::timeout_at(deadline, ...)`, setting `cancel_flag = true` and returning `504 Gateway Timeout` on expiry. `SseCompletionStream` (`line 511`) polls `Pin<Box<Sleep>>` alongside `rx.poll_recv(cx)` and relies on `ActiveRequestGuard::drop` (`line 203`) so either timeout or abrupt socket disconnect halts the worker cleanly.

## Implementation steps and code walkthrough

### 1. Loopback-by-default & fail-closed policy (`crates/ferrum-server/src/config.rs`)
- `ServerConfig::default` (`line 52`): binds `127.0.0.1:8080`, `max_queue_depth = 16`, `stream_channel_capacity = 32`, `request_timeout_secs = 120`, `max_request_bytes = 1 MiB`, `log_prompts = false`.
- `is_loopback_host` (`line 181`): accepts only `"localhost"`, `127.x.x.x`, or `::1`.

```rust
// crates/ferrum-server/src/config.rs:130-138
if !is_loopback_host(&self.host)
    && (self.api_key.is_none() || self.rate_limit_rpm.is_none())
{
    return Err(FerrumError::invalid_input(format!(
        "refusing to bind non-loopback host {:?} without BOTH --api-key and --rate-limit-rpm (use 127.0.0.1 for local-only access)",
        self.host
    )));
}
```

### 2. Token-bucket rate limiter (`crates/ferrum-server/src/rate_limit.rs`)
- `RateLimiter::new(rpm)` (`line 22`): initializes `capacity = rpm as f64` and `refill_per_sec = capacity / 60.0` guarded by a short-lived `std::sync::Mutex<BucketState>`.
- `check_and_consume` (`line 35`): refills tokens using monotonic `Instant::now()`, consumes `1.0` token if available, or returns `Err(retry_after_secs)` (`((1.0 - tokens) / refill_per_sec).ceil().max(1)`).

### 3. RAII disconnect cancellation (`crates/ferrum-server/src/router.rs:182-210`)
```rust
// crates/ferrum-server/src/router.rs:182-210
struct ActiveRequestGuard {
    metrics: Arc<ServerMetrics>,
    cancel_flag: Arc<AtomicBool>,
    completed_normally: bool,
}

impl Drop for ActiveRequestGuard {
    fn drop(&mut self) {
        if !self.completed_normally {
            self.cancel_flag.store(true, Ordering::Release);
        }
        self.metrics.active_requests.fetch_sub(1, Ordering::Relaxed);
    }
}
```
Moving `ActiveRequestGuard` directly into both `handle_non_streaming` and `SseCompletionStream` makes cancellation panic-safe and drop-safe: even if Hyper aborts a streaming body mid-flight when the client disconnects, Rust guarantees `Drop` runs before the response future finishes unwinding.

### 4. Official Python OpenAI SDK client, API docs, and one-command smoke test
- `python/client/ferrum_client.py`: connects the real `openai` Python SDK (`openai 3.76.1`, `OpenAI(base_url=..., api_key=...)`) to `ferrum serve`. `--smoke-test` (`run_smoke_test` at `line 28`) verifies `/health`, `/ready`, `/v1/models`, non-streaming completion, `stream=True` SSE completion with terminal `finish_reason`, HTTP `400` rejection of unsupported `tools`, and `/metrics` confirming `ferrum_active_requests == 0`.
- `docs/API.md`: documents every supported endpoint, request field, rejection code, security default, `curl.exe` example, and Python `openai` SDK snippet.
- `scripts/smoke_test.ps1`: one-command Windows script that builds `ferrum.exe`, runs `model inspect`, starts `ferrum serve` on a local loopback port, waits for `/ready`, executes `python/client/ferrum_client.py --smoke-test` + `ferrum bench`, checks `/metrics`, and stops the server in a `finally` block.

## Why this design? Alternatives and trade-offs

| Decision | Chosen approach | Alternative considered | Trade-off |
| :--- | :--- | :--- | :--- |
| Cancellation mechanism | Cooperative `AtomicBool` (`Release`/`Acquire`) + `event_tx.is_closed()` + RAII `ActiveRequestGuard` | Thread kill / unsafe interrupt | Guarantees CUDA streams, buffers, and KV caches drop cleanly via RAII without leaking VRAM or corrupting the primary CUDA context. Latency to stop is at most one decode step (`~7–9 ms` in BF16). |
| Queue backpressure | Non-blocking `try_send` returning `503` immediately | Async `send().await` waiting for queue space | Keeps memory strictly bounded and gives clients fast overload signals instead of silently holding open sockets until timeout. |
| Error size optimization | Compact 1-byte `SubmitError::{QueueFull, WorkerClosed}` | Returning `mpsc::error::TrySendError<WorkerJob>` (`136 B`) | Eliminates stack bloat on hot request paths and satisfies Clippy `result_large_err`. |
| Docker GPU container build | Omitted and explicitly marked **BLOCKED** (local Docker daemon offline) | Committing an untested `Dockerfile` | Strictly honors `IMPLEMENTATION.md` ("Add Docker build only if GPU runtime is verified") and `AGENTS.md` ("No fake implementations"). |

## Safety, complexity and memory costs

- **Unsafe code**: `0` `unsafe` blocks across `ferrum-server` and `ferrum-cli`.
- **Memory bounds**:
  - Pending queued jobs bounded by `max_queue_depth` (default `16`).
  - Per-request buffered token deltas bounded by `stream_channel_capacity` (default `32`).
  - Request JSON size bounded by `max_request_bytes` (default `1 MiB`).
- **Rate limiter complexity**: $O(1)$ time and $O(1)$ memory per request (`32` bytes mutex-protected `BucketState`).
- **Concurrency scaling (measured baseline)**: On P04's single serial worker thread, concurrency `1` hits `131.7 out/s` (`TTFT p50 = 10.9 ms`), whereas concurrency `2` adds one request of FIFO wait (`TTFT p50 = 285.5 ms`, `115.9 out/s`). That gap quantifies the exact cost of serial execution before P06 continuous batching.

## Commands and actual test results

Environment: Windows 11 Build 26300 (`x86_64`), `rustc 1.101.0`, RTX 5070 Laptop GPU (`sm_120`, 7.93 GiB VRAM), Driver `616.56` (CUDA API `13.4`), Toolkit `13.5.79`, Python `3.13.14` (`openai 3.76.1`).

### 1. Workspace test suites (CPU & CUDA)
```powershell
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy --workspace --all-targets --features ferrum-cli/cuda -- -D warnings
cargo test --workspace
cargo test --workspace --features ferrum-cli/cuda
```
Actual result:
- CPU build: **0 warnings**, **66 passed, 0 failed** across all 6 crates (`ferrum-core`, `ferrum-tensor`, `ferrum-cuda`, `ferrum-model`, `ferrum-engine`, `ferrum-server`, `ferrum-cli`).
- CUDA build (`--features ferrum-cli/cuda`, propagating to `ferrum-cuda`, `ferrum-engine`, `ferrum-server`): **0 warnings**, **71 passed, 0 failed**, including all GPU kernels, GPU Qwen2 parity, and loopback server tests (`client_disconnect_mid_sse_cancels_worker_and_releases_resources`, `enforces_api_key_rate_limit_timeout_and_bounded_queue_overload`).

### 2. Live RTX 5070 end-to-end serving, official Python `openai` SDK, and `ferrum bench`
```powershell
# Started release ferrum.exe serve on http://127.0.0.1:18081 (cuda:0-bf16, Qwen2.5-0.5B-Instruct)
& "C:\Users\Lenovo\AppData\Local\Programs\Python\Python313\python.exe" python/client/ferrum_client.py --url http://127.0.0.1:18081 --smoke-test
.\target\release\ferrum.exe bench --url http://127.0.0.1:18081 --model ferrum-local --concurrency 1,2 --requests-per-level 4 --max-tokens 32 --output benchmarks/results/p04_bench_sanity.json
```
Actual output:
```text
=== FERRUM OpenAI-Compatible Client Smoke Test (http://127.0.0.1:18081) ===
[PASS] GET /health -> {"status":"ok","version":"0.1.0"}
[PASS] GET /ready  -> {"status":"ready","model":"qwen2.5-0.5b-instruct","backend":"cuda:0-bf16"}
[PASS] GET /v1/models -> ['qwen2.5-0.5b-instruct', 'ferrum-local']
[PASS] POST /v1/chat/completions (non-stream) finish_reason=stop usage=(26p/9c) text='2 + 2 equals 4.'
[PASS] POST /v1/chat/completions (stream=True) chunks=30 finish_reason=stop text='A CUDA warp is a small, independent unit within a CUDA kernel, responsible for processing a single thread of data in parallel across multiple threads.'
[PASS] Unsupported `tools` rejected with HTTP 400: Error code: 400 - unsupported parameter `tools`: not part of FERRUM's documented OpenAI-compatible subset
[PASS] GET /metrics verified Prometheus format and ferrum_active_requests == 0
=== ALL OPENAI-COMPATIBLE CLIENT SMOKE CHECKS PASSED ===

=== FERRUM HTTP/SSE Benchmark Summary ===
Target: http://127.0.0.1:18081 | Model: ferrum-local | Stream: true | max_tokens: 32

Conc | OK/Total | Err%  | TTFT p50 | TTFT p95 | TPOT p50 | E2E p50  | E2E p95  | Out/s
-----+----------+-------+----------+----------+----------+----------+----------+--------
   1 |   4/4    |   0.0 |   10.9ms |   13.7ms |   7.93ms |  254.0ms |  278.2ms |  131.7
   2 |   4/4    |   0.0 |  285.5ms |  286.8ms |   8.59ms |  550.8ms |  553.5ms |  115.9
Raw JSON results written to: benchmarks/results/p04_bench_sanity.json
```

Post-traffic `GET /metrics` confirmed clean resource release: `ferrum_requests_total 11`, `succeeded 10`, `invalid 1`, `ferrum_active_requests 0`, `ferrum_queued_requests 0`, `ferrum_prompt_tokens_total 387`, `ferrum_completion_tokens_total 294`.

### 3. Docker GPU runtime check
- Status: **BLOCKED** (Docker CLI `29.6.1` present, but `npipe:////./pipe/dockerDesktopLinuxEngine` is offline and no GPU container runtime is running). Per `IMPLEMENTATION.md` P04-T03, no unverified `Dockerfile` was added.

## Failures and debugging notes

1. **Clippy `result_large_err` on `try_submit` (`worker.rs`)**:
   - *Symptom*: Returning `Result<(), mpsc::error::TrySendError<WorkerJob>>` produced a `136`-byte error variant (`WorkerJob` inside `TrySendError`).
   - *Fix*: Mapped `TrySendError` to 1-byte `SubmitError::{QueueFull, WorkerClosed}` (`crates/ferrum-server/src/worker.rs:341`).
2. **Clippy `collapsible_if` in `config.rs`**:
   - *Symptom*: Nested `if !is_loopback_host(&self.host) { if ... { ... } }` triggered Clippy's `collapsible_if` lint under `-D warnings`.
   - *Fix*: Collapsed into a single `&&` condition (`crates/ferrum-server/src/config.rs:130`).

## Interview questions and answers

1. How does FERRUM detect that a streaming HTTP client disconnected mid-response and stop GPU decode promptly without unsafe thread killing?
2. Why does `InferenceWorker::try_submit` use `try_send` (`503`) instead of `send().await` when the worker queue is full?
3. Why does `ServerConfig::validate` refuse to start when binding `0.0.0.0` if `--api-key` is set but `--rate-limit-rpm` is omitted?
4. In the live RTX 5070 benchmark (`benchmarks/results/p04_bench_sanity.json`), why did `TTFT p50` jump from `10.9 ms` at concurrency `1` to `285.5 ms` at concurrency `2`, while `TPOT p50` stayed near `8 ms`?
5. Why was Docker GPU packaging marked **BLOCKED** and omitted instead of committing a best-guess `Dockerfile`?

### Answers

1. When the TCP socket closes, Axum drops `SseCompletionStream`, which runs `ActiveRequestGuard::drop`. That `Drop` stores `true` into the shared `AtomicBool` `cancel_flag` (`Release`), decrements `active_requests`, and drops the stream `Receiver`. At the next token step (`~8 ms`), the worker's `generate_tokens_streaming` callback checks `cancel_flag` (`Acquire`) and `event_tx.is_closed()`, returns `StreamControl::Cancel`, exits cleanly, and drops its KV cache via RAII.
2. `send().await` would park unbounded numbers of HTTP handler futures in memory waiting for queue space, letting slow GPU decode exhaust RAM and hide overload until timeouts fire. `try_send` applies immediate bounded backpressure by returning `503 Service Unavailable`.
3. `AGENTS.md` and `IMPLEMENTATION.md` require BOTH authentication AND quotas/rate-limits for non-loopback network exposure. An API key alone prevents unauthorized callers, while a rate limit prevents a single authorized caller or leaked key from saturating the GPU indefinitely.
4. P04 uses one dedicated serial worker thread (no continuous batching yet). At concurrency `2`, Request B sits in the FIFO worker queue for the entire duration of Request A (`~254 ms` E2E) before Request B's prefill starts, adding `~275 ms` to `TTFT`. Once Request B starts decoding, it has the full GPU to itself, so `TPOT` remains `~8.6 ms/tok`. Phase P06 continuous batching directly attacks this head-of-line queueing delay.
5. `IMPLEMENTATION.md` specifies "Add Docker build only if GPU runtime is verified" and `AGENTS.md` forbids unverified or fabricated claims. Because the local Docker daemon is offline, omitting the `Dockerfile` and marking GPU container verification `BLOCKED` keeps every checked-in artifact honestly verified.

## Hands-on exercise

1. Run the one-command smoke test script: `powershell -ExecutionPolicy Bypass -File scripts/smoke_test.ps1 -Backend cuda -Dtype bf16`.
2. Start `ferrum serve` with `--api-key dev-secret --rate-limit-rpm 3 --port 18082`.
3. Send 1 request without an `Authorization` header (verify HTTP `401`), then send 4 rapid requests with `-H "Authorization: Bearer dev-secret"` and observe the 4th returning HTTP `429` with a `Retry-After` header.
4. Try starting `ferrum serve --host 0.0.0.0 --model models/qwen2.5-0.5b-instruct` without auth/rate-limit and confirm it refuses to start before binding any port.

## Sources and next step
- OpenAI Python SDK (`openai` package): https://github.com/openai/openai-python
- Documented FERRUM API subset: [docs/API.md](../API.md)
- Raw P04 benchmark evidence: [benchmarks/results/p04_bench_sanity.json](../../benchmarks/results/p04_bench_sanity.json)
- Next phase (after owner P04 gate review): **P05 — Paged KV Cache and Prefix Reuse**.
