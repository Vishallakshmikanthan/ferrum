# FERRUM HTTP/SSE API Specification (Documented OpenAI-Compatible Subset)

FERRUM exposes a **strict, documented subset** of the OpenAI Chat Completions API. It does **not** claim full OpenAI feature equivalence: unsupported parameters are rejected explicitly with HTTP `400 Bad Request` rather than ignored silently.

## Security & Operational Defaults
- **Loopback default**: `ferrum serve` binds `127.0.0.1:8080` by default (local-only, no LAN/WAN exposure).
- **Fail-closed remote access**: Binding any non-loopback address (for example, `0.0.0.0`) is refused at startup unless **both** `--api-key <SECRET>` and `--rate-limit-rpm <N>` are explicitly configured.
- **No prompt logging by default**: Logs record request IDs, model names, message counts, token counts, and latencies — never raw user prompts.
- **Iteration-level continuous batching & chunked prefill (P06)**: `ferrum serve` schedules concurrent HTTP/SSE requests at iteration granularity (`--max-active`, default `8`; `--max-batch-tokens`, default `256`; `--prefill-chunk-size`, default `64`) with tenant round-robin fairness, starvation aging boosts, and zero-padding ragged GPU batching.
- **Tenant-scoped prefix caching (P05)**: `ferrum serve` executes over a pre-allocated paged KV block pool (`--block-size`, default `16`; `--kv-blocks`, auto-sized or explicit) with Automatic Prefix Caching keyed by `(model_revision, adapter_id, dtype, tokenizer_config_hash, block_size, exact_token_prefix, tenant_id)`. Pass `X-Ferrum-Tenant: <tenant-id>` to isolate tenants; cached KV blocks from tenant `A` can never be matched or revived by tenant `B`.
- **Bounded backpressure**: Incoming requests enter a bounded worker queue (`--max-queue`, default `16`); full queues return HTTP `503 Service Unavailable`. Per-request SSE channels are bounded (`32`).
- **Cancellation & timeouts**: Client disconnects drop the SSE stream and immediately cancel GPU decode on the next token via cooperative `AtomicBool` cancellation, releasing paged KV cache blocks via hardware completion fences and resetting `ferrum_active_requests` to `0`. Hard deadlines (`--timeout-secs`, default `60`) cancel work and return HTTP `504 Gateway Timeout` on non-stream requests.

## Endpoints

| Method & Path | Auth | Description |
| :--- | :---: | :--- |
| `GET /health` | No | Process liveness probe (`200 OK`, `{"status":"ok","version":"0.1.0"}`). |
| `GET /ready` | No | Worker readiness probe (`200 OK` when model is loaded and worker ready; `503` otherwise). |
| `GET /v1/models` | No | Lists primary served model ID and configured aliases (default includes `"ferrum-local"`). |
| `GET /metrics` | No | Prometheus text exposition metrics (`ferrum_requests_total`, outcomes, active/queued gauges, token counts, prefill/decode seconds, paged KV block pool gauges, and prefix cache hit/miss/eviction counters). |
| `POST /v1/chat/completions` | Optional Bearer | Non-streaming JSON (`stream: false`) or SSE (`stream: true`, `text/event-stream` ending with `finish_reason` + `data: [DONE]`). Supports optional `X-Ferrum-Tenant` header (`1..=128` printable ASCII, default `"default"`) for strict cross-tenant prefix cache isolation. |

## `POST /v1/chat/completions` Compatibility Matrix

| Field | Status | Behavior / Bounds |
| :--- | :---: | :--- |
| `model` | **Supported** | Must match loaded model ID or alias (`"ferrum-local"`); otherwise `404 Not Found`. |
| `messages` | **Supported** | Non-empty array of `{role, content}` with roles `"system"`, `"user"`, `"assistant"`; bounded by `max_messages` (`64`) and `max_prompt_chars` (`32,768`). |
| `max_tokens` / `max_completion_tokens` | **Supported** | Integer in `1..=max_tokens_limit` (default limit `256`, default value `64`). Cannot specify both simultaneously. |
| `temperature` | **Supported** | Finite float in `[0.0, 2.0]`; `0.0` selects deterministic greedy argmax. |
| `top_p` | **Supported** | Finite float in `(0.0, 1.0]` (default `1.0`). |
| `top_k` | **Supported (extension)** | Non-negative integer (`0` disables top-k). |
| `seed` | **Supported** | `u64` seed for deterministic `Xoshiro256++` sampling. |
| `stream` | **Supported** | `false` (default) or `true` (SSE `chat.completion.chunk` + `finish_reason` + `[DONE]`). |
| `n` | **Subset (`1` only)** | `n=1` accepted; `n != 1` rejected with `400 Bad Request`. |
| `user` | **Accepted metadata** | Optional string; never logged with prompt content. |
| `X-Ferrum-Tenant` (HTTP header) | **Supported (extension)** | Optional `1..=128` printable ASCII tenant identifier (defaults to `"default"`). Blank or control-character headers return `400 Bad Request`. |
| `tools`, `tool_choice`, `functions`, `function_call`, `response_format`, `logprobs`, `top_logprobs`, `logit_bias`, `stop`, `stream_options`, non-zero `presence_penalty` / `frequency_penalty`, unknown fields | **Rejected (`400`)** | Explicitly rejected with a clear `invalid_request_error` message explaining the unsupported parameter. |

## `curl` Examples

```bash
# 1. Liveness, readiness, models, and Prometheus metrics
curl -s http://127.0.0.1:8080/health
curl -s http://127.0.0.1:8080/ready
curl -s http://127.0.0.1:8080/v1/models
curl -s http://127.0.0.1:8080/metrics

# 2. Non-streaming chat completion
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "ferrum-local",
    "messages": [{"role": "user", "content": "What is 2 + 2?"}],
    "max_tokens": 24,
    "temperature": 0.0
  }'

# 3. Streaming SSE chat completion
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "ferrum-local",
    "messages": [{"role": "user", "content": "Explain what a CUDA warp is in one sentence."}],
    "max_tokens": 48,
    "temperature": 0.0,
    "stream": true
  }'

# 4. Tenant-scoped prefix caching (Alice reuses Alice's system prompt; Bob is isolated)
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-Ferrum-Tenant: alice" \
  -d '{
    "model": "ferrum-local",
    "messages": [
      {"role": "system", "content": "You are a concise GPU systems assistant."},
      {"role": "user", "content": "What is a CUDA warp?"}
    ],
    "max_tokens": 32,
    "temperature": 0.0
  }'
```

## Prometheus Metrics (`GET /metrics`)
In addition to P04 request, queue, token, and timing metrics, Phases P05–P06 export live paged KV pool, prefix cache, and continuous-batching scheduler telemetry:
- **KV pool gauges**: `ferrum_kv_blocks_total`, `ferrum_kv_blocks_allocated`, `ferrum_kv_blocks_free`, `ferrum_kv_blocks_cached_evictable`, `ferrum_kv_blocks_pending_reclaim`
- **Prefix cache counters**: `ferrum_prefix_cache_lookups_total`, `ferrum_prefix_cache_block_hits_total`, `ferrum_prefix_cache_block_misses_total`, `ferrum_prefix_cache_tokens_reused_total`, `ferrum_prefix_cache_evictions_total`
- **Continuous scheduler gauges & counters**: `ferrum_scheduler_active_sequences`, `ferrum_scheduler_queued_sequences`, `ferrum_scheduler_iterations_total`, `ferrum_scheduler_prefill_chunks_total`, `ferrum_scheduler_batched_decode_tokens_total`, `ferrum_scheduler_starvation_boosts_total`, `ferrum_scheduler_memory_deferrals_total`, `ferrum_scheduler_queue_delay_seconds_total`

## Python `openai` SDK Example

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
response = client.chat.completions.create(
    model="ferrum-local",
    messages=[{"role": "user", "content": "Explain GPU shared memory briefly."}],
    max_tokens=64,
    temperature=0.0,
    stream=True,
    extra_headers={"X-Ferrum-Tenant": "alice"},
)
for chunk in response:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
print()
```
