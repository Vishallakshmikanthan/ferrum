# FERRUM Threat Model and Security Architecture

This threat model defines FERRUM's assets, trust boundaries, adversary assumptions, concrete implemented mitigations (linked directly to audited code), and residual risks.

## 1. System Scope & Protected Assets
- **Host Integrity**: Prevent arbitrary code execution (RCE) when fetching or loading external LLM checkpoints or handling untrusted HTTP requests.
- **Tenant Confidentiality**: Prevent Tenant B from reading, inferring, or reusing Tenant A's cached prompt KV states (`X-Ferrum-Tenant` / Automatic Prefix Caching) or reading private prompts from server logs.
- **Availability & Memory Safety**: Prevent malformed JSON/headers, giant payloads, integer overflows, or client disconnects from panicking the runtime, exhausting host RAM/VRAM, or leaking GPU KV cache blocks.
- **Network Exposure**: Prevent accidental LAN/WAN exposure of a local GPU inference server without authentication and rate limiting.

## 2. Trust Boundaries

```mermaid
flowchart LR
  subgraph Untrusted["Untrusted Inputs"]
    HUB["External Model Weights / Hub"]
    NET["HTTP/SSE Clients & Headers"]
  end

  subgraph Boundary["Fail-Closed Validation Layer"]
    FETCH["Pinned 40-char SHA + Atomic .part + SHA-256"]
    SAFE["Safetensors Parser + Strict Qwen2 Schema"]
    HTTP["Loopback Default + Bearer Auth (Const-Time)<br/>+ Token-Bucket RL + deny_unknown_fields + X-Ferrum-Tenant"]
  end

  subgraph Trusted["Safe Rust Core (#![forbid(unsafe_code)])"]
    KV["PagedKvManager (5-axis PrefixNamespace + Exact Collision Check)"]
    SCHED["ContinuousScheduler (Bounded Queue / Token / KV Budgets)"]
  end

  subgraph FFI["Narrow Checked FFI Boundary (ferrum-cuda)"]
    CUDA["Checked Overflow/Bounds + Pool Byte Cap + Event-Safe Reclaim + CUBIN"]
  end

  HUB --> FETCH --> SAFE --> Trusted
  NET --> HTTP --> Trusted
  Trusted --> FFI
```

## 3. STRIDE Threat Analysis & Concrete Mitigations

| Threat (STRIDE) | Attack Vector | Concrete FERRUM Mitigation | Verification Evidence |
| :--- | :--- | :--- | :--- |
| **Tampering / RCE** (Untrusted Model Code) | Malicious `.bin`/`.pt` Python `pickle` checkpoint or unpinned Hub branch swap | **Zero Python/pickle execution**: loads **Safetensors only** (`crates/ferrum-model/src/weights.rs`), validates every tensor name, shape, and dtype against `config.json`. `ferrum model fetch` requires a pinned 40-char Git SHA by default, writes atomically via `.part` temp files, and verifies SHA-256. | `ferrum-model` tests + P11-T02 Safetensors & `config.json` parser fuzz tests (`crates/ferrum-model/tests/parser_fuzz.rs`, zero panics). |
| **Spoofing / Elevation** (Unauthorized Remote Access) | Exposing `ferrum serve --host 0.0.0.0` to LAN/WAN without auth or quota | **Loopback-only default** (`127.0.0.1:8080`). `ServerConfig::validate()` fails closed on any non-loopback host unless **both** `--api-key` and `--rate-limit-rpm` are set. Bearer keys checked with constant-time XOR comparison (`constant_time_eq` in `crates/ferrum-server/src/router.rs`). | `refuses_non_loopback_bind_without_auth_and_rate_limit`, `enforces_api_key_rate_limit_timeout_and_bounded_queue_overload`. |
| **Information Disclosure** (Cross-Tenant KV Reuse) | Tenant B sends a guessed system prompt to reuse Tenant A's cached KV blocks (timing side-channel or data leak) or triggers a 64-bit prefix hash collision | Every prefix block is scoped by `PrefixNamespace { model_revision, adapter_id, dtype, tokenizer_config_hash, tenant_id }` (`crates/ferrum-kv/src/prefix_cache.rs`). Buckets store explicit collision chains and verify **byte-for-byte exact equality** on every lookup (`hash_collisions_rejected` metric). `X-Ferrum-Tenant` rejects blank, `> 128` byte, non-ASCII, or control-character headers with `400`. | `matches_exact_prefix_blocks_leaves_trailing_token_and_isolates_all_namespace_axes`, `rejects_forced_hash_collision_via_exact_equality_check`, `paged_prefix_cache_enforces_cross_tenant_isolation_and_exposes_metrics`. |
| **Information Disclosure** (Prompt Logging) | Sensitive user prompts persisted into stdout/log aggregators | `ServerConfig::log_prompts` defaults to `false`; logs record request ID, model, message count, token counts, and latencies only (`crates/ferrum-server/src/router.rs`). | Audited in `chat_completions_handler`. |
| **Denial of Service** (Parser Crash / Resource Exhaustion / Slowloris / Disconnect Leak) | Malformed JSON, unknown OpenAI fields, huge prompts, queue flooding, or opening/dropping SSE sockets to leak GPU KV blocks | `#[serde(deny_unknown_fields)]` + strict bounds (`max_messages`, `max_prompt_chars`, `max_tokens_limit`, finite `temperature`/`top_p`); bounded worker channel (`503` on full queue); token-bucket rate limiter (`429` + `Retry-After`); hard request timeout (`504`); RAII `ActiveRequestGuard` flips `AtomicBool` cancel flag on drop and releases paged KV blocks via GPU completion fences. | `client_disconnect_mid_sse_cancels_worker_and_releases_resources`, P11-T02 `protocol_fuzz.rs`, and `stress_scheduler.rs` (`0` leaks). |
| **Memory Corruption** (Host/GPU FFI Safety) | Out-of-bounds GPU writes, integer overflow in shape/stride byte sizes, or use-after-free of in-flight async GPU buffers | `#![forbid(unsafe_code)]` enforced on **8 of 9 stable crates** and `experiments/distributed`. `ferrum-cuda` enforces `deny(undocumented_unsafe_blocks)` and `deny(multiple_unsafe_ops_per_block)`, checked arithmetic before FFI, hard pool byte cap, `cuEventQuery` event-safe reclamation, and `pool_id` guard on CUDA Graph replay. | `compute-sanitizer --tool memcheck --leak-check full` & `--tool racecheck`: **`0 bytes leaked`, `0 errors`, `0 hazards`** across P02–P09 kernels. |
| **Cross-Worker Tampering** (P10 Research) | Corrupting or spoofing KV transfer bytes over TCP between prefill and decode workers | `experiments/distributed` enforces loopback-only binding by default (`UnsafeBindAddress`), versioned 2-step `FKVT`/`FAKV` framing (`MAX_HEADER_BYTES = 64 KiB`, `MAX_PAYLOAD_BYTES = 512 MiB`), strict `ModelIdentity` match, SHA-256 payload digest, and `CHUNK_TAG_CANCEL` cleanup. | `experiments/distributed/tests/p10_t01_transfer.rs` (`4/4` pass, `0` leaks). |

## 4. Residual Risks and Explicit Non-Goals
- **No built-in TLS termination**: If deployed beyond `127.0.0.1`, place FERRUM behind a TLS-terminating reverse proxy (Nginx, Caddy, Envoy) so Bearer API keys and prompts are never transmitted in cleartext.
- **Single static Bearer API key**: FERRUM does not implement multi-user OAuth/JWT or per-tenant API key binding; when running multi-tenant behind a gateway, the gateway must overwrite and authenticate `X-Ferrum-Tenant`.
- **Hardware microarchitectural side channels**: Sharing a single physical GPU across untrusted tenants cannot prevent low-level GPU timing/cache side channels outside KV prefix isolation; use dedicated GPUs/nodes for high-assurance isolation.
- **Experimental workspaces**: `experiments/cuda-rust/` pulls alpha NVIDIA crates (`cutile-rs` / `cuda-oxide`) and is excluded from the stable runtime for security and stability isolation.
