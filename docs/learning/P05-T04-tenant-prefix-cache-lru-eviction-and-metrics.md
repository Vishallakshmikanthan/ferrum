# P05-T04: Tenant-Scoped Prefix Cache, Exact Token Matching, LRU Eviction, Metrics, and Offload Cost Analysis
Status: verified

## What problem does this solve?

Real LLM workloads repeatedly send long identical prefixes: system instructions, developer guidelines, RAG context blocks, and multi-turn conversation histories. Without prefix reuse, every request recomputes the exact same prefill Keys and Values from scratch and stores redundant physical copies in GPU VRAM.

Naive prefix caching creates five severe security, correctness, and performance hazards:

1. **Cross-tenant data leakage and timing side channels**: Reusing cached KV blocks across distinct tenants violates tenant isolation (`IMPLEMENTATION.md` Section 4).
2. **Silent model / adapter / dtype / tokenizer corruption**: Reusing blocks cached under a different model revision, LoRA adapter, precision (`BF16` vs `F16`), or tokenizer/config silently produces wrong logits.
3. **Hash-collision corruption**: Keying a prefix cache purely by a 64-bit hash without verifying exact token-by-token equality risks serving mismatched KV tensors on hash collision.
4. **Evicting active or GPU-in-flight blocks**: Evicting a block while `ref_count >= 1` or before its GPU completion event finishes corrupts live requests.
5. **Unmeasured CPU offload complexity**: Offloading evicted KV blocks to pinned host RAM should only be built after measuring actual PCIe transfer latency against GPU prefill recompute time on target hardware.

This matters to AI infrastructure because safe, tenant-scoped Automatic Prefix Caching (APC) cuts Time To First Token (TTFT) directly on repeated prefixes while multiplying effective VRAM concurrency — and empirically benchmarking pinned DMA vs GPU recompute keeps our architecture grounded in measured hardware reality.

## Prerequisites and glossary

Read [P05-T01](P05-T01-kv-memory-math-and-fragmentation.md), [P05-T02](P05-T02-block-allocator-tables-cow-and-event-reclaim.md), [P05-T03](P05-T03-paged-attention-kernel-and-engine-integration.md), and [GLOSSARY.md](GLOSSARY.md) first.

| Term | Acronym | Plain definition |
| :--- | :--- | :--- |
| Automatic Prefix Caching | APC | Transparently indexing sealed full KV blocks by their exact token prefix and namespace so matching subsequent requests skip prefill for those blocks. |
| Hash Collision Verification | — | Storing explicit collision chains (`HashMap<u64, Vec<CachedEntry>>`) and checking exact equality of `PrefixNamespace`, `block_size`, and every token ID before accepting a cache hit. |
| Least Recently Used Eviction | LRU | Evicting the oldest unreferenced (`ref_count == 0`, `CachedEvictable`) cached block first when the free list is empty, after confirming its GPU completion fence. |
| Prefix Hit Rate | — | Fraction of reusable prompt prefix blocks (`block_hit_rate`) or prompt tokens (`token_hit_rate`) satisfied from cache without prefill compute. |
| Prefix Namespace | — | Security and compatibility scope `(model_revision, adapter_id, dtype, tokenizer_config_hash, tenant_id)` required to match exactly on every cache hit. |
| Tenant Isolation | — | Invariant that blocks cached by tenant `A` can never be matched or revived by tenant `B`, even on byte-identical prompts. |

## Worked example (small numbers)

Consider `block_size = 16`, a `186`-token prompt from `tenant = "alice"` (`160` shared system prompt tokens + `26` question tokens, matching our live `Qwen2.5-0.5B-Instruct` benchmark):

1. **Request 1 (`tenant = "alice"`, `186` prompt tokens)**:
   - Max reusable full prefix blocks = `(186 - 1) / 16 = 11` (always leaving `>= 1` trailing token so suffix prefill computes final-token logits!).
   - Cold cache -> `0` hits, `11` misses. Allocates `12` physical blocks (`11` full + `1` partial tail with `10` tokens).
   - Runs full `186`-token prefill (`start_pos = 0`, `~24.4 ms` on RTX 5070 BF16).
   - Calls `insert_full_prefix_blocks` -> seals and indexes all `11` full blocks under `(alice, rev, base, bf16, cfg_hash, tokens[0..16k])`.
   - On completion, partial block `11` frees (`PendingReclaim`/`Free` guarded by `CudaEventFence`); sealed blocks `0..11` transition to `CachedEvictable` in the `BTreeMap` LRU queue.
2. **Request 2 (`tenant = "alice"`, same `160`-token system prompt + new `26`-token question)**:
   - Lookup matches `10` full blocks (`160` tokens = `86.0%` of prompt!) via SHA-256 bucket + exact token equality check.
   - Revives those `10` blocks `CachedEvictable -> Allocated { ref_count: 1, sealed: true }` and removes them from LRU.
   - Runs suffix prefill on **only `26` tokens** starting at `start_pos = 160` (`~17.1 ms`, **`1.42x` faster prefill** and **`1.41x` faster TTFT** with **100% identical greedy tokens**!).
3. **Request 3 (`tenant = "bob"`, identical `186`-token prompt)**:
   - Lookup key carries `tenant_id = "bob" != "alice"`.
   - Returns **`0` hits** — strict cross-tenant isolation!
4. **LRU eviction under VRAM pressure**:
   - When `free_blocks < needed`, `ensure_free_blocks` calls `evict_one_lru`: Pass 1 scans oldest `lru_by_tick` entries for an unreferenced block whose GPU fence is already complete (non-blocking); Pass 2 waits on the oldest fence only if `wait_if_fence_pending == true`. Active blocks (`ref_count >= 1`) are never in `lru_by_tick` and can never be evicted.

## Architecture and data flow

```mermaid
flowchart TD
  HTTP["HTTP POST /v1/chat/completions<br/>Header: X-Ferrum-Tenant (default 'default')"]
  NS["PrefixNamespace<br/>(model_rev, adapter, dtype, tok_cfg_hash, tenant_id)"]
  Mgr["PagedKvManager (ferrum-kv)<br/>#![forbid(unsafe_code)]"]
  Buckets["HashMap&lt;u64, Vec&lt;CachedEntry&gt;&gt;<br/>SHA-256 bucket + exact token verification"]
  LRU["BTreeMap&lt;u64, BlockHandle&gt;<br/>O(log N) LRU queue of ref_count==0 blocks"]
  Alloc["BlockAllocator<br/>Free / Allocated / PendingReclaim / CachedEvictable"]
  Gen["generate_tokens_paged_streaming (ferrum-engine)<br/>deferred CoW fence + guaranteed release on cancel/error"]
  Prom["ServerMetrics -> GET /metrics<br/>ferrum_kv_blocks_* & ferrum_prefix_cache_*"]

  HTTP --> NS --> Mgr
  Mgr --> Buckets
  Mgr --> LRU
  Mgr --> Alloc
  Mgr --> Gen
  Mgr --> Prom
```

## Implementation steps and code walkthrough

### 1. Tenant-scoped Prefix Cache & LRU Manager ([`crates/ferrum-kv/src/prefix_cache.rs`](../../crates/ferrum-kv/src/prefix_cache.rs), `1,101` lines)
- **`PrefixNamespace` (`prefix_cache.rs:28-108`)**: Enforces non-empty `model_revision`, `adapter_id`, `tokenizer_config_hash`, `tenant_id`, and float KV `dtype`. `fingerprint_bytes()` computes a deterministic length-prefixed SHA-256 hex digest of local `config.json` + `tokenizer.json`.
- **`PrefixBlockKey` (`prefix_cache.rs:113-166`)**: Requires `token_prefix.len() > 0 && token_prefix.len() % block_size == 0`. `hash_u64()` computes a length-prefixed SHA-256 digest over all namespace fields, `block_size`, and every `u32` token ID, taking the first 8 bytes as the bucket key.
- **`PagedKvManager` (`prefix_cache.rs:234-654`)**:
  - `match_and_acquire_prefix()` (`prefix_cache.rs:299`): Caps reusable blocks at `(prompt_tokens.len() - 1) / block_size` so `>= 1` suffix token always produces logits. Probes `buckets[hash_u64]`, checks exact `entry.key == *key` (incrementing `hash_collisions_rejected` on any mismatch!), calls `allocator.acquire_cached_block(handle)`, and removes revived blocks from LRU.
  - `prepare_append_deferred_cow()` + `release_handle()` (`prefix_cache.rs:375-400`): Polls pending fences, evicts oldest LRU victims via `ensure_free_blocks`, and keeps any CoW source block pinned (`ref_count >= 1`) until the caller executes GPU `paged_kv_copy_block` and records its completion fence.
  - `insert_full_prefix_blocks()` (`prefix_cache.rs:404`): Seals every full logical block in `table` and indexes newly completed blocks without duplicating existing identical keys.
  - `evict_one_lru()` (`prefix_cache.rs:491`): Two-pass fence-safe eviction (non-blocking ready-fence victim first; optional blocking wait on oldest victim second), cleaning `lru_by_tick`, `tick_by_handle`, `handle_to_bucket`, and `buckets` atomically.
  - `assert_invariants()` (`prefix_cache.rs:522`): Verifies allocator conservation, `lru_by_tick.len() == cached_evictable_blocks`, and 100% residency + bucket consistency for every indexed handle.

### 2. Leak-free Paged Streaming Generation ([`crates/ferrum-engine/src/generate.rs:293-575`](../../crates/ferrum-engine/src/generate.rs))
`generate_tokens_paged_streaming` executes over `trait PagedBackendRunner` (`CpuQwen2Engine` and `CudaQwen2Engine`):
1. Calls `manager.match_and_acquire_prefix(namespace, prompt_tokens)` -> gets `matched` prefix blocks and `suffix = &prompt_tokens[matched_tokens..]`.
2. Runs suffix prefill via `prepare_append_deferred_cow` -> optional CoW copy + fenced CoW source release -> `forward_paged(suffix, start_pos, &table, pool)` -> `insert_full_prefix_blocks`.
3. Runs single-token decode loop checking cooperative `StreamControl::Cancel` after every token.
4. **Guaranteed cleanup** (`generate.rs:567-575`): Regardless of EOS, `MaxTokens`, cancellation, or error, records a hardware completion fence (`CudaEventFence` on CUDA) and calls `manager.release_sequence(&mut table, fence)` so zero blocks can ever leak!

### 3. Server & CLI Integration ([`crates/ferrum-server`](../../crates/ferrum-server), [`crates/ferrum-cli`](../../crates/ferrum-cli))
- `ServerConfig` (`config.rs:31-35`) & `ferrum serve` (`main.rs:146-152`, `serve_cmd.rs:51-53`): Added `--block-size` (default `16`) and `--kv-blocks` (auto-sized to `max(4 * ceil(max_seq / block_size), 128)` when omitted).
- `router.rs:334-349, 681-693`: Parses optional `X-Ferrum-Tenant` header (`1..=128` printable ASCII, defaults to `"default"`, rejects blank/control characters with HTTP `400`).
- `worker.rs:138-365`: `Qwen2WorkerExecutor` owns `PagedKvManager`, `CpuPagedKvPool` / `GpuPagedKvPool`, and `base_namespace`, scopes each request via `base_namespace.with_tenant(&job.tenant_id)`, polls reclamation, and updates `ServerMetrics::observe_kv_state(...)`.
- `metrics.rs:35-254`: Publishes 10 new Prometheus gauges/counters (`ferrum_kv_blocks_{total,allocated,free,cached_evictable,pending_reclaim}` and `ferrum_prefix_cache_{lookups,block_hits,block_misses,tokens_reused,evictions}_total`).

## Why this design? Alternatives and trade-offs

- **Explicit collision chains (`HashMap<u64, Vec<CachedEntry>>`) vs bare hash keys**: Guarantees zero false prefix hits even under crafted 64-bit collisions (proven by `rejects_forced_hash_collision_via_exact_equality_check`), at trivial host RAM cost (`~4 B * prefix_len` per cached block vs `192 KiB` VRAM per block).
- **`BTreeMap<u64, BlockHandle>` LRU vs intrusive doubly-linked list**: Zero `unsafe` code, $O(\log N)$ insert/remove/evict over `N <= 4096` blocks (`< 200 ns` in host RAM), and easy invariant verification.
- **Empirical CPU Offload Cost Analysis (`IMPLEMENTATION.md` P05-T04)**:
  We measured real pinned host RAM (`PinnedHostBuffer<u16>`) PCIe DMA transfer times vs real `Qwen2.5-0.5B-Instruct` (`BF16`) GPU prefill recompute times on RTX 5070 (`30` CUDA-event DMA iterations, `10` GPU prefill runs, [`benchmarks/results/p05_paged_kv_bench.json`](../../benchmarks/results/p05_paged_kv_bench.json)):

  | Blocks (`B=16`) | Tokens | KV Size | Pinned D2H (ms / GB/s) | Pinned H2D (ms / GB/s) | GPU Prefill Recompute (ms) | H2D vs Recompute | Round-Trip vs Recompute |
  | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | `1` | `16` | `192 KiB` | `0.031 ms` (`6.4 GB/s`) | `0.018 ms` (`11.1 GB/s`) | `13.49 ms` | **`763x`** faster | **`278x`** faster |
  | `4` | `64` | `768 KiB` | `0.054 ms` (`14.5 GB/s`) | `0.038 ms` (`20.5 GB/s`) | `12.47 ms` | **`325x`** faster | **`134x`** faster |
  | `8` | `128` | `1.50 MiB` | `0.069 ms` (`22.9 GB/s`) | `0.062 ms` (`25.4 GB/s`) | `17.15 ms` | **`277x`** faster | **`131x`** faster |
  | `16` | `256` | `3.00 MiB` | `0.118 ms` (`26.8 GB/s`) | `0.125 ms` (`25.2 GB/s`) | `31.02 ms` | **`249x`** faster | **`128x`** faster |
  | `32` | `512` | `6.00 MiB` | `0.238 ms` (`26.5 GB/s`) | `0.238 ms` (`26.4 GB/s`) | `77.53 ms` | **`326x`** faster | **`163x`** faster |

  **Measured Engineering Decision (recorded in ADR 0006)**:
  Coalesced pinned PCIe DMA reaches **`26.5 GB/s`** — reloading `512` tokens (`6.0 MiB`) takes just `0.238 ms` vs `77.53 ms` GPU recompute (`326x` faster!). However, we **deliberately defer implementing a host-RAM KV tier until after P06** for two concrete reasons:
  1. Our per-layer pool stores `48` separate layer tensors (`24` K + `24` V, `4 KiB` each per block): offloading 1 block without a coalesced staging/gather kernel requires `48` tiny `4 KiB` DMA calls rather than one `192 KiB` burst, adding launch overhead.
  2. On an `8 GiB` RTX 5070 running `Qwen2.5-0.5B-Instruct` (`0.94 GiB` weights), `2 GiB` of GPU VRAM alone fits `10,922` blocks (`174,752` cached tokens), so VRAM prefix eviction only dominates once P06 continuous batching or larger models (`1.5B–7B`) saturate GPU memory.

## Safety, complexity and memory costs

- **Security & isolation**: Cross-tenant isolation is enforced by struct equality on `PrefixNamespace.tenant_id` plus `model_revision`, `adapter_id`, `dtype`, and `tokenizer_config_hash`. Verified by unit tests, a `1,500`-step 4-tenant randomized shadow-oracle property test, live `ferrum-server` HTTP tests, and live RTX 5070 `Qwen2.5-0.5B-Instruct` benchmarks (`other_tenant_prefix_hits == 0`).
- **Complexity**:
  - Prefix lookup per full block: **$O(B \cdot \text{block\_idx})$** hashing + exact comparison (typically `< 5 us` for a 200-token prompt in host RAM vs `~7,000 us` saved on GPU prefill!).
  - LRU push/remove/evict: **$O(\log N_{\text{cached}})$**.
- **Common bugs prevented**:
  1. Caching the final token of an exact-block-multiple prompt (`len % B == 0`), leaving `0` tokens for suffix prefill and producing no logits -> prevented by `prompt_tokens.len().saturating_sub(1) / block_size`.
  2. Evicting an active block (`ref_count >= 1`) -> prevented because only `CachedEvictable` (`ref_count == 0`) blocks ever enter `lru_by_tick`.
  3. Evicting a cached block whose GPU fence is still pending -> prevented by checking `fence.is_complete()` inside `evict_cached_block`.

## Commands and actual test results

Environment: Windows 11 Build 26300, RTX 5070 Laptop GPU (`sm_120`), `Qwen/Qwen2.5-0.5B-Instruct` (`rev 7ae55760...`, `BF16`).

```powershell
# 1. Unit + forced collision + LRU fence + 1,500-step 4-tenant property tests
cargo test -p ferrum-kv --locked -- prefix_cache::tests
# 2. HTTP server cross-tenant isolation & Prometheus /metrics integration test
cargo test -p ferrum-server --locked -- paged_prefix_cache
# 3. Real Qwen2.5-0.5B-Instruct (BF16) RTX 5070 cold vs warm prefix reuse & offload benchmark
cargo run --release --locked -p ferrum-engine --features cuda --example p05_bench -- --model models/qwen2.5-0.5b-instruct --warmup 10 --iters 30 --output benchmarks/results/p05_paged_kv_bench.json
```

Actual results (recorded 2026-12-26):
- `ferrum-kv::prefix_cache::tests`: **`5 passed; 0 failed`** (`matches_exact_prefix_blocks_leaves_trailing_token_and_isolates_all_namespace_axes`, `rejects_forced_hash_collision_via_exact_equality_check`, `lru_evicts_oldest_unreferenced_blocks_never_evicts_pinned_and_respects_gpu_fences`, `deferred_cow_release_pins_source_block_until_copy_fence_completes`, `property_test_multitenant_prefix_cache_lru_cow_fences_and_zero_leaks`).
- `ferrum-server::paged_prefix_cache_enforces_cross_tenant_isolation_and_exposes_metrics`: **`ok`**.
- **Real RTX 5070 `Qwen2.5-0.5B-Instruct` (`BF16`, `B = 16`, `256` blocks = `48.0 MiB` pool, `186`-token prompt, `160` tokens / `10` blocks reused = `86.0%`, `10` steady-state runs each)**:
  - Cold Prefill: `mean = 24.37 ms` (`p50 = 24.43 ms`) -> Warm Prefill: `mean = 17.11 ms` (`p50 = 16.94 ms`) -> **`1.42x` prefill speedup**.
  - Cold TTFT: `mean = 24.76 ms` (`p50 = 24.81 ms`) -> Warm TTFT: `mean = 17.50 ms` (`p50 = 17.31 ms`) -> **`1.41x` TTFT speedup**.
  - Exact greedy token parity vs contiguous (`32` tokens): Cold **`true`**, Warm **`true`**, Bob **`true`**.
  - Cross-tenant reuse (`tenant-bob`): **`0` hits**.
  - Zero leaks (`allocated_blocks == 0`, `assert_invariants()`): **`true`**.

## Failures and debugging notes

- **Why `86%` prompt reuse gave `1.42x` TTFT speedup (not `7x`) on a `186`-token prompt**: Even a `16`-token prefill on `Qwen2.5-0.5B-Instruct` (`BF16`) reads all `942 MiB` of Transformer weights across `24` layers, creating a `~13 ms` memory-bandwidth floor (`12.5–13.5 ms` for `16–64` tokens vs `77.5 ms` for `512` tokens in our Section 4 sweep). Therefore, prefix caching shines most dramatically on longer shared prefixes (`>= 512` tokens, where compute dominates weight reads and skipping `480` tokens cuts prefill by `~4.5x`).

## Interview questions and answers

### Questions
1. Why must `PrefixNamespace` include `model_revision`, `adapter_id`, `dtype`, `tokenizer_config_hash`, and `tenant_id` — not just token IDs?
2. Why does `match_and_acquire_prefix` compute `max_reusable_blocks = (prompt_tokens.len() - 1) / block_size` instead of `prompt_tokens.len() / block_size`?
3. Explain how `PagedKvManager` guarantees zero false prefix hits even if two distinct prompts produce the exact same 64-bit hash.
4. Why does `evict_one_lru` run two passes (non-blocking ready-fence check first, optional blocking wait second)?
5. Our benchmark measured `0.238 ms` pinned H2D reload vs `77.53 ms` GPU prefill recompute for `512` tokens (`326x` faster), yet we still deferred building a CPU KV offload tier. Explain both the hardware gain and the systems trade-off.

### Answers
1. Any change in model weights, LoRA adapter, quantization/dtype, or tokenizer/config changes the numerical K/V vectors for identical token IDs; omitting `tenant_id` would leak cached tenant states across users and create cross-tenant timing side channels.
2. Autoregressive generation needs the final prompt token's next-token logits to sample token `0`. If all prompt blocks were marked cached (`suffix.len() == 0`), the engine would not execute a forward pass to produce those logits. Leaving at least `1` trailing token (`1..=B` tokens) guarantees suffix prefill always emits exact final-token logits.
3. Each hash bucket stores a `Vec<CachedEntry>` containing the full `PrefixBlockKey` (`PrefixNamespace`, `block_size`, `Arc<[u32]>` full token prefix). On lookup, `lookup_exact_in_bucket` verifies `entry.key == *key` element-by-element and increments `hash_collisions_rejected` whenever a hash match fails exact equality.
4. If the oldest LRU block (`A`) is still being read by an in-flight GPU kernel while the second-oldest block (`B`) is already idle, evicting `B` immediately avoids stalling the CPU/GPU pipeline on `A`'s fence. Only when *every* evictable block has a pending fence does Pass 2 synchronize on the oldest victim.
5. Coalesced pinned PCIe DMA sustains `~26.5 GB/s`, making host reload `>100x` faster than recomputing long prefills. However, scattering/gathering `48` tiny `4 KiB` layer slices per block adds launch overhead unless packed, and `Qwen2.5-0.5B` already fits `>170,000` cached tokens in `2 GiB` of RTX 5070 VRAM — making P06 continuous batching higher leverage before adding a second-tier host KV store.

## Hands-on exercise

1. Start the P05 server on RTX 5070 (`.\target\release\ferrum.exe serve --model models/qwen2.5-0.5b-instruct --backend cuda --dtype bf16 --block-size 16 --kv-blocks 256 --port 8080`).
2. Send two `curl` requests with `-H "X-Ferrum-Tenant: alice"` sharing a 3-sentence system prompt and different user questions, then send the exact second request with `-H "X-Ferrum-Tenant: bob"`.
3. Inspect `curl -s http://127.0.0.1:8080/metrics | Select-String "ferrum_kv_|ferrum_prefix_"` after each request and confirm: (a) Alice's second request increments `ferrum_prefix_cache_block_hits_total` and `ferrum_prefix_cache_tokens_reused_total`, (b) Bob's request leaves `block_hits_total` unchanged, and (c) `ferrum_kv_blocks_allocated` returns to `0`.

## Sources and next step

- vLLM PagedAttention & Automatic Prefix Caching: https://arxiv.org/abs/2309.06180
- SGLang RadixAttention: https://github.com/sgl-project/sglang
- `IMPLEMENTATION.md` Sections 4, 5 (P05-T04), and 7
- Next step: Phase P05 Gate Review -> owner explains P05 in their own words before starting **P06 — Continuous batching and scheduling**.
