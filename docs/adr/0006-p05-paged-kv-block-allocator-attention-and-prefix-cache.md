# ADR 0006: Safe Paged KV Control Plane, Custom Paged GQA Attention Kernels, Tenant-Scoped Prefix Caching, and Deferred CPU Offload

- **Status**: Accepted (Phase P05, verified 2026-12-26)
- **Date**: 2026-12-26
- **Deciders**: FERRUM engineering & learning contract (`AGENTS.md`, `IMPLEMENTATION.md`)

## Context

In Phases P03–P04, every request allocated a contiguous per-request KV cache sized to `max_seq_len`. On `Qwen/Qwen2.5-0.5B-Instruct` (`BF16`, `12 KiB/token`), reserving `max_seq_len = 2048` consumes `24.0 MiB` per active sequence regardless of actual token length — yielding `6.9%–19.0%` utilization on realistic variable-length prompts, exposing external fragmentation under mixed sizes, capping a `512 MiB` KV VRAM budget to `21` sequences, and preventing cross-request prefix reuse.

Phase P05 introduces virtual-memory-style paged KV management, custom CUDA paged attention kernels, and tenant-scoped Automatic Prefix Caching (APC). Four architectural decisions needed resolution:

1. How to guarantee zero leaks, zero ABA/double-free bugs, and async GPU memory safety without spreading `unsafe` Rust outside `ferrum-cuda`.
2. How to lay out physical KV blocks in GPU VRAM and integrate paged attention into `CpuQwen2Engine` and `CudaQwen2Engine`.
3. How to enforce strict tenant isolation and zero hash-collision corruption in the prefix cache while supporting bounded-memory LRU eviction.
4. Whether to implement optional pinned host-RAM KV offloading now or defer it based on measured RTX 5070 PCIe transfer vs GPU recompute data.

## Decision

1. **Dedicated `#![forbid(unsafe_code)]` control-plane crate (`crates/ferrum-kv`) with generational handles, deferred CoW release, and trait-injected completion fences**:
   - Pair every physical slot with a monotonic `BlockGeneration(u64)` inside `BlockHandle { block_id, generation }` so stale handles and double-frees fail deterministically in $O(1)$.
   - Inject asynchronous hardware completion through `trait CompletionFence: Send + Sync + Debug`, implemented with `CudaEventFence` (`Mutex<CudaEvent>`, zero `unsafe`) in `ferrum-engine` and deterministic `ManualFence` in `ferrum-kv` tests.
   - Expose `PagedKvManager::prepare_append_deferred_cow` + `release_handle` so asynchronous GPU callers keep a Copy-on-Write source block pinned (`ref_count >= 1`) until after `ferrum_paged_kv_copy_block_*` records its `CudaEventFence`.
2. **Per-layer `[num_blocks, H_kv, block_size, head_dim]` physical pools (`B = 16` default) + three custom `sm_120` CUBIN kernels (`kernels/cuda/paged_attention.cu`)**:
   - Place `head_dim` innermost (stride `1`) so every Qwen2.5-0.5B BF16 per-layer K or V block is exactly `4,096 B` (`4 KiB`).
   - Implement `ferrum_paged_kv_write_*`, `ferrum_paged_kv_copy_block_*`, and tiled online-softmax `ferrum_paged_gqa_attention_*` (`F32`/`F16`/`Bf16`, FP32 accumulation, 3-barrier race-free reductions), verified with **0 errors / 0 leaks / 0 hazards** under `compute-sanitizer` (`memcheck --leak-check full` & `racecheck`).
   - Validate all physical block IDs on host before uploading `block_table` to VRAM; keep `ferrum-engine`, `ferrum-server`, and `ferrum-cli` 100% `#![forbid(unsafe_code)]`.
3. **Tenant-scoped Automatic Prefix Cache with exact collision verification and `BTreeMap` LRU (`crates/ferrum-kv/src/prefix_cache.rs`, `ferrum-server`)**:
   - Key every sealed full block by `PrefixBlockKey { namespace: (model_revision, adapter_id, dtype, tokenizer_config_hash, tenant_id), block_size, token_prefix: Arc<[u32]> }`.
   - Use SHA-256 64-bit bucket hashing paired with explicit collision chains (`HashMap<u64, Vec<CachedEntry>>`) and exact equality checks (`entry.key == *key`) on every lookup so hash collisions never return false hits.
   - Evict only unreferenced (`ref_count == 0`, `CachedEvictable`) blocks via a 2-pass fence-safe `BTreeMap` LRU; expose tenant scoping via `X-Ferrum-Tenant` (default `"default"`) and publish 10 KV/prefix Prometheus metrics on `GET /metrics`.
4. **Defer optional pinned CPU KV offloading until after P06 based on measured RTX 5070 data (`benchmarks/results/p05_paged_kv_bench.json`)**:
   - Coalesced `PinnedHostBuffer` PCIe DMA sustains `26.5 GB/s` (`0.238 ms` to reload `512` tokens / `6.0 MiB` vs `77.53 ms` GPU prefill recompute = **`326x`** faster).
   - However, because our per-layer pool splits each block across `48` separate `4 KiB` buffers (`24` K + `24` V), offloading efficiently requires a packed staging kernel, and `Qwen2.5-0.5B-Instruct` already fits `>170,000` cached tokens inside `2 GiB` of RTX 5070 VRAM. Deferring CPU offload avoids premature complexity before P06 continuous batching and larger models create genuine VRAM eviction pressure.

## Consequences

### Positive
- **5.2x–16.0x KV VRAM reduction & 8.1x–16.2x concurrency headroom**: Paged KV lifts memory utilization from `6.9%–19.0%` to `92.9%–98.1%` with zero external fragmentation, expanding a `512 MiB` KV budget from `21` contiguous sequences to `170` paged (`8.10x`) or `340` prefix-shared (`16.19x`) sequences.
- **Verified real-model TTFT speedup & exact parity**: On `Qwen2.5-0.5B-Instruct` (`BF16`, `186`-token prompt, `86.0%` shared prefix), warm prefix reuse cuts prefill `24.37 ms -> 17.11 ms` (`1.42x`) and TTFT `24.76 ms -> 17.50 ms` (`1.41x`) with 100% identical greedy tokens, `0` cross-tenant hits, and `0` leaked blocks.
- **Proven hardware & control-plane safety**: Zero `compute-sanitizer` memcheck/racecheck findings across all paged kernels + 4,000 combined randomized property-test steps (`2,500` allocator + `1,500` multi-tenant prefix/LRU/CoW/fence).

### Negative / Trade-offs
- **Measured paged decode attention kernel overhead (`2.8x–3.8x` at `T = 512..2048`)**: Launching `Grid = (1, 14)` on a `36`-SM GPU with per-thread `d`-loop striding over randomly permuted blocks reaches `2.40 GB/s` vs `7.80 GB/s` contiguous (`0.405 ms` vs `0.112 ms` p50 at `T = 2048`). This documented bottleneck is queued for P07 Nsight-guided FlashDecoding (split-K + warp-cooperative coalesced KV loads).
- **Short-prefix weight-bandwidth floor**: On `Qwen2.5-0.5B` short prompts (`< 200` tokens), reading `942 MiB` of BF16 weights sets a `~13 ms` latency floor, limiting short-prompt prefix speedup to `~1.4x` (growing toward `~4.5x` on `512+` token prefixes).
- **Serial execution until P06**: Although `ferrum-server` now uses the paged KV pool and prefix cache, it still processes one request at a time until P06 adds iteration-level continuous batching.
