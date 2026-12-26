# P05-T02: Paged Block Allocator, Block Tables, Generation IDs, Reference Counts, Event-Safe Reclaim, and Copy-on-Write
Status: verified

## What problem does this solve?

Once `ferrum-kv` computes how many fixed-size KV blocks fit inside a VRAM budget (P05-T01), the runtime needs a leak-free, corruption-free **host control plane** that assigns physical KV blocks to active sequences, shares immutable blocks across requests, forks sequences with zero memory copy, rolls back tokens on OOM or cancellation, and recycles freed blocks **without ever overwriting VRAM that an asynchronous GPU kernel is still reading**.

Four classic systems bugs destroy naive KV block managers:

1. **Double-free and ABA stale handles**: If a bug frees physical block `3` twice — or frees block `3` after it has already been recycled to a newer sequence — the allocator corrupts reference counts or silently overwrites another request's KV cache.
2. **Use-after-free on asynchronous GPU streams**: On CUDA, launching `paged_gqa_attention` returns to the CPU in microseconds while the GPU runs asynchronously. Returning block `3` immediately to the free list lets the next request overwrite block `3`'s K/V tensors while the previous kernel is still reading them.
3. **In-place corruption of shared partial blocks**: Suppose Sequence A and Sequence B share a prefix ending mid-block (for example, `2` tokens inside a `4`-token block). If Sequence A writes token `3` directly into that shared physical block, it silently corrupts Sequence B's attention context.
4. **Partial allocation leaks on OOM**: If appending a long prompt needs `8` blocks and the pool only has `5` free, a naive allocation loop leaks those `5` blocks on error instead of leaving the table and pool unchanged.

This matters to AI infrastructure because every modern LLM serving engine (vLLM, SGLang, TensorRT-LLM) relies on OS virtual-memory-style block tables with generational handles, reference counting, Copy-on-Write (CoW), and asynchronous fence-based reclamation as the foundation for both Automatic Prefix Caching (P05-T04) and continuous batching (P06).

## Prerequisites and glossary

Read [P05-T01](P05-T01-kv-memory-math-and-fragmentation.md), [P02-T04](P02-T04-pinned-memory-pool-events-timing-and-sanitizer.md), and [GLOSSARY.md](GLOSSARY.md) first.

| Term | Acronym | Plain definition |
| :--- | :--- | :--- |
| ABA Problem | ABA | Bug where a physical slot (`BlockId(3)`) is freed and reallocated to a new owner, fooling a stale handle into mutating the new owner's block unless guarded by a monotonic generation counter. |
| Block Generation ID | — | Strictly monotonic `u64` counter (`BlockGeneration`) incremented each time a physical slot is newly allocated; every `BlockHandle` pairs `(block_id, generation)` so stale handles fail immediately. |
| Block Table | — | Per-sequence mapping (`BlockTable`) from logical block index `0, 1, 2, ...` to physical `BlockHandle`s plus exact logical `num_tokens`. |
| Completion Fence | — | Safe Rust trait (`CompletionFence`) abstracting asynchronous hardware completion (`CudaEvent` via `cuEventQuery` / `cuEventSynchronize` on GPU; `ImmediateFence` or deterministic `ManualFence` on CPU/tests). |
| Copy-on-Write | CoW | Deferring a physical block copy until a sequence writes into a shared (`ref_count > 1`) or `sealed` partial tail block: allocate a fresh block, copy only `valid_tokens` (`1..B`), update the sequence's block table, and retire the old handle safely. |
| Reference Count | `ref_count` | Number of active sequence block tables currently pointing to a physical block; a block may only move to `Free`, `PendingReclaim`, or `CachedEvictable` once `ref_count == 0`. |
| Sealed Block | — | Full physical block (`B` tokens populated) marked immutable (`sealed = true`) so multiple sequences or the prefix cache can share it safely without any sequence mutating it in place. |

## Worked example (small numbers)

Take a pool of `4` physical blocks (`BlockId(0..3)`) with `block_size = 4`:

1. **Prefill Sequence A with `6` tokens**:
   - Needs `ceil(6 / 4) = 2` blocks -> allocator pops `BlockHandle(0, gen=1)` (`ref=1`) and `BlockHandle(1, gen=1)` (`ref=1`).
   - Block `0` holds tokens `0..4` (full -> `seal_block` sets `sealed = true`). Block `1` holds tokens `4..6` (`2` valid tokens, partial -> `sealed = false`).
   - Pool accounting: `allocated = 2`, `free = 2`, `pending_reclaim = 0`, `cached_evictable = 0`.
2. **Fork Sequence B from Sequence A (`fork_table`)**:
   - Zero KV bytes copied! `BlockId(0)` moves to `ref=2`, `BlockId(1)` moves to `ref=2`.
   - Pool accounting is unchanged (`allocated = 2`, `free = 2`).
3. **Sequence A appends `1` token (position `6` -> logical block `1`, offset `2`)**:
   - Tail offset `6 % 4 = 2 > 0`, and `BlockId(1)` has `ref_count == 2 > 1`.
   - **CoW triggers**: `blocks_required_for_append` reports `1` block needed; allocator pops `BlockHandle(2, gen=1)` (`ref=1`), replaces Sequence A's logical block `1` with `BlockHandle(2, gen=1)`, decrements `BlockId(1)` to `ref=1`, and emits `CowCopyAction { src_block: 1, dst_block: 2, valid_tokens: 2 }`.
   - Physical storage copies tokens `4..6` from block `1` to block `2`, then writes Sequence A's token `6` at `(block=2, offset=2)`. Sequence B's `BlockId(1)` is completely untouched!
4. **Sequence B releases its table with an in-flight GPU fence `F`**:
   - `BlockId(0)` drops `ref: 2 -> 1` (stays `Allocated` for Sequence A).
   - `BlockId(1)` drops `ref: 1 -> 0` and enters `PendingReclaim { fence: F }` (quarantined, NOT `Free`!).
   - Calling `allocate_block()` while `F.is_complete() == false` cannot touch `BlockId(1)`.
   - Once `F` completes and `poll_reclaim()` runs, `BlockId(1)` returns to `free_list`. Its next allocation increments its generation to `BlockGeneration(2)`, so any stale `BlockHandle(1, gen=1)` is rejected immediately!

## Architecture and data flow

```mermaid
stateDiagram-v2
  [*] --> Free: BlockAllocator::new (gen = 0)
  Free --> Allocated: allocate_block() [gen += 1, ref = 1, sealed = false]
  Allocated --> Allocated: share_block() [ref += 1] / seal_block() / release [ref > 1]
  Allocated --> PendingReclaim: release_block() [ref == 0 & fence incomplete]
  Allocated --> Free: release_block() [ref == 0 & fence complete/None]
  PendingReclaim --> Free: poll_reclaim() / wait_and_reclaim_all() [fence complete]
  Allocated --> CachedEvictable: release_to_prefix_cache() [sealed & ref == 0]
  CachedEvictable --> Allocated: acquire_cached_block() [same gen, ref = 1]
  CachedEvictable --> Free: evict_cached_block() [fence complete, LRU victim]
```

Every transition obeys the **strict conservation invariant** verified by `BlockAllocator::assert_invariants()`:

$$\text{free\_blocks} + \text{allocated\_blocks} + \text{pending\_reclaim\_blocks} + \text{cached\_evictable\_blocks} = \text{total\_blocks}$$

## Implementation steps and code walkthrough

All code lives in `#![forbid(unsafe_code)]` crate [`crates/ferrum-kv/src/allocator.rs`](../../crates/ferrum-kv/src/allocator.rs) (`1,365` lines), exported via [`crates/ferrum-kv/src/lib.rs`](../../crates/ferrum-kv/src/lib.rs).

### 1. Typed handles and hardware-independent fences (`allocator.rs:17-111`)
- `BlockId(u32)` (`allocator.rs:17`), `BlockGeneration(u64)` (`allocator.rs:33`), and `BlockHandle { block_id, generation }` (`allocator.rs:38`) make stale handles and index confusion unrepresentable without bypassing the type system.
- `trait CompletionFence: Send + Sync + Debug` (`allocator.rs:50`) declares `is_complete(&self) -> Result<bool>` (non-blocking poll) and `wait(&self) -> Result<()>` (blocking wait for shutdown/forced eviction).
- `ImmediateFence` (`allocator.rs:63`) always completes immediately for synchronous CPU runs; `ManualFence` (`allocator.rs:77`) uses an `AtomicBool` (`Release`/`Acquire`) so tests can deterministically hold blocks in `PendingReclaim` and signal completion at arbitrary steps.

### 2. Per-sequence `BlockTable` (`allocator.rs:154-291`)
- Stores `block_size`, exact logical `num_tokens`, and `blocks: Vec<BlockHandle>`.
- `slot_for_position(pos)` (`allocator.rs:237`) checks `pos < self.num_tokens` and maps `pos -> (self.blocks[pos / block_size].block_id, pos % block_size)`.
- `physical_block_ids()` (`allocator.rs:232`) produces the compact `Vec<u32>` uploaded directly to GPU VRAM for `paged_kv_write` and `paged_gqa_attention`.
- `truncate_and_take_trailing(target_tokens)` (`allocator.rs:270`) and `drain_all()` (`allocator.rs:264`) support `rollback_table` and `free_table` cleanly without leaving dangling handles.

### 3. `BlockAllocator` core operations (`allocator.rs:330-1035`)
- **`allocate_block()`** (`allocator.rs:483`): Calls `poll_reclaim()` first, pops `BlockId` from `free_list`, performs checked `generation + 1`, transitions slot `Free -> Allocated { ref_count: 1, sealed: false }`, and updates counters.
- **`release_block(handle, fence)`** (`allocator.rs:572`): Validates generation and `Allocated` state (catching double-free and ABA!). Decrements `ref_count`; if `0` and `fence` is incomplete, transitions to `SlotState::PendingReclaim { fence }` and appends to `pending_reclaim_queue`; otherwise returns `block_id` immediately to `free_list`.
- **`release_to_prefix_cache()` / `acquire_cached_block()` / `evict_cached_block()`** (`allocator.rs:610-738`): Support P05-T04 prefix caching while preserving generation IDs and GPU fence safety during LRU eviction.
- **Atomic CoW + multi-block append (`blocks_required_for_append` & `append_tokens_plan_deferred`, `allocator.rs:742-888`)**:
  ```rust
  let _ = self.poll_reclaim()?;
  let total_needed = self.blocks_required_for_append(table, new_tokens)?;
  if self.free_list.len() < total_needed {
      return Err(FerrumError::OutOfBounds { /* zero mutation, zero leaks! */ });
  }
  ```
  If `tail_offset = table.num_tokens % block_size > 0` AND the tail block has `ref_count > 1 || sealed`, it allocates a fresh `dst_handle`, swaps it into `table.blocks.last_mut()`, increments `total_cow_copies`, and returns `CowCopyAction { src_block, dst_block, valid_tokens: tail_offset }` alongside `retired_tail: Option<BlockHandle>` so callers (`PagedKvManager::prepare_append_deferred_cow`) can keep `src_block` pinned until the async GPU block-copy kernel finishes!
- **`fork_table(src)`** (`allocator.rs:891`): Validates every handle in `src` first (all-or-nothing) before incrementing every `ref_count`.
- **`rollback_table(table, target_tokens, fence)`** (`allocator.rs:914`): Releases every trailing block past `ceil(target_tokens / block_size)` guarded by `fence` and shrinks `table.num_tokens = target_tokens`.
- **`assert_invariants()`** (`allocator.rs:963`): Scans every slot, verifies conservation law, verifies zero duplicate IDs in `free_list` or `pending_reclaim_queue`, and checks exact generation match for every pending entry.

### 4. Randomized 2,500-step shadow-oracle property test (`allocator.rs:1209-1365`)
Uses a deterministic `SplitMix64` PRNG (`seed = 0x5055_5035_F3BB_0002`) over a `24`-block, `B = 4` pool paired with a shadow physical token array `phys_tokens[block_id][slot]` and per-sequence expected token vectors. Across `2,500` randomized operations (`create_seq`, `append` with CoW, `fork`, `rollback`, `free` with random async `ManualFence`s, `signal` + `poll_reclaim`), after **every single step** it asserts both `alloc.assert_invariants()` and exact token-by-token integrity for every active sequence, then verifies `free_blocks == 24` (`0` leaks) at shutdown.

## Why this design? Alternatives and trade-offs

- **Generational capability handles (`BlockHandle`) vs raw `u32` IDs**: Adding an `8`-byte `u64` generation per handle costs negligible host RAM (`12 B` per logical block -> `1.5 KiB` for a 2,048-token sequence at `B = 16`), while making ABA and double-free bugs 100% detectable in $O(1)$.
- **Dependency-injected `CompletionFence` trait vs CUDA-coupled allocator**: Keeping `ferrum-kv` 100% `#![forbid(unsafe_code)]` with zero CUDA dependencies allows deterministic single-threaded testing of asynchronous GPU reclamation (`ManualFence`) and clean reuse across CPU, CUDA, and future backends.
- **Deferred CoW source release (`append_tokens_plan_deferred`)**: Releasing a CoW source block immediately with `fence = None` before running an async GPU `paged_kv_copy_block` kernel creates a subtle use-after-free window if another allocation happens before stream sync. Returning `retired_tail` still pinned (`ref_count >= 1`) lets `generate_tokens_paged_streaming` (and future P06 continuous batching) release the CoW source block strictly *after* recording the GPU copy completion event!
- **Sequence length owned by `BlockTable`, not physical slots**: When two forked sequences share a partial block and one rolls back, no shared slot metadata is mutated; the next append simply triggers CoW copying `tail_offset` valid tokens.

## Safety, complexity and memory costs

- **Memory safety**: `#![forbid(unsafe_code)]` throughout `ferrum-kv`; all integer additions/multiplications use checked arithmetic; all OOM paths are atomic (zero leaked blocks).
- **Time complexity**:
  - `allocate_block`, `share_block`, `seal_block`, `release_block`, `slot_for_position`: **$O(1)$**.
  - `fork_table`, `free_table`, `rollback_table`: **$O(N_{\text{blocks}})$** in affected logical blocks.
  - `poll_reclaim`: **$O(P)$** in currently quarantined pending blocks.
- **Host metadata cost**: Each `PhysicalBlockSlot` is ~`32` bytes; even a huge `4,096`-block pool (`768 MiB` VRAM on Qwen2.5-0.5B) consumes only **`~128 KiB`** of host RAM (`< 0.02%` overhead).
- **Common bugs prevented**:
  1. Reclaiming a block before GPU kernels finish reading it -> prevented by `PendingReclaim` + `CudaEventFence`.
  2. Mutating a shared or sealed partial tail block in place -> prevented by `ref_count > 1 || sealed` CoW check.
  3. Releasing a stale handle after block reuse -> prevented by `BlockGeneration` check.
  4. Leaking half of an allocation when the pool runs out mid-prompt -> prevented by pre-checking `free_list.len() < total_needed`.

## Commands and actual test results

Environment: Windows 11 Build 26300, `rustc 1.101.0`, `cargo 1.101.0`.

```powershell
$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"
cargo test -p ferrum-kv --locked
```

Actual output (recorded 2026-12-26):
```text
running 13 tests
test allocator::tests::cow_and_atomic_oom_rollback_preserve_sibling_and_pool_integrity ... ok
test allocator::tests::event_safe_reclaim_quarantines_blocks_until_fence_signals ... ok
test allocator::tests::property_test_random_allocate_fork_cow_rollback_free_and_reclaim_sequences ... ok
test allocator::tests::rejects_double_free_and_aba_stale_generation_handles ... ok
...
test result: ok. 13 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.03s
```

## Failures and debugging notes

- **Async CoW source lifetime audit**: During our P05 code audit before gate verification, we noticed that releasing a `sealed` CoW source block with `fence = None` inside `prepare_append` before the GPU executes `paged_kv_copy_block` would leave a race window under multi-sequence asynchronous GPU batching (P06). Remedy: exposed `PagedKvManager::prepare_append_deferred_cow` + `release_handle`, wired `generate_tokens_paged_streaming` to keep the CoW source pinned until after `apply_cow_copy` records a `CudaEventFence`, and added `deferred_cow_release_pins_source_block_until_copy_fence_completes` to prove non-blocking eviction refuses to touch the source block until its copy fence signals.

## Interview questions and answers

### Questions
1. What is the ABA problem in a KV block allocator, and how does `BlockHandle` prevent it in $O(1)$?
2. Why can't `release_block` immediately push a GPU KV block back onto `free_list` as soon as `ref_count` hits `0`?
3. Explain step-by-step what happens when Sequence A appends 1 token into a shared partial tail block (`ref_count == 2`, `tail_offset == 5`, `B = 16`).
4. How does `append_tokens_plan_deferred` guarantee zero block leaks if a 10-block prompt runs out of space after 6 blocks?
5. Why should a sequence's logical length (`num_tokens`) live in `BlockTable` instead of inside `PhysicalBlockSlot`?

### Answers
1. In the ABA problem, physical block `id = 3` is allocated (A), freed (B), and reallocated to a new request (A again); a stale handle holding only `id = 3` would accidentally release or corrupt the new owner's block. Pairing `(block_id, generation)` where `generation` increments monotonically on every new allocation causes any stale handle to fail `slot.generation != handle.generation` in $O(1)$.
2. CUDA kernel launches are asynchronous: the host thread reaches `release_block` while the GPU stream may still be executing `paged_gqa_attention` reading that block's VRAM. Quarantining the block in `PendingReclaim` with a recorded `CudaEventFence` guarantees `allocate_block` cannot reuse that VRAM until `cuEventQuery` reports `CUDA_SUCCESS`.
3. `blocks_required_for_append` sees `tail_offset = 5 > 0` and `ref_count == 2 > 1`, so it requires `1` fresh block. The allocator pops `dst_block`, replaces Sequence A's last `BlockTable` entry with `dst_block`, emits `CowCopyAction { src_block, dst_block, valid_tokens: 5 }`, keeps `src_block` pinned while `paged_kv_copy_block` copies tokens `0..5` across all layers, then releases Sequence A's reference on `src_block` (dropping `ref_count` from `2 -> 1` for the sibling). Finally, Sequence A writes the new token at `(dst_block, offset = 5)`.
4. Before mutating `table` or popping any block from `free_list`, it computes the exact `total_needed = extra_blocks + usize::from(needs_cow)` and returns `Err(FerrumError::OutOfBounds)` immediately if `free_list.len() < total_needed`.
5. Multiple sequences can fork from the same partial block and later roll back to different lengths (for example, speculative decoding rejecting different suffix lengths). Storing `num_tokens` per `BlockTable` keeps physical blocks immutable/stateless with respect to individual sequence views.

## Hands-on exercise

1. Read `crates/ferrum-kv/src/allocator.rs` lines `1209-1365` (`property_test_random_allocate_fork_cow_rollback_free_and_reclaim_sequences`).
2. Temporarily change `if ref_count > 1 || sealed` in `append_tokens_plan_deferred` to `if false` (disabling CoW), run `cargo test -p ferrum-kv`, and watch the shadow oracle immediately catch the exact step and token position where a forked sibling's shared block gets corrupted.
3. Revert the change and re-run `cargo test -p ferrum-kv --locked` to confirm all 13 tests pass again.

## Sources and next step

- PagedAttention paper (Kwon et al., SOSP 2023): https://arxiv.org/abs/2309.06180
- `IMPLEMENTATION.md` Sections 4 and 5 (P05-T02)
- Next step: [P05-T03](P05-T03-paged-attention-kernel-and-engine-integration.md) — Custom CUDA paged KV write, CoW copy, and tiled online-softmax paged GQA attention kernels integrated into `ferrum-engine`.
