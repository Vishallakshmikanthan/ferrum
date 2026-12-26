# P06-T02: Chunked Prefill, Fair Queueing, Cancellation, Overload Rejection, and Backpressure
Status: verified

## What problem does this solve?

Basic iteration-level continuous batching ([P06-T01](P06-T01-iteration-level-continuous-batching-and-budgets.md)) eliminates idle static-batch slots, but four real-world multi-user failure modes still break naive schedulers under load:

1. **Prefill-induced decode stalls (ITL/TPOT spikes)**: If a new request arrives with a `1,024`-token prompt while `4` users are streaming decode tokens, executing the entire `1,024`-token prefill in one monolithic step stalls all `4` streaming users for `~150 ms`.
2. **Tenant monopolization and starvation**: Under naive global FIFO queueing, one noisy tenant submitting `12` requests starves another tenant's interactive prompt. Conversely, under strict decode-first scheduling or aggressive priority bypass, a long-waiting prompt can starve indefinitely.
3. **Zombie resource leaks on disconnect or timeout**: If a client disconnects while queued or mid-chunked-prefill, failing to cancel immediately and release all KV blocks leaks VRAM until the entire server hits OOM.
4. **Unbounded queue memory and KV over-commitment**: Accepting unbounded requests or admitting more active sequences than physical KV blocks allow causes catastrophic OOM crashes instead of fast, explicit `HTTP 503 Service Unavailable` backpressure.

Solving this matters to AI infrastructure because production LLM serving (Sarathi-Serve, vLLM chunked prefill) combines **chunked prefill** (splitting long prompts into `prefill_chunk_size` slices piggybacked onto decode batches), **fair multi-tenant queueing with starvation aging**, **cooperative cancellation**, and **strict memory/queue admission caps** so interactive streaming stays smooth and memory stays bounded under heavy concurrent bursts.

## Prerequisites and glossary

Read [P04-T03](P04-T03-backpressure-cancellation-auth-rate-limits-and-clients.md), [P05-T04](P05-T04-tenant-prefix-cache-lru-eviction-and-metrics.md), [P06-T01](P06-T01-iteration-level-continuous-batching-and-budgets.md), and [GLOSSARY.md](GLOSSARY.md) first.

| Term | Acronym | Plain definition |
| :--- | :--- | :--- |
| Chunked Prefill | — | Splitting a prompt's uncached suffix into bounded slices (`<= prefill_chunk_size`, capped by remaining `max_tokens_per_step`) executed across multiple iterations alongside active decode tokens so no single long prompt stalls streaming users. |
| Fair Queueing (Tenant Round-Robin) | — | Maintaining per-tenant FIFO waiting queues served in rotating tenant turns (`tenant_ring`) so a single flooding tenant cannot monopolize admission ahead of other tenants. |
| Head-of-Line Blocking | HoL | Stall where a long request or monolithic batch blocks shorter or unrelated requests behind it. |
| Memory Admission Guard | — | Checking exact available KV blocks (`free + cached_evictable`) against `blocks_for_first_chunk + decode_reserve` before admitting a queued sequence so active decodes never starve or over-allocate VRAM. |
| Queue Delay | — | Elapsed wall-clock time between request arrival (`enqueue`) and admission (`Queued -> Prefill`) or early cancellation. |
| Starvation Prevention (Aging Boost) | — | Tracking how many scheduler iterations each queued request has waited (`iteration - enqueued_at_iteration`) and promoting the oldest request exceeding `max_wait_iterations_before_boost` ahead of normal round-robin turns. |

## Worked example (small numbers)

Suppose `max_tokens_per_step = 40`, `prefill_chunk_size = 32`, `max_active_sequences = 4`, `block_size = 16`, `decode_block_headroom_per_active = 1`:
- Active decodes: `Seq 1` (`1` tok), `Seq 2` (`1` tok), `Seq 3` (`1` tok) -> `3` tokens reserved first (protecting TPOT).
- Remaining iteration token budget: `40 - 3 = 37` tokens.
- Waiting queue has `tenant-A` (`3` requests queued) and `tenant-B` (`1` request queued, `80` uncached prompt tokens).
  1. **Fair Tenant Round-Robin** alternates turns (`tenant-A` was admitted previously -> `tenant_ring` rotates to `tenant-B`).
  2. **Memory Admission Guard** checks `first_chunk = min(80, 32) = 32` -> `blocks_for_first_chunk = ceil(32 / 16) = 2`, plus `decode_reserve = 3 * 1 = 3` -> needs `5` available blocks (`free + cached_evictable`). If `>= 5` blocks are available, `Seq B` transitions `Queued -> Prefill`; otherwise `Seq B` returns to the front of `tenant-B`'s queue and `memory_deferrals_total` increments.
  3. **Chunk 1 (Iteration `k`)**: Packs `Seq 1(1) + Seq 2(1) + Seq 3(1) + Seq B_chunk1(32) = 35 <= 40` tokens. Because `Seq B` still has `80 - 32 = 48` prompt tokens remaining, `compute_logits = false` for `Seq B` (skipping the `151,936`-vocab LM head GEMM), while `Seq 1..3` emit their next decode tokens without stall. Full completed blocks in `0..32` are sealed into `tenant-B`'s prefix cache immediately.
  4. **Chunk 2 (Iteration `k + 1`)**: Packs `Seq 1..3` decodes + `Seq B_chunk2(32)` (`tokens 32..64`, `compute_logits = false`).
  5. **Chunk 3 (Iteration `k + 2`)**: Packs `Seq 1..3` decodes + `Seq B_chunk3(16)` (`tokens 64..80`, `compute_logits = true`). `Seq B` emits its first token and transitions `Prefill -> Decode`.
  6. If `tenant-B` disconnects after Chunk 1, `sync_closed_receivers()` sets `cancel_flag = true`; at the top of Iteration `k + 1`, `sweep_cancelled()` transitions `Seq B -> Cancelled`, releases all its KV blocks guarded by one shared `CudaEventFence`, and never runs Chunks 2 or 3.

## Architecture and data flow

```mermaid
flowchart TD
  HTTP["Concurrent HTTP/SSE Clients<br/>(Axum handlers, X-Ferrum-Tenant)"]
  Chan["Bounded Submission Channel<br/>(try_send -> HTTP 503 Overload)"]
  subgraph Worker["Dedicated OS Inference Worker Thread (ferrum-server/src/worker.rs)"]
    Drain["blocking_recv() when idle<br/>try_recv() between iterations"]
    FQ["Fair Tenant Round-Robin Queue<br/>+ Starvation Aging Boost<br/>(bounded by max_queue_depth)"]
    Canc["Cancellation Sweep<br/>(sync_closed_receivers + sweep_cancelled)"]
    MemGuard["KV Memory Admission Guard<br/>(first_chunk + decode_reserve <= avail)"]
    Budget["Token Budget Planner<br/>Decodes first (1 tok) + Prefill chunks (<= chunk_size)"]
    Exec["BatchedPagedRunner::forward_paged_batch()<br/>(1 packed pass, skips LM head on intermediate chunks)"]
    Fanout["Per-Request Bounded Event Channels<br/>(UTF-8 safe incremental SSE delta fan-out)"]
  end

  HTTP --> Chan --> Drain --> FQ
  FQ --> Canc --> MemGuard --> Budget --> Exec --> Fanout --> HTTP
```

## Implementation steps and code walkthrough

All scheduler and server code compiles under `#![forbid(unsafe_code)]`.

### 1. Fair Multi-Tenant Queue, Starvation Aging, and Memory Admission Guard (`crates/ferrum-scheduler/src/scheduler.rs`)

- **Bounded overload rejection (`enqueue`, `scheduler.rs:175-213`)**: Before constructing `Sequence`, checks `self.queued_count >= self.config.max_queue_depth`. When saturated, increments `metrics.rejected_overload_total` and immediately returns `Err(EnqueueError::QueueFull { queued, max_queue_depth })`.
- **Two-tier fair candidate selection (`pop_next_fair_candidate`, `scheduler.rs:781-835`)**:
  1. **Starvation aging check (`scheduler.rs:786-805`)**: Scans the front request of every tenant queue; if any request has waited `self.iteration.saturating_sub(front.enqueued_at_iteration) >= self.config.max_wait_iterations_before_boost`, pops the oldest starving request first and records `boosted = true` (incrementing `starvation_boosts_total`).
  2. **Tenant round-robin (`scheduler.rs:820-833`)**: Pops the front tenant from `tenant_ring`, pops its oldest queued request, and re-appends that tenant to the back of `tenant_ring` if it still has remaining queued requests. One flooding tenant can never starve other tenants.
- **KV memory admission guard (`admit_waiting_sequences`, `scheduler.rs:641-764`)**:
  - Looks up tenant prefix-cache hits first (`match_and_acquire_prefix`, `scheduler.rs:703`) so reused prefix blocks reduce required fresh blocks.
  - Computes `blocks_for_first_chunk = uncached_tokens.min(prefill_chunk_size).div_ceil(block_size)` and `decode_reserve = active.len() * decode_block_headroom_per_active` (`scheduler.rs:708-722`).
  - If `blocks_for_first_chunk + decode_reserve > available_blocks`, cleanly releases the temporarily acquired prefix handles (`scheduler.rs:726`), checks the impossible-prompt fail-fast guard when `active.is_empty()` (`scheduler.rs:731-747`), and otherwise pushes the candidate back to the **front** of its tenant queue via `push_front_candidate` (`scheduler.rs:750`) and increments `memory_deferrals_total`.
- **Chunked prefill + dynamic KV fit + deadlock guard (`step`, `scheduler.rs:260-405`)**:
  - Schedules active `Decode` sequences first (`1` token each, `scheduler.rs:277-318`).
  - Splits active `Prefill` sequences into `desired_chunk = remaining_prompt.min(prefill_chunk_size).min(remaining_budget)`, further clamped by `fit_chunk_to_kv_budget` (`scheduler.rs:766-779`) to the exact remaining KV pool headroom. Sets `compute_logits = (prefill_progress + chunk_len == prompt_tokens.len())` (`scheduler.rs:365`) so intermediate chunks skip the `151,936`-vocab LM head projection.
  - **Deadlock safety guard (`scheduler.rs:378-392`)**: If active sequences exist but *none* can allocate even 1 block (for instance, simultaneous decode growth saturating a tiny pool), fails strictly the newest active sequence (`self.active.iter().next_back()`) cleanly and releases its blocks guarded by a completion fence instead of livelocking.
- **Cooperative cancellation sweep (`sweep_cancelled`, `scheduler.rs:577-639`)**:
  - Runs at the start of every `step()`, removing cancelled queued sequences (recording their `queue_delay_ms`, releasing 0 blocks) and removing cancelled active sequences (recording one shared GPU completion fence via `engine.record_completion_fence(pool)` before `release_sequence`, emitting exactly one `SequenceStepEvent::Cancelled`).

### 2. Concurrent Continuous-Batching Server Worker, Metrics, and CLI Flags

- **Server config & validation (`crates/ferrum-server/src/config.rs:36-41, 107-120`)**: Added `max_active_sequences` (default `8`), `max_tokens_per_step` (default `256`), and `prefill_chunk_size` (default `64`), validated so all three are `> 0` and `prefill_chunk_size <= max_tokens_per_step`.
- **Concurrent worker loop (`crates/ferrum-server/src/worker.rs:159-559`)**:
  - `ContinuousQwen2Worker` owns `RealEngine` (`Cpu` or `Cuda`), `ContinuousScheduler`, `PrefixNamespace`, `FerrumTokenizer`, and a `HashMap<SequenceId, ActiveStreamState>` (`worker.rs:167-175`).
  - In `InferenceWorker::spawn_qwen2` (`worker.rs:483-559`), the dedicated OS worker thread blocks on `rx.blocking_recv()` only when `!worker.has_pending_work()` (`0%` idle CPU!), then drains all concurrently arrived HTTP jobs via `while let Ok(job) = rx.try_recv()` between iterations (`worker.rs:527-532`).
  - `sync_closed_receivers()` (`worker.rs:344-350`) detects dropped SSE clients immediately (`event_tx.is_closed()`) and sets `cancel_flag = true` before the next `step_once()`.
  - `step_once()` (`worker.rs:352-463`) runs one batched `scheduler.step(...)`, detokenizes incremental UTF-8 deltas cleanly (holding incomplete multi-byte `\u{FFFD}` suffixes until the next token or final flush), fans out `WorkerStreamEvent::{Delta, Finished, Failed}` over per-request bounded channels, and updates both KV and scheduler Prometheus gauges/counters.
  - Preserved `InferenceWorker::spawn_with_factory` (`worker.rs:563-623`) so deterministic mock timeout/overload/cancellation tests continue passing untouched.
- **Prometheus scheduler metrics (`crates/ferrum-server/src/metrics.rs:54-69, 152-171, 286-354`)**: Added `observe_scheduler_state` and 8 Prometheus metrics: `ferrum_scheduler_active_sequences`, `ferrum_scheduler_queued_sequences`, `ferrum_scheduler_iterations_total`, `ferrum_scheduler_prefill_chunks_total`, `ferrum_scheduler_batched_decode_tokens_total`, `ferrum_scheduler_starvation_boosts_total`, `ferrum_scheduler_memory_deferrals_total`, and `ferrum_scheduler_queue_delay_seconds_total`.
- **CLI flags (`crates/ferrum-cli/src/main.rs:152-162`, `crates/ferrum-cli/src/serve_cmd.rs:27-29, 64-66, 97-99`)**: Exposed `--max-active`, `--max-batch-tokens`, and `--prefill-chunk-size` on `ferrum serve`.

## Why this design? Alternatives and trade-offs

- **Decode-first + chunked-prefill-second budgeting vs prefill-first**: Prioritizing `1`-token active decodes keeps inter-token latency (TPOT) smooth for users already reading streaming output, while piggybacking `<= prefill_chunk_size` slices fills leftover GPU compute without `100 ms+` prefill freezes. Trade-off: long prompts take `ceil(P / chunk_size)` iterations to reach first token when many decodes are active, adding a small TTFT cost for very long prompts in exchange for bounded tail TPOT.
- **Admission deferral vs mid-decode CPU KV swapping (preemption)**: Checking KV headroom before admitting a new sequence is zero-copy, avoids PCIe swap complexity, and keeps VRAM strictly capped on `8 GiB` consumer GPUs. Our deadlock guard only aborts the newest sequence if already-admitted decodes grow simultaneously to fill every last block.
- **Blocking idle wait + non-blocking drain between iterations**: Using `blocking_recv()` when idle avoids spin-looping CPU cores; using `try_recv()` between iterations admits new concurrent arrivals within `< 1` iteration (`~10 ms`) without adding an artificial batch-formation sleep delay.

## Safety, complexity and memory costs

- **Safety**: `crates/ferrum-scheduler`, `crates/ferrum-server`, and `crates/ferrum-cli` enforce `#![forbid(unsafe_code)]`. Every active cancellation or failure records a GPU `CudaEventFence` before releasing KV handles so async CUDA kernels never read recycled memory.
- **Time complexity**:
  - `enqueue`: $O(\log T)$ map lookup ($T$ = active distinct tenants).
  - `pop_next_fair_candidate`: $O(T)$ starvation scan + $O(1)$ ring pop; for typical $T \le 64$, overhead is $< 2\ \mu\text{s}$ per iteration.
  - `sweep_cancelled`: $O(Q + A)$ over queued $Q$ and active $A$ sequences.
- **Memory cost**:
  - Waiting requests hold **zero** GPU KV blocks (`BlockTable` empty) and only a small host `Vec<u32>` prompt buffer, bounded strictly by `max_queue_depth` and `max_prompt_chars`.
  - Active KV VRAM is strictly bounded by `kv_num_blocks * block_bytes` (e.g. `512 * 192 KiB = 96 MiB` BF16 for `Qwen2.5-0.5B-Instruct`).

## Commands and actual test results

Environment: Windows 11 Build 26300, `rustc 1.101.0`, RTX 5070 Laptop GPU (`sm_120`, CUDA `13.5.79`, `compute-sanitizer 2026.4.0.0`).

1. **Scheduler unit & integration tests (CPU & CUDA)**:
   ```powershell
   cargo test -p ferrum-scheduler --locked
   cargo test -p ferrum-scheduler --features cuda --locked
   ```
   Actual output: **5/5 PASSED** on both CPU (`0.02s`) and CUDA (`0.30s`):
   - `sequence::tests::enforces_sequence_state_machine_and_single_terminal_outcome` (`ok`)
   - `scheduler::tests::continuous_batching_and_chunked_prefill_match_sequential_tokens_exactly` (`ok` — chunk size `4`, budget `9` matches sequential token-for-token with prefix reuse and `0` leaks)
   - `scheduler::tests::enforces_fair_tenant_round_robin_starvation_boost_memory_bounds_overload_and_cancellation` (`ok` — `tenant-b` jumps ahead of flooding `tenant-a`, `6th` request rejected `QueueFull`, active mid-chunk `a-1` + queued `c-1` both cancelled cleanly with `1` terminal event each and `0` KV leaks)
   - `scheduler::tests::starvation_aging_boosts_long_waiting_request_and_cuda_continuous_matches_cpu` (`ok` — `starvation_boosts_total >= 1`, GPU chunked continuous matches CPU reference token-for-token, `0` leaks)
   - `trace::tests::fixed_trace_produces_exact_greedy_parity_across_sequential_static_and_continuous_modes` (`ok`)

2. **Server concurrent HTTP/SSE + backpressure + tenant isolation integration tests (CPU & CUDA)**:
   ```powershell
   cargo test -p ferrum-server --locked
   cargo test -p ferrum-server --features cuda --locked
   ```
   Actual output: **4/4 unit tests + 5/5 integration tests PASSED** on both CPU and CUDA, including:
   - `concurrent_continuous_batching_serves_multiple_streaming_clients_with_metrics` (`4` simultaneous multi-tenant SSE streams finish cleanly, `kv_blocks_allocated == 0`, `scheduler_iterations_total > 0`, `scheduler_prefill_chunks_total >= 4`, `scheduler_batched_decode_tokens_total >= 4`, all Prometheus scheduler metrics verified)
   - `enforces_api_key_rate_limit_timeout_and_bounded_queue_overload` (`ok`)
   - `client_disconnect_mid_sse_cancels_worker_and_releases_resources` (`ok`)
   - `paged_prefix_cache_enforces_cross_tenant_isolation_and_exposes_metrics` (`ok`)

3. **Hardware `compute-sanitizer` on `ferrum-scheduler` GPU test (`sm_120`)**:
   ```powershell
   compute-sanitizer --tool memcheck --leak-check full target/debug/deps/ferrum_scheduler-*.exe starvation_aging
   compute-sanitizer --tool racecheck target/debug/deps/ferrum_scheduler-*.exe starvation_aging
   ```
   Actual output:
   - `memcheck --leak-check full`: **`LEAK SUMMARY: 0 bytes leaked in 0 allocations`**, **`ERROR SUMMARY: 0 errors`**.
   - `racecheck`: **`RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)`**.

## Failures and debugging notes

1. **Borrow-checker conflict (`E0502`, `E0499`) in `scheduler.rs`**:
   - Calling `self.fit_chunk_to_kv_budget(...)` while holding a `&mut Sequence` borrow from `self.active.get_mut(&seq_id)` triggered `E0502`; calling `self.record_queue_delay(qd)` inside `for (_, queue) in &mut self.tenant_queues` triggered `E0499`.
   - **Remedy**: Read `current_kv_tokens` in a short immutable scope before `get_mut`, and collect `cancelled_queued_delays: Vec<f64>` before recording them after the map loop.
2. **Synthetic fixture seed `6066` hit EOS on step 0 in `server_integration.rs`**:
   - `tiny_test_qwen2_config()` has `vocab_size = 32` with `eos_token_ids = [2, 1]`, so seed `6066` sampled an EOS token during prefill before executing any decode iteration (`scheduler_batched_decode_tokens_total == 0`).
   - **Remedy**: Switched the synthetic test checkpoint seed to `2026` so all `4` concurrent streams run both chunked prefill and multi-step batched decode.

## Interview questions and answers

### Questions
1. Why does FERRUM schedule active `Decode` tokens *before* `Prefill` chunks inside the per-iteration `max_tokens_per_step` budget?
2. How does `ContinuousScheduler` avoid wasting GPU compute on the `151,936`-row LM head during intermediate prefill chunks?
3. Why is tenant round-robin alone insufficient without a starvation-prevention aging boost?
4. What happens if a client disconnects mid-chunked-prefill while its KV blocks are still being read by an asynchronous CUDA kernel?
5. Why does `admit_waiting_sequences` look up the tenant prefix cache *before* checking the KV block admission budget?

### Answers
1. Active decode users are already reading streamed output tokens; reserving `1` token per active decode first protects interactive TPOT from stalling, while leftover token budget still advances waiting prefills every step in bounded chunks (`<= prefill_chunk_size`).
2. Each `ScheduledItem` sets `compute_logits = (prefill_progress + chunk_len == prompt_tokens.len())`. Inside `forward_paged_batch`, `ferrum_gather_rows_*` gathers hidden states ONLY for rows where `compute_logits == true`, and skips the LM head GEMM completely when `num_logits == 0`.
3. Under heavy churn, if a large prompt keeps getting deferred by memory headroom or sits behind many newly arriving tenants in `tenant_ring`, it could wait indefinitely; tracking `iteration - enqueued_at_iteration >= max_wait_iterations_before_boost` promotes the oldest waiting request to the front of admission.
4. `sync_closed_receivers()` sets `cancel_flag = true`; at the top of the next `step()`, `sweep_cancelled()` records a hardware `CudaEventFence` on the active CUDA stream and passes it to `kv_manager.release_sequence(...)`. The block handles move to `PendingReclaim` until `cuEventQuery` confirms the GPU finished, preventing use-after-free VRAM corruption and guaranteeing zero leaks.
5. Reusing cached prefix blocks via `match_and_acquire_prefix` reduces `uncached_tokens` and therefore reduces `blocks_for_first_chunk`, allowing a request with a warm prefix hit to be admitted safely even when free VRAM is tight (and if headroom still fails, the temporary prefix handles are released cleanly before deferring).

## Hands-on exercise

1. Run `ferrum serve` with a tiny queue (`--max-queue 2 --max-active 2 --prefill-chunk-size 32 --kv-blocks 64`) on `models/qwen2.5-0.5b-instruct`.
2. Fire `6` concurrent requests from two tenants (`X-Ferrum-Tenant: alice` sending `4` requests and `X-Ferrum-Tenant: bob` sending `2` requests) using PowerShell `Start-Job` or Python `asyncio`.
3. Scrape `GET http://127.0.0.1:8080/metrics` immediately afterward and verify:
   - Overload rejections appear in `ferrum_requests_outcome_total{outcome="overload"}` when `> max_queue` requests arrive simultaneously.
   - `ferrum_scheduler_prefill_chunks_total` exceeds `ferrum_requests_outcome_total{outcome="succeeded"}` when prompts exceed `32` tokens.
   - `ferrum_kv_blocks_allocated` and `ferrum_scheduler_active_sequences` both return to `0` after all clients finish.

## Sources and next step

- Sarathi-Serve: Taming Throughput-Latency Tradeoffs in LLM Inference with Chunked Prefills (Agrawal et al., OSDI 2024): https://arxiv.org/abs/2403.02310
- `IMPLEMENTATION.md` Sections 4 and 5 (P06-T02)
- Next step: [P06-T03](P06-T03-fixed-trace-scheduling-comparison-and-slo-goodput.md) — Compare `Sequential`, `StaticBatch`, and `Continuous` on a fixed real-model trace and measure live `ferrum serve` concurrency scaling (`C = 1, 2, 4, 8`).
