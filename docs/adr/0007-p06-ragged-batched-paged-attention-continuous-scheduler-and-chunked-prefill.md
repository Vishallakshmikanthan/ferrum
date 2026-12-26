# ADR 0007: Ragged Batched Paged Attention, `#![forbid(unsafe_code)]` Continuous Scheduler, Chunked Prefill, and Multi-Tenant Fair Queueing

- **Status**: Accepted (Phase P06, verified 2026-12-26)
- **Date**: 2026-12-26
- **Deciders**: FERRUM engineering & learning contract (`AGENTS.md`, `IMPLEMENTATION.md`)

## Context

Through Phase P05, FERRUM achieved `92.9%–98.1%` KV VRAM utilization and tenant-scoped Automatic Prefix Caching, but `ferrum-server` still ran a single serial execution loop (1 request at a time). Under concurrency `C = 2`, head-of-line queueing caused `TTFT p50` to jump from `10.9 ms` to `285.5 ms` (P04) and `19.7 ms` to `346.2 ms` (P05), while aggregate throughput flatlined because `942 MiB` of `Qwen2.5-0.5B-Instruct` BF16 weights were streamed from VRAM once per token for only `1` active sequence.

Phase P06 introduces iteration-level continuous batching, chunked prefill, fair multi-tenant queueing, cooperative cancellation, and bounded overload backpressure. Four architectural decisions needed resolution:

1. How to execute mixed-length prefill chunks and single-token decodes in one GPU forward pass without duplicating the Transformer stack or padding sequences with wasted zero tokens.
2. How to structure the scheduling state machine, token/memory budgets, and cancellation semantics cleanly while keeping zero `unsafe` Rust outside `ferrum-cuda`.
3. How to prevent prefill-induced decode stalls, noisy-tenant monopolization, starvation, and mid-generation KV pool deadlocks.
4. How to integrate continuous batching into `ferrum-server` without blocking Tokio async HTTP threads or breaking existing deterministic mock worker tests.

## Decision

1. **Ragged `[T_batch, hidden]` token packing + three minimal ragged paged CUDA kernels (`kernels/cuda/paged_attention.cu`, `crates/ferrum-cuda`, `crates/ferrum-engine`)**:
   - Pack all active decode tokens (`1` each) and prefill chunk tokens (`<= prefill_chunk_size` each) contiguously along the row dimension `[T_batch, H]`.
   - Reuse every existing Transformer projection and elementwise kernel (`embedding`, `rms_norm`, `cublasGemmEx`, `add_bias_inplace`, `transpose_shd_to_hsd`, `rope` with per-token `positions[t]`, `silu_mul`, `add_inplace`) unmodified so `942 MiB` of BF16 weights are read **once** per iteration across the entire batch.
   - Add only three typed (`F32`/`F16`/`Bf16`, FP32 accumulation) C ABI kernels in `paged_attention.cu`:
     - `ferrum_paged_kv_write_ragged_*` (maps each packed token `t` via `seq_ids[t]`, `positions[t]`, and `block_tables[seq, pos/B]` to its physical KV slot).
     - `ferrum_paged_gqa_attention_ragged_*` (`Grid = (T_batch, H_q, 1)`, `Block = (256, 1, 1)`, variable causal `attended_len = positions[t] + 1`, 3-barrier race-free online softmax).
     - `ferrum_gather_rows_*` (extracts final hidden rows strictly for sequences with `compute_logits == true`, skipping the `151,936`-vocab LM head projection on intermediate prefill chunks!).
   - Define `trait BatchedPagedRunner` in `crates/ferrum-engine` implemented by both `CpuQwen2Engine` and `CudaQwen2Engine`, reusing pre-allocated `GpuScratch` buffers.
2. **Dedicated `#![forbid(unsafe_code)]` crate `crates/ferrum-scheduler` with explicit Sequence DAG (`Queued -> Prefill -> Decode -> Finished/Cancelled/Failed`)**:
   - Enforce legal transitions and absorbing single-terminal outcomes in `Sequence::transition_to`.
   - Give every sequence its own `DeterministicRng` (`Xoshiro256++`) so batching never perturbs seeded sampling streams.
   - Support three selectable modes (`Sequential`, `StaticBatch`, `Continuous`) inside one `ContinuousScheduler` so fixed-trace benchmarks compare policies apples-to-apples over identical engine and KV codepaths.
3. **Decode-first + chunked-prefill-second budgeting, tenant round-robin with starvation aging, and headroom-guarded admission (`crates/ferrum-scheduler/src/scheduler.rs`)**:
   - Enforce hard `max_queue_depth` (explicit `EnqueueError::QueueFull` -> HTTP `503`), `max_active_sequences`, `max_tokens_per_step`, and `prefill_chunk_size`.
   - Reserve `1` token per active decode first to protect streaming TPOT, then fill remaining iteration budget with prefill chunks (`<= prefill_chunk_size`, clamped to remaining KV blocks via `fit_chunk_to_kv_budget`).
   - Alternate admissions across tenants via `tenant_ring` while promoting any request waiting `>= max_wait_iterations_before_boost` iterations.
   - Check `blocks_for_first_chunk + active.len() * decode_block_headroom_per_active <= free + cached_evictable` before admitting (after checking tenant prefix cache hits), deferring cleanly without CPU KV swapping; include a deadlock safety guard that aborts strictly the newest active sequence if simultaneous decode growth exhausts a tiny pool.
   - Sweep cancelled queued and active sequences before every iteration, releasing GPU KV handles strictly behind `CudaEventFence`.
4. **Blocking-idle / try-drain dedicated OS worker in `ferrum-server` (`crates/ferrum-server/src/worker.rs`)**:
   - Upgrade `InferenceWorker::spawn_qwen2` to own `ContinuousQwen2Worker` on one dedicated OS thread: sleeps via `rx.blocking_recv()` when idle (`0%` CPU), drains newly arrived concurrent HTTP jobs via `rx.try_recv()` between iterations, detects closed SSE channels via `sync_closed_receivers()`, fans out UTF-8 safe deltas over per-request bounded channels, and exports 8 `ferrum_scheduler_*` Prometheus metrics on `GET /metrics`.
   - Preserve `InferenceWorker::spawn_with_factory` for deterministic mock timeout/overload/cancellation unit tests.

## Consequences

### Positive
- **Major measured throughput, latency, and SLO goodput wins on RTX 5070 (`Qwen2.5-0.5B-Instruct`, `BF16`)**:
  - Fixed 16-request heterogeneous trace (`benchmarks/results/p06_scheduling_bench.json`): `Continuous` reaches **`433.35 out/s`** (**`3.88x`** vs `Sequential` `111.81 out/s`, **`1.74x`** vs `StaticBatch` `249.08 out/s`), cuts `TTFT p95` **`14.21x`** vs `Sequential` (`2,127.7 ms -> 149.7 ms`) and **`4.06x`** vs `StaticBatch` (`607.3 ms -> 149.7 ms`), and raises SLO goodput (`TTFT <= 500 ms`, `TPOT <= 40 ms`) **`15.50x`** (`1.56 -> 24.24 good req/s`, `100.0%` attainment).
  - Live `ferrum serve` HTTP/SSE sweep (`benchmarks/results/p06_serve_concurrency.json`): scales cleanly from `111.1 out/s` (`C = 1`) -> `219.2 out/s` (`C = 2`, `TTFT p50 = 18.0 ms` vs P04's `285.5 ms`!) -> `380.5 out/s` (`C = 4`) -> **`637.3 out/s`** (`C = 8`, **`5.74x`** scaling, `TTFT p95 = 27.4 ms`, `0.0%` errors, `0` leaked KV blocks).
- **Verified hardware safety and numerical correctness**:
  - `6/6` `compute-sanitizer` runs (`memcheck --leak-check full` & `racecheck`) on `gpu_ops p06`, `qwen2_inference ragged`, and `ferrum_scheduler`: **`0 bytes leaked`**, **`0 errors`**, **`0 hazards`**.
  - `16/16` (`100%`) exact token-for-token greedy parity across `Sequential`, `StaticBatch`, and `Continuous` on real `Qwen2.5-0.5B-Instruct` in `FP32`.

### Negative / Trade-offs
- **Honest per-request TPOT increase under concurrent batching**: Individual stream `TPOT p50` increases from `8.51 ms` (`Sequential`) to `13.48 ms` (`Continuous` on the 16-req trace) and from `8.70 ms` (`C = 1`) to `12.12 ms` (`C = 8`) on live `ferrum serve` because batched GEMMs and ragged attention perform more work per step. Both remain well under the `40 ms` interactive TPOT SLO (`~74–83 tok/s` per stream).
- **BF16 cuBLAS batch non-associativity on near-tie greedy tokens**: Because `BF16` has only `7` mantissa bits and `cublasGemmEx` dispatches different Tensor Core reduction tiles for `M = 1` vs `M = 8` vs `M = 202`, `1/16` requests in `Continuous` and `2/16` in `StaticBatch` flipped a single near-tie token in `BF16` (while `FP32` matched `16/16`). Batch-invariant deterministic reductions remain an interesting research direction, not required for standard serving.
- **Per-step host-to-device metadata upload & non-split-K paged attention**: Uploading compact ragged index arrays (`seq_ids`, `positions`, `block_tables`) and running `Block=(256, 1, 1)` without split-K FlashDecoding or CUDA Graphs leaves further latency headroom on the table for Phase P07.
