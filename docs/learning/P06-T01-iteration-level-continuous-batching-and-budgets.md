# P06-T01: Iteration-Level Continuous Batching, Sequence State Machine, and Bounded Budgets
Status: verified

## What problem does this solve?

In Phases P04 and P05, `ferrum-server` ran one dedicated inference worker thread executing **one request sequentially to completion**. Even though P05's paged KV pool fits `170` concurrent sequences inside `512 MiB` of VRAM, our live P04/P05 `ferrum bench` measurements exposed two crippling serving bottlenecks:

1. **Head-of-line FIFO queueing delay**: At concurrency `C = 2`, the second request waited `285–346 ms` in the FIFO queue before prefill even started, simply waiting for request `1` to emit all `24–32` decode tokens.
2. **Severe GPU compute underutilization during decode**: Autoregressive decode for a single request (`M = 1`) reads `~942 MiB` of `Qwen2.5-0.5B-Instruct` BF16 weights through `cuBLAS GemmEx` to produce just **1** token vector. Batching `B = 8` variable-length decode requests into a single packed matrix `[8, hidden] @ W^T` reads those exact same `942 MiB` of weights **once** while producing `8` tokens simultaneously!
3. **Why static batching also fails**: Naive static batching groups `B` requests together and holds admission closed until the *longest* request hits EOS. Short requests finish early and leave batch slots idle while newly arrived requests wait outside the batch.

Solving this matters to AI infrastructure because **iteration-level continuous batching** (Orca / vLLM) is the core scheduling loop of modern LLM serving: after **every single forward iteration**, finished or cancelled sequences immediately release their KV blocks and batch slots, and waiting requests are admitted on the very next iteration under strict token and KV-memory budgets.

## Prerequisites and glossary

Read [P05-T02](P05-T02-block-allocator-tables-cow-and-event-reclaim.md), [P05-T03](P05-T03-paged-attention-kernel-and-engine-integration.md), [P05-T04](P05-T04-tenant-prefix-cache-lru-eviction-and-metrics.md), and [GLOSSARY.md](GLOSSARY.md) first.

| Term | Acronym | Plain definition |
| :--- | :--- | :--- |
| Continuous Batching | — | Iteration-level scheduling that inserts newly arrived requests and removes finished or cancelled requests between individual Transformer forward steps rather than waiting for an entire batch to finish. |
| Iteration-Level Scheduling | — | Scheduling granularity where one scheduler tick builds a packed token batch across active sequences, executes one Transformer forward pass, samples next tokens, and updates sequence states. |
| Packed (Ragged) Batching | — | Flattening variable-length token slices from $N$ active sequences into a single contiguous `[T_batch, hidden]` activation matrix with zero padding tokens, using per-token metadata `(token_seq_ids, token_positions)` and CSR block tables inside paged attention. |
| Sequence State Machine | — | Strict lifecycle per request (`Queued -> Prefill -> Decode -> Finished | Cancelled | Failed`) guaranteeing exactly one terminal outcome and deterministic KV resource release on every exit path. |
| Token Budget | `max_tokens_per_step` | Hard upper bound on total packed tokens processed in one forward iteration across all prefill chunks and decode steps, bounding per-step latency and scratch VRAM. |

## Worked example (small numbers)

Suppose `max_active_sequences = 3`, `max_tokens_per_step = 32`, `block_size = 4`, and 4 requests arrive:

- **Req A** (`t = 0`, `10` prompt tokens, stops after `2` output tokens)
- **Req B** (`t = 0`, `6` prompt tokens, stops after `5` output tokens)
- **Req C** (`t = 0`, `8` prompt tokens, stops after `3` output tokens)
- **Req D** (`t = 1 step`, `6` prompt tokens, stops after `2` output tokens)

Compare **Static Batching** vs **Continuous Batching**:
- **Static Batching (`B = 3`)**: Admits `{A, B, C}` at step `0`. Req A finishes at step `2` and Req C finishes at step `3`, yet **Req D cannot enter until step `5`** when Req B finishes! Slots sit idle for `3 + 2 = 5` sequence-steps.
- **Continuous Batching**:
  - **Step 0**: Packs `A(10) + B(6) + C(8) = 24 <= 32` tokens -> ONE batched forward pass emits the first token for A, B, and C simultaneously!
  - **Step 1**: Decodes `A(1) + B(1) + C(1) = 3` tokens -> Req A finishes on step `1`, transitions `Decode -> Finished`, and frees its `3` KV blocks immediately.
  - **Step 2**: Immediately admits **Req D** (`6` prompt tokens) right alongside active decodes `B(1)` and `C(1)` (`T_batch = 8 <= 32`)! Req D finishes at step `3` instead of step `7`, cutting TTFT and E2E latency dramatically while amortizing GPU weight reads across all active requests.

## Architecture and data flow

```mermaid
flowchart TD
  subgraph Sched["crates/ferrum-scheduler (#![forbid(unsafe_code)])"]
    SM["Sequence & SequenceState<br/>Queued -> Prefill -> Decode -> Finished/Cancelled/Failed"]
    CS["ContinuousScheduler::step()<br/>1. Sweep cancels & poll fences<br/>2. Admit queued reqs within max_active & KV budget<br/>3. Build token-budgeted ragged StepBatch"]
    KV["PagedKvManager (ferrum-kv)<br/>physical block pool + prefix cache"]
  end
  subgraph Engine["crates/ferrum-engine (#![forbid(unsafe_code)])"]
    Batch["BatchedPagedRunner::forward_paged_batch()<br/>Packed [T_batch, hidden] -> cuBLAS GemmEx + selective LM head"]
  end
  subgraph CUDA["kernels/cuda/paged_attention.cu + ferrum-cuda"]
    W["ferrum_paged_kv_write_ragged_*<br/>Scatter T_batch K/V across N seq CSR block tables"]
    A["ferrum_paged_gqa_attention_ragged_*<br/>Grid=(T_batch, H_q), variable attended_len = pos+1"]
    G["ferrum_gather_rows_*<br/>Gather only emitting rows before LM head GEMM"]
  end

  SM --> CS
  CS <--> KV
  CS --> Batch
  Batch --> W --> A --> G
```

## Implementation steps and code walkthrough

### 1. Ragged Batched Paged CUDA Kernels ([`kernels/cuda/paged_attention.cu`](../../kernels/cuda/paged_attention.cu), lines `485-899`)
Added three typed (`F32`, `F16`, `Bf16`, FP32 accumulation) C ABI kernels compiled into native `sm_120` CUBIN:
- **`ferrum_paged_kv_write_ragged_{f32,f16,bf16}` (`paged_attention.cu:490-619`)**:
  1-D thread mapping over `num_kv_heads * total_tokens * head_dim`. For packed token `t`, looks up `seq_i = token_seq_ids[t]`, `pos = token_positions[t]`, translates `logical_blk = pos / block_size` through CSR `(flat_block_tables, bt_offsets[seq_i], bt_lens[seq_i])`, and scatters both `k_src` and `v_src` into `k_pool` / `v_pool` across all $N$ active sequences in **one** kernel launch per layer.
- **`ferrum_paged_gqa_attention_ragged_{f32,f16,bf16}` (`paged_attention.cu:634-836`)**:
  - **Grid / Block**: `Grid = (total_tokens, h_q, 1)`, `Block = (256, 1, 1)`.
  - **Variable causal length per token**: Block `(t, hq)` reads `seq_i = token_seq_ids[t]` and `q_pos = token_positions[t]`, sets `attended_len = q_pos + 1`, and runs the exact 3-barrier race-free online softmax tile loop (`TILE_K = 256`, `3,200 B` static SMEM + `2 * D * 4 B` dynamic SMEM) over `flat_block_tables[bt_offsets[seq_i] + k_pos / block_size]`. Because `attended_len = q_pos + 1` works uniformly for every token, mixed chunked-prefill tokens and variable-length decode tokens execute simultaneously in one launch!
- **`ferrum_gather_rows_{f32,f16,bf16}` (`paged_attention.cu:844-899`)**:
  Extracts only the `num_logits` rows (`row_indices`) that need vocabulary logits from `norm[total_tokens, hidden]` into `last_hidden[num_logits, hidden]`, avoiding wasted `[151,936]` LM-head GEMMs on intermediate prefill tokens.

### 2. Host-Validated Rust FFI Wrappers ([`crates/ferrum-cuda/src/kernels.rs`](../../crates/ferrum-cuda/src/kernels.rs))
- `RaggedPagedKvMeta<'a>` (`kernels.rs:95`, re-exported in [`crates/ferrum-cuda/src/lib.rs:29`](../../crates/ferrum-cuda/src/lib.rs)) bundles the 5 CSR metadata `DeviceBuffer<u32>` slices.
- `validate_ragged_meta` (`kernels.rs:2129`), `paged_kv_write_ragged` (`kernels.rs:1785`), `paged_gqa_attention_ragged` (`kernels.rs:1896`), and `gather_rows` (`kernels.rs:2049`) check matching dtypes, CSR array lengths, positive dimensions, GQA divisibility, grid limits, and shared-memory caps before every `unsafe { launch_kernel(...) }`.

### 3. Zero-`unsafe` Batched Paged Engine (`crates/ferrum-engine`)
- `PagedBatchEntry<'a>` & `trait BatchedPagedRunner: PagedBackendRunner` ([`crates/ferrum-engine/src/generate.rs:306-347`](../../crates/ferrum-engine/src/generate.rs)): return `Vec<Option<Vec<f32>>>` (`Some(logits)` when `compute_logits == true`, `None` for intermediate prefill chunks).
- `CpuQwen2Engine::forward_paged_batch` ([`crates/ferrum-engine/src/forward_cpu.rs:370-687`](../../crates/ferrum-engine/src/forward_cpu.rs)) and `CudaQwen2Engine::forward_paged_batch` ([`crates/ferrum-engine/src/forward_cuda.rs:681-1111`](../../crates/ferrum-engine/src/forward_cuda.rs)):
  Host-validate every entry, token ID, position, and physical block ID before uploading CSR buffers; pack all active tokens into `[total_tokens, hidden]` so every `cuBLAS GemmEx` (`Q`, `K`, `V`, `O`, `gate`, `up`, `down`) reads Transformer weights **once** across the entire batch; skip the LM head entirely when `num_logits == 0` (synchronizing the stream cleanly before dropping temporary GPU metadata buffers).

### 4. Strict Sequence State Machine & Bounded Scheduler (`crates/ferrum-scheduler`, `#![forbid(unsafe_code)]`)
- [`crates/ferrum-scheduler/src/sequence.rs`](../../crates/ferrum-scheduler/src/sequence.rs):
  - `SequenceState` (`sequence.rs:24`) enforces the legal DAG `Queued -> Prefill -> Decode -> Finished | Cancelled | Failed` via `can_transition_to()` (`sequence.rs:46`) and `transition_to()` (`sequence.rs:172`), making post-terminal transitions impossible.
  - `Sequence` (`sequence.rs:71`) tracks per-sequence `DeterministicRng` (so batching never perturbs sampling seeds!), `BlockTable`, `prefill_progress`, `arrival_time`, `admitted_time`, `first_token_time`, `finished_time`, and `cancel_flag`.
- [`crates/ferrum-scheduler/src/policy.rs`](../../crates/ferrum-scheduler/src/policy.rs):
  - `SchedulingMode` (`Sequential`, `StaticBatch`, `Continuous`), validated `SchedulerConfig` (`max_queue_depth`, `max_active_sequences`, `max_tokens_per_step`, `prefill_chunk_size`, `decode_block_headroom_per_active`), `EnqueueError::QueueFull`, and `SchedulerMetricsSnapshot`.
- [`crates/ferrum-scheduler/src/scheduler.rs`](../../crates/ferrum-scheduler/src/scheduler.rs):
  - `ContinuousScheduler::step` (`scheduler.rs:248`) executes the 5-stage iteration loop: (1) poll fences & sweep cancellations, (2) admit waiting requests within mode/active/KV headroom, (3) pack decodes (`1` tok) + prefill chunks (`<= prefill_chunk_size`) within `max_tokens_per_step`, (4) run ONE `forward_paged_batch`, and (5) seal full prefix blocks, sample tokens, transition states, and release KV blocks guarded by one shared `CudaEventFence`.

## Why this design? Alternatives and trade-offs

- **Zero-padding ragged packed `[T_batch, hidden]` vs padded `[B, max_len, hidden]`**: Avoids wasted FLOPs on padding tokens when mixing `1`-token decodes with `64`-token prefill chunks in the exact same `cuBLAS GemmEx` pass, at the tiny cost of uploading 5 compact `u32` CSR metadata arrays per iteration.
- **Selective `gather_rows` + LM head skip**: On intermediate prefill chunks (`compute_logits == false`), skipping `[num_logits, 896] @ [151936, 896]^T` saves `~136M` multiply-adds per skipped token and cuts D2H transfer bytes.
- **Per-sequence `DeterministicRng`**: Storing an independent `Xoshiro256++` RNG inside every `Sequence` guarantees reproducible outputs regardless of batch composition or arrival jitter.

## Safety, complexity and memory costs

- **Unsafe boundary**: `ferrum-scheduler`, `ferrum-engine`, `ferrum-kv`, `ferrum-server`, and `ferrum-cli` all enforce `#![forbid(unsafe_code)]`; only 3 host-validated `launch_kernel` calls live in `ferrum-cuda/src/kernels.rs`.
- **Complexity per iteration**:
  - Host CSR packing & scheduling: $O(T_{\text{batch}} + \sum \text{blocks}_i)$ (microseconds on CPU).
  - GPU weight reads per iteration: $O(|W|)$ **independent of batch size $B$** — amortizing `942 MiB` BF16 weight reads across up to `max_active_sequences` concurrent streams!
  - GPU attention: $O(\sum_{t=0}^{T_{\text{batch}}-1} H_q \cdot (\text{pos}_t + 1) \cdot D)$.
- **Common bugs prevented**:
  1. Post-terminal double-completion or double-release of KV blocks -> prevented by absorbing `SequenceState::is_terminal()` and `active.remove(&seq_id)` atomicity.
  2. Cross-sequence KV contamination in ragged attention -> prevented by strict `token_seq_ids[t]` -> CSR `bt_offsets[seq_i]` indirection and tested with `999.0` poisoned pool slots.
  3. Deadlock when all active decodes exhaust a tiny KV pool simultaneously -> prevented by aborting the newest active sequence cleanly (`fail_active_sequence`) to release blocks immediately if `scheduled.is_empty()`.

## Commands and actual test results

Environment: Windows 11 Build 26300, RTX 5070 Laptop GPU (`sm_120`), `rustc 1.101.0`, `nvcc 13.5.79`, `compute-sanitizer 2026.4.0.0`.

```powershell
# 1. Ragged batched CUDA kernel differential test (mixed chunked prefill + multi-tile decode, F32/F16/BF16)
cargo test -p ferrum-cuda --features cuda --test gpu_ops --locked -- p06
# 2. CPU + CUDA ragged batched Qwen2 engine parity test
cargo test -p ferrum-engine --features cuda --test qwen2_inference --locked -- ragged
# 3. Scheduler CPU + CUDA unit & parity tests
cargo test -p ferrum-scheduler --features cuda --locked
# 4. Hardware memory & race verification (6 compute-sanitizer passes across all 3 binaries)
compute-sanitizer --tool memcheck --leak-check full <gpu_ops.exe> p06 --nocapture
compute-sanitizer --tool racecheck <gpu_ops.exe> p06 --nocapture
compute-sanitizer --tool memcheck --leak-check full <qwen2_inference.exe> ragged --nocapture
compute-sanitizer --tool racecheck <qwen2_inference.exe> ragged --nocapture
compute-sanitizer --tool memcheck --leak-check full <ferrum_scheduler.exe> starvation_aging --nocapture
compute-sanitizer --tool racecheck <ferrum_scheduler.exe> starvation_aging --nocapture
```

Actual results (recorded 2026-12-26):
- `gpu_ops p06`: **`1 passed; 0 failed`** (`0.18s`).
- `qwen2_inference ragged`: **`1 passed; 0 failed`** (`1.30s`, CPU FP32 `< 1e-5`, GPU FP32 `< 1e-4`, GPU BF16 `< 2.5e-2`).
- `ferrum-scheduler` (CPU & CUDA): **`5 passed; 0 failed`** (`0.02s` CPU / `0.30s` CUDA).
- **All 6 `compute-sanitizer` runs (`memcheck --leak-check full` & `racecheck` × 3 binaries)**:
  - **`0 bytes leaked in 0 allocations`**, **`0 errors`**, **`0 hazards displayed (0 errors, 0 warnings)`**!

## Failures and debugging notes

- **Rust borrow-checker split in `scheduler.rs`**: Calling `self.fit_chunk_to_kv_budget(seq, desired_chunk)` while holding `&mut Sequence` from `self.active.get_mut(&seq_id)` conflicted with borrowing `&self.kv_manager`. Remedy: read `current_kv_tokens` first, call `fit_chunk_to_kv_budget(current_kv_tokens, desired_chunk)`, and borrow `self.active.get_mut` afterward. Same clean split applied when recording queue delays inside `sweep_cancelled`.

## Interview questions and answers

### Questions
1. Why does continuous batching dramatically improve GPU throughput during autoregressive decode compared to sequential execution?
2. How does ragged packed batching (`[T_batch, hidden]`) avoid padding waste when combining 1-token decodes and 64-token prefill chunks in the same iteration?
3. Why does `ferrum_paged_gqa_attention_ragged_*` work identically for both decode tokens and chunked prefill tokens without separate kernels?
4. What does `ferrum_gather_rows_*` optimize at the end of a batched forward pass?
5. Why must each `Sequence` own its own `DeterministicRng` instead of sharing one RNG inside `ContinuousScheduler`?

### Answers
1. Single-sequence decode (`M = 1`) is severely memory-bandwidth bound: the GPU reads all `~942 MiB` of BF16 model weights just to compute one token. Packing `B` decode tokens into `[B, hidden]` lets `cuBLAS GemmEx` read those weights once and reuse them across all `B` sequences in Tensor Core registers/SRAM.
2. Instead of padding short 1-token decodes up to 64 columns (wasting `98.4%` compute), ragged batching concatenates every active token back-to-back in `[T_batch, hidden]` and passes lightweight 1-D `u32` CSR metadata (`token_seq_ids`, `token_positions`, `flat_block_tables`, `bt_offsets`, `bt_lens`) strictly to KV write and paged attention.
3. Because every packed token `t` carries its own `seq_i = token_seq_ids[t]` and `q_pos = token_positions[t]`, setting `attended_len = q_pos + 1` enforces the exact causal mask whether token `t` is the 5th token of a prefill chunk (`attended_len = 5`) or the 270th decode token (`attended_len = 270`).
4. Intermediate prefill chunks do not emit a sampled token (`compute_logits == false`), and even final prefill chunks only need logits for their *last* token. Gathering only emitting rows avoids multiplying non-emitting rows by the massive `[151,936, 896]` LM head matrix and avoids transferring unneeded logits back to host RAM.
5. With a shared scheduler RNG, the random draws consumed by Sequence A would depend on how many other concurrent sequences happened to be co-batched with it, breaking seed reproducibility. Per-sequence `DeterministicRng` ensures identical outputs for a given `(prompt, seed)` regardless of batching.

## Hands-on exercise

1. Inspect `crates/ferrum-engine/tests/qwen2_inference.rs` (`ragged_batched_paged_forward_matches_single_seq_on_cpu_and_cuda`) and trace how `flat_block_tables`, `bt_offsets`, and `bt_lens` encode the 3 sequences in Step 2.
2. Run `cargo test -p ferrum-scheduler --features cuda -- --nocapture` and verify all 5 scheduler tests pass on your GPU.

## Sources and next step

- Orca: A Distributed Serving System for Transformer-Based Generative Models (Yu et al., OSDI 2022)
- vLLM PagedAttention (Kwon et al., SOSP 2023): https://arxiv.org/abs/2309.06180
- `IMPLEMENTATION.md` Sections 3, 4, and 5 (P06-T01)
- Next step: [P06-T02](P06-T02-chunked-prefill-fair-queueing-cancellation-and-backpressure.md) — Chunked prefill, fair multi-tenant queueing, starvation aging boost, cancellation, overload backpressure, and `ferrum-server` concurrent integration.
