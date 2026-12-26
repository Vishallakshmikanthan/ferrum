//! Iteration-level continuous batching scheduler with chunked prefill, fair multi-tenant
//! round-robin admission, starvation prevention aging, cooperative cancellation, and
//! strict token & KV-memory budget enforcement.

use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use ferrum_core::{FerrumError, Result};
use ferrum_engine::{
    BatchedPagedRunner, PagedBatchEntry, SamplingParams, StopReason, sample_next_token,
};
use ferrum_kv::{AllocatorStats, PagedKvManager, PrefixCacheMetrics, PrefixNamespace};

use crate::policy::{EnqueueError, SchedulerConfig, SchedulerMetricsSnapshot, SchedulingMode};
use crate::sequence::{Sequence, SequenceId, SequenceState};

/// Request payload submitted to [`ContinuousScheduler::enqueue`].
#[derive(Debug, Clone)]
pub struct EnqueueRequest {
    /// External caller-supplied request identifier (for example, `chatcmpl-ferrum-1`).
    pub request_id: String,
    /// Tenant isolation key used for both fair round-robin queueing and prefix-cache isolation.
    pub tenant_id: String,
    /// Validated tenant-scoped prefix cache namespace.
    pub namespace: PrefixNamespace,
    /// Tokenized prompt IDs (`1..max_seq_len`).
    pub prompt_tokens: Vec<u32>,
    /// Sampling parameters (`temperature`, `top_k`, `top_p`, `seed`, `max_new_tokens`, EOS).
    pub sampling_params: SamplingParams,
    /// Hard maximum sequence length (`prompt + completion`).
    pub max_seq_len: usize,
    /// Cooperative cancellation flag shared with HTTP/timeout guards.
    pub cancel_flag: Arc<AtomicBool>,
    /// Optional explicit arrival timestamp (defaults to `Instant::now()`).
    pub arrival_time: Option<Instant>,
}

/// Event emitted for one sequence during [`ContinuousScheduler::step`].
#[derive(Debug, Clone)]
pub enum SequenceStepEvent {
    /// Newly sampled output token (from a final prefill chunk or decode step).
    Token {
        /// Zero-based generated token index (`0` = first token).
        step: usize,
        /// Sampled vocabulary token ID.
        token_id: u32,
        /// Whether this token is a model EOS stop token.
        is_eos: bool,
        /// Elapsed milliseconds from sequence arrival to this token.
        elapsed_ms: f64,
    },
    /// Terminal successful completion event (`EOS` or `MaxTokens`).
    Finished {
        /// Exact stop reason.
        stop_reason: StopReason,
        /// Prompt token count.
        prompt_tokens: usize,
        /// Complete generated token ID sequence.
        generated_tokens: Vec<u32>,
        /// Prompt tokens reused from the tenant prefix cache.
        prefix_matched_tokens: usize,
        /// Queue wait delay (`arrival -> admission`) in milliseconds.
        queue_delay_ms: f64,
        /// Time To First Token (`arrival -> first token`) in milliseconds.
        ttft_ms: f64,
        /// Average Time Per Output Token after the first token in milliseconds.
        tpot_ms: f64,
        /// Total end-to-end latency (`arrival -> finished`) in milliseconds.
        e2e_ms: f64,
    },
    /// Terminal cancellation event (queued or active).
    Cancelled {
        /// Time spent waiting in queue before cancellation.
        queue_delay_ms: f64,
    },
    /// Terminal internal/resource failure event.
    Failed {
        /// Human-readable error message.
        message: String,
    },
}

/// Tagged per-sequence event produced by one scheduler iteration.
#[derive(Debug, Clone)]
pub struct StepEvent {
    /// Scheduler sequence ID.
    pub seq_id: SequenceId,
    /// Caller request ID.
    pub request_id: String,
    /// Emitted token or terminal outcome.
    pub event: SequenceStepEvent,
}

/// Iteration-level continuous batching scheduler owning fair multi-tenant queues,
/// active sequences, and [`PagedKvManager`].
#[derive(Debug)]
pub struct ContinuousScheduler {
    config: SchedulerConfig,
    kv_manager: PagedKvManager,
    next_seq_id: u64,
    iteration: u64,
    tenant_queues: BTreeMap<String, VecDeque<Sequence>>,
    tenant_ring: VecDeque<String>,
    queued_count: usize,
    active: BTreeMap<SequenceId, Sequence>,
    metrics: SchedulerMetricsSnapshot,
}

impl ContinuousScheduler {
    /// Creates a validated [`ContinuousScheduler`] owning `kv_manager`.
    pub fn new(config: SchedulerConfig, kv_manager: PagedKvManager) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            config,
            kv_manager,
            next_seq_id: 1,
            iteration: 0,
            tenant_queues: BTreeMap::new(),
            tenant_ring: VecDeque::new(),
            queued_count: 0,
            active: BTreeMap::new(),
            metrics: SchedulerMetricsSnapshot::default(),
        })
    }

    /// Borrows the scheduler configuration.
    pub fn config(&self) -> &SchedulerConfig {
        &self.config
    }

    /// Borrows the underlying [`PagedKvManager`].
    pub fn kv_manager(&self) -> &PagedKvManager {
        &self.kv_manager
    }

    /// Mutably borrows the underlying [`PagedKvManager`] (for fence draining/reclamation checks).
    pub fn kv_manager_mut(&mut self) -> &mut PagedKvManager {
        &mut self.kv_manager
    }

    /// Returns current KV allocator accounting snapshot.
    pub fn allocator_stats(&self) -> AllocatorStats {
        self.kv_manager.allocator_stats()
    }

    /// Returns current prefix cache metrics snapshot.
    pub fn prefix_metrics(&self) -> PrefixCacheMetrics {
        self.kv_manager.prefix_metrics()
    }

    /// Returns live scheduler metrics snapshot.
    pub fn metrics(&self) -> SchedulerMetricsSnapshot {
        let mut snap = self.metrics.clone();
        snap.active_sequences = self.active.len();
        snap.queued_sequences = self.queued_count;
        snap
    }

    /// Returns `true` when there are pending queued OR active sequences to execute.
    pub fn has_pending_work(&self) -> bool {
        self.queued_count > 0 || !self.active.is_empty()
    }

    /// Returns number of sequences currently waiting in the fair queue.
    pub fn queued_len(&self) -> usize {
        self.queued_count
    }

    /// Returns number of concurrently active (`Prefill` + `Decode`) sequences.
    pub fn active_len(&self) -> usize {
        self.active.len()
    }

    /// Enqueues a new request into the bounded fair waiting queue.
    ///
    /// Returns `Err(EnqueueError::QueueFull)` immediately if `queued_len() >= max_queue_depth`,
    /// providing explicit backpressure (`HTTP 503`) without unbounded memory growth.
    pub fn enqueue(
        &mut self,
        req: EnqueueRequest,
    ) -> std::result::Result<SequenceId, EnqueueError> {
        if self.queued_count >= self.config.max_queue_depth {
            self.metrics.rejected_overload_total += 1;
            return Err(EnqueueError::QueueFull {
                queued: self.queued_count,
                max_queue_depth: self.config.max_queue_depth,
            });
        }

        let seq_id = SequenceId(self.next_seq_id);
        let arrival = req.arrival_time.unwrap_or_else(Instant::now);
        let seq = Sequence::new(
            seq_id,
            req.request_id,
            req.tenant_id.clone(),
            req.namespace,
            req.prompt_tokens,
            req.sampling_params,
            req.max_seq_len,
            self.kv_manager.block_size(),
            self.iteration,
            arrival,
            req.cancel_flag,
        )
        .map_err(|err| EnqueueError::InvalidRequest(err.to_string()))?;

        self.next_seq_id += 1;
        let queue = self.tenant_queues.entry(req.tenant_id.clone()).or_default();
        let was_empty = queue.is_empty();
        queue.push_back(seq);
        if was_empty && !self.tenant_ring.iter().any(|t| t == &req.tenant_id) {
            self.tenant_ring.push_back(req.tenant_id);
        }
        self.queued_count += 1;
        Ok(seq_id)
    }

    /// Explicitly marks sequence `seq_id` cancelled (works whether queued or active;
    /// actual KV block release happens cleanly on the next [`ContinuousScheduler::step`] sweep
    /// or immediately if called before `step`).
    pub fn cancel_sequence(&mut self, seq_id: SequenceId) -> bool {
        if let Some(seq) = self.active.get(&seq_id) {
            seq.cancel_flag
                .store(true, std::sync::atomic::Ordering::Release);
            return true;
        }
        for q in self.tenant_queues.values() {
            if let Some(seq) = q.iter().find(|s| s.id == seq_id) {
                seq.cancel_flag
                    .store(true, std::sync::atomic::Ordering::Release);
                return true;
            }
        }
        false
    }

    /// Executes one iteration of the scheduling loop:
    /// 1. Poll GPU completion fences & sweep cancelled queued/active sequences (0 leaks!).
    /// 2. Admit queued sequences according to `SchedulingMode`, Tenant RR fairness,
    ///    starvation aging boost, and strict KV block headroom.
    /// 3. Pack active decode tokens (`1` tok each) + chunked prefill slices (`<= prefill_chunk_size`)
    ///    strictly within `max_tokens_per_step` and physical KV capacity.
    /// 4. Run ONE ragged batched forward pass (`engine.forward_paged_batch`).
    /// 5. Seal completed prefix blocks, sample tokens, transition states, and release KV blocks
    ///    guarded by hardware completion fences for any sequence reaching a terminal state.
    pub fn step<E: BatchedPagedRunner>(
        &mut self,
        engine: &E,
        pool: &mut E::Pool,
    ) -> Result<Vec<StepEvent>> {
        let mut events = Vec::new();
        let _ = self.kv_manager.poll_reclaim()?;

        // 1. Cooperative cancellation sweep (both queued and active sequences!).
        self.sweep_cancelled(engine, pool, &mut events)?;

        // 2. Fair admission within mode, max_active_sequences, and KV block budget.
        self.admit_waiting_sequences(engine, pool, &mut events)?;

        if self.active.is_empty() {
            return Ok(events);
        }

        // 3. Plan one token-budgeted ragged batch (decodes first for smooth TPOT, then chunked prefill).
        let mut remaining_budget = self.config.max_tokens_per_step;
        let mut scheduled: Vec<ScheduledItem> = Vec::with_capacity(self.active.len());

        // 3a. Schedule active Decode sequences (1 token each).
        let decode_ids: Vec<SequenceId> = self
            .active
            .iter()
            .filter(|(_, s)| matches!(s.state, SequenceState::Decode))
            .map(|(&id, _)| id)
            .collect();

        for seq_id in decode_ids {
            if remaining_budget == 0 {
                break;
            }
            let Some(last_tok) = self
                .active
                .get(&seq_id)
                .and_then(|s| s.last_generated_token())
            else {
                continue;
            };
            let seq = self.active.get_mut(&seq_id).expect("seq_id exists");
            match self
                .kv_manager
                .prepare_append_deferred_cow(&mut seq.block_table, 1, true)
            {
                Ok((plan, retired_cow)) => {
                    execute_deferred_cow(
                        engine,
                        pool,
                        &mut self.kv_manager,
                        plan.cow_copy,
                        retired_cow,
                    )?;
                    scheduled.push(ScheduledItem {
                        seq_id,
                        tokens: vec![last_tok],
                        start_pos: plan.start_pos,
                        compute_logits: true,
                        is_prefill_chunk: false,
                    });
                    remaining_budget -= 1;
                }
                Err(FerrumError::OutOfBounds { .. }) => {
                    self.metrics.memory_deferrals_total += 1;
                }
                Err(err) => return Err(err),
            }
        }

        // 3b. Schedule active Prefill sequences in chunks (`<= prefill_chunk_size`, `<= remaining_budget`).
        let prefill_ids: Vec<SequenceId> = self
            .active
            .iter()
            .filter(|(_, s)| matches!(s.state, SequenceState::Prefill))
            .map(|(&id, _)| id)
            .collect();

        for seq_id in prefill_ids {
            if remaining_budget == 0 {
                break;
            }
            let (remaining_prompt, prefill_progress) = {
                let s = self.active.get(&seq_id).expect("seq_id exists");
                (s.remaining_prefill_tokens(), s.prefill_progress)
            };
            if remaining_prompt == 0 {
                continue;
            }
            let desired_chunk = remaining_prompt
                .min(self.config.prefill_chunk_size)
                .min(remaining_budget);

            // Compute largest chunk `<= desired_chunk` that fits currently available KV blocks!
            let current_kv_tokens = self
                .active
                .get(&seq_id)
                .expect("seq_id exists")
                .block_table
                .num_tokens();
            let chunk_len = self.fit_chunk_to_kv_budget(current_kv_tokens, desired_chunk);
            if chunk_len == 0 {
                self.metrics.memory_deferrals_total += 1;
                continue;
            }
            let seq = self.active.get_mut(&seq_id).expect("seq_id exists");

            let (plan, retired_cow) = self.kv_manager.prepare_append_deferred_cow(
                &mut seq.block_table,
                chunk_len,
                true,
            )?;
            execute_deferred_cow(
                engine,
                pool,
                &mut self.kv_manager,
                plan.cow_copy,
                retired_cow,
            )?;

            let slice = seq.prompt_tokens[prefill_progress..prefill_progress + chunk_len].to_vec();
            let is_final_chunk = prefill_progress + chunk_len == seq.prompt_tokens.len();
            scheduled.push(ScheduledItem {
                seq_id,
                tokens: slice,
                start_pos: plan.start_pos,
                compute_logits: is_final_chunk,
                is_prefill_chunk: true,
            });
            remaining_budget -= chunk_len;
        }

        // Deadlock safety guard: if active sequences exist but NONE could allocate even 1 block
        // (for example, multiple active decodes grew simultaneously to exhaust a tiny pool),
        // fail the newest active sequence cleanly to free its KV blocks immediately!
        if scheduled.is_empty() {
            if let Some((&victim_id, _)) = self.active.iter().next_back() {
                self.fail_active_sequence(
                    victim_id,
                    "KV block pool exhausted mid-generation; aborted newest sequence to prevent deadlock"
                        .to_string(),
                    engine,
                    pool,
                    &mut events,
                )?;
            }
            return Ok(events);
        }

        // Record batch/memory high-water marks before forward pass.
        let total_step_tokens: usize = scheduled.iter().map(|it| it.tokens.len()).sum();
        self.iteration += 1;
        self.metrics.iterations_total += 1;
        self.metrics.peak_active_sequences =
            self.metrics.peak_active_sequences.max(self.active.len());
        self.metrics.peak_tokens_per_step =
            self.metrics.peak_tokens_per_step.max(total_step_tokens);
        self.metrics.peak_kv_blocks_allocated = self
            .metrics
            .peak_kv_blocks_allocated
            .max(self.kv_manager.allocator_stats().allocated_blocks);

        // 4. Execute ONE packed ragged forward pass over all scheduled sequences!
        let batch_entries: Vec<PagedBatchEntry<'_>> = scheduled
            .iter()
            .map(|item| {
                let seq = self.active.get(&item.seq_id).expect("scheduled seq active");
                PagedBatchEntry {
                    token_ids: &item.tokens,
                    start_pos: item.start_pos,
                    block_table: &seq.block_table,
                    compute_logits: item.compute_logits,
                }
            })
            .collect();

        let batch_logits = match engine.forward_paged_batch(&batch_entries, pool) {
            Ok(logits) => logits,
            Err(err) => {
                // On unexpected backend failure, fail scheduled sequences cleanly releasing all KV blocks!
                let err_msg = err.to_string();
                for item in &scheduled {
                    if self.active.contains_key(&item.seq_id) {
                        self.fail_active_sequence(
                            item.seq_id,
                            err_msg.clone(),
                            engine,
                            pool,
                            &mut events,
                        )?;
                    }
                }
                return Err(err);
            }
        };

        // 5. Commit chunk progress, seal full prefix blocks, sample tokens, and retire finished seqs.
        let now = Instant::now();
        let mut to_finish: Vec<(SequenceId, StopReason)> = Vec::new();
        let mut to_cancel: Vec<SequenceId> = Vec::new();

        for (item, logits_opt) in scheduled.into_iter().zip(batch_logits) {
            if item.is_prefill_chunk {
                self.metrics.prefill_chunks_executed += 1;
            } else {
                self.metrics.decode_tokens_batched += 1;
            }

            let Some(seq) = self.active.get_mut(&item.seq_id) else {
                continue;
            };

            if item.is_prefill_chunk {
                seq.prefill_progress += item.tokens.len();
                let _ = self.kv_manager.insert_full_prefix_blocks(
                    &seq.namespace,
                    &seq.block_table,
                    &seq.prompt_tokens[..seq.prefill_progress],
                )?;
            }

            if let Some(logits) = logits_opt {
                let next_tok = sample_next_token(&logits, &seq.sampling_params, &mut seq.rng)?;
                if seq.first_token_time.is_none() {
                    seq.first_token_time = Some(now);
                }
                let step_idx = seq.generated_tokens.len();
                let is_eos = seq.sampling_params.is_eos(next_tok);
                seq.generated_tokens.push(next_tok);

                let elapsed_ms = now
                    .saturating_duration_since(seq.arrival_time)
                    .as_secs_f64()
                    * 1_000.0;
                events.push(StepEvent {
                    seq_id: seq.id,
                    request_id: seq.request_id.clone(),
                    event: SequenceStepEvent::Token {
                        step: step_idx,
                        token_id: next_tok,
                        is_eos,
                        elapsed_ms,
                    },
                });

                if is_eos {
                    to_finish.push((seq.id, StopReason::EosToken(next_tok)));
                } else if seq.generated_tokens.len() >= seq.sampling_params.max_new_tokens
                    || seq.total_kv_tokens() >= seq.max_seq_len
                {
                    to_finish.push((seq.id, StopReason::MaxTokens));
                } else if seq.is_cancelled() {
                    to_cancel.push(seq.id);
                } else if matches!(seq.state, SequenceState::Prefill) {
                    seq.transition_to(SequenceState::Decode, now)?;
                }
            } else if seq.is_cancelled() {
                to_cancel.push(seq.id);
            }
        }

        // Release KV blocks guarded by one shared hardware completion fence for all retiring sequences!
        if !to_finish.is_empty() || !to_cancel.is_empty() {
            let fence = engine.record_completion_fence(pool).ok().flatten();

            for (seq_id, stop_reason) in to_finish {
                if let Some(mut seq) = self.active.remove(&seq_id) {
                    seq.transition_to(SequenceState::Finished(stop_reason), now)?;
                    let _ = self
                        .kv_manager
                        .release_sequence(&mut seq.block_table, fence.clone())?;
                    self.metrics.completed_total += 1;
                    events.push(StepEvent {
                        seq_id: seq.id,
                        request_id: seq.request_id.clone(),
                        event: SequenceStepEvent::Finished {
                            stop_reason,
                            prompt_tokens: seq.prompt_tokens.len(),
                            generated_tokens: seq.generated_tokens.clone(),
                            prefix_matched_tokens: seq.prefix_matched_tokens,
                            queue_delay_ms: seq.queue_delay_ms(now),
                            ttft_ms: seq.ttft_ms(),
                            tpot_ms: seq.tpot_ms(),
                            e2e_ms: seq.e2e_ms(),
                        },
                    });
                }
            }

            for seq_id in to_cancel {
                if let Some(mut seq) = self.active.remove(&seq_id) {
                    seq.transition_to(SequenceState::Cancelled, now)?;
                    let _ = self
                        .kv_manager
                        .release_sequence(&mut seq.block_table, fence.clone())?;
                    self.metrics.cancelled_total += 1;
                    events.push(StepEvent {
                        seq_id: seq.id,
                        request_id: seq.request_id.clone(),
                        event: SequenceStepEvent::Cancelled {
                            queue_delay_ms: seq.queue_delay_ms(now),
                        },
                    });
                }
            }
        }

        let _ = self.kv_manager.poll_reclaim()?;
        Ok(events)
    }

    fn sweep_cancelled<E: BatchedPagedRunner>(
        &mut self,
        engine: &E,
        pool: &E::Pool,
        events: &mut Vec<StepEvent>,
    ) -> Result<()> {
        let now = Instant::now();

        // 1. Sweep queued sequences first (they hold 0 KV blocks).
        let mut empty_tenants = Vec::new();
        let mut cancelled_queued_delays = Vec::new();
        for (tenant, queue) in &mut self.tenant_queues {
            let mut kept = VecDeque::with_capacity(queue.len());
            while let Some(mut seq) = queue.pop_front() {
                if seq.is_cancelled() {
                    let qd = seq.queue_delay_ms(now);
                    cancelled_queued_delays.push(qd);
                    seq.transition_to(SequenceState::Cancelled, now)?;
                    self.queued_count -= 1;
                    self.metrics.cancelled_total += 1;
                    events.push(StepEvent {
                        seq_id: seq.id,
                        request_id: seq.request_id.clone(),
                        event: SequenceStepEvent::Cancelled { queue_delay_ms: qd },
                    });
                } else {
                    kept.push_back(seq);
                }
            }
            *queue = kept;
            if queue.is_empty() {
                empty_tenants.push(tenant.clone());
            }
        }
        for qd in cancelled_queued_delays {
            self.record_queue_delay(qd);
        }
        for tenant in empty_tenants {
            self.tenant_queues.remove(&tenant);
            self.tenant_ring.retain(|t| t != &tenant);
        }

        // 2. Sweep active sequences and release all their KV blocks guarded by GPU fence!
        let cancelled_active: Vec<SequenceId> = self
            .active
            .iter()
            .filter(|(_, s)| s.is_cancelled())
            .map(|(&id, _)| id)
            .collect();
        if !cancelled_active.is_empty() {
            let fence = engine.record_completion_fence(pool).ok().flatten();
            for seq_id in cancelled_active {
                if let Some(mut seq) = self.active.remove(&seq_id) {
                    seq.transition_to(SequenceState::Cancelled, now)?;
                    let _ = self
                        .kv_manager
                        .release_sequence(&mut seq.block_table, fence.clone())?;
                    self.metrics.cancelled_total += 1;
                    events.push(StepEvent {
                        seq_id: seq.id,
                        request_id: seq.request_id.clone(),
                        event: SequenceStepEvent::Cancelled {
                            queue_delay_ms: seq.queue_delay_ms(now),
                        },
                    });
                }
            }
        }
        Ok(())
    }

    fn admit_waiting_sequences<E: BatchedPagedRunner>(
        &mut self,
        engine: &E,
        pool: &E::Pool,
        events: &mut Vec<StepEvent>,
    ) -> Result<()> {
        if self.queued_count == 0 {
            return Ok(());
        }

        let max_to_admit = match self.config.mode {
            SchedulingMode::Sequential => {
                if self.active.is_empty() {
                    1
                } else {
                    0
                }
            }
            SchedulingMode::StaticBatch => {
                if self.active.is_empty() {
                    self.config.max_active_sequences
                } else {
                    0
                }
            }
            SchedulingMode::Continuous => self
                .config
                .max_active_sequences
                .saturating_sub(self.active.len()),
        };

        if max_to_admit == 0 {
            return Ok(());
        }

        let block_size = self.kv_manager.block_size();
        let now = Instant::now();

        for _ in 0..max_to_admit {
            let Some((mut candidate, boosted)) = self.pop_next_fair_candidate() else {
                break;
            };

            // Handle immediate 0-token generation edge case cleanly without holding KV blocks.
            if candidate.sampling_params.max_new_tokens == 0 {
                let qd = candidate.queue_delay_ms(now);
                self.record_queue_delay(qd);
                candidate.transition_to(SequenceState::Prefill, now)?;
                candidate.transition_to(SequenceState::Finished(StopReason::MaxTokens), now)?;
                self.metrics.admitted_total += 1;
                self.metrics.completed_total += 1;
                events.push(StepEvent {
                    seq_id: candidate.id,
                    request_id: candidate.request_id.clone(),
                    event: SequenceStepEvent::Finished {
                        stop_reason: StopReason::MaxTokens,
                        prompt_tokens: candidate.prompt_tokens.len(),
                        generated_tokens: Vec::new(),
                        prefix_matched_tokens: 0,
                        queue_delay_ms: qd,
                        ttft_ms: 0.0,
                        tpot_ms: 0.0,
                        e2e_ms: candidate.e2e_ms(),
                    },
                });
                continue;
            }

            // Check prefix cache hit first (reusing cached blocks cuts required fresh blocks!).
            let matched = self
                .kv_manager
                .match_and_acquire_prefix(&candidate.namespace, &candidate.prompt_tokens)?;
            let uncached_tokens = candidate.prompt_tokens.len() - matched.matched_tokens;
            let first_chunk = uncached_tokens.min(self.config.prefill_chunk_size);
            let blocks_for_first_chunk = first_chunk.div_ceil(block_size);

            // Compute hard KV block budget headroom:
            // When other sequences are already active, preserve decode headroom so active streams
            // can continue growing without starving or thrashing!
            let alloc_stats = self.kv_manager.allocator_stats();
            let available_blocks = alloc_stats.free_blocks + alloc_stats.cached_evictable_blocks;
            let decode_reserve = if self.active.is_empty() {
                0
            } else {
                self.active
                    .len()
                    .saturating_mul(self.config.decode_block_headroom_per_active)
            };

            if blocks_for_first_chunk + decode_reserve > available_blocks {
                // Undo prefix acquisition cleanly without leaks!
                let mut tmp_table = matched.block_table;
                let _ = self.kv_manager.release_sequence(&mut tmp_table, None)?;

                // If active is empty and even a single-block first chunk can never fit total pool,
                // fail this sequence explicitly rather than deadlocking forever!
                if self.active.is_empty() && blocks_for_first_chunk > self.kv_manager.total_blocks()
                {
                    let _ = engine.record_completion_fence(pool);
                    let msg = format!(
                        "prompt first chunk requires {blocks_for_first_chunk} KV blocks, exceeding pool capacity {}",
                        self.kv_manager.total_blocks()
                    );
                    candidate.transition_to(SequenceState::Failed(msg.clone()), now)?;
                    self.metrics.failed_total += 1;
                    events.push(StepEvent {
                        seq_id: candidate.id,
                        request_id: candidate.request_id.clone(),
                        event: SequenceStepEvent::Failed { message: msg },
                    });
                    continue;
                }

                // Defer admission: return candidate to the FRONT of its tenant queue!
                self.push_front_candidate(candidate);
                self.metrics.memory_deferrals_total += 1;
                break;
            }

            candidate.block_table = matched.block_table;
            candidate.prefix_matched_blocks = matched.matched_blocks;
            candidate.prefix_matched_tokens = matched.matched_tokens;
            candidate.prefill_progress = matched.matched_tokens;
            candidate.transition_to(SequenceState::Prefill, now)?;
            let qd = candidate.queue_delay_ms(now);
            self.record_queue_delay(qd);
            self.metrics.admitted_total += 1;
            if boosted {
                self.metrics.starvation_boosts_total += 1;
            }
            self.active.insert(candidate.id, candidate);
        }

        Ok(())
    }

    fn fit_chunk_to_kv_budget(&self, current_tokens: usize, desired_chunk: usize) -> usize {
        let block_size = self.kv_manager.block_size();
        let stats = self.kv_manager.allocator_stats();
        let available_blocks = stats.free_blocks + stats.cached_evictable_blocks;
        let free_slots_in_tail = if current_tokens.is_multiple_of(block_size) {
            0
        } else {
            block_size - (current_tokens % block_size)
        };
        let max_tokens_fit = available_blocks
            .saturating_mul(block_size)
            .saturating_add(free_slots_in_tail);
        desired_chunk.min(max_tokens_fit)
    }

    fn pop_next_fair_candidate(&mut self) -> Option<(Sequence, bool)> {
        if self.queued_count == 0 {
            return None;
        }

        // 1. Starvation-prevention check: find oldest waiting sequence exceeding age threshold!
        let mut starving_tenant: Option<(u64, SequenceId, String)> = None;
        for (tenant, q) in &self.tenant_queues {
            if let Some(front) = q.front() {
                let waited = self.iteration.saturating_sub(front.enqueued_at_iteration);
                if waited >= self.config.max_wait_iterations_before_boost {
                    let replace = match &starving_tenant {
                        None => true,
                        Some((best_enq, best_id, _)) => {
                            (front.enqueued_at_iteration, front.id) < (*best_enq, *best_id)
                        }
                    };
                    if replace {
                        starving_tenant =
                            Some((front.enqueued_at_iteration, front.id, tenant.clone()));
                    }
                }
            }
        }
        if let Some((_, _, tenant)) = starving_tenant {
            let seq = self.pop_from_tenant(&tenant)?;
            return Some((seq, true));
        }

        // 2. Global FIFO mode (when fair tenant round-robin is explicitly disabled).
        if !self.config.fair_tenant_round_robin {
            let oldest_tenant = self
                .tenant_queues
                .iter()
                .filter_map(|(t, q)| q.front().map(|s| (s.id, t.clone())))
                .min_by_key(|(id, _)| *id)
                .map(|(_, t)| t)?;
            let seq = self.pop_from_tenant(&oldest_tenant)?;
            return Some((seq, false));
        }

        // 3. Fair Tenant Round-Robin: rotate tenant_ring so no single tenant monopolizes admission!
        while let Some(tenant) = self.tenant_ring.pop_front() {
            if let Some(seq) = self.pop_from_tenant(&tenant) {
                if self
                    .tenant_queues
                    .get(&tenant)
                    .is_some_and(|q| !q.is_empty())
                {
                    self.tenant_ring.push_back(tenant);
                }
                return Some((seq, false));
            }
        }
        None
    }

    fn pop_from_tenant(&mut self, tenant: &str) -> Option<Sequence> {
        let q = self.tenant_queues.get_mut(tenant)?;
        let seq = q.pop_front()?;
        self.queued_count -= 1;
        if q.is_empty() {
            self.tenant_queues.remove(tenant);
            self.tenant_ring.retain(|t| t != tenant);
        }
        Some(seq)
    }

    fn push_front_candidate(&mut self, seq: Sequence) {
        let tenant = seq.tenant_id.clone();
        let q = self.tenant_queues.entry(tenant.clone()).or_default();
        q.push_front(seq);
        if !self.tenant_ring.iter().any(|t| t == &tenant) {
            self.tenant_ring.push_front(tenant);
        }
        self.queued_count += 1;
    }

    fn fail_active_sequence<E: BatchedPagedRunner>(
        &mut self,
        seq_id: SequenceId,
        message: String,
        engine: &E,
        pool: &E::Pool,
        events: &mut Vec<StepEvent>,
    ) -> Result<()> {
        if let Some(mut seq) = self.active.remove(&seq_id) {
            let now = Instant::now();
            let fence = engine.record_completion_fence(pool).ok().flatten();
            let _ = self
                .kv_manager
                .release_sequence(&mut seq.block_table, fence)?;
            seq.transition_to(SequenceState::Failed(message.clone()), now)?;
            self.metrics.failed_total += 1;
            events.push(StepEvent {
                seq_id: seq.id,
                request_id: seq.request_id,
                event: SequenceStepEvent::Failed { message },
            });
        }
        Ok(())
    }

    fn record_queue_delay(&mut self, queue_delay_ms: f64) {
        self.metrics.queue_delay_ms_sum += queue_delay_ms;
        self.metrics.queue_delay_samples += 1;
        if queue_delay_ms > self.metrics.max_queue_delay_ms {
            self.metrics.max_queue_delay_ms = queue_delay_ms;
        }
    }
}

struct ScheduledItem {
    seq_id: SequenceId,
    tokens: Vec<u32>,
    start_pos: usize,
    compute_logits: bool,
    is_prefill_chunk: bool,
}

fn execute_deferred_cow<E: BatchedPagedRunner>(
    engine: &E,
    pool: &mut E::Pool,
    kv_manager: &mut PagedKvManager,
    cow_copy: Option<ferrum_kv::CowCopyAction>,
    retired_cow: Option<ferrum_kv::BlockHandle>,
) -> Result<()> {
    if let Some(cow) = cow_copy {
        let cow_res = engine.apply_cow_copy(pool, cow);
        if let Some(old_src) = retired_cow {
            let cow_fence = engine.record_completion_fence(pool).ok().flatten();
            kv_manager.release_handle(old_src, cow_fence)?;
        }
        cow_res?;
    } else if let Some(old_src) = retired_cow {
        kv_manager.release_handle(old_src, None)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferrum_core::DType;
    use ferrum_engine::CpuQwen2Engine;
    use ferrum_model::fixture::{tiny_test_qwen2_config, write_synthetic_qwen2_checkpoint};
    use ferrum_model::{WeightLoadDType, load_qwen2_weights};
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::Ordering;

    fn temp_dir(tag: &str) -> PathBuf {
        let mut p = std::env::temp_dir();
        p.push(format!(
            "ferrum_sched_{tag}_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        p
    }

    fn make_ns(tenant: &str) -> PrefixNamespace {
        PrefixNamespace::new("test-rev", "base", DType::F32, "cfg-hash", tenant).expect("ns")
    }

    #[test]
    fn continuous_batching_and_chunked_prefill_match_sequential_tokens_exactly() {
        let dir = temp_dir("parity");
        let cfg = tiny_test_qwen2_config();
        write_synthetic_qwen2_checkpoint(&dir, &cfg, DType::F32, 6062).expect("fixture");
        let weights = load_qwen2_weights(&dir, &cfg, WeightLoadDType::F32).expect("weights");
        let engine = CpuQwen2Engine::from_weights(&weights).expect("engine");

        let prompts: Vec<(&str, Vec<u32>, usize)> = vec![
            ("alice", vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], 5),
            ("bob", vec![12, 13, 14, 15], 2), // finishes fast -> opens slot!
            ("carol", vec![1, 2, 3, 4, 20, 21, 22, 23, 24], 4),
            ("alice", vec![1, 2, 3, 4, 25, 26, 27], 3), // reuses alice's prefix block!
        ];

        // 1. Sequential reference
        let mut seq_outputs: BTreeMap<String, Vec<u32>> = BTreeMap::new();
        {
            let mut pool = engine.create_paged_kv_pool(48, 4).expect("pool");
            let kv_mgr = PagedKvManager::new(48, 4).expect("kv");
            let mut sched = ContinuousScheduler::new(
                SchedulerConfig {
                    mode: SchedulingMode::Sequential,
                    max_active_sequences: 1,
                    max_tokens_per_step: 64,
                    prefill_chunk_size: 64,
                    ..SchedulerConfig::default()
                },
                kv_mgr,
            )
            .expect("sched");
            for (i, (tenant, tok, max_new)) in prompts.iter().enumerate() {
                sched
                    .enqueue(EnqueueRequest {
                        request_id: format!("req-{i}"),
                        tenant_id: (*tenant).to_string(),
                        namespace: make_ns(tenant),
                        prompt_tokens: tok.clone(),
                        sampling_params: SamplingParams::greedy(*max_new, vec![999]),
                        max_seq_len: 32,
                        cancel_flag: Arc::new(AtomicBool::new(false)),
                        arrival_time: None,
                    })
                    .expect("enq");
            }
            while sched.has_pending_work() {
                for ev in sched.step(&engine, &mut pool).expect("step") {
                    if let SequenceStepEvent::Finished {
                        generated_tokens, ..
                    } = ev.event
                    {
                        seq_outputs.insert(ev.request_id, generated_tokens);
                    }
                }
            }
            assert_eq!(sched.allocator_stats().allocated_blocks, 0);
            sched.kv_manager().assert_invariants().expect("inv");
        }

        // 2. Continuous Batching + tight Chunked Prefill (`prefill_chunk_size = 4, max_tokens = 9`)!
        let mut cont_outputs: BTreeMap<String, Vec<u32>> = BTreeMap::new();
        {
            let mut pool = engine.create_paged_kv_pool(48, 4).expect("pool");
            let kv_mgr = PagedKvManager::new(48, 4).expect("kv");
            let mut sched = ContinuousScheduler::new(
                SchedulerConfig {
                    mode: SchedulingMode::Continuous,
                    max_active_sequences: 3,
                    max_tokens_per_step: 9,
                    prefill_chunk_size: 4,
                    ..SchedulerConfig::default()
                },
                kv_mgr,
            )
            .expect("sched");
            for (i, (tenant, tok, max_new)) in prompts.iter().enumerate() {
                sched
                    .enqueue(EnqueueRequest {
                        request_id: format!("req-{i}"),
                        tenant_id: (*tenant).to_string(),
                        namespace: make_ns(tenant),
                        prompt_tokens: tok.clone(),
                        sampling_params: SamplingParams::greedy(*max_new, vec![999]),
                        max_seq_len: 32,
                        cancel_flag: Arc::new(AtomicBool::new(false)),
                        arrival_time: None,
                    })
                    .expect("enq");
            }
            while sched.has_pending_work() {
                for ev in sched.step(&engine, &mut pool).expect("step") {
                    if let SequenceStepEvent::Finished {
                        generated_tokens, ..
                    } = ev.event
                    {
                        cont_outputs.insert(ev.request_id, generated_tokens);
                    }
                }
            }
            assert_eq!(
                cont_outputs, seq_outputs,
                "chunked continuous batching must match sequential token-for-token!"
            );
            assert!(sched.metrics().peak_active_sequences >= 3);
            assert!(
                sched.metrics().peak_tokens_per_step <= 9,
                "token budget strictly respected"
            );
            assert!(
                sched.metrics().prefill_chunks_executed >= 6,
                "long prompts split into chunks"
            );
            assert_eq!(sched.allocator_stats().allocated_blocks, 0);
            sched.kv_manager().assert_invariants().expect("inv");
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn enforces_fair_tenant_round_robin_starvation_boost_memory_bounds_overload_and_cancellation() {
        let dir = temp_dir("fair_cancel");
        let cfg = tiny_test_qwen2_config();
        write_synthetic_qwen2_checkpoint(&dir, &cfg, DType::F32, 6063).expect("fixture");
        let weights = load_qwen2_weights(&dir, &cfg, WeightLoadDType::F32).expect("weights");
        let engine = CpuQwen2Engine::from_weights(&weights).expect("engine");

        // Tight pool (`10` blocks, `B = 4`) + bounded queue (`max_queue_depth = 5`) + `max_active = 2`!
        let mut pool = engine.create_paged_kv_pool(10, 4).expect("pool");
        let kv_mgr = PagedKvManager::new(10, 4).expect("kv");
        let mut sched = ContinuousScheduler::new(
            SchedulerConfig {
                mode: SchedulingMode::Continuous,
                max_queue_depth: 5,
                max_active_sequences: 2,
                max_tokens_per_step: 16,
                prefill_chunk_size: 4,
                decode_block_headroom_per_active: 1,
                max_wait_iterations_before_boost: 3,
                fair_tenant_round_robin: true,
            },
            kv_mgr,
        )
        .expect("sched");

        // Tenant A floods 3 requests, Tenant B submits 1, Tenant C submits 1 (to be cancelled while queued!).
        let cancel_a_mid = Arc::new(AtomicBool::new(false));
        let cancel_c_queued = Arc::new(AtomicBool::new(false));

        let _id_a1 = sched
            .enqueue(EnqueueRequest {
                request_id: "a-1".to_string(),
                tenant_id: "tenant-a".to_string(),
                namespace: make_ns("tenant-a"),
                prompt_tokens: vec![1, 2, 3, 4, 5, 6],
                sampling_params: SamplingParams::greedy(6, vec![999]),
                max_seq_len: 20,
                cancel_flag: Arc::clone(&cancel_a_mid),
                arrival_time: None,
            })
            .expect("a1");
        let _id_a2 = sched
            .enqueue(EnqueueRequest {
                request_id: "a-2".to_string(),
                tenant_id: "tenant-a".to_string(),
                namespace: make_ns("tenant-a"),
                prompt_tokens: vec![7, 8, 9, 10],
                sampling_params: SamplingParams::greedy(3, vec![999]),
                max_seq_len: 20,
                cancel_flag: Arc::new(AtomicBool::new(false)),
                arrival_time: None,
            })
            .expect("a2");
        let _id_a3 = sched
            .enqueue(EnqueueRequest {
                request_id: "a-3".to_string(),
                tenant_id: "tenant-a".to_string(),
                namespace: make_ns("tenant-a"),
                prompt_tokens: vec![11, 12, 13, 14],
                sampling_params: SamplingParams::greedy(3, vec![999]),
                max_seq_len: 20,
                cancel_flag: Arc::new(AtomicBool::new(false)),
                arrival_time: None,
            })
            .expect("a3");
        let _id_b1 = sched
            .enqueue(EnqueueRequest {
                request_id: "b-1".to_string(),
                tenant_id: "tenant-b".to_string(),
                namespace: make_ns("tenant-b"),
                prompt_tokens: vec![15, 16, 17, 18],
                sampling_params: SamplingParams::greedy(3, vec![999]),
                max_seq_len: 20,
                cancel_flag: Arc::new(AtomicBool::new(false)),
                arrival_time: None,
            })
            .expect("b1");
        let _id_c1 = sched
            .enqueue(EnqueueRequest {
                request_id: "c-1".to_string(),
                tenant_id: "tenant-c".to_string(),
                namespace: make_ns("tenant-c"),
                prompt_tokens: vec![19, 20, 21, 22],
                sampling_params: SamplingParams::greedy(3, vec![999]),
                max_seq_len: 20,
                cancel_flag: Arc::clone(&cancel_c_queued),
                arrival_time: None,
            })
            .expect("c1");

        // 6th enqueue MUST fail immediately with QueueFull overload backpressure!
        let overload = sched.enqueue(EnqueueRequest {
            request_id: "overflow".to_string(),
            tenant_id: "tenant-d".to_string(),
            namespace: make_ns("tenant-d"),
            prompt_tokens: vec![1, 2],
            sampling_params: SamplingParams::greedy(2, vec![999]),
            max_seq_len: 20,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            arrival_time: None,
        });
        assert!(matches!(overload, Err(EnqueueError::QueueFull { .. })));

        // Step 1: Tenant RR admits `a-1` AND `b-1` (Tenant B jumps ahead of `a-2` & `a-3`!).
        let ev1 = sched.step(&engine, &mut pool).expect("step 1");
        let active_reqs: Vec<String> = sched
            .active
            .values()
            .map(|s| s.request_id.clone())
            .collect();
        assert!(
            active_reqs.contains(&"a-1".to_string()) && active_reqs.contains(&"b-1".to_string()),
            "fair tenant RR must admit tenant-b alongside tenant-a, got {active_reqs:?}"
        );
        let _ = ev1;

        // Cancel BOTH `a-1` (active mid-chunked-prefill!) and `c-1` (still queued!).
        cancel_a_mid.store(true, Ordering::Release);
        cancel_c_queued.store(true, Ordering::Release);

        let mut terminal_counts: BTreeMap<String, usize> = BTreeMap::new();
        let mut cancelled_reqs = Vec::new();
        while sched.has_pending_work() {
            for ev in sched.step(&engine, &mut pool).expect("step") {
                match ev.event {
                    SequenceStepEvent::Finished { .. } | SequenceStepEvent::Failed { .. } => {
                        *terminal_counts.entry(ev.request_id).or_default() += 1;
                    }
                    SequenceStepEvent::Cancelled { .. } => {
                        cancelled_reqs.push(ev.request_id.clone());
                        *terminal_counts.entry(ev.request_id).or_default() += 1;
                    }
                    SequenceStepEvent::Token { .. } => {}
                }
            }
            sched.kv_manager().assert_invariants().expect("step inv");
        }

        // Every accepted request reached EXACTLY ONE terminal outcome!
        assert_eq!(terminal_counts.len(), 5);
        for (req, cnt) in &terminal_counts {
            assert_eq!(*cnt, 1, "request {req} had {cnt} terminal events");
        }
        assert!(cancelled_reqs.contains(&"a-1".to_string()));
        assert!(cancelled_reqs.contains(&"c-1".to_string()));
        assert_eq!(sched.metrics().rejected_overload_total, 1);
        assert!(
            sched.metrics().peak_kv_blocks_allocated <= 10,
            "must never exceed configured KV pool budget"
        );
        assert_eq!(
            sched.allocator_stats().allocated_blocks,
            0,
            "zero KV blocks may leak after completion + cancellation"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn starvation_aging_boosts_long_waiting_request_and_cuda_continuous_matches_cpu() {
        let dir = temp_dir("starvation_cuda");
        let cfg = tiny_test_qwen2_config();
        write_synthetic_qwen2_checkpoint(&dir, &cfg, DType::F32, 6065).expect("fixture");
        let weights = load_qwen2_weights(&dir, &cfg, WeightLoadDType::F32).expect("weights");
        let cpu = CpuQwen2Engine::from_weights(&weights).expect("cpu engine");

        // Starvation boost check: max_active = 1, max_wait_iterations_before_boost = 2.
        // Enqueue 3 requests; while req-0 runs 4 iterations, req-1 waits >= 2 iterations -> MUST trigger boost!
        let mut pool = cpu.create_paged_kv_pool(32, 4).expect("pool");
        let kv_mgr = PagedKvManager::new(32, 4).expect("kv");
        let mut sched = ContinuousScheduler::new(
            SchedulerConfig {
                mode: SchedulingMode::Continuous,
                max_queue_depth: 8,
                max_active_sequences: 1,
                max_tokens_per_step: 16,
                prefill_chunk_size: 4,
                max_wait_iterations_before_boost: 2,
                fair_tenant_round_robin: true,
                ..SchedulerConfig::default()
            },
            kv_mgr,
        )
        .expect("sched");

        for (i, tenant) in ["t0", "t1", "t2"].iter().enumerate() {
            sched
                .enqueue(EnqueueRequest {
                    request_id: format!("s-{i}"),
                    tenant_id: (*tenant).to_string(),
                    namespace: make_ns(tenant),
                    prompt_tokens: vec![1, 2, 3, 4, 5],
                    sampling_params: SamplingParams::greedy(4, vec![999]),
                    max_seq_len: 20,
                    cancel_flag: Arc::new(AtomicBool::new(false)),
                    arrival_time: None,
                })
                .expect("enq");
        }

        let mut cpu_tokens = BTreeMap::new();
        while sched.has_pending_work() {
            for ev in sched.step(&cpu, &mut pool).expect("step") {
                if let SequenceStepEvent::Finished {
                    generated_tokens, ..
                } = ev.event
                {
                    cpu_tokens.insert(ev.request_id, generated_tokens);
                }
            }
        }
        assert!(
            sched.metrics().starvation_boosts_total >= 1,
            "expected starvation aging boost to fire, got {:?}",
            sched.metrics()
        );
        assert!(sched.metrics().queue_delay_samples == 3);
        assert_eq!(sched.allocator_stats().allocated_blocks, 0);

        #[cfg(feature = "cuda")]
        {
            use ferrum_engine::CudaQwen2Engine;
            let gpu = CudaQwen2Engine::from_weights(&weights, 0, DType::F32).expect("gpu");
            let mut g_pool = gpu.create_paged_kv_pool(32, 4).expect("g_pool");
            let g_kv = PagedKvManager::new(32, 4).expect("g_kv");
            let mut g_sched = ContinuousScheduler::new(
                SchedulerConfig {
                    mode: SchedulingMode::Continuous,
                    max_queue_depth: 8,
                    max_active_sequences: 3,
                    max_tokens_per_step: 10,
                    prefill_chunk_size: 3,
                    ..SchedulerConfig::default()
                },
                g_kv,
            )
            .expect("g_sched");

            for (i, tenant) in ["t0", "t1", "t2"].iter().enumerate() {
                g_sched
                    .enqueue(EnqueueRequest {
                        request_id: format!("s-{i}"),
                        tenant_id: (*tenant).to_string(),
                        namespace: make_ns(tenant),
                        prompt_tokens: vec![1, 2, 3, 4, 5],
                        sampling_params: SamplingParams::greedy(4, vec![999]),
                        max_seq_len: 20,
                        cancel_flag: Arc::new(AtomicBool::new(false)),
                        arrival_time: None,
                    })
                    .expect("enq gpu");
            }

            let mut gpu_tokens = BTreeMap::new();
            while g_sched.has_pending_work() {
                for ev in g_sched.step(&gpu, &mut g_pool).expect("gpu step") {
                    if let SequenceStepEvent::Finished {
                        generated_tokens, ..
                    } = ev.event
                    {
                        gpu_tokens.insert(ev.request_id, generated_tokens);
                    }
                }
            }
            let _ = g_sched
                .kv_manager_mut()
                .wait_and_reclaim_all()
                .expect("reclaim");
            assert_eq!(
                gpu_tokens, cpu_tokens,
                "GPU chunked continuous batching must match CPU reference token-for-token!"
            );
            assert_eq!(g_sched.allocator_stats().allocated_blocks, 0);
            g_sched.kv_manager().assert_invariants().expect("gpu inv");
        }

        let _ = fs::remove_dir_all(&dir);
    }
}
