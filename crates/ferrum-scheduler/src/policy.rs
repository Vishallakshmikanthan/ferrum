//! Scheduling policies, bounded admission/token/memory budgets, and scheduler telemetry.

use std::fmt;

use ferrum_core::{FerrumError, Result};
use serde::{Deserialize, Serialize};

/// Scheduling discipline executed by [`crate::ContinuousScheduler`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SchedulingMode {
    /// Baseline: run at most 1 sequence to completion before admitting the next (P04/P05 behavior).
    Sequential,
    /// Baseline: admit up to `max_active_sequences` into one static batch and hold admission
    /// closed until EVERY sequence in that batch finishes.
    StaticBatch,
    /// Flagship P06 mode: iteration-level continuous batching + chunked prefill, admitting
    /// waiting requests between iterations as soon as slots and KV blocks become available.
    Continuous,
}

impl fmt::Display for SchedulingMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Sequential => write!(f, "sequential"),
            Self::StaticBatch => write!(f, "static_batch"),
            Self::Continuous => write!(f, "continuous"),
        }
    }
}

/// Validated budgets and fairness parameters for [`crate::ContinuousScheduler`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SchedulerConfig {
    /// Active scheduling strategy (`Sequential`, `StaticBatch`, or `Continuous`).
    pub mode: SchedulingMode,
    /// Maximum number of waiting requests held in the bounded admission queue (`503` when full).
    pub max_queue_depth: usize,
    /// Maximum number of concurrently active (`Prefill` + `Decode`) sequences.
    pub max_active_sequences: usize,
    /// Hard token budget per forward iteration across all prefill chunks and decode tokens.
    pub max_tokens_per_step: usize,
    /// Maximum prefill tokens scheduled for one sequence in a single iteration (chunked prefill).
    pub prefill_chunk_size: usize,
    /// Reserved KV block headroom per already-active sequence before admitting a new sequence.
    pub decode_block_headroom_per_active: usize,
    /// Number of scheduler iterations a queued request may wait before receiving starvation-boost
    /// priority ahead of younger requests.
    pub max_wait_iterations_before_boost: u64,
    /// Whether to serve distinct tenants in round-robin order (`true` prevents tenant monopolization).
    pub fair_tenant_round_robin: bool,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            mode: SchedulingMode::Continuous,
            max_queue_depth: 64,
            max_active_sequences: 8,
            max_tokens_per_step: 256,
            prefill_chunk_size: 64,
            decode_block_headroom_per_active: 1,
            max_wait_iterations_before_boost: 8,
            fair_tenant_round_robin: true,
        }
    }
}

impl SchedulerConfig {
    /// Validates every budget and fairness invariant before constructing a scheduler.
    pub fn validate(&self) -> Result<()> {
        if self.max_queue_depth == 0 {
            return Err(FerrumError::invalid_input("max_queue_depth must be > 0"));
        }
        if self.max_active_sequences == 0 {
            return Err(FerrumError::invalid_input(
                "max_active_sequences must be > 0",
            ));
        }
        if self.max_tokens_per_step == 0 {
            return Err(FerrumError::invalid_input(
                "max_tokens_per_step must be > 0",
            ));
        }
        if self.prefill_chunk_size == 0 {
            return Err(FerrumError::invalid_input("prefill_chunk_size must be > 0"));
        }
        if self.prefill_chunk_size > self.max_tokens_per_step {
            return Err(FerrumError::invalid_input(format!(
                "prefill_chunk_size ({}) cannot exceed max_tokens_per_step ({})",
                self.prefill_chunk_size, self.max_tokens_per_step
            )));
        }
        Ok(())
    }
}

/// Typed admission rejection error returned by [`crate::ContinuousScheduler::enqueue`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EnqueueError {
    /// Bounded waiting queue is saturated (maps directly to HTTP `503 Service Unavailable`).
    QueueFull {
        /// Current queued request count.
        queued: usize,
        /// Configured hard queue limit.
        max_queue_depth: usize,
    },
    /// Request failed validation (empty prompt, exceeds `max_seq_len`, invalid sampling params).
    InvalidRequest(String),
}

impl fmt::Display for EnqueueError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::QueueFull {
                queued,
                max_queue_depth,
            } => write!(
                f,
                "scheduler queue overloaded: {queued}/{max_queue_depth} requests waiting"
            ),
            Self::InvalidRequest(msg) => write!(f, "invalid scheduler request: {msg}"),
        }
    }
}

impl std::error::Error for EnqueueError {}

/// Live accounting and latency snapshot exported by [`crate::ContinuousScheduler`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SchedulerMetricsSnapshot {
    /// Total batched forward iterations executed.
    pub iterations_total: u64,
    /// Total requests admitted from waiting queue into active execution.
    pub admitted_total: u64,
    /// Total enqueue attempts rejected due to bounded queue saturation (`503` backpressure).
    pub rejected_overload_total: u64,
    /// Total sequences terminated via cancellation (queued or active).
    pub cancelled_total: u64,
    /// Total sequences completed normally (`EOS` or `MaxTokens`).
    pub completed_total: u64,
    /// Total sequences terminated with an internal/resource failure.
    pub failed_total: u64,
    /// Number of admission attempts deferred because KV block headroom was temporarily tight.
    pub memory_deferrals_total: u64,
    /// Number of times a long-waiting request received starvation-prevention aging boost.
    pub starvation_boosts_total: u64,
    /// Cumulative prefill chunks executed across all iterations.
    pub prefill_chunks_executed: u64,
    /// Cumulative single-token decode evaluations executed inside batched iterations.
    pub decode_tokens_batched: u64,
    /// Currently active (`Prefill` + `Decode`) sequences.
    pub active_sequences: usize,
    /// Currently waiting sequences in the fair admission queue.
    pub queued_sequences: usize,
    /// High-water mark of concurrently active sequences observed.
    pub peak_active_sequences: usize,
    /// High-water mark of packed tokens executed in a single forward iteration.
    pub peak_tokens_per_step: usize,
    /// High-water mark of KV physical blocks simultaneously allocated.
    pub peak_kv_blocks_allocated: usize,
    /// Sum of observed queue wait delays in milliseconds across admitted/cancelled sequences.
    pub queue_delay_ms_sum: f64,
    /// Number of queue wait delay samples recorded.
    pub queue_delay_samples: u64,
    /// Worst observed queue wait delay in milliseconds.
    pub max_queue_delay_ms: f64,
}

impl SchedulerMetricsSnapshot {
    /// Mean queue delay in milliseconds (`0.0` if no samples recorded yet).
    pub fn mean_queue_delay_ms(&self) -> f64 {
        if self.queue_delay_samples == 0 {
            0.0
        } else {
            self.queue_delay_ms_sum / (self.queue_delay_samples as f64)
        }
    }
}
