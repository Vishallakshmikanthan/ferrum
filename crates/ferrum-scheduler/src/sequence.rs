//! Strict per-request sequence state machine (`IMPLEMENTATION.md` Section 4).
//!
//! Lifecycle DAG:
//!   `Queued -> Prefill -> Decode -> Finished(StopReason)`
//!   Any non-terminal state may transition to `Cancelled` or `Failed(String)`.
//!   Terminal states (`Finished`, `Cancelled`, `Failed`) are absorbing: every request
//!   reaches **exactly one** terminal outcome and releases its KV resources on all paths.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use ferrum_core::{FerrumError, Result};
use ferrum_engine::{DeterministicRng, SamplingParams, StopReason};
use ferrum_kv::{BlockTable, PrefixNamespace};
use serde::{Deserialize, Serialize};

/// Monotonic unique identifier assigned to every accepted sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SequenceId(pub u64);

/// Explicit request lifecycle state machine enforcing a single terminal outcome.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SequenceState {
    /// Waiting in the fair admission queue (`block_table` empty, zero KV blocks held).
    Queued,
    /// Actively prefilling prompt tokens in one or more chunks (`prefill_progress < prompt.len()`).
    Prefill,
    /// Autoregressively decoding 1 token per scheduled iteration.
    Decode,
    /// Completed normally via EOS token or `max_new_tokens` / `max_seq_len` limit.
    Finished(StopReason),
    /// Aborted early via cooperative cancellation flag (client disconnect or timeout).
    Cancelled,
    /// Terminated due to a runtime or resource error.
    Failed(String),
}

impl SequenceState {
    /// Returns `true` if this state is absorbing (`Finished`, `Cancelled`, or `Failed`).
    pub fn is_terminal(&self) -> bool {
        matches!(self, Self::Finished(_) | Self::Cancelled | Self::Failed(_))
    }

    /// Returns `true` if the transition `self -> next` is legal in the sequence state machine.
    pub fn can_transition_to(&self, next: &Self) -> bool {
        if self.is_terminal() {
            return false;
        }
        matches!(
            (self, next),
            (
                Self::Queued,
                Self::Prefill | Self::Cancelled | Self::Failed(_)
            ) | (
                Self::Prefill,
                Self::Prefill
                    | Self::Decode
                    | Self::Finished(_)
                    | Self::Cancelled
                    | Self::Failed(_),
            ) | (
                Self::Decode,
                Self::Decode | Self::Finished(_) | Self::Cancelled | Self::Failed(_),
            )
        )
    }
}

/// Complete host-side state of one inference request managed by [`crate::ContinuousScheduler`].
#[derive(Debug)]
pub struct Sequence {
    /// Monotonic scheduler sequence ID.
    pub id: SequenceId,
    /// External request identifier (for example, `chatcmpl-ferrum-1`).
    pub request_id: String,
    /// Tenant identifier used for fair round-robin queueing and prefix-cache isolation.
    pub tenant_id: String,
    /// Full prefix-cache namespace (`model_revision`, `adapter`, `dtype`, `tok_hash`, `tenant_id`).
    pub namespace: PrefixNamespace,
    /// Tokenized prompt IDs.
    pub prompt_tokens: Vec<u32>,
    /// Autoregressively generated output token IDs so far.
    pub generated_tokens: Vec<u32>,
    /// Number of prompt tokens whose KV states are already populated in `block_table`.
    pub prefill_progress: usize,
    /// Number of prompt tokens reused from the tenant prefix cache at admission.
    pub prefix_matched_tokens: usize,
    /// Number of full prefix blocks reused at admission.
    pub prefix_matched_blocks: usize,
    /// Logical-to-physical KV block mapping owned by this sequence while active.
    pub block_table: BlockTable,
    /// Sampling hyperparameters (`temperature`, `top_k`, `top_p`, `seed`, `max_new_tokens`, EOS).
    pub sampling_params: SamplingParams,
    /// Per-sequence deterministic PRNG (`Xoshiro256++`) so batching never perturbs sampling!
    pub rng: DeterministicRng,
    /// Current lifecycle state.
    pub state: SequenceState,
    /// Hard maximum sequence length (`prompt + completion`).
    pub max_seq_len: usize,
    /// Scheduler iteration counter when this sequence was enqueued (for starvation aging).
    pub enqueued_at_iteration: u64,
    /// Wall-clock arrival timestamp.
    pub arrival_time: Instant,
    /// Wall-clock admission timestamp (`Queued -> Prefill`).
    pub admitted_time: Option<Instant>,
    /// Wall-clock timestamp when the first generated token was sampled.
    pub first_token_time: Option<Instant>,
    /// Wall-clock timestamp when the sequence reached its terminal state.
    pub finished_time: Option<Instant>,
    /// Cooperative cancellation flag shared with HTTP/timeout guards.
    pub cancel_flag: Arc<AtomicBool>,
}

impl Sequence {
    /// Creates a validated [`Sequence`] in `SequenceState::Queued` with an empty `BlockTable`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        id: SequenceId,
        request_id: String,
        tenant_id: String,
        namespace: PrefixNamespace,
        prompt_tokens: Vec<u32>,
        sampling_params: SamplingParams,
        max_seq_len: usize,
        block_size: usize,
        enqueued_at_iteration: u64,
        arrival_time: Instant,
        cancel_flag: Arc<AtomicBool>,
    ) -> Result<Self> {
        namespace.validate()?;
        sampling_params.validate()?;
        if prompt_tokens.is_empty() {
            return Err(FerrumError::invalid_input(
                "sequence requires at least one prompt token",
            ));
        }
        if max_seq_len == 0 || prompt_tokens.len() >= max_seq_len {
            return Err(FerrumError::OutOfBounds {
                message: format!(
                    "prompt length ({}) must be strictly less than max_seq_len ({max_seq_len})",
                    prompt_tokens.len()
                ),
            });
        }
        let rng = DeterministicRng::from_seed(sampling_params.seed);
        let block_table = BlockTable::new(block_size)?;
        Ok(Self {
            id,
            request_id,
            tenant_id,
            namespace,
            prompt_tokens,
            generated_tokens: Vec::with_capacity(sampling_params.max_new_tokens),
            prefill_progress: 0,
            prefix_matched_tokens: 0,
            prefix_matched_blocks: 0,
            block_table,
            sampling_params,
            rng,
            state: SequenceState::Queued,
            max_seq_len,
            enqueued_at_iteration,
            arrival_time,
            admitted_time: None,
            first_token_time: None,
            finished_time: None,
            cancel_flag,
        })
    }

    /// Transitions `self.state -> next`, rejecting illegal or post-terminal transitions.
    pub fn transition_to(&mut self, next: SequenceState, now: Instant) -> Result<()> {
        if !self.state.can_transition_to(&next) {
            return Err(FerrumError::Internal {
                message: format!(
                    "illegal sequence {:?} state transition: {:?} -> {:?}",
                    self.id, self.state, next
                ),
            });
        }
        if matches!(self.state, SequenceState::Queued) && matches!(next, SequenceState::Prefill) {
            self.admitted_time = Some(now);
        }
        if next.is_terminal() {
            self.finished_time = Some(now);
        }
        self.state = next;
        Ok(())
    }

    /// Returns `true` if the cooperative cancellation flag has been signaled.
    pub fn is_cancelled(&self) -> bool {
        self.cancel_flag.load(Ordering::Acquire)
    }

    /// Returns `true` if the sequence has reached its single absorbing terminal state.
    pub fn is_terminal(&self) -> bool {
        self.state.is_terminal()
    }

    /// Remaining unprefilled prompt tokens (`0` once prefill completes).
    pub fn remaining_prefill_tokens(&self) -> usize {
        self.prompt_tokens
            .len()
            .saturating_sub(self.prefill_progress)
    }

    /// Total tokens currently stored in KV cache (`block_table.num_tokens()`).
    pub fn total_kv_tokens(&self) -> usize {
        self.block_table.num_tokens()
    }

    /// Most recently generated token ID (input for the next decode step).
    pub fn last_generated_token(&self) -> Option<u32> {
        self.generated_tokens.last().copied()
    }

    /// Measured queue wait delay in milliseconds (`arrival_time -> admitted_time` or `now`).
    pub fn queue_delay_ms(&self, fallback_now: Instant) -> f64 {
        let end = self.admitted_time.unwrap_or(fallback_now);
        end.saturating_duration_since(self.arrival_time)
            .as_secs_f64()
            * 1_000.0
    }

    /// Measured Time To First Token (`arrival_time -> first_token_time`) in milliseconds.
    pub fn ttft_ms(&self) -> f64 {
        self.first_token_time.map_or(0.0, |t| {
            t.saturating_duration_since(self.arrival_time).as_secs_f64() * 1_000.0
        })
    }

    /// Measured Time Per Output Token after the first token (`(finished - first) / (gen - 1)`).
    pub fn tpot_ms(&self) -> f64 {
        let decode_tokens = self.generated_tokens.len().saturating_sub(1);
        if decode_tokens == 0 {
            return 0.0;
        }
        match (self.first_token_time, self.finished_time) {
            (Some(t0), Some(t1)) => {
                (t1.saturating_duration_since(t0).as_secs_f64() * 1_000.0) / (decode_tokens as f64)
            }
            _ => 0.0,
        }
    }

    /// End-to-end request latency (`arrival_time -> finished_time`) in milliseconds.
    pub fn e2e_ms(&self) -> f64 {
        self.finished_time.map_or(0.0, |t| {
            t.saturating_duration_since(self.arrival_time).as_secs_f64() * 1_000.0
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferrum_core::DType;

    fn test_ns() -> PrefixNamespace {
        PrefixNamespace::new("rev", "base", DType::F32, "hash", "alice").expect("ns")
    }

    #[test]
    fn enforces_sequence_state_machine_and_single_terminal_outcome() {
        let now = Instant::now();
        let mut seq = Sequence::new(
            SequenceId(1),
            "req-1".to_string(),
            "alice".to_string(),
            test_ns(),
            vec![1, 2, 3, 4],
            SamplingParams::greedy(8, vec![99]),
            32,
            4,
            0,
            now,
            Arc::new(AtomicBool::new(false)),
        )
        .expect("seq");

        // Cannot jump Queued -> Decode directly.
        assert!(seq.transition_to(SequenceState::Decode, now).is_err());

        // Legal path: Queued -> Prefill -> Decode -> Finished(MaxTokens).
        seq.transition_to(SequenceState::Prefill, now)
            .expect("queued -> prefill");
        assert!(seq.admitted_time.is_some());
        seq.transition_to(SequenceState::Decode, now)
            .expect("prefill -> decode");
        seq.transition_to(SequenceState::Finished(StopReason::MaxTokens), now)
            .expect("decode -> finished");
        assert!(seq.is_terminal());

        // Terminal state is strictly absorbing (exactly one terminal outcome!).
        assert!(seq.transition_to(SequenceState::Cancelled, now).is_err());
        assert!(seq.transition_to(SequenceState::Decode, now).is_err());
        assert!(
            seq.transition_to(SequenceState::Failed("err".to_string()), now)
                .is_err()
        );
    }
}
