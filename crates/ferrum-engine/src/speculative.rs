//! Speculative decoding: exact greedy verification, mathematically exact distribution-preserving
//! stochastic rejection sampling (with normalized residual distribution), KV cache rollback
//! (contiguous & paged), and adaptive draft length control (Phases P08-T03 & P08-T04).
//!
//! 100% safe Rust (`#![forbid(unsafe_code)]`).
//!
//! **Strict labeling contract (`IMPLEMENTATION.md` Section 5 P08-T03)**:
//! - [`SpeculativeMode::Greedy`] verifies argmax tokens against the target model and guarantees
//!   exact greedy token equivalence (it is explicitly NOT distribution-preserving sampling).
//! - [`SpeculativeMode::StochasticRejection`] implements Leviathan et al. (2023) / Chen et al.
//!   (2023) rejection sampling: accept `x ~ q` with probability `min(1, p(x) / q(x))`, and on
//!   rejection sample from `norm(max(0, p - q))`, preserving the exact target marginal `p(x)`.

use std::time::Instant;

use ferrum_core::{FerrumError, Result};
#[cfg(feature = "cuda")]
use ferrum_kv::{BlockAllocator, BlockTable, SharedFence};
use serde::{Deserialize, Serialize};

use crate::forward_cpu::CpuQwen2Engine;
use crate::kv_cache::CpuKvCache;
use crate::quant_cpu::QuantizedCpuQwen2Engine;
use crate::sampling::{DeterministicRng, StopReason};

#[cfg(feature = "cuda")]
use crate::forward_cuda::CudaQwen2Engine;
#[cfg(feature = "cuda")]
use crate::kv_cache::GpuKvCache;
#[cfg(feature = "cuda")]
use crate::paged_kv::GpuPagedKvPool;
#[cfg(feature = "cuda")]
use crate::quant_cuda::QuantizedCudaQwen2Engine;

/// Explicit speculative verification mode — strictly separates greedy-only verification
/// from distribution-preserving stochastic rejection sampling.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum SpeculativeMode {
    /// Deterministic argmax verification (`d_i == argmax(p_{i-1})`).
    ///
    /// Guarantees greedy token parity with baseline target decoding, NOT stochastic
    /// distribution preservation.
    Greedy,
    /// Mathematically exact distribution-preserving stochastic rejection sampling with
    /// normalized residual distribution `norm(max(0, p - q))`.
    StochasticRejection {
        /// Sampling temperature (`> 0.0`).
        temperature: f32,
        /// Optional top-k truncation (`0` disables top-k).
        top_k: usize,
        /// Optional nucleus top-p truncation in `(0.0, 1.0]` (`1.0` disables top-p).
        top_p: f32,
    },
}

impl SpeculativeMode {
    /// Validates mode hyperparameters.
    pub fn validate(&self) -> Result<()> {
        match *self {
            Self::Greedy => Ok(()),
            Self::StochasticRejection {
                temperature, top_p, ..
            } => {
                if !temperature.is_finite() || temperature <= 0.0 {
                    return Err(FerrumError::invalid_input(format!(
                        "StochasticRejection requires finite temperature > 0.0, got {temperature}"
                    )));
                }
                if !top_p.is_finite() || top_p <= 0.0 || top_p > 1.0 {
                    return Err(FerrumError::invalid_input(format!(
                        "StochasticRejection requires top_p in (0.0, 1.0], got {top_p}"
                    )));
                }
                Ok(())
            }
        }
    }
}

/// Configuration for closed-loop adaptive draft length control (Phase P08-T04).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AdaptiveDraftConfig {
    /// Minimum speculative lookahead `K` (`>= 1` unless `allow_bypass_zero` is enabled).
    pub min_k: usize,
    /// Maximum speculative lookahead `K` (`>= min_k`).
    pub max_k: usize,
    /// Initial draft length before EMA telemetry warms up.
    pub initial_k: usize,
    /// EMA smoothing factor in `(0.0, 1.0]` (higher reacts faster to regime shifts).
    pub ema_alpha: f64,
    /// If `true`, permits temporarily stepping down to `K = 0` (direct target decode) when
    /// observed acceptance falls below break-even.
    pub allow_bypass_zero: bool,
}

impl Default for AdaptiveDraftConfig {
    fn default() -> Self {
        Self {
            min_k: 1,
            max_k: 6,
            initial_k: 4,
            ema_alpha: 0.30,
            allow_bypass_zero: false,
        }
    }
}

impl AdaptiveDraftConfig {
    /// Validates bounds and smoothing coefficient.
    pub fn validate(&self) -> Result<()> {
        if self.min_k == 0 && !self.allow_bypass_zero {
            return Err(FerrumError::invalid_input(
                "AdaptiveDraftConfig min_k must be >= 1 unless allow_bypass_zero is true",
            ));
        }
        if self.max_k < self.min_k.max(1) {
            return Err(FerrumError::invalid_input(format!(
                "AdaptiveDraftConfig max_k ({}) must be >= max(min_k, 1)",
                self.max_k
            )));
        }
        if !self.ema_alpha.is_finite() || self.ema_alpha <= 0.0 || self.ema_alpha > 1.0 {
            return Err(FerrumError::invalid_input(format!(
                "AdaptiveDraftConfig ema_alpha must be in (0.0, 1.0], got {}",
                self.ema_alpha
            )));
        }
        Ok(())
    }
}

/// Strategy choosing the draft lookahead `K` before each speculative cycle.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum DraftLengthPolicy {
    /// Constant draft lookahead `K >= 1`.
    Fixed(usize),
    /// Closed-loop throughput-maximizing adaptive lookahead based on acceptance & measured latency.
    Adaptive(AdaptiveDraftConfig),
}

/// Closed-loop adaptive lookahead controller tracking acceptance rate and draft/verify latencies.
#[derive(Debug, Clone)]
pub struct AdaptiveDraftController {
    cfg: AdaptiveDraftConfig,
    ema_acceptance: f64,
    ema_draft_ms_per_tok: f64,
    ema_verify_base_ms: f64,
    ema_verify_slope_ms: f64,
    observed_rounds: usize,
    current_k: usize,
}

impl AdaptiveDraftController {
    /// Initializes controller with neutral priors until real rounds are observed.
    pub fn new(cfg: AdaptiveDraftConfig) -> Result<Self> {
        cfg.validate()?;
        let initial = cfg.initial_k.clamp(cfg.min_k.max(1), cfg.max_k);
        Ok(Self {
            cfg,
            ema_acceptance: 0.70,
            ema_draft_ms_per_tok: 1.0,
            ema_verify_base_ms: 4.0,
            ema_verify_slope_ms: 0.10,
            observed_rounds: 0,
            current_k: initial,
        })
    }

    /// Expected tokens emitted per cycle under i.i.d. acceptance probability `alpha`:
    /// `E[tau(K)] = (1 - alpha^(K+1)) / (1 - alpha)` (or `K + 1` when `alpha -> 1`).
    pub fn expected_tokens_per_round(alpha: f64, k: usize) -> f64 {
        let a = alpha.clamp(0.0, 1.0);
        if (1.0 - a).abs() < 1e-9 {
            (k + 1) as f64
        } else {
            (1.0 - a.powi((k + 1) as i32)) / (1.0 - a)
        }
    }

    /// Returns the draft length `K` chosen for the next speculative cycle.
    pub fn select_k(&self) -> usize {
        self.current_k
    }

    /// Current smoothed acceptance rate estimate in `[0.0, 1.0]`.
    pub fn ema_acceptance(&self) -> f64 {
        self.ema_acceptance
    }

    /// Updates EMA acceptance and timing models from a completed round and recomputes optimal `K*`.
    pub fn observe_round(
        &mut self,
        proposed_k: usize,
        accepted: usize,
        draft_ms: f64,
        verify_ms: f64,
    ) {
        let w = if self.observed_rounds == 0 {
            1.0
        } else {
            self.cfg.ema_alpha
        };
        if proposed_k > 0 {
            let round_acc = (accepted as f64) / (proposed_k as f64);
            let d_per_tok = (draft_ms / (proposed_k as f64)).max(1e-4);
            let est_base = (verify_ms - self.ema_verify_slope_ms * (proposed_k as f64)).max(0.05);
            self.ema_acceptance = (1.0 - w) * self.ema_acceptance + w * round_acc;
            self.ema_draft_ms_per_tok = (1.0 - w) * self.ema_draft_ms_per_tok + w * d_per_tok;
            self.ema_verify_base_ms = (1.0 - w) * self.ema_verify_base_ms + w * est_base;
            self.observed_rounds += 1;
        }

        // Evaluate expected throughput `E[tau(K)] / (K * t_d + t_v(K))` over every candidate K.
        let mut best_k = self.cfg.min_k.max(1);
        let mut best_rate = f64::NEG_INFINITY;
        let k_start = if self.cfg.allow_bypass_zero {
            0
        } else {
            self.cfg.min_k.max(1)
        };
        for k in k_start..=self.cfg.max_k {
            let exp_tok = Self::expected_tokens_per_round(self.ema_acceptance, k);
            let cost_ms = (k as f64) * self.ema_draft_ms_per_tok
                + self.ema_verify_base_ms
                + (k as f64) * self.ema_verify_slope_ms;
            let rate = exp_tok / cost_ms.max(1e-6);
            if rate > best_rate {
                best_rate = rate;
                best_k = k;
            }
        }
        self.current_k = best_k;
    }
}

/// Complete configuration for a speculative decoding generation call.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeculativeConfig {
    /// Greedy exact verification vs distribution-preserving stochastic rejection sampling.
    pub mode: SpeculativeMode,
    /// Fixed or adaptive draft length policy.
    pub draft_policy: DraftLengthPolicy,
    /// Maximum new tokens to emit.
    pub max_new_tokens: usize,
    /// Deterministic PRNG seed (used in `StochasticRejection`).
    pub seed: u64,
    /// Vocabulary EOS stop IDs.
    pub eos_token_ids: Vec<u32>,
}

/// Auditable per-run telemetry returned by [`generate_speculative`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SpeculativeStats {
    /// Number of target verification cycles executed.
    pub rounds: usize,
    /// Total speculative tokens proposed by the draft model.
    pub total_draft_proposed: usize,
    /// Total speculative tokens accepted by the target model.
    pub total_draft_accepted: usize,
    /// Empirical acceptance rate (`total_draft_accepted / total_draft_proposed`).
    pub acceptance_rate: f64,
    /// Number of free bonus tokens emitted when all `K` draft tokens were accepted.
    pub bonus_tokens: usize,
    /// Number of target rejection/correction events.
    pub rejection_events: usize,
    /// Number of times KV caches were rolled back (`target_len < current_len`).
    pub kv_rollback_events: usize,
    /// Total physical paged KV blocks reclaimed specifically by rollbacks (`0` for contiguous caches).
    pub paged_blocks_freed_on_rollback: usize,
    /// Mean committed tokens per target verification round.
    pub mean_tokens_per_round: f64,
    /// Total wall-clock time spent in initial prompt prefill (both models), in ms.
    pub prefill_ms: f64,
    /// Total wall-clock time spent inside draft proposal calls, in ms.
    pub draft_ms: f64,
    /// Total wall-clock time spent inside target verification calls, in ms.
    pub target_verify_ms: f64,
    /// Total decode-loop wall-clock time (after prefill), in ms.
    pub decode_wall_ms: f64,
    /// Effective decode throughput (`generated_tokens / (decode_wall_ms / 1000)`).
    pub decode_tok_per_sec: f64,
    /// Trace of draft lookahead `K` chosen on each round (demonstrates adaptive behavior).
    pub draft_k_history: Vec<usize>,
}

/// Output of a speculative generation run.
#[derive(Debug, Clone)]
pub struct SpeculativeResult {
    /// Generated continuation token IDs (excluding prompt).
    pub generated_tokens: Vec<u32>,
    /// Terminal stopping condition.
    pub stop_reason: StopReason,
    /// Detailed acceptance, rollback, and latency breakdown.
    pub stats: SpeculativeStats,
}

/// Minimal stateful inference backend contract for draft and target models in speculative decoding.
///
/// Supports contiguous CPU, quantized CPU, contiguous CUDA, paged CUDA, and quantized paged CUDA
/// models uniformly without leaking CUDA or KV details into the speculative verification loop.
pub trait SpeculativeBackend {
    /// Vocabulary size (`vocab_size`); draft and target MUST match identically.
    fn vocab_size(&self) -> usize;
    /// Current number of committed tokens resident in this backend's KV cache.
    fn kv_len(&self) -> usize;
    /// Appends `token_ids` into the KV cache and returns ONLY the final token's `[vocab_size]` logits.
    fn forward_last_logits(&mut self, token_ids: &[u32]) -> Result<Vec<f32>>;
    /// Appends `token_ids` into the KV cache and returns ALL `[token_ids.len() * vocab_size]` logits.
    fn forward_all_logits(&mut self, token_ids: &[u32]) -> Result<Vec<f32>>;
    /// Rolls back the KV cache to `target_len` (`<= self.kv_len()`), returning the count of
    /// physical KV blocks freed (`0` for contiguous caches).
    fn rollback_kv(&mut self, target_len: usize) -> Result<usize>;
}

/// Returns deterministic argmax token ID (lowest ID wins exact ties; rejects NaN logits).
pub fn argmax_logits(logits: &[f32]) -> Result<u32> {
    if logits.is_empty() {
        return Err(FerrumError::invalid_input(
            "argmax_logits requires non-empty logits",
        ));
    }
    let mut best_idx = 0usize;
    let mut best_val = logits[0];
    if best_val.is_nan() {
        return Err(FerrumError::invalid_input("NaN logit at index 0"));
    }
    for (idx, &val) in logits.iter().enumerate().skip(1) {
        if val.is_nan() {
            return Err(FerrumError::invalid_input(format!(
                "NaN logit at index {idx}"
            )));
        }
        if val > best_val {
            best_val = val;
            best_idx = idx;
        }
    }
    u32::try_from(best_idx).map_err(|_| FerrumError::Overflow {
        context: "argmax vocab index u32",
    })
}

/// Converts unnormalized `logits` into an exact normalized FP64 probability vector over
/// `0..logits.len()` after applying temperature scaling, optional `top_k`, and optional `top_p`.
///
/// Filtered-out tokens have exact probability `0.0`.
pub fn compute_filtered_probs(
    logits: &[f32],
    temperature: f32,
    top_k: usize,
    top_p: f32,
) -> Result<Vec<f64>> {
    if logits.is_empty() {
        return Err(FerrumError::invalid_input(
            "compute_filtered_probs requires non-empty logits",
        ));
    }
    if !temperature.is_finite() || temperature <= 0.0 {
        return Err(FerrumError::invalid_input(format!(
            "temperature must be finite and > 0, got {temperature}"
        )));
    }
    let inv_t = 1.0_f64 / f64::from(temperature);
    let mut max_s = f64::NEG_INFINITY;
    for (i, &z) in logits.iter().enumerate() {
        if z.is_nan() {
            return Err(FerrumError::invalid_input(format!("NaN logit at {i}")));
        }
        let s = f64::from(z) * inv_t;
        if s > max_s {
            max_s = s;
        }
    }

    // Fast path when neither top_k nor top_p truncates the vocabulary.
    let use_top_k = top_k > 0 && top_k < logits.len();
    let use_top_p = top_p < 1.0;
    if !use_top_k && !use_top_p {
        let mut probs = vec![0.0_f64; logits.len()];
        let mut sum = 0.0_f64;
        for (dst, &z) in probs.iter_mut().zip(logits.iter()) {
            let e = (f64::from(z) * inv_t - max_s).exp();
            *dst = e;
            sum += e;
        }
        let inv_sum = 1.0_f64 / sum;
        for p in &mut probs {
            *p *= inv_sum;
        }
        return Ok(probs);
    }

    let mut pairs: Vec<(usize, f64)> = logits
        .iter()
        .enumerate()
        .map(|(i, &z)| (i, f64::from(z) * inv_t))
        .collect();
    let order =
        |a: &(usize, f64), b: &(usize, f64)| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0));
    if use_top_k {
        // O(V) partition: the order is total (index breaks ties), so the kept set is deterministic.
        pairs.select_nth_unstable_by(top_k - 1, order);
        pairs.truncate(top_k);
    }
    pairs.sort_by(order);

    let top_max = pairs[0].1;
    let mut sum_exp = 0.0_f64;
    for (_, v) in &mut pairs {
        *v = (*v - top_max).exp();
        sum_exp += *v;
    }
    let inv_sum = 1.0_f64 / sum_exp;
    for (_, v) in &mut pairs {
        *v *= inv_sum;
    }

    if use_top_p {
        let thresh = f64::from(top_p);
        let mut cum = 0.0_f64;
        let mut keep = 0usize;
        for &(_, p) in &pairs {
            cum += p;
            keep += 1;
            if cum >= thresh {
                break;
            }
        }
        pairs.truncate(keep.max(1));
        let re_sum: f64 = pairs.iter().map(|&(_, p)| p).sum();
        if re_sum > 0.0 {
            let inv = 1.0_f64 / re_sum;
            for (_, p) in &mut pairs {
                *p *= inv;
            }
        }
    }

    let mut probs = vec![0.0_f64; logits.len()];
    for &(idx, p) in &pairs {
        probs[idx] = p;
    }
    Ok(probs)
}

/// Samples one token ID from a normalized probability vector `probs` using `rng`.
pub fn sample_from_probs(probs: &[f64], rng: &mut DeterministicRng) -> Result<u32> {
    if probs.is_empty() {
        return Err(FerrumError::invalid_input("empty probability vector"));
    }
    let u = rng.next_f64_unit();
    let mut acc = 0.0_f64;
    let mut last_nonzero = 0usize;
    for (i, &p) in probs.iter().enumerate() {
        if p > 0.0 {
            last_nonzero = i;
            acc += p;
            if u < acc {
                return u32::try_from(i).map_err(|_| FerrumError::Overflow {
                    context: "sampled vocab index u32",
                });
            }
        }
    }
    u32::try_from(last_nonzero).map_err(|_| FerrumError::Overflow {
        context: "sampled vocab index u32",
    })
}

/// Performs one exact Leviathan/Chen stochastic rejection step given target distribution `p`,
/// draft distribution `q`, and draft draw `draft_tok ~ q`.
///
/// Returns `(accepted: bool, emitted_token: u32)`:
/// - Accepts `draft_tok` iff `u * q[draft_tok] <= p[draft_tok]` (`u ~ Uniform[0, 1)`).
/// - On rejection, samples from the exact normalized residual `norm(max(0, p - q))`.
pub fn rejection_sample_step(
    p: &[f64],
    q: &[f64],
    draft_tok: u32,
    rng: &mut DeterministicRng,
) -> Result<(bool, u32)> {
    if p.len() != q.len() || p.is_empty() {
        return Err(FerrumError::InvalidShape {
            message: format!(
                "rejection_sample_step distribution mismatch: p.len()={}, q.len()={}",
                p.len(),
                q.len()
            ),
        });
    }
    let idx = draft_tok as usize;
    if idx >= p.len() {
        return Err(FerrumError::OutOfBounds {
            message: format!(
                "draft token {draft_tok} out of bounds for vocab {}",
                p.len()
            ),
        });
    }

    let p_x = p[idx];
    let q_x = q[idx];
    let u = rng.next_f64_unit();
    // Accept iff u <= min(1, p(x)/q(x)) <=> u * q(x) <= p(x).
    if q_x <= 0.0 || u * q_x <= p_x {
        return Ok((true, draft_tok));
    }

    // Rejected: sample from normalized residual `max(0, p(v) - q(v))`.
    let mut residual = vec![0.0_f64; p.len()];
    let mut res_sum = 0.0_f64;
    for i in 0..p.len() {
        let diff = (p[i] - q[i]).max(0.0);
        residual[i] = diff;
        res_sum += diff;
    }

    if res_sum <= 1e-15 {
        // Numerical corner case when `p == q` up to FP rounding; fall back to exact `p`.
        let tok = sample_from_probs(p, rng)?;
        return Ok((false, tok));
    }

    let inv = 1.0_f64 / res_sum;
    for r in &mut residual {
        *r *= inv;
    }
    let corrected = sample_from_probs(&residual, rng)?;
    Ok((false, corrected))
}

/// Runs complete speculative decoding over `prompt_tokens` using any compatible `(draft, target)`
/// [`SpeculativeBackend`] pair.
pub fn generate_speculative<D: SpeculativeBackend, T: SpeculativeBackend>(
    draft: &mut D,
    target: &mut T,
    prompt_tokens: &[u32],
    cfg: &SpeculativeConfig,
) -> Result<SpeculativeResult> {
    cfg.mode.validate()?;
    if prompt_tokens.is_empty() {
        return Err(FerrumError::invalid_input(
            "generate_speculative requires non-empty prompt_tokens",
        ));
    }
    if draft.vocab_size() != target.vocab_size() {
        return Err(FerrumError::InvalidShape {
            message: format!(
                "incompatible draft/target vocab_size: draft={} != target={}",
                draft.vocab_size(),
                target.vocab_size()
            ),
        });
    }
    let vocab_size = target.vocab_size();

    let mut adaptive = match cfg.draft_policy {
        DraftLengthPolicy::Fixed(k) => {
            if k == 0 {
                return Err(FerrumError::invalid_input(
                    "DraftLengthPolicy::Fixed requires K >= 1",
                ));
            }
            None
        }
        DraftLengthPolicy::Adaptive(acfg) => Some(AdaptiveDraftController::new(acfg)?),
    };

    let mut stats = SpeculativeStats::default();
    if cfg.max_new_tokens == 0 {
        return Ok(SpeculativeResult {
            generated_tokens: Vec::new(),
            stop_reason: StopReason::MaxTokens,
            stats,
        });
    }

    let mut rng = DeterministicRng::from_seed(cfg.seed);

    // 1. Prefill BOTH target and draft on the exact prompt tokens so both caches hold `0..L`.
    let t_pre = Instant::now();
    let target_first_logits = target.forward_last_logits(prompt_tokens)?;
    let _draft_pre_logits = draft.forward_last_logits(prompt_tokens)?;
    stats.prefill_ms = t_pre.elapsed().as_secs_f64() * 1_000.0;

    // Emit the first token directly from the target prefill distribution.
    let first_tok = match cfg.mode {
        SpeculativeMode::Greedy => argmax_logits(&target_first_logits)?,
        SpeculativeMode::StochasticRejection {
            temperature,
            top_k,
            top_p,
        } => {
            let p0 = compute_filtered_probs(&target_first_logits, temperature, top_k, top_p)?;
            sample_from_probs(&p0, &mut rng)?
        }
    };

    let mut generated = Vec::with_capacity(cfg.max_new_tokens);
    generated.push(first_tok);
    if cfg.eos_token_ids.contains(&first_tok) {
        return Ok(SpeculativeResult {
            generated_tokens: generated,
            stop_reason: StopReason::EosToken(first_tok),
            stats,
        });
    }
    if generated.len() >= cfg.max_new_tokens {
        return Ok(SpeculativeResult {
            generated_tokens: generated,
            stop_reason: StopReason::MaxTokens,
            stats,
        });
    }

    // Loop invariant at start of each round:
    // - `committed_kv_len == target.kv_len()`
    // - `pending_token` is the latest committed token (not yet in target KV).
    // - `pending_draft_catchup`: when the previous round accepted all `K` draft tokens and
    //   emitted a bonus token, `draft.kv_len() == committed_kv_len - 1` because `d_K` was
    //   appended to target KV during verification but not yet to draft KV; passing
    //   `Some(d_K)` lets step 0 of the next round feed `[d_K, pending_token]` in ONE call!
    let mut committed_kv_len = prompt_tokens.len();
    let mut pending_token = first_tok;
    let mut pending_draft_catchup: Option<u32> = None;

    let t_decode_start = Instant::now();
    let mut stop_reason = StopReason::MaxTokens;

    while generated.len() < cfg.max_new_tokens {
        let remaining = cfg.max_new_tokens - generated.len();
        let requested_k = match (&cfg.draft_policy, &adaptive) {
            (DraftLengthPolicy::Fixed(k), _) => *k,
            (_, Some(ctrl)) => ctrl.select_k(),
            _ => 1,
        };
        // Never draft more tokens than `remaining` (if `remaining == 1`, target alone produces it!).
        let k = requested_k.min(remaining.saturating_sub(1));
        stats.draft_k_history.push(k);

        // Bypass case (`k == 0`: final single token or adaptive bypass to target-only).
        if k == 0 {
            let t_v0 = Instant::now();
            let t_logits = target.forward_last_logits(&[pending_token])?;
            let verify_ms = t_v0.elapsed().as_secs_f64() * 1_000.0;
            stats.target_verify_ms += verify_ms;
            stats.rounds += 1;

            let next_tok = match cfg.mode {
                SpeculativeMode::Greedy => argmax_logits(&t_logits)?,
                SpeculativeMode::StochasticRejection {
                    temperature,
                    top_k,
                    top_p,
                } => {
                    let p = compute_filtered_probs(&t_logits, temperature, top_k, top_p)?;
                    sample_from_probs(&p, &mut rng)?
                }
            };
            committed_kv_len += 1;
            generated.push(next_tok);

            // Keep draft KV aligned if we still have more tokens to generate.
            if cfg.eos_token_ids.contains(&next_tok) {
                stop_reason = StopReason::EosToken(next_tok);
                break;
            }
            if generated.len() < cfg.max_new_tokens {
                let d_in: Vec<u32> = match pending_draft_catchup.take() {
                    Some(prev_dk) => vec![prev_dk, pending_token],
                    None => vec![pending_token],
                };
                let _ = draft.forward_last_logits(&d_in)?;
            }
            pending_token = next_tok;
            continue;
        }

        // 2. Draft phase: propose `k` candidate tokens sequentially.
        let t_d0 = Instant::now();
        let mut draft_tokens = Vec::with_capacity(k);
        let mut draft_probs: Vec<Vec<f64>> = Vec::with_capacity(k);

        for step in 0..k {
            let d_logits = if step == 0 {
                if let Some(prev_dk) = pending_draft_catchup.take() {
                    draft.forward_last_logits(&[prev_dk, pending_token])?
                } else {
                    draft.forward_last_logits(&[pending_token])?
                }
            } else {
                draft.forward_last_logits(&[draft_tokens[step - 1]])?
            };

            let d_tok = match cfg.mode {
                SpeculativeMode::Greedy => argmax_logits(&d_logits)?,
                SpeculativeMode::StochasticRejection {
                    temperature,
                    top_k,
                    top_p,
                } => {
                    let q = compute_filtered_probs(&d_logits, temperature, top_k, top_p)?;
                    let tok = sample_from_probs(&q, &mut rng)?;
                    draft_probs.push(q);
                    tok
                }
            };
            draft_tokens.push(d_tok);
        }
        let round_draft_ms = t_d0.elapsed().as_secs_f64() * 1_000.0;
        stats.draft_ms += round_draft_ms;
        stats.total_draft_proposed += k;

        // 3. Target verify phase: evaluate `[pending_token, d_1, ..., d_k]` in ONE pass!
        let mut verify_input = Vec::with_capacity(k + 1);
        verify_input.push(pending_token);
        verify_input.extend_from_slice(&draft_tokens);

        let t_v0 = Instant::now();
        let all_target_logits = target.forward_all_logits(&verify_input)?;
        let round_verify_ms = t_v0.elapsed().as_secs_f64() * 1_000.0;
        stats.target_verify_ms += round_verify_ms;
        stats.rounds += 1;

        if all_target_logits.len() != (k + 1) * vocab_size {
            return Err(FerrumError::Internal {
                message: format!(
                    "target forward_all_logits returned {} floats, expected {}",
                    all_target_logits.len(),
                    (k + 1) * vocab_size
                ),
            });
        }

        // 4. Verify proposed draft tokens `0..k`.
        let mut accepted_count = 0usize;
        let mut rejected_correction: Option<u32> = None;
        for i in 0..k {
            let t_row = &all_target_logits[i * vocab_size..(i + 1) * vocab_size];
            let d_tok = draft_tokens[i];
            match cfg.mode {
                SpeculativeMode::Greedy => {
                    let t_tok = argmax_logits(t_row)?;
                    if d_tok == t_tok {
                        accepted_count += 1;
                    } else {
                        rejected_correction = Some(t_tok);
                        break;
                    }
                }
                SpeculativeMode::StochasticRejection {
                    temperature,
                    top_k,
                    top_p,
                } => {
                    let p = compute_filtered_probs(t_row, temperature, top_k, top_p)?;
                    let (accepted, emitted) =
                        rejection_sample_step(&p, &draft_probs[i], d_tok, &mut rng)?;
                    if accepted {
                        accepted_count += 1;
                    } else {
                        rejected_correction = Some(emitted);
                        break;
                    }
                }
            }
        }

        stats.total_draft_accepted += accepted_count;
        if let Some(ctrl) = adaptive.as_mut() {
            ctrl.observe_round(k, accepted_count, round_draft_ms, round_verify_ms);
        }

        // 5. Commit accepted prefix + either correction token or free bonus token, and roll back KV!
        let mut hit_eos = None;
        for &tok in &draft_tokens[..accepted_count] {
            if generated.len() < cfg.max_new_tokens {
                generated.push(tok);
                if cfg.eos_token_ids.contains(&tok) {
                    hit_eos = Some(tok);
                    break;
                }
            }
        }

        let final_emitted = if let Some(corr) = rejected_correction {
            stats.rejection_events += 1;
            corr
        } else {
            // All `k` draft tokens accepted -> emit free bonus token from target row `k`!
            stats.bonus_tokens += 1;
            let bonus_row = &all_target_logits[k * vocab_size..(k + 1) * vocab_size];
            match cfg.mode {
                SpeculativeMode::Greedy => argmax_logits(bonus_row)?,
                SpeculativeMode::StochasticRejection {
                    temperature,
                    top_k,
                    top_p,
                } => {
                    let pk = compute_filtered_probs(bonus_row, temperature, top_k, top_p)?;
                    sample_from_probs(&pk, &mut rng)?
                }
            }
        };

        if hit_eos.is_none() && generated.len() < cfg.max_new_tokens {
            generated.push(final_emitted);
            if cfg.eos_token_ids.contains(&final_emitted) {
                hit_eos = Some(final_emitted);
            }
        }

        // Exact KV rollback to `new_committed_kv = committed_kv_len + accepted_count + 1`:
        // Positions `committed_kv_len .. committed_kv_len + accepted_count + 1` correspond to
        // `[pending_token, d_1, ..., d_{accepted_count}]`.
        let new_committed_kv = committed_kv_len + accepted_count + 1;
        if target.kv_len() > new_committed_kv {
            let freed = target.rollback_kv(new_committed_kv)?;
            stats.kv_rollback_events += 1;
            stats.paged_blocks_freed_on_rollback += freed;
        }
        if accepted_count < k {
            // Draft wrote `[pending_token, d_1, ..., d_{k-1}]` (`committed_kv_len + k`).
            if draft.kv_len() > new_committed_kv {
                let freed = draft.rollback_kv(new_committed_kv)?;
                stats.kv_rollback_events += 1;
                stats.paged_blocks_freed_on_rollback += freed;
            }
            pending_draft_catchup = None;
        } else {
            // All `k` accepted: target KV includes `d_k` at `new_committed_kv - 1`,
            // while draft KV stops right before `d_k`. Catch up in next round's step 0!
            pending_draft_catchup = Some(draft_tokens[k - 1]);
        }

        committed_kv_len = new_committed_kv;
        pending_token = final_emitted;

        if let Some(eos) = hit_eos {
            stop_reason = StopReason::EosToken(eos);
            break;
        }
    }

    stats.decode_wall_ms = t_decode_start.elapsed().as_secs_f64() * 1_000.0;
    stats.acceptance_rate = if stats.total_draft_proposed > 0 {
        (stats.total_draft_accepted as f64) / (stats.total_draft_proposed as f64)
    } else {
        0.0
    };
    stats.mean_tokens_per_round = if stats.rounds > 0 {
        (generated.len().saturating_sub(1) as f64) / (stats.rounds as f64)
    } else {
        0.0
    };
    stats.decode_tok_per_sec = if stats.decode_wall_ms > 0.0 {
        (generated.len().saturating_sub(1) as f64) / (stats.decode_wall_ms / 1_000.0)
    } else {
        0.0
    };

    Ok(SpeculativeResult {
        generated_tokens: generated,
        stop_reason,
        stats,
    })
}

// ============================================================================
// Ready-to-use SpeculativeBackend adapters (CPU, Quantized CPU, Contiguous CUDA, Paged CUDA)
// ============================================================================

/// Contiguous FP32 CPU adapter for [`SpeculativeBackend`].
#[derive(Debug)]
pub struct CpuSpecBackend<'a> {
    engine: &'a CpuQwen2Engine,
    cache: CpuKvCache,
}

impl<'a> CpuSpecBackend<'a> {
    /// Wraps a CPU FP32 engine with a fresh contiguous KV cache of capacity `max_seq_len`.
    pub fn new(engine: &'a CpuQwen2Engine, max_seq_len: usize) -> Result<Self> {
        let cache = engine.create_kv_cache(max_seq_len)?;
        Ok(Self { engine, cache })
    }
}

impl SpeculativeBackend for CpuSpecBackend<'_> {
    fn vocab_size(&self) -> usize {
        self.engine.config().vocab_size
    }
    fn kv_len(&self) -> usize {
        self.cache.seq_len()
    }
    fn forward_last_logits(&mut self, token_ids: &[u32]) -> Result<Vec<f32>> {
        self.engine.forward_prefill(token_ids, &mut self.cache)
    }
    fn forward_all_logits(&mut self, token_ids: &[u32]) -> Result<Vec<f32>> {
        self.engine.forward_all_logits(token_ids, &mut self.cache)
    }
    fn rollback_kv(&mut self, target_len: usize) -> Result<usize> {
        self.cache.truncate(target_len)?;
        Ok(0)
    }
}

/// Quantized CPU adapter (`W8` / `W4`) for [`SpeculativeBackend`].
#[derive(Debug)]
pub struct QuantizedCpuSpecBackend<'a> {
    engine: &'a QuantizedCpuQwen2Engine,
    cache: CpuKvCache,
}

impl<'a> QuantizedCpuSpecBackend<'a> {
    /// Wraps a quantized CPU engine with a fresh contiguous KV cache.
    pub fn new(engine: &'a QuantizedCpuQwen2Engine, max_seq_len: usize) -> Result<Self> {
        let cache = engine.create_kv_cache(max_seq_len)?;
        Ok(Self { engine, cache })
    }
}

impl SpeculativeBackend for QuantizedCpuSpecBackend<'_> {
    fn vocab_size(&self) -> usize {
        self.engine.config().vocab_size
    }
    fn kv_len(&self) -> usize {
        self.cache.seq_len()
    }
    fn forward_last_logits(&mut self, token_ids: &[u32]) -> Result<Vec<f32>> {
        self.engine.forward_prefill(token_ids, &mut self.cache)
    }
    fn forward_all_logits(&mut self, token_ids: &[u32]) -> Result<Vec<f32>> {
        self.engine.forward_all_logits(token_ids, &mut self.cache)
    }
    fn rollback_kv(&mut self, target_len: usize) -> Result<usize> {
        self.cache.truncate(target_len)?;
        Ok(0)
    }
}

/// Contiguous CUDA adapter for [`SpeculativeBackend`].
#[cfg(feature = "cuda")]
#[derive(Debug)]
pub struct ContiguousCudaSpecBackend<'a> {
    engine: &'a CudaQwen2Engine,
    cache: GpuKvCache,
}

#[cfg(feature = "cuda")]
impl<'a> ContiguousCudaSpecBackend<'a> {
    /// Wraps a CUDA Qwen2 engine with a fresh contiguous GPU KV cache.
    pub fn new(engine: &'a CudaQwen2Engine, max_seq_len: usize) -> Result<Self> {
        let cache = engine.create_kv_cache(max_seq_len)?;
        Ok(Self { engine, cache })
    }
}

#[cfg(feature = "cuda")]
impl SpeculativeBackend for ContiguousCudaSpecBackend<'_> {
    fn vocab_size(&self) -> usize {
        self.engine.config().vocab_size
    }
    fn kv_len(&self) -> usize {
        self.cache.seq_len()
    }
    fn forward_last_logits(&mut self, token_ids: &[u32]) -> Result<Vec<f32>> {
        self.engine.forward_prefill(token_ids, &mut self.cache)
    }
    fn forward_all_logits(&mut self, token_ids: &[u32]) -> Result<Vec<f32>> {
        self.engine.forward_all_logits(token_ids, &mut self.cache)
    }
    fn rollback_kv(&mut self, target_len: usize) -> Result<usize> {
        self.cache.truncate(target_len)?;
        Ok(0)
    }
}

/// Paged CUDA target adapter using real [`BlockAllocator::rollback_table`] + [`CudaEventFence`]
/// AND P07 fused ops / CUDA Graphs!
#[cfg(feature = "cuda")]
#[derive(Debug)]
pub struct PagedCudaSpecBackend<'a> {
    engine: &'a CudaQwen2Engine,
    allocator: &'a mut BlockAllocator,
    pool: &'a mut GpuPagedKvPool,
    block_table: BlockTable,
}

#[cfg(feature = "cuda")]
impl<'a> PagedCudaSpecBackend<'a> {
    /// Wraps a CUDA engine, paged allocator, and GPU KV pool with an empty sequence `BlockTable`.
    pub fn new(
        engine: &'a CudaQwen2Engine,
        allocator: &'a mut BlockAllocator,
        pool: &'a mut GpuPagedKvPool,
    ) -> Result<Self> {
        let block_table = BlockTable::new(pool.block_size())?;
        Ok(Self {
            engine,
            allocator,
            pool,
            block_table,
        })
    }

    /// Releases all physical KV blocks owned by this sequence cleanly behind a `CudaEventFence`.
    pub fn release_all(mut self) -> Result<usize> {
        let fence: SharedFence = self.engine.record_kv_fence(self.pool)?;
        let freed = self
            .allocator
            .free_table(&mut self.block_table, Some(fence))?;
        self.engine.cuda_stream().synchronize()?;
        let _ = self.allocator.poll_reclaim()?;
        Ok(freed)
    }
}

#[cfg(feature = "cuda")]
impl SpeculativeBackend for PagedCudaSpecBackend<'_> {
    fn vocab_size(&self) -> usize {
        self.engine.config().vocab_size
    }
    fn kv_len(&self) -> usize {
        self.block_table.num_tokens()
    }
    fn forward_last_logits(&mut self, token_ids: &[u32]) -> Result<Vec<f32>> {
        let start_pos = self.block_table.num_tokens();
        let _ = self
            .allocator
            .append_tokens_plan(&mut self.block_table, token_ids.len())?;
        let mut res = self.engine.forward_paged_batch(
            &[crate::PagedBatchEntry {
                token_ids,
                start_pos,
                block_table: &self.block_table,
                compute_logits: true,
            }],
            self.pool,
        )?;
        res.pop().flatten().ok_or_else(|| FerrumError::Internal {
            message: "PagedCudaSpecBackend missing logits".to_string(),
        })
    }
    fn forward_all_logits(&mut self, token_ids: &[u32]) -> Result<Vec<f32>> {
        let start_pos = self.block_table.num_tokens();
        let _ = self
            .allocator
            .append_tokens_plan(&mut self.block_table, token_ids.len())?;
        self.engine
            .forward_paged_all_logits(token_ids, start_pos, &self.block_table, self.pool)
    }
    fn rollback_kv(&mut self, target_len: usize) -> Result<usize> {
        let fence: SharedFence = self.engine.record_kv_fence(self.pool)?;
        let freed =
            self.allocator
                .rollback_table(&mut self.block_table, target_len, Some(fence))?;
        let _ = self.allocator.poll_reclaim()?;
        Ok(freed)
    }
}

/// Paged Quantized CUDA draft adapter (`W4A16` / `W8A16` with CUDA Graph bucket `B = 1` +
/// real [`BlockAllocator::rollback_table`] + [`CudaEventFence`])!
#[cfg(feature = "cuda")]
#[derive(Debug)]
pub struct QuantizedPagedCudaSpecBackend<'a> {
    engine: &'a QuantizedCudaQwen2Engine,
    allocator: &'a mut BlockAllocator,
    pool: &'a mut GpuPagedKvPool,
    block_table: BlockTable,
}

#[cfg(feature = "cuda")]
impl<'a> QuantizedPagedCudaSpecBackend<'a> {
    /// Wraps a quantized CUDA engine, paged allocator, and GPU KV pool with an empty `BlockTable`.
    pub fn new(
        engine: &'a QuantizedCudaQwen2Engine,
        allocator: &'a mut BlockAllocator,
        pool: &'a mut GpuPagedKvPool,
    ) -> Result<Self> {
        let block_table = BlockTable::new(pool.block_size())?;
        Ok(Self {
            engine,
            allocator,
            pool,
            block_table,
        })
    }

    /// Releases all physical KV blocks owned by this draft sequence cleanly behind a `CudaEventFence`.
    pub fn release_all(mut self) -> Result<usize> {
        let fence: SharedFence = self.engine.record_kv_fence()?;
        let freed = self
            .allocator
            .free_table(&mut self.block_table, Some(fence))?;
        self.engine.synchronize()?;
        let _ = self.allocator.poll_reclaim()?;
        Ok(freed)
    }
}

#[cfg(feature = "cuda")]
impl SpeculativeBackend for QuantizedPagedCudaSpecBackend<'_> {
    fn vocab_size(&self) -> usize {
        self.engine.config().vocab_size
    }
    fn kv_len(&self) -> usize {
        self.block_table.num_tokens()
    }
    fn forward_last_logits(&mut self, token_ids: &[u32]) -> Result<Vec<f32>> {
        let start_pos = self.block_table.num_tokens();
        let _ = self
            .allocator
            .append_tokens_plan(&mut self.block_table, token_ids.len())?;
        self.engine
            .forward_paged_single(token_ids, start_pos, &self.block_table, self.pool)
    }
    fn forward_all_logits(&mut self, token_ids: &[u32]) -> Result<Vec<f32>> {
        // Draft backend only needs `forward_last_logits`; fallback computes single-step sequence.
        let mut all = Vec::with_capacity(token_ids.len() * self.vocab_size());
        for &tok in token_ids {
            let row = self.forward_last_logits(&[tok])?;
            all.extend_from_slice(&row);
        }
        Ok(all)
    }
    fn rollback_kv(&mut self, target_len: usize) -> Result<usize> {
        let fence: SharedFence = self.engine.record_kv_fence()?;
        let freed =
            self.allocator
                .rollback_table(&mut self.block_table, target_len, Some(fence))?;
        let _ = self.allocator.poll_reclaim()?;
        Ok(freed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{SamplingParams, generate_tokens};
    use ferrum_core::DType;
    use ferrum_model::fixture::{tiny_test_qwen2_config, write_synthetic_qwen2_checkpoint};
    use ferrum_model::{WeightLoadDType, load_qwen2_weights};
    use ferrum_tensor::QuantScheme;

    #[test]
    fn greedy_speculative_matches_target_baseline_exactly_across_rejections_and_bonus() {
        let dir_target = std::env::temp_dir().join("ferrum_p08_t03_spec_target");
        let dir_draft = std::env::temp_dir().join("ferrum_p08_t03_spec_draft");

        let cfg_t = tiny_test_qwen2_config(); // 2 layers, vocab=32
        let mut cfg_d = tiny_test_qwen2_config();
        cfg_d.num_hidden_layers = 1; // Smaller 1-layer draft model with identical vocab=32!

        write_synthetic_qwen2_checkpoint(&dir_target, &cfg_t, DType::F32, 101).expect("wt");
        write_synthetic_qwen2_checkpoint(&dir_draft, &cfg_d, DType::F32, 202).expect("wd");

        let w_t = load_qwen2_weights(&dir_target, &cfg_t, WeightLoadDType::F32).expect("lt");
        let w_d = load_qwen2_weights(&dir_draft, &cfg_d, WeightLoadDType::F32).expect("ld");
        let target_eng = CpuQwen2Engine::from_weights(&w_t).expect("target");
        let draft_eng = CpuQwen2Engine::from_weights(&w_d).expect("draft");
        let quant_draft_eng = QuantizedCpuQwen2Engine::from_weights(
            &w_t,
            crate::QuantizedWeightConfig {
                scheme: QuantScheme::Int4Groupwise { group_size: 8 },
                quantize_lm_head: true,
            },
        )
        .expect("qdraft");

        let prompt = [1u32, 4, 7, 11];
        let max_new = 18usize;

        // Baseline non-speculative target greedy output.
        let base_res = generate_tokens(
            &target_eng,
            &prompt,
            &SamplingParams::greedy(max_new, vec![]),
            64,
        )
        .expect("base");

        // Case A: mismatched 1-layer draft (forces many rejections + KV rollbacks!).
        let mut d_be = CpuSpecBackend::new(&draft_eng, 64).expect("dbe");
        let mut t_be = CpuSpecBackend::new(&target_eng, 64).expect("tbe");
        let spec_a = generate_speculative(
            &mut d_be,
            &mut t_be,
            &prompt,
            &SpeculativeConfig {
                mode: SpeculativeMode::Greedy,
                draft_policy: DraftLengthPolicy::Fixed(4),
                max_new_tokens: max_new,
                seed: 0,
                eos_token_ids: vec![],
            },
        )
        .expect("spec a");
        assert_eq!(
            spec_a.generated_tokens, base_res.generated_tokens,
            "greedy speculative with mismatched draft MUST match baseline 100%"
        );
        assert!(spec_a.stats.rejection_events > 0);
        assert!(spec_a.stats.kv_rollback_events > 0);

        // Case B: self-draft (identical target weights -> 100% acceptance, exercises BONUS tokens & catchup!).
        let mut d_same = CpuSpecBackend::new(&target_eng, 64).expect("dsame");
        let mut t_same = CpuSpecBackend::new(&target_eng, 64).expect("tsame");
        let spec_b = generate_speculative(
            &mut d_same,
            &mut t_same,
            &prompt,
            &SpeculativeConfig {
                mode: SpeculativeMode::Greedy,
                draft_policy: DraftLengthPolicy::Fixed(4),
                max_new_tokens: max_new,
                seed: 0,
                eos_token_ids: vec![],
            },
        )
        .expect("spec b");
        assert_eq!(
            spec_b.generated_tokens, base_res.generated_tokens,
            "greedy self-draft with bonus tokens MUST match baseline 100%"
        );
        assert_eq!(spec_b.stats.rejection_events, 0);
        assert!(spec_b.stats.bonus_tokens >= 3);
        assert!((spec_b.stats.acceptance_rate - 1.0).abs() < 1e-12);

        // Case C: INT4 quantized draft + adaptive K policy!
        let mut d_q = QuantizedCpuSpecBackend::new(&quant_draft_eng, 64).expect("dq");
        let mut t_q = CpuSpecBackend::new(&target_eng, 64).expect("tq");
        let spec_c = generate_speculative(
            &mut d_q,
            &mut t_q,
            &prompt,
            &SpeculativeConfig {
                mode: SpeculativeMode::Greedy,
                draft_policy: DraftLengthPolicy::Adaptive(AdaptiveDraftConfig::default()),
                max_new_tokens: max_new,
                seed: 0,
                eos_token_ids: vec![],
            },
        )
        .expect("spec c");
        assert_eq!(
            spec_c.generated_tokens, base_res.generated_tokens,
            "adaptive INT4 speculative MUST match baseline 100%"
        );

        let _ = std::fs::remove_dir_all(&dir_target);
        let _ = std::fs::remove_dir_all(&dir_draft);
    }

    #[test]
    fn stochastic_rejection_sampling_preserves_exact_target_distribution_chi_squared() {
        // Strongly mismatched 5-class distributions:
        // Target p = [0.10, 0.35, 0.25, 0.20, 0.10]
        // Draft  q = [0.45, 0.15, 0.25, 0.05, 0.10]
        let p = [0.10_f64, 0.35, 0.25, 0.20, 0.10];
        let q = [0.45_f64, 0.15, 0.25, 0.05, 0.10];

        let n_trials = 30_000usize;
        let mut rng_exact = DeterministicRng::from_seed(2026_0803);
        let mut counts_exact = [0usize; 5];

        let mut rng_naive = DeterministicRng::from_seed(2026_0803);
        let mut counts_naive = [0usize; 5];

        for _ in 0..n_trials {
            let d = sample_from_probs(&q, &mut rng_exact).expect("d");
            let (_, tok) = rejection_sample_step(&p, &q, d, &mut rng_exact).expect("step");
            counts_exact[tok as usize] += 1;

            // Compare against buggy naive resampling from `p` instead of residual `norm(max(0, p-q))`.
            let d2 = sample_from_probs(&q, &mut rng_naive).expect("d2");
            let u = rng_naive.next_f64_unit();
            let tok_naive = if u * q[d2 as usize] <= p[d2 as usize] {
                d2
            } else {
                sample_from_probs(&p, &mut rng_naive).expect("naive p")
            };
            counts_naive[tok_naive as usize] += 1;
        }

        let chi2 = |counts: &[usize; 5]| -> f64 {
            counts
                .iter()
                .zip(p.iter())
                .map(|(&c, &pi)| {
                    let exp = (n_trials as f64) * pi;
                    let diff = (c as f64) - exp;
                    (diff * diff) / exp
                })
                .sum()
        };

        let chi2_exact = chi2(&counts_exact);
        let chi2_naive = chi2(&counts_naive);

        // 4 degrees of freedom: critical value at p = 0.001 is 18.47.
        assert!(
            chi2_exact < 18.47,
            "exact rejection sampling failed chi^2 test: {chi2_exact:.3} (counts={counts_exact:?})"
        );
        // Naive resampling from `p` MUST fail decisively (typically chi^2 > 1000)!
        assert!(
            chi2_naive > 200.0,
            "expected naive resampling without residual distribution to be heavily biased, got {chi2_naive:.3}"
        );
    }

    #[test]
    fn adaptive_controller_grows_k_on_high_acceptance_and_shrinks_on_low_acceptance() {
        let mut ctrl = AdaptiveDraftController::new(AdaptiveDraftConfig {
            min_k: 1,
            max_k: 6,
            initial_k: 3,
            ema_alpha: 0.5,
            allow_bypass_zero: false,
        })
        .expect("ctrl");

        // High acceptance (100% accepted, fast draft 0.8ms/tok vs 5.5ms verify) -> grows to K=6!
        for _ in 0..5 {
            ctrl.observe_round(4, 4, 3.2, 5.8);
        }
        assert!(
            ctrl.select_k() >= 5,
            "expected high K under 100% acceptance, got {}",
            ctrl.select_k()
        );

        // Sudden drop to low acceptance (0% accepted, slow draft 2.5ms/tok vs 5.5ms verify) -> shrinks to K=1!
        for _ in 0..8 {
            ctrl.observe_round(4, 0, 10.0, 5.8);
        }
        assert_eq!(
            ctrl.select_k(),
            1,
            "expected K=1 under 0% acceptance, got {}",
            ctrl.select_k()
        );
    }

    #[test]
    fn rejects_incompatible_draft_target_vocab_sizes() {
        struct DummyBackend(usize);
        impl SpeculativeBackend for DummyBackend {
            fn vocab_size(&self) -> usize {
                self.0
            }
            fn kv_len(&self) -> usize {
                0
            }
            fn forward_last_logits(&mut self, _: &[u32]) -> Result<Vec<f32>> {
                Ok(vec![0.0; self.0])
            }
            fn forward_all_logits(&mut self, t: &[u32]) -> Result<Vec<f32>> {
                Ok(vec![0.0; t.len() * self.0])
            }
            fn rollback_kv(&mut self, _: usize) -> Result<usize> {
                Ok(0)
            }
        }
        let mut d = DummyBackend(32);
        let mut t = DummyBackend(64);
        let err = generate_speculative(
            &mut d,
            &mut t,
            &[1, 2],
            &SpeculativeConfig {
                mode: SpeculativeMode::Greedy,
                draft_policy: DraftLengthPolicy::Fixed(2),
                max_new_tokens: 4,
                seed: 0,
                eos_token_ids: vec![],
            },
        );
        assert!(err.is_err());
    }
}
