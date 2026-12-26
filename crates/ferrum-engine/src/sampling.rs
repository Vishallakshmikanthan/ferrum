//! Deterministic token sampling: greedy argmax and seeded temperature / top-k / top-p.
//!
//! Uses a pure-Rust `SplitMix64` -> `Xoshiro256++` PRNG so sampling trajectories are
//! 100% reproducible across operating systems without extra external RNG dependencies.

use std::cmp::Ordering;

use ferrum_core::{FerrumError, Result};
use serde::{Deserialize, Serialize};

/// Pure-Rust reproducible PRNG (`Xoshiro256++` seeded via `SplitMix64`).
#[derive(Debug, Clone)]
pub struct DeterministicRng {
    state: [u64; 4],
}

impl DeterministicRng {
    /// Seeds a deterministic generator from any 64-bit `seed`.
    pub fn from_seed(seed: u64) -> Self {
        let mut sm = seed;
        let mut next_sm = || {
            sm = sm.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = sm;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        Self {
            state: [next_sm(), next_sm(), next_sm(), next_sm()],
        }
    }

    /// Generates the next 64-bit pseudo-random unsigned integer.
    pub fn next_u64(&mut self) -> u64 {
        let result = self.state[0]
            .wrapping_add(self.state[3])
            .rotate_left(23)
            .wrapping_add(self.state[0]);

        let t = self.state[1] << 17;
        self.state[2] ^= self.state[0];
        self.state[3] ^= self.state[1];
        self.state[1] ^= self.state[2];
        self.state[0] ^= self.state[3];
        self.state[2] ^= t;
        self.state[3] = self.state[3].rotate_left(45);
        result
    }

    /// Generates a uniform double in `[0.0, 1.0)` using the top 53 mantissa bits.
    pub fn next_f64_unit(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        (bits as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

/// Decoding and stopping configuration for autoregressive token generation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SamplingParams {
    /// Softmax temperature (`0.0` = exact greedy argmax; `> 0.0` = stochastic sampling).
    pub temperature: f32,
    /// Top-k candidate cutoff (`0` disables top-k filtering).
    pub top_k: usize,
    /// Nucleus probability threshold in `(0.0, 1.0]` (`1.0` disables top-p filtering).
    pub top_p: f32,
    /// Deterministic PRNG seed for reproducible stochastic sampling.
    pub seed: u64,
    /// Hard upper bound on newly generated tokens.
    pub max_new_tokens: usize,
    /// Vocabulary IDs that terminate generation immediately upon emission.
    pub eos_token_ids: Vec<u32>,
}

impl SamplingParams {
    /// Constructs deterministic greedy decoding parameters (`temperature = 0.0`).
    pub fn greedy(max_new_tokens: usize, eos_token_ids: Vec<u32>) -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            seed: 0,
            max_new_tokens,
            eos_token_ids,
        }
    }

    /// Validates all sampling hyperparameters before inference begins.
    pub fn validate(&self) -> Result<()> {
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(FerrumError::invalid_input(format!(
                "sampling temperature must be finite and >= 0.0, got {}",
                self.temperature
            )));
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err(FerrumError::invalid_input(format!(
                "sampling top_p must be in (0.0, 1.0], got {}",
                self.top_p
            )));
        }
        Ok(())
    }

    /// Returns `true` if `token_id` is listed as an EOS stop token.
    pub fn is_eos(&self, token_id: u32) -> bool {
        self.eos_token_ids.contains(&token_id)
    }
}

/// Explicit terminal outcome for an autoregressive generation run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StopReason {
    /// Generation emitted a configured EOS token ID.
    EosToken(u32),
    /// Generation reached `SamplingParams::max_new_tokens`.
    MaxTokens,
    /// Generation stopped early due to caller cancellation (client disconnect or timeout).
    Cancelled,
}

/// Selects the next token ID from unnormalized `logits` using greedy argmax or
/// temperature + top-k + top-p sampling.
pub fn sample_next_token(
    logits: &[f32],
    params: &SamplingParams,
    rng: &mut DeterministicRng,
) -> Result<u32> {
    params.validate()?;
    if logits.is_empty() {
        return Err(FerrumError::InvalidInput {
            message: "sample_next_token requires non-empty logits".to_string(),
        });
    }

    // Reject NaN logits immediately so numerical bugs never get masked silently.
    for (idx, &val) in logits.iter().enumerate() {
        if val.is_nan() {
            return Err(FerrumError::InvalidInput {
                message: format!("non-finite NaN logit detected at vocab index {idx}"),
            });
        }
    }

    // Greedy path (`temperature == 0.0` or `top_k == 1`): lowest index wins exact ties.
    if params.temperature == 0.0 || params.top_k == 1 {
        let mut best_idx = 0usize;
        let mut best_val = logits[0];
        for (idx, &val) in logits.iter().enumerate().skip(1) {
            if val > best_val {
                best_val = val;
                best_idx = idx;
            }
        }
        return u32::try_from(best_idx).map_err(|_| FerrumError::Overflow {
            context: "vocab index to u32",
        });
    }

    let inv_temp = 1.0_f64 / f64::from(params.temperature);
    let mut candidates: Vec<(usize, f64)> = logits
        .iter()
        .enumerate()
        .map(|(i, &z)| (i, f64::from(z) * inv_temp))
        .collect();

    // Sort descending by scaled logit; break ties deterministically by lowest token ID.
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    if params.top_k > 0 && params.top_k < candidates.len() {
        candidates.truncate(params.top_k);
    }

    // Numerically stable softmax over surviving candidates.
    let max_logit = candidates[0].1;
    let mut probs: Vec<(usize, f64)> = Vec::with_capacity(candidates.len());
    let mut sum_exp = 0.0_f64;
    for &(idx, scaled) in &candidates {
        let e = (scaled - max_logit).exp();
        sum_exp += e;
        probs.push((idx, e));
    }
    let inv_sum = 1.0_f64 / sum_exp;
    for (_, p) in &mut probs {
        *p *= inv_sum;
    }

    // Nucleus (top-p) filtering: keep smallest prefix with cumulative prob >= top_p
    // (always keeping at least the top-1 token).
    if params.top_p < 1.0 {
        let threshold = f64::from(params.top_p);
        let mut cumulative = 0.0_f64;
        let mut keep = 0usize;
        for &(_, p) in &probs {
            cumulative += p;
            keep += 1;
            if cumulative >= threshold {
                break;
            }
        }
        probs.truncate(keep.max(1));

        let re_sum: f64 = probs.iter().map(|&(_, p)| p).sum();
        if re_sum > 0.0 {
            let inv = 1.0_f64 / re_sum;
            for (_, p) in &mut probs {
                *p *= inv;
            }
        }
    }

    // Inverse-CDF draw.
    let u = rng.next_f64_unit();
    let mut acc = 0.0_f64;
    let mut chosen = probs.last().map(|&(idx, _)| idx).unwrap_or(0);
    for &(idx, p) in &probs {
        acc += p;
        if u < acc || acc.total_cmp(&1.0) == Ordering::Greater {
            chosen = idx;
            break;
        }
    }

    u32::try_from(chosen).map_err(|_| FerrumError::Overflow {
        context: "sampled token index to u32",
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_is_deterministic_and_breaks_ties_by_lowest_id() {
        let logits = [1.0_f32, 3.5, 3.5, 2.0];
        let params = SamplingParams::greedy(10, vec![]);
        let mut rng = DeterministicRng::from_seed(123);
        assert_eq!(
            sample_next_token(&logits, &params, &mut rng).expect("ok"),
            1
        );
    }

    #[test]
    fn top_k_and_top_p_restrict_support_and_preserve_seed_reproducibility() {
        // Worked example from P03-T03:
        // logits = [1.0, 3.0, 2.0, -1.0], T=1.0, top_k=3, top_p=0.85 -> support is ONLY {1, 2}.
        let logits = [1.0_f32, 3.0, 2.0, -1.0];
        let params = SamplingParams {
            temperature: 1.0,
            top_k: 3,
            top_p: 0.85,
            seed: 2026,
            max_new_tokens: 16,
            eos_token_ids: vec![],
        };

        let mut rng_a = DeterministicRng::from_seed(params.seed);
        let mut rng_b = DeterministicRng::from_seed(params.seed);
        let mut counts = [0usize; 4];

        for _ in 0..500 {
            let a = sample_next_token(&logits, &params, &mut rng_a).expect("a");
            let b = sample_next_token(&logits, &params, &mut rng_b).expect("b");
            assert_eq!(a, b, "same seed must produce identical sequence");
            counts[a as usize] += 1;
        }

        // Tokens 0 and 3 must NEVER be sampled under top_p = 0.85!
        assert_eq!(counts[0], 0);
        assert_eq!(counts[3], 0);
        // Token 1 (~73.1%) should appear substantially more often than token 2 (~26.9%).
        assert!(counts[1] > 300 && counts[2] > 80);
    }

    #[test]
    fn rejects_nan_logits_empty_logits_and_invalid_sampling_params() {
        let mut rng = DeterministicRng::from_seed(0);
        let greedy = SamplingParams::greedy(4, vec![]);
        assert!(matches!(
            sample_next_token(&[], &greedy, &mut rng),
            Err(FerrumError::InvalidInput { .. })
        ));
        assert!(matches!(
            sample_next_token(&[1.0, f32::NAN], &greedy, &mut rng),
            Err(FerrumError::InvalidInput { .. })
        ));

        let bad_temp = SamplingParams {
            temperature: -0.5,
            ..greedy.clone()
        };
        assert!(bad_temp.validate().is_err());

        let bad_top_p = SamplingParams {
            top_p: 1.5,
            ..greedy
        };
        assert!(bad_top_p.validate().is_err());
    }
}
