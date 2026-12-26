//! Unified prefill + decode autoregressive generation loop for CPU and GPU engines.

use std::time::Instant;

use ferrum_core::{FerrumError, Result};
use serde::{Deserialize, Serialize};

use crate::forward_cpu::CpuQwen2Engine;
#[cfg(feature = "cuda")]
use crate::forward_cuda::CudaQwen2Engine;
use crate::kv_cache::CpuKvCache;
#[cfg(feature = "cuda")]
use crate::kv_cache::GpuKvCache;
use crate::sampling::{DeterministicRng, SamplingParams, StopReason, sample_next_token};

/// Wall-clock latency and throughput breakdown for one generation call.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenerationTimings {
    /// Number of input prompt tokens processed in prefill.
    pub prompt_tokens: usize,
    /// Number of new tokens emitted (including EOS if emitted).
    pub generated_tokens: usize,
    /// Prefill forward-pass wall-clock time in milliseconds.
    pub prefill_ms: f64,
    /// Time to first token (prefill + first sample) in milliseconds.
    pub ttft_ms: f64,
    /// Cumulative decode forward + sample time for tokens after the first in milliseconds.
    pub decode_ms: f64,
    /// Average time per output token after the first token (`0.0` if `<= 1` generated token).
    pub tpot_ms: f64,
    /// Decode throughput (`(generated_tokens - 1) / (decode_ms / 1000.0)`), `0.0` if `<= 1` token.
    pub decode_tokens_per_sec: f64,
}

/// Complete output of one autoregressive generation run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenerationResult {
    /// Original prompt token IDs.
    pub prompt_tokens: Vec<u32>,
    /// Newly generated token IDs in emission order.
    pub generated_tokens: Vec<u32>,
    /// Explicit terminal outcome (`EosToken` or `MaxTokens`).
    pub stop_reason: StopReason,
    /// Wall-clock prefill/decode timings.
    pub timings: GenerationTimings,
}

/// Shared execution contract uniting CPU FP32 and GPU (`F32`/`Bf16`/`F16`) Qwen2 engines.
pub trait Qwen2BackendRunner {
    /// Associated contiguous KV cache type for this backend.
    type Cache;

    /// Allocates a fresh KV cache with capacity `max_seq_len`.
    fn create_cache(&self, max_seq_len: usize) -> Result<Self::Cache>;

    /// Executes batched prefill over `prompt_tokens`.
    fn prefill(&self, prompt_tokens: &[u32], cache: &mut Self::Cache) -> Result<Vec<f32>>;

    /// Executes single-token decode for `token_id`.
    fn decode(&self, token_id: u32, cache: &mut Self::Cache) -> Result<Vec<f32>>;
}

impl Qwen2BackendRunner for CpuQwen2Engine {
    type Cache = CpuKvCache;

    fn create_cache(&self, max_seq_len: usize) -> Result<Self::Cache> {
        self.create_kv_cache(max_seq_len)
    }

    fn prefill(&self, prompt_tokens: &[u32], cache: &mut Self::Cache) -> Result<Vec<f32>> {
        self.forward_prefill(prompt_tokens, cache)
    }

    fn decode(&self, token_id: u32, cache: &mut Self::Cache) -> Result<Vec<f32>> {
        self.forward_decode(token_id, cache)
    }
}

#[cfg(feature = "cuda")]
impl Qwen2BackendRunner for CudaQwen2Engine {
    type Cache = GpuKvCache;

    fn create_cache(&self, max_seq_len: usize) -> Result<Self::Cache> {
        self.create_kv_cache(max_seq_len)
    }

    fn prefill(&self, prompt_tokens: &[u32], cache: &mut Self::Cache) -> Result<Vec<f32>> {
        self.forward_prefill(prompt_tokens, cache)
    }

    fn decode(&self, token_id: u32, cache: &mut Self::Cache) -> Result<Vec<f32>> {
        self.forward_decode(token_id, cache)
    }
}

/// Executes full prefill + single-token KV-cached decode until EOS or `max_new_tokens`.
pub fn generate_tokens<E: Qwen2BackendRunner>(
    engine: &E,
    prompt_tokens: &[u32],
    params: &SamplingParams,
    max_seq_len: usize,
) -> Result<GenerationResult> {
    params.validate()?;
    if prompt_tokens.is_empty() {
        return Err(FerrumError::invalid_input(
            "generation requires a non-empty prompt",
        ));
    }

    if params.max_new_tokens == 0 {
        return Ok(GenerationResult {
            prompt_tokens: prompt_tokens.to_vec(),
            generated_tokens: Vec::new(),
            stop_reason: StopReason::MaxTokens,
            timings: GenerationTimings {
                prompt_tokens: prompt_tokens.len(),
                generated_tokens: 0,
                prefill_ms: 0.0,
                ttft_ms: 0.0,
                decode_ms: 0.0,
                tpot_ms: 0.0,
                decode_tokens_per_sec: 0.0,
            },
        });
    }

    let mut cache = engine.create_cache(max_seq_len)?;
    let mut rng = DeterministicRng::from_seed(params.seed);
    let mut generated = Vec::with_capacity(params.max_new_tokens);

    // Phase 1: Prefill prompt -> sample first output token.
    let t_start = Instant::now();
    let prefill_logits = engine.prefill(prompt_tokens, &mut cache)?;
    let prefill_ms = t_start.elapsed().as_secs_f64() * 1_000.0;

    let mut next_token = sample_next_token(&prefill_logits, params, &mut rng)?;
    let ttft_ms = t_start.elapsed().as_secs_f64() * 1_000.0;
    generated.push(next_token);

    if params.is_eos(next_token) {
        return Ok(GenerationResult {
            prompt_tokens: prompt_tokens.to_vec(),
            generated_tokens: generated,
            stop_reason: StopReason::EosToken(next_token),
            timings: GenerationTimings {
                prompt_tokens: prompt_tokens.len(),
                generated_tokens: 1,
                prefill_ms,
                ttft_ms,
                decode_ms: 0.0,
                tpot_ms: 0.0,
                decode_tokens_per_sec: 0.0,
            },
        });
    }

    // Phase 2: Single-token KV-cached decode loop.
    let mut stop_reason = StopReason::MaxTokens;
    let t_decode = Instant::now();
    let mut decode_steps = 0usize;

    while generated.len() < params.max_new_tokens {
        let logits = engine.decode(next_token, &mut cache)?;
        next_token = sample_next_token(&logits, params, &mut rng)?;
        generated.push(next_token);
        decode_steps += 1;

        if params.is_eos(next_token) {
            stop_reason = StopReason::EosToken(next_token);
            break;
        }
    }

    let decode_ms = if decode_steps > 0 {
        t_decode.elapsed().as_secs_f64() * 1_000.0
    } else {
        0.0
    };
    let tpot_ms = if decode_steps > 0 {
        decode_ms / (decode_steps as f64)
    } else {
        0.0
    };
    let decode_tokens_per_sec = if decode_steps > 0 && decode_ms > 0.0 {
        (decode_steps as f64) / (decode_ms / 1_000.0)
    } else {
        0.0
    };

    Ok(GenerationResult {
        prompt_tokens: prompt_tokens.to_vec(),
        generated_tokens: generated.clone(),
        stop_reason,
        timings: GenerationTimings {
            prompt_tokens: prompt_tokens.len(),
            generated_tokens: generated.len(),
            prefill_ms,
            ttft_ms,
            decode_ms,
            tpot_ms,
            decode_tokens_per_sec,
        },
    })
}
