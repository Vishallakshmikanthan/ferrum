//! Unified prefill + decode autoregressive generation loop with cooperative streaming
//! and cancellation hooks for CPU and GPU engines.
//!
//! Keeps all HTTP, Tokio, and network types completely out of `ferrum-engine`.

use std::time::Instant;

use ferrum_core::{FerrumError, Result};
use ferrum_kv::{BlockTable, CowCopyAction, PagedKvManager, PrefixNamespace, SharedFence};
use serde::{Deserialize, Serialize};

use crate::forward_cpu::CpuQwen2Engine;
#[cfg(feature = "cuda")]
use crate::forward_cuda::CudaQwen2Engine;
use crate::kv_cache::CpuKvCache;
#[cfg(feature = "cuda")]
use crate::kv_cache::GpuKvCache;
use crate::paged_kv::CpuPagedKvPool;
#[cfg(feature = "cuda")]
use crate::paged_kv::GpuPagedKvPool;
use crate::sampling::{DeterministicRng, SamplingParams, StopReason, sample_next_token};

/// Cooperative control directive returned by a streaming token observer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamControl {
    /// Continue decoding the next token.
    Continue,
    /// Stop decoding immediately and release KV cache resources.
    Cancel,
}

/// Incremental per-token event delivered to a streaming consumer after each step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TokenEvent {
    /// Zero-based generated token index (`0` = first token emitted right after prefill).
    pub step: usize,
    /// Newly sampled vocabulary token ID.
    pub token_id: u32,
    /// Whether `token_id` matches a configured EOS stop token.
    pub is_eos: bool,
    /// Elapsed wall-clock milliseconds since generation started.
    pub elapsed_ms: f64,
}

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
    /// Explicit terminal outcome (`EosToken`, `MaxTokens`, or `Cancelled`).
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
    generate_tokens_streaming(engine, prompt_tokens, params, max_seq_len, |_| {
        StreamControl::Continue
    })
}

/// Executes prefill + single-token KV-cached decode, delivering each generated token to
/// `on_token` immediately and stopping cleanly whenever `on_token` returns [`StreamControl::Cancel`].
pub fn generate_tokens_streaming<E, F>(
    engine: &E,
    prompt_tokens: &[u32],
    params: &SamplingParams,
    max_seq_len: usize,
    mut on_token: F,
) -> Result<GenerationResult>
where
    E: Qwen2BackendRunner,
    F: FnMut(TokenEvent) -> StreamControl,
{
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
    let first_is_eos = params.is_eos(next_token);
    generated.push(next_token);

    let first_ctrl = on_token(TokenEvent {
        step: 0,
        token_id: next_token,
        is_eos: first_is_eos,
        elapsed_ms: ttft_ms,
    });

    if first_is_eos {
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

    if first_ctrl == StreamControl::Cancel {
        return Ok(GenerationResult {
            prompt_tokens: prompt_tokens.to_vec(),
            generated_tokens: generated,
            stop_reason: StopReason::Cancelled,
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

    // Phase 2: Single-token KV-cached decode loop with per-step cancellation check.
    let mut stop_reason = StopReason::MaxTokens;
    let t_decode = Instant::now();
    let mut decode_steps = 0usize;

    while generated.len() < params.max_new_tokens {
        let logits = engine.decode(next_token, &mut cache)?;
        next_token = sample_next_token(&logits, params, &mut rng)?;
        let is_eos = params.is_eos(next_token);
        let step = generated.len();
        generated.push(next_token);
        decode_steps += 1;

        let ctrl = on_token(TokenEvent {
            step,
            token_id: next_token,
            is_eos,
            elapsed_ms: t_start.elapsed().as_secs_f64() * 1_000.0,
        });

        if is_eos {
            stop_reason = StopReason::EosToken(next_token);
            break;
        }
        if ctrl == StreamControl::Cancel {
            stop_reason = StopReason::Cancelled;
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

/// Complete output of a paged, prefix-cache-aware generation run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PagedGenerationResult {
    /// Standard token sequence, stop reason, and wall-clock timings.
    pub generation: GenerationResult,
    /// Number of full prefix blocks reused from the tenant-scoped prefix cache.
    pub prefix_matched_blocks: usize,
    /// Number of prompt tokens whose KV states were reused without running prefill.
    pub prefix_matched_tokens: usize,
    /// Peak logical blocks held by this sequence during execution.
    pub peak_blocks_used: usize,
}

/// One sequence slice packed into a continuous-batching ragged iteration step.
#[derive(Debug, Clone)]
pub struct PagedBatchEntry<'a> {
    /// New token IDs to execute for this sequence (`1` for decode, `1..=chunk` for prefill).
    pub token_ids: &'a [u32],
    /// Starting logical position in this sequence (`0` for first chunk, `> 0` for suffix/decode).
    pub start_pos: usize,
    /// Sequence block table already grown to cover `start_pos + token_ids.len()`.
    pub block_table: &'a BlockTable,
    /// Whether to run the LM head and return `[vocab_size]` FP32 logits for this entry's
    /// final token (`false` skips LM-head compute on intermediate chunked-prefill steps!).
    pub compute_logits: bool,
}

/// Shared execution contract for paged KV prefill/decode backends (CPU & CUDA).
pub trait PagedBackendRunner {
    /// Physical backing paged KV storage pool (`CpuPagedKvPool` or `GpuPagedKvPool`).
    type Pool;

    /// Executes a Copy-on-Write physical block copy before mutating a shared/sealed tail block.
    fn apply_cow_copy(&self, pool: &mut Self::Pool, cow: CowCopyAction) -> Result<()>;

    /// Executes paged prefill, suffix-prefill (`start_pos > 0`), or single-token decode.
    fn forward_paged(
        &self,
        token_ids: &[u32],
        start_pos: usize,
        block_table: &BlockTable,
        pool: &mut Self::Pool,
    ) -> Result<Vec<f32>>;

    /// Records an optional asynchronous completion fence (real `CudaEvent` on CUDA, `None` on CPU).
    fn record_completion_fence(&self, pool: &Self::Pool) -> Result<Option<SharedFence>>;
}

/// Batched ragged paged execution contract used by `ferrum-scheduler` (Phase P06) to run
/// mixed chunked-prefill and variable-length decode sequences in one forward pass.
pub trait BatchedPagedRunner: PagedBackendRunner {
    /// Executes all `entries` packed into one ragged forward pass without padding.
    ///
    /// Returns one `Option<Vec<f32>>` per entry: `Some(logits)` when `compute_logits == true`,
    /// or `None` for intermediate prefill chunks.
    fn forward_paged_batch(
        &self,
        entries: &[PagedBatchEntry<'_>],
        pool: &mut Self::Pool,
    ) -> Result<Vec<Option<Vec<f32>>>>;
}

impl PagedBackendRunner for CpuQwen2Engine {
    type Pool = CpuPagedKvPool;

    fn apply_cow_copy(&self, pool: &mut Self::Pool, cow: CowCopyAction) -> Result<()> {
        pool.apply_cow_copy(cow)
    }

    fn forward_paged(
        &self,
        token_ids: &[u32],
        start_pos: usize,
        block_table: &BlockTable,
        pool: &mut Self::Pool,
    ) -> Result<Vec<f32>> {
        self.forward_paged(token_ids, start_pos, block_table, pool)
    }

    fn record_completion_fence(&self, _pool: &Self::Pool) -> Result<Option<SharedFence>> {
        Ok(None)
    }
}

impl BatchedPagedRunner for CpuQwen2Engine {
    fn forward_paged_batch(
        &self,
        entries: &[PagedBatchEntry<'_>],
        pool: &mut Self::Pool,
    ) -> Result<Vec<Option<Vec<f32>>>> {
        self.forward_paged_batch(entries, pool)
    }
}

#[cfg(feature = "cuda")]
impl PagedBackendRunner for CudaQwen2Engine {
    type Pool = GpuPagedKvPool;

    fn apply_cow_copy(&self, pool: &mut Self::Pool, cow: CowCopyAction) -> Result<()> {
        self.apply_paged_cow_copy(pool, cow)
    }

    fn forward_paged(
        &self,
        token_ids: &[u32],
        start_pos: usize,
        block_table: &BlockTable,
        pool: &mut Self::Pool,
    ) -> Result<Vec<f32>> {
        self.forward_paged(token_ids, start_pos, block_table, pool)
    }

    fn record_completion_fence(&self, pool: &Self::Pool) -> Result<Option<SharedFence>> {
        Ok(Some(self.record_kv_fence(pool)?))
    }
}

#[cfg(feature = "cuda")]
impl BatchedPagedRunner for CudaQwen2Engine {
    fn forward_paged_batch(
        &self,
        entries: &[PagedBatchEntry<'_>],
        pool: &mut Self::Pool,
    ) -> Result<Vec<Option<Vec<f32>>>> {
        self.forward_paged_batch(entries, pool)
    }
}

/// Executes paged, tenant-scoped prefix-cached prefill + single-token decode with
/// cooperative streaming cancellation and **guaranteed leak-free block release** on all paths.
#[allow(clippy::too_many_arguments)]
pub fn generate_tokens_paged_streaming<E, F>(
    engine: &E,
    manager: &mut PagedKvManager,
    pool: &mut E::Pool,
    namespace: &PrefixNamespace,
    prompt_tokens: &[u32],
    params: &SamplingParams,
    mut on_token: F,
) -> Result<PagedGenerationResult>
where
    E: PagedBackendRunner,
    F: FnMut(TokenEvent) -> StreamControl,
{
    params.validate()?;
    namespace.validate()?;
    if prompt_tokens.is_empty() {
        return Err(FerrumError::invalid_input(
            "paged generation requires a non-empty prompt",
        ));
    }

    if params.max_new_tokens == 0 {
        return Ok(PagedGenerationResult {
            generation: GenerationResult {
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
            },
            prefix_matched_blocks: 0,
            prefix_matched_tokens: 0,
            peak_blocks_used: 0,
        });
    }

    let matched = manager.match_and_acquire_prefix(namespace, prompt_tokens)?;
    let prefix_matched_blocks = matched.matched_blocks;
    let prefix_matched_tokens = matched.matched_tokens;
    let mut table = matched.block_table;

    let run_result = (|| -> Result<PagedGenerationResult> {
        let mut rng = DeterministicRng::from_seed(params.seed);
        let mut generated = Vec::with_capacity(params.max_new_tokens);
        let mut peak_blocks_used = table.num_blocks();

        // Phase 1: Suffix prefill over unmatched prompt tokens (`>= 1` token guaranteed).
        let suffix = &prompt_tokens[prefix_matched_tokens..];
        let t_start = Instant::now();
        let (prefill_plan, prefill_retired_cow) =
            manager.prepare_append_deferred_cow(&mut table, suffix.len(), true)?;
        peak_blocks_used = peak_blocks_used.max(table.num_blocks());
        if let Some(cow) = prefill_plan.cow_copy {
            let cow_res = engine.apply_cow_copy(pool, cow);
            if let Some(old_src) = prefill_retired_cow {
                let cow_fence = engine.record_completion_fence(pool).ok().flatten();
                manager.release_handle(old_src, cow_fence)?;
            }
            cow_res?;
        } else if let Some(old_src) = prefill_retired_cow {
            manager.release_handle(old_src, None)?;
        }
        let prefill_logits = engine.forward_paged(suffix, prefill_plan.start_pos, &table, pool)?;
        let prefill_ms = t_start.elapsed().as_secs_f64() * 1_000.0;

        // Seal & index all completed full prompt prefix blocks into the tenant-scoped cache.
        let _ = manager.insert_full_prefix_blocks(namespace, &table, prompt_tokens)?;

        let mut next_token = sample_next_token(&prefill_logits, params, &mut rng)?;
        let ttft_ms = t_start.elapsed().as_secs_f64() * 1_000.0;
        let first_is_eos = params.is_eos(next_token);
        generated.push(next_token);

        let first_ctrl = on_token(TokenEvent {
            step: 0,
            token_id: next_token,
            is_eos: first_is_eos,
            elapsed_ms: ttft_ms,
        });

        if first_is_eos || first_ctrl == StreamControl::Cancel {
            let stop_reason = if first_is_eos {
                StopReason::EosToken(next_token)
            } else {
                StopReason::Cancelled
            };
            return Ok(PagedGenerationResult {
                generation: GenerationResult {
                    prompt_tokens: prompt_tokens.to_vec(),
                    generated_tokens: generated,
                    stop_reason,
                    timings: GenerationTimings {
                        prompt_tokens: prompt_tokens.len(),
                        generated_tokens: 1,
                        prefill_ms,
                        ttft_ms,
                        decode_ms: 0.0,
                        tpot_ms: 0.0,
                        decode_tokens_per_sec: 0.0,
                    },
                },
                prefix_matched_blocks,
                prefix_matched_tokens,
                peak_blocks_used,
            });
        }

        // Phase 2: Paged single-token decode loop.
        let mut stop_reason = StopReason::MaxTokens;
        let t_decode = Instant::now();
        let mut decode_steps = 0usize;

        while generated.len() < params.max_new_tokens {
            let (step_plan, step_retired_cow) =
                manager.prepare_append_deferred_cow(&mut table, 1, true)?;
            peak_blocks_used = peak_blocks_used.max(table.num_blocks());
            if let Some(cow) = step_plan.cow_copy {
                let cow_res = engine.apply_cow_copy(pool, cow);
                if let Some(old_src) = step_retired_cow {
                    let cow_fence = engine.record_completion_fence(pool).ok().flatten();
                    manager.release_handle(old_src, cow_fence)?;
                }
                cow_res?;
            } else if let Some(old_src) = step_retired_cow {
                manager.release_handle(old_src, None)?;
            }
            let logits = engine.forward_paged(&[next_token], step_plan.start_pos, &table, pool)?;
            next_token = sample_next_token(&logits, params, &mut rng)?;
            let is_eos = params.is_eos(next_token);
            let step = generated.len();
            generated.push(next_token);
            decode_steps += 1;

            let ctrl = on_token(TokenEvent {
                step,
                token_id: next_token,
                is_eos,
                elapsed_ms: t_start.elapsed().as_secs_f64() * 1_000.0,
            });

            if is_eos {
                stop_reason = StopReason::EosToken(next_token);
                break;
            }
            if ctrl == StreamControl::Cancel {
                stop_reason = StopReason::Cancelled;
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

        Ok(PagedGenerationResult {
            generation: GenerationResult {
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
            },
            prefix_matched_blocks,
            prefix_matched_tokens,
            peak_blocks_used,
        })
    })();

    // Always release sequence blocks guarded by a hardware completion fence (even on cancel/error!).
    let fence = engine.record_completion_fence(pool).ok().flatten();
    let release_res = manager.release_sequence(&mut table, fence);
    match (run_result, release_res) {
        (Ok(res), Ok(_)) => Ok(res),
        (Err(err), _) => Err(err),
        (Ok(_), Err(rel_err)) => Err(rel_err),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockRunner {
        vocab: usize,
        decode_calls: std::cell::Cell<usize>,
    }

    impl Qwen2BackendRunner for MockRunner {
        type Cache = usize;

        fn create_cache(&self, _max_seq_len: usize) -> Result<Self::Cache> {
            Ok(0)
        }

        fn prefill(&self, prompt_tokens: &[u32], cache: &mut Self::Cache) -> Result<Vec<f32>> {
            *cache = prompt_tokens.len();
            let mut logits = vec![-1.0_f32; self.vocab];
            logits[3] = 5.0;
            Ok(logits)
        }

        fn decode(&self, _token_id: u32, cache: &mut Self::Cache) -> Result<Vec<f32>> {
            *cache += 1;
            let count = self.decode_calls.get() + 1;
            self.decode_calls.set(count);
            let mut logits = vec![-1.0_f32; self.vocab];
            logits[(3 + count) % self.vocab] = 5.0;
            Ok(logits)
        }
    }

    #[test]
    fn streaming_callback_cancels_decode_loop_immediately() {
        let runner = MockRunner {
            vocab: 16,
            decode_calls: std::cell::Cell::new(0),
        };
        let params = SamplingParams::greedy(20, vec![15]);
        let mut observed = Vec::new();

        let res = generate_tokens_streaming(&runner, &[1, 2], &params, 32, |ev| {
            observed.push(ev.token_id);
            if ev.step >= 2 {
                StreamControl::Cancel
            } else {
                StreamControl::Continue
            }
        })
        .expect("streaming generation");

        assert_eq!(res.stop_reason, StopReason::Cancelled);
        assert_eq!(res.generated_tokens, vec![3, 4, 5]);
        assert_eq!(observed, vec![3, 4, 5]);
        // Only 2 decode steps ran (step 1 and step 2); remaining 17 tokens were skipped!
        assert_eq!(runner.decode_calls.get(), 2);
    }
}
