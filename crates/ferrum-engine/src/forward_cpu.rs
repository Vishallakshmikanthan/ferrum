//! Pure-Rust FP32 CPU reference implementation of `Qwen2ForCausalLM`.
//!
//! Prioritizes transparency and numerical exactness so every GPU path (`F32`, `Bf16`,
//! `F16`) and HuggingFace Transformers oracle has an auditable, zero-`unsafe` reference.

use ferrum_core::{FerrumError, Result};
use ferrum_kv::BlockTable;
use ferrum_model::{Qwen2Config, Qwen2Weights};

use crate::generate::PagedBatchEntry;
use crate::kv_cache::CpuKvCache;
use crate::paged_kv::CpuPagedKvPool;

/// Full per-layer activation trace returned by `forward_with_trace` for differential debugging.
#[derive(Debug, Clone)]
pub struct ForwardTrace {
    /// Sequence length processed in this call.
    pub seq_len: usize,
    /// Hidden state immediately after token embedding lookup (`[seq_len, hidden_size]`).
    pub embedding_hidden: Vec<f32>,
    /// Post-residual hidden state after each decoder layer (`layer_outputs[l]: [seq_len, hidden_size]`).
    pub layer_outputs: Vec<Vec<f32>>,
    /// Hidden state after the final RMSNorm (`[seq_len, hidden_size]`).
    pub final_norm_hidden: Vec<f32>,
    /// Unnormalized next-token vocabulary logits for the final token (`[vocab_size]`).
    pub last_token_logits: Vec<f32>,
}

struct CpuLayerWeightsF32 {
    input_layernorm: Vec<f32>,
    q_proj_weight: Vec<f32>,
    q_proj_bias: Vec<f32>,
    k_proj_weight: Vec<f32>,
    k_proj_bias: Vec<f32>,
    v_proj_weight: Vec<f32>,
    v_proj_bias: Vec<f32>,
    o_proj_weight: Vec<f32>,
    post_attention_layernorm: Vec<f32>,
    gate_proj_weight: Vec<f32>,
    up_proj_weight: Vec<f32>,
    down_proj_weight: Vec<f32>,
}

/// CPU FP32 reference engine for `Qwen2ForCausalLM`.
pub struct CpuQwen2Engine {
    config: Qwen2Config,
    embed_tokens: Vec<f32>,
    layers: Vec<CpuLayerWeightsF32>,
    final_norm: Vec<f32>,
    lm_head: Option<Vec<f32>>, // `None` when tied to `embed_tokens` (avoids duplicating 544 MB!)
}

impl std::fmt::Debug for CpuQwen2Engine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CpuQwen2Engine")
            .field("num_layers", &self.config.num_hidden_layers)
            .field("hidden_size", &self.config.hidden_size)
            .field("vocab_size", &self.config.vocab_size)
            .field("tied_lm_head", &self.lm_head.is_none())
            .finish()
    }
}

impl CpuQwen2Engine {
    /// Materializes a validated [`Qwen2Weights`] bundle into contiguous FP32 CPU weights.
    pub fn from_weights(weights: &Qwen2Weights) -> Result<Self> {
        weights.config.validate()?;
        let embed_tokens = weights.embed_tokens.to_vec_f32()?;
        let final_norm = weights.final_norm.to_vec_f32()?;
        let lm_head = if weights.config.tie_word_embeddings {
            None
        } else {
            Some(weights.lm_head.to_vec_f32()?)
        };

        let mut layers = Vec::with_capacity(weights.layers.len());
        for layer in &weights.layers {
            layers.push(CpuLayerWeightsF32 {
                input_layernorm: layer.input_layernorm.to_vec_f32()?,
                q_proj_weight: layer.q_proj_weight.to_vec_f32()?,
                q_proj_bias: layer.q_proj_bias.to_vec_f32()?,
                k_proj_weight: layer.k_proj_weight.to_vec_f32()?,
                k_proj_bias: layer.k_proj_bias.to_vec_f32()?,
                v_proj_weight: layer.v_proj_weight.to_vec_f32()?,
                v_proj_bias: layer.v_proj_bias.to_vec_f32()?,
                o_proj_weight: layer.o_proj_weight.to_vec_f32()?,
                post_attention_layernorm: layer.post_attention_layernorm.to_vec_f32()?,
                gate_proj_weight: layer.gate_proj_weight.to_vec_f32()?,
                up_proj_weight: layer.up_proj_weight.to_vec_f32()?,
                down_proj_weight: layer.down_proj_weight.to_vec_f32()?,
            });
        }

        Ok(Self {
            config: weights.config.clone(),
            embed_tokens,
            layers,
            final_norm,
            lm_head,
        })
    }

    /// Borrows the validated model configuration.
    pub fn config(&self) -> &Qwen2Config {
        &self.config
    }

    /// Allocates a matching contiguous FP32 [`CpuKvCache`] with capacity `max_seq_len`.
    pub fn create_kv_cache(&self, max_seq_len: usize) -> Result<CpuKvCache> {
        CpuKvCache::new(&self.config, max_seq_len)
    }

    /// Allocates a matching paged FP32 [`CpuPagedKvPool`] with `num_blocks` physical blocks.
    pub fn create_paged_kv_pool(
        &self,
        num_blocks: usize,
        block_size: usize,
    ) -> Result<CpuPagedKvPool> {
        CpuPagedKvPool::new(&self.config, num_blocks, block_size)
    }

    /// Runs a paged prefill, suffix-prefill, or single-token decode pass over `token_ids`
    /// starting at `start_pos` against `block_table` and `pool`, returning the final
    /// token's `[vocab_size]` FP32 logits.
    pub fn forward_paged(
        &self,
        token_ids: &[u32],
        start_pos: usize,
        block_table: &BlockTable,
        pool: &mut CpuPagedKvPool,
    ) -> Result<Vec<f32>> {
        if token_ids.is_empty() {
            return Err(FerrumError::invalid_input(
                "paged forward pass requires at least one token ID",
            ));
        }
        let seq_len = token_ids.len();
        let end_pos = start_pos
            .checked_add(seq_len)
            .ok_or(FerrumError::Overflow {
                context: "CPU paged forward end_pos",
            })?;
        if end_pos > block_table.num_tokens() {
            return Err(FerrumError::OutOfBounds {
                message: format!(
                    "CPU paged forward range {start_pos}..{end_pos} exceeds BlockTable num_tokens {}",
                    block_table.num_tokens()
                ),
            });
        }
        if end_pos > self.config.max_position_embeddings {
            return Err(FerrumError::OutOfBounds {
                message: format!(
                    "sequence end {end_pos} exceeds max_position_embeddings {}",
                    self.config.max_position_embeddings
                ),
            });
        }
        let block_ids = block_table.physical_block_ids();
        for &bid in &block_ids {
            if (bid as usize) >= pool.num_blocks() {
                return Err(FerrumError::OutOfBounds {
                    message: format!(
                        "BlockTable physical block {bid} out of bounds for pool num_blocks={}",
                        pool.num_blocks()
                    ),
                });
            }
        }

        let hidden = self.config.hidden_size;
        let inter = self.config.intermediate_size;
        let h_q = self.config.num_attention_heads;
        let h_kv = self.config.num_key_value_heads;
        let head_dim = self.config.head_dim();
        let q_dim = self.config.q_dim();
        let kv_dim = self.config.kv_dim();
        let vocab_size = self.config.vocab_size;

        let mut h = vec![0.0_f32; seq_len * hidden];
        for (s, &tok) in token_ids.iter().enumerate() {
            let idx = tok as usize;
            if idx >= vocab_size {
                return Err(FerrumError::OutOfBounds {
                    message: format!("token ID {tok} out of bounds for vocab_size {vocab_size}"),
                });
            }
            let src = idx * hidden;
            let dst = s * hidden;
            h[dst..dst + hidden].copy_from_slice(&self.embed_tokens[src..src + hidden]);
        }

        let positions: Vec<u32> = (start_pos..end_pos)
            .map(|p| {
                u32::try_from(p).map_err(|_| FerrumError::Overflow {
                    context: "RoPE position u32 conversion",
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let mut norm_buf = vec![0.0_f32; seq_len * hidden];
        let mut q_shd = vec![0.0_f32; seq_len * q_dim];
        let mut k_shd = vec![0.0_f32; seq_len * kv_dim];
        let mut v_shd = vec![0.0_f32; seq_len * kv_dim];
        let mut q_hsd = vec![0.0_f32; h_q * seq_len * head_dim];
        let mut k_hsd = vec![0.0_f32; h_kv * seq_len * head_dim];
        let mut v_hsd = vec![0.0_f32; h_kv * seq_len * head_dim];
        let mut attn_shd = vec![0.0_f32; seq_len * q_dim];
        let mut o_out = vec![0.0_f32; seq_len * hidden];
        let mut gate_buf = vec![0.0_f32; seq_len * inter];
        let mut up_buf = vec![0.0_f32; seq_len * inter];
        let mut mlp_mid = vec![0.0_f32; seq_len * inter];
        let mut mlp_out = vec![0.0_f32; seq_len * hidden];

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            rms_norm_rows(
                &h,
                &layer.input_layernorm,
                &mut norm_buf,
                seq_len,
                hidden,
                self.config.rms_norm_eps,
            );
            linear_nt_into(
                &norm_buf,
                &layer.q_proj_weight,
                Some(&layer.q_proj_bias),
                &mut q_shd,
                seq_len,
                hidden,
                q_dim,
            );
            linear_nt_into(
                &norm_buf,
                &layer.k_proj_weight,
                Some(&layer.k_proj_bias),
                &mut k_shd,
                seq_len,
                hidden,
                kv_dim,
            );
            linear_nt_into(
                &norm_buf,
                &layer.v_proj_weight,
                Some(&layer.v_proj_bias),
                &mut v_shd,
                seq_len,
                hidden,
                kv_dim,
            );

            transpose_shd_to_hsd(&q_shd, &mut q_hsd, seq_len, h_q, head_dim);
            transpose_shd_to_hsd(&k_shd, &mut k_hsd, seq_len, h_kv, head_dim);
            transpose_shd_to_hsd(&v_shd, &mut v_hsd, seq_len, h_kv, head_dim);

            apply_rope_inplace(
                &mut q_hsd,
                h_q,
                seq_len,
                head_dim,
                &positions,
                self.config.rope_theta,
            );
            apply_rope_inplace(
                &mut k_hsd,
                h_kv,
                seq_len,
                head_dim,
                &positions,
                self.config.rope_theta,
            );

            pool.write_layer(layer_idx, block_table, &k_hsd, &v_hsd, start_pos, seq_len)?;
            let (k_pool, v_pool) = pool.layer_kv(layer_idx)?;
            causal_gqa_attention_from_paged_pool(
                &q_hsd,
                k_pool,
                v_pool,
                &block_ids,
                &mut attn_shd,
                h_q,
                h_kv,
                seq_len,
                head_dim,
                pool.block_size(),
                start_pos,
            );

            linear_nt_into(
                &attn_shd,
                &layer.o_proj_weight,
                None,
                &mut o_out,
                seq_len,
                q_dim,
                hidden,
            );
            for (dst, &delta) in h.iter_mut().zip(o_out.iter()) {
                *dst += delta;
            }

            rms_norm_rows(
                &h,
                &layer.post_attention_layernorm,
                &mut norm_buf,
                seq_len,
                hidden,
                self.config.rms_norm_eps,
            );
            linear_nt_into(
                &norm_buf,
                &layer.gate_proj_weight,
                None,
                &mut gate_buf,
                seq_len,
                hidden,
                inter,
            );
            linear_nt_into(
                &norm_buf,
                &layer.up_proj_weight,
                None,
                &mut up_buf,
                seq_len,
                hidden,
                inter,
            );
            for ((dst, &g), &u) in mlp_mid.iter_mut().zip(gate_buf.iter()).zip(up_buf.iter()) {
                *dst = (g / (1.0_f32 + (-g).exp())) * u;
            }
            linear_nt_into(
                &mlp_mid,
                &layer.down_proj_weight,
                None,
                &mut mlp_out,
                seq_len,
                inter,
                hidden,
            );
            for (dst, &delta) in h.iter_mut().zip(mlp_out.iter()) {
                *dst += delta;
            }
        }

        rms_norm_rows(
            &h,
            &self.final_norm,
            &mut norm_buf,
            seq_len,
            hidden,
            self.config.rms_norm_eps,
        );
        let last_hidden = &norm_buf[(seq_len - 1) * hidden..seq_len * hidden];
        let lm_weight = self.lm_head.as_deref().unwrap_or(&self.embed_tokens);
        let mut last_token_logits = vec![0.0_f32; vocab_size];
        linear_nt_into(
            last_hidden,
            lm_weight,
            None,
            &mut last_token_logits,
            1,
            hidden,
            vocab_size,
        );
        Ok(last_token_logits)
    }

    /// Executes a packed ragged batch of variable-length prefill chunks and decode tokens
    /// against `pool` in one Transformer pass (Phase P06 CPU reference).
    pub fn forward_paged_batch(
        &self,
        entries: &[PagedBatchEntry<'_>],
        pool: &mut CpuPagedKvPool,
    ) -> Result<Vec<Option<Vec<f32>>>> {
        if entries.is_empty() {
            return Ok(Vec::new());
        }

        let hidden = self.config.hidden_size;
        let inter = self.config.intermediate_size;
        let h_q = self.config.num_attention_heads;
        let h_kv = self.config.num_key_value_heads;
        let head_dim = self.config.head_dim();
        let q_dim = self.config.q_dim();
        let kv_dim = self.config.kv_dim();
        let vocab_size = self.config.vocab_size;

        // Validate every entry and pack flat token_ids, positions, and per-sequence spans.
        let mut flat_tokens = Vec::new();
        let mut flat_positions = Vec::new();
        let mut seq_spans: Vec<(usize, usize, usize, Vec<u32>, bool)> =
            Vec::with_capacity(entries.len());

        for entry in entries {
            if entry.token_ids.is_empty() {
                return Err(FerrumError::invalid_input(
                    "CPU paged batch entry must contain at least one token",
                ));
            }
            if entry.block_table.block_size() != pool.block_size() {
                return Err(FerrumError::InvalidShape {
                    message: format!(
                        "BlockTable block_size ({}) != CPU paged pool block_size ({})",
                        entry.block_table.block_size(),
                        pool.block_size()
                    ),
                });
            }
            let seq_len = entry.token_ids.len();
            let end_pos = entry
                .start_pos
                .checked_add(seq_len)
                .ok_or(FerrumError::Overflow {
                    context: "CPU paged batch end_pos",
                })?;
            if end_pos > entry.block_table.num_tokens() {
                return Err(FerrumError::OutOfBounds {
                    message: format!(
                        "CPU paged batch range {}..{end_pos} exceeds BlockTable num_tokens {}",
                        entry.start_pos,
                        entry.block_table.num_tokens()
                    ),
                });
            }
            if end_pos > self.config.max_position_embeddings {
                return Err(FerrumError::OutOfBounds {
                    message: format!(
                        "sequence end {end_pos} exceeds max_position_embeddings {}",
                        self.config.max_position_embeddings
                    ),
                });
            }
            for &tok in entry.token_ids {
                if (tok as usize) >= vocab_size {
                    return Err(FerrumError::OutOfBounds {
                        message: format!(
                            "token ID {tok} out of bounds for vocab_size {vocab_size}"
                        ),
                    });
                }
            }
            let block_ids = entry.block_table.physical_block_ids();
            for &bid in &block_ids {
                if (bid as usize) >= pool.num_blocks() {
                    return Err(FerrumError::OutOfBounds {
                        message: format!(
                            "BlockTable physical block {bid} out of range for pool num_blocks={}",
                            pool.num_blocks()
                        ),
                    });
                }
            }

            let tok_offset = flat_tokens.len();
            flat_tokens.extend_from_slice(entry.token_ids);
            for p in entry.start_pos..end_pos {
                flat_positions.push(u32::try_from(p).map_err(|_| FerrumError::Overflow {
                    context: "CPU paged batch RoPE position",
                })?);
            }
            seq_spans.push((
                tok_offset,
                seq_len,
                entry.start_pos,
                block_ids,
                entry.compute_logits,
            ));
        }

        let total_tokens = flat_tokens.len();
        let mut h = vec![0.0_f32; total_tokens * hidden];
        for (s, &tok) in flat_tokens.iter().enumerate() {
            let src = (tok as usize) * hidden;
            let dst = s * hidden;
            h[dst..dst + hidden].copy_from_slice(&self.embed_tokens[src..src + hidden]);
        }

        let mut norm_buf = vec![0.0_f32; total_tokens * hidden];
        let mut q_shd = vec![0.0_f32; total_tokens * q_dim];
        let mut k_shd = vec![0.0_f32; total_tokens * kv_dim];
        let mut v_shd = vec![0.0_f32; total_tokens * kv_dim];
        let mut q_hsd = vec![0.0_f32; h_q * total_tokens * head_dim];
        let mut k_hsd = vec![0.0_f32; h_kv * total_tokens * head_dim];
        let mut v_hsd = vec![0.0_f32; h_kv * total_tokens * head_dim];
        let mut attn_shd = vec![0.0_f32; total_tokens * q_dim];
        let mut o_out = vec![0.0_f32; total_tokens * hidden];
        let mut gate_buf = vec![0.0_f32; total_tokens * inter];
        let mut up_buf = vec![0.0_f32; total_tokens * inter];
        let mut mlp_mid = vec![0.0_f32; total_tokens * inter];
        let mut mlp_out = vec![0.0_f32; total_tokens * hidden];

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            rms_norm_rows(
                &h,
                &layer.input_layernorm,
                &mut norm_buf,
                total_tokens,
                hidden,
                self.config.rms_norm_eps,
            );
            linear_nt_into(
                &norm_buf,
                &layer.q_proj_weight,
                Some(&layer.q_proj_bias),
                &mut q_shd,
                total_tokens,
                hidden,
                q_dim,
            );
            linear_nt_into(
                &norm_buf,
                &layer.k_proj_weight,
                Some(&layer.k_proj_bias),
                &mut k_shd,
                total_tokens,
                hidden,
                kv_dim,
            );
            linear_nt_into(
                &norm_buf,
                &layer.v_proj_weight,
                Some(&layer.v_proj_bias),
                &mut v_shd,
                total_tokens,
                hidden,
                kv_dim,
            );

            transpose_shd_to_hsd(&q_shd, &mut q_hsd, total_tokens, h_q, head_dim);
            transpose_shd_to_hsd(&k_shd, &mut k_hsd, total_tokens, h_kv, head_dim);
            transpose_shd_to_hsd(&v_shd, &mut v_hsd, total_tokens, h_kv, head_dim);

            apply_rope_inplace(
                &mut q_hsd,
                h_q,
                total_tokens,
                head_dim,
                &flat_positions,
                self.config.rope_theta,
            );
            apply_rope_inplace(
                &mut k_hsd,
                h_kv,
                total_tokens,
                head_dim,
                &flat_positions,
                self.config.rope_theta,
            );

            // Scatter K/V for each sequence slice into the shared physical pool.
            for (entry, &(tok_off, seq_len, start_pos, _, _)) in
                entries.iter().zip(seq_spans.iter())
            {
                let mut k_slice = vec![0.0_f32; h_kv * seq_len * head_dim];
                let mut v_slice = vec![0.0_f32; h_kv * seq_len * head_dim];
                for hk in 0..h_kv {
                    let src = (hk * total_tokens + tok_off) * head_dim;
                    let dst = (hk * seq_len) * head_dim;
                    k_slice[dst..dst + seq_len * head_dim]
                        .copy_from_slice(&k_hsd[src..src + seq_len * head_dim]);
                    v_slice[dst..dst + seq_len * head_dim]
                        .copy_from_slice(&v_hsd[src..src + seq_len * head_dim]);
                }
                pool.write_layer(
                    layer_idx,
                    entry.block_table,
                    &k_slice,
                    &v_slice,
                    start_pos,
                    seq_len,
                )?;
            }

            // Compute paged causal GQA attention per sequence slice directly into packed `attn_shd`.
            let (k_pool, v_pool) = pool.layer_kv(layer_idx)?;
            for &(tok_off, seq_len, start_pos, ref block_ids, _) in &seq_spans {
                let mut q_slice = vec![0.0_f32; h_q * seq_len * head_dim];
                for hq in 0..h_q {
                    let src = (hq * total_tokens + tok_off) * head_dim;
                    let dst = (hq * seq_len) * head_dim;
                    q_slice[dst..dst + seq_len * head_dim]
                        .copy_from_slice(&q_hsd[src..src + seq_len * head_dim]);
                }
                let out_slice = &mut attn_shd[tok_off * q_dim..(tok_off + seq_len) * q_dim];
                causal_gqa_attention_from_paged_pool(
                    &q_slice,
                    k_pool,
                    v_pool,
                    block_ids,
                    out_slice,
                    h_q,
                    h_kv,
                    seq_len,
                    head_dim,
                    pool.block_size(),
                    start_pos,
                );
            }

            linear_nt_into(
                &attn_shd,
                &layer.o_proj_weight,
                None,
                &mut o_out,
                total_tokens,
                q_dim,
                hidden,
            );
            for (dst, &delta) in h.iter_mut().zip(o_out.iter()) {
                *dst += delta;
            }

            rms_norm_rows(
                &h,
                &layer.post_attention_layernorm,
                &mut norm_buf,
                total_tokens,
                hidden,
                self.config.rms_norm_eps,
            );
            linear_nt_into(
                &norm_buf,
                &layer.gate_proj_weight,
                None,
                &mut gate_buf,
                total_tokens,
                hidden,
                inter,
            );
            linear_nt_into(
                &norm_buf,
                &layer.up_proj_weight,
                None,
                &mut up_buf,
                total_tokens,
                hidden,
                inter,
            );
            for ((dst, &g), &u) in mlp_mid.iter_mut().zip(gate_buf.iter()).zip(up_buf.iter()) {
                *dst = (g / (1.0_f32 + (-g).exp())) * u;
            }
            linear_nt_into(
                &mlp_mid,
                &layer.down_proj_weight,
                None,
                &mut mlp_out,
                total_tokens,
                inter,
                hidden,
            );
            for (dst, &delta) in h.iter_mut().zip(mlp_out.iter()) {
                *dst += delta;
            }
        }

        rms_norm_rows(
            &h,
            &self.final_norm,
            &mut norm_buf,
            total_tokens,
            hidden,
            self.config.rms_norm_eps,
        );

        let lm_weight = self.lm_head.as_deref().unwrap_or(&self.embed_tokens);
        let mut results = Vec::with_capacity(entries.len());
        for &(tok_off, seq_len, _, _, compute_logits) in &seq_spans {
            if compute_logits {
                let last_row = tok_off + seq_len - 1;
                let last_hidden = &norm_buf[last_row * hidden..(last_row + 1) * hidden];
                let mut logits = vec![0.0_f32; vocab_size];
                linear_nt_into(
                    last_hidden,
                    lm_weight,
                    None,
                    &mut logits,
                    1,
                    hidden,
                    vocab_size,
                );
                results.push(Some(logits));
            } else {
                results.push(None);
            }
        }
        Ok(results)
    }

    /// Runs prompt prefill over `token_ids`, populating `cache` and returning the last
    /// token's `[vocab_size]` FP32 logits.
    pub fn forward_prefill(&self, token_ids: &[u32], cache: &mut CpuKvCache) -> Result<Vec<f32>> {
        let trace = self.forward_internal(token_ids, cache, false)?;
        Ok(trace.last_token_logits)
    }

    /// Runs single-token autoregressive decode, appending one K/V slot to `cache` and
    /// returning `[vocab_size]` FP32 logits.
    pub fn forward_decode(&self, token_id: u32, cache: &mut CpuKvCache) -> Result<Vec<f32>> {
        let trace = self.forward_internal(&[token_id], cache, false)?;
        Ok(trace.last_token_logits)
    }

    /// Runs forward pass over `token_ids`, populating `cache` and returning **every** token's
    /// logits flattened as `[token_ids.len() * vocab_size]` (used for perplexity and speculative verification).
    pub fn forward_all_logits(
        &self,
        token_ids: &[u32],
        cache: &mut CpuKvCache,
    ) -> Result<Vec<f32>> {
        let (_, all_logits) = self.forward_internal_ex(token_ids, cache, false, true)?;
        Ok(all_logits)
    }

    /// Runs forward pass while capturing embedding, every layer's post-residual hidden
    /// state, final norm state, and final logits for P03-T04 differential verification.
    pub fn forward_with_trace(
        &self,
        token_ids: &[u32],
        cache: &mut CpuKvCache,
    ) -> Result<ForwardTrace> {
        self.forward_internal(token_ids, cache, true)
    }

    fn forward_internal(
        &self,
        token_ids: &[u32],
        cache: &mut CpuKvCache,
        capture_trace: bool,
    ) -> Result<ForwardTrace> {
        let (trace, _) = self.forward_internal_ex(token_ids, cache, capture_trace, false)?;
        Ok(trace)
    }

    fn forward_internal_ex(
        &self,
        token_ids: &[u32],
        cache: &mut CpuKvCache,
        capture_trace: bool,
        return_all_logits: bool,
    ) -> Result<(ForwardTrace, Vec<f32>)> {
        if token_ids.is_empty() {
            return Err(FerrumError::invalid_input(
                "forward pass requires at least one token ID",
            ));
        }

        let seq_len = token_ids.len();
        let start_pos = cache.validate_append(seq_len)?;
        if start_pos + seq_len > self.config.max_position_embeddings {
            return Err(FerrumError::OutOfBounds {
                message: format!(
                    "sequence end {} exceeds max_position_embeddings {}",
                    start_pos + seq_len,
                    self.config.max_position_embeddings
                ),
            });
        }

        let hidden = self.config.hidden_size;
        let inter = self.config.intermediate_size;
        let h_q = self.config.num_attention_heads;
        let h_kv = self.config.num_key_value_heads;
        let head_dim = self.config.head_dim();
        let q_dim = self.config.q_dim();
        let kv_dim = self.config.kv_dim();
        let vocab_size = self.config.vocab_size;

        // 1. Validate token IDs and look up embeddings -> [seq_len, hidden].
        let mut h = vec![0.0_f32; seq_len * hidden];
        for (s, &tok) in token_ids.iter().enumerate() {
            let idx = tok as usize;
            if idx >= vocab_size {
                return Err(FerrumError::OutOfBounds {
                    message: format!("token ID {tok} out of bounds for vocab_size {vocab_size}"),
                });
            }
            let src = idx * hidden;
            let dst = s * hidden;
            h[dst..dst + hidden].copy_from_slice(&self.embed_tokens[src..src + hidden]);
        }

        let embedding_hidden = if capture_trace { h.clone() } else { Vec::new() };
        let mut layer_outputs = if capture_trace {
            Vec::with_capacity(self.layers.len())
        } else {
            Vec::new()
        };

        let positions: Vec<u32> = (start_pos..start_pos + seq_len)
            .map(|p| {
                u32::try_from(p).map_err(|_| FerrumError::Overflow {
                    context: "RoPE position u32 conversion",
                })
            })
            .collect::<Result<Vec<_>>>()?;

        // Reusable scratch buffers across layers.
        let mut norm_buf = vec![0.0_f32; seq_len * hidden];
        let mut q_shd = vec![0.0_f32; seq_len * q_dim];
        let mut k_shd = vec![0.0_f32; seq_len * kv_dim];
        let mut v_shd = vec![0.0_f32; seq_len * kv_dim];
        let mut q_hsd = vec![0.0_f32; h_q * seq_len * head_dim];
        let mut k_hsd = vec![0.0_f32; h_kv * seq_len * head_dim];
        let mut v_hsd = vec![0.0_f32; h_kv * seq_len * head_dim];
        let mut attn_shd = vec![0.0_f32; seq_len * q_dim];
        let mut o_out = vec![0.0_f32; seq_len * hidden];
        let mut gate_buf = vec![0.0_f32; seq_len * inter];
        let mut up_buf = vec![0.0_f32; seq_len * inter];
        let mut mlp_mid = vec![0.0_f32; seq_len * inter];
        let mut mlp_out = vec![0.0_f32; seq_len * hidden];

        // 2. Transformer decoder layers.
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            // 2a. Pre-attention RMSNorm
            rms_norm_rows(
                &h,
                &layer.input_layernorm,
                &mut norm_buf,
                seq_len,
                hidden,
                self.config.rms_norm_eps,
            );

            // 2b. Q/K/V linear projections + Qwen2 attention biases
            linear_nt_into(
                &norm_buf,
                &layer.q_proj_weight,
                Some(&layer.q_proj_bias),
                &mut q_shd,
                seq_len,
                hidden,
                q_dim,
            );
            linear_nt_into(
                &norm_buf,
                &layer.k_proj_weight,
                Some(&layer.k_proj_bias),
                &mut k_shd,
                seq_len,
                hidden,
                kv_dim,
            );
            linear_nt_into(
                &norm_buf,
                &layer.v_proj_weight,
                Some(&layer.v_proj_bias),
                &mut v_shd,
                seq_len,
                hidden,
                kv_dim,
            );

            // 2c. Head split [S, H, D] -> [H, S, D] and half-split RoPE on Q & K
            transpose_shd_to_hsd(&q_shd, &mut q_hsd, seq_len, h_q, head_dim);
            transpose_shd_to_hsd(&k_shd, &mut k_hsd, seq_len, h_kv, head_dim);
            transpose_shd_to_hsd(&v_shd, &mut v_hsd, seq_len, h_kv, head_dim);

            apply_rope_inplace(
                &mut q_hsd,
                h_q,
                seq_len,
                head_dim,
                &positions,
                self.config.rope_theta,
            );
            apply_rope_inplace(
                &mut k_hsd,
                h_kv,
                seq_len,
                head_dim,
                &positions,
                self.config.rope_theta,
            );

            // 2d. Append K, V into contiguous KV cache
            cache.append_layer(layer_idx, &k_hsd, &v_hsd, start_pos, seq_len)?;

            // 2e. Causal GQA scaled dot-product attention reading full cached prefix
            let (k_cache, v_cache) = cache.layer_kv(layer_idx)?;
            causal_gqa_attention_from_cache(
                &q_hsd,
                k_cache,
                v_cache,
                &mut attn_shd,
                h_q,
                h_kv,
                seq_len,
                head_dim,
                cache.max_seq_len(),
                start_pos,
            );

            // 2f. Output projection (no bias in Qwen2) + residual add
            linear_nt_into(
                &attn_shd,
                &layer.o_proj_weight,
                None,
                &mut o_out,
                seq_len,
                q_dim,
                hidden,
            );
            for (dst, &delta) in h.iter_mut().zip(o_out.iter()) {
                *dst += delta;
            }

            // 2g. Post-attention RMSNorm + SwiGLU MLP + residual add
            rms_norm_rows(
                &h,
                &layer.post_attention_layernorm,
                &mut norm_buf,
                seq_len,
                hidden,
                self.config.rms_norm_eps,
            );
            linear_nt_into(
                &norm_buf,
                &layer.gate_proj_weight,
                None,
                &mut gate_buf,
                seq_len,
                hidden,
                inter,
            );
            linear_nt_into(
                &norm_buf,
                &layer.up_proj_weight,
                None,
                &mut up_buf,
                seq_len,
                hidden,
                inter,
            );
            for ((dst, &g), &u) in mlp_mid.iter_mut().zip(gate_buf.iter()).zip(up_buf.iter()) {
                *dst = (g / (1.0_f32 + (-g).exp())) * u;
            }
            linear_nt_into(
                &mlp_mid,
                &layer.down_proj_weight,
                None,
                &mut mlp_out,
                seq_len,
                inter,
                hidden,
            );
            for (dst, &delta) in h.iter_mut().zip(mlp_out.iter()) {
                *dst += delta;
            }

            if capture_trace {
                layer_outputs.push(h.clone());
            }
        }

        // Commit sequence positions after all layers succeed.
        cache.advance_seq_len(seq_len)?;

        // 3. Final RMSNorm
        rms_norm_rows(
            &h,
            &self.final_norm,
            &mut norm_buf,
            seq_len,
            hidden,
            self.config.rms_norm_eps,
        );
        let final_norm_hidden = if capture_trace {
            norm_buf.clone()
        } else {
            Vec::new()
        };

        // 4. LM head projection on either all tokens (`return_all_logits`) or strictly the final token.
        let lm_weight = self.lm_head.as_deref().unwrap_or(&self.embed_tokens);
        let (last_token_logits, all_logits) = if return_all_logits {
            let mut all = vec![0.0_f32; seq_len * vocab_size];
            linear_nt_into(
                &norm_buf, lm_weight, None, &mut all, seq_len, hidden, vocab_size,
            );
            let last = all[(seq_len - 1) * vocab_size..seq_len * vocab_size].to_vec();
            (last, all)
        } else {
            let last_hidden = &norm_buf[(seq_len - 1) * hidden..seq_len * hidden];
            let mut last = vec![0.0_f32; vocab_size];
            linear_nt_into(
                last_hidden,
                lm_weight,
                None,
                &mut last,
                1,
                hidden,
                vocab_size,
            );
            (last, Vec::new())
        };

        Ok((
            ForwardTrace {
                seq_len,
                embedding_hidden,
                layer_outputs,
                final_norm_hidden,
                last_token_logits,
            },
            all_logits,
        ))
    }
}

pub(crate) fn rms_norm_rows(
    x: &[f32],
    weight: &[f32],
    out: &mut [f32],
    rows: usize,
    hidden: usize,
    eps: f32,
) {
    let inv_h = 1.0_f32 / (hidden as f32);
    for r in 0..rows {
        let row = &x[r * hidden..(r + 1) * hidden];
        let dst = &mut out[r * hidden..(r + 1) * hidden];
        let sum_sq: f32 = row.iter().map(|&v| v * v).sum();
        let inv_rms = 1.0_f32 / (sum_sq * inv_h + eps).sqrt();
        for ((o, &v), &w) in dst.iter_mut().zip(row.iter()).zip(weight.iter()) {
            *o = v * inv_rms * w;
        }
    }
}

/// Cache-friendly contiguous dot-product linear layer: `Y[M, N] = X[M, K] @ W[N, K]^T (+ bias)`.
pub(crate) fn linear_nt_into(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) {
    for row in 0..m {
        let x_row = &x[row * k..(row + 1) * k];
        let out_row = &mut out[row * n..(row + 1) * n];
        for col in 0..n {
            let w_row = &w[col * k..(col + 1) * k];
            let mut acc = bias.map_or(0.0_f32, |b| b[col]);
            for i in 0..k {
                acc += x_row[i] * w_row[i];
            }
            out_row[col] = acc;
        }
    }
}

pub(crate) fn transpose_shd_to_hsd(
    src: &[f32],
    dst: &mut [f32],
    seq_len: usize,
    heads: usize,
    head_dim: usize,
) {
    for h in 0..heads {
        for s in 0..seq_len {
            let src_off = (s * heads + h) * head_dim;
            let dst_off = (h * seq_len + s) * head_dim;
            dst[dst_off..dst_off + head_dim].copy_from_slice(&src[src_off..src_off + head_dim]);
        }
    }
}

pub(crate) fn apply_rope_inplace(
    x: &mut [f32],
    heads: usize,
    seq_len: usize,
    head_dim: usize,
    positions: &[u32],
    rope_theta: f32,
) {
    let half = head_dim / 2;
    let theta_f64 = f64::from(rope_theta);
    let inv_freq: Vec<f64> = (0..half)
        .map(|i| theta_f64.powf(-2.0 * (i as f64) / (head_dim as f64)))
        .collect();

    let mut cos_table = Vec::with_capacity(seq_len * half);
    let mut sin_table = Vec::with_capacity(seq_len * half);
    for &pos in positions {
        let pos_f64 = f64::from(pos);
        for &freq in &inv_freq {
            let angle = pos_f64 * freq;
            cos_table.push(angle.cos() as f32);
            sin_table.push(angle.sin() as f32);
        }
    }

    for h in 0..heads {
        for s in 0..seq_len {
            let base = (h * seq_len + s) * head_dim;
            let trig = s * half;
            for i in 0..half {
                let x0 = x[base + i];
                let x1 = x[base + half + i];
                let c = cos_table[trig + i];
                let sn = sin_table[trig + i];
                x[base + i] = x0 * c - x1 * sn;
                x[base + half + i] = x1 * c + x0 * sn;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn causal_gqa_attention_from_cache(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    out_shd: &mut [f32],
    h_q: usize,
    h_kv: usize,
    s_q: usize,
    head_dim: usize,
    max_seq_len: usize,
    start_pos: usize,
) {
    let scale = 1.0_f32 / (head_dim as f32).sqrt();
    let group_size = h_q / h_kv;
    let max_attended = start_pos + s_q;
    let mut scores = vec![0.0_f32; max_attended];

    for hq in 0..h_q {
        let hkv = hq / group_size;
        let k_head_off = hkv * max_seq_len * head_dim;
        let v_head_off = hkv * max_seq_len * head_dim;

        for qi in 0..s_q {
            let q_off = (hq * s_q + qi) * head_dim;
            let q_vec = &q[q_off..q_off + head_dim];
            let attended_len = start_pos + qi + 1;

            let mut max_score = f32::NEG_INFINITY;
            for (ki, slot) in scores[..attended_len].iter_mut().enumerate() {
                let k_off = k_head_off + ki * head_dim;
                let k_vec = &k_cache[k_off..k_off + head_dim];
                let dot: f32 = q_vec
                    .iter()
                    .zip(k_vec.iter())
                    .map(|(&qv, &kv)| qv * kv)
                    .sum();
                let scaled = dot * scale;
                *slot = scaled;
                if scaled > max_score {
                    max_score = scaled;
                }
            }

            let mut sum_exp = 0.0_f32;
            for slot in &mut scores[..attended_len] {
                let e = (*slot - max_score).exp();
                *slot = e;
                sum_exp += e;
            }
            let inv_sum = 1.0_f32 / sum_exp;

            let out_off = (qi * h_q + hq) * head_dim;
            let out_vec = &mut out_shd[out_off..out_off + head_dim];
            out_vec.fill(0.0);

            for (ki, &unnorm) in scores[..attended_len].iter().enumerate() {
                let prob = unnorm * inv_sum;
                let v_off = v_head_off + ki * head_dim;
                let v_vec = &v_cache[v_off..v_off + head_dim];
                for (o, &vv) in out_vec.iter_mut().zip(v_vec.iter()) {
                    *o += prob * vv;
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn causal_gqa_attention_from_paged_pool(
    q: &[f32],
    k_pool: &[f32],
    v_pool: &[f32],
    block_ids: &[u32],
    out_shd: &mut [f32],
    h_q: usize,
    h_kv: usize,
    s_q: usize,
    head_dim: usize,
    block_size: usize,
    start_pos: usize,
) {
    let scale = 1.0_f32 / (head_dim as f32).sqrt();
    let group_size = h_q / h_kv;
    let max_attended = start_pos + s_q;
    let mut scores = vec![0.0_f32; max_attended];

    for hq in 0..h_q {
        let hkv = hq / group_size;

        for qi in 0..s_q {
            let q_off = (hq * s_q + qi) * head_dim;
            let q_vec = &q[q_off..q_off + head_dim];
            let attended_len = start_pos + qi + 1;

            let mut max_score = f32::NEG_INFINITY;
            for (ki, slot) in scores[..attended_len].iter_mut().enumerate() {
                let phys_blk = block_ids[ki / block_size] as usize;
                let blk_off = ki % block_size;
                let k_off = ((phys_blk * h_kv + hkv) * block_size + blk_off) * head_dim;
                let k_vec = &k_pool[k_off..k_off + head_dim];
                let dot: f32 = q_vec
                    .iter()
                    .zip(k_vec.iter())
                    .map(|(&qv, &kv)| qv * kv)
                    .sum();
                let scaled = dot * scale;
                *slot = scaled;
                if scaled > max_score {
                    max_score = scaled;
                }
            }

            let mut sum_exp = 0.0_f32;
            for slot in &mut scores[..attended_len] {
                let e = (*slot - max_score).exp();
                *slot = e;
                sum_exp += e;
            }
            let inv_sum = 1.0_f32 / sum_exp;

            let out_off = (qi * h_q + hq) * head_dim;
            let out_vec = &mut out_shd[out_off..out_off + head_dim];
            out_vec.fill(0.0);

            for (ki, &unnorm) in scores[..attended_len].iter().enumerate() {
                let prob = unnorm * inv_sum;
                let phys_blk = block_ids[ki / block_size] as usize;
                let blk_off = ki % block_size;
                let v_off = ((phys_blk * h_kv + hkv) * block_size + blk_off) * head_dim;
                let v_vec = &v_pool[v_off..v_off + head_dim];
                for (o, &vv) in out_vec.iter_mut().zip(v_vec.iter()) {
                    *o += prob * vv;
                }
            }
        }
    }
}
