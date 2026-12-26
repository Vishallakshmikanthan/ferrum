//! CPU reference quantized Qwen2 inference (`W8` per-row INT8 & `W4` groupwise INT4)
//! and numerically stable teacher-forced perplexity evaluation (Phase P08-T01).
//!
//! 100% safe Rust (`#![forbid(unsafe_code)]`). Quantizes linear projection weights
//! (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`, and
//! optionally `lm_head`) while keeping embeddings, RMSNorm scales, and Q/K/V biases
//! in FP32 for numerical stability.

use ferrum_core::{DType, FerrumError, Result};
use ferrum_model::{Qwen2Config, Qwen2LayerWeights, Qwen2Weights};
use ferrum_tensor::{
    QuantErrorStats, QuantScheme, QuantizedInt4Matrix, QuantizedInt8Matrix, Tensor,
};
use serde::{Deserialize, Serialize};

use crate::forward_cpu::{
    apply_rope_inplace, causal_gqa_attention_from_cache, linear_nt_into, rms_norm_rows,
    transpose_shd_to_hsd,
};
use crate::kv_cache::CpuKvCache;

/// Configuration selecting a weight-only quantization scheme for a Qwen2 model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuantizedWeightConfig {
    /// Weight-only integer quantization format (`Int8PerRow` or `Int4Groupwise`).
    pub scheme: QuantScheme,
    /// Whether to also quantize the tied/untied output `lm_head` projection.
    ///
    /// Note: Even when `true`, token embedding lookups keep `embed_tokens` in floating point
    /// (or separate quantized LM head storage), which we account for honestly in memory reports.
    pub quantize_lm_head: bool,
}

/// Auditable memory footprint and reconstruction accuracy summary for a quantized Qwen2 model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantizedMemoryReport {
    /// Human-readable quantization format label (`w8_per_row`, `w4_g128`, etc.).
    pub scheme_label: String,
    /// Whether `lm_head` was quantized in addition to decoder linear layers.
    pub quantize_lm_head: bool,
    /// Unquantized `BF16` weight bytes (respecting tied `embed_tokens` / `lm_head`).
    pub bf16_total_bytes: usize,
    /// Unquantized `BF16` bytes strictly in the `7 * num_layers` decoder linear projections.
    pub bf16_linear_bytes: usize,
    /// Quantized bytes in decoder linear projections (using `FP16` scales, matching GPU storage).
    pub quantized_linear_bytes_fp16_scales: usize,
    /// Total model weight bytes (quantized linear + optional quantized `lm_head` + unquantized embed/norms/biases in `BF16`, `FP16` scales).
    pub quantized_total_bytes_gpu_est: usize,
    /// Total CPU reference weight bytes (quantized linear + `FP32` scales + `FP32` embed/norms/biases).
    pub quantized_total_bytes_cpu: usize,
    /// Compression ratio of decoder linear weights vs `BF16`.
    pub linear_compression_vs_bf16: f64,
    /// End-to-end model weight compression ratio vs `BF16` (`bf16_total / quantized_total_gpu_est`).
    pub total_compression_vs_bf16: f64,
    /// Mean elementwise RMSE across all quantized linear matrices.
    pub mean_weight_rmse: f64,
    /// Worst elementwise absolute reconstruction error across all quantized linear matrices.
    pub max_weight_abs_err: f32,
    /// Lowest cosine similarity observed on any quantized linear matrix.
    pub min_weight_cosine: f64,
}

/// Teacher-forced next-token cross-entropy perplexity evaluation metrics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PerplexityMetrics {
    /// Total input sequence length `T`.
    pub num_tokens: usize,
    /// Number of predicted next tokens (`T - 1`).
    pub num_predicted_tokens: usize,
    /// Mean negative log-likelihood in nats (`-mean(log p(x_{t+1} | x_{<=t}))`).
    pub mean_nll: f64,
    /// Perplexity `exp(mean_nll)`.
    pub perplexity: f64,
}

/// Computes exact teacher-forced perplexity from `[T * vocab_size]` next-token logits using
/// numerically stable FP64 log-sum-exp.
pub fn evaluate_perplexity_from_logits(
    token_ids: &[u32],
    all_logits: &[f32],
    vocab_size: usize,
) -> Result<PerplexityMetrics> {
    if token_ids.len() < 2 {
        return Err(FerrumError::invalid_input(
            "perplexity evaluation requires at least 2 tokens",
        ));
    }
    let expected_len = token_ids
        .len()
        .checked_mul(vocab_size)
        .ok_or(FerrumError::Overflow {
            context: "perplexity logits len",
        })?;
    if all_logits.len() != expected_len {
        return Err(FerrumError::InvalidShape {
            message: format!(
                "perplexity logits length mismatch: expected {expected_len} for [{} x {vocab_size}], got {}",
                token_ids.len(),
                all_logits.len()
            ),
        });
    }

    let n_pred = token_ids.len() - 1;
    let mut nll_sum = 0.0_f64;

    for t in 0..n_pred {
        let target = token_ids[t + 1] as usize;
        if target >= vocab_size {
            return Err(FerrumError::OutOfBounds {
                message: format!(
                    "target token {target} at position {} out of bounds for vocab_size {vocab_size}",
                    t + 1
                ),
            });
        }
        let row = &all_logits[t * vocab_size..(t + 1) * vocab_size];
        let mut max_z = f64::NEG_INFINITY;
        for &z in row {
            if !z.is_finite() {
                return Err(FerrumError::invalid_input(format!(
                    "non-finite logit {z} encountered at perplexity step {t}"
                )));
            }
            let zf = f64::from(z);
            if zf > max_z {
                max_z = zf;
            }
        }
        let mut sum_exp = 0.0_f64;
        for &z in row {
            sum_exp += (f64::from(z) - max_z).exp();
        }
        let log_prob_target = (f64::from(row[target]) - max_z) - sum_exp.ln();
        nll_sum += -log_prob_target;
    }

    let mean_nll = nll_sum / (n_pred as f64);
    Ok(PerplexityMetrics {
        num_tokens: token_ids.len(),
        num_predicted_tokens: n_pred,
        mean_nll,
        perplexity: mean_nll.exp(),
    })
}

enum QuantMatrix {
    Int8(QuantizedInt8Matrix),
    Int4(QuantizedInt4Matrix),
}

impl QuantMatrix {
    fn quantize_tensor(tensor: &Tensor, scheme: QuantScheme) -> Result<(Self, QuantErrorStats)> {
        let dims = tensor.shape().dims();
        if dims.len() != 2 {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "expected 2-D weight tensor for quantization, got {:?}",
                    dims
                ),
            });
        }
        let rows = dims[0];
        let cols = dims[1];
        let f32_data = tensor.to_vec_f32()?;
        match scheme {
            QuantScheme::Int8PerRow => {
                let q = QuantizedInt8Matrix::quantize_f32(&f32_data, rows, cols)?;
                let stats = q.error_stats_against(&f32_data)?;
                Ok((Self::Int8(q), stats))
            }
            QuantScheme::Int4Groupwise { group_size } => {
                let q = QuantizedInt4Matrix::quantize_f32(&f32_data, rows, cols, group_size)?;
                let stats = q.error_stats_against(&f32_data)?;
                Ok((Self::Int4(q), stats))
            }
        }
    }

    fn dequantize_f32(&self) -> Vec<f32> {
        match self {
            Self::Int8(q) => q.dequantize_f32(),
            Self::Int4(q) => q.dequantize_f32(),
        }
    }

    fn storage_bytes_cpu(&self) -> usize {
        match self {
            Self::Int8(q) => q.storage_bytes(),
            Self::Int4(q) => q.storage_bytes(),
        }
    }

    fn storage_bytes_fp16_scales(&self) -> usize {
        match self {
            Self::Int8(q) => q.storage_bytes_fp16_scales(),
            Self::Int4(q) => q.storage_bytes_fp16_scales(),
        }
    }

    fn linear_nt_into(
        &self,
        x: &[f32],
        bias: Option<&[f32]>,
        out: &mut [f32],
        m: usize,
    ) -> Result<()> {
        match self {
            Self::Int8(q) => q.linear_nt_into(x, bias, out, m),
            Self::Int4(q) => q.linear_nt_into(x, bias, out, m),
        }
    }
}

struct QuantizedCpuLayer {
    input_layernorm: Vec<f32>,
    q_proj: QuantMatrix,
    q_proj_bias: Vec<f32>,
    k_proj: QuantMatrix,
    k_proj_bias: Vec<f32>,
    v_proj: QuantMatrix,
    v_proj_bias: Vec<f32>,
    o_proj: QuantMatrix,
    post_attention_layernorm: Vec<f32>,
    gate_proj: QuantMatrix,
    up_proj: QuantMatrix,
    down_proj: QuantMatrix,
}

/// Pure-Rust weight-only quantized CPU reference engine for `Qwen2ForCausalLM`.
pub struct QuantizedCpuQwen2Engine {
    config: Qwen2Config,
    quant_cfg: QuantizedWeightConfig,
    memory_report: QuantizedMemoryReport,
    embed_tokens: Vec<f32>,
    layers: Vec<QuantizedCpuLayer>,
    final_norm: Vec<f32>,
    lm_head_quant: Option<QuantMatrix>,
    lm_head_f32: Option<Vec<f32>>,
}

impl std::fmt::Debug for QuantizedCpuQwen2Engine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QuantizedCpuQwen2Engine")
            .field("scheme", &self.quant_cfg.scheme)
            .field("quantize_lm_head", &self.quant_cfg.quantize_lm_head)
            .field("num_layers", &self.config.num_hidden_layers)
            .finish()
    }
}

impl QuantizedCpuQwen2Engine {
    /// Quantizes all decoder linear weights (and optionally `lm_head`) from validated [`Qwen2Weights`].
    pub fn from_weights(weights: &Qwen2Weights, quant_cfg: QuantizedWeightConfig) -> Result<Self> {
        weights.config.validate()?;
        let scheme = quant_cfg.scheme;

        let embed_tokens = weights.embed_tokens.to_vec_f32()?;
        let final_norm = weights.final_norm.to_vec_f32()?;

        let mut bf16_linear_bytes = 0usize;
        let mut q_linear_fp16_bytes = 0usize;
        let mut q_linear_cpu_bytes = 0usize;
        let mut non_linear_bf16_bytes =
            (embed_tokens.len() + final_norm.len()) * DType::Bf16.size_bytes();
        let mut non_linear_cpu_bytes = (embed_tokens.len() + final_norm.len()) * 4;

        let mut rmse_sum = 0.0_f64;
        let mut rmse_count = 0usize;
        let mut max_abs_err = 0.0_f32;
        let mut min_cosine = 1.0_f64;

        let mut record_mat =
            |tensor: &Tensor, mat: &QuantMatrix, st: QuantErrorStats, is_decoder_linear: bool| {
                if is_decoder_linear {
                    bf16_linear_bytes += tensor.numel() * 2;
                    q_linear_fp16_bytes += mat.storage_bytes_fp16_scales();
                    q_linear_cpu_bytes += mat.storage_bytes_cpu();
                }
                rmse_sum += st.rmse;
                rmse_count += 1;
                if st.max_abs_err > max_abs_err {
                    max_abs_err = st.max_abs_err;
                }
                if st.cosine_similarity < min_cosine {
                    min_cosine = st.cosine_similarity;
                }
            };

        let mut layers = Vec::with_capacity(weights.layers.len());
        for layer in &weights.layers {
            let input_layernorm = layer.input_layernorm.to_vec_f32()?;
            let q_proj_bias = layer.q_proj_bias.to_vec_f32()?;
            let k_proj_bias = layer.k_proj_bias.to_vec_f32()?;
            let v_proj_bias = layer.v_proj_bias.to_vec_f32()?;
            let post_attention_layernorm = layer.post_attention_layernorm.to_vec_f32()?;

            let aux_elems = input_layernorm.len()
                + q_proj_bias.len()
                + k_proj_bias.len()
                + v_proj_bias.len()
                + post_attention_layernorm.len();
            non_linear_bf16_bytes += aux_elems * 2;
            non_linear_cpu_bytes += aux_elems * 4;

            let (q_proj, s_q) = QuantMatrix::quantize_tensor(&layer.q_proj_weight, scheme)?;
            record_mat(&layer.q_proj_weight, &q_proj, s_q, true);
            let (k_proj, s_k) = QuantMatrix::quantize_tensor(&layer.k_proj_weight, scheme)?;
            record_mat(&layer.k_proj_weight, &k_proj, s_k, true);
            let (v_proj, s_v) = QuantMatrix::quantize_tensor(&layer.v_proj_weight, scheme)?;
            record_mat(&layer.v_proj_weight, &v_proj, s_v, true);
            let (o_proj, s_o) = QuantMatrix::quantize_tensor(&layer.o_proj_weight, scheme)?;
            record_mat(&layer.o_proj_weight, &o_proj, s_o, true);
            let (gate_proj, s_g) = QuantMatrix::quantize_tensor(&layer.gate_proj_weight, scheme)?;
            record_mat(&layer.gate_proj_weight, &gate_proj, s_g, true);
            let (up_proj, s_u) = QuantMatrix::quantize_tensor(&layer.up_proj_weight, scheme)?;
            record_mat(&layer.up_proj_weight, &up_proj, s_u, true);
            let (down_proj, s_d) = QuantMatrix::quantize_tensor(&layer.down_proj_weight, scheme)?;
            record_mat(&layer.down_proj_weight, &down_proj, s_d, true);

            layers.push(QuantizedCpuLayer {
                input_layernorm,
                q_proj,
                q_proj_bias,
                k_proj,
                k_proj_bias,
                v_proj,
                v_proj_bias,
                o_proj,
                post_attention_layernorm,
                gate_proj,
                up_proj,
                down_proj,
            });
        }

        let untied_lm_bf16 = if weights.config.tie_word_embeddings {
            0
        } else {
            weights.lm_head.numel() * 2
        };

        let (lm_head_quant, lm_head_f32, extra_lm_gpu_bytes, extra_lm_cpu_bytes) =
            if quant_cfg.quantize_lm_head {
                let (qlm, st) = QuantMatrix::quantize_tensor(&weights.lm_head, scheme)?;
                record_mat(&weights.lm_head, &qlm, st, false);
                let g_bytes = qlm.storage_bytes_fp16_scales();
                let c_bytes = qlm.storage_bytes_cpu();
                (Some(qlm), None, g_bytes, c_bytes)
            } else if weights.config.tie_word_embeddings {
                (None, None, 0, 0)
            } else {
                let lm = weights.lm_head.to_vec_f32()?;
                let g_bytes = lm.len() * 2;
                let c_bytes = lm.len() * 4;
                (None, Some(lm), g_bytes, c_bytes)
            };

        let bf16_total_bytes = bf16_linear_bytes + non_linear_bf16_bytes + untied_lm_bf16;

        let quantized_total_bytes_gpu_est =
            q_linear_fp16_bytes + non_linear_bf16_bytes + extra_lm_gpu_bytes;
        let quantized_total_bytes_cpu =
            q_linear_cpu_bytes + non_linear_cpu_bytes + extra_lm_cpu_bytes;

        let memory_report = QuantizedMemoryReport {
            scheme_label: scheme.label(),
            quantize_lm_head: quant_cfg.quantize_lm_head,
            bf16_total_bytes,
            bf16_linear_bytes,
            quantized_linear_bytes_fp16_scales: q_linear_fp16_bytes,
            quantized_total_bytes_gpu_est,
            quantized_total_bytes_cpu,
            linear_compression_vs_bf16: (bf16_linear_bytes as f64)
                / (q_linear_fp16_bytes.max(1) as f64),
            total_compression_vs_bf16: (bf16_total_bytes as f64)
                / (quantized_total_bytes_gpu_est.max(1) as f64),
            mean_weight_rmse: if rmse_count > 0 {
                rmse_sum / (rmse_count as f64)
            } else {
                0.0
            },
            max_weight_abs_err: max_abs_err,
            min_weight_cosine: min_cosine,
        };

        Ok(Self {
            config: weights.config.clone(),
            quant_cfg,
            memory_report,
            embed_tokens,
            layers,
            final_norm,
            lm_head_quant,
            lm_head_f32,
        })
    }

    /// Borrows the validated model configuration.
    pub fn config(&self) -> &Qwen2Config {
        &self.config
    }

    /// Borrows the exact quantization memory and reconstruction accuracy report.
    pub fn memory_report(&self) -> &QuantizedMemoryReport {
        &self.memory_report
    }

    /// Allocates a matching contiguous FP32 [`CpuKvCache`].
    pub fn create_kv_cache(&self, max_seq_len: usize) -> Result<CpuKvCache> {
        CpuKvCache::new(&self.config, max_seq_len)
    }

    /// Materializes an equivalent dequantized [`Qwen2Weights`] bundle (for fast GPU perplexity
    /// evaluation and differential verification against GPU fused kernels in P08-T02).
    pub fn to_dequantized_weights(&self, template: &Qwen2Weights) -> Result<Qwen2Weights> {
        let make_2d = |data: Vec<f32>, rows: usize, cols: usize| -> Result<Tensor> {
            Tensor::from_f32(data, vec![rows, cols])
        };
        let hidden = self.config.hidden_size;
        let inter = self.config.intermediate_size;
        let q_dim = self.config.q_dim();
        let kv_dim = self.config.kv_dim();
        let vocab_size = self.config.vocab_size;

        let mut layers = Vec::with_capacity(self.layers.len());
        for (idx, ql) in self.layers.iter().enumerate() {
            let tl = &template.layers[idx];
            layers.push(Qwen2LayerWeights {
                input_layernorm: tl.input_layernorm.clone(),
                q_proj_weight: make_2d(ql.q_proj.dequantize_f32(), q_dim, hidden)?,
                q_proj_bias: tl.q_proj_bias.clone(),
                k_proj_weight: make_2d(ql.k_proj.dequantize_f32(), kv_dim, hidden)?,
                k_proj_bias: tl.k_proj_bias.clone(),
                v_proj_weight: make_2d(ql.v_proj.dequantize_f32(), kv_dim, hidden)?,
                v_proj_bias: tl.v_proj_bias.clone(),
                o_proj_weight: make_2d(ql.o_proj.dequantize_f32(), hidden, q_dim)?,
                post_attention_layernorm: tl.post_attention_layernorm.clone(),
                gate_proj_weight: make_2d(ql.gate_proj.dequantize_f32(), inter, hidden)?,
                up_proj_weight: make_2d(ql.up_proj.dequantize_f32(), inter, hidden)?,
                down_proj_weight: make_2d(ql.down_proj.dequantize_f32(), hidden, inter)?,
            });
        }

        let lm_head = if let Some(qlm) = &self.lm_head_quant {
            make_2d(qlm.dequantize_f32(), vocab_size, hidden)?
        } else {
            template.lm_head.clone()
        };

        let mut cfg = template.config.clone();
        if self.lm_head_quant.is_some() {
            cfg.tie_word_embeddings = false;
        }

        Ok(Qwen2Weights {
            config: cfg,
            inventory: template.inventory.clone(),
            embed_tokens: template.embed_tokens.clone(),
            layers,
            final_norm: template.final_norm.clone(),
            lm_head,
        })
    }

    /// Runs a quantized forward pass returning the final token's `[vocab_size]` FP32 logits.
    pub fn forward_prefill(&self, token_ids: &[u32], cache: &mut CpuKvCache) -> Result<Vec<f32>> {
        self.forward_impl(token_ids, cache, false)
    }

    /// Runs single-token quantized decode returning `[vocab_size]` FP32 logits.
    pub fn forward_decode(&self, token_id: u32, cache: &mut CpuKvCache) -> Result<Vec<f32>> {
        self.forward_impl(&[token_id], cache, false)
    }

    /// Runs a quantized forward pass returning **every** token's logits `[token_ids.len() * vocab_size]`.
    pub fn forward_all_logits(
        &self,
        token_ids: &[u32],
        cache: &mut CpuKvCache,
    ) -> Result<Vec<f32>> {
        self.forward_impl(token_ids, cache, true)
    }

    fn forward_impl(
        &self,
        token_ids: &[u32],
        cache: &mut CpuKvCache,
        return_all_logits: bool,
    ) -> Result<Vec<f32>> {
        if token_ids.is_empty() {
            return Err(FerrumError::invalid_input(
                "quantized forward pass requires at least one token ID",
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

        let positions: Vec<u32> = (start_pos..start_pos + seq_len)
            .map(|p| {
                u32::try_from(p).map_err(|_| FerrumError::Overflow {
                    context: "quantized RoPE position u32",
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
            layer.q_proj.linear_nt_into(
                &norm_buf,
                Some(&layer.q_proj_bias),
                &mut q_shd,
                seq_len,
            )?;
            layer.k_proj.linear_nt_into(
                &norm_buf,
                Some(&layer.k_proj_bias),
                &mut k_shd,
                seq_len,
            )?;
            layer.v_proj.linear_nt_into(
                &norm_buf,
                Some(&layer.v_proj_bias),
                &mut v_shd,
                seq_len,
            )?;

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

            cache.append_layer(layer_idx, &k_hsd, &v_hsd, start_pos, seq_len)?;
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

            layer
                .o_proj
                .linear_nt_into(&attn_shd, None, &mut o_out, seq_len)?;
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
            layer
                .gate_proj
                .linear_nt_into(&norm_buf, None, &mut gate_buf, seq_len)?;
            layer
                .up_proj
                .linear_nt_into(&norm_buf, None, &mut up_buf, seq_len)?;
            for ((dst, &g), &u) in mlp_mid.iter_mut().zip(gate_buf.iter()).zip(up_buf.iter()) {
                *dst = (g / (1.0_f32 + (-g).exp())) * u;
            }
            layer
                .down_proj
                .linear_nt_into(&mlp_mid, None, &mut mlp_out, seq_len)?;
            for (dst, &delta) in h.iter_mut().zip(mlp_out.iter()) {
                *dst += delta;
            }
        }

        cache.advance_seq_len(seq_len)?;

        rms_norm_rows(
            &h,
            &self.final_norm,
            &mut norm_buf,
            seq_len,
            hidden,
            self.config.rms_norm_eps,
        );

        let (x_lm, rows_out) = if return_all_logits {
            (&norm_buf[..], seq_len)
        } else {
            (&norm_buf[(seq_len - 1) * hidden..seq_len * hidden], 1)
        };
        let mut logits = vec![0.0_f32; rows_out * vocab_size];
        if let Some(qlm) = &self.lm_head_quant {
            qlm.linear_nt_into(x_lm, None, &mut logits, rows_out)?;
        } else {
            let lm_w = self.lm_head_f32.as_deref().unwrap_or(&self.embed_tokens);
            linear_nt_into(x_lm, lm_w, None, &mut logits, rows_out, hidden, vocab_size);
        }

        Ok(logits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CpuQwen2Engine;
    use ferrum_model::fixture::{tiny_test_qwen2_config, write_synthetic_qwen2_checkpoint};
    use ferrum_model::{WeightLoadDType, load_qwen2_weights};
    use ferrum_tensor::compute_quant_error_stats;

    #[test]
    fn perplexity_matches_exact_hand_computed_cross_entropy() {
        // 3 tokens [0, 1, 2], vocab = 3.
        // Step 0 (predict token 1): logits [0.0, 0.0, 0.0] -> p(1) = 1/3 -> NLL = ln(3).
        // Step 1 (predict token 2): logits [0.0, 0.0, 0.0] -> p(2) = 1/3 -> NLL = ln(3).
        // Mean NLL = ln(3) -> Perplexity = 3.0 exactly!
        let tokens = [0u32, 1, 2];
        let logits = vec![0.0_f32; 3 * 3];
        let ppl = evaluate_perplexity_from_logits(&tokens, &logits, 3).expect("ppl");
        assert_eq!(ppl.num_tokens, 3);
        assert_eq!(ppl.num_predicted_tokens, 2);
        assert!((ppl.perplexity - 3.0).abs() < 1e-12);
    }

    #[test]
    fn quantized_cpu_engine_int8_and_int4_match_dequantized_reference_and_track_fp32() {
        let dir = std::env::temp_dir().join("ferrum_p08_t01_quant_cpu_test");
        let cfg = tiny_test_qwen2_config(); // hidden=16, inter=24, vocab=32 (all divisible by 8)
        write_synthetic_qwen2_checkpoint(&dir, &cfg, DType::F32, 42).expect("write synth");
        let weights = load_qwen2_weights(&dir, &cfg, WeightLoadDType::F32).expect("load");
        let fp32 = CpuQwen2Engine::from_weights(&weights).expect("fp32");

        let tokens = [1u32, 5, 9, 12, 3, 7, 15, 20];
        let mut c_fp32 = fp32.create_kv_cache(16).expect("cache");
        let logits_fp32 = fp32
            .forward_all_logits(&tokens, &mut c_fp32)
            .expect("logits");
        let ppl_fp32 =
            evaluate_perplexity_from_logits(&tokens, &logits_fp32, cfg.vocab_size).expect("ppl");

        for scheme in [
            QuantScheme::Int8PerRow,
            QuantScheme::Int4Groupwise { group_size: 8 },
        ] {
            let qcfg = QuantizedWeightConfig {
                scheme,
                quantize_lm_head: true,
            };
            let qeng = QuantizedCpuQwen2Engine::from_weights(&weights, qcfg).expect("qeng");
            let report = qeng.memory_report();
            assert!(report.linear_compression_vs_bf16 > 1.5);

            // Direct quantized forward must match dequantized CpuQwen2Engine to < 1e-4!
            let deq_weights = qeng.to_dequantized_weights(&weights).expect("deq");
            let deq_eng = CpuQwen2Engine::from_weights(&deq_weights).expect("deq_eng");

            let mut c_q = qeng.create_kv_cache(16).expect("cq");
            let mut c_deq = deq_eng.create_kv_cache(16).expect("cdeq");
            let l_q = qeng.forward_all_logits(&tokens, &mut c_q).expect("lq");
            let l_deq = deq_eng
                .forward_all_logits(&tokens, &mut c_deq)
                .expect("ldeq");

            let eq_stats = compute_quant_error_stats(&l_deq, &l_q).expect("eq");
            assert!(
                eq_stats.max_abs_err < 1e-4,
                "{:?} direct vs deq diff = {}",
                scheme,
                eq_stats.max_abs_err
            );

            // Also confirm quantized logits stay closely aligned with FP32 reference.
            let fp_stats = compute_quant_error_stats(&logits_fp32, &l_q).expect("fp");
            assert!(
                fp_stats.cosine_similarity > 0.98,
                "{:?} cosine vs fp32 = {}",
                scheme,
                fp_stats.cosine_similarity
            );

            let ppl_q =
                evaluate_perplexity_from_logits(&tokens, &l_q, cfg.vocab_size).expect("ppl_q");
            assert!(ppl_q.perplexity.is_finite() && ppl_q.perplexity > 0.0);
            assert!(
                (ppl_q.perplexity - ppl_fp32.perplexity).abs() < 2.0,
                "ppl drift too large: {} vs {}",
                ppl_q.perplexity,
                ppl_fp32.perplexity
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}
