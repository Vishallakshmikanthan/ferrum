//! GPU weight-only quantized Qwen2 inference engine (`W8A16` per-row INT8 and `W4A16`
//! groupwise INT4) with hybrid fused-GEMV / Tensor-Core prefill dispatch and fixed-bucket
//! decode CUDA Graphs (Phase P08-T02).
//!
//! This module contains **zero `unsafe` code** (`#![forbid(unsafe_code)]`); all GPU memory,
//! CUBIN launches, and CUDA Graph capture/replay go through safe `ferrum-cuda` wrappers.

use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

use ferrum_core::{DType, FerrumError, Result};
use ferrum_cuda::{
    CuBlasHandle, CudaContext, CudaGraphExec, CudaKernels, CudaStream, DeviceBuffer,
    GpuFloatBuffer, NvtxRange, PinnedHostBuffer, RaggedPagedKvMeta,
};
use ferrum_kv::BlockTable;
use ferrum_model::{Qwen2Config, Qwen2Weights};
use ferrum_tensor::{
    QuantErrorStats, QuantScheme, QuantizedInt4Matrix, QuantizedInt8Matrix, Tensor, f16,
};

use crate::forward_cuda::CudaGraphStats;
use crate::generate::PagedBatchEntry;
use crate::kv_cache::GpuKvCache;
use crate::paged_kv::{CudaEventFence, GpuPagedKvPool};
use crate::quant_cpu::{QuantizedMemoryReport, QuantizedWeightConfig};

/// Threshold `M` above which linear projections dequantize to `dequant_tmp` and call
/// `cuBLAS` Tensor Cores instead of the custom warp-cooperative fused GEMV kernel.
const HYBRID_PREFILL_CROSSOVER_M: usize = 16;
const GRAPH_MAX_BT_ENTRIES: usize = 16_384;
const MAX_CACHED_QUANT_GRAPHS: usize = 16;

enum GpuQuantLinear {
    Int8 {
        qweights: DeviceBuffer<i8>,
        scales: DeviceBuffer<f32>,
        rows: usize,
        cols: usize,
    },
    Int4 {
        packed: DeviceBuffer<u8>,
        scales_f16: DeviceBuffer<u16>,
        rows: usize,
        cols: usize,
        group_size: usize,
    },
}

impl GpuQuantLinear {
    fn from_tensor(
        ctx: &Arc<CudaContext>,
        tensor: &Tensor,
        scheme: QuantScheme,
        stream: &CudaStream,
    ) -> Result<(Self, QuantErrorStats)> {
        let dims = tensor.shape().dims();
        if dims.len() != 2 {
            return Err(FerrumError::InvalidShape {
                message: format!("expected 2-D tensor for GPU quantization, got {:?}", dims),
            });
        }
        let rows = dims[0];
        let cols = dims[1];
        let f32_data = tensor.to_vec_f32()?;

        match scheme {
            QuantScheme::Int8PerRow => {
                let q = QuantizedInt8Matrix::quantize_f32(&f32_data, rows, cols)?;
                let stats = q.error_stats_against(&f32_data)?;
                let qweights = DeviceBuffer::from_host_slice(Arc::clone(ctx), q.data(), stream)?;
                let scales = DeviceBuffer::from_host_slice(Arc::clone(ctx), q.scales(), stream)?;
                Ok((
                    Self::Int8 {
                        qweights,
                        scales,
                        rows,
                        cols,
                    },
                    stats,
                ))
            }
            QuantScheme::Int4Groupwise { group_size } => {
                let q = QuantizedInt4Matrix::quantize_f32(&f32_data, rows, cols, group_size)?;
                let stats = q.error_stats_against(&f32_data)?;
                let scales_u16: Vec<u16> = q
                    .scales()
                    .iter()
                    .map(|&s| f16::from_f32(s).to_bits())
                    .collect();
                let packed = DeviceBuffer::from_host_slice(Arc::clone(ctx), q.packed(), stream)?;
                let scales_f16 =
                    DeviceBuffer::from_host_slice(Arc::clone(ctx), &scales_u16, stream)?;
                Ok((
                    Self::Int4 {
                        packed,
                        scales_f16,
                        rows,
                        cols,
                        group_size,
                    },
                    stats,
                ))
            }
        }
    }

    fn vram_bytes(&self) -> usize {
        match self {
            Self::Int8 {
                qweights, scales, ..
            } => qweights.byte_len() + scales.byte_len(),
            Self::Int4 {
                packed, scales_f16, ..
            } => packed.byte_len() + scales_f16.byte_len(),
        }
    }

    /// Executes `Y[M, N] = X[M, K] @ W_q[N, K]^T (+ bias)` using fused warp-cooperative GEMV
    /// for decode (`M <= HYBRID_PREFILL_CROSSOVER_M`) or dequantize + `cuBLAS` for prefill.
    #[allow(clippy::too_many_arguments)]
    fn forward_hybrid(
        &self,
        kernels: &CudaKernels,
        cublas: &CuBlasHandle,
        x: &GpuFloatBuffer,
        bias: Option<&GpuFloatBuffer>,
        y: &mut GpuFloatBuffer,
        dequant_tmp: &mut GpuFloatBuffer,
        m: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        match self {
            Self::Int8 {
                qweights,
                scales,
                rows,
                cols,
            } => {
                if m <= HYBRID_PREFILL_CROSSOVER_M || rows * cols > dequant_tmp.len() {
                    kernels.w8a16_linear_nt(x, qweights, scales, bias, y, m, *cols, *rows, stream)
                } else {
                    let mut tmp = GpuFloatBuffer::alloc_zeros(
                        Arc::clone(dequant_tmp.context()),
                        y.dtype(),
                        rows * cols,
                        stream,
                    )?;
                    kernels.dequant_w8(qweights, scales, &mut tmp, *rows, *cols, stream)?;
                    cublas.linear_nt(x, &tmp, y, m, *cols, *rows, stream)?;
                    if let Some(b) = bias {
                        kernels.add_bias_inplace(y, b, m, *rows, stream)?;
                    }
                    Ok(())
                }
            }
            Self::Int4 {
                packed,
                scales_f16,
                rows,
                cols,
                group_size,
            } => {
                if m <= HYBRID_PREFILL_CROSSOVER_M || rows * cols > dequant_tmp.len() {
                    kernels.w4a16_linear_nt(
                        x,
                        packed,
                        scales_f16,
                        bias,
                        y,
                        m,
                        *cols,
                        *rows,
                        *group_size,
                        stream,
                    )
                } else {
                    let mut tmp = GpuFloatBuffer::alloc_zeros(
                        Arc::clone(dequant_tmp.context()),
                        y.dtype(),
                        rows * cols,
                        stream,
                    )?;
                    kernels.dequant_w4(
                        packed,
                        scales_f16,
                        &mut tmp,
                        *rows,
                        *cols,
                        *group_size,
                        stream,
                    )?;
                    cublas.linear_nt(x, &tmp, y, m, *cols, *rows, stream)?;
                    if let Some(b) = bias {
                        kernels.add_bias_inplace(y, b, m, *rows, stream)?;
                    }
                    Ok(())
                }
            }
        }
    }
}

struct QuantGpuLayer {
    input_layernorm: GpuFloatBuffer,
    q_proj: GpuQuantLinear,
    q_proj_bias: GpuFloatBuffer,
    k_proj: GpuQuantLinear,
    k_proj_bias: GpuFloatBuffer,
    v_proj: GpuQuantLinear,
    v_proj_bias: GpuFloatBuffer,
    o_proj: GpuQuantLinear,
    post_attention_layernorm: GpuFloatBuffer,
    gate_proj: GpuQuantLinear,
    up_proj: GpuQuantLinear,
    down_proj: GpuQuantLinear,
}

impl QuantGpuLayer {
    fn vram_bytes(&self) -> usize {
        self.input_layernorm.byte_len()
            + self.q_proj.vram_bytes()
            + self.q_proj_bias.byte_len()
            + self.k_proj.vram_bytes()
            + self.k_proj_bias.byte_len()
            + self.v_proj.vram_bytes()
            + self.v_proj_bias.byte_len()
            + self.o_proj.vram_bytes()
            + self.post_attention_layernorm.byte_len()
            + self.gate_proj.vram_bytes()
            + self.up_proj.vram_bytes()
            + self.down_proj.vram_bytes()
    }
}

struct QuantGpuScratch {
    seq_len: usize,
    logit_rows: usize,
    max_splits: usize,
    h: GpuFloatBuffer,
    norm: GpuFloatBuffer,
    q_shd: GpuFloatBuffer,
    k_shd: GpuFloatBuffer,
    v_shd: GpuFloatBuffer,
    q_hsd: GpuFloatBuffer,
    k_hsd: GpuFloatBuffer,
    v_hsd: GpuFloatBuffer,
    q_rot: GpuFloatBuffer,
    k_rot: GpuFloatBuffer,
    attn_shd: GpuFloatBuffer,
    o_out: GpuFloatBuffer,
    gate: GpuFloatBuffer,
    up: GpuFloatBuffer,
    mlp_mid: GpuFloatBuffer,
    mlp_out: GpuFloatBuffer,
    last_hidden: GpuFloatBuffer,
    logits: GpuFloatBuffer,
    splitk_m: DeviceBuffer<f32>,
    splitk_l: DeviceBuffer<f32>,
    splitk_acc: DeviceBuffer<f32>,
    dequant_tmp: GpuFloatBuffer,
}

impl QuantGpuScratch {
    fn allocate(
        ctx: &Arc<CudaContext>,
        cfg: &Qwen2Config,
        dtype: DType,
        seq_len: usize,
        logit_rows: usize,
        max_splits: usize,
        stream: &CudaStream,
    ) -> Result<Self> {
        let h_size = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let splits = max_splits.max(1);
        let split_meta = seq_len * cfg.num_attention_heads * splits;
        let split_acc = split_meta * cfg.head_dim();
        let deq_max = (inter * h_size).max(q_dim * h_size);
        let alloc = |n: usize| GpuFloatBuffer::alloc_zeros(Arc::clone(ctx), dtype, n, stream);
        Ok(Self {
            seq_len,
            logit_rows,
            max_splits: splits,
            h: alloc(seq_len * h_size)?,
            norm: alloc(seq_len * h_size)?,
            q_shd: alloc(seq_len * q_dim)?,
            k_shd: alloc(seq_len * kv_dim)?,
            v_shd: alloc(seq_len * kv_dim)?,
            q_hsd: alloc(seq_len * q_dim)?,
            k_hsd: alloc(seq_len * kv_dim)?,
            v_hsd: alloc(seq_len * kv_dim)?,
            q_rot: alloc(seq_len * q_dim)?,
            k_rot: alloc(seq_len * kv_dim)?,
            attn_shd: alloc(seq_len * q_dim)?,
            o_out: alloc(seq_len * h_size)?,
            gate: alloc(seq_len * inter)?,
            up: alloc(seq_len * inter)?,
            mlp_mid: alloc(seq_len * inter)?,
            mlp_out: alloc(seq_len * h_size)?,
            last_hidden: alloc(logit_rows.max(1) * h_size)?,
            logits: alloc(logit_rows.max(1) * cfg.vocab_size)?,
            splitk_m: DeviceBuffer::alloc_zeros(Arc::clone(ctx), split_meta.max(1), stream)?,
            splitk_l: DeviceBuffer::alloc_zeros(Arc::clone(ctx), split_meta.max(1), stream)?,
            splitk_acc: DeviceBuffer::alloc_zeros(Arc::clone(ctx), split_acc.max(1), stream)?,
            dequant_tmp: alloc(deq_max)?,
        })
    }

    fn buffer_bindings(&self) -> Vec<(u64, usize)> {
        vec![
            (self.h.device_ptr(), self.h.byte_len()),
            (self.norm.device_ptr(), self.norm.byte_len()),
            (self.q_shd.device_ptr(), self.q_shd.byte_len()),
            (self.k_shd.device_ptr(), self.k_shd.byte_len()),
            (self.v_shd.device_ptr(), self.v_shd.byte_len()),
            (self.q_rot.device_ptr(), self.q_rot.byte_len()),
            (self.attn_shd.device_ptr(), self.attn_shd.byte_len()),
            (self.o_out.device_ptr(), self.o_out.byte_len()),
            (self.gate.device_ptr(), self.gate.byte_len()),
            (self.up.device_ptr(), self.up.byte_len()),
            (self.mlp_mid.device_ptr(), self.mlp_mid.byte_len()),
            (self.mlp_out.device_ptr(), self.mlp_out.byte_len()),
            (self.last_hidden.device_ptr(), self.last_hidden.byte_len()),
            (self.logits.device_ptr(), self.logits.byte_len()),
            (self.splitk_m.device_ptr(), self.splitk_m.byte_len()),
            (self.splitk_l.device_ptr(), self.splitk_l.byte_len()),
            (self.splitk_acc.device_ptr(), self.splitk_acc.byte_len()),
        ]
    }
}

struct PinnedU32Staging {
    host: PinnedHostBuffer<u32>,
    dev: DeviceBuffer<u32>,
}

impl PinnedU32Staging {
    fn alloc_zeros(ctx: &Arc<CudaContext>, len: usize, stream: &CudaStream) -> Result<Self> {
        let host = PinnedHostBuffer::<u32>::alloc_zeros(Arc::clone(ctx), len)?;
        let dev = DeviceBuffer::<u32>::alloc_zeros(Arc::clone(ctx), len, stream)?;
        Ok(Self { host, dev })
    }

    fn upload_or_pad(&mut self, values: &[u32], pad: u32, stream: &CudaStream) -> Result<()> {
        let cap = self.dev.len();
        {
            let slice = self.host.as_mut_slice()?;
            slice[..values.len()].copy_from_slice(values);
            if values.len() < cap {
                slice[values.len()..].fill(pad);
            }
        }
        self.dev
            .copy_prefix_from_pinned_async(&mut self.host, cap, stream)
    }

    fn upload_prefix(&mut self, values: &[u32], stream: &CudaStream) -> Result<()> {
        if values.is_empty() {
            return Ok(());
        }
        {
            let slice = self.host.as_mut_slice()?;
            slice[..values.len()].copy_from_slice(values);
        }
        self.dev
            .copy_prefix_from_pinned_async(&mut self.host, values.len(), stream)
    }
}

struct QuantGraphMeta {
    token_ids: PinnedU32Staging,
    positions: PinnedU32Staging,
    token_seq_ids: PinnedU32Staging,
    flat_block_tables: PinnedU32Staging,
    bt_offsets: PinnedU32Staging,
    bt_lens: PinnedU32Staging,
    logit_row_indices: PinnedU32Staging,
}

impl QuantGraphMeta {
    fn allocate(ctx: &Arc<CudaContext>, bucket: usize, stream: &CudaStream) -> Result<Self> {
        Ok(Self {
            token_ids: PinnedU32Staging::alloc_zeros(ctx, bucket, stream)?,
            positions: PinnedU32Staging::alloc_zeros(ctx, bucket, stream)?,
            token_seq_ids: PinnedU32Staging::alloc_zeros(ctx, bucket, stream)?,
            flat_block_tables: PinnedU32Staging::alloc_zeros(ctx, GRAPH_MAX_BT_ENTRIES, stream)?,
            bt_offsets: PinnedU32Staging::alloc_zeros(ctx, bucket, stream)?,
            bt_lens: PinnedU32Staging::alloc_zeros(ctx, bucket, stream)?,
            logit_row_indices: PinnedU32Staging::alloc_zeros(ctx, bucket, stream)?,
        })
    }

    fn as_meta(&self) -> RaggedPagedKvMeta<'_> {
        RaggedPagedKvMeta {
            token_seq_ids: &self.token_seq_ids.dev,
            token_positions: &self.positions.dev,
            flat_block_tables: &self.flat_block_tables.dev,
            bt_offsets: &self.bt_offsets.dev,
            bt_lens: &self.bt_lens.dev,
        }
    }

    fn buffer_bindings(&self) -> Vec<(u64, usize)> {
        vec![
            (
                self.token_ids.dev.device_ptr(),
                self.token_ids.dev.byte_len(),
            ),
            (
                self.positions.dev.device_ptr(),
                self.positions.dev.byte_len(),
            ),
            (
                self.token_seq_ids.dev.device_ptr(),
                self.token_seq_ids.dev.byte_len(),
            ),
            (
                self.flat_block_tables.dev.device_ptr(),
                self.flat_block_tables.dev.byte_len(),
            ),
            (
                self.bt_offsets.dev.device_ptr(),
                self.bt_offsets.dev.byte_len(),
            ),
            (self.bt_lens.dev.device_ptr(), self.bt_lens.dev.byte_len()),
            (
                self.logit_row_indices.dev.device_ptr(),
                self.logit_row_indices.dev.byte_len(),
            ),
        ]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct QuantGraphKey {
    bucket_size: usize,
    pool_id: u64,
    num_pool_blocks: usize,
    block_size: usize,
    splitk_num: usize,
}

struct QuantGraphBucket {
    scratch: QuantGpuScratch,
    meta: QuantGraphMeta,
    exec: CudaGraphExec,
}

/// GPU weight-only quantized `Qwen2ForCausalLM` engine (`W8A16` or `W4A16`) with
/// fused warp-cooperative decode kernels, hybrid prefill dispatch, and CUDA Graphs.
pub struct QuantizedCudaQwen2Engine {
    ctx: Arc<CudaContext>,
    stream: CudaStream,
    kernels: CudaKernels,
    cublas: CuBlasHandle,
    config: Qwen2Config,
    compute_dtype: DType,
    quant_cfg: QuantizedWeightConfig,
    memory_report: QuantizedMemoryReport,
    vram_weight_bytes: usize,
    embed_tokens: GpuFloatBuffer,
    layers: Vec<QuantGpuLayer>,
    final_norm: GpuFloatBuffer,
    lm_head_quant: Option<GpuQuantLinear>,
    lm_head_fp: Option<GpuFloatBuffer>,
    scratch: RefCell<Option<QuantGpuScratch>>,
    decode_graphs: RefCell<HashMap<QuantGraphKey, QuantGraphBucket>>,
    graph_stats: RefCell<CudaGraphStats>,
    enable_cuda_graphs: bool,
}

impl fmt::Debug for QuantizedCudaQwen2Engine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("QuantizedCudaQwen2Engine")
            .field("scheme", &self.quant_cfg.scheme)
            .field("quantize_lm_head", &self.quant_cfg.quantize_lm_head)
            .field("compute_dtype", &self.compute_dtype)
            .field("vram_weight_bytes", &self.vram_weight_bytes)
            .finish()
    }
}

impl QuantizedCudaQwen2Engine {
    /// Quantizes `weights` and uploads packed integers + scales to CUDA device `device_ordinal`.
    pub fn from_weights(
        weights: &Qwen2Weights,
        device_ordinal: i32,
        compute_dtype: DType,
        quant_cfg: QuantizedWeightConfig,
    ) -> Result<Self> {
        if !matches!(compute_dtype, DType::F32 | DType::F16 | DType::Bf16) {
            return Err(FerrumError::Unsupported {
                feature: format!(
                    "QuantizedCudaQwen2Engine supports F32, F16, or Bf16 activations, got {compute_dtype}"
                ),
            });
        }
        weights.config.validate()?;

        let ctx = CudaContext::new(device_ordinal)?;
        let stream = ctx.create_stream()?;
        let kernels = CudaKernels::load(Arc::clone(&ctx))?;
        let cublas = CuBlasHandle::new(Arc::clone(&ctx))?;

        let upload_fp = |t: &Tensor| -> Result<GpuFloatBuffer> {
            let f32_v = t.to_vec_f32()?;
            GpuFloatBuffer::from_f32_slice(Arc::clone(&ctx), compute_dtype, &f32_v, &stream)
        };

        let embed_tokens = upload_fp(&weights.embed_tokens)?;
        let final_norm = upload_fp(&weights.final_norm)?;

        let mut bf16_linear_bytes = 0usize;
        let mut q_linear_vram_bytes = 0usize;
        let mut non_linear_bf16_bytes =
            (weights.embed_tokens.numel() + weights.final_norm.numel()) * 2;
        let mut rmse_sum = 0.0_f64;
        let mut rmse_count = 0usize;
        let mut max_abs_err = 0.0_f32;
        let mut min_cosine = 1.0_f64;

        let mut track =
            |tensor: &Tensor, ql: &GpuQuantLinear, st: QuantErrorStats, is_decoder: bool| {
                if is_decoder {
                    bf16_linear_bytes += tensor.numel() * 2;
                    q_linear_vram_bytes += ql.vram_bytes();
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

        let scheme = quant_cfg.scheme;
        let mut layers = Vec::with_capacity(weights.layers.len());
        for layer in &weights.layers {
            let input_layernorm = upload_fp(&layer.input_layernorm)?;
            let q_proj_bias = upload_fp(&layer.q_proj_bias)?;
            let k_proj_bias = upload_fp(&layer.k_proj_bias)?;
            let v_proj_bias = upload_fp(&layer.v_proj_bias)?;
            let post_attention_layernorm = upload_fp(&layer.post_attention_layernorm)?;
            non_linear_bf16_bytes += (layer.input_layernorm.numel()
                + layer.q_proj_bias.numel()
                + layer.k_proj_bias.numel()
                + layer.v_proj_bias.numel()
                + layer.post_attention_layernorm.numel())
                * 2;

            let (q_proj, s_q) =
                GpuQuantLinear::from_tensor(&ctx, &layer.q_proj_weight, scheme, &stream)?;
            track(&layer.q_proj_weight, &q_proj, s_q, true);
            let (k_proj, s_k) =
                GpuQuantLinear::from_tensor(&ctx, &layer.k_proj_weight, scheme, &stream)?;
            track(&layer.k_proj_weight, &k_proj, s_k, true);
            let (v_proj, s_v) =
                GpuQuantLinear::from_tensor(&ctx, &layer.v_proj_weight, scheme, &stream)?;
            track(&layer.v_proj_weight, &v_proj, s_v, true);
            let (o_proj, s_o) =
                GpuQuantLinear::from_tensor(&ctx, &layer.o_proj_weight, scheme, &stream)?;
            track(&layer.o_proj_weight, &o_proj, s_o, true);
            let (gate_proj, s_g) =
                GpuQuantLinear::from_tensor(&ctx, &layer.gate_proj_weight, scheme, &stream)?;
            track(&layer.gate_proj_weight, &gate_proj, s_g, true);
            let (up_proj, s_u) =
                GpuQuantLinear::from_tensor(&ctx, &layer.up_proj_weight, scheme, &stream)?;
            track(&layer.up_proj_weight, &up_proj, s_u, true);
            let (down_proj, s_d) =
                GpuQuantLinear::from_tensor(&ctx, &layer.down_proj_weight, scheme, &stream)?;
            track(&layer.down_proj_weight, &down_proj, s_d, true);

            layers.push(QuantGpuLayer {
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

        let (lm_head_quant, lm_head_fp) = if quant_cfg.quantize_lm_head {
            let (qlm, st) = GpuQuantLinear::from_tensor(&ctx, &weights.lm_head, scheme, &stream)?;
            track(&weights.lm_head, &qlm, st, false);
            (Some(qlm), None)
        } else if weights.config.tie_word_embeddings {
            // Zero-copy reuse of `self.embed_tokens` in VRAM!
            (None, None)
        } else {
            (None, Some(upload_fp(&weights.lm_head)?))
        };

        stream.synchronize()?;

        let layers_vram: usize = layers.iter().map(QuantGpuLayer::vram_bytes).sum();
        let lm_extra_vram = lm_head_quant.as_ref().map_or(0, GpuQuantLinear::vram_bytes)
            + lm_head_fp.as_ref().map_or(0, GpuFloatBuffer::byte_len);
        let vram_weight_bytes =
            embed_tokens.byte_len() + final_norm.byte_len() + layers_vram + lm_extra_vram;

        let untied_lm_bf16 = if weights.config.tie_word_embeddings {
            0
        } else {
            weights.lm_head.numel() * 2
        };
        let bf16_total_bytes = bf16_linear_bytes + non_linear_bf16_bytes + untied_lm_bf16;
        let memory_report = QuantizedMemoryReport {
            scheme_label: scheme.label(),
            quantize_lm_head: quant_cfg.quantize_lm_head,
            bf16_total_bytes,
            bf16_linear_bytes,
            quantized_linear_bytes_fp16_scales: q_linear_vram_bytes,
            quantized_total_bytes_gpu_est: vram_weight_bytes,
            quantized_total_bytes_cpu: vram_weight_bytes,
            linear_compression_vs_bf16: (bf16_linear_bytes as f64)
                / (q_linear_vram_bytes.max(1) as f64),
            total_compression_vs_bf16: (bf16_total_bytes as f64)
                / (vram_weight_bytes.max(1) as f64),
            mean_weight_rmse: if rmse_count > 0 {
                rmse_sum / (rmse_count as f64)
            } else {
                0.0
            },
            max_weight_abs_err: max_abs_err,
            min_weight_cosine: min_cosine,
        };

        Ok(Self {
            ctx,
            stream,
            kernels,
            cublas,
            config: weights.config.clone(),
            compute_dtype,
            quant_cfg,
            memory_report,
            vram_weight_bytes,
            embed_tokens,
            layers,
            final_norm,
            lm_head_quant,
            lm_head_fp,
            scratch: RefCell::new(None),
            decode_graphs: RefCell::new(HashMap::new()),
            graph_stats: RefCell::new(CudaGraphStats::default()),
            enable_cuda_graphs: true,
        })
    }

    /// Borrows the validated Qwen2 configuration.
    pub fn config(&self) -> &Qwen2Config {
        &self.config
    }

    /// Returns exact allocated GPU weight bytes (packed weights + scales + norms/embeddings).
    pub fn vram_weight_bytes(&self) -> usize {
        self.vram_weight_bytes
    }

    /// Alias matching [`crate::CudaQwen2Engine::weight_vram_bytes`].
    pub fn weight_vram_bytes(&self) -> usize {
        self.vram_weight_bytes
    }

    /// Borrows the quantization memory & reconstruction error report.
    pub fn memory_report(&self) -> &QuantizedMemoryReport {
        &self.memory_report
    }

    /// Returns live CUDA Graph capture/replay statistics.
    pub fn graph_stats(&self) -> CudaGraphStats {
        let mut st = *self.graph_stats.borrow();
        st.active_cached_graphs = self.decode_graphs.borrow().len();
        st
    }

    /// Enables or disables decode CUDA Graphs (clears cached graphs on toggle).
    pub fn set_cuda_graphs_enabled(&mut self, enabled: bool) {
        self.enable_cuda_graphs = enabled;
        self.decode_graphs.borrow_mut().clear();
    }

    /// Allocates a matching contiguous [`GpuKvCache`].
    pub fn create_kv_cache(&self, max_seq_len: usize) -> Result<GpuKvCache> {
        GpuKvCache::new(
            Arc::clone(&self.ctx),
            &self.config,
            self.compute_dtype,
            max_seq_len,
            &self.stream,
        )
    }

    /// Allocates a matching paged [`GpuPagedKvPool`].
    pub fn create_paged_kv_pool(
        &self,
        num_blocks: usize,
        block_size: usize,
    ) -> Result<GpuPagedKvPool> {
        GpuPagedKvPool::new(
            Arc::clone(&self.ctx),
            &self.config,
            self.compute_dtype,
            num_blocks,
            block_size,
            &self.stream,
        )
    }

    /// Records a [`CudaEventFence`] on the engine's compute stream for safe paged block reclaim.
    pub fn record_kv_fence(&self) -> Result<Arc<CudaEventFence>> {
        let event = self.ctx.create_event(false)?;
        event.record(&self.stream)?;
        Ok(Arc::new(CudaEventFence::new(event)))
    }

    /// Runs a contiguous-KV forward pass returning the final token's `[vocab_size]` FP32 logits.
    pub fn forward_prefill(&self, token_ids: &[u32], cache: &mut GpuKvCache) -> Result<Vec<f32>> {
        self.forward_contiguous_impl(token_ids, cache, false)
    }

    /// Runs single-token contiguous-KV decode returning `[vocab_size]` FP32 logits.
    pub fn forward_decode(&self, token_id: u32, cache: &mut GpuKvCache) -> Result<Vec<f32>> {
        self.forward_contiguous_impl(&[token_id], cache, false)
    }

    /// Runs a contiguous-KV forward pass returning **every** token's logits `[seq_len * vocab_size]`.
    pub fn forward_all_logits(
        &self,
        token_ids: &[u32],
        cache: &mut GpuKvCache,
    ) -> Result<Vec<f32>> {
        self.forward_contiguous_impl(token_ids, cache, true)
    }

    fn forward_contiguous_impl(
        &self,
        token_ids: &[u32],
        cache: &mut GpuKvCache,
        return_all_logits: bool,
    ) -> Result<Vec<f32>> {
        if token_ids.is_empty() {
            return Err(FerrumError::invalid_input(
                "quantized GPU forward requires at least one token",
            ));
        }
        if cache.dtype() != self.compute_dtype {
            return Err(FerrumError::DTypeMismatch {
                expected: self.compute_dtype,
                actual: cache.dtype(),
            });
        }
        let seq_len = token_ids.len();
        let start_pos = cache.validate_append(seq_len)?;
        let vocab_size = self.config.vocab_size;
        for &tok in token_ids {
            if (tok as usize) >= vocab_size {
                return Err(FerrumError::OutOfBounds {
                    message: format!("token ID {tok} >= vocab_size {vocab_size}"),
                });
            }
        }
        let positions_host: Vec<u32> = (start_pos..start_pos + seq_len).map(|p| p as u32).collect();
        let token_ids_gpu =
            DeviceBuffer::from_host_slice(Arc::clone(&self.ctx), token_ids, &self.stream)?;
        let positions_gpu =
            DeviceBuffer::from_host_slice(Arc::clone(&self.ctx), &positions_host, &self.stream)?;

        let logit_rows = if return_all_logits { seq_len } else { 1 };
        let mut scratch_guard = self.scratch.borrow_mut();
        let need_alloc = scratch_guard
            .as_ref()
            .is_none_or(|s| s.seq_len != seq_len || s.logit_rows != logit_rows);
        if need_alloc {
            self.stream.synchronize()?;
            *scratch_guard = Some(QuantGpuScratch::allocate(
                &self.ctx,
                &self.config,
                self.compute_dtype,
                seq_len,
                logit_rows,
                1,
                &self.stream,
            )?);
        }
        let s = scratch_guard.as_mut().expect("scratch allocated");

        let hidden = self.config.hidden_size;
        let h_q = self.config.num_attention_heads;
        let h_kv = self.config.num_key_value_heads;
        let head_dim = self.config.head_dim();
        let max_seq_len = cache.max_seq_len();

        self.kernels.embedding(
            &self.embed_tokens,
            &token_ids_gpu,
            &mut s.h,
            vocab_size,
            hidden,
            &self.stream,
        )?;

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            self.kernels.rms_norm(
                &s.h,
                &layer.input_layernorm,
                &mut s.norm,
                seq_len,
                hidden,
                self.config.rms_norm_eps,
                &self.stream,
            )?;
            layer.q_proj.forward_hybrid(
                &self.kernels,
                &self.cublas,
                &s.norm,
                Some(&layer.q_proj_bias),
                &mut s.q_shd,
                &mut s.dequant_tmp,
                seq_len,
                &self.stream,
            )?;
            layer.k_proj.forward_hybrid(
                &self.kernels,
                &self.cublas,
                &s.norm,
                Some(&layer.k_proj_bias),
                &mut s.k_shd,
                &mut s.dequant_tmp,
                seq_len,
                &self.stream,
            )?;
            layer.v_proj.forward_hybrid(
                &self.kernels,
                &self.cublas,
                &s.norm,
                Some(&layer.v_proj_bias),
                &mut s.v_shd,
                &mut s.dequant_tmp,
                seq_len,
                &self.stream,
            )?;

            self.kernels.transpose_shd_to_hsd(
                &s.q_shd,
                &mut s.q_hsd,
                seq_len,
                h_q,
                head_dim,
                &self.stream,
            )?;
            self.kernels.transpose_shd_to_hsd(
                &s.k_shd,
                &mut s.k_hsd,
                seq_len,
                h_kv,
                head_dim,
                &self.stream,
            )?;
            self.kernels.transpose_shd_to_hsd(
                &s.v_shd,
                &mut s.v_hsd,
                seq_len,
                h_kv,
                head_dim,
                &self.stream,
            )?;

            self.kernels.rope(
                &s.q_hsd,
                &positions_gpu,
                &mut s.q_rot,
                [1, h_q, seq_len, head_dim],
                self.config.rope_theta,
                &self.stream,
            )?;
            self.kernels.rope(
                &s.k_hsd,
                &positions_gpu,
                &mut s.k_rot,
                [1, h_kv, seq_len, head_dim],
                self.config.rope_theta,
                &self.stream,
            )?;

            {
                let (k_cache, v_cache) = cache.layer_kv_mut(layer_idx)?;
                self.kernels.kv_cache_append(
                    &s.k_rot,
                    &s.v_hsd,
                    k_cache,
                    v_cache,
                    h_kv,
                    seq_len,
                    head_dim,
                    max_seq_len,
                    start_pos,
                    &self.stream,
                )?;
            }
            {
                let (k_cache, v_cache) = cache.layer_kv(layer_idx)?;
                self.kernels.causal_gqa_attention(
                    &s.q_rot,
                    k_cache,
                    v_cache,
                    &mut s.attn_shd,
                    h_q,
                    h_kv,
                    seq_len,
                    head_dim,
                    max_seq_len,
                    start_pos,
                    &self.stream,
                )?;
            }

            layer.o_proj.forward_hybrid(
                &self.kernels,
                &self.cublas,
                &s.attn_shd,
                None,
                &mut s.o_out,
                &mut s.dequant_tmp,
                seq_len,
                &self.stream,
            )?;
            self.kernels.add_inplace(&mut s.h, &s.o_out, &self.stream)?;

            self.kernels.rms_norm(
                &s.h,
                &layer.post_attention_layernorm,
                &mut s.norm,
                seq_len,
                hidden,
                self.config.rms_norm_eps,
                &self.stream,
            )?;
            layer.gate_proj.forward_hybrid(
                &self.kernels,
                &self.cublas,
                &s.norm,
                None,
                &mut s.gate,
                &mut s.dequant_tmp,
                seq_len,
                &self.stream,
            )?;
            layer.up_proj.forward_hybrid(
                &self.kernels,
                &self.cublas,
                &s.norm,
                None,
                &mut s.up,
                &mut s.dequant_tmp,
                seq_len,
                &self.stream,
            )?;
            self.kernels
                .silu_mul(&s.gate, &s.up, &mut s.mlp_mid, &self.stream)?;
            layer.down_proj.forward_hybrid(
                &self.kernels,
                &self.cublas,
                &s.mlp_mid,
                None,
                &mut s.mlp_out,
                &mut s.dequant_tmp,
                seq_len,
                &self.stream,
            )?;
            self.kernels
                .add_inplace(&mut s.h, &s.mlp_out, &self.stream)?;
        }

        self.kernels.rms_norm(
            &s.h,
            &self.final_norm,
            &mut s.norm,
            seq_len,
            hidden,
            self.config.rms_norm_eps,
            &self.stream,
        )?;

        let lm_in = if return_all_logits {
            &s.norm
        } else {
            self.kernels.slice_row(
                &s.norm,
                &mut s.last_hidden,
                seq_len,
                hidden,
                seq_len - 1,
                &self.stream,
            )?;
            &s.last_hidden
        };
        if let Some(qlm) = &self.lm_head_quant {
            qlm.forward_hybrid(
                &self.kernels,
                &self.cublas,
                lm_in,
                None,
                &mut s.logits,
                &mut s.dequant_tmp,
                logit_rows,
                &self.stream,
            )?;
        } else {
            let lm_w = self.lm_head_fp.as_ref().unwrap_or(&self.embed_tokens);
            self.cublas.linear_nt(
                lm_in,
                lm_w,
                &mut s.logits,
                logit_rows,
                hidden,
                vocab_size,
                &self.stream,
            )?;
        }

        let logits = s.logits.copy_to_host_f32(&self.stream)?;
        cache.advance_seq_len(seq_len)?;
        Ok(logits)
    }

    /// Runs a ragged batched paged forward pass using fused `W8A16`/`W4A16` decode kernels,
    /// fused RMSNorm/RoPE/KV-write, warp-coop/Split-K paged attention, and `[1, 2, 4, 8]`
    /// decode CUDA Graphs!
    pub fn forward_paged_batch(
        &self,
        entries: &[PagedBatchEntry<'_>],
        pool: &mut GpuPagedKvPool,
    ) -> Result<Vec<Option<Vec<f32>>>> {
        let _nvtx = NvtxRange::new(c"ferrum::quant_forward_paged_batch");
        if entries.is_empty() {
            return Ok(Vec::new());
        }
        if pool.dtype() != self.compute_dtype {
            return Err(FerrumError::DTypeMismatch {
                expected: self.compute_dtype,
                actual: pool.dtype(),
            });
        }

        let vocab_size = self.config.vocab_size;
        let block_size = pool.block_size();
        let num_pool_blocks = pool.num_blocks();

        let mut flat_tokens = Vec::new();
        let mut flat_positions = Vec::new();
        let mut token_seq_ids = Vec::new();
        let mut flat_block_tables = Vec::new();
        let mut bt_offsets = Vec::with_capacity(entries.len());
        let mut bt_lens = Vec::with_capacity(entries.len());
        let mut logit_row_indices = Vec::new();
        let mut logit_entry_positions = Vec::new();

        for (seq_i, entry) in entries.iter().enumerate() {
            if entry.token_ids.is_empty() {
                return Err(FerrumError::invalid_input("empty paged batch entry"));
            }
            let seq_len = entry.token_ids.len();
            let end_pos = entry.start_pos + seq_len;
            if end_pos > entry.block_table.num_tokens() {
                return Err(FerrumError::OutOfBounds {
                    message: format!(
                        "quant paged batch end_pos {end_pos} exceeds BlockTable {}",
                        entry.block_table.num_tokens()
                    ),
                });
            }
            let bids = entry.block_table.physical_block_ids();
            bt_offsets.push(flat_block_tables.len() as u32);
            bt_lens.push(bids.len() as u32);
            flat_block_tables.extend_from_slice(&bids);
            for (off, &tok) in entry.token_ids.iter().enumerate() {
                if (tok as usize) >= vocab_size {
                    return Err(FerrumError::OutOfBounds {
                        message: format!("token {tok} >= vocab_size {vocab_size}"),
                    });
                }
                flat_tokens.push(tok);
                token_seq_ids.push(seq_i as u32);
                flat_positions.push((entry.start_pos + off) as u32);
            }
            if entry.compute_logits {
                logit_row_indices.push((flat_tokens.len() - 1) as u32);
                logit_entry_positions.push(seq_i);
            }
        }

        let total_tokens = flat_tokens.len();
        let num_logits = logit_row_indices.len();
        let sm_count = self.ctx.sm_count() as usize;
        let h_q = self.config.num_attention_heads;

        let is_pure_decode = entries
            .iter()
            .all(|e| e.token_ids.len() == 1 && e.compute_logits);
        let buckets = [1usize, 2, 4, 8];
        let selected_bucket = if self.enable_cuda_graphs
            && is_pure_decode
            && flat_block_tables.len() <= GRAPH_MAX_BT_ENTRIES
        {
            buckets.iter().copied().find(|&b| b >= entries.len())
        } else {
            None
        };

        if let Some(bucket_size) = selected_bucket {
            let splitk_num = if bucket_size * h_q < sm_count { 4 } else { 1 };
            let key = QuantGraphKey {
                bucket_size,
                pool_id: pool.pool_id(),
                num_pool_blocks,
                block_size,
                splitk_num,
            };

            let mut graphs = self.decode_graphs.borrow_mut();
            if !graphs.contains_key(&key) {
                if graphs.len() >= MAX_CACHED_QUANT_GRAPHS {
                    self.stream.synchronize()?;
                    let before = graphs.len();
                    graphs.retain(|k, _| k.pool_id == pool.pool_id());
                    if graphs.len() >= MAX_CACHED_QUANT_GRAPHS {
                        graphs.clear();
                    }
                    self.graph_stats.borrow_mut().cache_evictions += (before - graphs.len()) as u64;
                }

                let mut b_scratch = QuantGpuScratch::allocate(
                    &self.ctx,
                    &self.config,
                    self.compute_dtype,
                    bucket_size,
                    bucket_size,
                    splitk_num,
                    &self.stream,
                )?;
                let mut b_meta = QuantGraphMeta::allocate(&self.ctx, bucket_size, &self.stream)?;
                let zeros = vec![0u32; bucket_size];
                let masked = vec![u32::MAX; bucket_size];
                let all_idx: Vec<u32> = (0..bucket_size as u32).collect();
                b_meta.token_ids.upload_or_pad(&zeros, 0, &self.stream)?;
                b_meta.positions.upload_or_pad(&zeros, 0, &self.stream)?;
                b_meta
                    .token_seq_ids
                    .upload_or_pad(&masked, u32::MAX, &self.stream)?;
                b_meta.bt_offsets.upload_or_pad(&zeros, 0, &self.stream)?;
                b_meta.bt_lens.upload_or_pad(&zeros, 0, &self.stream)?;
                b_meta
                    .logit_row_indices
                    .upload_or_pad(&all_idx, 0, &self.stream)?;
                self.stream.synchronize()?;

                // 1 dry warmup pass initializes cuBLAS state before stream capture.
                self.enqueue_paged_batch_kernels(
                    &b_meta.token_ids.dev,
                    &b_meta.positions.dev,
                    b_meta.as_meta(),
                    Some(&b_meta.logit_row_indices.dev),
                    &mut b_scratch,
                    pool,
                    bucket_size,
                    bucket_size,
                    splitk_num,
                    &self.stream,
                )?;
                self.stream.synchronize()?;

                let graph = self.stream.capture_graph(|cap_s| {
                    self.enqueue_paged_batch_kernels(
                        &b_meta.token_ids.dev,
                        &b_meta.positions.dev,
                        b_meta.as_meta(),
                        Some(&b_meta.logit_row_indices.dev),
                        &mut b_scratch,
                        pool,
                        bucket_size,
                        bucket_size,
                        splitk_num,
                        cap_s,
                    )
                })?;

                let mut bindings = b_scratch.buffer_bindings();
                bindings.extend(b_meta.buffer_bindings());
                bindings.extend(pool.buffer_bindings());
                let exec = graph.instantiate_with_bindings(bindings)?;
                {
                    let mut st = self.graph_stats.borrow_mut();
                    st.captures += 1;
                    st.last_captured_nodes = exec.node_count();
                }
                graphs.insert(
                    key,
                    QuantGraphBucket {
                        scratch: b_scratch,
                        meta: b_meta,
                        exec,
                    },
                );
            }

            let bucket = graphs.get_mut(&key).expect("inserted");
            bucket
                .meta
                .token_ids
                .upload_or_pad(&flat_tokens, 0, &self.stream)?;
            bucket
                .meta
                .positions
                .upload_or_pad(&flat_positions, 0, &self.stream)?;
            bucket
                .meta
                .token_seq_ids
                .upload_or_pad(&token_seq_ids, u32::MAX, &self.stream)?;
            bucket
                .meta
                .bt_offsets
                .upload_or_pad(&bt_offsets, 0, &self.stream)?;
            bucket
                .meta
                .bt_lens
                .upload_or_pad(&bt_lens, 0, &self.stream)?;
            bucket
                .meta
                .flat_block_tables
                .upload_prefix(&flat_block_tables, &self.stream)?;

            let mut live_bindings = bucket.scratch.buffer_bindings();
            live_bindings.extend(bucket.meta.buffer_bindings());
            live_bindings.extend(pool.buffer_bindings());
            bucket.exec.launch_verified(&self.stream, &live_bindings)?;
            self.graph_stats.borrow_mut().replays += 1;

            let all_logits = bucket
                .scratch
                .logits
                .copy_prefix_to_host_f32(entries.len() * vocab_size, &self.stream)?;
            let mut results = vec![None; entries.len()];
            for (slot_idx, slot) in results.iter_mut().enumerate() {
                let start = slot_idx * vocab_size;
                *slot = Some(all_logits[start..start + vocab_size].to_vec());
            }
            return Ok(results);
        }

        // Eager fallback (prefill / mixed / oversized).
        self.graph_stats.borrow_mut().eager_fallbacks += 1;
        let splitk_num = if total_tokens * h_q < sm_count { 4 } else { 1 };
        let logit_rows = num_logits.max(1);
        let mut scratch_guard = self.scratch.borrow_mut();
        let need_alloc = scratch_guard.as_ref().is_none_or(|s| {
            s.seq_len != total_tokens || s.logit_rows != logit_rows || s.max_splits < splitk_num
        });
        if need_alloc {
            self.stream.synchronize()?;
            *scratch_guard = Some(QuantGpuScratch::allocate(
                &self.ctx,
                &self.config,
                self.compute_dtype,
                total_tokens,
                logit_rows,
                splitk_num,
                &self.stream,
            )?);
        }
        let s = scratch_guard.as_mut().expect("scratch");

        let d_toks =
            DeviceBuffer::from_host_slice(Arc::clone(&self.ctx), &flat_tokens, &self.stream)?;
        let d_pos =
            DeviceBuffer::from_host_slice(Arc::clone(&self.ctx), &flat_positions, &self.stream)?;
        let d_seqs =
            DeviceBuffer::from_host_slice(Arc::clone(&self.ctx), &token_seq_ids, &self.stream)?;
        let d_bt =
            DeviceBuffer::from_host_slice(Arc::clone(&self.ctx), &flat_block_tables, &self.stream)?;
        let d_off =
            DeviceBuffer::from_host_slice(Arc::clone(&self.ctx), &bt_offsets, &self.stream)?;
        let d_len = DeviceBuffer::from_host_slice(Arc::clone(&self.ctx), &bt_lens, &self.stream)?;
        let d_lidx = if num_logits > 0 {
            Some(DeviceBuffer::from_host_slice(
                Arc::clone(&self.ctx),
                &logit_row_indices,
                &self.stream,
            )?)
        } else {
            None
        };
        let meta = RaggedPagedKvMeta {
            token_seq_ids: &d_seqs,
            token_positions: &d_pos,
            flat_block_tables: &d_bt,
            bt_offsets: &d_off,
            bt_lens: &d_len,
        };

        self.enqueue_paged_batch_kernels(
            &d_toks,
            &d_pos,
            meta,
            d_lidx.as_ref(),
            s,
            pool,
            total_tokens,
            num_logits,
            splitk_num,
            &self.stream,
        )?;

        let mut results = vec![None; entries.len()];
        if num_logits > 0 {
            let all_logits = s.logits.copy_to_host_f32(&self.stream)?;
            for (slot_idx, &entry_idx) in logit_entry_positions.iter().enumerate() {
                let start = slot_idx * vocab_size;
                results[entry_idx] = Some(all_logits[start..start + vocab_size].to_vec());
            }
        } else {
            self.stream.synchronize()?;
        }
        Ok(results)
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_paged_batch_kernels(
        &self,
        token_ids_gpu: &DeviceBuffer<u32>,
        positions_gpu: &DeviceBuffer<u32>,
        meta: RaggedPagedKvMeta<'_>,
        logit_indices_gpu: Option<&DeviceBuffer<u32>>,
        s: &mut QuantGpuScratch,
        pool: &mut GpuPagedKvPool,
        total_tokens: usize,
        num_logits: usize,
        splitk_num: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let vocab_size = self.config.vocab_size;
        let hidden = self.config.hidden_size;
        let h_q = self.config.num_attention_heads;
        let h_kv = self.config.num_key_value_heads;
        let head_dim = self.config.head_dim();
        let block_size = pool.block_size();
        let num_pool_blocks = pool.num_blocks();

        self.kernels.embedding(
            &self.embed_tokens,
            token_ids_gpu,
            &mut s.h,
            vocab_size,
            hidden,
            stream,
        )?;

        self.kernels.rms_norm(
            &s.h,
            &self.layers[0].input_layernorm,
            &mut s.norm,
            total_tokens,
            hidden,
            self.config.rms_norm_eps,
            stream,
        )?;

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            // Bias is added inside `fused_q_bias_rope` and `fused_kv_bias_rope_paged_write_ragged`!
            layer.q_proj.forward_hybrid(
                &self.kernels,
                &self.cublas,
                &s.norm,
                None,
                &mut s.q_shd,
                &mut s.dequant_tmp,
                total_tokens,
                stream,
            )?;
            layer.k_proj.forward_hybrid(
                &self.kernels,
                &self.cublas,
                &s.norm,
                None,
                &mut s.k_shd,
                &mut s.dequant_tmp,
                total_tokens,
                stream,
            )?;
            layer.v_proj.forward_hybrid(
                &self.kernels,
                &self.cublas,
                &s.norm,
                None,
                &mut s.v_shd,
                &mut s.dequant_tmp,
                total_tokens,
                stream,
            )?;

            self.kernels.fused_q_bias_rope(
                &s.q_shd,
                Some(&layer.q_proj_bias),
                positions_gpu,
                &mut s.q_rot,
                total_tokens,
                h_q,
                head_dim,
                self.config.rope_theta,
                stream,
            )?;
            {
                let (k_pool, v_pool) = pool.layer_kv_mut(layer_idx)?;
                self.kernels.fused_kv_bias_rope_paged_write_ragged(
                    &s.k_shd,
                    Some(&layer.k_proj_bias),
                    &s.v_shd,
                    Some(&layer.v_proj_bias),
                    k_pool,
                    v_pool,
                    meta,
                    h_kv,
                    total_tokens,
                    head_dim,
                    block_size,
                    num_pool_blocks,
                    self.config.rope_theta,
                    stream,
                )?;
            }
            {
                let (k_pool, v_pool) = pool.layer_kv(layer_idx)?;
                if splitk_num > 1 {
                    self.kernels.paged_gqa_attention_ragged_splitk(
                        &s.q_rot,
                        k_pool,
                        v_pool,
                        meta,
                        &mut s.splitk_m,
                        &mut s.splitk_l,
                        &mut s.splitk_acc,
                        &mut s.attn_shd,
                        h_q,
                        h_kv,
                        total_tokens,
                        head_dim,
                        block_size,
                        num_pool_blocks,
                        splitk_num,
                        stream,
                    )?;
                } else {
                    self.kernels.paged_gqa_attention_ragged_v2(
                        &s.q_rot,
                        k_pool,
                        v_pool,
                        meta,
                        &mut s.attn_shd,
                        h_q,
                        h_kv,
                        total_tokens,
                        head_dim,
                        block_size,
                        num_pool_blocks,
                        stream,
                    )?;
                }
            }

            layer.o_proj.forward_hybrid(
                &self.kernels,
                &self.cublas,
                &s.attn_shd,
                None,
                &mut s.o_out,
                &mut s.dequant_tmp,
                total_tokens,
                stream,
            )?;
            self.kernels.fused_add_rms_norm(
                &mut s.h,
                &s.o_out,
                &layer.post_attention_layernorm,
                &mut s.norm,
                total_tokens,
                hidden,
                self.config.rms_norm_eps,
                stream,
            )?;

            layer.gate_proj.forward_hybrid(
                &self.kernels,
                &self.cublas,
                &s.norm,
                None,
                &mut s.gate,
                &mut s.dequant_tmp,
                total_tokens,
                stream,
            )?;
            layer.up_proj.forward_hybrid(
                &self.kernels,
                &self.cublas,
                &s.norm,
                None,
                &mut s.up,
                &mut s.dequant_tmp,
                total_tokens,
                stream,
            )?;
            self.kernels
                .silu_mul(&s.gate, &s.up, &mut s.mlp_mid, stream)?;
            layer.down_proj.forward_hybrid(
                &self.kernels,
                &self.cublas,
                &s.mlp_mid,
                None,
                &mut s.mlp_out,
                &mut s.dequant_tmp,
                total_tokens,
                stream,
            )?;

            let next_norm = if layer_idx + 1 < self.layers.len() {
                &self.layers[layer_idx + 1].input_layernorm
            } else {
                &self.final_norm
            };
            self.kernels.fused_add_rms_norm(
                &mut s.h,
                &s.mlp_out,
                next_norm,
                &mut s.norm,
                total_tokens,
                hidden,
                self.config.rms_norm_eps,
                stream,
            )?;
        }

        if let Some(lidx_gpu) = logit_indices_gpu
            && num_logits > 0
        {
            self.kernels.gather_rows(
                &s.norm,
                lidx_gpu,
                &mut s.last_hidden,
                total_tokens,
                hidden,
                stream,
            )?;
            if let Some(qlm) = &self.lm_head_quant {
                qlm.forward_hybrid(
                    &self.kernels,
                    &self.cublas,
                    &s.last_hidden,
                    None,
                    &mut s.logits,
                    &mut s.dequant_tmp,
                    num_logits,
                    stream,
                )?;
            } else {
                let lm_w = self.lm_head_fp.as_ref().unwrap_or(&self.embed_tokens);
                self.cublas.linear_nt(
                    &s.last_hidden,
                    lm_w,
                    &mut s.logits,
                    num_logits,
                    hidden,
                    vocab_size,
                    stream,
                )?;
            }
        }
        Ok(())
    }
}

/// Helper for direct single-call paged decode on a [`BlockTable`] (used by speculative drafting).
impl QuantizedCudaQwen2Engine {
    /// Synchronizes the engine's CUDA stream.
    pub fn synchronize(&self) -> Result<()> {
        self.stream.synchronize()
    }

    /// Runs a single-sequence paged forward pass over `token_ids` at `start_pos` returning
    /// the final token's logits (uses CUDA Graph bucket `1` automatically on 1-token decode!).
    pub fn forward_paged_single(
        &self,
        token_ids: &[u32],
        start_pos: usize,
        block_table: &BlockTable,
        pool: &mut GpuPagedKvPool,
    ) -> Result<Vec<f32>> {
        let mut out = self.forward_paged_batch(
            &[PagedBatchEntry {
                token_ids,
                start_pos,
                block_table,
                compute_logits: true,
            }],
            pool,
        )?;
        out.pop().flatten().ok_or_else(|| FerrumError::Internal {
            message: "forward_paged_single missing logits".to_string(),
        })
    }
}
