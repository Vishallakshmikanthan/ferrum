//! CUDA GPU implementation of `Qwen2ForCausalLM` supporting `F32`, `Bf16`, and `F16`
//! with **FP32 accumulation** via `cuBLAS GemmEx` and custom native CUBIN kernels.
//!
//! All 290 weights reside in GPU VRAM once loaded; decode reuses pre-allocated
//! sequence-length scratch buffers with zero per-layer host-device round trips.

use std::cell::RefCell;
use std::fmt;
use std::sync::Arc;

use ferrum_core::{DType, FerrumError, Result};
use ferrum_cuda::{
    CuBlasHandle, CudaContext, CudaKernels, CudaStream, DeviceBuffer, GpuFloatBuffer,
    RaggedPagedKvMeta,
};
use ferrum_kv::{BlockTable, CowCopyAction, SharedFence};
use ferrum_model::{Qwen2Config, Qwen2Weights};
use ferrum_tensor::Tensor;

use crate::forward_cpu::ForwardTrace;
use crate::generate::PagedBatchEntry;
use crate::kv_cache::GpuKvCache;
use crate::paged_kv::GpuPagedKvPool;

struct CudaLayerWeights {
    input_layernorm: GpuFloatBuffer,
    q_proj_weight: GpuFloatBuffer,
    q_proj_bias: GpuFloatBuffer,
    k_proj_weight: GpuFloatBuffer,
    k_proj_bias: GpuFloatBuffer,
    v_proj_weight: GpuFloatBuffer,
    v_proj_bias: GpuFloatBuffer,
    o_proj_weight: GpuFloatBuffer,
    post_attention_layernorm: GpuFloatBuffer,
    gate_proj_weight: GpuFloatBuffer,
    up_proj_weight: GpuFloatBuffer,
    down_proj_weight: GpuFloatBuffer,
}

impl CudaLayerWeights {
    fn byte_len(&self) -> usize {
        self.input_layernorm.byte_len()
            + self.q_proj_weight.byte_len()
            + self.q_proj_bias.byte_len()
            + self.k_proj_weight.byte_len()
            + self.k_proj_bias.byte_len()
            + self.v_proj_weight.byte_len()
            + self.v_proj_bias.byte_len()
            + self.o_proj_weight.byte_len()
            + self.post_attention_layernorm.byte_len()
            + self.gate_proj_weight.byte_len()
            + self.up_proj_weight.byte_len()
            + self.down_proj_weight.byte_len()
    }
}

struct GpuScratch {
    seq_len: usize,
    logit_rows: usize,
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
}

impl GpuScratch {
    fn allocate(
        ctx: &Arc<CudaContext>,
        cfg: &Qwen2Config,
        dtype: DType,
        seq_len: usize,
        logit_rows: usize,
        stream: &CudaStream,
    ) -> Result<Self> {
        let hidden = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let alloc = |len: usize| GpuFloatBuffer::alloc_zeros(Arc::clone(ctx), dtype, len, stream);

        Ok(Self {
            seq_len,
            logit_rows,
            h: alloc(seq_len * hidden)?,
            norm: alloc(seq_len * hidden)?,
            q_shd: alloc(seq_len * q_dim)?,
            k_shd: alloc(seq_len * kv_dim)?,
            v_shd: alloc(seq_len * kv_dim)?,
            q_hsd: alloc(seq_len * q_dim)?,
            k_hsd: alloc(seq_len * kv_dim)?,
            v_hsd: alloc(seq_len * kv_dim)?,
            q_rot: alloc(seq_len * q_dim)?,
            k_rot: alloc(seq_len * kv_dim)?,
            attn_shd: alloc(seq_len * q_dim)?,
            o_out: alloc(seq_len * hidden)?,
            gate: alloc(seq_len * inter)?,
            up: alloc(seq_len * inter)?,
            mlp_mid: alloc(seq_len * inter)?,
            mlp_out: alloc(seq_len * hidden)?,
            last_hidden: alloc(logit_rows * hidden)?,
            logits: alloc(logit_rows * cfg.vocab_size)?,
        })
    }
}

/// GPU CUDA inference engine for `Qwen2ForCausalLM` (`F32`, `Bf16`, or `F16`).
pub struct CudaQwen2Engine {
    ctx: Arc<CudaContext>,
    stream: CudaStream,
    kernels: CudaKernels,
    cublas: CuBlasHandle,
    config: Qwen2Config,
    compute_dtype: DType,
    embed_tokens: Arc<GpuFloatBuffer>,
    layers: Vec<CudaLayerWeights>,
    final_norm: GpuFloatBuffer,
    lm_head: Arc<GpuFloatBuffer>,
    weight_vram_bytes: usize,
    scratch: RefCell<Option<GpuScratch>>,
}

impl fmt::Debug for CudaQwen2Engine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaQwen2Engine")
            .field("device_name", &self.ctx.device_name())
            .field("compute_dtype", &self.compute_dtype)
            .field("num_layers", &self.config.num_hidden_layers)
            .field("weight_vram_bytes", &self.weight_vram_bytes)
            .finish()
    }
}

impl CudaQwen2Engine {
    /// Initializes CUDA on `device_ordinal`, loads native CUBIN kernels + `cuBLAS`, and
    /// uploads all validated [`Qwen2Weights`] to GPU VRAM in `compute_dtype`.
    pub fn from_weights(
        weights: &Qwen2Weights,
        device_ordinal: i32,
        compute_dtype: DType,
    ) -> Result<Self> {
        if !matches!(compute_dtype, DType::F32 | DType::F16 | DType::Bf16) {
            return Err(FerrumError::Unsupported {
                feature: format!(
                    "CudaQwen2Engine compute_dtype {compute_dtype} (supported: f32, f16, bf16)"
                ),
            });
        }
        weights.config.validate()?;

        let ctx = CudaContext::new(device_ordinal)?;
        let stream = ctx.create_stream()?;
        let kernels = CudaKernels::load(Arc::clone(&ctx))?;
        let cublas = CuBlasHandle::new(Arc::clone(&ctx))?;

        let embed_tokens = Arc::new(upload_tensor(
            &ctx,
            &weights.embed_tokens,
            compute_dtype,
            &stream,
        )?);
        let final_norm = upload_tensor(&ctx, &weights.final_norm, compute_dtype, &stream)?;
        let lm_head = if weights.config.tie_word_embeddings {
            Arc::clone(&embed_tokens)
        } else {
            Arc::new(upload_tensor(
                &ctx,
                &weights.lm_head,
                compute_dtype,
                &stream,
            )?)
        };

        let mut layers = Vec::with_capacity(weights.layers.len());
        let mut weight_vram_bytes = embed_tokens.byte_len() + final_norm.byte_len();
        if !weights.config.tie_word_embeddings {
            weight_vram_bytes += lm_head.byte_len();
        }

        for layer in &weights.layers {
            let gpu_layer = CudaLayerWeights {
                input_layernorm: upload_tensor(
                    &ctx,
                    &layer.input_layernorm,
                    compute_dtype,
                    &stream,
                )?,
                q_proj_weight: upload_tensor(&ctx, &layer.q_proj_weight, compute_dtype, &stream)?,
                q_proj_bias: upload_tensor(&ctx, &layer.q_proj_bias, compute_dtype, &stream)?,
                k_proj_weight: upload_tensor(&ctx, &layer.k_proj_weight, compute_dtype, &stream)?,
                k_proj_bias: upload_tensor(&ctx, &layer.k_proj_bias, compute_dtype, &stream)?,
                v_proj_weight: upload_tensor(&ctx, &layer.v_proj_weight, compute_dtype, &stream)?,
                v_proj_bias: upload_tensor(&ctx, &layer.v_proj_bias, compute_dtype, &stream)?,
                o_proj_weight: upload_tensor(&ctx, &layer.o_proj_weight, compute_dtype, &stream)?,
                post_attention_layernorm: upload_tensor(
                    &ctx,
                    &layer.post_attention_layernorm,
                    compute_dtype,
                    &stream,
                )?,
                gate_proj_weight: upload_tensor(
                    &ctx,
                    &layer.gate_proj_weight,
                    compute_dtype,
                    &stream,
                )?,
                up_proj_weight: upload_tensor(&ctx, &layer.up_proj_weight, compute_dtype, &stream)?,
                down_proj_weight: upload_tensor(
                    &ctx,
                    &layer.down_proj_weight,
                    compute_dtype,
                    &stream,
                )?,
            };
            weight_vram_bytes += gpu_layer.byte_len();
            layers.push(gpu_layer);
        }
        stream.synchronize()?;

        Ok(Self {
            ctx,
            stream,
            kernels,
            cublas,
            config: weights.config.clone(),
            compute_dtype,
            embed_tokens,
            layers,
            final_norm,
            lm_head,
            weight_vram_bytes,
            scratch: RefCell::new(None),
        })
    }

    /// Borrows the validated model configuration.
    pub fn config(&self) -> &Qwen2Config {
        &self.config
    }

    /// Returns the active GPU compute/storage dtype (`F32`, `F16`, or `Bf16`).
    pub fn compute_dtype(&self) -> DType {
        self.compute_dtype
    }

    /// Returns exact GPU VRAM bytes occupied by uploaded model weights.
    pub fn weight_vram_bytes(&self) -> usize {
        self.weight_vram_bytes
    }

    /// Returns the queried GPU device name.
    pub fn device_name(&self) -> &str {
        self.ctx.device_name()
    }

    /// Allocates a matching contiguous [`GpuKvCache`] in GPU VRAM with capacity `max_seq_len`.
    pub fn create_kv_cache(&self, max_seq_len: usize) -> Result<GpuKvCache> {
        GpuKvCache::new(
            Arc::clone(&self.ctx),
            &self.config,
            self.compute_dtype,
            max_seq_len,
            &self.stream,
        )
    }

    /// Allocates a matching physical paged [`GpuPagedKvPool`] in VRAM with `num_blocks` blocks.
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

    /// Borrows the underlying CUDA context (for external microbenchmarks and timing).
    pub fn cuda_context(&self) -> &Arc<CudaContext> {
        &self.ctx
    }

    /// Borrows the engine's dedicated CUDA execution stream.
    pub fn cuda_stream(&self) -> &CudaStream {
        &self.stream
    }

    /// Borrows loaded CUDA CUBIN kernels.
    pub fn cuda_kernels(&self) -> &CudaKernels {
        &self.kernels
    }

    /// Records a CUDA completion event fence on this engine's stream for event-safe KV reclamation.
    pub fn record_kv_fence(&self, pool: &GpuPagedKvPool) -> Result<SharedFence> {
        pool.record_completion_fence(&self.stream)
    }

    /// Enqueues a GPU Copy-on-Write block copy on this engine's stream before mutating a tail block.
    pub fn apply_paged_cow_copy(
        &self,
        pool: &mut GpuPagedKvPool,
        cow: CowCopyAction,
    ) -> Result<()> {
        pool.apply_cow_copy(&self.kernels, cow, &self.stream)
    }

    /// Runs paged prefill, suffix-prefill (`start_pos > 0`), or single-token decode on GPU
    /// against `block_table` and `pool`, returning `[vocab_size]` FP32 logits.
    pub fn forward_paged(
        &self,
        token_ids: &[u32],
        start_pos: usize,
        block_table: &BlockTable,
        pool: &mut GpuPagedKvPool,
    ) -> Result<Vec<f32>> {
        if token_ids.is_empty() {
            return Err(FerrumError::invalid_input(
                "GPU paged forward pass requires at least one token ID",
            ));
        }
        if pool.dtype() != self.compute_dtype {
            return Err(FerrumError::DTypeMismatch {
                expected: self.compute_dtype,
                actual: pool.dtype(),
            });
        }
        if block_table.block_size() != pool.block_size() {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "BlockTable block_size ({}) != GPU paged pool block_size ({})",
                    block_table.block_size(),
                    pool.block_size()
                ),
            });
        }

        let seq_len = token_ids.len();
        let end_pos = start_pos
            .checked_add(seq_len)
            .ok_or(FerrumError::Overflow {
                context: "GPU paged forward end_pos",
            })?;
        if end_pos > block_table.num_tokens() {
            return Err(FerrumError::OutOfBounds {
                message: format!(
                    "GPU paged forward range {start_pos}..{end_pos} exceeds BlockTable num_tokens {}",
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

        let vocab_size = self.config.vocab_size;
        for &tok in token_ids {
            if (tok as usize) >= vocab_size {
                return Err(FerrumError::OutOfBounds {
                    message: format!("token ID {tok} out of bounds for vocab_size {vocab_size}"),
                });
            }
        }

        // Validate every physical block ID on host BEFORE uploading block_table to VRAM.
        let block_ids_host = block_table.physical_block_ids();
        for &bid in &block_ids_host {
            if (bid as usize) >= pool.num_blocks() {
                return Err(FerrumError::OutOfBounds {
                    message: format!(
                        "BlockTable physical block {bid} out of range for GPU pool num_blocks={}",
                        pool.num_blocks()
                    ),
                });
            }
        }

        let positions_host: Vec<u32> = (start_pos..end_pos)
            .map(|p| {
                u32::try_from(p).map_err(|_| FerrumError::Overflow {
                    context: "GPU paged RoPE position u32 conversion",
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let token_ids_gpu =
            DeviceBuffer::from_host_slice(Arc::clone(&self.ctx), token_ids, &self.stream)?;
        let positions_gpu =
            DeviceBuffer::from_host_slice(Arc::clone(&self.ctx), &positions_host, &self.stream)?;
        let block_table_gpu =
            DeviceBuffer::from_host_slice(Arc::clone(&self.ctx), &block_ids_host, &self.stream)?;

        let mut scratch_guard = self.scratch.borrow_mut();
        let need_alloc = scratch_guard
            .as_ref()
            .is_none_or(|s| s.seq_len != seq_len || s.logit_rows != 1);
        if need_alloc {
            self.stream.synchronize()?;
            *scratch_guard = Some(GpuScratch::allocate(
                &self.ctx,
                &self.config,
                self.compute_dtype,
                seq_len,
                1,
                &self.stream,
            )?);
        }
        let s = scratch_guard.as_mut().expect("scratch initialized above");

        let hidden = self.config.hidden_size;
        let inter = self.config.intermediate_size;
        let h_q = self.config.num_attention_heads;
        let h_kv = self.config.num_key_value_heads;
        let head_dim = self.config.head_dim();
        let q_dim = self.config.q_dim();
        let kv_dim = self.config.kv_dim();
        let block_size = pool.block_size();
        let num_pool_blocks = pool.num_blocks();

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

            self.cublas.linear_nt(
                &s.norm,
                &layer.q_proj_weight,
                &mut s.q_shd,
                seq_len,
                hidden,
                q_dim,
                &self.stream,
            )?;
            self.kernels.add_bias_inplace(
                &mut s.q_shd,
                &layer.q_proj_bias,
                seq_len,
                q_dim,
                &self.stream,
            )?;

            self.cublas.linear_nt(
                &s.norm,
                &layer.k_proj_weight,
                &mut s.k_shd,
                seq_len,
                hidden,
                kv_dim,
                &self.stream,
            )?;
            self.kernels.add_bias_inplace(
                &mut s.k_shd,
                &layer.k_proj_bias,
                seq_len,
                kv_dim,
                &self.stream,
            )?;

            self.cublas.linear_nt(
                &s.norm,
                &layer.v_proj_weight,
                &mut s.v_shd,
                seq_len,
                hidden,
                kv_dim,
                &self.stream,
            )?;
            self.kernels.add_bias_inplace(
                &mut s.v_shd,
                &layer.v_proj_bias,
                seq_len,
                kv_dim,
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

            // Scatter new K/V directly into physical blocks via block_table.
            {
                let (k_pool, v_pool) = pool.layer_kv_mut(layer_idx)?;
                self.kernels.paged_kv_write(
                    &s.k_rot,
                    &s.v_hsd,
                    k_pool,
                    v_pool,
                    &block_table_gpu,
                    h_kv,
                    seq_len,
                    head_dim,
                    block_size,
                    num_pool_blocks,
                    start_pos,
                    &self.stream,
                )?;
            }

            // Tiled online-softmax paged causal GQA attention across all prefix + new blocks.
            {
                let (k_pool, v_pool) = pool.layer_kv(layer_idx)?;
                self.kernels.paged_gqa_attention(
                    &s.q_rot,
                    k_pool,
                    v_pool,
                    &block_table_gpu,
                    &mut s.attn_shd,
                    h_q,
                    h_kv,
                    seq_len,
                    head_dim,
                    block_size,
                    num_pool_blocks,
                    start_pos,
                    &self.stream,
                )?;
            }

            self.cublas.linear_nt(
                &s.attn_shd,
                &layer.o_proj_weight,
                &mut s.o_out,
                seq_len,
                q_dim,
                hidden,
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
            self.cublas.linear_nt(
                &s.norm,
                &layer.gate_proj_weight,
                &mut s.gate,
                seq_len,
                hidden,
                inter,
                &self.stream,
            )?;
            self.cublas.linear_nt(
                &s.norm,
                &layer.up_proj_weight,
                &mut s.up,
                seq_len,
                hidden,
                inter,
                &self.stream,
            )?;
            self.kernels
                .silu_mul(&s.gate, &s.up, &mut s.mlp_mid, &self.stream)?;
            self.cublas.linear_nt(
                &s.mlp_mid,
                &layer.down_proj_weight,
                &mut s.mlp_out,
                seq_len,
                inter,
                hidden,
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
        self.kernels.slice_row(
            &s.norm,
            &mut s.last_hidden,
            seq_len,
            hidden,
            seq_len - 1,
            &self.stream,
        )?;
        self.cublas.linear_nt(
            &s.last_hidden,
            &self.lm_head,
            &mut s.logits,
            1,
            hidden,
            vocab_size,
            &self.stream,
        )?;

        // Synchronizes `self.stream` inside D2H so temporary GPU buffers (`token_ids_gpu`,
        // `positions_gpu`, `block_table_gpu`) remain alive for the entire GPU pass!
        s.logits.copy_to_host_f32(&self.stream)
    }

    /// Executes a packed ragged batch of variable-length chunked prefills and decode tokens
    /// on GPU in ONE batched pass (sharing all `cuBLAS GemmEx` weight reads across sequences!).
    pub fn forward_paged_batch(
        &self,
        entries: &[PagedBatchEntry<'_>],
        pool: &mut GpuPagedKvPool,
    ) -> Result<Vec<Option<Vec<f32>>>> {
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

        // Host-validate every entry, token ID, position, and physical block ID BEFORE uploading!
        let mut flat_tokens: Vec<u32> = Vec::new();
        let mut flat_positions: Vec<u32> = Vec::new();
        let mut token_seq_ids: Vec<u32> = Vec::new();
        let mut flat_block_tables: Vec<u32> = Vec::new();
        let mut bt_offsets: Vec<u32> = Vec::with_capacity(entries.len());
        let mut bt_lens: Vec<u32> = Vec::with_capacity(entries.len());
        let mut logit_row_indices: Vec<u32> = Vec::new();
        let mut logit_entry_positions: Vec<usize> = Vec::new();

        for (seq_i, entry) in entries.iter().enumerate() {
            if entry.token_ids.is_empty() {
                return Err(FerrumError::invalid_input(
                    "GPU paged batch entry requires at least one token",
                ));
            }
            if entry.block_table.block_size() != block_size {
                return Err(FerrumError::InvalidShape {
                    message: format!(
                        "BlockTable block_size ({}) != GPU paged pool block_size ({block_size})",
                        entry.block_table.block_size()
                    ),
                });
            }
            let seq_len = entry.token_ids.len();
            let end_pos = entry
                .start_pos
                .checked_add(seq_len)
                .ok_or(FerrumError::Overflow {
                    context: "GPU paged batch end_pos",
                })?;
            if end_pos > entry.block_table.num_tokens() {
                return Err(FerrumError::OutOfBounds {
                    message: format!(
                        "GPU paged batch range {}..{end_pos} exceeds BlockTable num_tokens {}",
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

            let phys_ids = entry.block_table.physical_block_ids();
            for &bid in &phys_ids {
                if (bid as usize) >= num_pool_blocks {
                    return Err(FerrumError::OutOfBounds {
                        message: format!(
                            "BlockTable physical block {bid} out of range for GPU pool num_blocks={num_pool_blocks}"
                        ),
                    });
                }
            }

            let bt_off =
                u32::try_from(flat_block_tables.len()).map_err(|_| FerrumError::Overflow {
                    context: "GPU ragged bt_offsets u32",
                })?;
            let bt_len = u32::try_from(phys_ids.len()).map_err(|_| FerrumError::Overflow {
                context: "GPU ragged bt_lens u32",
            })?;
            let seq_u32 = u32::try_from(seq_i).map_err(|_| FerrumError::Overflow {
                context: "GPU ragged seq_i u32",
            })?;
            bt_offsets.push(bt_off);
            bt_lens.push(bt_len);
            flat_block_tables.extend_from_slice(&phys_ids);

            for (off, &tok) in entry.token_ids.iter().enumerate() {
                flat_tokens.push(tok);
                token_seq_ids.push(seq_u32);
                flat_positions.push(u32::try_from(entry.start_pos + off).map_err(|_| {
                    FerrumError::Overflow {
                        context: "GPU ragged position u32",
                    }
                })?);
            }

            if entry.compute_logits {
                let last_packed_row =
                    u32::try_from(flat_tokens.len() - 1).map_err(|_| FerrumError::Overflow {
                        context: "GPU ragged logit_row_indices u32",
                    })?;
                logit_row_indices.push(last_packed_row);
                logit_entry_positions.push(seq_i);
            }
        }

        let total_tokens = flat_tokens.len();
        let num_logits = logit_row_indices.len();
        let scratch_logit_rows = num_logits.max(1);

        let token_ids_gpu =
            DeviceBuffer::from_host_slice(Arc::clone(&self.ctx), &flat_tokens, &self.stream)?;
        let positions_gpu =
            DeviceBuffer::from_host_slice(Arc::clone(&self.ctx), &flat_positions, &self.stream)?;
        let token_seq_ids_gpu =
            DeviceBuffer::from_host_slice(Arc::clone(&self.ctx), &token_seq_ids, &self.stream)?;
        let flat_bt_gpu =
            DeviceBuffer::from_host_slice(Arc::clone(&self.ctx), &flat_block_tables, &self.stream)?;
        let bt_offsets_gpu =
            DeviceBuffer::from_host_slice(Arc::clone(&self.ctx), &bt_offsets, &self.stream)?;
        let bt_lens_gpu =
            DeviceBuffer::from_host_slice(Arc::clone(&self.ctx), &bt_lens, &self.stream)?;
        let logit_indices_gpu = if num_logits > 0 {
            Some(DeviceBuffer::from_host_slice(
                Arc::clone(&self.ctx),
                &logit_row_indices,
                &self.stream,
            )?)
        } else {
            None
        };

        let meta = RaggedPagedKvMeta {
            token_seq_ids: &token_seq_ids_gpu,
            token_positions: &positions_gpu,
            flat_block_tables: &flat_bt_gpu,
            bt_offsets: &bt_offsets_gpu,
            bt_lens: &bt_lens_gpu,
        };

        let mut scratch_guard = self.scratch.borrow_mut();
        let need_alloc = scratch_guard
            .as_ref()
            .is_none_or(|s| s.seq_len != total_tokens || s.logit_rows != scratch_logit_rows);
        if need_alloc {
            self.stream.synchronize()?;
            *scratch_guard = Some(GpuScratch::allocate(
                &self.ctx,
                &self.config,
                self.compute_dtype,
                total_tokens,
                scratch_logit_rows,
                &self.stream,
            )?);
        }
        let s = scratch_guard.as_mut().expect("scratch initialized above");

        let hidden = self.config.hidden_size;
        let inter = self.config.intermediate_size;
        let h_q = self.config.num_attention_heads;
        let h_kv = self.config.num_key_value_heads;
        let head_dim = self.config.head_dim();
        let q_dim = self.config.q_dim();
        let kv_dim = self.config.kv_dim();

        // 1. Packed token embeddings -> [total_tokens, hidden]
        self.kernels.embedding(
            &self.embed_tokens,
            &token_ids_gpu,
            &mut s.h,
            vocab_size,
            hidden,
            &self.stream,
        )?;

        // 2. Stacked decoder layers: ONE batched GEMM per projection across all N sequences!
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            self.kernels.rms_norm(
                &s.h,
                &layer.input_layernorm,
                &mut s.norm,
                total_tokens,
                hidden,
                self.config.rms_norm_eps,
                &self.stream,
            )?;

            self.cublas.linear_nt(
                &s.norm,
                &layer.q_proj_weight,
                &mut s.q_shd,
                total_tokens,
                hidden,
                q_dim,
                &self.stream,
            )?;
            self.kernels.add_bias_inplace(
                &mut s.q_shd,
                &layer.q_proj_bias,
                total_tokens,
                q_dim,
                &self.stream,
            )?;

            self.cublas.linear_nt(
                &s.norm,
                &layer.k_proj_weight,
                &mut s.k_shd,
                total_tokens,
                hidden,
                kv_dim,
                &self.stream,
            )?;
            self.kernels.add_bias_inplace(
                &mut s.k_shd,
                &layer.k_proj_bias,
                total_tokens,
                kv_dim,
                &self.stream,
            )?;

            self.cublas.linear_nt(
                &s.norm,
                &layer.v_proj_weight,
                &mut s.v_shd,
                total_tokens,
                hidden,
                kv_dim,
                &self.stream,
            )?;
            self.kernels.add_bias_inplace(
                &mut s.v_shd,
                &layer.v_proj_bias,
                total_tokens,
                kv_dim,
                &self.stream,
            )?;

            self.kernels.transpose_shd_to_hsd(
                &s.q_shd,
                &mut s.q_hsd,
                total_tokens,
                h_q,
                head_dim,
                &self.stream,
            )?;
            self.kernels.transpose_shd_to_hsd(
                &s.k_shd,
                &mut s.k_hsd,
                total_tokens,
                h_kv,
                head_dim,
                &self.stream,
            )?;
            self.kernels.transpose_shd_to_hsd(
                &s.v_shd,
                &mut s.v_hsd,
                total_tokens,
                h_kv,
                head_dim,
                &self.stream,
            )?;

            // RoPE indexes `positions_gpu[t]` per packed token -> already ragged-safe!
            self.kernels.rope(
                &s.q_hsd,
                &positions_gpu,
                &mut s.q_rot,
                [1, h_q, total_tokens, head_dim],
                self.config.rope_theta,
                &self.stream,
            )?;
            self.kernels.rope(
                &s.k_hsd,
                &positions_gpu,
                &mut s.k_rot,
                [1, h_kv, total_tokens, head_dim],
                self.config.rope_theta,
                &self.stream,
            )?;

            // Ragged scatter K/V across all sequences in ONE kernel launch!
            {
                let (k_pool, v_pool) = pool.layer_kv_mut(layer_idx)?;
                self.kernels.paged_kv_write_ragged(
                    &s.k_rot,
                    &s.v_hsd,
                    k_pool,
                    v_pool,
                    meta,
                    h_kv,
                    total_tokens,
                    head_dim,
                    block_size,
                    num_pool_blocks,
                    &self.stream,
                )?;
            }

            // Ragged paged causal GQA attention across all sequences in ONE kernel launch!
            {
                let (k_pool, v_pool) = pool.layer_kv(layer_idx)?;
                self.kernels.paged_gqa_attention_ragged(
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
                    &self.stream,
                )?;
            }

            self.cublas.linear_nt(
                &s.attn_shd,
                &layer.o_proj_weight,
                &mut s.o_out,
                total_tokens,
                q_dim,
                hidden,
                &self.stream,
            )?;
            self.kernels.add_inplace(&mut s.h, &s.o_out, &self.stream)?;

            self.kernels.rms_norm(
                &s.h,
                &layer.post_attention_layernorm,
                &mut s.norm,
                total_tokens,
                hidden,
                self.config.rms_norm_eps,
                &self.stream,
            )?;
            self.cublas.linear_nt(
                &s.norm,
                &layer.gate_proj_weight,
                &mut s.gate,
                total_tokens,
                hidden,
                inter,
                &self.stream,
            )?;
            self.cublas.linear_nt(
                &s.norm,
                &layer.up_proj_weight,
                &mut s.up,
                total_tokens,
                hidden,
                inter,
                &self.stream,
            )?;
            self.kernels
                .silu_mul(&s.gate, &s.up, &mut s.mlp_mid, &self.stream)?;
            self.cublas.linear_nt(
                &s.mlp_mid,
                &layer.down_proj_weight,
                &mut s.mlp_out,
                total_tokens,
                inter,
                hidden,
                &self.stream,
            )?;
            self.kernels
                .add_inplace(&mut s.h, &s.mlp_out, &self.stream)?;
        }

        // 3. Selective LM head: skip completely if this iteration ran only intermediate chunks!
        let mut results: Vec<Option<Vec<f32>>> = vec![None; entries.len()];
        if let Some(ref idx_gpu) = logit_indices_gpu {
            self.kernels.rms_norm(
                &s.h,
                &self.final_norm,
                &mut s.norm,
                total_tokens,
                hidden,
                self.config.rms_norm_eps,
                &self.stream,
            )?;
            self.kernels.gather_rows(
                &s.norm,
                idx_gpu,
                &mut s.last_hidden,
                total_tokens,
                hidden,
                &self.stream,
            )?;
            self.cublas.linear_nt(
                &s.last_hidden,
                &self.lm_head,
                &mut s.logits,
                num_logits,
                hidden,
                vocab_size,
                &self.stream,
            )?;

            // Synchronizes `self.stream` inside D2H so all temporary GPU metadata buffers
            // remain alive for the entire batched pass!
            let all_logits = s.logits.copy_to_host_f32(&self.stream)?;
            for (slot_idx, &entry_idx) in logit_entry_positions.iter().enumerate() {
                let start = slot_idx * vocab_size;
                results[entry_idx] = Some(all_logits[start..start + vocab_size].to_vec());
            }
        } else {
            // Synchronize so temporary GPU metadata buffers stay alive until all kernels finish.
            self.stream.synchronize()?;
        }

        Ok(results)
    }

    /// Runs prompt prefill on GPU and returns the last token's `[vocab_size]` FP32 logits.
    pub fn forward_prefill(&self, token_ids: &[u32], cache: &mut GpuKvCache) -> Result<Vec<f32>> {
        let trace = self.forward_internal(token_ids, cache, false)?;
        Ok(trace.last_token_logits)
    }

    /// Runs single-token autoregressive decode on GPU and returns `[vocab_size]` FP32 logits.
    pub fn forward_decode(&self, token_id: u32, cache: &mut GpuKvCache) -> Result<Vec<f32>> {
        let trace = self.forward_internal(&[token_id], cache, false)?;
        Ok(trace.last_token_logits)
    }

    /// Runs GPU forward pass and downloads per-layer hidden states + logits for P03-T04 verification.
    pub fn forward_with_trace(
        &self,
        token_ids: &[u32],
        cache: &mut GpuKvCache,
    ) -> Result<ForwardTrace> {
        self.forward_internal(token_ids, cache, true)
    }

    fn forward_internal(
        &self,
        token_ids: &[u32],
        cache: &mut GpuKvCache,
        capture_trace: bool,
    ) -> Result<ForwardTrace> {
        if token_ids.is_empty() {
            return Err(FerrumError::invalid_input(
                "GPU forward pass requires at least one token ID",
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
        if start_pos + seq_len > self.config.max_position_embeddings {
            return Err(FerrumError::OutOfBounds {
                message: format!(
                    "sequence end {} exceeds max_position_embeddings {}",
                    start_pos + seq_len,
                    self.config.max_position_embeddings
                ),
            });
        }

        let vocab_size = self.config.vocab_size;
        for &tok in token_ids {
            if (tok as usize) >= vocab_size {
                return Err(FerrumError::OutOfBounds {
                    message: format!("token ID {tok} out of bounds for vocab_size {vocab_size}"),
                });
            }
        }

        let positions_host: Vec<u32> = (start_pos..start_pos + seq_len)
            .map(|p| {
                u32::try_from(p).map_err(|_| FerrumError::Overflow {
                    context: "GPU RoPE position u32 conversion",
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let token_ids_gpu =
            DeviceBuffer::from_host_slice(Arc::clone(&self.ctx), token_ids, &self.stream)?;
        let positions_gpu =
            DeviceBuffer::from_host_slice(Arc::clone(&self.ctx), &positions_host, &self.stream)?;

        let mut scratch_guard = self.scratch.borrow_mut();
        let need_alloc = scratch_guard
            .as_ref()
            .is_none_or(|s| s.seq_len != seq_len || s.logit_rows != 1);
        if need_alloc {
            // Synchronize before dropping old scratch buffers in case any async work used them.
            self.stream.synchronize()?;
            *scratch_guard = Some(GpuScratch::allocate(
                &self.ctx,
                &self.config,
                self.compute_dtype,
                seq_len,
                1,
                &self.stream,
            )?);
        }
        let s = scratch_guard.as_mut().expect("scratch initialized above");

        let hidden = self.config.hidden_size;
        let inter = self.config.intermediate_size;
        let h_q = self.config.num_attention_heads;
        let h_kv = self.config.num_key_value_heads;
        let head_dim = self.config.head_dim();
        let q_dim = self.config.q_dim();
        let kv_dim = self.config.kv_dim();
        let max_seq_len = cache.max_seq_len();

        // 1. Token embedding lookup -> [seq_len, hidden]
        self.kernels.embedding(
            &self.embed_tokens,
            &token_ids_gpu,
            &mut s.h,
            vocab_size,
            hidden,
            &self.stream,
        )?;
        let embedding_hidden = if capture_trace {
            s.h.copy_to_host_f32(&self.stream)?
        } else {
            Vec::new()
        };
        let mut layer_outputs = if capture_trace {
            Vec::with_capacity(self.layers.len())
        } else {
            Vec::new()
        };

        // 2. Stacked decoder layers (zero host-device sync inside loop unless tracing!)
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            // 2a. Pre-attention RMSNorm
            self.kernels.rms_norm(
                &s.h,
                &layer.input_layernorm,
                &mut s.norm,
                seq_len,
                hidden,
                self.config.rms_norm_eps,
                &self.stream,
            )?;

            // 2b. Q/K/V projections (cuBLAS GemmEx FP32-accum) + Qwen2 biases
            self.cublas.linear_nt(
                &s.norm,
                &layer.q_proj_weight,
                &mut s.q_shd,
                seq_len,
                hidden,
                q_dim,
                &self.stream,
            )?;
            self.kernels.add_bias_inplace(
                &mut s.q_shd,
                &layer.q_proj_bias,
                seq_len,
                q_dim,
                &self.stream,
            )?;

            self.cublas.linear_nt(
                &s.norm,
                &layer.k_proj_weight,
                &mut s.k_shd,
                seq_len,
                hidden,
                kv_dim,
                &self.stream,
            )?;
            self.kernels.add_bias_inplace(
                &mut s.k_shd,
                &layer.k_proj_bias,
                seq_len,
                kv_dim,
                &self.stream,
            )?;

            self.cublas.linear_nt(
                &s.norm,
                &layer.v_proj_weight,
                &mut s.v_shd,
                seq_len,
                hidden,
                kv_dim,
                &self.stream,
            )?;
            self.kernels.add_bias_inplace(
                &mut s.v_shd,
                &layer.v_proj_bias,
                seq_len,
                kv_dim,
                &self.stream,
            )?;

            // 2c. Head split [S, H, D] -> [H, S, D] and half-split RoPE on Q & K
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

            // 2d. Append K, V into contiguous GPU KV cache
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

            // 2e. Tiled online-softmax causal GQA attention -> [S, q_dim]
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

            // 2f. Output projection + residual add
            self.cublas.linear_nt(
                &s.attn_shd,
                &layer.o_proj_weight,
                &mut s.o_out,
                seq_len,
                q_dim,
                hidden,
                &self.stream,
            )?;
            self.kernels.add_inplace(&mut s.h, &s.o_out, &self.stream)?;

            // 2g. Post-attention RMSNorm + SwiGLU MLP + residual add
            self.kernels.rms_norm(
                &s.h,
                &layer.post_attention_layernorm,
                &mut s.norm,
                seq_len,
                hidden,
                self.config.rms_norm_eps,
                &self.stream,
            )?;
            self.cublas.linear_nt(
                &s.norm,
                &layer.gate_proj_weight,
                &mut s.gate,
                seq_len,
                hidden,
                inter,
                &self.stream,
            )?;
            self.cublas.linear_nt(
                &s.norm,
                &layer.up_proj_weight,
                &mut s.up,
                seq_len,
                hidden,
                inter,
                &self.stream,
            )?;
            self.kernels
                .silu_mul(&s.gate, &s.up, &mut s.mlp_mid, &self.stream)?;
            self.cublas.linear_nt(
                &s.mlp_mid,
                &layer.down_proj_weight,
                &mut s.mlp_out,
                seq_len,
                inter,
                hidden,
                &self.stream,
            )?;
            self.kernels
                .add_inplace(&mut s.h, &s.mlp_out, &self.stream)?;

            if capture_trace {
                layer_outputs.push(s.h.copy_to_host_f32(&self.stream)?);
            }
        }

        // 3. Final RMSNorm
        self.kernels.rms_norm(
            &s.h,
            &self.final_norm,
            &mut s.norm,
            seq_len,
            hidden,
            self.config.rms_norm_eps,
            &self.stream,
        )?;
        let final_norm_hidden = if capture_trace {
            s.norm.copy_to_host_f32(&self.stream)?
        } else {
            Vec::new()
        };

        // 4. Slice last token [1, hidden] and run LM head -> [vocab_size]
        self.kernels.slice_row(
            &s.norm,
            &mut s.last_hidden,
            seq_len,
            hidden,
            seq_len - 1,
            &self.stream,
        )?;
        self.cublas.linear_nt(
            &s.last_hidden,
            &self.lm_head,
            &mut s.logits,
            1,
            hidden,
            vocab_size,
            &self.stream,
        )?;

        // Download final logits (synchronizes `self.stream`, so `token_ids_gpu` and
        // `positions_gpu` are guaranteed complete before they drop at end of function!).
        let last_token_logits = s.logits.copy_to_host_f32(&self.stream)?;
        cache.advance_seq_len(seq_len)?;

        Ok(ForwardTrace {
            seq_len,
            embedding_hidden,
            layer_outputs,
            final_norm_hidden,
            last_token_logits,
        })
    }
}

fn upload_tensor(
    ctx: &Arc<CudaContext>,
    tensor: &Tensor,
    target_dtype: DType,
    stream: &CudaStream,
) -> Result<GpuFloatBuffer> {
    match (tensor.dtype(), target_dtype) {
        (DType::F32, DType::F32) => GpuFloatBuffer::from_f32_slice(
            Arc::clone(ctx),
            DType::F32,
            tensor.as_f32_slice()?,
            stream,
        ),
        (DType::F16, DType::F16) => {
            GpuFloatBuffer::from_f16_slice(Arc::clone(ctx), tensor.as_f16_slice()?, stream)
        }
        (DType::Bf16, DType::Bf16) => {
            GpuFloatBuffer::from_bf16_slice(Arc::clone(ctx), tensor.as_bf16_slice()?, stream)
        }
        _ => {
            let vals = tensor.to_vec_f32()?;
            GpuFloatBuffer::from_f32_slice(Arc::clone(ctx), target_dtype, &vals, stream)
        }
    }
}
