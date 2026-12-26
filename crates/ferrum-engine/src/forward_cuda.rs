//! CUDA GPU implementation of `Qwen2ForCausalLM` supporting `F32`, `Bf16`, and `F16`
//! with **FP32 accumulation** via `cuBLAS GemmEx` and custom native CUBIN kernels.
//!
//! All 290 weights reside in GPU VRAM once loaded; decode reuses pre-allocated
//! sequence-length scratch buffers with zero per-layer host-device round trips.

use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

use ferrum_core::{DType, FerrumError, Result};
use ferrum_cuda::{
    CuBlasHandle, CudaContext, CudaGraphExec, CudaKernels, CudaStream, DeviceBuffer,
    GpuFloatBuffer, NvtxRange, PinnedHostBuffer, RaggedPagedKvMeta,
};
use ferrum_kv::{BlockTable, CowCopyAction, SharedFence};
use ferrum_model::{Qwen2Config, Qwen2Weights};
use ferrum_tensor::Tensor;
use serde::{Deserialize, Serialize};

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

/// Default fixed-address CSR block-table capacity for decode CUDA Graph buckets (`64 KiB`).
const GRAPH_MAX_BT_ENTRIES: usize = 16_384;
/// Upper bound on cached instantiated decode CUDA Graphs across distinct pool allocations.
const MAX_CACHED_DECODE_GRAPHS: usize = 16;

/// Runtime optimization toggles for [`CudaQwen2Engine`] (Phase P07).
///
/// Defaults enable verified kernel fusion, warp-cooperative Split-K attention,
/// persistent pinned metadata staging, and CUDA Graphs for decode buckets `[1, 2, 4, 8]`;
/// callers and benchmarks can toggle each optimization independently for A/B ablations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CudaOptimizationConfig {
    /// Use P07-T02 fused residual+RMSNorm, fused Q/KV bias+fast-RoPE+paged-write,
    /// and warp-cooperative coalesced paged GQA attention.
    pub enable_kernel_fusion: bool,
    /// Partition long-context single/small-batch decode attention across SMs via Split-K FlashDecoding.
    pub enable_splitk_attention: bool,
    /// Number of Split-K partitions when `total_tokens * h_q < sm_count` (typically `4` or `8`).
    pub splitk_partitions: usize,
    /// Reuse persistent pinned host + fixed-address GPU metadata staging buffers in eager mode.
    pub enable_persistent_metadata: bool,
    /// Capture & replay CUDA Graphs for pure-decode batches fitting `decode_graph_buckets`.
    pub enable_cuda_graphs: bool,
    /// Sorted list of padded decode batch-size buckets eligible for CUDA Graph capture.
    pub decode_graph_buckets: Vec<usize>,
}

impl Default for CudaOptimizationConfig {
    fn default() -> Self {
        Self {
            enable_kernel_fusion: true,
            enable_splitk_attention: true,
            splitk_partitions: 4,
            enable_persistent_metadata: true,
            enable_cuda_graphs: true,
            decode_graph_buckets: vec![1, 2, 4, 8],
        }
    }
}

/// Live telemetry counters for P07-T03 decode CUDA Graph capture, replay, and fallback.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaGraphStats {
    /// Number of decode bucket graphs captured & instantiated.
    pub captures: u64,
    /// Number of decode steps executed via single-call `cuGraphLaunch` replay.
    pub replays: u64,
    /// Number of `forward_paged_batch` calls executed via eager mode (prefill, oversized, or disabled).
    pub eager_fallbacks: u64,
    /// Number of stale/overflowing graph entries evicted (e.g., when switching KV pools).
    pub cache_evictions: u64,
    /// Number of currently live captured bucket graphs in the engine cache.
    pub active_cached_graphs: usize,
    /// Node count of the most recently captured decode CUDA Graph.
    pub last_captured_nodes: usize,
}

/// Persistent paired pinned-host + fixed-address GPU `u32` buffer for zero-alloc H2D metadata.
struct PinnedDeviceU32 {
    host: PinnedHostBuffer<u32>,
    dev: DeviceBuffer<u32>,
}

impl PinnedDeviceU32 {
    fn alloc_zeros(ctx: &Arc<CudaContext>, len: usize, stream: &CudaStream) -> Result<Self> {
        let host = PinnedHostBuffer::<u32>::alloc_zeros(Arc::clone(ctx), len)?;
        let dev = DeviceBuffer::<u32>::alloc_zeros(Arc::clone(ctx), len, stream)?;
        Ok(Self { host, dev })
    }

    fn upload_exact_or_pad(
        &mut self,
        values: &[u32],
        pad_value: u32,
        stream: &CudaStream,
    ) -> Result<()> {
        let cap = self.dev.len();
        if values.len() > cap {
            return Err(FerrumError::OutOfBounds {
                message: format!(
                    "PinnedDeviceU32 upload len ({}) exceeds fixed capacity ({cap})",
                    values.len()
                ),
            });
        }
        {
            let slice = self.host.as_mut_slice()?;
            slice[..values.len()].copy_from_slice(values);
            if values.len() < cap {
                slice[values.len()..].fill(pad_value);
            }
        }
        self.dev
            .copy_prefix_from_pinned_async(&mut self.host, cap, stream)
    }

    fn upload_prefix(&mut self, values: &[u32], stream: &CudaStream) -> Result<()> {
        if values.len() > self.dev.len() {
            return Err(FerrumError::OutOfBounds {
                message: format!(
                    "PinnedDeviceU32 prefix upload len ({}) exceeds capacity ({})",
                    values.len(),
                    self.dev.len()
                ),
            });
        }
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

/// Persistent fixed-address metadata buffers for either a decode graph bucket or eager steady-state.
struct PersistentRaggedMeta {
    tokens_len: usize,
    seqs_len: usize,
    bt_len: usize,
    logits_len: usize,
    token_ids: PinnedDeviceU32,
    positions: PinnedDeviceU32,
    token_seq_ids: PinnedDeviceU32,
    flat_block_tables: PinnedDeviceU32,
    bt_offsets: PinnedDeviceU32,
    bt_lens: PinnedDeviceU32,
    logit_row_indices: PinnedDeviceU32,
}

impl PersistentRaggedMeta {
    fn allocate(
        ctx: &Arc<CudaContext>,
        tokens_len: usize,
        seqs_len: usize,
        bt_len: usize,
        logits_len: usize,
        stream: &CudaStream,
    ) -> Result<Self> {
        Ok(Self {
            tokens_len,
            seqs_len,
            bt_len,
            logits_len,
            token_ids: PinnedDeviceU32::alloc_zeros(ctx, tokens_len, stream)?,
            positions: PinnedDeviceU32::alloc_zeros(ctx, tokens_len, stream)?,
            token_seq_ids: PinnedDeviceU32::alloc_zeros(ctx, tokens_len, stream)?,
            flat_block_tables: PinnedDeviceU32::alloc_zeros(ctx, bt_len.max(1), stream)?,
            bt_offsets: PinnedDeviceU32::alloc_zeros(ctx, seqs_len, stream)?,
            bt_lens: PinnedDeviceU32::alloc_zeros(ctx, seqs_len, stream)?,
            logit_row_indices: PinnedDeviceU32::alloc_zeros(ctx, logits_len.max(1), stream)?,
        })
    }

    fn as_ragged_meta(&self) -> RaggedPagedKvMeta<'_> {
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
struct DecodeGraphKey {
    bucket_size: usize,
    pool_id: u64,
    num_pool_blocks: usize,
    block_size: usize,
    splitk_num: usize,
    use_fused: bool,
}

/// Self-contained decode CUDA Graph bucket owning immutable fixed-address scratch,
/// fixed-address metadata buffers, and its instantiated [`CudaGraphExec`].
struct DecodeGraphBucket {
    scratch: GpuScratch,
    meta: PersistentRaggedMeta,
    exec: CudaGraphExec,
}

struct GpuScratch {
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
    splitk_partial_m: DeviceBuffer<f32>,
    splitk_partial_l: DeviceBuffer<f32>,
    splitk_partial_acc: DeviceBuffer<f32>,
}

impl GpuScratch {
    fn allocate(
        ctx: &Arc<CudaContext>,
        cfg: &Qwen2Config,
        dtype: DType,
        seq_len: usize,
        logit_rows: usize,
        max_splits: usize,
        stream: &CudaStream,
    ) -> Result<Self> {
        let hidden = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let head_dim = cfg.head_dim();
        let h_q = cfg.num_attention_heads;
        let splits = max_splits.max(1);
        let splitk_slots = seq_len * h_q * splits;
        let alloc = |len: usize| GpuFloatBuffer::alloc_zeros(Arc::clone(ctx), dtype, len, stream);

        Ok(Self {
            seq_len,
            logit_rows,
            max_splits: splits,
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
            splitk_partial_m: DeviceBuffer::<f32>::alloc_zeros(
                Arc::clone(ctx),
                splitk_slots,
                stream,
            )?,
            splitk_partial_l: DeviceBuffer::<f32>::alloc_zeros(
                Arc::clone(ctx),
                splitk_slots,
                stream,
            )?,
            splitk_partial_acc: DeviceBuffer::<f32>::alloc_zeros(
                Arc::clone(ctx),
                splitk_slots * head_dim,
                stream,
            )?,
        })
    }
    /// Returns `(device_ptr, byte_len)` pairs of every buffer inside `self` for graph verification.
    fn buffer_bindings(&self) -> Vec<(u64, usize)> {
        vec![
            (self.h.device_ptr(), self.h.byte_len()),
            (self.norm.device_ptr(), self.norm.byte_len()),
            (self.q_shd.device_ptr(), self.q_shd.byte_len()),
            (self.k_shd.device_ptr(), self.k_shd.byte_len()),
            (self.v_shd.device_ptr(), self.v_shd.byte_len()),
            (self.q_hsd.device_ptr(), self.q_hsd.byte_len()),
            (self.k_hsd.device_ptr(), self.k_hsd.byte_len()),
            (self.v_hsd.device_ptr(), self.v_hsd.byte_len()),
            (self.q_rot.device_ptr(), self.q_rot.byte_len()),
            (self.k_rot.device_ptr(), self.k_rot.byte_len()),
            (self.attn_shd.device_ptr(), self.attn_shd.byte_len()),
            (self.o_out.device_ptr(), self.o_out.byte_len()),
            (self.gate.device_ptr(), self.gate.byte_len()),
            (self.up.device_ptr(), self.up.byte_len()),
            (self.mlp_mid.device_ptr(), self.mlp_mid.byte_len()),
            (self.mlp_out.device_ptr(), self.mlp_out.byte_len()),
            (self.last_hidden.device_ptr(), self.last_hidden.byte_len()),
            (self.logits.device_ptr(), self.logits.byte_len()),
            (
                self.splitk_partial_m.device_ptr(),
                self.splitk_partial_m.byte_len(),
            ),
            (
                self.splitk_partial_l.device_ptr(),
                self.splitk_partial_l.byte_len(),
            ),
            (
                self.splitk_partial_acc.device_ptr(),
                self.splitk_partial_acc.byte_len(),
            ),
        ]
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
    opt_config: RefCell<CudaOptimizationConfig>,
    embed_tokens: Arc<GpuFloatBuffer>,
    layers: Vec<CudaLayerWeights>,
    final_norm: GpuFloatBuffer,
    lm_head: Arc<GpuFloatBuffer>,
    weight_vram_bytes: usize,
    scratch: RefCell<Option<GpuScratch>>,
    eager_meta: RefCell<Option<PersistentRaggedMeta>>,
    decode_graphs: RefCell<HashMap<DecodeGraphKey, DecodeGraphBucket>>,
    graph_stats: RefCell<CudaGraphStats>,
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
            opt_config: RefCell::new(CudaOptimizationConfig::default()),
            embed_tokens,
            layers,
            final_norm,
            lm_head,
            weight_vram_bytes,
            scratch: RefCell::new(None),
            eager_meta: RefCell::new(None),
            decode_graphs: RefCell::new(HashMap::new()),
            graph_stats: RefCell::new(CudaGraphStats::default()),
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

    /// Returns a copy of the active [`CudaOptimizationConfig`].
    pub fn optimization_config(&self) -> CudaOptimizationConfig {
        self.opt_config.borrow().clone()
    }

    /// Updates runtime optimization toggles (for controlled A/B benchmarking and testing).
    pub fn set_optimization_config(&self, cfg: CudaOptimizationConfig) {
        *self.opt_config.borrow_mut() = cfg;
    }

    /// Returns a live snapshot of CUDA Graph capture/replay/fallback counters.
    pub fn graph_stats(&self) -> CudaGraphStats {
        let mut st = *self.graph_stats.borrow();
        st.active_cached_graphs = self.decode_graphs.borrow().len();
        st
    }

    /// Resets CUDA Graph counters and releases any cached decode graphs safely.
    pub fn clear_decode_graphs(&self) -> Result<()> {
        self.stream.synchronize()?;
        let evicted = self.decode_graphs.borrow().len() as u64;
        self.decode_graphs.borrow_mut().clear();
        let mut st = self.graph_stats.borrow_mut();
        st.cache_evictions += evicted;
        st.active_cached_graphs = 0;
        Ok(())
    }

    /// Borrows the engine's `cuBLAS` handle (for external microbenchmarks / autotuning).
    pub fn cublas_handle(&self) -> &CuBlasHandle {
        &self.cublas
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

    /// Runs a single-sequence paged forward pass over `token_ids` starting at `start_pos`
    /// using P07 fused kernels and returns **all** token logits `[token_ids.len() * vocab_size]`
    /// (used for paged speculative target verification in Phase P08-T03).
    pub fn forward_paged_all_logits(
        &self,
        token_ids: &[u32],
        start_pos: usize,
        block_table: &BlockTable,
        pool: &mut GpuPagedKvPool,
    ) -> Result<Vec<f32>> {
        let _nvtx = NvtxRange::new(c"ferrum::forward_paged_all_logits");
        if token_ids.is_empty() {
            return Err(FerrumError::invalid_input(
                "forward_paged_all_logits requires at least one token",
            ));
        }
        if pool.dtype() != self.compute_dtype {
            return Err(FerrumError::DTypeMismatch {
                expected: self.compute_dtype,
                actual: pool.dtype(),
            });
        }
        let seq_len = token_ids.len();
        let vocab_size = self.config.vocab_size;
        let end_pos = start_pos
            .checked_add(seq_len)
            .ok_or(FerrumError::Overflow {
                context: "forward_paged_all_logits end_pos",
            })?;
        if end_pos > block_table.num_tokens() {
            return Err(FerrumError::OutOfBounds {
                message: format!(
                    "forward_paged_all_logits range {start_pos}..{end_pos} exceeds BlockTable {}",
                    block_table.num_tokens()
                ),
            });
        }
        for &tok in token_ids {
            if (tok as usize) >= vocab_size {
                return Err(FerrumError::OutOfBounds {
                    message: format!("token ID {tok} >= vocab_size {vocab_size}"),
                });
            }
        }

        let bids = block_table.physical_block_ids();
        let flat_positions: Vec<u32> = (start_pos..end_pos).map(|p| p as u32).collect();
        let token_seq_ids = vec![0u32; seq_len];
        let bt_offsets = [0u32];
        let bt_lens = [bids.len() as u32];
        let logit_indices: Vec<u32> = (0..seq_len as u32).collect();

        let opt = self.opt_config.borrow().clone();
        let use_fused = opt.enable_kernel_fusion && self.config.head_dim() <= 256;
        let sm_count = self.ctx.sm_count() as usize;
        let splitk_num = if use_fused
            && opt.enable_splitk_attention
            && opt.splitk_partitions > 1
            && seq_len * self.config.num_attention_heads < sm_count
        {
            opt.splitk_partitions
        } else {
            1
        };

        let mut scratch_guard = self.scratch.borrow_mut();
        let need_alloc = scratch_guard.as_ref().is_none_or(|s| {
            s.seq_len != seq_len || s.logit_rows != seq_len || s.max_splits < splitk_num
        });
        if need_alloc {
            self.stream.synchronize()?;
            *scratch_guard = Some(GpuScratch::allocate(
                &self.ctx,
                &self.config,
                self.compute_dtype,
                seq_len,
                seq_len,
                splitk_num.max(opt.splitk_partitions.max(1)),
                &self.stream,
            )?);
        }
        let s = scratch_guard.as_mut().expect("scratch allocated");

        let mut meta_guard = self.eager_meta.borrow_mut();
        let bt_needed = bids.len().max(1);
        let need_meta = meta_guard.as_ref().is_none_or(|m| {
            m.tokens_len != seq_len
                || m.seqs_len != 1
                || m.bt_len < bt_needed
                || m.logits_len != seq_len
        });
        if need_meta {
            self.stream.synchronize()?;
            *meta_guard = Some(PersistentRaggedMeta::allocate(
                &self.ctx,
                seq_len,
                1,
                bt_needed.next_power_of_two().max(64),
                seq_len,
                &self.stream,
            )?);
        }
        let pm = meta_guard.as_mut().expect("eager meta allocated");
        pm.token_ids
            .upload_exact_or_pad(token_ids, 0, &self.stream)?;
        pm.positions
            .upload_exact_or_pad(&flat_positions, 0, &self.stream)?;
        pm.token_seq_ids
            .upload_exact_or_pad(&token_seq_ids, u32::MAX, &self.stream)?;
        pm.bt_offsets
            .upload_exact_or_pad(&bt_offsets, 0, &self.stream)?;
        pm.bt_lens.upload_exact_or_pad(&bt_lens, 0, &self.stream)?;
        pm.flat_block_tables.upload_prefix(&bids, &self.stream)?;
        pm.logit_row_indices
            .upload_exact_or_pad(&logit_indices, 0, &self.stream)?;

        self.enqueue_paged_batch_kernels(
            &pm.token_ids.dev,
            &pm.positions.dev,
            pm.as_ragged_meta(),
            Some(&pm.logit_row_indices.dev),
            s,
            pool,
            seq_len,
            seq_len,
            use_fused,
            splitk_num,
            &self.stream,
        )?;
        s.logits.copy_to_host_f32(&self.stream)
    }

    /// Executes a packed ragged batch of variable-length chunked prefills and decode tokens
    /// on GPU in ONE batched pass (sharing all `cuBLAS GemmEx` weight reads across sequences!).
    pub fn forward_paged_batch(
        &self,
        entries: &[PagedBatchEntry<'_>],
        pool: &mut GpuPagedKvPool,
    ) -> Result<Vec<Option<Vec<f32>>>> {
        let _nvtx_pass = NvtxRange::new(c"ferrum::forward_paged_batch");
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

        let opt = self.opt_config.borrow().clone();
        let use_fused = opt.enable_kernel_fusion && self.config.head_dim() <= 256;
        let sm_count = self.ctx.sm_count() as usize;
        let h_q_cfg = self.config.num_attention_heads;

        // Fast path: CUDA Graph replay for pure-decode batches fitting a configured shape bucket.
        let is_pure_decode = entries
            .iter()
            .all(|e| e.token_ids.len() == 1 && e.compute_logits);
        let selected_bucket = if opt.enable_cuda_graphs
            && is_pure_decode
            && flat_block_tables.len() <= GRAPH_MAX_BT_ENTRIES
        {
            opt.decode_graph_buckets
                .iter()
                .copied()
                .filter(|&b| b >= entries.len())
                .min()
        } else {
            None
        };

        if let Some(bucket_size) = selected_bucket {
            let splitk_num = if use_fused
                && opt.enable_splitk_attention
                && opt.splitk_partitions > 1
                && bucket_size * h_q_cfg < sm_count
            {
                opt.splitk_partitions
            } else {
                1
            };
            let key = DecodeGraphKey {
                bucket_size,
                pool_id: pool.pool_id(),
                num_pool_blocks,
                block_size,
                splitk_num,
                use_fused,
            };

            let mut graphs = self.decode_graphs.borrow_mut();
            if !graphs.contains_key(&key) {
                if graphs.len() >= MAX_CACHED_DECODE_GRAPHS {
                    self.stream.synchronize()?;
                    let before = graphs.len();
                    graphs.retain(|k, _| k.pool_id == pool.pool_id());
                    if graphs.len() >= MAX_CACHED_DECODE_GRAPHS {
                        graphs.clear();
                    }
                    let evicted = (before - graphs.len()) as u64;
                    self.graph_stats.borrow_mut().cache_evictions += evicted;
                }

                let _nvtx_cap = NvtxRange::new(c"ferrum::cuda_graph_capture");
                let mut bucket_scratch = GpuScratch::allocate(
                    &self.ctx,
                    &self.config,
                    self.compute_dtype,
                    bucket_size,
                    bucket_size,
                    splitk_num,
                    &self.stream,
                )?;
                let mut bucket_meta = PersistentRaggedMeta::allocate(
                    &self.ctx,
                    bucket_size,
                    bucket_size,
                    GRAPH_MAX_BT_ENTRIES,
                    bucket_size,
                    &self.stream,
                )?;

                // Initialize metadata with `token_seq_ids = [u32::MAX; B]` so warmup & capture
                // initialize cuBLAS handles cleanly while touching ZERO KV pool slots!
                let pad_zeros = vec![0u32; bucket_size];
                let pad_masked = vec![u32::MAX; bucket_size];
                let logit_idx_all: Vec<u32> = (0..bucket_size as u32).collect();
                bucket_meta
                    .token_ids
                    .upload_exact_or_pad(&pad_zeros, 0, &self.stream)?;
                bucket_meta
                    .positions
                    .upload_exact_or_pad(&pad_zeros, 0, &self.stream)?;
                bucket_meta.token_seq_ids.upload_exact_or_pad(
                    &pad_masked,
                    u32::MAX,
                    &self.stream,
                )?;
                bucket_meta
                    .bt_offsets
                    .upload_exact_or_pad(&pad_zeros, 0, &self.stream)?;
                bucket_meta
                    .bt_lens
                    .upload_exact_or_pad(&pad_zeros, 0, &self.stream)?;
                bucket_meta.logit_row_indices.upload_exact_or_pad(
                    &logit_idx_all,
                    0,
                    &self.stream,
                )?;
                self.stream.synchronize()?;

                // 1 dry warmup pass initializes cuBLAS internal workspaces before capture.
                self.enqueue_paged_batch_kernels(
                    &bucket_meta.token_ids.dev,
                    &bucket_meta.positions.dev,
                    bucket_meta.as_ragged_meta(),
                    Some(&bucket_meta.logit_row_indices.dev),
                    &mut bucket_scratch,
                    pool,
                    bucket_size,
                    bucket_size,
                    use_fused,
                    splitk_num,
                    &self.stream,
                )?;
                self.stream.synchronize()?;

                // Capture entire decode DAG into a `CudaGraph`.
                let graph = self.stream.capture_graph(|cap_stream| {
                    self.enqueue_paged_batch_kernels(
                        &bucket_meta.token_ids.dev,
                        &bucket_meta.positions.dev,
                        bucket_meta.as_ragged_meta(),
                        Some(&bucket_meta.logit_row_indices.dev),
                        &mut bucket_scratch,
                        pool,
                        bucket_size,
                        bucket_size,
                        use_fused,
                        splitk_num,
                        cap_stream,
                    )
                })?;

                let mut bindings = bucket_scratch.buffer_bindings();
                bindings.extend(bucket_meta.buffer_bindings());
                bindings.extend(pool.buffer_bindings());
                let exec = graph.instantiate_with_bindings(bindings)?;

                {
                    let mut st = self.graph_stats.borrow_mut();
                    st.captures += 1;
                    st.last_captured_nodes = exec.node_count();
                }

                graphs.insert(
                    key,
                    DecodeGraphBucket {
                        scratch: bucket_scratch,
                        meta: bucket_meta,
                        exec,
                    },
                );
            }

            let bucket = graphs.get_mut(&key).expect("bucket just inserted");

            // Upload active step metadata asynchronously via pinned host staging
            // (unused slots `entries.len()..bucket_size` get `token_seq_ids = u32::MAX`).
            {
                let _nvtx_meta = NvtxRange::new(c"ferrum::graph_meta_h2d");
                bucket
                    .meta
                    .token_ids
                    .upload_exact_or_pad(&flat_tokens, 0, &self.stream)?;
                bucket
                    .meta
                    .positions
                    .upload_exact_or_pad(&flat_positions, 0, &self.stream)?;
                bucket.meta.token_seq_ids.upload_exact_or_pad(
                    &token_seq_ids,
                    u32::MAX,
                    &self.stream,
                )?;
                bucket
                    .meta
                    .bt_offsets
                    .upload_exact_or_pad(&bt_offsets, 0, &self.stream)?;
                bucket
                    .meta
                    .bt_lens
                    .upload_exact_or_pad(&bt_lens, 0, &self.stream)?;
                bucket
                    .meta
                    .flat_block_tables
                    .upload_prefix(&flat_block_tables, &self.stream)?;
            }

            // Verify every live buffer pointer/length and replay entire DAG in 1 `cuGraphLaunch`!
            let mut live_bindings = bucket.scratch.buffer_bindings();
            live_bindings.extend(bucket.meta.buffer_bindings());
            live_bindings.extend(pool.buffer_bindings());
            {
                let _nvtx_launch = NvtxRange::new(c"ferrum::cuda_graph_launch");
                bucket.exec.launch_verified(&self.stream, &live_bindings)?;
            }
            self.graph_stats.borrow_mut().replays += 1;

            // Download ONLY active sequences' logits (`entries.len() * vocab_size`), syncing stream.
            let active_logit_elems = entries.len() * vocab_size;
            let all_logits = {
                let _nvtx_d2h = NvtxRange::new(c"ferrum::logits_d2h");
                bucket
                    .scratch
                    .logits
                    .copy_prefix_to_host_f32(active_logit_elems, &self.stream)?
            };
            let mut results: Vec<Option<Vec<f32>>> = vec![None; entries.len()];
            for (slot_idx, slot) in results.iter_mut().enumerate() {
                let start = slot_idx * vocab_size;
                *slot = Some(all_logits[start..start + vocab_size].to_vec());
            }
            return Ok(results);
        }

        // Eager fallback path (prefill chunks, mixed batches, oversized batches, or graphs disabled).
        self.graph_stats.borrow_mut().eager_fallbacks += 1;
        let splitk_num = if use_fused
            && opt.enable_splitk_attention
            && opt.splitk_partitions > 1
            && total_tokens * h_q_cfg < sm_count
        {
            opt.splitk_partitions
        } else {
            1
        };

        let mut scratch_guard = self.scratch.borrow_mut();
        let need_alloc = scratch_guard.as_ref().is_none_or(|s| {
            s.seq_len != total_tokens
                || s.logit_rows != scratch_logit_rows
                || s.max_splits < splitk_num
        });
        if need_alloc {
            self.stream.synchronize()?;
            *scratch_guard = Some(GpuScratch::allocate(
                &self.ctx,
                &self.config,
                self.compute_dtype,
                total_tokens,
                scratch_logit_rows,
                splitk_num.max(opt.splitk_partitions.max(1)),
                &self.stream,
            )?);
        }
        let s = scratch_guard.as_mut().expect("scratch initialized above");

        if opt.enable_persistent_metadata {
            let mut meta_guard = self.eager_meta.borrow_mut();
            let bt_needed = flat_block_tables.len().max(1);
            let need_meta_alloc = meta_guard.as_ref().is_none_or(|m| {
                m.tokens_len != total_tokens
                    || m.seqs_len != entries.len()
                    || m.bt_len < bt_needed
                    || m.logits_len != scratch_logit_rows
            });
            if need_meta_alloc {
                self.stream.synchronize()?;
                *meta_guard = Some(PersistentRaggedMeta::allocate(
                    &self.ctx,
                    total_tokens,
                    entries.len(),
                    bt_needed.next_power_of_two().max(64),
                    scratch_logit_rows,
                    &self.stream,
                )?);
            }
            let pm = meta_guard.as_mut().expect("eager meta initialized");
            {
                let _nvtx_meta = NvtxRange::new(c"ferrum::metadata_upload");
                pm.token_ids
                    .upload_exact_or_pad(&flat_tokens, 0, &self.stream)?;
                pm.positions
                    .upload_exact_or_pad(&flat_positions, 0, &self.stream)?;
                pm.token_seq_ids
                    .upload_exact_or_pad(&token_seq_ids, u32::MAX, &self.stream)?;
                pm.bt_offsets
                    .upload_exact_or_pad(&bt_offsets, 0, &self.stream)?;
                pm.bt_lens.upload_exact_or_pad(&bt_lens, 0, &self.stream)?;
                pm.flat_block_tables
                    .upload_prefix(&flat_block_tables, &self.stream)?;
                if num_logits > 0 {
                    pm.logit_row_indices.upload_exact_or_pad(
                        &logit_row_indices,
                        0,
                        &self.stream,
                    )?;
                }
            }

            let logit_idx_opt = if num_logits > 0 {
                Some(&pm.logit_row_indices.dev)
            } else {
                None
            };
            self.enqueue_paged_batch_kernels(
                &pm.token_ids.dev,
                &pm.positions.dev,
                pm.as_ragged_meta(),
                logit_idx_opt,
                s,
                pool,
                total_tokens,
                num_logits,
                use_fused,
                splitk_num,
                &self.stream,
            )?;
        } else {
            let (
                token_ids_gpu,
                positions_gpu,
                token_seq_ids_gpu,
                flat_bt_gpu,
                bt_offsets_gpu,
                bt_lens_gpu,
                logit_indices_gpu,
            ) = {
                let _nvtx_meta = NvtxRange::new(c"ferrum::metadata_upload");
                let token_ids_gpu = DeviceBuffer::from_host_slice(
                    Arc::clone(&self.ctx),
                    &flat_tokens,
                    &self.stream,
                )?;
                let positions_gpu = DeviceBuffer::from_host_slice(
                    Arc::clone(&self.ctx),
                    &flat_positions,
                    &self.stream,
                )?;
                let token_seq_ids_gpu = DeviceBuffer::from_host_slice(
                    Arc::clone(&self.ctx),
                    &token_seq_ids,
                    &self.stream,
                )?;
                let flat_bt_gpu = DeviceBuffer::from_host_slice(
                    Arc::clone(&self.ctx),
                    &flat_block_tables,
                    &self.stream,
                )?;
                let bt_offsets_gpu = DeviceBuffer::from_host_slice(
                    Arc::clone(&self.ctx),
                    &bt_offsets,
                    &self.stream,
                )?;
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
                (
                    token_ids_gpu,
                    positions_gpu,
                    token_seq_ids_gpu,
                    flat_bt_gpu,
                    bt_offsets_gpu,
                    bt_lens_gpu,
                    logit_indices_gpu,
                )
            };

            let meta = RaggedPagedKvMeta {
                token_seq_ids: &token_seq_ids_gpu,
                token_positions: &positions_gpu,
                flat_block_tables: &flat_bt_gpu,
                bt_offsets: &bt_offsets_gpu,
                bt_lens: &bt_lens_gpu,
            };

            self.enqueue_paged_batch_kernels(
                &token_ids_gpu,
                &positions_gpu,
                meta,
                logit_indices_gpu.as_ref(),
                s,
                pool,
                total_tokens,
                num_logits,
                use_fused,
                splitk_num,
                &self.stream,
            )?;
            // Note: temporary GPU buffers drop AFTER logits D2H / stream.synchronize() below.
            let mut results: Vec<Option<Vec<f32>>> = vec![None; entries.len()];
            if num_logits > 0 {
                let all_logits = {
                    let _nvtx_d2h = NvtxRange::new(c"ferrum::logits_d2h");
                    s.logits.copy_to_host_f32(&self.stream)?
                };
                for (slot_idx, &entry_idx) in logit_entry_positions.iter().enumerate() {
                    let start = slot_idx * vocab_size;
                    results[entry_idx] = Some(all_logits[start..start + vocab_size].to_vec());
                }
            } else {
                self.stream.synchronize()?;
            }
            return Ok(results);
        }

        let mut results: Vec<Option<Vec<f32>>> = vec![None; entries.len()];
        if num_logits > 0 {
            let all_logits = {
                let _nvtx_d2h = NvtxRange::new(c"ferrum::logits_d2h");
                s.logits.copy_to_host_f32(&self.stream)?
            };
            for (slot_idx, &entry_idx) in logit_entry_positions.iter().enumerate() {
                let start = slot_idx * vocab_size;
                results[entry_idx] = Some(all_logits[start..start + vocab_size].to_vec());
            }
        } else {
            self.stream.synchronize()?;
        }

        Ok(results)
    }

    /// Enqueues the entire ragged batched Transformer forward pass onto `stream`
    /// (shared identically between eager execution and CUDA Graph stream capture).
    #[allow(clippy::too_many_arguments)]
    fn enqueue_paged_batch_kernels(
        &self,
        token_ids_gpu: &DeviceBuffer<u32>,
        positions_gpu: &DeviceBuffer<u32>,
        meta: RaggedPagedKvMeta<'_>,
        logit_indices_gpu: Option<&DeviceBuffer<u32>>,
        s: &mut GpuScratch,
        pool: &mut GpuPagedKvPool,
        total_tokens: usize,
        num_logits: usize,
        use_fused: bool,
        splitk_num: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let vocab_size = self.config.vocab_size;
        let block_size = pool.block_size();
        let num_pool_blocks = pool.num_blocks();
        let hidden = self.config.hidden_size;
        let inter = self.config.intermediate_size;
        let h_q = self.config.num_attention_heads;
        let h_kv = self.config.num_key_value_heads;
        let head_dim = self.config.head_dim();
        let q_dim = self.config.q_dim();
        let kv_dim = self.config.kv_dim();

        // 1. Packed token embeddings -> [total_tokens, hidden]
        {
            let _nvtx_emb = NvtxRange::new(c"ferrum::embedding");
            self.kernels.embedding(
                &self.embed_tokens,
                token_ids_gpu,
                &mut s.h,
                vocab_size,
                hidden,
                stream,
            )?;
        }

        // 2. Stacked decoder layers: ONE batched GEMM per projection across all N sequences!
        let mut final_norm_already_computed = false;
        {
            let _nvtx_layers = NvtxRange::new(c"ferrum::decoder_layers");
            if use_fused {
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
                    self.cublas.linear_nt(
                        &s.norm,
                        &layer.q_proj_weight,
                        &mut s.q_shd,
                        total_tokens,
                        hidden,
                        q_dim,
                        stream,
                    )?;
                    self.cublas.linear_nt(
                        &s.norm,
                        &layer.k_proj_weight,
                        &mut s.k_shd,
                        total_tokens,
                        hidden,
                        kv_dim,
                        stream,
                    )?;
                    self.cublas.linear_nt(
                        &s.norm,
                        &layer.v_proj_weight,
                        &mut s.v_shd,
                        total_tokens,
                        hidden,
                        kv_dim,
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
                                &mut s.splitk_partial_m,
                                &mut s.splitk_partial_l,
                                &mut s.splitk_partial_acc,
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

                    self.cublas.linear_nt(
                        &s.attn_shd,
                        &layer.o_proj_weight,
                        &mut s.o_out,
                        total_tokens,
                        q_dim,
                        hidden,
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

                    self.cublas.linear_nt(
                        &s.norm,
                        &layer.gate_proj_weight,
                        &mut s.gate,
                        total_tokens,
                        hidden,
                        inter,
                        stream,
                    )?;
                    self.cublas.linear_nt(
                        &s.norm,
                        &layer.up_proj_weight,
                        &mut s.up,
                        total_tokens,
                        hidden,
                        inter,
                        stream,
                    )?;
                    self.kernels
                        .silu_mul(&s.gate, &s.up, &mut s.mlp_mid, stream)?;
                    self.cublas.linear_nt(
                        &s.mlp_mid,
                        &layer.down_proj_weight,
                        &mut s.mlp_out,
                        total_tokens,
                        inter,
                        hidden,
                        stream,
                    )?;

                    let next_norm_w = if layer_idx + 1 < self.layers.len() {
                        &self.layers[layer_idx + 1].input_layernorm
                    } else {
                        &self.final_norm
                    };
                    self.kernels.fused_add_rms_norm(
                        &mut s.h,
                        &s.mlp_out,
                        next_norm_w,
                        &mut s.norm,
                        total_tokens,
                        hidden,
                        self.config.rms_norm_eps,
                        stream,
                    )?;
                }
                final_norm_already_computed = true;
            } else {
                for (layer_idx, layer) in self.layers.iter().enumerate() {
                    self.kernels.rms_norm(
                        &s.h,
                        &layer.input_layernorm,
                        &mut s.norm,
                        total_tokens,
                        hidden,
                        self.config.rms_norm_eps,
                        stream,
                    )?;

                    self.cublas.linear_nt(
                        &s.norm,
                        &layer.q_proj_weight,
                        &mut s.q_shd,
                        total_tokens,
                        hidden,
                        q_dim,
                        stream,
                    )?;
                    self.kernels.add_bias_inplace(
                        &mut s.q_shd,
                        &layer.q_proj_bias,
                        total_tokens,
                        q_dim,
                        stream,
                    )?;

                    self.cublas.linear_nt(
                        &s.norm,
                        &layer.k_proj_weight,
                        &mut s.k_shd,
                        total_tokens,
                        hidden,
                        kv_dim,
                        stream,
                    )?;
                    self.kernels.add_bias_inplace(
                        &mut s.k_shd,
                        &layer.k_proj_bias,
                        total_tokens,
                        kv_dim,
                        stream,
                    )?;

                    self.cublas.linear_nt(
                        &s.norm,
                        &layer.v_proj_weight,
                        &mut s.v_shd,
                        total_tokens,
                        hidden,
                        kv_dim,
                        stream,
                    )?;
                    self.kernels.add_bias_inplace(
                        &mut s.v_shd,
                        &layer.v_proj_bias,
                        total_tokens,
                        kv_dim,
                        stream,
                    )?;

                    self.kernels.transpose_shd_to_hsd(
                        &s.q_shd,
                        &mut s.q_hsd,
                        total_tokens,
                        h_q,
                        head_dim,
                        stream,
                    )?;
                    self.kernels.transpose_shd_to_hsd(
                        &s.k_shd,
                        &mut s.k_hsd,
                        total_tokens,
                        h_kv,
                        head_dim,
                        stream,
                    )?;
                    self.kernels.transpose_shd_to_hsd(
                        &s.v_shd,
                        &mut s.v_hsd,
                        total_tokens,
                        h_kv,
                        head_dim,
                        stream,
                    )?;

                    self.kernels.rope(
                        &s.q_hsd,
                        positions_gpu,
                        &mut s.q_rot,
                        [1, h_q, total_tokens, head_dim],
                        self.config.rope_theta,
                        stream,
                    )?;
                    self.kernels.rope(
                        &s.k_hsd,
                        positions_gpu,
                        &mut s.k_rot,
                        [1, h_kv, total_tokens, head_dim],
                        self.config.rope_theta,
                        stream,
                    )?;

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
                            stream,
                        )?;
                    }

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
                            stream,
                        )?;
                    }

                    self.cublas.linear_nt(
                        &s.attn_shd,
                        &layer.o_proj_weight,
                        &mut s.o_out,
                        total_tokens,
                        q_dim,
                        hidden,
                        stream,
                    )?;
                    self.kernels.add_inplace(&mut s.h, &s.o_out, stream)?;

                    self.kernels.rms_norm(
                        &s.h,
                        &layer.post_attention_layernorm,
                        &mut s.norm,
                        total_tokens,
                        hidden,
                        self.config.rms_norm_eps,
                        stream,
                    )?;
                    self.cublas.linear_nt(
                        &s.norm,
                        &layer.gate_proj_weight,
                        &mut s.gate,
                        total_tokens,
                        hidden,
                        inter,
                        stream,
                    )?;
                    self.cublas.linear_nt(
                        &s.norm,
                        &layer.up_proj_weight,
                        &mut s.up,
                        total_tokens,
                        hidden,
                        inter,
                        stream,
                    )?;
                    self.kernels
                        .silu_mul(&s.gate, &s.up, &mut s.mlp_mid, stream)?;
                    self.cublas.linear_nt(
                        &s.mlp_mid,
                        &layer.down_proj_weight,
                        &mut s.mlp_out,
                        total_tokens,
                        inter,
                        hidden,
                        stream,
                    )?;
                    self.kernels.add_inplace(&mut s.h, &s.mlp_out, stream)?;
                }
            }
        }

        // 3. Selective LM head (skipped when `logit_indices_gpu` is `None`).
        if let Some(idx_gpu) = logit_indices_gpu {
            let _nvtx_lm = NvtxRange::new(c"ferrum::lm_head");
            if !final_norm_already_computed {
                self.kernels.rms_norm(
                    &s.h,
                    &self.final_norm,
                    &mut s.norm,
                    total_tokens,
                    hidden,
                    self.config.rms_norm_eps,
                    stream,
                )?;
            }
            self.kernels.gather_rows(
                &s.norm,
                idx_gpu,
                &mut s.last_hidden,
                total_tokens,
                hidden,
                stream,
            )?;
            self.cublas.linear_nt(
                &s.last_hidden,
                &self.lm_head,
                &mut s.logits,
                num_logits,
                hidden,
                vocab_size,
                stream,
            )?;
        }

        Ok(())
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

    /// Runs GPU forward pass over `token_ids`, populating `cache` and returning **all**
    /// token logits flattened as `[token_ids.len() * vocab_size]` (for perplexity & speculative verification).
    pub fn forward_all_logits(
        &self,
        token_ids: &[u32],
        cache: &mut GpuKvCache,
    ) -> Result<Vec<f32>> {
        let (_, all_logits) = self.forward_internal_ex(token_ids, cache, false, true)?;
        Ok(all_logits)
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
        let (trace, _) = self.forward_internal_ex(token_ids, cache, capture_trace, false)?;
        Ok(trace)
    }

    fn forward_internal_ex(
        &self,
        token_ids: &[u32],
        cache: &mut GpuKvCache,
        capture_trace: bool,
        return_all_logits: bool,
    ) -> Result<(ForwardTrace, Vec<f32>)> {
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

        let target_logit_rows = if return_all_logits { seq_len } else { 1 };
        let mut scratch_guard = self.scratch.borrow_mut();
        let need_alloc = scratch_guard
            .as_ref()
            .is_none_or(|s| s.seq_len != seq_len || s.logit_rows != target_logit_rows);
        if need_alloc {
            // Synchronize before dropping old scratch buffers in case any async work used them.
            self.stream.synchronize()?;
            *scratch_guard = Some(GpuScratch::allocate(
                &self.ctx,
                &self.config,
                self.compute_dtype,
                seq_len,
                target_logit_rows,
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

        // 4. LM head projection on either all tokens (`return_all_logits`) or final token only.
        let (last_token_logits, all_logits) = if return_all_logits {
            self.cublas.linear_nt(
                &s.norm,
                &self.lm_head,
                &mut s.logits,
                seq_len,
                hidden,
                vocab_size,
                &self.stream,
            )?;
            let all = s.logits.copy_to_host_f32(&self.stream)?;
            let last = all[(seq_len - 1) * vocab_size..seq_len * vocab_size].to_vec();
            (last, all)
        } else {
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
            let last = s.logits.copy_to_host_f32(&self.stream)?;
            (last, Vec::new())
        };
        cache.advance_seq_len(seq_len)?;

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
