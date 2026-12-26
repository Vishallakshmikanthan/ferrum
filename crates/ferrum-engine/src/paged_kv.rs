//! Physical paged KV storage pools for CPU FP32 and CUDA (`F32`/`F16`/`Bf16`),
//! plus zero-`unsafe` CUDA event fences bridging `ferrum-cuda` to `ferrum-kv`.
//!
//! Physical layout per layer:
//!   `k_pool[layer], v_pool[layer]`: `[num_blocks, num_kv_heads, block_size, head_dim]`
//!   where `head_dim` is the innermost contiguous stride (`1`).

use ferrum_core::{DType, FerrumError, Result};
use ferrum_kv::{BlockTable, CowCopyAction, KvCacheGeometry};
use ferrum_model::Qwen2Config;

#[cfg(feature = "cuda")]
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(feature = "cuda")]
use std::sync::{Arc, Mutex};

#[cfg(feature = "cuda")]
static NEXT_GPU_KV_POOL_ID: AtomicU64 = AtomicU64::new(1);

#[cfg(feature = "cuda")]
use ferrum_cuda::{CudaContext, CudaEvent, CudaKernels, CudaStream, GpuFloatBuffer};
#[cfg(feature = "cuda")]
use ferrum_kv::{CompletionFence, SharedFence};

/// Physical FP32 CPU paged KV pool storing `[num_blocks, H_kv, block_size, head_dim]` per layer.
#[derive(Debug, Clone)]
pub struct CpuPagedKvPool {
    geom: KvCacheGeometry,
    num_blocks: usize,
    memory_bytes: usize,
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
}

impl CpuPagedKvPool {
    /// Allocates a zero-initialized FP32 physical paged KV pool for `config`.
    pub fn new(config: &Qwen2Config, num_blocks: usize, block_size: usize) -> Result<Self> {
        config.validate()?;
        if num_blocks == 0 {
            return Err(FerrumError::InvalidShape {
                message: "CpuPagedKvPool num_blocks must be > 0".to_string(),
            });
        }
        let geom = KvCacheGeometry::new(
            config.num_hidden_layers,
            config.num_key_value_heads,
            config.head_dim(),
            DType::F32,
            block_size,
        )?;
        let memory_bytes = geom.bytes_for_blocks(num_blocks)?;
        let per_layer_elems = geom
            .elems_per_layer_block_single_kv()?
            .checked_mul(num_blocks)
            .ok_or(FerrumError::Overflow {
                context: "CpuPagedKvPool per-layer element count",
            })?;

        let mut keys = Vec::with_capacity(geom.num_layers);
        let mut values = Vec::with_capacity(geom.num_layers);
        for _ in 0..geom.num_layers {
            keys.push(vec![0.0_f32; per_layer_elems]);
            values.push(vec![0.0_f32; per_layer_elems]);
        }

        Ok(Self {
            geom,
            num_blocks,
            memory_bytes,
            keys,
            values,
        })
    }

    /// Returns validated KV geometry.
    pub fn geometry(&self) -> KvCacheGeometry {
        self.geom
    }

    /// Returns total physical block count in this pool.
    pub fn num_blocks(&self) -> usize {
        self.num_blocks
    }

    /// Returns fixed token slots per block.
    pub fn block_size(&self) -> usize {
        self.geom.block_size
    }

    /// Returns total allocated bytes across all layers (`K + V`).
    pub fn memory_bytes(&self) -> usize {
        self.memory_bytes
    }

    /// Executes a Copy-on-Write block copy (`src_block -> dst_block` for `0..valid_tokens`)
    /// across all Transformer layers.
    pub fn apply_cow_copy(&mut self, cow: CowCopyAction) -> Result<()> {
        let src = cow.src_block.as_usize();
        let dst = cow.dst_block.as_usize();
        if src >= self.num_blocks || dst >= self.num_blocks {
            return Err(FerrumError::OutOfBounds {
                message: format!(
                    "CPU CoW copy blocks src={src}, dst={dst} out of range for num_blocks={}",
                    self.num_blocks
                ),
            });
        }
        if src == dst {
            return Err(FerrumError::invalid_input(format!(
                "CPU CoW copy requires distinct src and dst blocks, both were {src}"
            )));
        }
        if cow.valid_tokens > self.geom.block_size {
            return Err(FerrumError::OutOfBounds {
                message: format!(
                    "CPU CoW valid_tokens ({}) exceeds block_size ({})",
                    cow.valid_tokens, self.geom.block_size
                ),
            });
        }
        if cow.valid_tokens == 0 {
            return Ok(());
        }

        let h_kv = self.geom.num_kv_heads;
        let bs = self.geom.block_size;
        let d = self.geom.head_dim;
        let copy_elems = cow.valid_tokens * d;

        for layer in 0..self.geom.num_layers {
            for h in 0..h_kv {
                let src_off = ((src * h_kv + h) * bs) * d;
                let dst_off = ((dst * h_kv + h) * bs) * d;
                self.keys[layer].copy_within(src_off..src_off + copy_elems, dst_off);
                self.values[layer].copy_within(src_off..src_off + copy_elems, dst_off);
            }
        }
        Ok(())
    }

    /// Scatters `k_new` and `v_new` (`[H_kv, seq_len, head_dim]`) into physical blocks
    /// mapped by `block_table` starting at `start_pos`.
    pub fn write_layer(
        &mut self,
        layer: usize,
        block_table: &BlockTable,
        k_new: &[f32],
        v_new: &[f32],
        start_pos: usize,
        seq_len: usize,
    ) -> Result<()> {
        if layer >= self.geom.num_layers {
            return Err(FerrumError::OutOfBounds {
                message: format!(
                    "paged KV layer {layer} out of bounds ({})",
                    self.geom.num_layers
                ),
            });
        }
        if block_table.block_size() != self.geom.block_size {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "BlockTable block_size ({}) != pool block_size ({})",
                    block_table.block_size(),
                    self.geom.block_size
                ),
            });
        }
        let end_pos = start_pos
            .checked_add(seq_len)
            .ok_or(FerrumError::Overflow {
                context: "CPU paged KV write end_pos",
            })?;
        if end_pos > block_table.num_tokens() {
            return Err(FerrumError::OutOfBounds {
                message: format!(
                    "CPU paged KV write {start_pos}..{end_pos} exceeds BlockTable num_tokens {}",
                    block_table.num_tokens()
                ),
            });
        }

        let h_kv = self.geom.num_kv_heads;
        let bs = self.geom.block_size;
        let d = self.geom.head_dim;
        let expected = h_kv * seq_len * d;
        if k_new.len() != expected || v_new.len() != expected {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "CPU paged KV write slice mismatch: expected {expected}, got k={}, v={}",
                    k_new.len(),
                    v_new.len()
                ),
            });
        }

        let k_pool = &mut self.keys[layer];
        let v_pool = &mut self.values[layer];
        for s in 0..seq_len {
            let (block_id, blk_off) = block_table.slot_for_position(start_pos + s)?;
            let pb = block_id.as_usize();
            if pb >= self.num_blocks {
                return Err(FerrumError::OutOfBounds {
                    message: format!(
                        "BlockTable physical block {pb} out of range for pool num_blocks={}",
                        self.num_blocks
                    ),
                });
            }
            for h in 0..h_kv {
                let src = (h * seq_len + s) * d;
                let dst = ((pb * h_kv + h) * bs + blk_off) * d;
                k_pool[dst..dst + d].copy_from_slice(&k_new[src..src + d]);
                v_pool[dst..dst + d].copy_from_slice(&v_new[src..src + d]);
            }
        }
        Ok(())
    }

    /// Borrows `(k_pool, v_pool)` for `layer`.
    pub fn layer_kv(&self, layer: usize) -> Result<(&[f32], &[f32])> {
        if layer >= self.geom.num_layers {
            return Err(FerrumError::OutOfBounds {
                message: format!(
                    "paged KV layer {layer} out of bounds ({})",
                    self.geom.num_layers
                ),
            });
        }
        Ok((&self.keys[layer], &self.values[layer]))
    }
}

/// Real CUDA event fence implementing `ferrum_kv::CompletionFence` with zero `unsafe` code.
#[cfg(feature = "cuda")]
#[derive(Debug)]
pub struct CudaEventFence {
    event: Mutex<CudaEvent>,
}

#[cfg(feature = "cuda")]
impl CudaEventFence {
    /// Wraps a recorded [`CudaEvent`] into a thread-safe [`CudaEventFence`].
    pub fn new(event: CudaEvent) -> Self {
        Self {
            event: Mutex::new(event),
        }
    }

    /// Wraps a recorded [`CudaEvent`] directly as a [`SharedFence`].
    pub fn into_shared(event: CudaEvent) -> SharedFence {
        Arc::new(Self::new(event))
    }
}

#[cfg(feature = "cuda")]
impl CompletionFence for CudaEventFence {
    fn is_complete(&self) -> Result<bool> {
        let guard = self.event.lock().map_err(|_| FerrumError::Internal {
            message: "CudaEventFence mutex poisoned".to_string(),
        })?;
        guard.is_complete()
    }

    fn wait(&self) -> Result<()> {
        let guard = self.event.lock().map_err(|_| FerrumError::Internal {
            message: "CudaEventFence mutex poisoned".to_string(),
        })?;
        guard.synchronize()
    }
}

/// Physical GPU VRAM paged KV pool storing `[num_blocks, H_kv, block_size, head_dim]`
/// per layer in `F32`, `F16`, or `Bf16`.
#[cfg(feature = "cuda")]
#[derive(Debug)]
pub struct GpuPagedKvPool {
    pool_id: u64,
    ctx: Arc<CudaContext>,
    geom: KvCacheGeometry,
    num_blocks: usize,
    memory_bytes: usize,
    keys: Vec<GpuFloatBuffer>,
    values: Vec<GpuFloatBuffer>,
}

#[cfg(feature = "cuda")]
impl GpuPagedKvPool {
    /// Pre-allocates zero-initialized GPU VRAM physical block pools for every Transformer layer.
    pub fn new(
        ctx: Arc<CudaContext>,
        config: &Qwen2Config,
        dtype: DType,
        num_blocks: usize,
        block_size: usize,
        stream: &CudaStream,
    ) -> Result<Self> {
        config.validate()?;
        if num_blocks == 0 {
            return Err(FerrumError::InvalidShape {
                message: "GpuPagedKvPool num_blocks must be > 0".to_string(),
            });
        }
        let geom = KvCacheGeometry::new(
            config.num_hidden_layers,
            config.num_key_value_heads,
            config.head_dim(),
            dtype,
            block_size,
        )?;
        let memory_bytes = geom.bytes_for_blocks(num_blocks)?;
        let per_layer_elems = geom
            .elems_per_layer_block_single_kv()?
            .checked_mul(num_blocks)
            .ok_or(FerrumError::Overflow {
                context: "GpuPagedKvPool per-layer element count",
            })?;

        let mut keys = Vec::with_capacity(geom.num_layers);
        let mut values = Vec::with_capacity(geom.num_layers);
        for _ in 0..geom.num_layers {
            keys.push(GpuFloatBuffer::alloc_zeros(
                Arc::clone(&ctx),
                dtype,
                per_layer_elems,
                stream,
            )?);
            values.push(GpuFloatBuffer::alloc_zeros(
                Arc::clone(&ctx),
                dtype,
                per_layer_elems,
                stream,
            )?);
        }

        Ok(Self {
            pool_id: NEXT_GPU_KV_POOL_ID.fetch_add(1, Ordering::Relaxed),
            ctx,
            geom,
            num_blocks,
            memory_bytes,
            keys,
            values,
        })
    }

    /// Returns the globally unique monotonic identity of this GPU KV pool allocation
    /// (used to prevent stale CUDA Graph replay if a pool is replaced).
    pub fn pool_id(&self) -> u64 {
        self.pool_id
    }

    /// Returns `(device_ptr, byte_len)` pairs for every layer's K and V pool buffer
    /// (verified before every CUDA Graph launch).
    pub fn buffer_bindings(&self) -> Vec<(u64, usize)> {
        let mut out = Vec::with_capacity(self.keys.len() * 2);
        for (k, v) in self.keys.iter().zip(self.values.iter()) {
            out.push((k.device_ptr(), k.byte_len()));
            out.push((v.device_ptr(), v.byte_len()));
        }
        out
    }

    /// Returns validated KV geometry.
    pub fn geometry(&self) -> KvCacheGeometry {
        self.geom
    }

    /// Returns KV storage dtype (`F32`, `F16`, or `Bf16`).
    pub fn dtype(&self) -> DType {
        self.geom.dtype
    }

    /// Returns total physical block count in VRAM.
    pub fn num_blocks(&self) -> usize {
        self.num_blocks
    }

    /// Returns fixed token slots per block.
    pub fn block_size(&self) -> usize {
        self.geom.block_size
    }

    /// Returns total allocated VRAM bytes across all layers (`K + V`).
    pub fn memory_bytes(&self) -> usize {
        self.memory_bytes
    }

    /// Records a non-timing [`CudaEvent`] on `stream` and wraps it as a [`SharedFence`]
    /// for event-safe asynchronous block reclamation.
    pub fn record_completion_fence(&self, stream: &CudaStream) -> Result<SharedFence> {
        let ev = self.ctx.create_event(false)?;
        ev.record(stream)?;
        Ok(CudaEventFence::into_shared(ev))
    }

    /// Enqueues GPU Copy-on-Write block copies (`src_block -> dst_block` for `0..valid_tokens`)
    /// across every layer on `stream`.
    pub fn apply_cow_copy(
        &mut self,
        kernels: &CudaKernels,
        cow: CowCopyAction,
        stream: &CudaStream,
    ) -> Result<()> {
        for layer in 0..self.geom.num_layers {
            kernels.paged_kv_copy_block(
                &mut self.keys[layer],
                &mut self.values[layer],
                cow.src_block.as_usize(),
                cow.dst_block.as_usize(),
                self.geom.num_kv_heads,
                self.geom.block_size,
                cow.valid_tokens,
                self.geom.head_dim,
                self.num_blocks,
                stream,
            )?;
        }
        Ok(())
    }

    /// Borrows shared `(k_pool, v_pool)` GPU buffers for `layer`.
    pub fn layer_kv(&self, layer: usize) -> Result<(&GpuFloatBuffer, &GpuFloatBuffer)> {
        if layer >= self.geom.num_layers {
            return Err(FerrumError::OutOfBounds {
                message: format!(
                    "GPU paged KV layer {layer} out of bounds ({})",
                    self.geom.num_layers
                ),
            });
        }
        Ok((&self.keys[layer], &self.values[layer]))
    }

    /// Borrows mutable `(k_pool, v_pool)` GPU buffers for `layer`.
    pub fn layer_kv_mut(
        &mut self,
        layer: usize,
    ) -> Result<(&mut GpuFloatBuffer, &mut GpuFloatBuffer)> {
        if layer >= self.geom.num_layers {
            return Err(FerrumError::OutOfBounds {
                message: format!(
                    "GPU paged KV layer {layer} out of bounds ({})",
                    self.geom.num_layers
                ),
            });
        }
        Ok((&mut self.keys[layer], &mut self.values[layer]))
    }
}
