//! Contiguous per-layer Key-Value caches for CPU FP32 and GPU (`F32`/`F16`/`Bf16`) inference.
//!
//! Each layer pre-allocates `[num_kv_heads, max_seq_len, head_dim]` for Keys and
//! Values. Total cache byte size obeys the exact formula:
//! `2 * num_layers * num_kv_heads * max_seq_len * head_dim * dtype.size_bytes()`.

use ferrum_core::{DType, FerrumError, Result};
use ferrum_model::Qwen2Config;

#[cfg(feature = "cuda")]
use std::sync::Arc;

#[cfg(feature = "cuda")]
use ferrum_cuda::{CudaContext, CudaStream, GpuFloatBuffer};

/// Computes exact contiguous KV cache memory footprint in bytes using checked arithmetic.
pub fn checked_kv_cache_bytes(
    config: &Qwen2Config,
    max_seq_len: usize,
    dtype: DType,
) -> Result<usize> {
    let per_layer_elems = checked_layer_kv_elems(config, max_seq_len)?;
    let all_layers_kv_elems = per_layer_elems
        .checked_mul(config.num_hidden_layers)
        .and_then(|v| v.checked_mul(2))
        .ok_or(FerrumError::Overflow {
            context: "KV cache total element count",
        })?;
    dtype.checked_byte_len(all_layers_kv_elems)
}

fn checked_layer_kv_elems(config: &Qwen2Config, max_seq_len: usize) -> Result<usize> {
    if max_seq_len == 0 {
        return Err(FerrumError::InvalidShape {
            message: "KV cache max_seq_len must be > 0".to_string(),
        });
    }
    config
        .num_key_value_heads
        .checked_mul(max_seq_len)
        .and_then(|v| v.checked_mul(config.head_dim()))
        .ok_or(FerrumError::Overflow {
            context: "KV cache per-layer element count",
        })
}

/// Contiguous FP32 CPU Key-Value cache storing `[num_kv_heads, max_seq_len, head_dim]` per layer.
#[derive(Debug, Clone)]
pub struct CpuKvCache {
    num_layers: usize,
    num_kv_heads: usize,
    head_dim: usize,
    max_seq_len: usize,
    seq_len: usize,
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
}

impl CpuKvCache {
    /// Pre-allocates zero-initialized contiguous FP32 K and V buffers for every layer.
    pub fn new(config: &Qwen2Config, max_seq_len: usize) -> Result<Self> {
        config.validate()?;
        let per_layer = checked_layer_kv_elems(config, max_seq_len)?;
        let _ = checked_kv_cache_bytes(config, max_seq_len, DType::F32)?;

        let mut keys = Vec::with_capacity(config.num_hidden_layers);
        let mut values = Vec::with_capacity(config.num_hidden_layers);
        for _ in 0..config.num_hidden_layers {
            keys.push(vec![0.0_f32; per_layer]);
            values.push(vec![0.0_f32; per_layer]);
        }

        Ok(Self {
            num_layers: config.num_hidden_layers,
            num_kv_heads: config.num_key_value_heads,
            head_dim: config.head_dim(),
            max_seq_len,
            seq_len: 0,
            keys,
            values,
        })
    }

    /// Returns the number of tokens currently stored in the cache.
    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    /// Returns the fixed maximum token capacity of this cache.
    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    /// Returns total allocated bytes across all layers (`K + V`).
    pub fn memory_bytes(&self) -> usize {
        self.num_layers * 2 * self.num_kv_heads * self.max_seq_len * self.head_dim * 4
    }

    /// Resets logical sequence length to `0` so the cache can be reused without reallocating.
    pub fn reset(&mut self) {
        self.seq_len = 0;
    }

    /// Rolls logical sequence length back to `target_len` (`<= self.seq_len`) for speculative decoding.
    pub fn truncate(&mut self, target_len: usize) -> Result<()> {
        if target_len > self.seq_len {
            return Err(FerrumError::OutOfBounds {
                message: format!(
                    "CPU KV cache truncate target_len ({target_len}) exceeds current seq_len ({})",
                    self.seq_len
                ),
            });
        }
        self.seq_len = target_len;
        Ok(())
    }

    /// Validates that appending `new_tokens` starting at `self.seq_len` fits inside `max_seq_len`.
    pub fn validate_append(&self, new_tokens: usize) -> Result<usize> {
        let end = self
            .seq_len
            .checked_add(new_tokens)
            .ok_or(FerrumError::Overflow {
                context: "CPU KV cache sequence length",
            })?;
        if end > self.max_seq_len {
            return Err(FerrumError::OutOfBounds {
                message: format!(
                    "CPU KV cache overflow: current seq_len={} + new_tokens={new_tokens} exceeds max_seq_len={}",
                    self.seq_len, self.max_seq_len
                ),
            });
        }
        Ok(self.seq_len)
    }

    /// Writes `k_new` and `v_new` (`[H_kv, new_tokens, head_dim]`) into `layer` at `start_pos`.
    pub fn append_layer(
        &mut self,
        layer: usize,
        k_new: &[f32],
        v_new: &[f32],
        start_pos: usize,
        new_tokens: usize,
    ) -> Result<()> {
        if layer >= self.num_layers {
            return Err(FerrumError::OutOfBounds {
                message: format!("KV cache layer {layer} out of bounds ({})", self.num_layers),
            });
        }
        let end_pos = start_pos
            .checked_add(new_tokens)
            .ok_or(FerrumError::Overflow {
                context: "CPU KV cache append end_pos",
            })?;
        if end_pos > self.max_seq_len {
            return Err(FerrumError::OutOfBounds {
                message: format!(
                    "CPU KV cache append {start_pos}..{end_pos} exceeds max_seq_len {}",
                    self.max_seq_len
                ),
            });
        }
        let expected_len = self.num_kv_heads * new_tokens * self.head_dim;
        if k_new.len() != expected_len || v_new.len() != expected_len {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "KV append slice mismatch: expected {expected_len}, got k={}, v={}",
                    k_new.len(),
                    v_new.len()
                ),
            });
        }

        let k_buf = &mut self.keys[layer];
        let v_buf = &mut self.values[layer];
        for h in 0..self.num_kv_heads {
            for s in 0..new_tokens {
                let src = (h * new_tokens + s) * self.head_dim;
                let dst = (h * self.max_seq_len + (start_pos + s)) * self.head_dim;
                k_buf[dst..dst + self.head_dim].copy_from_slice(&k_new[src..src + self.head_dim]);
                v_buf[dst..dst + self.head_dim].copy_from_slice(&v_new[src..src + self.head_dim]);
            }
        }
        Ok(())
    }

    /// Commits `new_tokens` after all layers finish writing.
    pub fn advance_seq_len(&mut self, new_tokens: usize) -> Result<()> {
        let _ = self.validate_append(new_tokens)?;
        self.seq_len += new_tokens;
        Ok(())
    }

    /// Borrows `(k_cache, v_cache)` for `layer` with layout `[num_kv_heads, max_seq_len, head_dim]`.
    pub fn layer_kv(&self, layer: usize) -> Result<(&[f32], &[f32])> {
        if layer >= self.num_layers {
            return Err(FerrumError::OutOfBounds {
                message: format!("KV cache layer {layer} out of bounds ({})", self.num_layers),
            });
        }
        Ok((&self.keys[layer], &self.values[layer]))
    }
}

/// Contiguous GPU Key-Value cache storing `[num_kv_heads, max_seq_len, head_dim]` per layer in VRAM.
#[cfg(feature = "cuda")]
#[derive(Debug)]
pub struct GpuKvCache {
    num_layers: usize,
    num_kv_heads: usize,
    head_dim: usize,
    max_seq_len: usize,
    seq_len: usize,
    dtype: DType,
    memory_bytes: usize,
    keys: Vec<GpuFloatBuffer>,
    values: Vec<GpuFloatBuffer>,
}

#[cfg(feature = "cuda")]
impl GpuKvCache {
    /// Pre-allocates zero-initialized contiguous GPU K and V VRAM buffers for every layer.
    pub fn new(
        ctx: Arc<CudaContext>,
        config: &Qwen2Config,
        dtype: DType,
        max_seq_len: usize,
        stream: &CudaStream,
    ) -> Result<Self> {
        config.validate()?;
        let per_layer = checked_layer_kv_elems(config, max_seq_len)?;
        let memory_bytes = checked_kv_cache_bytes(config, max_seq_len, dtype)?;

        let mut keys = Vec::with_capacity(config.num_hidden_layers);
        let mut values = Vec::with_capacity(config.num_hidden_layers);
        for _ in 0..config.num_hidden_layers {
            keys.push(GpuFloatBuffer::alloc_zeros(
                Arc::clone(&ctx),
                dtype,
                per_layer,
                stream,
            )?);
            values.push(GpuFloatBuffer::alloc_zeros(
                Arc::clone(&ctx),
                dtype,
                per_layer,
                stream,
            )?);
        }

        Ok(Self {
            num_layers: config.num_hidden_layers,
            num_kv_heads: config.num_key_value_heads,
            head_dim: config.head_dim(),
            max_seq_len,
            seq_len: 0,
            dtype,
            memory_bytes,
            keys,
            values,
        })
    }

    /// Returns the number of tokens currently stored in VRAM.
    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    /// Returns the fixed maximum token capacity.
    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    /// Returns KV storage dtype (`F32`, `F16`, or `Bf16`).
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Returns total allocated VRAM bytes across all layers (`K + V`).
    pub fn memory_bytes(&self) -> usize {
        self.memory_bytes
    }

    /// Returns number of KV heads per layer.
    pub fn num_kv_heads(&self) -> usize {
        self.num_kv_heads
    }

    /// Returns head dimension.
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// Resets logical sequence length to `0` without reallocating VRAM.
    pub fn reset(&mut self) {
        self.seq_len = 0;
    }

    /// Rolls logical sequence length back to `target_len` (`<= self.seq_len`) for speculative decoding.
    pub fn truncate(&mut self, target_len: usize) -> Result<()> {
        if target_len > self.seq_len {
            return Err(FerrumError::OutOfBounds {
                message: format!(
                    "GPU KV cache truncate target_len ({target_len}) exceeds current seq_len ({})",
                    self.seq_len
                ),
            });
        }
        self.seq_len = target_len;
        Ok(())
    }

    /// Validates that appending `new_tokens` starting at `self.seq_len` fits inside `max_seq_len`.
    pub fn validate_append(&self, new_tokens: usize) -> Result<usize> {
        let end = self
            .seq_len
            .checked_add(new_tokens)
            .ok_or(FerrumError::Overflow {
                context: "GPU KV cache sequence length",
            })?;
        if end > self.max_seq_len {
            return Err(FerrumError::OutOfBounds {
                message: format!(
                    "GPU KV cache overflow: current seq_len={} + new_tokens={new_tokens} exceeds max_seq_len={}",
                    self.seq_len, self.max_seq_len
                ),
            });
        }
        Ok(self.seq_len)
    }

    /// Commits `new_tokens` after all layers finish writing.
    pub fn advance_seq_len(&mut self, new_tokens: usize) -> Result<()> {
        let _ = self.validate_append(new_tokens)?;
        self.seq_len += new_tokens;
        Ok(())
    }

    /// Borrows mutable `(k_cache, v_cache)` GPU buffers for `layer`.
    pub fn layer_kv_mut(
        &mut self,
        layer: usize,
    ) -> Result<(&mut GpuFloatBuffer, &mut GpuFloatBuffer)> {
        if layer >= self.num_layers {
            return Err(FerrumError::OutOfBounds {
                message: format!(
                    "GPU KV cache layer {layer} out of bounds ({})",
                    self.num_layers
                ),
            });
        }
        Ok((&mut self.keys[layer], &mut self.values[layer]))
    }

    /// Borrows shared `(k_cache, v_cache)` GPU buffers for `layer`.
    pub fn layer_kv(&self, layer: usize) -> Result<(&GpuFloatBuffer, &GpuFloatBuffer)> {
        if layer >= self.num_layers {
            return Err(FerrumError::OutOfBounds {
                message: format!(
                    "GPU KV cache layer {layer} out of bounds ({})",
                    self.num_layers
                ),
            });
        }
        Ok((&self.keys[layer], &self.values[layer]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferrum_model::fixture::tiny_test_qwen2_config;

    #[test]
    fn computes_exact_qwen2_5_kv_cache_bytes_and_enforces_bounds() {
        // Real Qwen2.5-0.5B dimensions: 24 layers, 2 KV heads, head_dim=64, BF16 (2 B)
        // Per token: 2 * 24 * 2 * 64 * 2 = 12,288 bytes (12 KiB/token).
        let qwen_cfg = Qwen2Config::new_validated(
            151_936,
            896,
            4864,
            24,
            14,
            2,
            32_768,
            1e-6,
            1_000_000.0,
            true,
            vec![151_645],
        )
        .expect("qwen cfg");
        assert_eq!(
            checked_kv_cache_bytes(&qwen_cfg, 1, DType::Bf16).expect("1 tok"),
            12_288
        );
        assert_eq!(
            checked_kv_cache_bytes(&qwen_cfg, 1024, DType::Bf16).expect("1024 tok"),
            12_288 * 1024
        );

        let tiny = tiny_test_qwen2_config();
        let mut cache = CpuKvCache::new(&tiny, 4).expect("cache");
        assert_eq!(cache.seq_len(), 0);
        assert_eq!(cache.validate_append(3).expect("fits"), 0);
        cache.advance_seq_len(3).expect("advance");
        assert!(matches!(
            cache.validate_append(2),
            Err(FerrumError::OutOfBounds { .. })
        ));
        cache.reset();
        assert_eq!(cache.seq_len(), 0);
    }
}
