//! Exact checked KV cache memory derivations and contiguous vs paged fragmentation modeling.
//!
//! Exact per-sequence KV footprint formula (before allocator metadata overhead):
//! `kv_bytes = 2 * num_layers * num_kv_heads * head_dim * tokens * dtype.size_bytes()`.

use ferrum_core::{DType, FerrumError, Result};
use serde::{Deserialize, Serialize};

/// Default PagedAttention token block size (`16` tokens per physical block).
pub const DEFAULT_KV_BLOCK_SIZE: usize = 16;

/// Validated geometric dimensions of a decoder-only Transformer's KV cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct KvCacheGeometry {
    /// Number of Transformer decoder layers (`L`).
    pub num_layers: usize,
    /// Number of Key/Value attention heads per layer (`H_kv`).
    pub num_kv_heads: usize,
    /// Dimension of each attention head (`D`).
    pub head_dim: usize,
    /// Element storage precision (`F32`, `F16`, or `Bf16`).
    pub dtype: DType,
    /// Fixed number of token slots stored in one physical block (`B`).
    pub block_size: usize,
}

impl KvCacheGeometry {
    /// Constructs and validates a [`KvCacheGeometry`], verifying floating-point dtype
    /// and overflow-safe per-token / per-block byte sizes.
    pub fn new(
        num_layers: usize,
        num_kv_heads: usize,
        head_dim: usize,
        dtype: DType,
        block_size: usize,
    ) -> Result<Self> {
        let geom = Self {
            num_layers,
            num_kv_heads,
            head_dim,
            dtype,
            block_size,
        };
        geom.validate()?;
        Ok(geom)
    }

    /// Validates that all dimensions are positive, `dtype` is a float KV type, and
    /// fundamental per-token / per-block byte counts do not overflow `usize`.
    pub fn validate(&self) -> Result<()> {
        for (name, val) in [
            ("num_layers", self.num_layers),
            ("num_kv_heads", self.num_kv_heads),
            ("head_dim", self.head_dim),
            ("block_size", self.block_size),
        ] {
            if val == 0 {
                return Err(FerrumError::InvalidShape {
                    message: format!("KvCacheGeometry `{name}` must be > 0, got 0"),
                });
            }
        }
        if !matches!(self.dtype, DType::F32 | DType::F16 | DType::Bf16) {
            return Err(FerrumError::Unsupported {
                feature: format!("KV cache dtype {} (supported: f32, f16, bf16)", self.dtype),
            });
        }
        let _ = self.bytes_per_token()?;
        let _ = self.bytes_per_block()?;
        Ok(())
    }

    /// Elements stored in ONE tensor (`K` OR `V`) for ONE layer and ONE physical block:
    /// `num_kv_heads * block_size * head_dim`.
    pub fn elems_per_layer_block_single_kv(&self) -> Result<usize> {
        self.num_kv_heads
            .checked_mul(self.block_size)
            .and_then(|v| v.checked_mul(self.head_dim))
            .ok_or(FerrumError::Overflow {
                context: "KV cache per-layer single-block element count",
            })
    }

    /// Bytes stored in ONE tensor (`K` OR `V`) for ONE layer and ONE physical block.
    pub fn bytes_per_layer_block_single_kv(&self) -> Result<usize> {
        let elems = self.elems_per_layer_block_single_kv()?;
        self.dtype.checked_byte_len(elems)
    }

    /// Exact KV bytes per token across all layers (`K` + `V`):
    /// `2 * num_layers * num_kv_heads * head_dim * dtype.size_bytes()`.
    pub fn bytes_per_token(&self) -> Result<usize> {
        let elems = 2usize
            .checked_mul(self.num_layers)
            .and_then(|v| v.checked_mul(self.num_kv_heads))
            .and_then(|v| v.checked_mul(self.head_dim))
            .ok_or(FerrumError::Overflow {
                context: "KV cache per-token element count",
            })?;
        self.dtype.checked_byte_len(elems)
    }

    /// Exact KV bytes for `tokens` positions across all layers (`K` + `V`).
    pub fn bytes_for_tokens(&self, tokens: usize) -> Result<usize> {
        let per_tok = self.bytes_per_token()?;
        per_tok.checked_mul(tokens).ok_or(FerrumError::Overflow {
            context: "KV cache total bytes for tokens",
        })
    }

    /// Exact KV bytes for one physical block across all layers (`K` + `V`):
    /// `bytes_per_token() * block_size`.
    pub fn bytes_per_block(&self) -> Result<usize> {
        let per_tok = self.bytes_per_token()?;
        per_tok
            .checked_mul(self.block_size)
            .ok_or(FerrumError::Overflow {
                context: "KV cache bytes per physical block",
            })
    }

    /// Exact KV bytes for a pool containing `num_blocks` physical blocks across all layers.
    pub fn bytes_for_blocks(&self, num_blocks: usize) -> Result<usize> {
        let per_block = self.bytes_per_block()?;
        per_block
            .checked_mul(num_blocks)
            .ok_or(FerrumError::Overflow {
                context: "KV cache pool total bytes",
            })
    }

    /// Number of physical blocks required to store `tokens` positions (`ceil(tokens / block_size)`).
    pub fn blocks_needed_for_tokens(&self, tokens: usize) -> usize {
        if tokens == 0 {
            0
        } else {
            tokens.div_ceil(self.block_size)
        }
    }

    /// Unused trailing token slots inside the final block for one sequence of length `tokens`.
    /// Always strictly bounded in `0..block_size`.
    pub fn paged_internal_waste_tokens(&self, tokens: usize) -> usize {
        let allocated_slots = self.blocks_needed_for_tokens(tokens) * self.block_size;
        allocated_slots - tokens
    }
}

/// Hard VRAM budget plan converting a byte cap into an exact physical block pool capacity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvMemoryBudget {
    /// Configured KV pool byte cap.
    pub budget_bytes: usize,
    /// Exact bytes per physical block across all layers (`K` + `V`).
    pub bytes_per_block: usize,
    /// Maximum number of full physical blocks fitting inside `budget_bytes`.
    pub max_blocks: usize,
    /// Exact VRAM bytes allocated for `max_blocks` physical blocks.
    pub allocated_pool_bytes: usize,
    /// Unusable remainder bytes below one block (`budget_bytes - allocated_pool_bytes`).
    pub remainder_bytes: usize,
    /// Total token slot capacity across the pool (`max_blocks * block_size`).
    pub total_token_capacity: usize,
}

impl KvMemoryBudget {
    /// Derives the maximum number of physical blocks that fit strictly within `budget_bytes`.
    pub fn from_budget_bytes(geom: &KvCacheGeometry, budget_bytes: usize) -> Result<Self> {
        geom.validate()?;
        let bytes_per_block = geom.bytes_per_block()?;
        let max_blocks = budget_bytes / bytes_per_block;
        let allocated_pool_bytes = geom.bytes_for_blocks(max_blocks)?;
        let remainder_bytes = budget_bytes - allocated_pool_bytes;
        let total_token_capacity =
            max_blocks
                .checked_mul(geom.block_size)
                .ok_or(FerrumError::Overflow {
                    context: "KV pool total token capacity",
                })?;

        Ok(Self {
            budget_bytes,
            bytes_per_block,
            max_blocks,
            allocated_pool_bytes,
            remainder_bytes,
            total_token_capacity,
        })
    }
}

/// Side-by-side memory utilization & fragmentation comparison between contiguous
/// per-request reservation, paged KV allocation, and paged KV with shared prefix blocks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FragmentationComparison {
    /// Number of active sequences in the workload.
    pub num_sequences: usize,
    /// Configured contiguous `max_seq_len` per sequence.
    pub contiguous_max_seq_len: usize,
    /// Physical block size `B` used by the paged cache.
    pub block_size: usize,
    /// Shared prefix tokens common across all sequences (rounded down to full blocks for sharing).
    pub shared_prefix_tokens: usize,
    /// Sum of actual live tokens across all sequences (`sum(len_i)`).
    pub useful_tokens: usize,
    /// Useful KV bytes (`useful_tokens * bytes_per_token`).
    pub useful_bytes: usize,
    /// Total bytes reserved by contiguous `num_sequences * max_seq_len`.
    pub contiguous_allocated_bytes: usize,
    /// Contiguous internal waste bytes (`contiguous_allocated_bytes - useful_bytes`).
    pub contiguous_wasted_bytes: usize,
    /// Contiguous utilization (`useful_bytes / contiguous_allocated_bytes`).
    pub contiguous_utilization: f64,
    /// Physical blocks allocated by paged KV without prefix sharing.
    pub paged_blocks_no_prefix: usize,
    /// Allocated bytes by paged KV without prefix sharing.
    pub paged_allocated_bytes: usize,
    /// Internal waste bytes in paged KV (`<= num_sequences * (B - 1) * bytes_per_token`).
    pub paged_internal_waste_bytes: usize,
    /// Paged utilization without prefix sharing (`useful_bytes / paged_allocated_bytes`).
    pub paged_utilization: f64,
    /// Physical blocks allocated by paged KV with full-block prefix deduplication.
    pub paged_prefix_blocks: usize,
    /// Physical bytes allocated with prefix sharing (can be `< useful_bytes`!).
    pub paged_prefix_allocated_bytes: usize,
    /// Effective compression ratio vs contiguous (`contiguous_allocated_bytes / paged_allocated_bytes`).
    pub paged_vs_contiguous_savings_x: f64,
    /// Effective compression ratio with prefix sharing (`contiguous_allocated_bytes / paged_prefix_allocated_bytes`).
    pub prefix_vs_contiguous_savings_x: f64,
}

impl FragmentationComparison {
    /// Evaluates contiguous vs paged vs prefix-shared KV memory over `seq_lengths`.
    pub fn evaluate(
        geom: &KvCacheGeometry,
        contiguous_max_seq_len: usize,
        seq_lengths: &[usize],
        shared_prefix_tokens: usize,
    ) -> Result<Self> {
        geom.validate()?;
        if contiguous_max_seq_len == 0 {
            return Err(FerrumError::InvalidShape {
                message: "contiguous_max_seq_len must be > 0".to_string(),
            });
        }

        let mut useful_tokens = 0usize;
        let mut paged_blocks_no_prefix = 0usize;
        let shared_full_blocks = shared_prefix_tokens / geom.block_size;

        for &len in seq_lengths {
            if len > contiguous_max_seq_len {
                return Err(FerrumError::OutOfBounds {
                    message: format!(
                        "sequence length {len} exceeds contiguous_max_seq_len {contiguous_max_seq_len}"
                    ),
                });
            }
            useful_tokens = useful_tokens
                .checked_add(len)
                .ok_or(FerrumError::Overflow {
                    context: "useful_tokens sum",
                })?;
            paged_blocks_no_prefix = paged_blocks_no_prefix
                .checked_add(geom.blocks_needed_for_tokens(len))
                .ok_or(FerrumError::Overflow {
                    context: "paged_blocks_no_prefix sum",
                })?;
        }

        // Prefix sharing deduplicates the common full prefix blocks across all sequences
        // whose length covers at least those full blocks.
        let mut eligible_for_prefix = 0usize;
        for &len in seq_lengths {
            if shared_full_blocks > 0 && len >= shared_full_blocks * geom.block_size {
                eligible_for_prefix += 1;
            }
        }
        let deduplicated_blocks = if eligible_for_prefix > 1 {
            (eligible_for_prefix - 1) * shared_full_blocks
        } else {
            0
        };
        let paged_prefix_blocks = paged_blocks_no_prefix - deduplicated_blocks;

        let contiguous_slots = seq_lengths
            .len()
            .checked_mul(contiguous_max_seq_len)
            .ok_or(FerrumError::Overflow {
                context: "contiguous total token slots",
            })?;

        let useful_bytes = geom.bytes_for_tokens(useful_tokens)?;
        let contiguous_allocated_bytes = geom.bytes_for_tokens(contiguous_slots)?;
        let contiguous_wasted_bytes = contiguous_allocated_bytes - useful_bytes;
        let paged_allocated_bytes = geom.bytes_for_blocks(paged_blocks_no_prefix)?;
        let paged_internal_waste_bytes = paged_allocated_bytes - useful_bytes;
        let paged_prefix_allocated_bytes = geom.bytes_for_blocks(paged_prefix_blocks)?;

        let contiguous_utilization = if contiguous_allocated_bytes > 0 {
            (useful_bytes as f64) / (contiguous_allocated_bytes as f64)
        } else {
            0.0
        };
        let paged_utilization = if paged_allocated_bytes > 0 {
            (useful_bytes as f64) / (paged_allocated_bytes as f64)
        } else {
            0.0
        };
        let paged_vs_contiguous_savings_x = if paged_allocated_bytes > 0 {
            (contiguous_allocated_bytes as f64) / (paged_allocated_bytes as f64)
        } else {
            0.0
        };
        let prefix_vs_contiguous_savings_x = if paged_prefix_allocated_bytes > 0 {
            (contiguous_allocated_bytes as f64) / (paged_prefix_allocated_bytes as f64)
        } else {
            0.0
        };

        Ok(Self {
            num_sequences: seq_lengths.len(),
            contiguous_max_seq_len,
            block_size: geom.block_size,
            shared_prefix_tokens,
            useful_tokens,
            useful_bytes,
            contiguous_allocated_bytes,
            contiguous_wasted_bytes,
            contiguous_utilization,
            paged_blocks_no_prefix,
            paged_allocated_bytes,
            paged_internal_waste_bytes,
            paged_utilization,
            paged_prefix_blocks,
            paged_prefix_allocated_bytes,
            paged_vs_contiguous_savings_x,
            prefix_vs_contiguous_savings_x,
        })
    }
}

/// A free contiguous slot range `[start, start + len)` inside [`ContiguousSlabSimulator`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContiguousFreeSegment {
    /// Starting token slot index.
    pub start: usize,
    /// Contiguous length in token slots.
    pub len: usize,
}

/// First-fit contiguous KV slab simulator demonstrating **external fragmentation**:
/// when variable-size contiguous sequences allocate and free out of order, free VRAM
/// splits into non-adjacent holes that cannot satisfy a request even when
/// `total_free_slots() >= requested_slots`.
#[derive(Debug, Clone)]
pub struct ContiguousSlabSimulator {
    total_slots: usize,
    free_segments: Vec<ContiguousFreeSegment>,
    allocations: Vec<(u64, ContiguousFreeSegment)>,
    next_id: u64,
}

impl ContiguousSlabSimulator {
    /// Creates an empty contiguous pool of `total_slots` token slots.
    pub fn new(total_slots: usize) -> Self {
        let free_segments = if total_slots > 0 {
            vec![ContiguousFreeSegment {
                start: 0,
                len: total_slots,
            }]
        } else {
            Vec::new()
        };
        Self {
            total_slots,
            free_segments,
            allocations: Vec::new(),
            next_id: 1,
        }
    }

    /// Allocates one contiguous run of `slots` token positions using first-fit.
    ///
    /// Returns `Ok(alloc_id)` if a contiguous hole fits, or `Err(FerrumError::OutOfBounds)`
    /// (demonstrating external fragmentation when `total_free_slots() >= slots`).
    pub fn allocate(&mut self, slots: usize) -> Result<u64> {
        if slots == 0 {
            return Err(FerrumError::invalid_input(
                "contiguous allocation slots must be > 0",
            ));
        }
        let Some(pos) = self.free_segments.iter().position(|seg| seg.len >= slots) else {
            return Err(FerrumError::OutOfBounds {
                message: format!(
                    "contiguous slab OOM for {slots} slots: total_free={} slots across {} holes (largest hole={} slots)",
                    self.total_free_slots(),
                    self.free_segments.len(),
                    self.largest_free_segment()
                ),
            });
        };

        let seg = self.free_segments[pos];
        let allocated = ContiguousFreeSegment {
            start: seg.start,
            len: slots,
        };
        if seg.len == slots {
            self.free_segments.remove(pos);
        } else {
            self.free_segments[pos] = ContiguousFreeSegment {
                start: seg.start + slots,
                len: seg.len - slots,
            };
        }

        let id = self.next_id;
        self.next_id += 1;
        self.allocations.push((id, allocated));
        Ok(id)
    }

    /// Frees allocation `id` and coalesces adjacent free segments.
    pub fn free(&mut self, id: u64) -> Result<()> {
        let Some(pos) = self.allocations.iter().position(|(aid, _)| *aid == id) else {
            return Err(FerrumError::invalid_input(format!(
                "unknown contiguous allocation id {id}"
            )));
        };
        let (_, freed) = self.allocations.remove(pos);
        self.free_segments.push(freed);
        self.free_segments.sort_by_key(|s| s.start);

        let mut merged: Vec<ContiguousFreeSegment> = Vec::with_capacity(self.free_segments.len());
        for seg in self.free_segments.drain(..) {
            if let Some(last) = merged.last_mut()
                && last.start + last.len == seg.start
            {
                last.len += seg.len;
                continue;
            }
            merged.push(seg);
        }
        self.free_segments = merged;
        Ok(())
    }

    /// Total capacity in token slots.
    pub fn total_slots(&self) -> usize {
        self.total_slots
    }

    /// Sum of all free token slots across fragmented holes.
    pub fn total_free_slots(&self) -> usize {
        self.free_segments.iter().map(|s| s.len).sum()
    }

    /// Size of the largest single contiguous free hole.
    pub fn largest_free_segment(&self) -> usize {
        self.free_segments.iter().map(|s| s.len).max().unwrap_or(0)
    }

    /// External fragmentation ratio: `1.0 - (largest_free_segment / total_free_slots)`.
    /// Returns `0.0` when all free space is one contiguous region or no free space remains.
    pub fn external_fragmentation_ratio(&self) -> f64 {
        let total_free = self.total_free_slots();
        if total_free == 0 {
            0.0
        } else {
            1.0 - (self.largest_free_segment() as f64) / (total_free as f64)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn derives_exact_kv_bytes_for_spec_example_and_qwen2_5_0_5b() {
        // IMPLEMENTATION.md P05-T01 example: 24 layers, 4 KV heads, 64 head_dim, 2 bytes -> 24 KiB/token.
        let spec_geom = KvCacheGeometry::new(24, 4, 64, DType::Bf16, 16).expect("spec geom");
        assert_eq!(spec_geom.bytes_per_token().expect("per tok"), 24 * 1024);
        assert_eq!(spec_geom.bytes_per_block().expect("per blk"), 384 * 1024);

        // Real local Qwen2.5-0.5B-Instruct: 24 layers, 2 KV heads, 64 head_dim, BF16 -> 12 KiB/token.
        let qwen_geom = KvCacheGeometry::new(24, 2, 64, DType::Bf16, 16).expect("qwen geom");
        assert_eq!(qwen_geom.bytes_per_token().expect("per tok"), 12 * 1024);
        assert_eq!(qwen_geom.bytes_per_block().expect("per blk"), 192 * 1024);
        assert_eq!(
            qwen_geom
                .bytes_per_layer_block_single_kv()
                .expect("per layer K"),
            4096
        );

        // 256 MiB KV VRAM budget on RTX 5070 -> 1365 blocks = 21,840 token slots.
        let budget =
            KvMemoryBudget::from_budget_bytes(&qwen_geom, 256 * 1024 * 1024).expect("budget");
        assert_eq!(budget.max_blocks, (256 * 1024 * 1024) / (192 * 1024));
        assert_eq!(budget.max_blocks, 1365);
        assert_eq!(budget.total_token_capacity, 1365 * 16);
        assert_eq!(
            budget.allocated_pool_bytes + budget.remainder_bytes,
            budget.budget_bytes
        );
    }

    #[test]
    fn rejects_zero_dims_non_float_dtype_and_overflow() {
        assert!(matches!(
            KvCacheGeometry::new(0, 2, 64, DType::Bf16, 16),
            Err(FerrumError::InvalidShape { .. })
        ));
        assert!(matches!(
            KvCacheGeometry::new(24, 2, 64, DType::Bf16, 0),
            Err(FerrumError::InvalidShape { .. })
        ));
        assert!(matches!(
            KvCacheGeometry::new(24, 2, 64, DType::U32, 16),
            Err(FerrumError::Unsupported { .. })
        ));
        assert!(matches!(
            KvCacheGeometry::new(usize::MAX, 2, 64, DType::F32, 16),
            Err(FerrumError::Overflow { .. })
        ));
    }

    #[test]
    fn evaluates_contiguous_vs_paged_and_prefix_fragmentation() {
        let qwen_geom = KvCacheGeometry::new(24, 2, 64, DType::Bf16, 16).expect("geom");
        let lengths = [40usize, 85, 130, 310];
        let cmp =
            FragmentationComparison::evaluate(&qwen_geom, 2048, &lengths, 32).expect("compare");

        assert_eq!(cmp.useful_tokens, 565);
        assert_eq!(cmp.contiguous_allocated_bytes, 4 * 2048 * 12 * 1024);
        assert_eq!(cmp.paged_blocks_no_prefix, 3 + 6 + 9 + 20);
        assert_eq!(cmp.paged_allocated_bytes, 38 * 192 * 1024);
        // Worst-case internal waste invariant: <= N * (B - 1) tokens.
        assert!(cmp.paged_internal_waste_bytes <= lengths.len() * 15 * 12 * 1024);
        assert!(cmp.paged_utilization > 0.92);
        assert!(cmp.contiguous_utilization < 0.07);
        // 32 shared prefix tokens = 2 full blocks shared by 4 sequences -> 3 * 2 = 6 blocks saved!
        assert_eq!(cmp.paged_prefix_blocks, 38 - 6);
        assert!(cmp.prefix_vs_contiguous_savings_x > cmp.paged_vs_contiguous_savings_x);
    }

    #[test]
    fn demonstrates_external_fragmentation_in_contiguous_slab() {
        let mut slab = ContiguousSlabSimulator::new(1024);
        let a = slab.allocate(256).expect("a");
        let _b = slab.allocate(256).expect("b");
        let c = slab.allocate(256).expect("c");
        let _d = slab.allocate(256).expect("d");

        // Free alternating slots -> 512 free slots split across two non-adjacent 256-slot holes.
        slab.free(a).expect("free a");
        slab.free(c).expect("free c");

        assert_eq!(slab.total_free_slots(), 512);
        assert_eq!(slab.largest_free_segment(), 256);
        assert!((slab.external_fragmentation_ratio() - 0.5).abs() < 1e-12);

        // Requesting 384 contiguous slots fails despite 512 free slots!
        assert!(matches!(
            slab.allocate(384),
            Err(FerrumError::OutOfBounds { .. })
        ));
    }
}
