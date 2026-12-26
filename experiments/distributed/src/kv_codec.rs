//! Canonical KV cache serialization, SHA-256 checksumming, and physical-block
//! remapping for CPU paged KV pools (P10-T01).
//!
//! Canonical wire layout (zero internal block-tail waste, independent of physical block IDs):
//! For each layer `l` in `0..num_layers`:
//!   1. `K_l`: `[num_kv_heads, num_tokens, head_dim]` packed in little-endian `f32` bytes
//!   2. `V_l`: `[num_kv_heads, num_tokens, head_dim]` packed in little-endian `f32` bytes
//!
//! Total byte length is always exact:
//! `2 * num_layers * num_kv_heads * num_tokens * head_dim * 4`.

use ferrum_core::{DType, FerrumError};
use ferrum_engine::CpuPagedKvPool;
use ferrum_kv::{BlockTable, KvCacheGeometry};
use sha2::{Digest, Sha256};

use crate::protocol::{DistributedError, DistributedResult};

/// Serialized canonical KV payload together with its verified byte length and SHA-256 digest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedKvPayload {
    /// Raw little-endian KV bytes in canonical `[L, 2, H_kv, num_tokens, D]` order.
    pub bytes: Vec<u8>,
    /// Lowercase 64-character SHA-256 hex digest over `bytes`.
    pub sha256_hex: String,
    /// Exact number of logical tokens encoded.
    pub num_tokens: usize,
}

/// Computes the lowercase 64-character SHA-256 hex digest of `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    bytes_to_hex(&digest)
}

/// Formats a 32-byte SHA-256 digest slice into lowercase hex.
pub fn bytes_to_hex(digest: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(digest.len() * 2);
    for &b in digest {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Extracts logical positions `0..num_tokens` from `pool` mapped through `block_table`
/// into a canonical little-endian FP32 wire payload and computes its SHA-256 checksum.
pub fn extract_paged_kv_f32(
    pool: &CpuPagedKvPool,
    block_table: &BlockTable,
    num_tokens: usize,
) -> DistributedResult<EncodedKvPayload> {
    let geom = pool.geometry();
    validate_cpu_f32_geometry(&geom)?;
    if num_tokens == 0 || num_tokens > block_table.num_tokens() {
        return Err(DistributedError::Ferrum(FerrumError::OutOfBounds {
            message: format!(
                "extract_paged_kv_f32 num_tokens ({num_tokens}) out of range 1..={}",
                block_table.num_tokens()
            ),
        }));
    }
    if block_table.block_size() != geom.block_size {
        return Err(DistributedError::Ferrum(FerrumError::InvalidShape {
            message: format!(
                "BlockTable block_size ({}) != pool block_size ({})",
                block_table.block_size(),
                geom.block_size
            ),
        }));
    }

    let total_bytes = geom.bytes_for_tokens(num_tokens)?;
    let mut bytes = Vec::with_capacity(total_bytes);
    let h_kv = geom.num_kv_heads;
    let bs = geom.block_size;
    let d = geom.head_dim;

    // Pre-resolve logical position -> (physical_block, block_offset) once for all layers.
    let mut slots = Vec::with_capacity(num_tokens);
    for pos in 0..num_tokens {
        let (block_id, blk_off) = block_table.slot_for_position(pos)?;
        let pb = block_id.as_usize();
        if pb >= pool.num_blocks() {
            return Err(DistributedError::Ferrum(FerrumError::OutOfBounds {
                message: format!(
                    "physical block {pb} out of range for pool num_blocks={}",
                    pool.num_blocks()
                ),
            }));
        }
        slots.push((pb, blk_off));
    }

    for layer in 0..geom.num_layers {
        let (k_pool, v_pool) = pool.layer_kv(layer)?;
        // Pack K: [H_kv, num_tokens, head_dim]
        for h in 0..h_kv {
            for &(pb, blk_off) in &slots {
                let off = ((pb * h_kv + h) * bs + blk_off) * d;
                for &val in &k_pool[off..off + d] {
                    bytes.extend_from_slice(&val.to_le_bytes());
                }
            }
        }
        // Pack V: [H_kv, num_tokens, head_dim]
        for h in 0..h_kv {
            for &(pb, blk_off) in &slots {
                let off = ((pb * h_kv + h) * bs + blk_off) * d;
                for &val in &v_pool[off..off + d] {
                    bytes.extend_from_slice(&val.to_le_bytes());
                }
            }
        }
    }

    debug_assert_eq!(bytes.len(), total_bytes);
    let digest = sha256_hex(&bytes);
    Ok(EncodedKvPayload {
        bytes,
        sha256_hex: digest,
        num_tokens,
    })
}

/// Imports a checksum-verified canonical FP32 KV payload into `pool` using `block_table`,
/// automatically remapping logical positions `0..num_tokens` onto whatever physical blocks
/// the decode worker's allocator assigned.
pub fn import_paged_kv_f32(
    pool: &mut CpuPagedKvPool,
    block_table: &BlockTable,
    num_tokens: usize,
    payload: &[u8],
) -> DistributedResult<()> {
    let geom = pool.geometry();
    validate_cpu_f32_geometry(&geom)?;
    if num_tokens == 0 || num_tokens > block_table.num_tokens() {
        return Err(DistributedError::Ferrum(FerrumError::OutOfBounds {
            message: format!(
                "import_paged_kv_f32 num_tokens ({num_tokens}) out of range 1..={}",
                block_table.num_tokens()
            ),
        }));
    }
    let expected_bytes = geom.bytes_for_tokens(num_tokens)?;
    if payload.len() != expected_bytes {
        return Err(DistributedError::InvalidFrame {
            message: format!(
                "KV payload length mismatch: expected {expected_bytes} bytes, got {}",
                payload.len()
            ),
        });
    }

    let h_kv = geom.num_kv_heads;
    let d = geom.head_dim;
    let per_tensor_elems = h_kv
        .checked_mul(num_tokens)
        .and_then(|v| v.checked_mul(d))
        .ok_or(FerrumError::Overflow {
            context: "import_paged_kv_f32 per_tensor_elems",
        })?;
    let per_tensor_bytes = per_tensor_elems
        .checked_mul(4)
        .ok_or(FerrumError::Overflow {
            context: "import_paged_kv_f32 per_tensor_bytes",
        })?;

    let mut k_buf = vec![0.0_f32; per_tensor_elems];
    let mut v_buf = vec![0.0_f32; per_tensor_elems];
    let mut cursor = 0usize;

    for layer in 0..geom.num_layers {
        decode_f32_le_slice(&payload[cursor..cursor + per_tensor_bytes], &mut k_buf);
        cursor += per_tensor_bytes;
        decode_f32_le_slice(&payload[cursor..cursor + per_tensor_bytes], &mut v_buf);
        cursor += per_tensor_bytes;
        pool.write_layer(layer, block_table, &k_buf, &v_buf, 0, num_tokens)?;
    }

    debug_assert_eq!(cursor, payload.len());
    Ok(())
}

fn decode_f32_le_slice(src: &[u8], dst: &mut [f32]) {
    let (chunks, rem) = src.as_chunks::<4>();
    debug_assert!(rem.is_empty());
    debug_assert_eq!(chunks.len(), dst.len());
    for (chunk, out) in chunks.iter().zip(dst.iter_mut()) {
        *out = f32::from_le_bytes(*chunk);
    }
}

fn validate_cpu_f32_geometry(geom: &KvCacheGeometry) -> DistributedResult<()> {
    geom.validate()?;
    if geom.dtype != DType::F32 {
        return Err(DistributedError::Ferrum(FerrumError::Unsupported {
            feature: format!("CPU paged KV codec supports F32 only, got {}", geom.dtype),
        }));
    }
    Ok(())
}
