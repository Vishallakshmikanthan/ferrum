// FERRUM Phase P05 Paged KV Cache & Paged GQA Attention CUDA C++ kernels
// (FP32, FP16, BF16 storage with FP32 accumulation).
//
// Physical KV pool layout per layer:
//   k_pool, v_pool: [num_pool_blocks, num_kv_heads, block_size, head_dim]
//   Flat index for (phys_block, h_kv, offset_in_block, d):
//     (((phys_block * num_kv_heads + h_kv) * block_size) + offset_in_block) * head_dim + d
//
// Design invariants:
//   - `head_dim` is innermost (stride 1) for 100% coalesced warp transactions.
//   - All dot products, online softmax max/sum, and V weighted sums accumulate in FP32.
//   - Every shared-memory reduction uses three uniform `__syncthreads()` barriers and
//     every tile ends with `__syncthreads()` for ZERO compute-sanitizer racecheck hazards.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>

__device__ __forceinline__ float pa_to_f32(float x) { return x; }
__device__ __forceinline__ float pa_to_f32(__half x) { return __half2float(x); }
__device__ __forceinline__ float pa_to_f32(__nv_bfloat16 x) { return __bfloat162float(x); }

template <typename T>
__device__ __forceinline__ T pa_from_f32(float x);

template <>
__device__ __forceinline__ float pa_from_f32<float>(float x) {
    return x;
}

template <>
__device__ __forceinline__ __half pa_from_f32<__half>(float x) {
    return __float2half_rn(x);
}

template <>
__device__ __forceinline__ __nv_bfloat16 pa_from_f32<__nv_bfloat16>(float x) {
    return __float2bfloat16_rn(x);
}

__device__ __forceinline__ float pa_warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float pa_warp_reduce_max(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xffffffffu, val, offset));
    }
    return val;
}

__device__ __forceinline__ float pa_block_reduce_sum(float val, float* smem) {
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    int num_warps = blockDim.x >> 5;

    val = pa_warp_reduce_sum(val);
    if (lane == 0) {
        smem[warp_id] = val;
    }
    __syncthreads();

    if (warp_id == 0) {
        float warp_val = (lane < num_warps) ? smem[lane] : 0.0f;
        warp_val = pa_warp_reduce_sum(warp_val);
        if (lane == 0) {
            smem[0] = warp_val;
        }
    }
    __syncthreads();

    float total = smem[0];
    __syncthreads();
    return total;
}

__device__ __forceinline__ float pa_block_reduce_max(float val, float* smem) {
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    int num_warps = blockDim.x >> 5;

    val = pa_warp_reduce_max(val);
    if (lane == 0) {
        smem[warp_id] = val;
    }
    __syncthreads();

    if (warp_id == 0) {
        float warp_val = (lane < num_warps) ? smem[lane] : -INFINITY;
        warp_val = pa_warp_reduce_max(warp_val);
        if (lane == 0) {
            smem[0] = warp_val;
        }
    }
    __syncthreads();

    float maximum = smem[0];
    __syncthreads();
    return maximum;
}

// ---------------------------------------------------------------------------
// 1. Paged KV cache write:
//    Scatters k_src, v_src [H_kv, seq_len, head_dim] into physical blocks
//    [num_pool_blocks, H_kv, block_size, head_dim] via block_table at start_pos.
// ---------------------------------------------------------------------------
template <typename T>
__device__ void paged_kv_write_impl(
    const T* __restrict__ k_src,
    const T* __restrict__ v_src,
    T* __restrict__ k_pool,
    T* __restrict__ v_pool,
    const unsigned int* __restrict__ block_table,
    unsigned long long num_kv_heads,
    unsigned long long seq_len,
    unsigned long long head_dim,
    unsigned long long block_size,
    unsigned long long num_pool_blocks,
    unsigned long long num_logical_blocks,
    unsigned long long start_pos
) {
    unsigned long long total = num_kv_heads * seq_len * head_dim;
    unsigned long long idx =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x +
        (unsigned long long)threadIdx.x;
    if (idx >= total) {
        return;
    }

    unsigned long long d = idx % head_dim;
    unsigned long long tmp = idx / head_dim;
    unsigned long long s = tmp % seq_len;
    unsigned long long hkv = tmp / seq_len;

    unsigned long long pos = start_pos + s;
    unsigned long long logical_blk = pos / block_size;
    unsigned long long blk_off = pos % block_size;
    if (logical_blk >= num_logical_blocks) {
        return;
    }

    unsigned long long phys_blk = (unsigned long long)block_table[logical_blk];
    if (phys_blk >= num_pool_blocks) {
        return;
    }

    unsigned long long dst_idx =
        (((phys_blk * num_kv_heads + hkv) * block_size) + blk_off) * head_dim + d;
    k_pool[dst_idx] = k_src[idx];
    v_pool[dst_idx] = v_src[idx];
}

extern "C" __global__ void ferrum_paged_kv_write_f32(
    const float* __restrict__ k_src,
    const float* __restrict__ v_src,
    float* __restrict__ k_pool,
    float* __restrict__ v_pool,
    const unsigned int* __restrict__ block_table,
    unsigned long long num_kv_heads,
    unsigned long long seq_len,
    unsigned long long head_dim,
    unsigned long long block_size,
    unsigned long long num_pool_blocks,
    unsigned long long num_logical_blocks,
    unsigned long long start_pos
) {
    paged_kv_write_impl(
        k_src, v_src, k_pool, v_pool, block_table, num_kv_heads, seq_len, head_dim, block_size,
        num_pool_blocks, num_logical_blocks, start_pos
    );
}

extern "C" __global__ void ferrum_paged_kv_write_f16(
    const __half* __restrict__ k_src,
    const __half* __restrict__ v_src,
    __half* __restrict__ k_pool,
    __half* __restrict__ v_pool,
    const unsigned int* __restrict__ block_table,
    unsigned long long num_kv_heads,
    unsigned long long seq_len,
    unsigned long long head_dim,
    unsigned long long block_size,
    unsigned long long num_pool_blocks,
    unsigned long long num_logical_blocks,
    unsigned long long start_pos
) {
    paged_kv_write_impl(
        k_src, v_src, k_pool, v_pool, block_table, num_kv_heads, seq_len, head_dim, block_size,
        num_pool_blocks, num_logical_blocks, start_pos
    );
}

extern "C" __global__ void ferrum_paged_kv_write_bf16(
    const __nv_bfloat16* __restrict__ k_src,
    const __nv_bfloat16* __restrict__ v_src,
    __nv_bfloat16* __restrict__ k_pool,
    __nv_bfloat16* __restrict__ v_pool,
    const unsigned int* __restrict__ block_table,
    unsigned long long num_kv_heads,
    unsigned long long seq_len,
    unsigned long long head_dim,
    unsigned long long block_size,
    unsigned long long num_pool_blocks,
    unsigned long long num_logical_blocks,
    unsigned long long start_pos
) {
    paged_kv_write_impl(
        k_src, v_src, k_pool, v_pool, block_table, num_kv_heads, seq_len, head_dim, block_size,
        num_pool_blocks, num_logical_blocks, start_pos
    );
}

// ---------------------------------------------------------------------------
// 2. Copy-on-Write (CoW) physical block copy for one layer:
//    Copies valid_tokens (0..valid_tokens) across all KV heads from src_block -> dst_block.
// ---------------------------------------------------------------------------
template <typename T>
__device__ void paged_kv_copy_block_impl(
    T* k_pool,
    T* v_pool,
    unsigned long long src_block,
    unsigned long long dst_block,
    unsigned long long num_kv_heads,
    unsigned long long block_size,
    unsigned long long valid_tokens,
    unsigned long long head_dim
) {
    unsigned long long total = num_kv_heads * valid_tokens * head_dim;
    unsigned long long idx =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x +
        (unsigned long long)threadIdx.x;
    if (idx >= total) {
        return;
    }

    unsigned long long d = idx % head_dim;
    unsigned long long tmp = idx / head_dim;
    unsigned long long t = tmp % valid_tokens;
    unsigned long long hkv = tmp / valid_tokens;

    unsigned long long src_idx =
        (((src_block * num_kv_heads + hkv) * block_size) + t) * head_dim + d;
    unsigned long long dst_idx =
        (((dst_block * num_kv_heads + hkv) * block_size) + t) * head_dim + d;
    k_pool[dst_idx] = k_pool[src_idx];
    v_pool[dst_idx] = v_pool[src_idx];
}

extern "C" __global__ void ferrum_paged_kv_copy_block_f32(
    float* k_pool,
    float* v_pool,
    unsigned long long src_block,
    unsigned long long dst_block,
    unsigned long long num_kv_heads,
    unsigned long long block_size,
    unsigned long long valid_tokens,
    unsigned long long head_dim
) {
    paged_kv_copy_block_impl(
        k_pool, v_pool, src_block, dst_block, num_kv_heads, block_size, valid_tokens, head_dim
    );
}

extern "C" __global__ void ferrum_paged_kv_copy_block_f16(
    __half* k_pool,
    __half* v_pool,
    unsigned long long src_block,
    unsigned long long dst_block,
    unsigned long long num_kv_heads,
    unsigned long long block_size,
    unsigned long long valid_tokens,
    unsigned long long head_dim
) {
    paged_kv_copy_block_impl(
        k_pool, v_pool, src_block, dst_block, num_kv_heads, block_size, valid_tokens, head_dim
    );
}

extern "C" __global__ void ferrum_paged_kv_copy_block_bf16(
    __nv_bfloat16* k_pool,
    __nv_bfloat16* v_pool,
    unsigned long long src_block,
    unsigned long long dst_block,
    unsigned long long num_kv_heads,
    unsigned long long block_size,
    unsigned long long valid_tokens,
    unsigned long long head_dim
) {
    paged_kv_copy_block_impl(
        k_pool, v_pool, src_block, dst_block, num_kv_heads, block_size, valid_tokens, head_dim
    );
}

// ---------------------------------------------------------------------------
// 3. Tiled Online-Softmax Paged Causal GQA Attention
//    Q:           [H_q, S_q, D]
//    K_pool/V_pool: [num_pool_blocks, H_kv, block_size, D]
//    block_table: [num_logical_blocks] (u32 physical block IDs)
//    Out:         [S_q, H_q * D]
//    Grid:        (S_q, H_q, 1), Block: (256, 1, 1)
//    Dynamic SMEM: 2 * head_dim * sizeof(float)
//    Static SMEM:  (256 * 3 + 32) * 4 = 3,200 bytes
// ---------------------------------------------------------------------------
template <typename T>
__device__ void paged_gqa_attention_impl(
    const T* __restrict__ q,
    const T* __restrict__ k_pool,
    const T* __restrict__ v_pool,
    const unsigned int* __restrict__ block_table,
    T* __restrict__ out,
    unsigned long long h_q,
    unsigned long long h_kv,
    unsigned long long s_q,
    unsigned long long head_dim,
    unsigned long long block_size,
    unsigned long long num_pool_blocks,
    unsigned long long num_logical_blocks,
    unsigned long long start_pos
) {
    unsigned long long qi = (unsigned long long)blockIdx.x;
    unsigned long long hq = (unsigned long long)blockIdx.y;
    if (qi >= s_q || hq >= h_q) {
        return;
    }

    unsigned long long group_size = h_q / h_kv;
    unsigned long long hkv = hq / group_size;
    unsigned long long attended_len = start_pos + qi + 1;
    float scale = rsqrtf((float)head_dim);

    extern __shared__ float dyn_smem[];
    float* q_smem = dyn_smem;
    float* acc_smem = dyn_smem + head_dim;
    __shared__ float tile_scores[256];
    __shared__ unsigned int tile_phys_blocks[256];
    __shared__ unsigned int tile_block_offsets[256];
    __shared__ float reduce_smem[32];

    const T* q_vec = q + (hq * s_q + qi) * head_dim;
    for (unsigned long long d = (unsigned long long)threadIdx.x; d < head_dim;
         d += (unsigned long long)blockDim.x) {
        q_smem[d] = pa_to_f32(q_vec[d]);
        acc_smem[d] = 0.0f;
    }
    __syncthreads();

    float m_prev = -INFINITY;
    float l_prev = 0.0f;

    for (unsigned long long k_start = 0; k_start < attended_len; k_start += 256) {
        unsigned long long remaining = attended_len - k_start;
        unsigned long long tile_len = remaining < 256 ? remaining : 256;

        float score = -INFINITY;
        if ((unsigned long long)threadIdx.x < tile_len) {
            unsigned long long k_pos = k_start + (unsigned long long)threadIdx.x;
            unsigned long long logical_blk = k_pos / block_size;
            unsigned long long blk_off = k_pos % block_size;
            unsigned int phys_blk =
                (logical_blk < num_logical_blocks) ? block_table[logical_blk] : 0u;
            tile_phys_blocks[threadIdx.x] = phys_blk;
            tile_block_offsets[threadIdx.x] = (unsigned int)blk_off;

            if ((unsigned long long)phys_blk < num_pool_blocks) {
                unsigned long long k_base =
                    ((((unsigned long long)phys_blk * h_kv + hkv) * block_size) + blk_off) *
                    head_dim;
                const T* k_vec = k_pool + k_base;
                float dot = 0.0f;
                for (unsigned long long d = 0; d < head_dim; ++d) {
                    dot += q_smem[d] * pa_to_f32(k_vec[d]);
                }
                score = dot * scale;
            }
            tile_scores[threadIdx.x] = score;
        }

        float m_tile = pa_block_reduce_max(score, reduce_smem);
        float m_new = fmaxf(m_prev, m_tile);
        float rescale_prev = (m_prev == -INFINITY) ? 0.0f : expf(m_prev - m_new);

        float p = 0.0f;
        if ((unsigned long long)threadIdx.x < tile_len) {
            p = expf(tile_scores[threadIdx.x] - m_new);
            tile_scores[threadIdx.x] = p;
        }
        float l_tile = pa_block_reduce_sum(p, reduce_smem);
        float l_new = l_prev * rescale_prev + l_tile;

        for (unsigned long long d = (unsigned long long)threadIdx.x; d < head_dim;
             d += (unsigned long long)blockDim.x) {
            float pv = 0.0f;
            for (unsigned long long j = 0; j < tile_len; ++j) {
                unsigned long long phys_blk = (unsigned long long)tile_phys_blocks[j];
                unsigned long long blk_off = (unsigned long long)tile_block_offsets[j];
                if (phys_blk < num_pool_blocks) {
                    unsigned long long v_idx =
                        (((phys_blk * h_kv + hkv) * block_size) + blk_off) * head_dim + d;
                    pv += tile_scores[j] * pa_to_f32(v_pool[v_idx]);
                }
            }
            acc_smem[d] = acc_smem[d] * rescale_prev + pv;
        }
        __syncthreads();

        m_prev = m_new;
        l_prev = l_new;
    }

    float inv_l = 1.0f / l_prev;
    T* out_vec = out + (qi * h_q + hq) * head_dim;
    for (unsigned long long d = (unsigned long long)threadIdx.x; d < head_dim;
         d += (unsigned long long)blockDim.x) {
        out_vec[d] = pa_from_f32<T>(acc_smem[d] * inv_l);
    }
}

extern "C" __global__ void ferrum_paged_gqa_attention_f32(
    const float* __restrict__ q,
    const float* __restrict__ k_pool,
    const float* __restrict__ v_pool,
    const unsigned int* __restrict__ block_table,
    float* __restrict__ out,
    unsigned long long h_q,
    unsigned long long h_kv,
    unsigned long long s_q,
    unsigned long long head_dim,
    unsigned long long block_size,
    unsigned long long num_pool_blocks,
    unsigned long long num_logical_blocks,
    unsigned long long start_pos
) {
    paged_gqa_attention_impl(
        q, k_pool, v_pool, block_table, out, h_q, h_kv, s_q, head_dim, block_size,
        num_pool_blocks, num_logical_blocks, start_pos
    );
}

extern "C" __global__ void ferrum_paged_gqa_attention_f16(
    const __half* __restrict__ q,
    const __half* __restrict__ k_pool,
    const __half* __restrict__ v_pool,
    const unsigned int* __restrict__ block_table,
    __half* __restrict__ out,
    unsigned long long h_q,
    unsigned long long h_kv,
    unsigned long long s_q,
    unsigned long long head_dim,
    unsigned long long block_size,
    unsigned long long num_pool_blocks,
    unsigned long long num_logical_blocks,
    unsigned long long start_pos
) {
    paged_gqa_attention_impl(
        q, k_pool, v_pool, block_table, out, h_q, h_kv, s_q, head_dim, block_size,
        num_pool_blocks, num_logical_blocks, start_pos
    );
}

extern "C" __global__ void ferrum_paged_gqa_attention_bf16(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_pool,
    const __nv_bfloat16* __restrict__ v_pool,
    const unsigned int* __restrict__ block_table,
    __nv_bfloat16* __restrict__ out,
    unsigned long long h_q,
    unsigned long long h_kv,
    unsigned long long s_q,
    unsigned long long head_dim,
    unsigned long long block_size,
    unsigned long long num_pool_blocks,
    unsigned long long num_logical_blocks,
    unsigned long long start_pos
) {
    paged_gqa_attention_impl(
        q, k_pool, v_pool, block_table, out, h_q, h_kv, s_q, head_dim, block_size,
        num_pool_blocks, num_logical_blocks, start_pos
    );
}

// ---------------------------------------------------------------------------
// 4. Phase P06 Ragged Batched Paged KV Write (mixed chunked-prefill + decode):
//    Scatters packed k_src, v_src [H_kv, total_tokens, head_dim] into per-sequence
//    physical blocks via CSR (flat_block_tables, bt_offsets, bt_lens).
// ---------------------------------------------------------------------------
template <typename T>
__device__ void paged_kv_write_ragged_impl(
    const T* __restrict__ k_src,
    const T* __restrict__ v_src,
    T* __restrict__ k_pool,
    T* __restrict__ v_pool,
    const unsigned int* __restrict__ token_seq_ids,
    const unsigned int* __restrict__ token_positions,
    const unsigned int* __restrict__ flat_block_tables,
    const unsigned int* __restrict__ bt_offsets,
    const unsigned int* __restrict__ bt_lens,
    unsigned long long num_kv_heads,
    unsigned long long total_tokens,
    unsigned long long head_dim,
    unsigned long long block_size,
    unsigned long long num_pool_blocks,
    unsigned long long num_seqs,
    unsigned long long total_bt_entries
) {
    unsigned long long total = num_kv_heads * total_tokens * head_dim;
    unsigned long long idx =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x +
        (unsigned long long)threadIdx.x;
    if (idx >= total) {
        return;
    }

    unsigned long long d = idx % head_dim;
    unsigned long long tmp = idx / head_dim;
    unsigned long long t = tmp % total_tokens;
    unsigned long long hkv = tmp / total_tokens;

    unsigned long long seq_i = (unsigned long long)token_seq_ids[t];
    if (seq_i >= num_seqs) {
        return;
    }
    unsigned long long pos = (unsigned long long)token_positions[t];
    unsigned long long logical_blk = pos / block_size;
    unsigned long long blk_off = pos % block_size;

    unsigned long long bt_base = (unsigned long long)bt_offsets[seq_i];
    unsigned long long bt_len = (unsigned long long)bt_lens[seq_i];
    if (logical_blk >= bt_len || bt_base + logical_blk >= total_bt_entries) {
        return;
    }

    unsigned long long phys_blk = (unsigned long long)flat_block_tables[bt_base + logical_blk];
    if (phys_blk >= num_pool_blocks) {
        return;
    }

    unsigned long long dst_idx =
        (((phys_blk * num_kv_heads + hkv) * block_size) + blk_off) * head_dim + d;
    k_pool[dst_idx] = k_src[idx];
    v_pool[dst_idx] = v_src[idx];
}

extern "C" __global__ void ferrum_paged_kv_write_ragged_f32(
    const float* __restrict__ k_src,
    const float* __restrict__ v_src,
    float* __restrict__ k_pool,
    float* __restrict__ v_pool,
    const unsigned int* __restrict__ token_seq_ids,
    const unsigned int* __restrict__ token_positions,
    const unsigned int* __restrict__ flat_block_tables,
    const unsigned int* __restrict__ bt_offsets,
    const unsigned int* __restrict__ bt_lens,
    unsigned long long num_kv_heads,
    unsigned long long total_tokens,
    unsigned long long head_dim,
    unsigned long long block_size,
    unsigned long long num_pool_blocks,
    unsigned long long num_seqs,
    unsigned long long total_bt_entries
) {
    paged_kv_write_ragged_impl(
        k_src, v_src, k_pool, v_pool, token_seq_ids, token_positions, flat_block_tables,
        bt_offsets, bt_lens, num_kv_heads, total_tokens, head_dim, block_size,
        num_pool_blocks, num_seqs, total_bt_entries
    );
}

extern "C" __global__ void ferrum_paged_kv_write_ragged_f16(
    const __half* __restrict__ k_src,
    const __half* __restrict__ v_src,
    __half* __restrict__ k_pool,
    __half* __restrict__ v_pool,
    const unsigned int* __restrict__ token_seq_ids,
    const unsigned int* __restrict__ token_positions,
    const unsigned int* __restrict__ flat_block_tables,
    const unsigned int* __restrict__ bt_offsets,
    const unsigned int* __restrict__ bt_lens,
    unsigned long long num_kv_heads,
    unsigned long long total_tokens,
    unsigned long long head_dim,
    unsigned long long block_size,
    unsigned long long num_pool_blocks,
    unsigned long long num_seqs,
    unsigned long long total_bt_entries
) {
    paged_kv_write_ragged_impl(
        k_src, v_src, k_pool, v_pool, token_seq_ids, token_positions, flat_block_tables,
        bt_offsets, bt_lens, num_kv_heads, total_tokens, head_dim, block_size,
        num_pool_blocks, num_seqs, total_bt_entries
    );
}

extern "C" __global__ void ferrum_paged_kv_write_ragged_bf16(
    const __nv_bfloat16* __restrict__ k_src,
    const __nv_bfloat16* __restrict__ v_src,
    __nv_bfloat16* __restrict__ k_pool,
    __nv_bfloat16* __restrict__ v_pool,
    const unsigned int* __restrict__ token_seq_ids,
    const unsigned int* __restrict__ token_positions,
    const unsigned int* __restrict__ flat_block_tables,
    const unsigned int* __restrict__ bt_offsets,
    const unsigned int* __restrict__ bt_lens,
    unsigned long long num_kv_heads,
    unsigned long long total_tokens,
    unsigned long long head_dim,
    unsigned long long block_size,
    unsigned long long num_pool_blocks,
    unsigned long long num_seqs,
    unsigned long long total_bt_entries
) {
    paged_kv_write_ragged_impl(
        k_src, v_src, k_pool, v_pool, token_seq_ids, token_positions, flat_block_tables,
        bt_offsets, bt_lens, num_kv_heads, total_tokens, head_dim, block_size,
        num_pool_blocks, num_seqs, total_bt_entries
    );
}

// ---------------------------------------------------------------------------
// 5. Phase P06 Ragged Batched Tiled Online-Softmax Paged Causal GQA Attention
//    Q:                 [H_q, total_tokens, D]
//    K_pool / V_pool:   [num_pool_blocks, H_kv, block_size, D]
//    token_seq_ids:     [total_tokens] (u32 sequence index 0..num_seqs)
//    token_positions:   [total_tokens] (u32 logical position; attended_len = pos + 1)
//    flat_block_tables: CSR packed physical block IDs across active sequences
//    Out:               [total_tokens, H_q * D]
//    Grid:              (total_tokens, H_q, 1), Block: (256, 1, 1)
//    Dynamic SMEM:      2 * head_dim * sizeof(float)
//    Static SMEM:       (256 * 3 + 32) * 4 = 3,200 bytes
// ---------------------------------------------------------------------------
template <typename T>
__device__ void paged_gqa_attention_ragged_impl(
    const T* __restrict__ q,
    const T* __restrict__ k_pool,
    const T* __restrict__ v_pool,
    const unsigned int* __restrict__ token_seq_ids,
    const unsigned int* __restrict__ token_positions,
    const unsigned int* __restrict__ flat_block_tables,
    const unsigned int* __restrict__ bt_offsets,
    const unsigned int* __restrict__ bt_lens,
    T* __restrict__ out,
    unsigned long long h_q,
    unsigned long long h_kv,
    unsigned long long total_tokens,
    unsigned long long head_dim,
    unsigned long long block_size,
    unsigned long long num_pool_blocks,
    unsigned long long num_seqs,
    unsigned long long total_bt_entries
) {
    unsigned long long t = (unsigned long long)blockIdx.x;
    unsigned long long hq = (unsigned long long)blockIdx.y;
    if (t >= total_tokens || hq >= h_q) {
        return;
    }

    unsigned long long seq_i = (unsigned long long)token_seq_ids[t];
    if (seq_i >= num_seqs) {
        return;
    }
    unsigned long long q_pos = (unsigned long long)token_positions[t];
    unsigned long long attended_len = q_pos + 1;
    unsigned long long bt_base = (unsigned long long)bt_offsets[seq_i];
    unsigned long long bt_len = (unsigned long long)bt_lens[seq_i];

    unsigned long long group_size = h_q / h_kv;
    unsigned long long hkv = hq / group_size;
    float scale = rsqrtf((float)head_dim);

    extern __shared__ float dyn_smem[];
    float* q_smem = dyn_smem;
    float* acc_smem = dyn_smem + head_dim;
    __shared__ float tile_scores[256];
    __shared__ unsigned int tile_phys_blocks[256];
    __shared__ unsigned int tile_block_offsets[256];
    __shared__ float reduce_smem[32];

    const T* q_vec = q + (hq * total_tokens + t) * head_dim;
    for (unsigned long long d = (unsigned long long)threadIdx.x; d < head_dim;
         d += (unsigned long long)blockDim.x) {
        q_smem[d] = pa_to_f32(q_vec[d]);
        acc_smem[d] = 0.0f;
    }
    __syncthreads();

    float m_prev = -INFINITY;
    float l_prev = 0.0f;

    for (unsigned long long k_start = 0; k_start < attended_len; k_start += 256) {
        unsigned long long remaining = attended_len - k_start;
        unsigned long long tile_len = remaining < 256 ? remaining : 256;

        float score = -INFINITY;
        if ((unsigned long long)threadIdx.x < tile_len) {
            unsigned long long k_pos = k_start + (unsigned long long)threadIdx.x;
            unsigned long long logical_blk = k_pos / block_size;
            unsigned long long blk_off = k_pos % block_size;
            unsigned int phys_blk =
                (logical_blk < bt_len && bt_base + logical_blk < total_bt_entries)
                    ? flat_block_tables[bt_base + logical_blk]
                    : (unsigned int)num_pool_blocks;
            tile_phys_blocks[threadIdx.x] = phys_blk;
            tile_block_offsets[threadIdx.x] = (unsigned int)blk_off;

            if ((unsigned long long)phys_blk < num_pool_blocks) {
                unsigned long long k_base =
                    ((((unsigned long long)phys_blk * h_kv + hkv) * block_size) + blk_off) *
                    head_dim;
                const T* k_vec = k_pool + k_base;
                float dot = 0.0f;
                for (unsigned long long d = 0; d < head_dim; ++d) {
                    dot += q_smem[d] * pa_to_f32(k_vec[d]);
                }
                score = dot * scale;
            }
            tile_scores[threadIdx.x] = score;
        }

        float m_tile = pa_block_reduce_max(score, reduce_smem);
        float m_new = fmaxf(m_prev, m_tile);
        float rescale_prev = (m_prev == -INFINITY) ? 0.0f : expf(m_prev - m_new);

        float p = 0.0f;
        if ((unsigned long long)threadIdx.x < tile_len) {
            p = expf(tile_scores[threadIdx.x] - m_new);
            tile_scores[threadIdx.x] = p;
        }
        float l_tile = pa_block_reduce_sum(p, reduce_smem);
        float l_new = l_prev * rescale_prev + l_tile;

        for (unsigned long long d = (unsigned long long)threadIdx.x; d < head_dim;
             d += (unsigned long long)blockDim.x) {
            float pv = 0.0f;
            for (unsigned long long j = 0; j < tile_len; ++j) {
                unsigned long long phys_blk = (unsigned long long)tile_phys_blocks[j];
                unsigned long long blk_off = (unsigned long long)tile_block_offsets[j];
                if (phys_blk < num_pool_blocks) {
                    unsigned long long v_idx =
                        (((phys_blk * h_kv + hkv) * block_size) + blk_off) * head_dim + d;
                    pv += tile_scores[j] * pa_to_f32(v_pool[v_idx]);
                }
            }
            acc_smem[d] = acc_smem[d] * rescale_prev + pv;
        }
        __syncthreads();

        m_prev = m_new;
        l_prev = l_new;
    }

    float inv_l = 1.0f / l_prev;
    T* out_vec = out + (t * h_q + hq) * head_dim;
    for (unsigned long long d = (unsigned long long)threadIdx.x; d < head_dim;
         d += (unsigned long long)blockDim.x) {
        out_vec[d] = pa_from_f32<T>(acc_smem[d] * inv_l);
    }
}

extern "C" __global__ void ferrum_paged_gqa_attention_ragged_f32(
    const float* __restrict__ q,
    const float* __restrict__ k_pool,
    const float* __restrict__ v_pool,
    const unsigned int* __restrict__ token_seq_ids,
    const unsigned int* __restrict__ token_positions,
    const unsigned int* __restrict__ flat_block_tables,
    const unsigned int* __restrict__ bt_offsets,
    const unsigned int* __restrict__ bt_lens,
    float* __restrict__ out,
    unsigned long long h_q,
    unsigned long long h_kv,
    unsigned long long total_tokens,
    unsigned long long head_dim,
    unsigned long long block_size,
    unsigned long long num_pool_blocks,
    unsigned long long num_seqs,
    unsigned long long total_bt_entries
) {
    paged_gqa_attention_ragged_impl(
        q, k_pool, v_pool, token_seq_ids, token_positions, flat_block_tables, bt_offsets,
        bt_lens, out, h_q, h_kv, total_tokens, head_dim, block_size, num_pool_blocks,
        num_seqs, total_bt_entries
    );
}

extern "C" __global__ void ferrum_paged_gqa_attention_ragged_f16(
    const __half* __restrict__ q,
    const __half* __restrict__ k_pool,
    const __half* __restrict__ v_pool,
    const unsigned int* __restrict__ token_seq_ids,
    const unsigned int* __restrict__ token_positions,
    const unsigned int* __restrict__ flat_block_tables,
    const unsigned int* __restrict__ bt_offsets,
    const unsigned int* __restrict__ bt_lens,
    __half* __restrict__ out,
    unsigned long long h_q,
    unsigned long long h_kv,
    unsigned long long total_tokens,
    unsigned long long head_dim,
    unsigned long long block_size,
    unsigned long long num_pool_blocks,
    unsigned long long num_seqs,
    unsigned long long total_bt_entries
) {
    paged_gqa_attention_ragged_impl(
        q, k_pool, v_pool, token_seq_ids, token_positions, flat_block_tables, bt_offsets,
        bt_lens, out, h_q, h_kv, total_tokens, head_dim, block_size, num_pool_blocks,
        num_seqs, total_bt_entries
    );
}

extern "C" __global__ void ferrum_paged_gqa_attention_ragged_bf16(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_pool,
    const __nv_bfloat16* __restrict__ v_pool,
    const unsigned int* __restrict__ token_seq_ids,
    const unsigned int* __restrict__ token_positions,
    const unsigned int* __restrict__ flat_block_tables,
    const unsigned int* __restrict__ bt_offsets,
    const unsigned int* __restrict__ bt_lens,
    __nv_bfloat16* __restrict__ out,
    unsigned long long h_q,
    unsigned long long h_kv,
    unsigned long long total_tokens,
    unsigned long long head_dim,
    unsigned long long block_size,
    unsigned long long num_pool_blocks,
    unsigned long long num_seqs,
    unsigned long long total_bt_entries
) {
    paged_gqa_attention_ragged_impl(
        q, k_pool, v_pool, token_seq_ids, token_positions, flat_block_tables, bt_offsets,
        bt_lens, out, h_q, h_kv, total_tokens, head_dim, block_size, num_pool_blocks,
        num_seqs, total_bt_entries
    );
}

// ---------------------------------------------------------------------------
// 6. Selective Row Gather for Batched LM Head:
//    dst[i, c] = src[row_indices[i], c] for i in 0..num_indices, c in 0..cols.
// ---------------------------------------------------------------------------
template <typename T>
__device__ void gather_rows_impl(
    const T* __restrict__ src,
    const unsigned int* __restrict__ row_indices,
    T* __restrict__ dst,
    unsigned long long total_rows,
    unsigned long long num_indices,
    unsigned long long cols
) {
    unsigned long long total = num_indices * cols;
    unsigned long long idx =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x +
        (unsigned long long)threadIdx.x;
    if (idx >= total) {
        return;
    }
    unsigned long long out_row = idx / cols;
    unsigned long long c = idx % cols;
    unsigned long long src_row = (unsigned long long)row_indices[out_row];
    if (src_row < total_rows) {
        dst[idx] = src[src_row * cols + c];
    }
}

extern "C" __global__ void ferrum_gather_rows_f32(
    const float* __restrict__ src,
    const unsigned int* __restrict__ row_indices,
    float* __restrict__ dst,
    unsigned long long total_rows,
    unsigned long long num_indices,
    unsigned long long cols
) {
    gather_rows_impl(src, row_indices, dst, total_rows, num_indices, cols);
}

extern "C" __global__ void ferrum_gather_rows_f16(
    const __half* __restrict__ src,
    const unsigned int* __restrict__ row_indices,
    __half* __restrict__ dst,
    unsigned long long total_rows,
    unsigned long long num_indices,
    unsigned long long cols
) {
    gather_rows_impl(src, row_indices, dst, total_rows, num_indices, cols);
}

extern "C" __global__ void ferrum_gather_rows_bf16(
    const __nv_bfloat16* __restrict__ src,
    const unsigned int* __restrict__ row_indices,
    __nv_bfloat16* __restrict__ dst,
    unsigned long long total_rows,
    unsigned long long num_indices,
    unsigned long long cols
) {
    gather_rows_impl(src, row_indices, dst, total_rows, num_indices, cols);
}
