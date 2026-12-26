// FERRUM Phase P03 Transformer CUDA C++ kernels (FP32, FP16, BF16 with FP32 accumulation).
//
// Design invariants:
//   - Every reduction, norm, dot product, softmax, SiLU, bias add, residual add,
//     and RoPE angle runs in FP32 (or FP64 for RoPE trig), even when storage is FP16/BF16.
//   - Every shared-memory reduction uses three uniform `__syncthreads()` barriers so
//     back-to-back reductions inside loops have ZERO racecheck hazards.
//   - `ferrum_causal_gqa_attention_*` uses tiled online softmax (TILE_K = 256) with
//     dynamic shared memory `2 * head_dim * sizeof(float)`, requiring O(1) extra VRAM
//     for arbitrary context lengths.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>

__device__ __forceinline__ float to_f32(float x) { return x; }
__device__ __forceinline__ float to_f32(__half x) { return __half2float(x); }
__device__ __forceinline__ float to_f32(__nv_bfloat16 x) { return __bfloat162float(x); }

template <typename T>
__device__ __forceinline__ T from_f32(float x);

template <>
__device__ __forceinline__ float from_f32<float>(float x) {
    return x;
}

template <>
__device__ __forceinline__ __half from_f32<__half>(float x) {
    return __float2half_rn(x);
}

template <>
__device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float x) {
    return __float2bfloat16_rn(x);
}

__device__ __forceinline__ float tf_warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float tf_warp_reduce_max(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xffffffffu, val, offset));
    }
    return val;
}

__device__ __forceinline__ float tf_block_reduce_sum(float val, float* smem) {
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    int num_warps = blockDim.x >> 5;

    val = tf_warp_reduce_sum(val);
    if (lane == 0) {
        smem[warp_id] = val;
    }
    __syncthreads();

    if (warp_id == 0) {
        float warp_val = (lane < num_warps) ? smem[lane] : 0.0f;
        warp_val = tf_warp_reduce_sum(warp_val);
        if (lane == 0) {
            smem[0] = warp_val;
        }
    }
    __syncthreads();

    float total = smem[0];
    __syncthreads();
    return total;
}

__device__ __forceinline__ float tf_block_reduce_max(float val, float* smem) {
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    int num_warps = blockDim.x >> 5;

    val = tf_warp_reduce_max(val);
    if (lane == 0) {
        smem[warp_id] = val;
    }
    __syncthreads();

    if (warp_id == 0) {
        float warp_val = (lane < num_warps) ? smem[lane] : -INFINITY;
        warp_val = tf_warp_reduce_max(warp_val);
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
// 1. Token embedding lookup: out[s, h] = table[token_ids[s], h]
// ---------------------------------------------------------------------------
template <typename T>
__device__ void embedding_impl(
    const T* __restrict__ table,
    const unsigned int* __restrict__ token_ids,
    T* __restrict__ out,
    unsigned long long seq_len,
    unsigned long long hidden,
    unsigned long long vocab_size
) {
    unsigned long long total = seq_len * hidden;
    unsigned long long idx =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x +
        (unsigned long long)threadIdx.x;
    if (idx >= total) {
        return;
    }
    unsigned long long s = idx / hidden;
    unsigned long long h = idx % hidden;
    unsigned long long tok = (unsigned long long)token_ids[s];
    if (tok < vocab_size) {
        out[idx] = table[tok * hidden + h];
    }
}

extern "C" __global__ void ferrum_embedding_f32(
    const float* __restrict__ table,
    const unsigned int* __restrict__ token_ids,
    float* __restrict__ out,
    unsigned long long seq_len,
    unsigned long long hidden,
    unsigned long long vocab_size
) {
    embedding_impl(table, token_ids, out, seq_len, hidden, vocab_size);
}

extern "C" __global__ void ferrum_embedding_f16(
    const __half* __restrict__ table,
    const unsigned int* __restrict__ token_ids,
    __half* __restrict__ out,
    unsigned long long seq_len,
    unsigned long long hidden,
    unsigned long long vocab_size
) {
    embedding_impl(table, token_ids, out, seq_len, hidden, vocab_size);
}

extern "C" __global__ void ferrum_embedding_bf16(
    const __nv_bfloat16* __restrict__ table,
    const unsigned int* __restrict__ token_ids,
    __nv_bfloat16* __restrict__ out,
    unsigned long long seq_len,
    unsigned long long hidden,
    unsigned long long vocab_size
) {
    embedding_impl(table, token_ids, out, seq_len, hidden, vocab_size);
}

// ---------------------------------------------------------------------------
// 2. Broadcast 1-D bias addition in-place: data[row, col] += bias[col]
// ---------------------------------------------------------------------------
template <typename T>
__device__ void add_bias_inplace_impl(
    T* __restrict__ data,
    const T* __restrict__ bias,
    unsigned long long rows,
    unsigned long long cols
) {
    unsigned long long total = rows * cols;
    unsigned long long idx =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x +
        (unsigned long long)threadIdx.x;
    if (idx >= total) {
        return;
    }
    unsigned long long col = idx % cols;
    data[idx] = from_f32<T>(to_f32(data[idx]) + to_f32(bias[col]));
}

extern "C" __global__ void ferrum_add_bias_inplace_f32(
    float* __restrict__ data,
    const float* __restrict__ bias,
    unsigned long long rows,
    unsigned long long cols
) {
    add_bias_inplace_impl(data, bias, rows, cols);
}

extern "C" __global__ void ferrum_add_bias_inplace_f16(
    __half* __restrict__ data,
    const __half* __restrict__ bias,
    unsigned long long rows,
    unsigned long long cols
) {
    add_bias_inplace_impl(data, bias, rows, cols);
}

extern "C" __global__ void ferrum_add_bias_inplace_bf16(
    __nv_bfloat16* __restrict__ data,
    const __nv_bfloat16* __restrict__ bias,
    unsigned long long rows,
    unsigned long long cols
) {
    add_bias_inplace_impl(data, bias, rows, cols);
}

// ---------------------------------------------------------------------------
// 3. In-place residual addition: dst[i] += rhs[i]
// ---------------------------------------------------------------------------
template <typename T>
__device__ void add_inplace_impl(
    T* __restrict__ dst,
    const T* __restrict__ rhs,
    unsigned long long n
) {
    unsigned long long idx =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x +
        (unsigned long long)threadIdx.x;
    if (idx < n) {
        dst[idx] = from_f32<T>(to_f32(dst[idx]) + to_f32(rhs[idx]));
    }
}

extern "C" __global__ void ferrum_add_inplace_f32(
    float* __restrict__ dst,
    const float* __restrict__ rhs,
    unsigned long long n
) {
    add_inplace_impl(dst, rhs, n);
}

extern "C" __global__ void ferrum_add_inplace_f16(
    __half* __restrict__ dst,
    const __half* __restrict__ rhs,
    unsigned long long n
) {
    add_inplace_impl(dst, rhs, n);
}

extern "C" __global__ void ferrum_add_inplace_bf16(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ rhs,
    unsigned long long n
) {
    add_inplace_impl(dst, rhs, n);
}

// ---------------------------------------------------------------------------
// 4. Fused SwiGLU (`silu(gate) * up`) for FP16 and BF16 (FP32 in elementwise.cu)
// ---------------------------------------------------------------------------
template <typename T>
__device__ void silu_mul_impl(
    const T* __restrict__ gate,
    const T* __restrict__ up,
    T* __restrict__ out,
    unsigned long long n
) {
    unsigned long long idx =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x +
        (unsigned long long)threadIdx.x;
    if (idx < n) {
        float g = to_f32(gate[idx]);
        float silu_g = g / (1.0f + expf(-g));
        out[idx] = from_f32<T>(silu_g * to_f32(up[idx]));
    }
}

extern "C" __global__ void ferrum_silu_mul_f16(
    const __half* __restrict__ gate,
    const __half* __restrict__ up,
    __half* __restrict__ out,
    unsigned long long n
) {
    silu_mul_impl(gate, up, out, n);
}

extern "C" __global__ void ferrum_silu_mul_bf16(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    unsigned long long n
) {
    silu_mul_impl(gate, up, out, n);
}

// ---------------------------------------------------------------------------
// 5. RMSNorm for FP16 and BF16 with FP32 variance accumulation (FP32 in reductions.cu)
// ---------------------------------------------------------------------------
template <typename T>
__device__ void rms_norm_impl(
    const T* __restrict__ x,
    const T* __restrict__ weight,
    T* __restrict__ out,
    unsigned long long rows,
    unsigned long long hidden,
    float eps
) {
    unsigned long long row = (unsigned long long)blockIdx.x;
    if (row >= rows) {
        return;
    }
    __shared__ float smem[32];
    const T* x_row = x + row * hidden;
    T* out_row = out + row * hidden;

    float local_sq = 0.0f;
    for (unsigned long long col = (unsigned long long)threadIdx.x; col < hidden;
         col += (unsigned long long)blockDim.x) {
        float v = to_f32(x_row[col]);
        local_sq += v * v;
    }
    float sum_sq = tf_block_reduce_sum(local_sq, smem);
    float inv_rms = rsqrtf(sum_sq / (float)hidden + eps);

    for (unsigned long long col = (unsigned long long)threadIdx.x; col < hidden;
         col += (unsigned long long)blockDim.x) {
        out_row[col] = from_f32<T>(to_f32(x_row[col]) * inv_rms * to_f32(weight[col]));
    }
}

extern "C" __global__ void ferrum_rms_norm_f16(
    const __half* __restrict__ x,
    const __half* __restrict__ weight,
    __half* __restrict__ out,
    unsigned long long rows,
    unsigned long long hidden,
    float eps
) {
    rms_norm_impl(x, weight, out, rows, hidden, eps);
}

extern "C" __global__ void ferrum_rms_norm_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    unsigned long long rows,
    unsigned long long hidden,
    float eps
) {
    rms_norm_impl(x, weight, out, rows, hidden, eps);
}

// ---------------------------------------------------------------------------
// 6. Half-split RoPE for FP16 and BF16 with FP64 angle precision (FP32 in rope.cu)
// ---------------------------------------------------------------------------
template <typename T>
__device__ void rope_impl(
    const T* __restrict__ x,
    const unsigned int* __restrict__ positions,
    T* __restrict__ out,
    unsigned long long batch,
    unsigned long long heads,
    unsigned long long seq_len,
    unsigned long long head_dim,
    float rope_theta
) {
    unsigned long long half = head_dim >> 1;
    unsigned long long total_pairs = batch * heads * seq_len * half;
    unsigned long long idx =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x +
        (unsigned long long)threadIdx.x;

    if (idx >= total_pairs) {
        return;
    }

    unsigned long long pair_i = idx % half;
    unsigned long long tmp = idx / half;
    unsigned long long s = tmp % seq_len;
    unsigned long long bh = tmp / seq_len;
    unsigned long long base = (bh * seq_len + s) * head_dim;

    double inv_freq = pow((double)rope_theta, -2.0 * (double)pair_i / (double)head_dim);
    double angle = (double)positions[s] * inv_freq;
    float c = (float)cos(angle);
    float sn = (float)sin(angle);

    float x0 = to_f32(x[base + pair_i]);
    float x1 = to_f32(x[base + half + pair_i]);
    out[base + pair_i] = from_f32<T>(x0 * c - x1 * sn);
    out[base + half + pair_i] = from_f32<T>(x1 * c + x0 * sn);
}

extern "C" __global__ void ferrum_rope_f16(
    const __half* __restrict__ x,
    const unsigned int* __restrict__ positions,
    __half* __restrict__ out,
    unsigned long long batch,
    unsigned long long heads,
    unsigned long long seq_len,
    unsigned long long head_dim,
    float rope_theta
) {
    rope_impl(x, positions, out, batch, heads, seq_len, head_dim, rope_theta);
}

extern "C" __global__ void ferrum_rope_bf16(
    const __nv_bfloat16* __restrict__ x,
    const unsigned int* __restrict__ positions,
    __nv_bfloat16* __restrict__ out,
    unsigned long long batch,
    unsigned long long heads,
    unsigned long long seq_len,
    unsigned long long head_dim,
    float rope_theta
) {
    rope_impl(x, positions, out, batch, heads, seq_len, head_dim, rope_theta);
}

// ---------------------------------------------------------------------------
// 7. Head split transpose: [S, H, D] -> [H, S, D]
// ---------------------------------------------------------------------------
template <typename T>
__device__ void transpose_shd_to_hsd_impl(
    const T* __restrict__ src,
    T* __restrict__ dst,
    unsigned long long seq_len,
    unsigned long long heads,
    unsigned long long head_dim
) {
    unsigned long long total = seq_len * heads * head_dim;
    unsigned long long idx =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x +
        (unsigned long long)threadIdx.x;
    if (idx >= total) {
        return;
    }
    unsigned long long d = idx % head_dim;
    unsigned long long tmp = idx / head_dim;
    unsigned long long s = tmp % seq_len;
    unsigned long long h = tmp / seq_len;

    unsigned long long src_idx = (s * heads + h) * head_dim + d;
    dst[idx] = src[src_idx];
}

extern "C" __global__ void ferrum_transpose_shd_to_hsd_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    unsigned long long seq_len,
    unsigned long long heads,
    unsigned long long head_dim
) {
    transpose_shd_to_hsd_impl(src, dst, seq_len, heads, head_dim);
}

extern "C" __global__ void ferrum_transpose_shd_to_hsd_f16(
    const __half* __restrict__ src,
    __half* __restrict__ dst,
    unsigned long long seq_len,
    unsigned long long heads,
    unsigned long long head_dim
) {
    transpose_shd_to_hsd_impl(src, dst, seq_len, heads, head_dim);
}

extern "C" __global__ void ferrum_transpose_shd_to_hsd_bf16(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    unsigned long long seq_len,
    unsigned long long heads,
    unsigned long long head_dim
) {
    transpose_shd_to_hsd_impl(src, dst, seq_len, heads, head_dim);
}

// ---------------------------------------------------------------------------
// 8. Contiguous KV cache append:
//    src K, V: [H_kv, S_new, D] -> cache K, V: [H_kv, max_seq_len, D] at start_pos
// ---------------------------------------------------------------------------
template <typename T>
__device__ void kv_cache_append_impl(
    const T* __restrict__ k_src,
    const T* __restrict__ v_src,
    T* __restrict__ k_cache,
    T* __restrict__ v_cache,
    unsigned long long num_kv_heads,
    unsigned long long seq_len,
    unsigned long long head_dim,
    unsigned long long max_seq_len,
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
    unsigned long long h = tmp / seq_len;

    unsigned long long dst_idx = (h * max_seq_len + (start_pos + s)) * head_dim + d;
    k_cache[dst_idx] = k_src[idx];
    v_cache[dst_idx] = v_src[idx];
}

extern "C" __global__ void ferrum_kv_cache_append_f32(
    const float* __restrict__ k_src,
    const float* __restrict__ v_src,
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    unsigned long long num_kv_heads,
    unsigned long long seq_len,
    unsigned long long head_dim,
    unsigned long long max_seq_len,
    unsigned long long start_pos
) {
    kv_cache_append_impl(
        k_src, v_src, k_cache, v_cache, num_kv_heads, seq_len, head_dim, max_seq_len, start_pos
    );
}

extern "C" __global__ void ferrum_kv_cache_append_f16(
    const __half* __restrict__ k_src,
    const __half* __restrict__ v_src,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    unsigned long long num_kv_heads,
    unsigned long long seq_len,
    unsigned long long head_dim,
    unsigned long long max_seq_len,
    unsigned long long start_pos
) {
    kv_cache_append_impl(
        k_src, v_src, k_cache, v_cache, num_kv_heads, seq_len, head_dim, max_seq_len, start_pos
    );
}

extern "C" __global__ void ferrum_kv_cache_append_bf16(
    const __nv_bfloat16* __restrict__ k_src,
    const __nv_bfloat16* __restrict__ v_src,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    unsigned long long num_kv_heads,
    unsigned long long seq_len,
    unsigned long long head_dim,
    unsigned long long max_seq_len,
    unsigned long long start_pos
) {
    kv_cache_append_impl(
        k_src, v_src, k_cache, v_cache, num_kv_heads, seq_len, head_dim, max_seq_len, start_pos
    );
}

// ---------------------------------------------------------------------------
// 9. Tiled Online-Softmax Causal GQA Attention against Contiguous KV Cache
//    Q:       [H_q, S_q, D]
//    K_cache: [H_kv, max_seq_len, D]
//    V_cache: [H_kv, max_seq_len, D]
//    Out:     [S_q, H_q * D] (directly ready for O-projection without transpose)
//    Grid:    (S_q, H_q, 1), Block: (256, 1, 1)
//    Dynamic SMEM: 2 * head_dim * sizeof(float)
// ---------------------------------------------------------------------------
template <typename T>
__device__ void causal_gqa_attention_impl(
    const T* __restrict__ q,
    const T* __restrict__ k_cache,
    const T* __restrict__ v_cache,
    T* __restrict__ out,
    unsigned long long h_q,
    unsigned long long h_kv,
    unsigned long long s_q,
    unsigned long long head_dim,
    unsigned long long max_seq_len,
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
    __shared__ float reduce_smem[32];

    const T* q_vec = q + (hq * s_q + qi) * head_dim;
    const T* k_head = k_cache + (hkv * max_seq_len) * head_dim;
    const T* v_head = v_cache + (hkv * max_seq_len) * head_dim;

    for (unsigned long long d = (unsigned long long)threadIdx.x; d < head_dim;
         d += (unsigned long long)blockDim.x) {
        q_smem[d] = to_f32(q_vec[d]);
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
            const T* k_vec = k_head + (k_start + (unsigned long long)threadIdx.x) * head_dim;
            float dot = 0.0f;
            for (unsigned long long d = 0; d < head_dim; ++d) {
                dot += q_smem[d] * to_f32(k_vec[d]);
            }
            score = dot * scale;
            tile_scores[threadIdx.x] = score;
        }

        float m_tile = tf_block_reduce_max(score, reduce_smem);
        float m_new = fmaxf(m_prev, m_tile);
        float rescale_prev = (m_prev == -INFINITY) ? 0.0f : expf(m_prev - m_new);

        float p = 0.0f;
        if ((unsigned long long)threadIdx.x < tile_len) {
            p = expf(tile_scores[threadIdx.x] - m_new);
            tile_scores[threadIdx.x] = p;
        }
        float l_tile = tf_block_reduce_sum(p, reduce_smem);
        float l_new = l_prev * rescale_prev + l_tile;

        for (unsigned long long d = (unsigned long long)threadIdx.x; d < head_dim;
             d += (unsigned long long)blockDim.x) {
            float pv = 0.0f;
            for (unsigned long long j = 0; j < tile_len; ++j) {
                pv += tile_scores[j] * to_f32(v_head[(k_start + j) * head_dim + d]);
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
        out_vec[d] = from_f32<T>(acc_smem[d] * inv_l);
    }
}

extern "C" __global__ void ferrum_causal_gqa_attention_f32(
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    float* __restrict__ out,
    unsigned long long h_q,
    unsigned long long h_kv,
    unsigned long long s_q,
    unsigned long long head_dim,
    unsigned long long max_seq_len,
    unsigned long long start_pos
) {
    causal_gqa_attention_impl(
        q, k_cache, v_cache, out, h_q, h_kv, s_q, head_dim, max_seq_len, start_pos
    );
}

extern "C" __global__ void ferrum_causal_gqa_attention_f16(
    const __half* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    __half* __restrict__ out,
    unsigned long long h_q,
    unsigned long long h_kv,
    unsigned long long s_q,
    unsigned long long head_dim,
    unsigned long long max_seq_len,
    unsigned long long start_pos
) {
    causal_gqa_attention_impl(
        q, k_cache, v_cache, out, h_q, h_kv, s_q, head_dim, max_seq_len, start_pos
    );
}

extern "C" __global__ void ferrum_causal_gqa_attention_bf16(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ out,
    unsigned long long h_q,
    unsigned long long h_kv,
    unsigned long long s_q,
    unsigned long long head_dim,
    unsigned long long max_seq_len,
    unsigned long long start_pos
) {
    causal_gqa_attention_impl(
        q, k_cache, v_cache, out, h_q, h_kv, s_q, head_dim, max_seq_len, start_pos
    );
}

// ---------------------------------------------------------------------------
// 10. Copy one row [row_index, cols] out of [rows, cols] -> [cols]
//     (used to extract the last prompt token's hidden state before LM head)
// ---------------------------------------------------------------------------
template <typename T>
__device__ void slice_row_impl(
    const T* __restrict__ src,
    T* __restrict__ dst,
    unsigned long long row_index,
    unsigned long long cols
) {
    unsigned long long idx =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x +
        (unsigned long long)threadIdx.x;
    if (idx < cols) {
        dst[idx] = src[row_index * cols + idx];
    }
}

extern "C" __global__ void ferrum_slice_row_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    unsigned long long row_index,
    unsigned long long cols
) {
    slice_row_impl(src, dst, row_index, cols);
}

extern "C" __global__ void ferrum_slice_row_f16(
    const __half* __restrict__ src,
    __half* __restrict__ dst,
    unsigned long long row_index,
    unsigned long long cols
) {
    slice_row_impl(src, dst, row_index, cols);
}

extern "C" __global__ void ferrum_slice_row_bf16(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    unsigned long long row_index,
    unsigned long long cols
) {
    slice_row_impl(src, dst, row_index, cols);
}
