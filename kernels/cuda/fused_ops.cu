// FERRUM Phase P07-T02 Fused Transformer CUDA C++ kernels (FP32, FP16, BF16 storage
// with FP32 accumulation).
//
// Targets the exact bottlenecks diagnosed in P07-T01 Nsight Systems profiling:
//   1. `ferrum_fused_add_rms_norm_*`: merges residual add + RMSNorm into ONE launch,
//      saving 48 kernel launches/step and 33% hidden-state DRAM traffic.
//   2. `ferrum_fused_q_bias_rope_*`: merges Q bias + SHD->HSD transpose + fast FP32
//      RoPE (`expf` + `sincosf`), eliminating the 1/64-rate FP64 `pow`/`cos`/`sin`
//      bottleneck (12.5% of baseline GPU time) and cutting 3 launches -> 1.
//   3. `ferrum_fused_kv_bias_rope_paged_write_ragged_*`: merges K/V bias + transpose
//      + fast FP32 K-RoPE + ragged CSR paged KV scatter into ONE launch (6 launches -> 1),
//      honoring `seq_i >= num_seqs` as a no-op for P07-T03 CUDA Graph padding slots.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>

__device__ __forceinline__ float fo_to_f32(float x) { return x; }
__device__ __forceinline__ float fo_to_f32(__half x) { return __half2float(x); }
__device__ __forceinline__ float fo_to_f32(__nv_bfloat16 x) { return __bfloat162float(x); }

template <typename T>
__device__ __forceinline__ T fo_from_f32(float x);

template <>
__device__ __forceinline__ float fo_from_f32<float>(float x) {
    return x;
}

template <>
__device__ __forceinline__ __half fo_from_f32<__half>(float x) {
    return __float2half_rn(x);
}

template <>
__device__ __forceinline__ __nv_bfloat16 fo_from_f32<__nv_bfloat16>(float x) {
    return __float2bfloat16_rn(x);
}

__device__ __forceinline__ float fo_warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float fo_block_reduce_sum(float val, float* smem) {
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    int num_warps = blockDim.x >> 5;

    val = fo_warp_reduce_sum(val);
    if (lane == 0) {
        smem[warp_id] = val;
    }
    __syncthreads();

    if (warp_id == 0) {
        float warp_val = (lane < num_warps) ? smem[lane] : 0.0f;
        warp_val = fo_warp_reduce_sum(warp_val);
        if (lane == 0) {
            smem[0] = warp_val;
        }
    }
    __syncthreads();

    float total = smem[0];
    __syncthreads();
    return total;
}

// ---------------------------------------------------------------------------
// 1. Fused Residual Add + RMSNorm:
//      h[row, col] += residual[row, col]
//      norm_out[row, col] = rms_norm(h[row, :]) * weight[col]
//    Grid: (rows, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
template <typename T>
__device__ void fused_add_rms_norm_impl(
    T* __restrict__ h,
    const T* __restrict__ residual,
    const T* __restrict__ weight,
    T* __restrict__ norm_out,
    unsigned long long rows,
    unsigned long long hidden,
    float eps
) {
    unsigned long long row = (unsigned long long)blockIdx.x;
    if (row >= rows) {
        return;
    }

    __shared__ float smem[32];
    T* h_row = h + row * hidden;
    const T* res_row = residual + row * hidden;
    T* out_row = norm_out + row * hidden;

    // Cache up to 8 updated FP32 elements per thread in registers (covers hidden <= 2048
    // at blockDim.x = 256 with zero second-pass global reads of `h`).
    float reg_vals[8];
    float local_sq = 0.0f;
    unsigned int slot = 0;
    for (unsigned long long col = (unsigned long long)threadIdx.x; col < hidden;
         col += (unsigned long long)blockDim.x) {
        float updated = fo_to_f32(h_row[col]) + fo_to_f32(res_row[col]);
        h_row[col] = fo_from_f32<T>(updated);
        if (slot < 8u) {
            reg_vals[slot] = updated;
        }
        local_sq += updated * updated;
        ++slot;
    }

    float sum_sq = fo_block_reduce_sum(local_sq, smem);
    float inv_rms = rsqrtf(sum_sq / (float)hidden + eps);

    slot = 0;
    for (unsigned long long col = (unsigned long long)threadIdx.x; col < hidden;
         col += (unsigned long long)blockDim.x) {
        float val = (slot < 8u) ? reg_vals[slot] : fo_to_f32(h_row[col]);
        out_row[col] = fo_from_f32<T>(val * inv_rms * fo_to_f32(weight[col]));
        ++slot;
    }
}

extern "C" __global__ void ferrum_fused_add_rms_norm_f32(
    float* __restrict__ h,
    const float* __restrict__ residual,
    const float* __restrict__ weight,
    float* __restrict__ norm_out,
    unsigned long long rows,
    unsigned long long hidden,
    float eps
) {
    fused_add_rms_norm_impl(h, residual, weight, norm_out, rows, hidden, eps);
}

extern "C" __global__ void ferrum_fused_add_rms_norm_f16(
    __half* __restrict__ h,
    const __half* __restrict__ residual,
    const __half* __restrict__ weight,
    __half* __restrict__ norm_out,
    unsigned long long rows,
    unsigned long long hidden,
    float eps
) {
    fused_add_rms_norm_impl(h, residual, weight, norm_out, rows, hidden, eps);
}

extern "C" __global__ void ferrum_fused_add_rms_norm_bf16(
    __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ norm_out,
    unsigned long long rows,
    unsigned long long hidden,
    float eps
) {
    fused_add_rms_norm_impl(h, residual, weight, norm_out, rows, hidden, eps);
}

// ---------------------------------------------------------------------------
// 2. Fused Q Bias + SHD->HSD Transpose + Fast FP32 Half-Split RoPE:
//    q_shd:  [total_tokens, h_q, head_dim]
//    q_bias: [h_q * head_dim] (nullable for bias-free models)
//    q_rot:  [h_q, total_tokens, head_dim]
// ---------------------------------------------------------------------------
template <typename T>
__device__ void fused_q_bias_rope_impl(
    const T* __restrict__ q_shd,
    const T* __restrict__ q_bias,
    const unsigned int* __restrict__ positions,
    T* __restrict__ q_rot,
    unsigned long long total_tokens,
    unsigned long long h_q,
    unsigned long long head_dim,
    float log_rope_theta
) {
    unsigned long long half = head_dim >> 1;
    unsigned long long total_pairs = total_tokens * h_q * half;
    unsigned long long idx =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x +
        (unsigned long long)threadIdx.x;
    if (idx >= total_pairs) {
        return;
    }

    unsigned long long pair_i = idx % half;
    unsigned long long tmp = idx / half;
    unsigned long long hq = tmp % h_q;
    unsigned long long t = tmp / h_q;

    unsigned long long in_base = (t * h_q + hq) * head_dim;
    unsigned long long out_base = (hq * total_tokens + t) * head_dim;
    unsigned long long bias_base = hq * head_dim;

    float x0 = fo_to_f32(q_shd[in_base + pair_i]);
    float x1 = fo_to_f32(q_shd[in_base + half + pair_i]);
    if (q_bias != nullptr) {
        x0 += fo_to_f32(q_bias[bias_base + pair_i]);
        x1 += fo_to_f32(q_bias[bias_base + half + pair_i]);
    }

    // Fast FP32 inv_freq + sincosf avoids 1/64-rate FP64 pow/cos/sin on consumer GPUs.
    float inv_freq = expf((-2.0f * (float)pair_i / (float)head_dim) * log_rope_theta);
    float angle = (float)positions[t] * inv_freq;
    float sn = 0.0f;
    float c = 1.0f;
    sincosf(angle, &sn, &c);

    q_rot[out_base + pair_i] = fo_from_f32<T>(x0 * c - x1 * sn);
    q_rot[out_base + half + pair_i] = fo_from_f32<T>(x1 * c + x0 * sn);
}

extern "C" __global__ void ferrum_fused_q_bias_rope_f32(
    const float* __restrict__ q_shd,
    const float* __restrict__ q_bias,
    const unsigned int* __restrict__ positions,
    float* __restrict__ q_rot,
    unsigned long long total_tokens,
    unsigned long long h_q,
    unsigned long long head_dim,
    float log_rope_theta
) {
    fused_q_bias_rope_impl(
        q_shd, q_bias, positions, q_rot, total_tokens, h_q, head_dim, log_rope_theta
    );
}

extern "C" __global__ void ferrum_fused_q_bias_rope_f16(
    const __half* __restrict__ q_shd,
    const __half* __restrict__ q_bias,
    const unsigned int* __restrict__ positions,
    __half* __restrict__ q_rot,
    unsigned long long total_tokens,
    unsigned long long h_q,
    unsigned long long head_dim,
    float log_rope_theta
) {
    fused_q_bias_rope_impl(
        q_shd, q_bias, positions, q_rot, total_tokens, h_q, head_dim, log_rope_theta
    );
}

extern "C" __global__ void ferrum_fused_q_bias_rope_bf16(
    const __nv_bfloat16* __restrict__ q_shd,
    const __nv_bfloat16* __restrict__ q_bias,
    const unsigned int* __restrict__ positions,
    __nv_bfloat16* __restrict__ q_rot,
    unsigned long long total_tokens,
    unsigned long long h_q,
    unsigned long long head_dim,
    float log_rope_theta
) {
    fused_q_bias_rope_impl(
        q_shd, q_bias, positions, q_rot, total_tokens, h_q, head_dim, log_rope_theta
    );
}

// ---------------------------------------------------------------------------
// 3. Fused K/V Bias + Fast FP32 K-RoPE + Ragged CSR Paged KV Pool Scatter:
//    Replaces 6 separate launches per layer (K bias, V bias, K transpose,
//    V transpose, K RoPE, paged_kv_write_ragged) with ONE coalesced kernel!
//    Padding tokens with `token_seq_ids[t] >= num_seqs` exit safely without
//    touching `k_pool` or `v_pool` (required for P07-T03 CUDA Graph buckets).
// ---------------------------------------------------------------------------
template <typename T>
__device__ void fused_kv_bias_rope_paged_write_ragged_impl(
    const T* __restrict__ k_shd,
    const T* __restrict__ k_bias,
    const T* __restrict__ v_shd,
    const T* __restrict__ v_bias,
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
    unsigned long long total_bt_entries,
    float log_rope_theta
) {
    unsigned long long half = head_dim >> 1;
    unsigned long long total_pairs = total_tokens * num_kv_heads * half;
    unsigned long long idx =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x +
        (unsigned long long)threadIdx.x;
    if (idx >= total_pairs) {
        return;
    }

    unsigned long long pair_i = idx % half;
    unsigned long long tmp = idx / half;
    unsigned long long hkv = tmp % num_kv_heads;
    unsigned long long t = tmp / num_kv_heads;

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

    unsigned long long in_base = (t * num_kv_heads + hkv) * head_dim;
    unsigned long long bias_base = hkv * head_dim;
    unsigned long long dst_base =
        (((phys_blk * num_kv_heads + hkv) * block_size) + blk_off) * head_dim;

    float k0 = fo_to_f32(k_shd[in_base + pair_i]);
    float k1 = fo_to_f32(k_shd[in_base + half + pair_i]);
    if (k_bias != nullptr) {
        k0 += fo_to_f32(k_bias[bias_base + pair_i]);
        k1 += fo_to_f32(k_bias[bias_base + half + pair_i]);
    }

    float inv_freq = expf((-2.0f * (float)pair_i / (float)head_dim) * log_rope_theta);
    float angle = (float)pos * inv_freq;
    float sn = 0.0f;
    float c = 1.0f;
    sincosf(angle, &sn, &c);

    k_pool[dst_base + pair_i] = fo_from_f32<T>(k0 * c - k1 * sn);
    k_pool[dst_base + half + pair_i] = fo_from_f32<T>(k1 * c + k0 * sn);

    float v0 = fo_to_f32(v_shd[in_base + pair_i]);
    float v1 = fo_to_f32(v_shd[in_base + half + pair_i]);
    if (v_bias != nullptr) {
        v0 += fo_to_f32(v_bias[bias_base + pair_i]);
        v1 += fo_to_f32(v_bias[bias_base + half + pair_i]);
    }
    v_pool[dst_base + pair_i] = fo_from_f32<T>(v0);
    v_pool[dst_base + half + pair_i] = fo_from_f32<T>(v1);
}

extern "C" __global__ void ferrum_fused_kv_bias_rope_paged_write_ragged_f32(
    const float* __restrict__ k_shd,
    const float* __restrict__ k_bias,
    const float* __restrict__ v_shd,
    const float* __restrict__ v_bias,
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
    unsigned long long total_bt_entries,
    float log_rope_theta
) {
    fused_kv_bias_rope_paged_write_ragged_impl(
        k_shd, k_bias, v_shd, v_bias, k_pool, v_pool, token_seq_ids, token_positions,
        flat_block_tables, bt_offsets, bt_lens, num_kv_heads, total_tokens, head_dim,
        block_size, num_pool_blocks, num_seqs, total_bt_entries, log_rope_theta
    );
}

extern "C" __global__ void ferrum_fused_kv_bias_rope_paged_write_ragged_f16(
    const __half* __restrict__ k_shd,
    const __half* __restrict__ k_bias,
    const __half* __restrict__ v_shd,
    const __half* __restrict__ v_bias,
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
    unsigned long long total_bt_entries,
    float log_rope_theta
) {
    fused_kv_bias_rope_paged_write_ragged_impl(
        k_shd, k_bias, v_shd, v_bias, k_pool, v_pool, token_seq_ids, token_positions,
        flat_block_tables, bt_offsets, bt_lens, num_kv_heads, total_tokens, head_dim,
        block_size, num_pool_blocks, num_seqs, total_bt_entries, log_rope_theta
    );
}

extern "C" __global__ void ferrum_fused_kv_bias_rope_paged_write_ragged_bf16(
    const __nv_bfloat16* __restrict__ k_shd,
    const __nv_bfloat16* __restrict__ k_bias,
    const __nv_bfloat16* __restrict__ v_shd,
    const __nv_bfloat16* __restrict__ v_bias,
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
    unsigned long long total_bt_entries,
    float log_rope_theta
) {
    fused_kv_bias_rope_paged_write_ragged_impl(
        k_shd, k_bias, v_shd, v_bias, k_pool, v_pool, token_seq_ids, token_positions,
        flat_block_tables, bt_offsets, bt_lens, num_kv_heads, total_tokens, head_dim,
        block_size, num_pool_blocks, num_seqs, total_bt_entries, log_rope_theta
    );
}
