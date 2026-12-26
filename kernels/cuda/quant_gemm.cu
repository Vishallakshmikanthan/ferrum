// FERRUM Phase P08-T02: Fused Weight-Only Quantization Kernels (W8A16 & W4A16)
// and Coalesced Dequantization Kernels (for hybrid prefill & unfused baselines).
//
// Exact bit-level contracts matching `crates/ferrum-tensor/src/quant.rs`:
// - W8 per-row symmetric: `qweights[N, K]` (int8_t), `scales[N]` (float).
//   W_hat[n, k] = float(qweights[n * K + k]) * scales[n].
// - W4 groupwise symmetric: `packed[N, K/2]` (uint8_t), `scales[N, K/G]` (__half).
//   Low nibble = even col `2p`, high nibble = odd col `2p+1`, offset-binary +8:
//   q0 = int(byte & 0x0F) - 8, q1 = int(byte >> 4) - 8.
//   W_hat[n, k] = float(q) * __half2float(scales[n * (K/G) + k/G]).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

__device__ __forceinline__ float load_f32_elem(const float* p, uint64_t idx) { return p[idx]; }
__device__ __forceinline__ float load_f32_elem(const __half* p, uint64_t idx) { return __half2float(p[idx]); }
__device__ __forceinline__ float load_f32_elem(const __nv_bfloat16* p, uint64_t idx) { return __bfloat162float(p[idx]); }

__device__ __forceinline__ void store_f32_elem(float* p, uint64_t idx, float v) { p[idx] = v; }
__device__ __forceinline__ void store_f32_elem(__half* p, uint64_t idx, float v) { p[idx] = __float2half(v); }
__device__ __forceinline__ void store_f32_elem(__nv_bfloat16* p, uint64_t idx, float v) { p[idx] = __float2bfloat16(v); }

__device__ __forceinline__ float warp_reduce_sum_32(float val) {
    val += __shfl_down_sync(0xffffffffu, val, 16);
    val += __shfl_down_sync(0xffffffffu, val, 8);
    val += __shfl_down_sync(0xffffffffu, val, 4);
    val += __shfl_down_sync(0xffffffffu, val, 2);
    val += __shfl_down_sync(0xffffffffu, val, 1);
    return val;
}

// ============================================================================
// 1. Coalesced Dequantization Kernels (for unfused negative baseline & large-M prefill)
// ============================================================================

template <typename T>
__device__ __forceinline__ void dequant_w8_impl(
    const int8_t* __restrict__ qweights,
    const float* __restrict__ scales,
    T* __restrict__ out,
    uint64_t n_rows,
    uint64_t k_cols
) {
    uint64_t total = n_rows * k_cols;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t i = idx; i < total; i += stride) {
        uint64_t row = i / k_cols;
        float val = (float)qweights[i] * scales[row];
        store_f32_elem(out, i, val);
    }
}

template <typename T>
__device__ __forceinline__ void dequant_w4_impl(
    const uint8_t* __restrict__ packed,
    const __half* __restrict__ scales,
    T* __restrict__ out,
    uint64_t n_rows,
    uint64_t k_cols,
    uint64_t group_size
) {
    uint64_t packed_cols = k_cols >> 1;
    uint64_t num_groups = k_cols / group_size;
    uint64_t total_bytes = n_rows * packed_cols;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t b = idx; b < total_bytes; b += stride) {
        uint64_t row = b / packed_cols;
        uint64_t p_col = b - row * packed_cols;
        uint64_t k0 = p_col << 1;
        uint64_t g = k0 / group_size;
        float s = __half2float(scales[row * num_groups + g]);
        uint8_t byte = packed[b];
        float q0 = (float)((int)(byte & 0x0Fu) - 8);
        float q1 = (float)((int)(byte >> 4) - 8);
        uint64_t out_base = row * k_cols + k0;
        store_f32_elem(out, out_base, q0 * s);
        store_f32_elem(out, out_base + 1, q1 * s);
    }
}

// ============================================================================
// 2. Fused Warp-Cooperative W8A16 Linear: Y[M, N] = X[M, K] @ W_q8[N, K]^T (+ bias)
//    Block = (128, 1, 1) -> 4 warps/block -> 4 output rows `n` per block.
//    Each warp processes TILE_M = 4 batch rows simultaneously in registers so
//    weights are loaded ONCE across up to 4 active sequences!
// ============================================================================

template <typename T>
__device__ __forceinline__ void w8a16_linear_nt_impl(
    const T* __restrict__ x,
    const int8_t* __restrict__ qweights,
    const float* __restrict__ scales,
    const T* __restrict__ bias,
    T* __restrict__ y,
    uint64_t m_rows,
    uint64_t k_cols,
    uint64_t n_cols
) {
    constexpr int WARPS_PER_BLOCK = 4;
    constexpr int TILE_M = 4;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    uint64_t n = (uint64_t)blockIdx.x * WARPS_PER_BLOCK + (uint64_t)warp_id;
    uint64_t m_base = (uint64_t)blockIdx.y * TILE_M;
    if (n >= n_cols || m_base >= m_rows) {
        return;
    }

    int active_m = (int)((m_rows - m_base) < (uint64_t)TILE_M ? (m_rows - m_base) : (uint64_t)TILE_M);
    float acc[TILE_M] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int8_t* w_row = qweights + n * k_cols;

    if ((k_cols & 3ull) == 0ull) {
        // Coalesced 4-byte vectorized weight loads (128 int8 weights per warp transaction).
        const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(w_row);
        uint64_t k4_total = k_cols >> 2;
        for (uint64_t k4 = (uint64_t)lane; k4 < k4_total; k4 += 32ull) {
            uint32_t packed4 = w_u32[k4];
            float w0 = (float)(int8_t)(packed4 & 0xFFu);
            float w1 = (float)(int8_t)((packed4 >> 8) & 0xFFu);
            float w2 = (float)(int8_t)((packed4 >> 16) & 0xFFu);
            float w3 = (float)(int8_t)((packed4 >> 24) & 0xFFu);
            uint64_t k0 = k4 << 2;

            #pragma unroll
            for (int tm = 0; tm < TILE_M; ++tm) {
                if (tm < active_m) {
                    const T* x_row = x + (m_base + (uint64_t)tm) * k_cols;
                    acc[tm] += load_f32_elem(x_row, k0) * w0
                             + load_f32_elem(x_row, k0 + 1) * w1
                             + load_f32_elem(x_row, k0 + 2) * w2
                             + load_f32_elem(x_row, k0 + 3) * w3;
                }
            }
        }
    } else {
        for (uint64_t k = (uint64_t)lane; k < k_cols; k += 32ull) {
            float wv = (float)w_row[k];
            #pragma unroll
            for (int tm = 0; tm < TILE_M; ++tm) {
                if (tm < active_m) {
                    const T* x_row = x + (m_base + (uint64_t)tm) * k_cols;
                    acc[tm] += load_f32_elem(x_row, k) * wv;
                }
            }
        }
    }

    float scale = scales[n];
    float b_val = (bias != nullptr) ? load_f32_elem(bias, n) : 0.0f;

    #pragma unroll
    for (int tm = 0; tm < TILE_M; ++tm) {
        if (tm < active_m) {
            float sum = warp_reduce_sum_32(acc[tm]);
            if (lane == 0) {
                store_f32_elem(y, (m_base + (uint64_t)tm) * n_cols + n, b_val + sum * scale);
            }
        }
    }
}

// ============================================================================
// 3. Fused Warp-Cooperative W4A16 Linear: Y[M, N] = X[M, K] @ W_q4[N, K]^T (+ bias)
//    Vectorized `uint32_t` loads fetch 8 consecutive 4-bit weights in ONE 4-byte
//    coalesced memory op (256 weights per warp transaction!). All 8 weights share
//    one FP16 scale factor whenever `group_size % 8 == 0`.
// ============================================================================

template <typename T>
__device__ __forceinline__ void w4a16_linear_nt_impl(
    const T* __restrict__ x,
    const uint8_t* __restrict__ packed,
    const __half* __restrict__ scales,
    const T* __restrict__ bias,
    T* __restrict__ y,
    uint64_t m_rows,
    uint64_t k_cols,
    uint64_t n_cols,
    uint64_t group_size
) {
    constexpr int WARPS_PER_BLOCK = 4;
    constexpr int TILE_M = 4;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    uint64_t n = (uint64_t)blockIdx.x * WARPS_PER_BLOCK + (uint64_t)warp_id;
    uint64_t m_base = (uint64_t)blockIdx.y * TILE_M;
    if (n >= n_cols || m_base >= m_rows) {
        return;
    }

    int active_m = (int)((m_rows - m_base) < (uint64_t)TILE_M ? (m_rows - m_base) : (uint64_t)TILE_M);
    float acc[TILE_M] = {0.0f, 0.0f, 0.0f, 0.0f};

    uint64_t packed_cols = k_cols >> 1;
    uint64_t num_groups = k_cols / group_size;
    const uint8_t* p_row = packed + n * packed_cols;
    const __half* s_row = scales + n * num_groups;

    if ((k_cols & 7ull) == 0ull && (group_size & 7ull) == 0ull) {
        // Coalesced 4-byte load = 8 consecutive INT4 weights sharing 1 FP16 scale.
        const uint32_t* p_u32 = reinterpret_cast<const uint32_t*>(p_row);
        uint64_t k8_total = k_cols >> 3;
        uint64_t words_per_group = group_size >> 3;

        for (uint64_t k8 = (uint64_t)lane; k8 < k8_total; k8 += 32ull) {
            uint32_t word = p_u32[k8];
            uint64_t g = k8 / words_per_group;
            float s = __half2float(s_row[g]);

            float w0 = (float)((int)(word & 0xFu) - 8) * s;
            float w1 = (float)((int)((word >> 4) & 0xFu) - 8) * s;
            float w2 = (float)((int)((word >> 8) & 0xFu) - 8) * s;
            float w3 = (float)((int)((word >> 12) & 0xFu) - 8) * s;
            float w4 = (float)((int)((word >> 16) & 0xFu) - 8) * s;
            float w5 = (float)((int)((word >> 20) & 0xFu) - 8) * s;
            float w6 = (float)((int)((word >> 24) & 0xFu) - 8) * s;
            float w7 = (float)((int)((word >> 28) & 0xFu) - 8) * s;
            uint64_t k0 = k8 << 3;

            #pragma unroll
            for (int tm = 0; tm < TILE_M; ++tm) {
                if (tm < active_m) {
                    const T* x_row = x + (m_base + (uint64_t)tm) * k_cols;
                    acc[tm] += load_f32_elem(x_row, k0) * w0
                             + load_f32_elem(x_row, k0 + 1) * w1
                             + load_f32_elem(x_row, k0 + 2) * w2
                             + load_f32_elem(x_row, k0 + 3) * w3
                             + load_f32_elem(x_row, k0 + 4) * w4
                             + load_f32_elem(x_row, k0 + 5) * w5
                             + load_f32_elem(x_row, k0 + 6) * w6
                             + load_f32_elem(x_row, k0 + 7) * w7;
                }
            }
        }
    } else {
        for (uint64_t p = (uint64_t)lane; p < packed_cols; p += 32ull) {
            uint64_t k0 = p << 1;
            uint64_t g = k0 / group_size;
            float s = __half2float(s_row[g]);
            uint8_t byte = p_row[p];
            float w0 = (float)((int)(byte & 0xFu) - 8) * s;
            float w1 = (float)((int)(byte >> 4) - 8) * s;

            #pragma unroll
            for (int tm = 0; tm < TILE_M; ++tm) {
                if (tm < active_m) {
                    const T* x_row = x + (m_base + (uint64_t)tm) * k_cols;
                    acc[tm] += load_f32_elem(x_row, k0) * w0
                             + load_f32_elem(x_row, k0 + 1) * w1;
                }
            }
        }
    }

    float b_val = (bias != nullptr) ? load_f32_elem(bias, n) : 0.0f;

    #pragma unroll
    for (int tm = 0; tm < TILE_M; ++tm) {
        if (tm < active_m) {
            float sum = warp_reduce_sum_32(acc[tm]);
            if (lane == 0) {
                store_f32_elem(y, (m_base + (uint64_t)tm) * n_cols + n, b_val + sum);
            }
        }
    }
}

extern "C" {

__global__ void ferrum_dequant_w8_to_f32(
    const int8_t* qweights, const float* scales, float* out, uint64_t n, uint64_t k
) { dequant_w8_impl(qweights, scales, out, n, k); }

__global__ void ferrum_dequant_w8_to_f16(
    const int8_t* qweights, const float* scales, __half* out, uint64_t n, uint64_t k
) { dequant_w8_impl(qweights, scales, out, n, k); }

__global__ void ferrum_dequant_w8_to_bf16(
    const int8_t* qweights, const float* scales, __nv_bfloat16* out, uint64_t n, uint64_t k
) { dequant_w8_impl(qweights, scales, out, n, k); }

__global__ void ferrum_dequant_w4_to_f32(
    const uint8_t* packed, const __half* scales, float* out, uint64_t n, uint64_t k, uint64_t g
) { dequant_w4_impl(packed, scales, out, n, k, g); }

__global__ void ferrum_dequant_w4_to_f16(
    const uint8_t* packed, const __half* scales, __half* out, uint64_t n, uint64_t k, uint64_t g
) { dequant_w4_impl(packed, scales, out, n, k, g); }

__global__ void ferrum_dequant_w4_to_bf16(
    const uint8_t* packed, const __half* scales, __nv_bfloat16* out, uint64_t n, uint64_t k, uint64_t g
) { dequant_w4_impl(packed, scales, out, n, k, g); }

__global__ void ferrum_w8a16_linear_nt_f32(
    const float* x, const int8_t* qw, const float* scales, const float* bias, float* y,
    uint64_t m, uint64_t k, uint64_t n
) { w8a16_linear_nt_impl(x, qw, scales, bias, y, m, k, n); }

__global__ void ferrum_w8a16_linear_nt_f16(
    const __half* x, const int8_t* qw, const float* scales, const __half* bias, __half* y,
    uint64_t m, uint64_t k, uint64_t n
) { w8a16_linear_nt_impl(x, qw, scales, bias, y, m, k, n); }

__global__ void ferrum_w8a16_linear_nt_bf16(
    const __nv_bfloat16* x, const int8_t* qw, const float* scales, const __nv_bfloat16* bias, __nv_bfloat16* y,
    uint64_t m, uint64_t k, uint64_t n
) { w8a16_linear_nt_impl(x, qw, scales, bias, y, m, k, n); }

__global__ void ferrum_w4a16_linear_nt_f32(
    const float* x, const uint8_t* packed, const __half* scales, const float* bias, float* y,
    uint64_t m, uint64_t k, uint64_t n, uint64_t g
) { w4a16_linear_nt_impl(x, packed, scales, bias, y, m, k, n, g); }

__global__ void ferrum_w4a16_linear_nt_f16(
    const __half* x, const uint8_t* packed, const __half* scales, const __half* bias, __half* y,
    uint64_t m, uint64_t k, uint64_t n, uint64_t g
) { w4a16_linear_nt_impl(x, packed, scales, bias, y, m, k, n, g); }

__global__ void ferrum_w4a16_linear_nt_bf16(
    const __nv_bfloat16* x, const uint8_t* packed, const __half* scales, const __nv_bfloat16* bias, __nv_bfloat16* y,
    uint64_t m, uint64_t k, uint64_t n, uint64_t g
) { w4a16_linear_nt_impl(x, packed, scales, bias, y, m, k, n, g); }

} // extern "C"
