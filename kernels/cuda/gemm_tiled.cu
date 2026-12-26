// FERRUM Phase P07-T02 Educational Tiled Shared-Memory + Register-Blocked GEMM
// (`Y[M, N] = X[M, K] @ W[N, K]^T + optional bias[N]`) in FP32, FP16, and BF16
// with FP32 accumulation.
//
// Tile geometry:
//   - Threadblock output tile: BM = 64, BN = 64, K-step BK = 16
//   - Block dimensions:        (16, 16, 1) = 256 threads
//   - Per-thread register tile: TM = 4, TN = 4 (16 FP32 accumulators / thread)
//   - Shared memory layout:    As[64][17], Bs[64][17] (+1 stride avoids 32-bank conflicts)
//
// Purpose: Teaches shared-memory tiling, register blocking, and bank-conflict padding
// from first principles, and provides an honest SIMT baseline to benchmark against
// NVIDIA Tensor Core `cuBLAS GemmEx` and `cuBLASLt` inside `AutotuneCache`.

#include <cuda_bf16.h>
#include <cuda_fp16.h>

__device__ __forceinline__ float tg_to_f32(float x) { return x; }
__device__ __forceinline__ float tg_to_f32(__half x) { return __half2float(x); }
__device__ __forceinline__ float tg_to_f32(__nv_bfloat16 x) { return __bfloat162float(x); }

template <typename T>
__device__ __forceinline__ T tg_from_f32(float x);

template <>
__device__ __forceinline__ float tg_from_f32<float>(float x) {
    return x;
}

template <>
__device__ __forceinline__ __half tg_from_f32<__half>(float x) {
    return __float2half_rn(x);
}

template <>
__device__ __forceinline__ __nv_bfloat16 tg_from_f32<__nv_bfloat16>(float x) {
    return __float2bfloat16_rn(x);
}

template <typename T>
__device__ void tiled_gemm_nt_impl(
    const T* __restrict__ x,
    const T* __restrict__ w,
    const T* __restrict__ bias,
    T* __restrict__ y,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n
) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 16;
    constexpr int TM = 4;
    constexpr int TN = 4;

    __shared__ float As[BM][BK + 1];
    __shared__ float Bs[BN][BK + 1];

    int tx = threadIdx.x; // 0..15 -> covers 4 columns along N
    int ty = threadIdx.y; // 0..15 -> covers 4 rows along M
    int tid = ty * 16 + tx; // 0..255

    unsigned long long block_row = (unsigned long long)blockIdx.y * (unsigned long long)BM;
    unsigned long long block_col = (unsigned long long)blockIdx.x * (unsigned long long)BN;

    float acc[TM][TN];
    #pragma unroll
    for (int r = 0; r < TM; ++r) {
        #pragma unroll
        for (int c = 0; c < TN; ++c) {
            acc[r][c] = 0.0f;
        }
    }

    // Cooperative load indexing: 256 threads load 64x16 = 1024 elements (4 elems/thread).
    // Adjacent threads load consecutive `k` elements for coalesced global reads of X[m, k] and W[n, k].
    int load_k = tid & 15;       // 0..15
    int load_row_base = tid >> 4; // 0..15

    for (unsigned long long k0 = 0; k0 < k; k0 += (unsigned long long)BK) {
        unsigned long long gk = k0 + (unsigned long long)load_k;
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            int local_r = load_row_base + step * 16;
            unsigned long long gx_row = block_row + (unsigned long long)local_r;
            As[local_r][load_k] =
                (gx_row < m && gk < k) ? tg_to_f32(x[gx_row * k + gk]) : 0.0f;

            unsigned long long gw_row = block_col + (unsigned long long)local_r;
            Bs[local_r][load_k] =
                (gw_row < n && gk < k) ? tg_to_f32(w[gw_row * k + gk]) : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            float a_frag[TM];
            float b_frag[TN];
            #pragma unroll
            for (int r = 0; r < TM; ++r) {
                a_frag[r] = As[ty * TM + r][kk];
            }
            #pragma unroll
            for (int c = 0; c < TN; ++c) {
                b_frag[c] = Bs[tx * TN + c][kk];
            }
            #pragma unroll
            for (int r = 0; r < TM; ++r) {
                #pragma unroll
                for (int c = 0; c < TN; ++c) {
                    acc[r][c] += a_frag[r] * b_frag[c];
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < TM; ++r) {
        unsigned long long out_row = block_row + (unsigned long long)(ty * TM + r);
        if (out_row < m) {
            #pragma unroll
            for (int c = 0; c < TN; ++c) {
                unsigned long long out_col = block_col + (unsigned long long)(tx * TN + c);
                if (out_col < n) {
                    float val = acc[r][c];
                    if (bias != nullptr) {
                        val += tg_to_f32(bias[out_col]);
                    }
                    y[out_row * n + out_col] = tg_from_f32<T>(val);
                }
            }
        }
    }
}

extern "C" __global__ void ferrum_tiled_gemm_nt_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ y,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n
) {
    tiled_gemm_nt_impl(x, w, bias, y, m, k, n);
}

extern "C" __global__ void ferrum_tiled_gemm_nt_f16(
    const __half* __restrict__ x,
    const __half* __restrict__ w,
    const __half* __restrict__ bias,
    __half* __restrict__ y,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n
) {
    tiled_gemm_nt_impl(x, w, bias, y, m, k, n);
}

extern "C" __global__ void ferrum_tiled_gemm_nt_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ y,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n
) {
    tiled_gemm_nt_impl(x, w, bias, y, m, k, n);
}
