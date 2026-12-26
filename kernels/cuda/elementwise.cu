// FERRUM Phase P02 elementwise CUDA C++ kernels (C ABI entry points).
//
// Thread mapping: 1-D grid of 1-D blocks (blockDim.x = 256).
// Consecutive threads access consecutive FP32 elements so every 32-thread warp
// performs coalesced 128-byte global memory transactions.

#include <math.h>

extern "C" __global__ void ferrum_vector_add_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    unsigned long long n
) {
    unsigned long long idx =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x +
        (unsigned long long)threadIdx.x;
    if (idx < n) {
        out[idx] = a[idx] + b[idx];
    }
}

extern "C" __global__ void ferrum_silu_f32(
    const float* __restrict__ x,
    float* __restrict__ out,
    unsigned long long n
) {
    unsigned long long idx =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x +
        (unsigned long long)threadIdx.x;
    if (idx < n) {
        float v = x[idx];
        out[idx] = v / (1.0f + expf(-v));
    }
}

extern "C" __global__ void ferrum_silu_mul_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    unsigned long long n
) {
    unsigned long long idx =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x +
        (unsigned long long)threadIdx.x;
    if (idx < n) {
        float g = gate[idx];
        float silu_g = g / (1.0f + expf(-g));
        out[idx] = silu_g * up[idx];
    }
}

// Vectorized 128-bit (`float4`) streaming VRAM copy kernel for empirical
// peak DRAM bandwidth measurement (P07-T01 Roofline baseline).
extern "C" __global__ void ferrum_mem_copy_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    unsigned long long n
) {
    unsigned long long vec_n = n >> 2;
    unsigned long long idx =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x +
        (unsigned long long)threadIdx.x;
    unsigned long long stride =
        (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;

    const float4* src4 = reinterpret_cast<const float4*>(src);
    float4* dst4 = reinterpret_cast<float4*>(dst);
    for (unsigned long long i = idx; i < vec_n; i += stride) {
        dst4[i] = src4[i];
    }

    unsigned long long tail_start = vec_n << 2;
    for (unsigned long long i = tail_start + idx; i < n; i += stride) {
        dst[i] = src[i];
    }
}
