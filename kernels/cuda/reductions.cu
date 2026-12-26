// FERRUM Phase P02 parallel reduction, stable softmax, and RMSNorm CUDA kernels.
//
// Two-stage reduction (warp shuffle `__shfl_down_sync` + 32-float shared memory):
//   - Requires `blockDim.x` to be a multiple of 32 (up to 1024; FERRUM uses 256).
//   - All threads execute every `__syncthreads()` barrier uniformly (no early return
//     before barriers) and include a post-broadcast barrier so back-to-back reductions
//     never trigger WAR shared-memory hazards under `compute-sanitizer --tool racecheck`.

#include <math.h>

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xffffffffu, val, offset));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    int num_warps = blockDim.x >> 5;

    val = warp_reduce_sum(val);
    if (lane == 0) {
        smem[warp_id] = val;
    }
    __syncthreads();

    if (warp_id == 0) {
        float warp_val = (lane < num_warps) ? smem[lane] : 0.0f;
        warp_val = warp_reduce_sum(warp_val);
        if (lane == 0) {
            smem[0] = warp_val;
        }
    }
    __syncthreads();

    float total = smem[0];
    __syncthreads();
    return total;
}

__device__ __forceinline__ float block_reduce_max(float val, float* smem) {
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    int num_warps = blockDim.x >> 5;

    val = warp_reduce_max(val);
    if (lane == 0) {
        smem[warp_id] = val;
    }
    __syncthreads();

    if (warp_id == 0) {
        float warp_val = (lane < num_warps) ? smem[lane] : -INFINITY;
        warp_val = warp_reduce_max(warp_val);
        if (lane == 0) {
            smem[0] = warp_val;
        }
    }
    __syncthreads();

    float maximum = smem[0];
    __syncthreads();
    return maximum;
}

extern "C" __global__ void ferrum_reduce_sum_f32(
    const float* __restrict__ x,
    float* __restrict__ block_sums,
    unsigned long long n
) {
    __shared__ float smem[32];
    unsigned long long idx =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x +
        (unsigned long long)threadIdx.x;
    unsigned long long stride =
        (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;

    float local_sum = 0.0f;
    for (unsigned long long i = idx; i < n; i += stride) {
        local_sum += x[i];
    }

    float total = block_reduce_sum(local_sum, smem);
    if (threadIdx.x == 0) {
        block_sums[blockIdx.x] = total;
    }
}

extern "C" __global__ void ferrum_softmax_f32(
    const float* __restrict__ x,
    float* __restrict__ out,
    unsigned long long rows,
    unsigned long long cols
) {
    unsigned long long row = (unsigned long long)blockIdx.x;
    if (row >= rows) {
        return;
    }

    __shared__ float smem[32];
    const float* x_row = x + row * cols;
    float* out_row = out + row * cols;

    // Pass 1: find row maximum for numerical stability.
    float local_max = -INFINITY;
    for (unsigned long long col = (unsigned long long)threadIdx.x; col < cols;
         col += (unsigned long long)blockDim.x) {
        local_max = fmaxf(local_max, x_row[col]);
    }
    float row_max = block_reduce_max(local_max, smem);

    // Pass 2: sum exp(x - row_max).
    float local_sum = 0.0f;
    for (unsigned long long col = (unsigned long long)threadIdx.x; col < cols;
         col += (unsigned long long)blockDim.x) {
        local_sum += expf(x_row[col] - row_max);
    }
    float row_sum = block_reduce_sum(local_sum, smem);

    // Pass 3: write normalized probabilities.
    float inv_sum = 1.0f / row_sum;
    for (unsigned long long col = (unsigned long long)threadIdx.x; col < cols;
         col += (unsigned long long)blockDim.x) {
        out_row[col] = expf(x_row[col] - row_max) * inv_sum;
    }
}

extern "C" __global__ void ferrum_rms_norm_f32(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ out,
    unsigned long long rows,
    unsigned long long hidden,
    float eps
) {
    unsigned long long row = (unsigned long long)blockIdx.x;
    if (row >= rows) {
        return;
    }

    __shared__ float smem[32];
    const float* x_row = x + row * hidden;
    float* out_row = out + row * hidden;

    float local_sq = 0.0f;
    for (unsigned long long col = (unsigned long long)threadIdx.x; col < hidden;
         col += (unsigned long long)blockDim.x) {
        float v = x_row[col];
        local_sq += v * v;
    }
    float sum_sq = block_reduce_sum(local_sq, smem);
    float inv_rms = rsqrtf(sum_sq / (float)hidden + eps);

    for (unsigned long long col = (unsigned long long)threadIdx.x; col < hidden;
         col += (unsigned long long)blockDim.x) {
        out_row[col] = x_row[col] * inv_rms * weight[col];
    }
}
