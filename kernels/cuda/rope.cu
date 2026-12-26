// FERRUM Phase P02 Half-Split Rotary Positional Embedding (RoPE) CUDA kernel.
//
// Matches HuggingFace Qwen2 / Qwen2.5 / Llama (`rotate_half` convention):
//   x has contiguous shape [batch, heads, seq_len, head_dim] with even head_dim.
//   Each thread handles one rotated pair (i, i + head_dim / 2), computing angle
//   in double precision to match PyTorch and avoid frequency drift at large
//   rope_theta (e.g., 1_000_000.0 in Qwen2.5).

#include <math.h>

extern "C" __global__ void ferrum_rope_f32(
    const float* __restrict__ x,
    const unsigned int* __restrict__ positions,
    float* __restrict__ out,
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

    float x0 = x[base + pair_i];
    float x1 = x[base + half + pair_i];
    out[base + pair_i] = x0 * c - x1 * sn;
    out[base + half + pair_i] = x1 * c + x0 * sn;
}
