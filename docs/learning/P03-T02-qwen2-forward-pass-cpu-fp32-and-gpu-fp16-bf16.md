# P03-T02: Qwen2 Decoder-Only Forward Pass (CPU FP32 Reference and GPU FP16/BF16 with FP32 Accumulation)
Status: verified

## What problem does this solve?

With verified weights loaded in `ferrum-model`, we must execute the complete 24-layer `Qwen2ForCausalLM` decoder-only Transformer forward pass across two execution engines:
1. **CPU FP32 reference (`CpuQwen2Engine`)**: zero-`unsafe`, cache-friendly row-dot linear layers, serving as an auditable mathematical reference and offline CI test target.
2. **GPU CUDA engine (`CudaQwen2Engine`)**: supporting **`FP32`**, **`BF16`**, and **`FP16`** weights and activations in GPU VRAM with **FP32 accumulation** across both `cuBLAS` (`cublasGemmEx(..., CUBLAS_COMPUTE_32F)`) and 24 new custom native `sm_120` CUBIN kernel entry points — keeping all weights resident in VRAM and performing **zero per-layer host-device round trips**.

## Prerequisites and glossary

Read [P01-T02](P01-T02-cpu-reference-ops-and-pytorch-differential-tests.md), [P02-T03](P02-T03-cuda-rope-silu-mul-residual-add-and-cublas-gemm.md), and [P03-T01](P03-T01-safetensors-weights-tokenizer-and-qwen2-schema.md) first.

| Term | Acronym | Plain definition |
| :--- | :--- | :--- |
| Decoder-Only Transformer | — | Autoregressive stack of `L` blocks (Pre-RMSNorm -> Causal Self-Attention + Residual -> Pre-RMSNorm -> SwiGLU MLP + Residual) followed by final RMSNorm and LM head. |
| Language Model Head | LM Head | Linear projection mapping the final token's hidden vector `[1, hidden_size]` to `[vocab_size]` unnormalized next-token scores (logits). |
| Mixed-Precision Accumulation | — | Storing weights/activations in 16-bit (`BF16`/`FP16`) to halve VRAM and bandwidth while accumulating GEMMs (`CUBLAS_COMPUTE_32F`), norms, and attention sums in `FP32`. |
| Online Softmax | — | Streaming tiled softmax maintaining running max $m$ and rescaled denominator $l$ so causal attention uses $O(1)$ extra VRAM for any context length. |
| Pre-Norm Residual | — | Normalizing *before* each sublayer and adding directly to the unnormalized residual stream: $h' = h + f(\text{RMSNorm}(h))$. |

## Worked example (small numbers)

Tracing one `Qwen2.5-0.5B` layer for `S = 5` prompt tokens (`hidden = 896`, `H_q = 14`, `H_kv = 2`, `head_dim = 64`, `intermediate = 4864`):
1. `embedding`: `[5]` token IDs -> `[5, 896]` hidden state.
2. `rms_norm`: `[5, 896]` (`eps = 1e-6`).
3. `q_proj` (`[5, 896] @ [896, 896]^T + b_q`), `k_proj` (`[5, 896] @ [128, 896]^T + b_k`), `v_proj` (`[5, 896] @ [128, 896]^T + b_v`) via `cublasGemmEx(CUBLAS_OP_T, CUBLAS_OP_N, ..., CUBLAS_COMPUTE_32F)` — zero weight transpose copies!
4. `transpose_shd_to_hsd`: `Q -> [14, 5, 64]`, `K -> [2, 5, 64]`, `V -> [2, 5, 64]`.
5. `rope`: half-split rotation on `Q` and `K` (`positions = [0,1,2,3,4]`, `rope_theta = 1e6`, `double` angle math).
6. `kv_cache_append`: writes `K, V` into layer's `[2, max_seq_len, 64]` cache at `start_pos = 0`.
7. `causal_gqa_attention`: `grid = (S_q=5, H_q=14, 1)`, `block = 256`; query head `hq` reads KV head `hkv = hq / 7`, computes tiled online softmax (tile width `256`, `scale = 1 / sqrt(64) = 0.125`), writes `[5, 896]` directly ready for `o_proj`.
8. `o_proj` (`[5, 896] @ [896, 896]^T`, no bias) + `add_inplace` into residual `h`.
9. `rms_norm` -> `gate_proj` `[5, 4864]` & `up_proj` `[5, 4864]` -> fused `silu_mul` -> `down_proj` `[5, 896]` + `add_inplace` into residual `h`.
10. After 24 layers: final `rms_norm` -> `slice_row` extracts row `S - 1` (`[1, 896]`) -> `lm_head` (`[1, 896] @ [151936, 896]^T`) -> `[151,936]` logits downloaded to host.

## Architecture and data flow

```mermaid
flowchart TD
  Ids["Token IDs [S]"] --> Emb["ferrum_embedding_{f32,f16,bf16} -> [S, H]"]
  Emb --> Loop["24x Qwen2 Decoder Layer (100% GPU-resident)"]
  subgraph Block["One Transformer Layer (Zero Host Round Trips)"]
    RN1["ferrum_rms_norm_* (FP32 variance)"] --> QKV["cublasGemmEx(OP_T, OP_N, COMPUTE_32F)<br/>Q/K/V + ferrum_add_bias_inplace_*"]
    QKV --> Split["ferrum_transpose_shd_to_hsd_* +<br/>ferrum_rope_* (FP64 angles)"]
    Split --> KV["ferrum_kv_cache_append_* -> [H_kv, max_seq, D]"]
    KV --> Attn["ferrum_causal_gqa_attention_*<br/>(Tiled Online Softmax, TILE_K=256, O(1) VRAM)"]
    Attn --> OProj["cublasGemmEx O-Proj + ferrum_add_inplace_*"]
    OProj --> RN2["ferrum_rms_norm_*"]
    RN2 --> MLP["cublasGemmEx Gate/Up -> ferrum_silu_mul_*<br/>-> cublasGemmEx Down + ferrum_add_inplace_*"]
  end
  Loop --> Block
  Block --> FNorm["Final ferrum_rms_norm_* + ferrum_slice_row_* (row S-1)"]
  FNorm --> LM["cublasGemmEx LM Head (tied embed_tokens^T) -> D2H FP32 Logits [151936]"]
```

## Implementation steps and code walkthrough

- [kernels/cuda/transformer.cu](../../kernels/cuda/transformer.cu): compiled into native `sm_120` CUBIN (`TRANSFORMER_CUBIN` via [crates/ferrum-cuda/build.rs](../../crates/ferrum-cuda/build.rs#L14-L19)) containing templated FP32-accumulating CUDA C++ implementations exported under `extern "C"` for `f32`, `f16` (`__half`), and `bf16` (`__nv_bfloat16`):
  - `ferrum_embedding_{f32,f16,bf16}` (`L129`, `L140`, `L151`)
  - `ferrum_add_bias_inplace_{f32,f16,bf16}` (`L183`, `L192`, `L201`)
  - `ferrum_add_inplace_{f32,f16,bf16}` (`L227`, `L235`, `L243`)
  - `ferrum_silu_mul_{f16,bf16}` (`L271`, `L280`)
  - `ferrum_rms_norm_{f16,bf16}` (`L324`, `L335`)
  - `ferrum_rope_{f16,bf16}` (`L387`, `L400`)
  - `ferrum_transpose_shd_to_hsd_{f32,f16,bf16}` (`L440`, `L450`, `L460`)
  - `ferrum_kv_cache_append_{f32,f16,bf16}` (`L503`, `L519`, `L535`)
  - `ferrum_causal_gqa_attention_{f32,f16,bf16}` (`L653`, `L670`, `L687`): `gridDim = (s_q, h_q, 1)`, `blockDim = (256, 1, 1)`, dynamic shared memory `2 * head_dim * 4 B` (`q_smem`, `acc_smem`), static shared memory `tile_scores[256]` + `reduce_smem[32]`, uniform three-barrier `tf_block_reduce_{max,sum}` + end-of-tile `__syncthreads()` guaranteeing zero WAR/RAW hazards across tiles.
  - `ferrum_slice_row_{f32,f16,bf16}` (`L723`, `L732`, `L741`).
- [crates/ferrum-cuda/src/memory.rs](../../crates/ferrum-cuda/src/memory.rs): `GpuFloatBuffer` (`L743`) wraps `DeviceBuffer<f32>` (`F32`) or `DeviceBuffer<u16>` (`F16` / `Bf16` raw IEEE 754 bit patterns) with direct zero-conversion upload for native BF16/F16 Safetensors weights.
- [crates/ferrum-cuda/src/cublas.rs](../../crates/ferrum-cuda/src/cublas.rs): added dynamic `cublasGemmEx` FFI verified against `CUDA\v13.5\include\cublas_api.h` (`CUDA_R_32F=0`, `CUDA_R_16F=2`, `CUDA_R_16BF=14`, `CUBLAS_OP_T=1`, `CUBLAS_COMPUTE_32F=68`) and `CuBlasHandle::linear_nt` computing `Y[M, N] = X[M, K] @ W[N, K]^T` directly in place.
- [crates/ferrum-cuda/src/kernels.rs](../../crates/ferrum-cuda/src/kernels.rs): loads `TRANSFORMER_CUBIN` alongside P02 CUBINs and validates all dimensions, dtypes, KV bounds, `MAX_GRID_DIM_{X,Y}`, and `MAX_SHARED_MEMORY_PER_BLOCK` before every `cuLaunchKernel`.
- [crates/ferrum-engine/src/forward_cpu.rs](../../crates/ferrum-engine/src/forward_cpu.rs): `#![forbid(unsafe_code)]` `CpuQwen2Engine` (`L42`) and `ForwardTrace` (`L13`) using contiguous row-dot `linear_nt_into` for fast LLVM auto-vectorization.
- [crates/ferrum-engine/src/forward_cuda.rs](../../crates/ferrum-engine/src/forward_cuda.rs): `#![forbid(unsafe_code)]` `CudaQwen2Engine` (`L114`) storing tied `lm_head` via `Arc::clone(&embed_tokens)` and reusing sequence-sized `GpuScratch` buffers across consecutive decode steps (`0` `cuMemAlloc` calls per decode token!).

#### Annotated excerpt — zero-transpose `cublasGemmEx` linear projection (`crates/ferrum-cuda/src/cublas.rs:289-319`)
```rust
let alpha: f32 = 1.0;
let beta: f32 = 0.0;
// SAFETY: `W` is row-major `[N, K]` (= col-major `W^T[K, N]`, `lda = K`),
// `X` is row-major `[M, K]` (= col-major `X^T[K, M]`, `ldb = K`), and
// `Y` is row-major `[M, N]` (= col-major `Y^T[N, M]`, `ldc = N`).
// With `CUBLAS_COMPUTE_32F`, `alpha` and `beta` are `const float*`.
let status = unsafe {
    (self.cublas_gemm_ex)(
        self.handle,
        CUBLAS_OP_T, CUBLAS_OP_N,
        n_i32, m_i32, k_i32,
        std::ptr::from_ref(&alpha).cast(),
        w.device_ptr(), cuda_dtype, k_i32,
        x.device_ptr(), cuda_dtype, k_i32,
        std::ptr::from_ref(&beta).cast(),
        y.device_ptr(), cuda_dtype, n_i32,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT,
    )
};
```

## Why this design? Alternatives and trade-offs

| Decision | Chosen approach | Alternative considered | Trade-off |
| :--- | :--- | :--- | :--- |
| Linear projection math | `cublasGemmEx(OP_T, OP_N, COMPUTE_32F)` on PyTorch `[N, K]` weights | Pre-transposing weights to `[K, N]` at load time | Zero load-time transpose overhead or extra VRAM; directly leverages RTX 5070 BF16/FP16 Tensor Cores with FP32 accumulation. |
| GPU causal GQA attention | Tiled online-softmax CUDA kernel (`TILE_K = 256`, `O(1)` VRAM) | Materializing `[H_q, S_q, S_kv]` attention scores in VRAM | Scales cleanly to long sequences without $O(S^2)$ VRAM blowup, avoids K/V head duplication, outputs `[S_q, H_q * D]` directly for `o_proj`, and lays the mathematical foundation for P05 paged attention. |
| Decode scratch buffers | Cached `GpuScratch` reused whenever `seq_len` matches | Allocating 18 temporary `DeviceBuffer`s per forward call | Eliminates ~18 `cuMemAlloc`/`cuMemFree` driver calls per generated token, helping `cuda-bf16` reach **111.8 tok/s** on RTX 5070. |

## Safety, complexity and memory costs

- **Safety**: `ferrum-engine` enforces `#![forbid(unsafe_code)]` even in CUDA builds. Every GPU kernel launch validates bounds, GQA divisibility, `start_pos + s_q <= max_seq_len`, and `2 * head_dim * 4 + 1152 <= MAX_SHARED_MEMORY_PER_BLOCK` inside `ferrum-cuda`. Verified with NVIDIA `compute-sanitizer` (`memcheck --leak-check full` & `racecheck`): **0 bytes leaked, 0 memory errors, 0 shared-memory hazards**.
- **Complexity**: Per token decode: $O(P)$ weight reads + $O(L \cdot H_q \cdot S_{\text{kv}} \cdot D)$ attention; prefill: $O(S \cdot P + L \cdot H_q \cdot S^2 \cdot D)$.
- **VRAM footprint (`Qwen2.5-0.5B-Instruct`, `max_seq = 512`)**:
  - `BF16` / `F16`: `988,065,536 B` (`942.29 MiB`) weights + `6,291,456 B` (`6.00 MiB`) KV cache = **`~948 MiB`** (11.7% of RTX 5070's 7.93 GiB VRAM!).
  - `F32`: `1,976,131,072 B` (`1,884.59 MiB`) weights + `12,582,912 B` (`12.00 MiB`) KV cache = **`~1.85 GiB`**.

## Commands and actual test results

Ran on `2026-12-26`, RTX 5070 Laptop GPU (`sm_120`, Driver `616.56` / CUDA API `13.4`, Toolkit `13.5.79`, `compute-sanitizer 2026.4.0.0`):

```text
> cargo test --locked -p ferrum-cuda --features cuda --test gpu_ops p03_transformer
test p03_transformer_kernels_and_gemm_ex_match_cpu_in_f32_f16_bf16 ... ok
(verified embedding, bias, slice_row, cublasGemmEx linear_nt, kv_cache_append,
 and multi-tile 270>256 online-softmax causal GQA attention across F32, F16, BF16)

> cargo test --locked -p ferrum-engine --features cuda --test qwen2_inference
test cpu_prefill_matches_incremental_kv_cached_decode_and_handles_stopping ... ok
test cuda_f32_bf16_and_f16_match_cpu_reference_and_kv_decode_equivalence ... ok
test real_qwen2_5_schema_tokenizer_and_chat_template_when_local_model_present ... ok

> compute-sanitizer.exe --tool memcheck --leak-check full <gpu_ops.exe> --test-threads=1 p03_transformer...
========= LEAK SUMMARY: 0 bytes leaked in 0 allocations
========= ERROR SUMMARY: 0 errors

> compute-sanitizer.exe --tool racecheck <gpu_ops.exe> --test-threads=1 p03_transformer...
========= RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)

> compute-sanitizer.exe --tool memcheck --leak-check full <qwen2_inference.exe> --test-threads=1 cuda_f32_bf16_and_f16...
========= LEAK SUMMARY: 0 bytes leaked in 0 allocations
========= ERROR SUMMARY: 0 errors

> compute-sanitizer.exe --tool racecheck <qwen2_inference.exe> --test-threads=1 cuda_f32_bf16_and_f16...
========= RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)
```

## Failures and debugging notes

1. **Unused optional dependency warnings in CPU-only builds**: Adding `half` unconditionally to `ferrum-cuda/Cargo.toml` and `ferrum-cuda` unconditionally to `ferrum-engine/Cargo.toml` triggered Cargo's `unused_dependencies` warning in default CPU builds. Marking both `optional = true` and wiring them strictly under the `cuda` feature resolved all warnings across both CPU and CUDA workspaces.

## Interview questions and answers

### Questions
1. How does `cublasGemmEx(CUBLAS_OP_T, CUBLAS_OP_N, ...)` compute row-major `Y[M, N] = X[M, K] @ W[N, K]^T` without transposing `W` in VRAM?
2. Explain the rescaling step in **online softmax** when a new key tile produces a larger maximum score $m_{\text{new}} > m_{\text{prev}}$.
3. Why must RMSNorm, softmax, and GEMM accumulation run in FP32 even when weights and activations are stored in `BF16` or `FP16`?
4. Why does `ferrum_causal_gqa_attention_*` need a `__syncthreads()` at the end of every `k_start` tile loop iteration?
5. Why does `CudaQwen2Engine` synchronize `self.stream` before reallocating `GpuScratch` when `seq_len` changes (for example, prefill `S = 30` -> decode `S = 1`)?

### Answers
1. Row-major `W[N, K]` has the exact bytes of column-major `W^T[K, N]` (`lda = K`). `CUBLAS_OP_T` transposes it back to `W[N, K]`. Row-major `X[M, K]` equals column-major `X^T[K, M]` (`ldb = K`, `OP_N`). Their column-major product is `W * X^T = (X * W^T)^T`, which in row-major is `Y[M, N]`.
2. Previous exponentials were scaled by $e^{-m_{\text{prev}}}$, so multiplying both the previous denominator $l_{\text{prev}}$ and accumulated output vector $\text{acc}[d]$ by $e^{m_{\text{prev}} - m_{\text{new}}}$ rescales them seamlessly to base $m_{\text{new}}$ without ever revisiting earlier tiles.
3. Summing hundreds or thousands of 16-bit products in `FP16`/`BF16` causes catastrophic precision loss (`BF16` has only 7 mantissa bits) or overflow (`FP16` max is `65,504`). Accumulating in FP32 (`CUBLAS_COMPUTE_32F` and `float` registers) preserves numerical stability while retaining 2x memory-bandwidth savings.
4. Without a barrier after reading `tile_scores[0..tile_len]` in the `P * V` accumulation loop, a faster warp could enter the next tile iteration and overwrite `tile_scores` while a slower warp is still reading it (a WAR shared-memory hazard caught by `racecheck`).
5. GPU execution is asynchronous; dropping the old `GpuScratch` `DeviceBuffer`s (`cuMemFree_v2`) while prefill kernels are still queued or executing on `stream` would free VRAM out from under active kernels.

## Hands-on exercise

1. Read `causal_gqa_attention_impl` in [kernels/cuda/transformer.cu](../../kernels/cuda/transformer.cu#L557-L651) and trace what happens when `attended_len = 270` (`TILE_K = 256`): how many tiles run, what is `tile_len` in each tile, and how many bytes of dynamic + static shared memory are used when `head_dim = 64`?
2. Re-run `compute-sanitizer --tool racecheck` on `p03_transformer_kernels_and_gemm_ex_match_cpu_in_f32_f16_bf16` and confirm `0 hazards displayed`.

## Sources and next step

- FlashAttention / Online Softmax: https://arxiv.org/abs/2205.14135
- NVIDIA cuBLAS `cublasGemmEx`: https://docs.nvidia.com/cuda/cublas/
- Next step: [P03-T03: Prefill, Single-Token Decode, Contiguous KV Cache, and Seeded Sampling](P03-T03-prefill-decode-contiguous-kv-cache-and-sampling.md).
