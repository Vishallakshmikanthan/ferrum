# FERRUM Engineering Case Study: Breaking the Single-GPU Decode Bottleneck (and Where Optimizations Failed)

This case study walks through a complete profiler-driven optimization cycle on `Qwen/Qwen2.5-0.5B-Instruct` (`BF16`, `942 MiB` weights, `12 KiB/token` KV cache) running on a single **NVIDIA GeForce RTX 5070 Laptop GPU** (`sm_120`, `36` SMs, `32 MiB` L2, `384.03 GB/s` theoretical / `317.73 GB/s` empirical `float4` GDDR7 copy bandwidth, Windows 11 WDDM, CUDA `13.5`).

Every single number below is traced directly to preserved raw artifacts in `benchmarks/results/`.

---

## 1. The Bottleneck (Profiler-Driven Diagnosis)

At the end of Phase P06 (continuous batching + ragged paged attention), FERRUM worked end-to-end with `0` KV leaks and `0` `compute-sanitizer` findings, yet single-stream (`B = 1`) decode achieved only:
- **`105.1 tok/s`** (`9.51 ms/token`) at `ctx = 128`
- **`58.5 tok/s`** (`17.10 ms/token`) at `ctx = 1024`

Compare that against our first-principles Roofline ceiling (`p07_baseline_profile.json`):
- Reading `942 MiB` (`0.988 GB`) of BF16 weights once per decode token at `317.73 GB/s` empirical DRAM bandwidth sets a physical floor of **`3.11 ms/token`** (**`~321 tok/s`**).
- At `ctx = 1024`, P06 was achieving only **`18.2%`** of the physical DRAM ceiling!

Instead of guessing, we instrumented the forward pass with a zero-`cudart` NVTX3 C shim (`nvtx_shim.c`) and captured a live **Nsight Systems (`nsys 2026.5.2`)** timeline (`p07_baseline_profile.json`). Three distinct root causes jumped off the timeline:
1. **Low-occupancy scalar paged attention (`40.4%` of total GPU time)**: Our P05/P06 paged attention kernel assigned one block per `(token, head)` with scalar strided KV reads, starving 36 SMs and achieving only **`1.40 GB/s`** (`0.4%` of DRAM bandwidth!) at `B = 1, T = 2048`.
2. **FP64 trigonometric RoPE stalls (`12.5%` of GPU time)**: `rope.cu` used `double` `sin`/`cos` on consumer Blackwell silicon where FP64 throughput is heavily throttled (`1/64` of FP32).
3. **WDDM host launch latency (`3,494.8 us` median CPU launch wall per decode step)**: Submitting `~340` individual `cuLaunchKernel` calls + 7 per-step metadata H2D copies per token burned **`3.49 ms`** of CPU/WDDM dispatch latency on every single token—more than the entire physical weight-streaming time!

---

## 2. Failed & Negative Approaches (Measured Honestly)

Real systems optimization means killing ideas when data disproves intuition. FERRUM preserved three major negative results rather than hiding them:

### Negative Result #1: Custom `64x64x16` SIMT Shared-Memory Tiled GEMM (`p07_t02_optimization_bench.json`)
- **Hypothesis**: Hand-tuning a `64x64x16` shared-memory tiled CUDA C++ GEMM (`gemm_tiled.cu`) with `+1` bank-conflict padding and `4x4` register blocking might rival vendor BLAS on small Qwen2.5 projection shapes.
- **Measured outcome**: **`4.15x–6.8x` slower** than Tensor Core `cuBLAS` / `cuBLASLt` across tested shapes (`8x896x4864` reached `340.3 GB/s` on `cuBLASLt`).
- **Lesson**: SIMT FMA units cannot compete with Blackwell Tensor Cores (`MMA` instructions). We kept `gemm_tiled.cu` as a verified teaching baseline (`0` sanitizer findings) and built a persistent JSON `AutotuneCache` (`configs/gemm-autotune-rtx5070.json`) selecting `cuBLASLt` (which won `6/7` Qwen2.5 shapes with fused `CUBLASLT_EPILOGUE_BIAS`, up to `1.56x` on `1x896x896`).

### Negative Result #2: `W4A16` Fused Dequant-GEMV at Batch Size `B = 8` (`p08_t02_quant_gpu_bench.json`)
- **Hypothesis**: Shrinking weights `~3.8x` with groupwise INT4 (`W4A16 G=128`) should speed up both single-stream (`B = 1`) and batched (`B = 8`) decode.
- **Measured outcome**: At `B = 1`, fused `W4A16` crushed BF16 (`1.98x` linear, `2.18x` LM head, **`1.70x`** E2E). At **`B = 8`**, however, `W4A16` **regressed to `0.75x–0.82x` of BF16** (`879.5–959.9 tok/s` vs `1,173.0 tok/s` BF16)!
- **Root cause (Roofline crossover)**: At `M = 1`, decode is strictly bandwidth-bound (arithmetic intensity `AI ≈ 1 FLOP/B`), so reading `4x` fewer weight bytes wins decisively. By `M = 8`, BF16 `cuBLAS` switches onto hardware Tensor Cores while our scalar-warp fused `W4A16` kernel runs SIMT `f32` multiply-adds, hitting a compute ceiling!

### Negative Result #3: `W4A16` Draft & CPU-Softmax Stochastic Speculative Decoding (`p08_speculative_bench.json`)
- **Hypothesis**: Drafting tokens with a fast `W4A16` copy of the same `0.5B` model and verifying on the `BF16` target should accelerate lossless generation.
- **Measured outcome**:
  - `W4A16` draft slowed E2E decode to **`0.73x–0.86x`** because `4`-bit quantization degraded logits enough that acceptance dropped to **`46%–77%`**, and a `1.7x` draft speedup cannot amortize rejection rollbacks at low acceptance.
  - Exact stochastic rejection sampling (`W8A16` draft) slowed decode to **`0.74x–0.77x`** because computing full-vocabulary (`151,936`-element) softmax/filtering on the host CPU added `~3 ms` per token.

---

## 3. Winning Improvements (Measured Step-by-Step Ladder)

Every win attacked one of the three profiler-proven bottlenecks directly (`p07_t02_optimization_bench.json`, `p07_t03_cuda_graphs_bench.json`, `p07_serve_concurrency.json`, `p08_t02_quant_gpu_bench.json`, `p08_speculative_bench.json`):

| Stage | Targeted Bottleneck | Measured Result (RTX 5070, `Qwen2.5-0.5B-Instruct`) | Correctness / Safety Proof |
| :--- | :--- | :--- | :--- |
| **1. Warp-Coop Split-K FlashDecoding + Vertical Fusion (`P07-T02`)** | `40.4%` scalar attention + `12.5%` FP64 RoPE + unfused elementwise passes | Paged attention `B=1, T=2048`: `0.746 -> 0.078 ms` (**`9.57x`**); `fused_add_rms_norm`: `17.6 -> 12.7 us` (**`1.39x`**); `cuBLASLt` fused bias `1.56x`. | `0` `compute-sanitizer` memcheck/racecheck findings. |
| **2. Fixed-Bucket `[1, 2, 4, 8]` Decode CUDA Graphs (`P07-T03`)** | `3,494.8 us` WDDM host launch latency (`25,270` kernel launches) | `nsys` host launch collapsed **`147x`** (`3,494.8 -> 23.8 us` via `cuGraphLaunch`). Standalone `BF16` decode jumped to **`191.1 tok/s`** (`B=1, ctx=128`, **`1.82x`** vs P06; **`3.23x`** at `ctx=1024`; **`4.93x`** vs HF Transformers eager) and **`1,024.3 tok/s`** at `B=8` (**`3.13x`** vs HF eager). Live `ferrum serve` jumped to **`201.9 -> 895.2 out/s`** (`C=1..8`, `0.0%` err). | **`max_logit_diff = 0.0`** graph vs eager (`5/5` greedy match); `pool_id` guard + `CAPTURE_LOCK` + `0` sanitizer leaks. |
| **3. Fused `W4A16` Dequant-GEMV (`P08-T02`)** | `~321 tok/s` BF16 physical DRAM weight-streaming ceiling (`B = 1`) | Shrunk weight VRAM `3.76x–3.88x` and broke past the BF16 wall to **`423.3 tok/s`** at `B = 1` (**`1.70x`** vs BF16 Graph baseline). | `3/3` sanitizer passes `0` findings; fixed-sample PPL documented honestly (`104.34 -> 143.05`). |
| **4. Adaptive `W8A16` Speculative Decoding (`P08-T04`)** | Lossless acceleration without 4-bit quality loss | `W8A16` draft kept `96%–100%` acceptance (PPL `103.51` vs `104.34` BF16), reaching **`1.12x` fixed (`K=4`) / `1.18x` adaptive (`274.9 tok/s`)** with `0` KV leaks on rollback. | FP32 `100%` exact parity; `chi-squared` proof (`N=30,000`) for exact stochastic rejection; BF16 batch-order tie divergence documented honestly. |

---

## 4. Engineering Trade-Offs Summary

1. **Memory bandwidth vs compute crossover (`W4A16` vs `BF16`)**: Production schedulers should dispatch `W4A16` fused GEMV strictly at small batch sizes (`M <= 4`) and fall back to Tensor Core GEMM (or native Blackwell `FP8`/`NVFP4` Tensor Cores, probed at `94.5` / `129.1 TFLOPS`) at larger batches (`M >= 8`).
2. **Quality vs throughput (`W8` vs `W4`)**: On a small `0.5B` model with minimal parameter redundancy, `W8` per-row preserves perplexity virtually losslessly (`103.51` vs `104.34`), whereas `W4 G64/G128` degrades perplexity significantly (`131.29` / `143.05`)—making `W8` the clear winner for lossless speculative drafting.
3. **CUDA Graph speed vs pointer-lifetime rigidity**: Collapsing WDDM launch latency `147x` required persistent fixed-address staging buffers (`PersistentRaggedMeta`), masked padding (`u32::MAX`) for buckets `[1, 2, 4, 8]`, a process-wide `CAPTURE_LOCK` for parallel tests, and an explicit `pool_id` + raw-pointer guard (`launch_verified`) so stale graphs can never corrupt a swapped KV pool.
4. **CUDA C++ vs Alpha Native CUDA Rust (P09)**: `cuda-oxide v0.5.0` matched CUDA C++ within `0.1%–2%` and proved safety properties in Lean 4 with `0` PTX `trap;` blocks, yet pinning `rustc 1.99.1`, `LLVM 23`, and alpha APIs confirms that keeping CUDA C++ (`nvcc`) as the stable kernel backend remains the right production engineering trade-off today (ADR 0010).
