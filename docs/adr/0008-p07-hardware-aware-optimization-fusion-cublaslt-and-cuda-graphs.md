# ADR 0008: NVTX3 Profiling, Vertical Kernel Fusion, Warp-Coop/Split-K Paged Attention, Dynamic `cuBLASLt` Autotuning, and Fixed-Bucket Decode CUDA Graphs

- **Status**: Accepted (Phase P07, verified 2026-12-26)
- **Date**: 2026-12-26
- **Deciders**: FERRUM engineering & learning contract (`AGENTS.md`, `IMPLEMENTATION.md`)

## Context

Phase P06 delivered iteration-level continuous batching and `5.74x` live HTTP/SSE throughput scaling (`637.3 out/s` at `C = 8`), but end-to-end Roofline and Nsight Systems (`nsys 2026.5.2`) profiling in P07-T01 exposed four concrete hardware bottlenecks on the RTX 5070 Laptop GPU (`sm_120`, `36` SMs, `32 MiB` L2, `384.03 GB/s` theoretical / `317.73 GB/s` empirical `float4` streaming DRAM bandwidth):

1. **Non-coalesced, low-occupancy paged GQA attention (`40.4%` of GPU time, `1.40 GB/s` at `B = 1, T = 2048`)**: Launching `Grid = (B, H_q)` left `22/36` SMs idle at `B = 1` (`14` blocks) while scalar thread-per-token loops issued uncoalesced DRAM reads across `head_dim = 64`.
2. **FP64 RoPE arithmetic & excess micro-kernel launches (`12.5%` of GPU time in `rope`, `25,270` `cuLaunchKernel` calls over 50 steps)**: Using `double` `pow`/`cos`/`sin` in `rope.cu` hit `1/64`-rate FP64 ALUs on Blackwell, and launching separate residual-add, RMSNorm, bias, transpose, RoPE, and paged-KV-write kernels doubled DRAM round-trips and inflated host dispatch.
3. **Per-step device allocations & host dispatch latency (`3,494.8 us` median per `:ferrum::decoder_layers` under WDDM)**: Allocating and freeing `7` small device index buffers per step caused `106 us` of synchronous allocation overhead and prevented CUDA Graph capture.
4. **Static `cublasGemmEx` heuristics without empirical tuning**: Default `cuBLAS` heuristics were never benchmarked against `cuBLASLt` algorithm candidates or fused bias epilogues on `sm_120`.

Meanwhile, FERRUM's engineering contract requires `#![forbid(unsafe_code)]` outside `ferrum-cuda`, zero hidden runtime dependency on Python/PyTorch/Triton, zero `compute-sanitizer` errors or leaks, and strict safety against stale CUDA Graph pointers or dynamic-shape crashes.

## Decision

1. **Zero-`cudart` NVTX3 C shim (`nvtx_shim.c`) + Roofline hardware model (`crates/ferrum-cuda/src/{nvtx,roofline}.rs`)**:
   - Compile a minimal header-only NVTX3 C wrapper (`nvtxRangePushA`, `nvtxRangePop`, `nvtxMarkA`) in `build.rs` with `-Xcompiler /MD` into static `ferrum_nvtx` (`cfg(ferrum_nvtx)`), avoiding `cudart` linkage and MSVC `LNK4098` CRT conflicts. Expose a safe RAII `NvtxRange` guard (zero-`unsafe` ZST no-op in CPU builds).
   - Measure empirical DRAM ceiling (`317.73 GB/s`) with a `64 MiB` (`> 2x L2`) vectorized `float4` streaming copy kernel (`ferrum_mem_copy_f32`) rather than relying only on datasheet clocks.
   - Mark `ncu` hardware counter collection honestly `BLOCKED` (`ERR_NVGPUCTRPERM`) in non-admin Windows sessions while capturing full `nsys` API/NVTX/GPU kernel timelines.
2. **Vertical kernel fusion + Warp-Cooperative `v2` & Split-K FlashDecoding (`kernels/cuda/{fused_ops,paged_attention}.cu`)**:
   - Fuse residual add + RMSNorm (`ferrum_fused_add_rms_norm_*`), Q bias + transpose + fast FP32 `expf`/`sincosf` RoPE (`ferrum_fused_q_bias_rope_*`), and K/V bias + transpose + fast RoPE + ragged paged KV write (`ferrum_fused_kv_bias_rope_paged_write_ragged_*`, with `seq_i >= num_seqs` guard for graph padding).
   - Replace the baseline scalar paged attention kernel with two complementary coalesced kernels:
     - `ferrum_paged_gqa_attention_ragged_v2_*`: 4 warps per block (`128` threads), 32 lanes reading `head_dim = 64` (2 elements/lane) for contiguous 128-byte transactions.
     - `ferrum_paged_gqa_attention_splitk_*` + `ferrum_paged_gqa_splitk_reduce_*`: splits long contexts across `S` blocks (`Grid = (B, H_q, S)`) into fixed-address partial `(m, l, o)` buffers and merges via exact log-sum-exp reduction.
   - Select Split-K adaptively inside `CudaQwen2Engine` when `total_tokens * h_q < sm_count` (saturating all 36 SMs at small decode batch sizes while falling back to `v2` at larger batches where `v2` avoids Split-K reduction overhead).
3. **Educational tiled SIMT GEMM (`gemm_tiled.cu`) + dynamic `cuBLASLt` (`cublaslt.rs`) + persistent JSON `AutotuneCache` (`autotune.rs`)**:
   - Implement a `64x64x16` shared-memory tiled GEMM (`+1` bank-conflict padding, `4x4` register blocking, optional bias) strictly as a verified educational baseline and autotune candidate, never forcing it over Tensor Core libraries.
   - Dynamically load `cublasLt64_13.dll` (`libcublasLt.so.13`), enumerate top heuristic algorithms with a bounded `4 MiB` workspace and `CUBLASLT_EPILOGUE_BIAS`, and persist empirical winners in `configs/gemm-autotune-rtx5070.json` keyed by `(device_name, compute_capability, dtype, M, K, N, has_bias)`.
4. **Fixed-address `PersistentRaggedMeta` + decode shape buckets `[1, 2, 4, 8]` with `pool_id` pointer-verified CUDA Graphs (`graph.rs`, `forward_cuda.rs`)**:
   - Replace all 7 per-step metadata device allocations with pre-allocated persistent device + pinned host staging buffers (`PersistentRaggedMeta`, `GRAPH_MAX_BT_ENTRIES = 16,384`) uploaded via prefix async DMA (`copy_prefix_from_pinned_async`).
   - Expose RAII `CudaGraph` / `CudaGraphExec` in `ferrum-cuda` with error-safe `CudaStream::capture_graph` and zero-`unsafe` pointer-checked `CudaGraphExec::launch_verified` (verifying every captured raw device address before `cuGraphLaunch`).
   - Capture one isolated `DecodeGraphBucket` per fixed padded batch size in `[1, 2, 4, 8]` (keyed by `(bucket_size, pool_id, kv_num_blocks, splitk_splits)` with bounded LRU cap `16`) using side-effect-free `u32::MAX` masked padding entries during warmup/capture so KV caches are never corrupted.
   - Automatically fall back to eager `P07-T02` execution for prefill, mixed prefill+decode batches, `batch > 8`, partial-logit requests, or oversized block tables (`> 16,384` entries).
5. **External-only Triton & PyTorch 2.12 comparison harness (`python/bench/p07_triton_pytorch_compare.py`)**:
   - Keep Python/PyTorch/Triton strictly out of the Rust runtime. Probe `triton` honestly (recording `BLOCKED` on Windows Python 3.13 when uninstalled) while benchmarking PyTorch `2.12.0+cu128` CUDA microbenchmarks and HuggingFace `transformers 5.27.1` eager `Qwen2.5-0.5B-Instruct` decode on identical shapes.

## Consequences

### Positive
- **Major verified kernel and end-to-end decode speedups on RTX 5070 (`Qwen2.5-0.5B-Instruct`, `BF16`, `max_logit_diff = 0.0` graph vs eager)**:
  - `fused_add_rms_norm`: `17.6 -> 12.7 us` (**`1.36x–1.40x`** GPU speedup; **`3.0x`** faster than PyTorch `38.3–38.9 us`).
  - Warp-coop `v2` / Split-K paged attention: `B = 1, T = 2048` drops `0.746 -> 0.078 ms` (**`9.57x`** speedup, `13.50 GB/s`; **`2.96x`** faster than PyTorch contiguous SDPA `0.231 ms`); `B = 8, T = 1024` drops `0.505 -> 0.210 ms` (**`2.41x`**, `20.10 GB/s`; **`3.04x`** faster than PyTorch SDPA `0.639 ms`).
  - `cuBLASLt` autotuning wins `6/7` Qwen2.5-0.5B shapes (`1x896x896 bias=true`: `21.1 -> 13.5 us`, **`1.56x`**; `8x896x4864`: `340.3 GB/s`; `1x896x151936`: `341.2 GB/s`).
  - End-to-end decode ladder (`benchmarks/results/p07_t03_cuda_graphs_bench.json`):
    - `decode_b1_ctx128`: `9.511 -> 6.287 -> 5.234 ms` (**`191.1 tok/s`**, **`1.82x`** vs P06, `59.6%` of empirical DRAM BW, **`4.93x`** faster than HF Transformers eager `38.7 tok/s`).
    - `decode_b1_ctx1024`: `17.104 -> 6.168 -> 5.301 ms` (**`188.7 tok/s`**, **`3.23x`** vs P06!).
    - `decode_b8_ctx128`: `12.220 -> 8.195 -> 7.810 ms` (**`1,024.3 tok/s`**, **`1.56x`** vs P06, **`3.13x`** faster than HF Transformers eager `327.2 tok/s`).
  - Live `nsys` proof: `:ferrum::cuda_graph_launch` takes **`23.8 us`** median (`cuGraphLaunch` `22.1 us`) vs P07-T01 `:ferrum::decoder_layers` **`3,494.8 us`** (**`147x`** host dispatch reduction).
  - Full serving & scheduling gains with zero code regressions:
    - Fixed 16-request trace (`benchmarks/results/p07_scheduling_bench.json`): `Continuous` rises `433.4 -> 604.1 out/s` (**`1.39x`** vs P06 Continuous / **`5.40x`** vs P06 Sequential), `TTFT p95` drops `149.7 -> 71.4 ms` (**`2.10x`** lower), `TPOT p50` drops `13.48 -> 9.32 ms`, `SLO goodput` rises `24.24 -> 33.79 good req/s` (`100%` SLO, `0` starvation boosts, `0` KV leaks).
    - Live `ferrum serve` HTTP/SSE (`benchmarks/results/p07_serve_concurrency.json`): `C = 1` rises `111.1 -> 201.9 out/s` (**`1.82x`**, `TPOT p50 = 4.91 ms`); `C = 8` rises `637.3 -> 895.2 out/s` (**`1.40x`**, `TPOT p50 = 8.59 ms` — faster at `C = 8` than P06 was at `C = 1`!), `0.0%` errors, `0` leaked KV blocks.
- **Verified memory & race safety**: `compute-sanitizer` (`memcheck --leak-check full` & `racecheck`) reported **`0 bytes leaked`**, **`0 errors`**, and **`0 hazards`** across all P07-T02 and P07-T03 runs, while `#![forbid(unsafe_code)]` remained unbroken outside `ferrum-cuda`.

### Negative / Trade-offs (Honest Reporting)
- **Custom SIMT tiled GEMM trails Tensor Core libraries by `4.15x–6.8x`**: `gemm_tiled.cu` reaches `3.92 TFLOPS` on `128x896x4864` vs `16.30 TFLOPS` in `cublasGemmEx` because `sm_120` Tensor Core MMA instructions cannot be matched by scalar FMA loops. The autotuner automatically rejects it (`0/7` wins) and selects `cuBLASLt` / `cuBLAS`.
- **Small `1.5%` gap to PyTorch on `1x896x151936` LM head GEMM**: PyTorch's `F.linear` reaches `786.5 us` (`346.6 GB/s`) vs FERRUM's `cuBLASLt` `798.9 us` (`341.2 GB/s`), likely due to PyTorch's larger internal workspace and epilogue heuristic pool.
- **Bucket padding tax at odd batch sizes (`B = 3 -> bucket 4`)**: Padding `B = 3` into bucket `4` computes `1` masked dummy row, keeping graph replay faster than eager (`5.924 ms` vs `6.599 ms`, `1.11x`) while leaving a small `~10%` headroom gap versus an exact `B = 3` bucket.
- **Platform-blocked tooling**: `ncu` hardware counters are **`BLOCKED`** (`ERR_NVGPUCTRPERM`) in non-admin Windows sessions, and OpenAI `triton` is **`BLOCKED`** (`ModuleNotFoundError`) in native Windows Python `3.13.14`. Both are documented with exact reproduction steps for elevated Windows or Linux/WSL2 hosts.
