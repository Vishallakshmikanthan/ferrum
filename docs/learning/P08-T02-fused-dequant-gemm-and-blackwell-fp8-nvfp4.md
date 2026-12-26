# P08-T02: Fused W8A16 / W4A16 Dequantization-GEMV CUDA Kernels and Blackwell FP8 / NVFP4 Verification
Status: verified

## What problem does this solve?

In [P08-T01](P08-T01-weight-only-int8-int4-quantization-and-perplexity.md), weight-only `W8` and `W4` quantization cut `Qwen2.5-0.5B-Instruct` linear storage by **`2.00x`** and **`3.88x`**. However, naively dequantizing packed weights to VRAM before calling `cuBLAS` (**unfused dequant + GEMM**) actually **slows down** `M = 1` decode by `1.63x–2.75x` because it writes and re-reads the entire `BF16` weight matrix through GDDR7!

To turn integer storage compression into real GPU decode speedups, we must fuse dequantization directly into registers inside warp-cooperative CUDA kernels (`W8A16` and `W4A16`), measure the exact batch-size crossover (`M*`) against Tensor Core `cuBLAS`, and separately verify **actual Blackwell `sm_120` native FP8 (`E4M3`) and NVFP4 (`E2M1` + `UE4M3` block-16 scales)** Tensor Core support via `cuBLASLt` — strictly distinguishing **storage compression** from **native low-precision Tensor Core arithmetic**.

## Prerequisites and glossary

Read [P08-T01](P08-T01-weight-only-int8-int4-quantization-and-perplexity.md), [P07-T02](P07-T02-kernel-fusion-splitk-attention-tiled-gemm-and-cublaslt.md), [P07-T03](P07-T03-persistent-metadata-and-cuda-graphs-for-decode-buckets.md), and [GLOSSARY.md](GLOSSARY.md) first.

| Term | Acronym | Plain definition |
| :--- | :--- | :--- |
| Fused Dequant-GEMV | `W8A16` / `W4A16` | Warp-cooperative CUDA kernel that loads packed `int8` or nibble-packed `int4` weights into registers via `uint32_t` coalesced loads, scales them in registers, and reduces across 32 lanes via `__shfl_down_sync` without writing dequantized weights to VRAM. |
| Hybrid Prefill-Decode Dispatch | — | Routing decode (`M <= crossover`) to fused `W8A16`/`W4A16` GEMV and large prefill (`M > crossover`) to `dequant + cuBLAS` Tensor Core GEMM. |
| Storage Compression vs Native Arithmetic | — | **Storage compression** shrinks DRAM traffic via register dequant into FP32/BF16 math (`W8A16`/`W4A16`); **native arithmetic** feeds `FP8 E4M3` or Blackwell `NVFP4 E2M1` directly into hardware Tensor Core MMA pipelines (`cuBLASLt`). |
| Native `FP8 E4M3` | `FP8` | 8-bit float (`CUDA_R_8F_E4M3 = 28`, 1 sign, 4 exp, 3 mantissa) with per-tensor FP32 scale pointers and `FAST_ACCUM = 1`, delivering `66–95 TFLOPS` on RTX 5070 `sm_120`. |
| Native Blackwell `NVFP4` | `NVFP4` | 4-bit float (`CUDA_R_4F_E2M1 = 33`) paired with per-16-element `UE4M3` micro-scales (`CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3 = 1`), delivering **`129.1 TFLOPS`** (`max_abs_err = 0.0`) on RTX 5070 `sm_120`. |

## Worked example (small numbers)

Consider one warp (`32` lanes) computing output row `n` of `W4A16` (`K = 896`, `G = 128`, `M = 1`):
- Packed row length: `896 / 2 = 448` bytes = **`112` `uint32_t` words**.
- Each `uint32_t` holds **8 consecutive 4-bit weights** (`2` per byte), all inside the same `G = 128` scale group (`16` words per group).
- On iteration 0, 32 lanes load words `0..31` in ONE `128 B` coalesced transaction = **256 weights loaded in 1 warp instruction**, unpack each nibble with `(int)((word >> shift) & 0xF) - 8`, multiply by `__half2float(scales[n * 7 + (word_idx / 16)])`, and dot with `X` in FP32 registers!
- Across `4` iterations (`112 / 32`), the entire `896`-element row finishes, reduces via 5 `__shfl_down_sync` instructions, adds optional `bias[n]`, and lane `0` stores `Y[0, n]`.
- Measured on `1x896x4864`: **`16.5 us`** (`W4A16`) vs `32.7 us` (`BF16 cuBLAS`) vs `53.4 us` (unfused `dequant + cuBLAS`) — **`1.98x`** faster than `BF16` and **`3.24x`** faster than unfused!

## Architecture and data flow

```mermaid
flowchart LR
  subgraph Kernels["kernels/cuda/quant_gemm.cu (Native sm_120 CUBIN)"]
    DQ["ferrum_dequant_w8 / w4<br/>(coalesced VRAM dequant)"]
    W8["ferrum_w8a16_linear_nt<br/>(4 warps/blk, u32=4 weights)"]
    W4["ferrum_w4a16_linear_nt<br/>(4 warps/blk, u32=8 nibbles)"]
  end

  subgraph Engine["QuantizedCudaQwen2Engine (#![forbid(unsafe_code)])"]
    HYB{"M <= 16?"}
    HYB -->|"Decode (memory-bound)"| W4
    HYB -->|"Prefill (compute-bound)"| DQ --> CUBLAS["cuBLAS Tensor Cores"]
    GRAPH["Decode CUDA Graphs<br/>(buckets [1,2,4,8], 340 nodes)"]
    W4 --> GRAPH
  end

  subgraph Blackwell["Blackwell sm_120 cuBLASLt Native Probes"]
    FP8["CUDA_R_8F_E4M3<br/>94.5 TFLOPS (err=0.0)"]
    FP4["CUDA_R_4F_E2M1 + VEC16_UE4M3<br/>129.1 TFLOPS (err=0.0)"]
  end
```

## Implementation steps and code walkthrough

1. **Custom CUDA quantization kernels** — [`kernels/cuda/quant_gemm.cu`](../../kernels/cuda/quant_gemm.cu), registered in [`crates/ferrum-cuda/build.rs`](../../crates/ferrum-cuda/build.rs) and wrapped with full host bounds/alignment/dtype checks in [`crates/ferrum-cuda/src/kernels.rs`](../../crates/ferrum-cuda/src/kernels.rs):
   - `ferrum_dequant_w8_to_{f32,f16,bf16}` & `ferrum_dequant_w4_to_{f32,f16,bf16}`: coalesced dequantization kernels.
   - `ferrum_w8a16_linear_nt_{f32,f16,bf16}`: `Block = (128, 1, 1)` (`4` warps = `4` output rows), `TILE_M = 4` register tiling across batch rows, `uint32_t` 4-byte loads when `(K & 3) == 0` with tail-safe fallback, `__shfl_down_sync` FP32 warp reduction, optional fused bias.
   - `ferrum_w4a16_linear_nt_{f32,f16,bf16}`: same `4`-warp / `TILE_M = 4` mapping with `uint32_t` **8-nibble** loads when `(K & 7) == 0 && (G & 7) == 0` (guaranteed 4-byte aligned on every row) and FP16 (`__half`) per-group scales.
2. **Live Blackwell `sm_120` FP8 & NVFP4 `cuBLASLt` verification** — [`crates/ferrum-cuda/src/cublaslt.rs`](../../crates/ferrum-cuda/src/cublaslt.rs):
   - `CuBlasLtHandle::probe_fp8_e4m3_gemm`: configures `CUDA_R_8F_E4M3` (`28`), `FAST_ACCUM = 1`, device `A/B_SCALE_POINTER` (`2.0`, `1.0`), fills `W = 1.0 (0x38)` and `X = 0.5 (0x30)` so exact analytical output is `K as f32`, verifies `max_abs_err == 0.0`, and times 30 CUDA-event iterations.
   - `CuBlasLtHandle::probe_nvfp4_e2m1_gemm`: configures `CUDA_R_4F_E2M1` (`33`) with `CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3 = 1`, fills packed bytes with `0x22` (two `+1.0` E2M1 nibbles) and `UE4M3` scales with `0x38` (`+1.0`), verifies `max_abs_err == 0.0`, and times 30 CUDA-event iterations.
3. **Zero-`unsafe` GPU quantized Transformer engine** — [`crates/ferrum-engine/src/quant_cuda.rs`](../../crates/ferrum-engine/src/quant_cuda.rs) (`#![forbid(unsafe_code)]`):
   - `QuantizedCudaQwen2Engine`: stores packed `W8` (`i8` + `f32` scales) or `W4` (`u8` + `f16` scales) on GPU, ties `embed_tokens`/`lm_head` zero-copy when `quantize_lm_head == false`, fuses all P07 ops (`fused_add_rms_norm`, `fused_q_bias_rope`, `fused_kv_bias_rope_paged_write_ragged`, warp-coop/Split-K attention), and captures `[1, 2, 4, 8]` decode CUDA Graphs!
4. **Tests & RTX 5070 benchmark** — `gpu_ops::p08_t02_*`, `qwen2_inference::p08_t02_*`, and [`crates/ferrum-engine/examples/p08_t02_quant_gpu_bench.rs`](../../crates/ferrum-engine/examples/p08_t02_quant_gpu_bench.rs).

## Why this design? Alternatives and trade-offs

- **Why hybrid dispatch matters (honest `M >= 8` SIMT-vs-TensorCore crossover)**: Our warp-cooperative SIMT `W4A16` kernel beats `BF16 cuBLAS` by **`1.98x–2.18x`** at `M = 1`, but at `M = 8` (`54.1 us` vs `15.9 us`) and `M = 128` (`739.3 us` vs `68.9 us` unfused dequant+cuBLAS), `sm_120` Tensor Cores dominate scalar SIMT FMA by `3.4x–10.7x`. In production Marlin/CUTLASS mixed-input Tensor Core kernels (`W4A16` MMA), `M = 8..64` also stays fast; our clean hybrid boundary explains the exact physical crossover transparently.
- **Why `FP8`/`NVFP4` is verified as a native probe rather than replacing `W4A16` for `M = 1` decode**: Native `FP8`/`NVFP4` `cuBLASLt` Tensor Cores require **quantizing activations dynamically** (`A8`/`A4` with 16-element micro-scaling + swizzled scale layouts) and shine at compute-bound `M >= 16..1024` (**`66–129 TFLOPS`**!), whereas `M = 1` weight-only `W4A16` avoids activation quantization error and still delivers **`423.3 tok/s`**!

## Safety, complexity and memory costs

- **Zero `compute-sanitizer` findings** (`3/3` passes): `memcheck --leak-check full` & `racecheck` on `gpu_ops p08_t02` and `memcheck --leak-check full` on `qwen2_inference p08_t02` all reported **`0 bytes leaked in 0 allocations`**, **`0 errors`**, **`0 hazards`**.
- **Exact GPU Weight VRAM (`Qwen2.5-0.5B-Instruct`)**:
  - `BF16`: `942.3 MiB`
  - `W8A16` (`lm_bf16`): **`602.2 MiB`** (`-36.1%`)
  - `W4A16 G=128` (`lm_bf16`): **`435.7 MiB`** (`-53.8%`)
  - `W4A16 G=128` (`lm_w4`): **`502.7 MiB`** (`-46.7%`, fastest `B = 1` decode at **`423.3 tok/s`**!)

## Commands and actual test results

Environment: Windows 11 Build 26300, RTX 5070 Laptop GPU (`sm_120`, `36` SMs, Driver `616.56`), `rustc 1.101.0`, `nvcc 13.5.79`, `cublasLt64_13.dll`, `compute-sanitizer 2026.4.0.0`.

```powershell
cargo test --locked -p ferrum-cuda --features cuda --test gpu_ops -- p08_t02           # 1 passed
cargo test --locked -p ferrum-engine --features cuda --test qwen2_inference -- p08_t02 # 1 passed
# compute-sanitizer memcheck --leak-check full & racecheck (3 passes): 0 bytes leaked, 0 errors, 0 hazards
cargo run --release --locked -p ferrum-engine --features cuda --example p08_t02_quant_gpu_bench -- --model models/qwen2.5-0.5b-instruct --output benchmarks/results/p08_t02_quant_gpu_bench.json
```

### 1. Isolated Linear Kernels (`BF16`, `30` CUDA-event iters, `benchmarks/results/p08_t02_quant_gpu_bench.json`)

| Shape (`MxKxN`) | `BF16 cuBLAS` | Unfused `W4` Deq+cuBLAS | Fused `W8A16` | **Fused `W4A16` (`G=128`)** | `W4` vs `BF16` | `W4` vs Unfused |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `1x896x4864` (decode MLP) | `32.7 us` | `53.4 us` (`0.61x` slower) | **`18.9 us`** (`1.73x`) | **`16.5 us`** | **`1.98x`** | **`3.24x`** |
| `1x896x151936` (decode LM head) | `732.5 us` | `2,013.3 us` (`0.36x` slower) | **`401.1 us`** (`1.83x`) | **`336.0 us`** | **`2.18x`** | **`5.99x`** |
| `8x896x4864` (batch-8 crossover) | **`15.9 us`** | `50.6 us` | `35.8 us` | `54.1 us` | `0.29x` (honest TC win) | `0.93x` |
| `128x896x4864` (prefill) | **`35.5 us`** | `68.9 us` | `472.6 us` | `739.3 us` | `0.05x` (hybrid uses Deq+TC!) | `0.09x` |

### 2. Live Blackwell `sm_120` Native `FP8 E4M3` & `NVFP4 E2M1` Tensor Core Verification

| Format (Native `cublasLt64_13.dll`) | Shape | Supported? | Heuristic Algos | `max_abs_err` | `p50` Time | **Achieved Tensor Core TFLOPS** |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: |
| `fp8_e4m3_tensor_core` (`CUDA_R_8F_E4M3`) | `16x896x4864` | **YES** | `8` | **`0.0`** | `16.9 us` | `8.25 TFLOPS` |
| `nvfp4_e2m1_vec16_ue4m3` (`CUDA_R_4F_E2M1`) | `16x896x4864` | **YES** | `8` | **`0.0`** | `12.9 us` | `10.81 TFLOPS` |
| `fp8_e4m3_tensor_core` (`CUDA_R_8F_E4M3`) | `128x896x4864` | **YES** | `8` | **`0.0`** | `16.8 us` | **`66.28 TFLOPS`** |
| `nvfp4_e2m1_vec16_ue4m3` (`CUDA_R_4F_E2M1`) | `128x896x4864` | **YES** | `8` | **`0.0`** | `16.6 us` | **`67.18 TFLOPS`** |
| `fp8_e4m3_tensor_core` (`CUDA_R_8F_E4M3`) | `1024x1024x1024` | **YES** | `8` | **`0.0`** | `22.7 us` | **`94.52 TFLOPS`** |
| `nvfp4_e2m1_vec16_ue4m3` (`CUDA_R_4F_E2M1`) | `1024x1024x1024` | **YES** | `8` | **`0.0`** | `16.6 us` | **`129.06 TFLOPS`** |

### 3. End-to-End `Qwen/Qwen2.5-0.5B-Instruct` Decode (`ctx = 128`, CUDA Graphs, `30` iters)

| Engine Variant | Weight VRAM (`MiB`) | `B = 1` Latency | **`B = 1` Throughput** | `B = 1` vs BF16 | `B = 8` Latency | `B = 8` Throughput | `B = 8` vs BF16 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bf16_p07_graph` (baseline) | `942.3 MiB` | `4.007 ms` | `249.6 tok/s` | `1.00x` | `6.820 ms` | `1,173.0 tok/s` | `1.00x` |
| `w8a16_lm_bf16_graph` | **`602.2 MiB`** | `3.326 ms` | **`300.6 tok/s`** | **`1.20x`** | **`6.515 ms`** | **`1,228.0 tok/s`** | **`1.05x`** |
| `w8a16_lm_w8_graph` | `732.6 MiB` | `2.909 ms` | **`343.8 tok/s`** | **`1.38x`** | `6.707 ms` | **`1,192.7 tok/s`** | **`1.02x`** |
| `w4a16_g64_lm_bf16_graph` | **`441.1 MiB`** | `2.950 ms` | **`339.0 tok/s`** | **`1.36x`** | `8.830 ms` | `906.0 tok/s` | `0.77x` (SIMT crossover) |
| `w4a16_g128_lm_bf16_graph` | **`435.7 MiB`** | `3.016 ms` | **`331.5 tok/s`** | **`1.33x`** | `8.334 ms` | `959.9 tok/s` | `0.82x` (SIMT crossover) |
| **`w4a16_g128_lm_w4_graph`** | **`502.7 MiB`** | **`2.363 ms`** | **`423.3 tok/s`** | **`1.70x`** | `9.096 ms` | `879.5 tok/s` | `0.75x` (SIMT crossover) |

## Failures and debugging notes

1. **Method naming mismatch (`vram_weight_bytes` vs `weight_vram_bytes`)**: `CudaQwen2Engine` exposed `weight_vram_bytes()` while `QuantizedCudaQwen2Engine` initially exposed `vram_weight_bytes()`; aligned both engines to expose `weight_vram_bytes()` cleanly.
2. **Honest `B = 8` `W4A16` negative result**: At `B = 8`, `HYBRID_PREFILL_CROSSOVER_M = 16` still routed `M = 8` through scalar SIMT `w4a16_linear_nt` (`54.1 us` vs `15.9 us` BF16 Tensor Cores), causing `B = 8` `W4A16` (`880–960 tok/s`) to trail `BF16` (`1,173 tok/s`) while `B = 1` soared to **`423.3 tok/s`** (`1.70x`). Preserved honestly in raw JSON and tables!

## Interview questions and answers

1. **Why is unfused `W4` dequantization + `cuBLAS` `2.75x` *slower* than plain `BF16` at `M = 1` (`1x896x151936`)?**
2. **Why did `ferrum_w4a16_linear_nt` require `(K & 7) == 0` before casting the packed row pointer to `const uint32_t*`?**
3. **Why did `W4A16` beat `BF16` by `1.70x` at `B = 1` (`423.3 tok/s`) yet fall behind `BF16` at `B = 8` (`880` vs `1,173 tok/s`)?**
4. **What is the concrete architectural difference between `W4A16` storage compression and Blackwell `NVFP4` (`CUDA_R_4F_E2M1 + VEC16_UE4M3`) native arithmetic?**
5. **Why can a quantized `W4A16` model (`503 MiB`, `2.36 ms/tok`) serve as a strong speculative draft model for our `BF16` target (`942 MiB`, `4.01 ms/tok`)?**

### Answers
1. Dequantizing `W4` to `BF16` in VRAM reads `70 MB` packed + writes `272 MB` BF16, and `cuBLAS` immediately reads `272 MB` BF16 back — `614 MB` total DRAM traffic (`2.26x` more than simply reading `272 MB` BF16 weights once!). Register-fused `W4A16` reads only `70 MB` once (`336 us` vs `2,013 us` = `5.99x` faster).
2. Each row of `W4` stores `K / 2` bytes. For every row `n` (`packed + n * (K / 2)`) to start on a 4-byte aligned address required by 32-bit `LDG.E` loads, `K / 2` must be divisible by `4`, i.e., `K % 8 == 0`!
3. At `B = 1`, linear layers are purely memory-bandwidth-bound, so reading `3.88x` fewer bytes wins decisively (`423.3` vs `249.6 tok/s`). At `B = 8`, our scalar SIMT dequant kernel (`TILE_M = 4`, no Tensor Core MMA instructions) hits compute/unpack latency (`54.1 us`), whereas `cuBLAS` `BF16` executes `8`-row Tensor Core MMAs in `15.9 us`.
4. `W4A16` uses `INT4` strictly to compress weight storage in VRAM and unpacks weights into `FP32` scalar FMA registers; **Blackwell `NVFP4`** quantizes *both* operands (`W` and `X`) to 4-bit `E2M1` floats with hardware-decoded per-16 `UE4M3` micro-scales fed directly into Blackwell `sm_120` FP4 Tensor Cores (**`129.1 TFLOPS`** measured on `1024^3`!).
5. Both models share the exact same `151,936`-token vocabulary, fit together in `1.44 GiB` (`18%` of `7.93 GiB` VRAM), run `1.70x` faster per draft token, and share nearly identical learned representations — giving high speculative acceptance rates while Target `BF16` guarantees zero quality loss!

## Hands-on exercise

1. Run `p08_t02_quant_gpu_bench` on your RTX 5070 and inspect `benchmarks/results/p08_t02_quant_gpu_bench.json`:
   ```powershell
   cargo run --release --locked -p ferrum-engine --features cuda --example p08_t02_quant_gpu_bench -- --model models/qwen2.5-0.5b-instruct --output benchmarks/results/p08_t02_quant_gpu_bench.json
   ```
2. Lower `HYBRID_PREFILL_CROSSOVER_M` in `crates/ferrum-engine/src/quant_cuda.rs` from `16` to `4` and re-run `B = 8` `w4a16_g128_lm_bf16_graph` to see how switching `B = 8` to `dequant + cuBLAS` changes the crossover point.

## Sources and next step

- Raw P08-T02 artifact: [`benchmarks/results/p08_t02_quant_gpu_bench.json`](../../benchmarks/results/p08_t02_quant_gpu_bench.json).
- CUDA 13.5 headers verified directly: `library_types.h` (`CUDA_R_8F_E4M3 = 28`, `CUDA_R_4F_E2M1 = 33`), `cublasLt.h` (`CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3 = 1`).
- **Next step**: [P08-T03](P08-T03-speculative-decoding-rejection-sampling-and-kv-rollback.md) — Speculative Decoding (Exact Greedy Match, Distribution-Preserving Rejection Sampling, and Paged/Contiguous KV Rollback)!
