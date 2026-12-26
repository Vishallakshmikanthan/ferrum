# P08-T01: Weight-Only INT8 and Groupwise INT4 Quantization, Packing, Reference Matmul, and Perplexity
Status: verified

## What problem does this solve?

In [P07-T03](P07-T03-persistent-metadata-and-cuda-graphs-for-decode-buckets.md), FERRUM pushed single-stream `BF16` decode of `Qwen/Qwen2.5-0.5B-Instruct` on the RTX 5070 Laptop GPU to **`191.1 tok/s`** (`5.23 ms/step`), reaching **`59.6%`** of our empirical `317.73 GB/s` GDDR7 DRAM bandwidth ceiling. At batch size `B = 1`, arithmetic intensity is only `1.01 FLOP/Byte`: the GPU spends almost the entire step waiting for **`942.3 MiB`** (`988.1 MB`) of `BF16` weights to stream from VRAM into registers.

No amount of `BF16` kernel fusion can cross the physical floor $\frac{988\text{ MB}}{317.7\text{ GB/s}} \approx 3.11\text{ ms/tok}$ (`~321 tok/s`). To shrink memory footprint AND reduce bytes moved per token, modern inference engines use **weight-only quantization** (`W8` per-row INT8 and `W4` groupwise INT4): store linear projection matrices as compact integers with floating-point scale factors, keep activations in floating point, and dequantize weights during matrix multiplication.

This matters to AI infrastructure because quantization directly governs:
1. **Model capacity & KV cache headroom** on consumer and edge GPUs (`8 GiB` VRAM).
2. **Memory-bandwidth-bound decode latency** (fewer bytes read per token).
3. **Accuracy-vs-compression trade-offs**, which MUST be measured quantitatively with teacher-forced **perplexity (PPL)** and weight reconstruction metrics rather than eyeballing text.

## Prerequisites and glossary

Read [P01-T02](P01-T02-cpu-reference-ops-and-pytorch-differential-tests.md), [P03-T02](P03-T02-qwen2-forward-pass-cpu-fp32-and-gpu-fp16-bf16.md), [P07-T01](P07-T01-profiling-nvtx-and-roofline-analysis.md), and [GLOSSARY.md](GLOSSARY.md) first.

| Term | Acronym | Plain definition |
| :--- | :--- | :--- |
| Weight-Only Quantization | `W8A16` / `W4A16` | Storing weight matrices as low-bit integers (`INT8` or `INT4`) while keeping activations in floating point (`FP32`/`BF16`), targeting memory-bandwidth-bound LLM decode. |
| Symmetric Per-Row Quantization | — | Assigning one positive scale factor $s_n = \max_k |W_{n,k}| / q_{\max}$ per output row $n$, mapping `0.0` exactly to integer `0` with no zero-point offset. |
| Groupwise Quantization | — | Partitioning each weight row of width $K$ into contiguous groups of $G$ elements (`G = 128` or `G = 64`), each with its own scale $s_{n,g}$, so local outliers do not degrade the entire row. |
| Nibble Packing | — | Packing two 4-bit quantized weights into one `u8` byte: low 4 bits (`byte & 0x0F`) hold even column `2i`, high 4 bits (`byte >> 4`) hold odd column `2i + 1`. |
| Offset-Binary `S4` Encoding | — | Storing signed 4-bit integers $q \in [-7, +7]$ as unsigned 4-bit nibbles $u = q + 8 \in [1, 15]$ so unpacking is a branchless `(nibble as i8) - 8`. |
| Bits Per Weight | BPW | Average storage bits per weight including scale metadata: for `W4` with group size $G$ and `FP16` scales, $\text{BPW} = 4 + 16 / G$ (`4.125` BPW at $G = 128$, `4.25` BPW at $G = 64$). |
| Perplexity | PPL | Exponentiation of mean teacher-forced next-token negative log-likelihood: $\text{PPL} = \exp\left(-\frac{1}{T-1}\sum_{t=0}^{T-2} \log p(x_{t+1} \mid x_{\le t})\right)$; lower means better language-modeling fidelity. |

## Worked example (small numbers)

Quantize a `1 x 4` weight row $W = [-0.75,\; 0.25,\; 1.40,\; -0.10]$ with input $X = [2.0,\; -1.0,\; 0.5,\; 4.0]$:
- Exact FP32 dot product: $y_{\text{exact}} = 2(-0.75) + (-1)(0.25) + 0.5(1.40) + 4(-0.10) = \mathbf{-1.4500}$.
- **Per-row Symmetric `INT8` (`qmax = 127`)**:
  - Scale: $s = 1.40 / 127 \approx 0.01102362$.
  - Quantized `i8`: $q = [-68, 23, 127, -9]$.
  - Dot product: $\hat{y}_{\text{int8}} \approx \mathbf{-1.4496}$ (error `0.0004`).
- **Groupwise Symmetric `INT4` (`G = 4`, `qmax = 7`, offset-binary `+8`)**:
  - Scale: $s = 1.40 / 7 = 0.2000$.
  - Signed `q` $\in [-7, +7]$: $[-4, 1, 7, -1]$; unsigned nibbles (`q + 8`): $[4, 9, 15, 7]$.
  - Packed bytes (`lo | (hi << 4)`): `[0x94, 0x7F]` (`2` bytes vs `8` BF16 bytes = `4x` smaller).
  - Unpacked & dequantized $\hat{W} = [-0.80, 0.20, 1.40, -0.20]$; dot product $\hat{y}_{\text{int4}} = \mathbf{-1.90}$.
  - Verified verbatim in `ferrum-tensor::quant::tests::hand_computed_worked_example_matches_p08_t01_lesson`.

## Architecture and data flow

```mermaid
flowchart LR
  W["Qwen2Weights<br/>(Safetensors BF16/FP32)"] --> Q8["QuantizedInt8Matrix<br/>i8[N,K] + scale[N]"]
  W --> Q4["QuantizedInt4Matrix<br/>packed u8[N,K/2] + scale[N,K/G]"]
  Q8 --> CPU["QuantizedCpuQwen2Engine<br/>(zero-unsafe reference forward_all_logits)"]
  Q4 --> CPU
  CPU --> PPL["evaluate_perplexity_from_logits<br/>(FP64 stable log-sum-exp)"]
  CPU -.->|"to_dequantized_weights (differential check)"| GPU["CudaQwen2Engine F32/BF16<br/>(max diff <= 5.5e-4 vs CPU)"]
  GPU --> PPL
```

## Implementation steps and code walkthrough

1. **Quantization formats, packing, and reference matmul** — [`crates/ferrum-tensor/src/quant.rs`](../../crates/ferrum-tensor/src/quant.rs) (`#![forbid(unsafe_code)]`, re-exported in [`crates/ferrum-tensor/src/lib.rs`](../../crates/ferrum-tensor/src/lib.rs)):
   - `QuantScheme` (`Int8PerRow`, `Int4Groupwise { group_size }`) and `QuantErrorStats` / `compute_quant_error_stats` (lines 27–109).
   - `QuantizedInt8Matrix` (lines 112–288): validates checked `rows * cols`, rejects non-finite weights, handles all-zero rows safely (`scale = 1.0`), and implements `dequantize_f32` and zero-alloc `linear_nt_into` factoring `scale` outside the inner `K` dot loop.
   - `pack_int4_pair` / `unpack_int4_pair` & `QuantizedInt4Matrix` (lines 291–505): enforces `group_size > 0`, `group_size % 2 == 0`, `cols % group_size == 0`, packs `2` weights per byte in offset-binary `+8` format, and computes per-group `group_dot * scale` inside `linear_nt_into`.
2. **All-token logits & KV rollback prep** — [`crates/ferrum-engine/src/kv_cache.rs`](../../crates/ferrum-engine/src/kv_cache.rs), [`crates/ferrum-engine/src/forward_cpu.rs`](../../crates/ferrum-engine/src/forward_cpu.rs), [`crates/ferrum-engine/src/forward_cuda.rs`](../../crates/ferrum-engine/src/forward_cuda.rs):
   - Added `CpuKvCache::truncate` and `GpuKvCache::truncate` for safe rollback.
   - Added `forward_all_logits(&self, token_ids, cache) -> Result<Vec<f32>>` returning `[seq_len * vocab_size]` logits on both CPU and CUDA engines (reused for both teacher-forced perplexity here and speculative verification in P08-T03).
3. **Quantized CPU Qwen2 engine & perplexity evaluator** — [`crates/ferrum-engine/src/quant_cpu.rs`](../../crates/ferrum-engine/src/quant_cpu.rs) (`#![forbid(unsafe_code)]`, exported in [`crates/ferrum-engine/src/lib.rs`](../../crates/ferrum-engine/src/lib.rs)):
   - `evaluate_perplexity_from_logits` (lines 79–139): computes exact teacher-forced cross-entropy in FP64 with max-logit shift and explicit non-finite/OOB guards.
   - `QuantizedCpuQwen2Engine::from_weights` (lines 235–390): quantizes all `7 * 24 = 168` decoder linear projections (and optionally `lm_head`), tracks exact `QuantizedMemoryReport` (`bf16_linear_bytes`, `quantized_linear_bytes_fp16_scales`, `mean_weight_rmse`, `min_weight_cosine`), and exposes `to_dequantized_weights` for fast GPU cross-checking.
4. **Fixed licensed fixture & benchmark** — [`tests/fixtures/p08_perplexity_sample.txt`](../../tests/fixtures/p08_perplexity_sample.txt) (`MIT OR Apache-2.0`, `252` Qwen2.5 tokens) and [`crates/ferrum-engine/examples/p08_t01_quant_eval.rs`](../../crates/ferrum-engine/examples/p08_t01_quant_eval.rs).

## Why this design? Alternatives and trade-offs

- **Symmetric `[-7, +7]` offset-binary (`+8`) vs Asymmetric `U4` (`scale + zero_point`)**: Symmetric quantization stores only `1` scale per group (`4.125` BPW vs `4.25` BPW at `G = 128`), preserves exact `0.0`, and keeps inner CUDA dequant loops simpler in P08-T02. Trade-off: asymmetric quantization can recover a few PPL points on skewed distributions at extra per-group metadata cost.
- **Tied `embed_tokens`/`lm_head` insight on `0.5B` models**: In `Qwen2.5-0.5B-Instruct`, `embed_tokens` (`[151936, 896]` = `272.3 MB` in `BF16`) accounts for `27.6%` of total model size and is tied to `lm_head`. Keeping `lm_head` tied in `BF16` yields smaller total VRAM (`456.9 MB` vs `527.1 MB` when creating a separate quantized `lm_head`) AND significantly better `W4` perplexity (`131.29` vs `146.44` at `G = 64`).
- **Group size `G = 64` vs `G = 128`**: Halving `G` from `128 -> 64` adds only **`5.6 MB`** (`+1.2%` of total model size) while cutting `W4` perplexity error by **`11.8` PPL points** (`143.05 -> 131.29`, `min_cosine` `0.9806 -> 0.9852`).

## Safety, complexity and memory costs

- **Zero `unsafe` code**: Both `ferrum-tensor::quant` and `ferrum-engine::quant_cpu` compile under `#![forbid(unsafe_code)]` with checked multiplication, strict `cols % group_size == 0` validation, and explicit NaN/Inf rejection.
- **Memory footprint on `Qwen2.5-0.5B-Instruct` (`494.0M` params, `988.1 MB` `BF16`)**:
  - Decoder linear layers (`715.7 MB` `BF16`): **`358.4 MB`** in `W8` (`2.00x`), **`184.5 MB`** in `W4 G=128` (`3.88x`), **`190.1 MB`** in `W4 G=64` (`3.76x`).
  - Full model (`lm_head` tied `BF16`, `FP16` scales): **`630.8 MB`** in `W8` (`1.57x`), **`456.9 MB`** in `W4 G=128` (`2.16x`), **`462.5 MB`** in `W4 G=64` (`2.14x`).

## Commands and actual test results

Environment: Windows 11 Build 26300, Intel Core Ultra 7 255HX, RTX 5070 Laptop GPU (`sm_120`), `rustc 1.101.0`, `PyTorch 2.12.0+cu128`, `transformers 5.27.1`, pinned `Qwen/Qwen2.5-0.5B-Instruct`.

```powershell
cargo test --locked -p ferrum-tensor quant        # 4 passed, 0 failed
cargo test --locked -p ferrum-engine quant_cpu    # 2 passed, 0 failed
cargo run --release --locked -p ferrum-engine --features cuda --example p08_t01_quant_eval -- --model models/qwen2.5-0.5b-instruct --fixture tests/fixtures/p08_perplexity_sample.txt --output benchmarks/results/p08_t01_quant_perplexity.json
```

### 1. Real `Qwen2.5-0.5B-Instruct` Perplexity & Memory (`252` tokens, `benchmarks/results/p08_t01_quant_perplexity.json`)

Cross-check vs HuggingFace `transformers 5.27.1` `BF16` on identical `252` tokens: **`HF BF16 NLL = 4.6499` (`PPL = 104.57`)** vs **FERRUM `BF16 NLL = 4.6477` (`PPL = 104.34`)** — within `0.0022` nats!

| Variant | Decoder Linear (`MB`) | Linear Ratio | Total GPU Est (`MB`) | Mean RMSE | Min Cosine | Mean NLL | **Perplexity** | Delta vs BF16 | CPU vs GPU Max Diff (tok 0) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bf16_baseline` (`cuda_bf16`) | `715.7` | `1.00x` | `988.1` | `0.0` | `1.00000` | `4.6477` | **`104.34`** | `0.00` | — |
| `w8_per_row_lm_fp16` | `358.4` | **`2.00x`** | **`630.8`** (`1.57x`) | `2.09e-4` | `0.99989` | `4.6397` | **`103.51`** | `-0.83` (F32 act) | `5.46e-4` |
| `w8_per_row_lm_int8` | `358.4` | **`2.00x`** | `767.3` (`1.29x`) | `2.09e-4` | `0.99989` | `4.6458` | **`104.14`** | `-0.20` (F32 act) | `5.47e-4` |
| `w4_g64_lm_fp16` | `190.1` | **`3.76x`** | **`462.5`** (`2.14x`) | `2.49e-3` | `0.98516` | `4.8774` | **`131.29`** | `+26.95` | `3.34e-5` |
| `w4_g64_lm_int4` | `190.1` | **`3.76x`** | `534.8` (`1.85x`) | `2.49e-3` | `0.98516` | `4.9866` | `146.44` | `+42.10` | `3.43e-5` |
| `w4_g128_lm_fp16` | `184.5` | **`3.88x`** | **`456.9`** (`2.16x`) | `2.80e-3` | `0.98064` | `4.9632` | **`143.05`** | `+38.71` | `1.03e-4` |
| `w4_g128_lm_int4` | `184.5` | **`3.88x`** | `527.1` (`1.87x`) | `2.79e-3` | `0.98064` | `5.0982` | `163.74` | `+59.40` | `1.08e-4` |

### 2. CPU Reference Quantized Matmul Latency (Real Layer 0 `gate_proj`, `1x896x4864`, `15` iters)

| Kernel (`CPU`, release) | Storage (`MB`) | Compression vs BF16 | `p50` Latency | Speedup vs FP32 | Weight Cosine |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `cpu_fp32_linear` | `17.43` | `0.50x` | `2.703 ms` | `1.00x` | `1.00000` |
| `cpu_w8_per_row_linear` | `4.37` | `2.00x` | **`1.922 ms`** | **`1.41x`** | `0.99996` |
| `cpu_w4_g128_linear` | `2.25` | `3.88x` | **`1.670 ms`** | **`1.62x`** | `0.99259` |
| `cpu_w4_g64_linear` | `2.32` | `3.76x` | **`1.539 ms`** | **`1.76x`** | `0.99391` |

## Failures and debugging notes

1. **Strict `group_size` divisibility caught test assumption**: Our synthetic `tiny_test_qwen2_config()` has `intermediate_size = 24`, so testing `group_size = 16` triggered `InvalidShape: INT4 cols (24) must be an exact multiple of group_size (16)` — confirming our guard works cleanly. Switched synthetic fixture test to `group_size = 8` (real `Qwen2.5-0.5B` has `hidden = 896` and `inter = 4864`, both divisible by `32`, `64`, and `128`).
2. **Independent perplexity sanity check**: Because raw non-ChatML technical jargon yielded `PPL = 104.34` on `Qwen2.5-0.5B-Instruct`, we immediately cross-checked against HuggingFace `transformers 5.27.1` on the exact same `252` tokens (`HF PPL = 104.57`, `0.0022` nat agreement), proving zero indexing or softmax bugs in `forward_all_logits`.

## Interview questions and answers

1. **Why does groupwise `INT4` (`G = 64` or `128`) dramatically outperform per-row `INT4` on LLM weights?**
2. **How does offset-binary `+8` nibble packing let a CPU or GPU unpack two 4-bit signed weights without branching?**
3. **Why did quantizing `lm_head` on `Qwen2.5-0.5B-Instruct` actually *increase* total model memory when `embed_tokens` stayed in `BF16`?**
4. **Why did `w8_per_row_lm_fp16` achieve slightly *lower* perplexity (`103.51`) than `bf16_baseline` (`104.34`) in our table?**
5. **Even on a single CPU core without AVX-512 INT4 instructions, why did `cpu_w4_g64_linear` run `1.76x` faster than `cpu_fp32_linear` on `1x896x4864`?**

### Answers
1. Transformer projection rows often contain a few large-magnitude outlier weights. With per-row `INT4` (only 15 discrete bins `[-7, +7]`), one large outlier forces the row's scale so high that 99% of normal weights collapse to `0`. Groupwise scaling confines each outlier to its `64` or `128`-element group, preserving precision across the rest of the row (`PPL` improved `143.05 -> 131.29` moving `G = 128 -> 64`).
2. Adding `+8` shifts signed `[-8, +7]` into unsigned `[0, 15]`, which fits cleanly in 4 bits with zero sign-extension branches: `q0 = (byte & 0x0F) - 8` and `q1 = (byte >> 4) - 8` compile directly to mask/shift/subtract instructions.
3. Because `Qwen2.5-0.5B-Instruct` ties `embed_tokens` and `lm_head` into one shared `272.3 MB` `BF16` matrix (`tie_word_embeddings = true`). Keeping `embed_tokens` in `BF16` for lookup while storing a *second*, quantized copy for `lm_head` adds `+70 MB` (`W4`) or `+136 MB` (`W8`) to total storage.
4. `bf16_baseline` ran with `BF16` activations (`7`-bit mantissa), whereas `w8_per_row` evaluated `W8` weights (nearly lossless `cosine = 0.99989`) inside `FP32` activations (`23`-bit mantissa). The cleaner `FP32` activation path slightly outweighed the tiny `INT8` weight rounding noise.
5. At `M = 1`, matrix-vector multiply is memory-bandwidth-bound on CPU too! `17.43 MB` of `FP32` weights overflows L2 cache and streams from main RAM/L3, whereas `2.32 MB` of nibble-packed `INT4` fits right inside fast CPU L2/L3 cache (`7.5x` fewer bytes transferred).

## Hands-on exercise

1. Re-run `p08_t01_quant_eval` on `tests/fixtures/p08_perplexity_sample.txt` and verify your results against `benchmarks/results/p08_t01_quant_perplexity.json`:
   ```powershell
   cargo run --release --locked -p ferrum-engine --features cuda --example p08_t01_quant_eval -- --model models/qwen2.5-0.5b-instruct --fixture tests/fixtures/p08_perplexity_sample.txt --output benchmarks/results/p08_t01_quant_perplexity.json
   ```
2. Add a `G = 32` variant (`QuantScheme::Int4Groupwise { group_size: 32 }`) and measure how much closer `W4` perplexity gets to `BF16` (`104.34`) versus its extra `+11.2 MB` scale storage cost.

## Sources and next step

- Raw P08-T01 artifact: [`benchmarks/results/p08_t01_quant_perplexity.json`](../../benchmarks/results/p08_t01_quant_perplexity.json).
- Fixed Apache-2.0 text fixture: [`tests/fixtures/p08_perplexity_sample.txt`](../../tests/fixtures/p08_perplexity_sample.txt).
- **Next step**: [P08-T02](P08-T02-fused-dequant-gemm-and-blackwell-fp8-nvfp4.md) — fused `W8A16` / `W4A16` warp-cooperative CUDA kernels, `QuantizedCudaQwen2Engine` with CUDA Graphs, and live Blackwell `sm_120` FP8 / NVFP4 hardware verification!
