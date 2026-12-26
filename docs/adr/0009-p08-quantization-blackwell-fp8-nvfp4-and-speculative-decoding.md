# ADR 0009: Weight-Only Quantization, Fused Dequant GEMM, Blackwell FP8/NVFP4 Probes, and Speculative Decoding

- **Status**: Accepted (Phase P08, verified 2026-12-26)
- **Date**: 2026-12-26
- **Deciders**: FERRUM engineering & learning contract (`AGENTS.md`, `IMPLEMENTATION.md`)

## Context

After P07, BF16 decode on the RTX 5070 Laptop GPU (`sm_120`) reached `191.1 tok/s` at `B = 1`. That is about 60% of the measured `317.73 GB/s` DRAM bandwidth. Each token streams `942.3 MiB` of weights. More kernel work cannot cut that. Two levers remain: fewer bytes per weight (quantization) and more tokens per weight read (speculative decoding).

The engineering contract adds limits: no `unsafe` outside `ferrum-cuda`, no hidden fallback to Python or PyTorch, no unsupported hardware claims, and an honest split between "stored in a small format" and "computed in a small format".

## Decision

1. **Weight-only formats, defined in safe Rust** (`crates/ferrum-tensor/src/quant.rs`).
   - `INT8` symmetric per row (`scale = max|w| / 127`).
   - `INT4` symmetric per group (`scale = max|w| / 7`, group size `64` or `128`, group size must be even and divide `cols`), offset-binary nibbles (`q + 8`), low nibble = even `k`, high nibble = odd `k`. FP16 scales in the GPU kernel.
   - Activations stay BF16/FP16/FP32 (`W8A16`, `W4A16`). No activation quantization, so no calibration set is needed.
   - `embed_tokens` and `lm_head` are tied in Qwen2.5-0.5B. Quantizing the LM head separately made total bytes larger in the P08-T01 measurement (`527.1 MB` vs `456.9 MB`) and gave worse perplexity (`163.74` vs `143.05`). The `lm_w4` / `lm_w8` variants in the GPU benchmark are measured, not assumed.
2. **Quality is measured, not assumed.** Perplexity on a fixed Apache-2.0 text sample (`tests/fixtures/p08_perplexity_sample.txt`, 252 tokens), cross-checked against HuggingFace `transformers 5.27.1` (`104.57` vs FERRUM `104.34`).
3. **Fused dequantization inside the GEMV kernel** (`kernels/cuda/quant_gemm.cu`) for `M < 16`. For larger `M` the engine dequantizes to a temporary BF16 tile and calls `cuBLAS` (`HYBRID_PREFILL_CROSSOVER_M = 16`). A SIMT kernel cannot beat Tensor Cores at larger `M`. The measurements confirm this (`M = 8` and `M = 128`).
4. **FP8 / NVFP4 are probe-only.** `probe_fp8_e4m3_gemm` and `probe_nvfp4_e2m1_gemm` in `cublaslt.rs` run real `cuBLASLt` Tensor Core GEMMs on `sm_120` and report `supported`, algorithm count, timing and `max_abs_err`. They are not wired into the model. Reason: the model needs calibration, FP8 activation scaling and per-layer accuracy work that P08 does not cover. Claiming FP8/NVFP4 inference would be false.
5. **Speculative decoding behind one trait** (`SpeculativeBackend`). Two modes with different guarantees:
   - `Greedy`: accept while the draft equals the target argmax. Same tokens as target greedy decoding, up to floating-point batching effects. Not distribution-preserving.
   - `StochasticRejection { temperature, top_k, top_p }`: accept with `min(1, p/q)`, resample rejections from `norm(max(0, p - q))`. Preserves the target distribution exactly. Verified with a chi-squared test and a negative control.
6. **KV rollback by length.** `truncate` for contiguous caches. `BlockAllocator::rollback_table` for paged caches (blocks go back behind completion fences). A full-accept round leaves the draft one token behind, fixed by `pending_draft_catchup`.
7. **Draft = quantized copy of the target.** It shares the tokenizer by construction and needs no extra checkpoint. A vocabulary-size check rejects unrelated pairs.
8. **Adaptive draft length** (`AdaptiveDraftController`): EMAs of acceptance and of draft/verify latency choose `K` in `[min_k, max_k]` to maximize expected tokens per millisecond. `K = 0` bypass exists but is off by default.

## Consequences

Measured (RTX 5070 Laptop, Qwen2.5-0.5B-Instruct, single runs):

| Result | Value |
| :--- | :--- |
| Linear layer `1x896x4864`, BF16 → fused `W4A16` | `32.7 → 16.5 us` (`1.98x`) |
| LM head `1x896x151936`, BF16 → fused `W4A16` | `732.5 → 336.0 us` (`2.18x`) |
| E2E decode `B = 1`, BF16 → `W4A16 G128 lm_w4` | `249.6 → 423.3 tok/s` (`1.70x`), VRAM `942 → 503 MiB` |
| E2E decode `B = 8`, `W4A16` | `0.75x–0.82x` of BF16 (honest loss) |
| Perplexity: BF16 / `W8` / `W4 G64` / `W4 G128` | `104.34` / `103.51` / `131.29` / `143.05` |
| Speculative, `W8A16` draft, greedy | `1.04x–1.18x`, acceptance `96–100%` |
| Speculative, `W4A16` draft, greedy | `0.73x–0.86x`, acceptance `46–77%` |
| Stochastic rejection | `0.74x–0.77x` (CPU softmax over 151,936 logits) |
| Native `FP8 E4M3` / `NVFP4 E2M1` probes (`1024^3`) | `94.52` / `129.06 TFLOPS`, `max_abs_err = 0.0` |
| Safety | `0` sanitizer findings, `0` KV leaks in 14 speculative runs |

Trade-offs and limits we accept:

- `W4` costs quality (`PPL +27` at G64, `+39` at G128). `G64` is `11.8` PPL better than `G128` for `+5.6 MB`.
- `W4A16` fused kernels are a `B = 1` tool. The hybrid dispatch keeps prefill fast but does not fix `B = 8`.
- BF16 greedy speculative output can differ from baseline after a near-tie token (`M = 1` vs `M = K + 1` reduction order). The report shows this as a failed match. FP32 tests prove the algorithm.
- `W4A16` drafts do not pay off on a 0.5B target. A larger target model is the fair test (future work).
- Stochastic sampling runs on the CPU. GPU sampling is future work.
- Known open issue: parallel `cublasLtCreate` calls from two threads failed in the test suite (about 80% of parallel runs). The tests are serialized. See `docs/STATUS.md`.

## Alternatives considered

- **GPTQ/AWQ calibration.** Better 4-bit quality, but needs a calibration pipeline and more code than P08 allows. Round-to-nearest with small groups is simple and honest. Candidate for later.
- **Activation quantization (`W8A8`).** Needs calibration and outlier handling. Out of scope.
- **Separate small draft model.** No compatible Qwen2 checkpoint is vendored, and licensing and revision pinning would be needed. The quantized copy avoids both.
- **Tree / multi-candidate speculation.** More acceptance, more complexity. Not needed to meet the gate.
- **FP8 model path.** Rejected for P08 (see Decision 4).

## References

- [P08-T01](../learning/P08-T01-weight-only-int8-int4-quantization-and-perplexity.md), [P08-T02](../learning/P08-T02-fused-dequant-gemm-and-blackwell-fp8-nvfp4.md), [P08-T03](../learning/P08-T03-speculative-decoding-rejection-sampling-and-kv-rollback.md), [P08-T04](../learning/P08-T04-adaptive-drafting-and-p08-gate.md)
- Leviathan et al., 2023; Chen et al., 2023.
