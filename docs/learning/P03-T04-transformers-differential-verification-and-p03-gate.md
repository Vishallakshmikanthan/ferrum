# P03-T04: Layer-by-Layer and Logit Differential Verification Against HuggingFace Transformers (P03 Gate)
Status: verified

## What problem does this solve?

Generating text that looks fluent in English is **never** sufficient proof of a correct inference engine. A single subtle bug — forgetting Qwen2's `q_proj`/`k_proj`/`v_proj` biases, transposing `W` incorrectly, using `10_000` instead of `1_000_000` for `rope_theta`, misaligning KV cache strides, or mismatching the ChatML template — can still output plausible prose while silently degrading probabilities and breaking downstream benchmarks.

In P03-T04, we built a reproducible differential verification suite comparing FERRUM (**CPU FP32**, **CUDA FP32**, **CUDA BF16**, and **CUDA FP16** — zero Python or PyTorch in runtime) directly against **HuggingFace `transformers 5.27.1`** (`Qwen2ForCausalLM` + `AutoTokenizer`) on the exact pinned `Qwen/Qwen2.5-0.5B-Instruct` revision (`7ae557604adf67be50417f59c2c2f167def9a775`):
1. Exact ChatML and raw tokenization parity across 4 prompts of varying lengths and system prompts.
2. Exact layer-by-layer hidden state agreement across embedding, layers `0..23`, final RMSNorm, and all `151,936` vocabulary logits.
3. Multi-step greedy generation token-ID agreement across short, technical medium-length, and ChatML-templated prompts, plus honest mathematical explanation of every 16-bit precision deviation.

## Prerequisites and glossary

Read [P03-T01](P03-T01-safetensors-weights-tokenizer-and-qwen2-schema.md), [P03-T02](P03-T02-qwen2-forward-pass-cpu-fp32-and-gpu-fp16-bf16.md), [P03-T03](P03-T03-prefill-decode-contiguous-kv-cache-and-sampling.md), and [GLOSSARY.md](GLOSSARY.md) first.

| Term | Acronym | Plain definition |
| :--- | :--- | :--- |
| Cosine Similarity | — | Directional agreement $\frac{a \cdot b}{\|a\|\|b\|}$ between two activation or logit vectors (`1.0` = identical direction). |
| Logit Margin | — | Gap $z_{(1)} - z_{(2)}$ between the top-1 and top-2 logits; when the margin is smaller than 16-bit rounding noise, argmax can legitimately flip while FP32 stays exact. |
| Unit in the Last Place | ULP | Spacing between adjacent representable floats at magnitude $|x|$ ($\approx 2^{-7}|x|$ for BF16, $2^{-10}|x|$ for FP16, $2^{-23}|x|$ for FP32). |

## Worked example (small numbers)

Real measured case from `short_capital` (`"The capital of France is"` -> 12 greedy tokens) in [tests/fixtures/p03_qwen2_verification_summary.json](../../tests/fixtures/p03_qwen2_verification_summary.json):
- At step 0 (`" Paris"`), HF FP32 top-1 logit margin is `0.89765` -> **all 4 backends** (`cpu-f32`, `cuda-f32`, `cuda-f16`, `cuda-bf16`) match the **exact top-5 tokens `[12095, 32671, 510, 1447, 1304]`**!
- At step 11 (`" third"` vs `" second"`), HF FP32's logit margin drops to **`0.0435`** (a near-tie!).
- At logit magnitude $\approx 16$:
  - `FP32` ULP $= 16 \times 2^{-23} \approx 1.9 \times 10^{-6} \ll 0.0435$ -> `cpu-f32` and `cuda-f32` match **12/12 tokens**!
  - `FP16` ULP $= 16 \times 2^{-10} = 0.0156 < 0.0435$ -> `cuda-f16` matches **12/12 tokens**!
  - `BF16` ULP $= 16 \times 2^{-7} = 0.125 > 0.0435$ -> 7-bit BF16 mantissa rounding across 24 layers (`logits_max = 0.261`) exceeds the `0.0435` tie gap, so `cuda-bf16` matches **11/12 tokens** and flips step 11 (`" third"` -> `" second"`).
- On the two non-tie prompts (`medium_cuda`, `min_margin = 0.1453`; `chat_math`, `min_margin = 1.1537`), **ALL** precisions (`cuda-f32`, `cuda-f16`, AND `cuda-bf16`) match HuggingFace Transformers FP32 **100% token-for-token**!

## Architecture and data flow

```mermaid
flowchart LR
  Weights["Pinned Qwen2.5-0.5B-Instruct<br/>(rev 7ae55760... local dir)"] --> HF["Python Oracle<br/>(python/oracle/p03_oracle.py<br/>Transformers 5.27.1 FP32 & BF16)"]
  Weights --> Eval["FERRUM Standalone Rust/CUDA Binary<br/>(examples/qwen_eval.rs — Zero PyTorch)"]
  HF --> Cmp["Diff Engine<br/>(Tokenization, Embedding, Layers 0..23,<br/>Final Norm, 151,936 Logits, Multi-Step Greedy)"]
  Eval --> Cmp
  Cmp --> Summary["Committed Verification Artifact<br/>(tests/fixtures/p03_qwen2_verification_summary.json)"]
```

## Implementation steps and code walkthrough

- [crates/ferrum-engine/examples/qwen_eval.rs](../../crates/ferrum-engine/examples/qwen_eval.rs): standalone Rust/CUDA CLI harness with three modes (`tokenize`, `trace`, `generate`), supporting `--backend cpu|cuda`, `--dtype f32|bf16|f16`, `--chat`, `--system`, `--tokens`, `--dump-logits-f32`, and JSON output including VRAM footprint and TTFT/TPOT/tok-s timings.
- [python/oracle/p03_oracle.py](../../python/oracle/p03_oracle.py): differential oracle script running HuggingFace `AutoTokenizer` + `AutoModelForCausalLM` (both `float32` CPU reference and `bfloat16` CUDA peer), hooking the final decoder layer directly so `layer[23]` is strictly pre-`model.norm` (matching FERRUM's `layer_outputs[23]`), invoking `qwen_eval.exe`, computing exact `max_abs_diff`, `mean_abs_diff`, `cosine_sim`, top-5 rank match, and multi-step greedy token agreement, and enforcing strict P03 gate assertions.
- [crates/ferrum-engine/tests/qwen2_inference.rs](../../crates/ferrum-engine/tests/qwen2_inference.rs): offline CI synthetic Qwen2 parity tests + live `Qwen2.5-0.5B-Instruct` validation test (cleanly skipped if gitignored local weights are absent in CI).
- [tests/fixtures/p03_qwen2_verification_summary.json](../../tests/fixtures/p03_qwen2_verification_summary.json): compact JSON record of all measured tokenization, layer-diff, logit-diff, and greedy-generation results (zero weights committed).

#### Annotated excerpt — exact measured layer & logit differential table (`tests/fixtures/p03_qwen2_verification_summary.json`)

| Backend | Weight VRAM | `emb_max` vs HF FP32 | `layer0_max` | `layer11_max` | `layer23_max` | `logits_max` (`151,936`) | Logits Cosine Sim | Top-5 Exact Match |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cpu-f32` | host RAM | `1.25e-9` | `1.78e-6` | `8.07e-6` | `6.82e-5` | `1.03e-4` | **`1.0000000`** | **Yes** |
| `cuda-f32` | `1,884.6 MiB` | `1.25e-9` | `8.72e-6` | `3.85e-6` | `2.36e-5` | **`3.86e-5`** | **`1.0000000`** | **Yes** |
| `cuda-f16` | `942.3 MiB` | `2.98e-8` | `4.40e-3` | `4.06e-3` | `5.74e-2` | `5.03e-2` | **`0.9999963`** | **Yes** |
| `cuda-bf16` | `942.3 MiB` | `1.25e-9` | `2.20e-2` | `2.76e-2` | `1.43e-1` | `2.61e-1` | **`0.9999243`** | **Yes** |
| `cuda-bf16` vs **HF BF16** | `942.3 MiB` | — | — | — | `2.50e-1` | `2.50e-1` | **`0.9999287`** | **Yes** |

## Why this design? Alternatives and trade-offs

| Decision | Chosen approach | Alternative considered | Trade-off |
| :--- | :--- | :--- | :--- |
| Oracle reference precision | Compare against BOTH HF FP32 (gold truth) AND HF BF16 (GPU BF16 peer) | Comparing only BF16 against FP32 | Proves zero algebraic bugs (`3.86e-5` max error across 151,936 logits on GPU FP32!) while distinguishing normal BF16 rounding from implementation errors. |
| CI vs live weights | Tiny deterministic synthetic Qwen2 checkpoints in CI; real 942 MiB model verified locally via `p03_oracle.py` and live test | Downloading 1 GB in GitHub Actions or committing weights | Complies strictly with "never commit weights" and keeps CI fast (< 30 s) while proving real-model fidelity locally. |

## Safety, complexity and memory costs

- **Safety**: Python / PyTorch / Transformers are strictly external test oracle tools invoked via subprocess against `qwen_eval.exe` — FERRUM's runtime links zero Python or libtorch libraries.
- **Verification cost**: Full `p03_oracle.py` sweep (tokenization + HF FP32 + HF BF16 + FERRUM CPU FP32 + GPU F32/BF16/F16 across trace and 3 generation prompts) completes in ~70 seconds on this workstation.

## Commands and actual test results

Ran on `2026-12-26`, Windows 11, Intel Core Ultra 7 255HX, RTX 5070 Laptop GPU (`sm_120`), `rustc 1.101.0`, `transformers 5.27.1`, PyTorch `2.12.0.dev20260408+cu128`:

```text
> cargo build --release --locked -p ferrum-engine --features cuda --example qwen_eval
> python python/oracle/p03_oracle.py --model models/qwen2.5-0.5b-instruct --qwen-eval target/release/examples/qwen_eval.exe
=== 1. Chat Template & Tokenization Parity ===
  default_system_short: len=36 exact_token_match=True
  custom_system_math: len=29 exact_token_match=True
  raw_short: len=5 exact_token_match=True
  raw_longer_technical: len=30 exact_token_match=True

=== 2. Layer-by-Layer & Logits Differential Verification ===
  [cpu-f32]   top1_match=True top5_match=True layer0_max=1.777e-06 layer23_max=6.816e-05 logits_max=1.035e-04 logits_cos=1.0000000
  [cuda-f32]  top1_match=True top5_match=True layer0_max=8.716e-06 layer23_max=2.358e-05 logits_max=3.862e-05 logits_cos=1.0000000
  [cuda-bf16] top1_match=True top5_match=True layer0_max=2.198e-02 layer23_max=1.425e-01 logits_max=2.613e-01 logits_cos=0.9999243
  [cuda-f16]  top1_match=True top5_match=True layer0_max=4.404e-03 layer23_max=5.738e-02 logits_max=5.029e-02 logits_cos=0.9999963

=== 3. Multi-Step Greedy Generation Agreement ===
  [short_capital] (min_margin=0.0435)
    cpu-f32:   12/12 EXACT MATCH (ttft=981.07 ms, tpot=242.25 ms,  4.1 tok/s)
    cuda-f32:  12/12 EXACT MATCH (ttft= 75.28 ms, tpot= 12.30 ms, 81.3 tok/s)
    cuda-f16:  12/12 EXACT MATCH (ttft=115.10 ms, tpot= 12.57 ms, 79.6 tok/s)
    cuda-bf16: 11/12 match (step 11 flip at 0.0435 margin < 0.125 BF16 ULP; 95.1 tok/s)
  [medium_cuda] (min_margin=0.1453)
    cuda-f32:  16/16 EXACT MATCH (86.0 tok/s)
    cuda-bf16: 16/16 EXACT MATCH (107.2 tok/s)
    cuda-f16:  16/16 EXACT MATCH (91.8 tok/s)
  [chat_math] (min_margin=1.1537, EOS=151645)
    cuda-f32:  9/9 EXACT MATCH -> "2 + 2 equals 4." (84.8 tok/s)
    cuda-bf16: 9/9 EXACT MATCH -> "2 + 2 equals 4." (96.0 tok/s)
    cuda-f16:  9/9 EXACT MATCH -> "2 + 2 equals 4." (89.3 tok/s)
ALL P03 DIFFERENTIAL ORACLE GATES PASSED!

> cargo fmt --all -- --check && cargo clippy --workspace --all-targets -- -D warnings
> cargo clippy --workspace --all-targets --features ferrum-cli/cuda,ferrum-engine/cuda -- -D warnings
> cargo test --workspace --locked                                            # 54 passed, 0 failed
> cargo test --workspace --features ferrum-cli/cuda,ferrum-engine/cuda --locked # 59 passed, 0 failed
```

## Failures and debugging notes

1. **HuggingFace `hidden_states[-1]` includes final RMSNorm**: In HuggingFace `Qwen2Model`, `outputs.hidden_states[-1]` is the hidden state *after* `model.norm`, whereas `outputs.hidden_states[1..L]` are pre-norm layer outputs. Registering a forward hook on `model.model.layers[-1]` in `p03_oracle.py` cleanly separated pre-norm `layer[23]` from post-norm `final_norm`, making all 24 layer comparisons apples-to-apples (`2.36e-5` max error on `cuda-f32`!).
2. **BF16 near-tie flip on `short_capital` step 11**: Documented honestly above (`0.0435` logit margin < `0.125` BF16 ULP). Notice how `cuda-f16` (10-bit mantissa) and `cuda-f32` (23-bit mantissa) both matched 12/12 tokens!

## Interview questions and answers

### Questions
1. Why is `cuda-f32` (`3.86e-5` max logit diff vs HF FP32) even slightly closer to PyTorch than `cpu-f32` (`1.03e-4`)?
2. Why did `cuda-bf16` match 100% of tokens on `medium_cuda` (`min_margin = 0.1453`) and `chat_math` (`min_margin = 1.1537`), yet flip step 11 on `short_capital` (`min_margin = 0.0435`)?
3. Why is comparing **all 24 layer hidden states** far more diagnostic than comparing only the final logits when debugging a new Transformer engine?
4. Why is `cuda-f16` (`logits_max = 5.03e-2`, `cos = 0.9999963`) numerically more accurate than `cuda-bf16` (`logits_max = 2.61e-1`, `cos = 0.9999243`) on `Qwen2.5-0.5B-Instruct`, and when would you still prefer `BF16`?
5. Why must FERRUM's ChatML prompt formatting be verified token-for-token against `AutoTokenizer.apply_chat_template`?

### Answers
1. Both PyTorch's BLAS/cuBLAS and FERRUM's `cublasGemmEx` use hardware fused multiply-add (FMA) and similar tiled reduction trees, whereas a naive scalar CPU accumulation loop rounds after every multiply-add in linear order, accumulating slightly more rounding drift across 896/4,864 inner dimensions.
2. At logit magnitude $\sim 16$, BF16 has only 7 mantissa bits ($\text{ULP} \approx 0.125$), so normal 24-layer rounding noise ($\sim 0.1\text{–}0.26$) can flip two tokens separated by only `0.0435`, while clear margins (`>= 0.145`) remain completely invariant.
3. If final logits diverge, a layer-by-layer trace immediately pinpoints whether the error starts at embedding (`emb_max`), Layer 0 (`layer0_max`, isolating attention/RoPE/MLP), or final norm / LM head — turning hours of guesswork into a 10-second diagnosis.
4. `FP16` has 10 mantissa bits vs `BF16`'s 7 mantissa bits (8x finer precision within normal range), which works cleanly for `Qwen2.5-0.5B` because activations stay well below FP16's `65,504` ceiling. `BF16` shares `FP32`'s 8-bit exponent range (`~3.4e38`) and is the native checkpoint format, preventing overflow on larger models with large activation outliers.
5. Even a single missing newline or literal encoding of `<|im_start|>` into 5 BPE sub-tokens instead of special token `151644` shifts every subsequent attention score and degrades instruction-following quality dramatically.

## Hands-on exercise

1. Reproduce the full P03 gate independently without the coding agent:
   ```powershell
   cargo build --release --locked -p ferrum-engine --features cuda --example qwen_eval
   python python/oracle/p03_oracle.py --model models/qwen2.5-0.5b-instruct --qwen-eval target/release/examples/qwen_eval.exe
   ```
2. Run `qwen_eval.exe` on a prompt of your own choosing with `--backend cuda --dtype bf16 --chat` and compare the output against `--dtype f32`.

## Sources and next step

- HuggingFace Transformers `Qwen2ForCausalLM`: https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen2/modeling_qwen2.py
- Committed P03 verification artifact: [tests/fixtures/p03_qwen2_verification_summary.json](../../tests/fixtures/p03_qwen2_verification_summary.json)
- **STOP AT P03 GATE**: Explain Phase P03 in your own words before advancing to **P04 — Usable developer product** (`ferrum` CLI subcommands, Axum HTTP/SSE OpenAI-compatible server, and Python client).
