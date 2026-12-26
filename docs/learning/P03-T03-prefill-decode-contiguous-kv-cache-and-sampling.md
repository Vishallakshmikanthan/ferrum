# P03-T03: Prefill, Single-Token Decode, Contiguous KV Cache, and Seeded Sampling
Status: verified

## What problem does this solve?

Recomputing full prompt + history self-attention on every generated token costs $O((P + T)^2)$ compute for $P$ prompt tokens and $T$ output tokens. Real LLM inference engines separate execution into two phases backed by a **KV cache**:
1. **Prefill**: processes all $P$ prompt tokens in parallel (`S = P`), fills every layer's Key and Value cache slots `0..P`, and samples the first output token (governing **TTFT**).
2. **Decode**: processes one token at a time (`S = 1`, `start_pos = P + t`), appends its single K/V vector to the cache, attends over `0..P + t + 1`, and repeats until an **EOS** token or **`max_new_tokens`** terminates generation (governing **TPOT** and **tok/s**).

Additionally, generation requires a clean, deterministic, NaN-safe token sampler supporting **greedy decoding** (`temperature == 0.0`) as well as reproducible **seeded temperature, top-k, and top-p (nucleus)** sampling with explicit `StopReason` reporting.

## Prerequisites and glossary

Read [P03-T02](P03-T02-qwen2-forward-pass-cpu-fp32-and-gpu-fp16-bf16.md) and [GLOSSARY.md](GLOSSARY.md) first.

| Term | Acronym | Plain definition |
| :--- | :--- | :--- |
| Contiguous KV Cache | — | Pre-allocated per-layer `[num_kv_heads, max_seq_len, head_dim]` buffer holding past attention Keys and Values in linear memory (upgraded to Paged KV Cache in P05). |
| Decode Phase | — | Single-token autoregressive loop (`S = 1`) reading cached Keys/Values and appending one K/V slot per step. |
| End-of-Sequence Token | EOS | Special vocabulary ID (`151645` `<\|im_end\|>` or `151643` `<\|endoftext\|>` in Qwen2.5-Instruct) terminating generation cleanly. |
| Greedy Decoding | — | Selecting $\arg\max_v z_v$, breaking exact ties deterministically by lowest vocabulary ID. |
| Nucleus Sampling (Top-p) | — | Keeping the smallest set of highest-probability tokens whose cumulative probability reaches `top_p`, renormalizing, and sampling via inverse CDF. |
| Prefill Phase | — | Initial batched forward pass over all prompt tokens (`S = P`) that fills the KV cache and produces the first output token. |
| Time Per Output Token | TPOT | Average latency per generated token after the first token. |
| Time To First Token | TTFT | Latency from prompt submission through prefill and first token sample. |

## Worked example (small numbers)

1. **KV cache exact byte formula for `Qwen2.5-0.5B-Instruct`** (`checked_kv_cache_bytes` in `kv_cache.rs`):
   $$\text{KV bytes} = 2 \times L \times H_{\text{kv}} \times S_{\max} \times D \times \text{sizeof(dtype)}$$
   - Plugging in `L = 24`, `H_kv = 2`, `D = 64`, `BF16` (`2` bytes):
     - Per token: `2 * 24 * 2 * 1 * 64 * 2 = 12,288 bytes` (`12 KiB/token`).
     - At `max_seq_len = 512`: `12,288 * 512 = 6,291,456 bytes` (`6.00 MiB` VRAM).
     - Notice how tiny this is compared to standard MHA (`14` KV heads would cost `7x` more = `42 MiB`!) — that is why Qwen2.5 uses GQA (`group_size = 7`)!
2. **Sampling worked example** (verified verbatim in `sampling::tests::top_k_and_top_p_restrict_support_and_preserve_seed_reproducibility`):
   - `logits = [1.0, 3.0, 2.0, -1.0]`, `temperature = 1.0`, `top_k = 3`, `top_p = 0.85`.
   - Top-k keeps IDs `[1, 2, 0]`; stable softmax gives `[0.6652, 0.2447, 0.0900]`.
   - Cumulative probabilities: `0.6652` (< `0.85`), `0.9099` (>= `0.85`) -> top-p keeps ONLY `{1, 2}` and renormalizes to `[0.7311, 0.2689]`. Over 500 draws, IDs `0` and `3` occur `0` times and identical seeds produce identical sequences.

## Architecture and data flow

```mermaid
flowchart LR
  Prompt["Prompt Token IDs [P]"] --> Runner["generate_tokens&lt;E: Qwen2BackendRunner&gt;"]
  Runner --> Cache["create_cache(max_seq_len)<br/>(CpuKvCache or GpuKvCache)"]
  Runner --> Prefill["engine.prefill(prompt, cache)<br/>(fills slots 0..P, records prefill_ms)"]
  Prefill --> S0["sample_next_token(logits, params, rng)<br/>(records ttft_ms)"]
  S0 --> Stop{"EOS or<br/>len == max_new_tokens?"}
  Stop -->|"No"| Dec["engine.decode(next_tok, cache)<br/>(appends slot P+t, attends 0..P+t+1)"]
  Dec --> SN["sample_next_token(logits, params, rng)"]
  SN --> Stop
  Stop -->|"Yes"| Res["GenerationResult<br/>(generated_tokens, StopReason, TTFT/TPOT/tok_s)"]
```

## Implementation steps and code walkthrough

- [crates/ferrum-engine/src/kv_cache.rs](../../crates/ferrum-engine/src/kv_cache.rs):
  - `checked_kv_cache_bytes` (`L17`): checked multiplication for `2 * L * H_kv * max_seq_len * head_dim * dtype.size_bytes()`.
  - `CpuKvCache` (`L49`): per-layer contiguous `Vec<f32>` K/V buffers with `validate_append`, `append_layer`, `advance_seq_len`, `reset`, and explicit `FerrumError::OutOfBounds` on capacity overflow.
  - `GpuKvCache` (`L195`, `#[cfg(feature = "cuda")]`): per-layer contiguous `GpuFloatBuffer` VRAM buffers matching compute dtype (`F32`, `F16`, or `Bf16`) with `memory_bytes()` reporting.
- [crates/ferrum-engine/src/sampling.rs](../../crates/ferrum-engine/src/sampling.rs):
  - `DeterministicRng` (`L13`): pure-Rust `SplitMix64` seeding `Xoshiro256++` (`next_u64`, `next_f64_unit`).
  - `SamplingParams` (`L59`) & `StopReason` (`L112`, `EosToken(u32)` | `MaxTokens`).
  - `sample_next_token` (`L121`): rejects empty or `NaN` logits, runs exact argmax when `temperature == 0.0 || top_k == 1`, otherwise applies temperature scaling (`f64`), deterministic descending sort, `top_k` truncation, numerically stable softmax, `top_p` nucleus cutoff + renormalization, and inverse-CDF sampling.
- [crates/ferrum-engine/src/generate.rs](../../crates/ferrum-engine/src/generate.rs):
  - `GenerationTimings` (`L18`), `GenerationResult` (`L37`), `Qwen2BackendRunner` trait (`L49` implemented by both `CpuQwen2Engine` and `CudaQwen2Engine`), and unified `generate_tokens` (`L97`) driving prefill + decode + stopping + TTFT/TPOT measurement.

#### Annotated excerpt — unified prefill + decode stopping loop (`crates/ferrum-engine/src/generate.rs:133-179`)
```rust
let t_start = Instant::now();
let prefill_logits = engine.prefill(prompt_tokens, &mut cache)?;
let prefill_ms = t_start.elapsed().as_secs_f64() * 1_000.0;

let mut next_token = sample_next_token(&prefill_logits, params, &mut rng)?;
let ttft_ms = t_start.elapsed().as_secs_f64() * 1_000.0;
generated.push(next_token);

if params.is_eos(next_token) {
    return Ok(/* StopReason::EosToken(next_token) */);
}

let mut stop_reason = StopReason::MaxTokens;
let t_decode = Instant::now();
while generated.len() < params.max_new_tokens {
    let logits = engine.decode(next_token, &mut cache)?;
    next_token = sample_next_token(&logits, params, &mut rng)?;
    generated.push(next_token);
    if params.is_eos(next_token) {
        stop_reason = StopReason::EosToken(next_token);
        break;
    }
}
```

## Why this design? Alternatives and trade-offs

| Decision | Chosen approach | Alternative considered | Trade-off |
| :--- | :--- | :--- | :--- |
| PRNG | Pure-Rust `SplitMix64` + `Xoshiro256++` | Adding `rand` + `rand_chacha` to `ferrum-engine` | Zero extra RNG crate coupling, guaranteed identical draws across OS/compiler versions, transparent for learning. |
| KV cache layout | Fixed-capacity contiguous `[H_kv, max_seq_len, head_dim]` | Paged KV block table immediately | Keeps P03 simple and directly exposes internal fragmentation (reserving full `max_seq_len` even for 20-token prompts), motivating P05 PagedAttention. |
| Runner abstraction | Shared `Qwen2BackendRunner` trait | Separate CPU and CUDA generation loops | Guarantees CPU and GPU share identical stopping, sampling, and timing logic with zero divergence. |

## Safety, complexity and memory costs

- **Safety**: Zero `unsafe` code. Every KV write checks `start_pos + seq_len <= max_seq_len` and `<= max_position_embeddings`. Every `sample_next_token` call rejects `NaN` logits and invalid hyperparameters (`temperature < 0`, `top_p <= 0 || top_p > 1`).
- **Complexity**: `sample_next_token` is $O(V)$ for greedy argmax and $O(V \log V)$ for stochastic sorting (`V = 151,936`, `< 1.5 ms` in release builds; `partial_sort` / GPU top-k optimization can be explored later). KV cache append is $O(H_{\text{kv}} \cdot S \cdot D)$.
- **Memory cost**: Contiguous KV cache allocates `2 * L * H_kv * max_seq_len * D * sizeof(dtype)` up front (`6.00 MiB` for `max_seq = 512` BF16; `384 MiB` for full `32,768` context BF16!).

## Commands and actual test results

Ran on `2026-12-26`, Windows 11, RTX 5070 (`sm_120`):

```text
> cargo test --locked -p ferrum-engine --features cuda
running 4 tests (unit)
test kv_cache::tests::computes_exact_qwen2_5_kv_cache_bytes_and_enforces_bounds ... ok
test sampling::tests::greedy_is_deterministic_and_breaks_ties_by_lowest_id ... ok
test sampling::tests::rejects_nan_logits_empty_logits_and_invalid_sampling_params ... ok
test sampling::tests::top_k_and_top_p_restrict_support_and_preserve_seed_reproducibility ... ok

running 3 tests (integration)
test cpu_prefill_matches_incremental_kv_cached_decode_and_handles_stopping ... ok
test cuda_f32_bf16_and_f16_match_cpu_reference_and_kv_decode_equivalence ... ok
test real_qwen2_5_schema_tokenizer_and_chat_template_when_local_model_present ... ok

# Standalone zero-PyTorch generation on RTX 5070 (BF16, greedy + seeded sampling):
> .\target\release\examples\qwen_eval.exe --mode generate --model models/qwen2.5-0.5b-instruct \
    --backend cuda --dtype bf16 --chat --prompt "Explain what a CUDA warp is in one sentence." \
    --max-tokens 48 --temperature 0.0
stop_reason: "EosToken(151645)" (35 tokens), ttft_ms: 146.31 ms, tpot_ms: 8.95 ms (111.78 tok/s)
decoded_text: "A CUDA warp is a specialized processing unit within the CUDA architecture,
designed to handle data in parallel across multiple threads, enabling efficient computation
and memory access in parallel computing environments."

> .\target\release\examples\qwen_eval.exe --mode generate --model models/qwen2.5-0.5b-instruct \
    --backend cuda --dtype bf16 --chat --prompt "Name three systems programming languages." \
    --max-tokens 32 --temperature 0.7 --top-k 20 --top-p 0.8 --seed 42
stop_reason: "MaxTokens" (32 tokens), ttft_ms: 142.03 ms, tpot_ms: 11.90 ms (84.06 tok/s)
```

## Failures and debugging notes

- No correctness failures occurred in KV caching or sampling: both CPU FP32 (`max_abs_diff <= 1e-5`) and GPU FP32 (`<= 1e-4`) matched single-shot full-sequence prefill against split `prefill + decode + decode` on the first run.
- Notice the ~`2.95 ms/tok` difference in `tpot_ms` between greedy (`8.95 ms`, `O(V)` linear scan) and stochastic sampling (`11.90 ms`, `O(V log V)` full sort over `151,936` vocab logits on CPU). Recording that real measurement highlights a clear future optimization (`select_nth_unstable` / partial top-k sort) without guessing.

## Interview questions and answers

### Questions
1. Why is single-token decode memory-bandwidth-bound while multi-token prefill is compute-bound?
2. How do you test that a KV cache implementation has zero stride, RoPE-position, or causal-mask bugs?
3. Why does `sample_next_token` break exact ties deterministically by lowest token ID and reject `NaN` logits instead of ignoring them?
4. In `top_p` (nucleus) sampling, why must we always keep at least `1` token even if the top-1 token's probability already exceeds `top_p`?
5. What is the main memory-efficiency drawback of a contiguous `[H_kv, max_seq_len, D]` KV cache when serving multiple concurrent users?

### Answers
1. In decode (`S = 1`), matrix-vector multiplies load all `~988 MB` of weights from VRAM to perform only `~988M` FLOPs (arithmetic intensity $\approx 1$ FLOP/byte), starving Tensor Cores. In prefill (`S = 128+`), the same weight load is reused across `S` tokens (arithmetic intensity scales by `S`), saturating GPU compute.
2. Compare single-shot `forward_prefill([t0, t1, t2, t3, t4])` against `forward_prefill([t0, t1, t2])` followed by `forward_decode(t3)` and `forward_decode(t4)`. Their final logits must match within floating-point rounding tolerance.
3. Deterministic tie-breaking ensures reproducible runs across backends, and failing loudly on `NaN` immediately surfaces numerical overflow/division-by-zero bugs instead of silently picking token `0`.
4. If the top-1 token has probability `0.95` and `top_p = 0.80`, dropping every token once cumulative probability exceeds `top_p` would leave an empty set! Always including the token that crosses `top_p` (and at least 1 token) guarantees a valid non-empty distribution.
5. Pre-allocating `max_seq_len` per request causes severe **internal fragmentation**: a 40-token chat reserves the full `max_seq_len` (for example, `32,768` tokens = `384 MiB`), wasting >99% of allocated KV VRAM — which Phase P05 solves with PagedAttention!

## Hands-on exercise

1. Compute the exact `BF16` KV cache VRAM footprint of `Qwen2.5-0.5B-Instruct` at full context `max_seq_len = 32,768` and verify with `checked_kv_cache_bytes` in [crates/ferrum-engine/src/kv_cache.rs](../../crates/ferrum-engine/src/kv_cache.rs#L17-L28).
2. Run `qwen_eval.exe` twice with `--temperature 0.7 --top-k 20 --top-p 0.8 --seed 42` and once with `--seed 43`, verifying identical token IDs for seed `42` and a different trajectory for seed `43`.

## Sources and next step

- The Curious Case of Neural Text Degeneration (Nucleus / Top-p Sampling): https://arxiv.org/abs/1904.09751
- Next step: [P03-T04: Layer-by-Layer and Logit Differential Verification Against HuggingFace Transformers (P03 Gate)](P03-T04-transformers-differential-verification-and-p03-gate.md).
