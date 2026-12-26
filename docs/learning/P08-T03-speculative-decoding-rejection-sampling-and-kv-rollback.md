# P08-T03: Speculative Decoding (Exact Greedy Match, Distribution-Preserving Rejection Sampling, and KV Rollback)
Status: verified

## What problem does this solve?

Even after Phase P07's CUDA Graphs (`191.1 tok/s` `BF16`), autoregressive decode of a `BF16` target model still reads **`942.3 MiB`** of weights per token (`M = 1`, arithmetic intensity `1.01 FLOP/Byte`). Remarkably, reading those same `942.3 MiB` weights for **`M = 5` tokens simultaneously** (`K = 4` draft tokens + `1` committed token) takes almost the **same GPU time** (`~5.5–6.2 ms` vs `5.23 ms`) because `M = 5` (`AI = 5.0 FLOP/Byte`) is STILL far below the `125.9 FLOP/Byte` compute ridge point!

**Speculative decoding** (Leviathan et al., 2023; Chen et al., 2023) exploits this unused Tensor Core headroom:
1. A much faster **draft model** (e.g., a smaller compatible Qwen2 model OR our fast `W4A16` quantized GPU model from P08-T02 sharing the exact same tokenizer!) sequentially proposes $K$ candidate tokens $d_1, \dots, d_K$.
2. The full-precision **target model** verifies all $K + 1$ positions `[last_token, d_1, ..., d_K]` in **ONE single forward pass**, producing target distributions $p_0, p_1, \dots, p_K$.
3. We accept the longest matching prefix, emit either the exact target correction token on the first mismatch OR a free bonus token $t_{K+1}$ when all $K$ match, and **roll back both draft and target KV caches** cleanly to the exact committed token position!

Crucially, per FERRUM's engineering contract (`IMPLEMENTATION.md` Section 5 P08-T03):
- We MUST explicitly distinguish **Speculative Greedy Decoding (`SpeculativeMode::Greedy`)** (exact argmax verification matching baseline target greedy tokens 100%) from **Exact Stochastic Rejection Sampling (`SpeculativeMode::StochasticRejection`)** (which preserves the exact target probability distribution $p(x)$ mathematically using the residual distribution $\operatorname{norm}(\max(0, p - q))$).
- We NEVER label a greedy-only implementation as distribution-preserving sampling.

## Prerequisites and glossary

Read [P03-T03](P03-T03-prefill-decode-contiguous-kv-cache-and-sampling.md), [P05-T02](P05-T02-block-allocator-tables-cow-and-event-reclaim.md), [P08-T01](P08-T01-weight-only-int8-int4-quantization-and-perplexity.md), [P08-T02](P08-T02-fused-dequant-gemm-and-blackwell-fp8-nvfp4.md), and [GLOSSARY.md](GLOSSARY.md) first.

| Term | Acronym | Plain definition |
| :--- | :--- | :--- |
| Draft Model | $M_q$ | Fast, smaller or lower-precision model sharing the exact vocabulary/tokenizer with the target model that proposes $K$ speculative continuation tokens sequentially. |
| Target Model | $M_p$ | High-accuracy reference model that verifies $K + 1$ tokens in ONE parallel forward pass to guarantee zero quality degradation. |
| Draft Length (Lookahead) | $K$ | Number of speculative tokens proposed by the draft model per verification cycle. |
| Acceptance Rate | $\alpha$ | Empirical fraction of drafted tokens accepted by the target model (`total_accepted_draft_tokens / total_proposed_draft_tokens`). |
| Bonus Token | $t_{K+1}$ | Extra free token emitted from target logit row $p_K$ whenever all $K$ drafted tokens are accepted — yielding $K + 1$ committed tokens from 1 target pass. |
| Speculative Greedy Decoding | — | Accepting draft token $d_{i+1}$ iff $d_{i+1} == \arg\max p_i$, emitting $\arg\max p_i$ on first rejection; guarantees bit-identical token sequences to standard target greedy decoding (subject to float batching tolerances). |
| Exact Stochastic Rejection Sampling | — | Accepting $x \sim q$ with probability $\min(1, p(x)/q(x))$, and on rejection sampling from the normalized residual distribution $p_{\text{res}}(v) \propto \max(0, p(v) - q(v))$; mathematically proves $\Pr(\text{output} = v) = p(v)$ exactly! |
| KV Cache Rollback | — | Truncating both target and draft KV caches back to `committed_pos` after rejecting speculative suffix tokens (and freeing trailing paged KV blocks safely behind completion fences with `0` leaks). |

## Worked example (small numbers)

### 1. Exact KV Index & Rollback Trace (`K = 3`, Greedy)
- Prompt length `L = 4` (`tokens[0..4]`). After prefilling both draft and target, both KV caches hold positions `0..4` (`kv_len = 4`) and target emitted first token `y_0 = 10` (pending input at `pos = 4`).
- **Round 1** (`pos = 4`, `last_token = 10`, invariant `draft_kv = target_kv = 4`):
  1. Draft proposes $K = 3$ tokens:
     - Feed `10` @ `pos=4` -> predicts `d_1 = 21` (`draft_kv = 5`)
     - Feed `21` @ `pos=5` -> predicts `d_2 = 35` (`draft_kv = 6`)
     - Feed `35` @ `pos=6` -> predicts `d_3 = 44` (`draft_kv = 7`)
  2. Target runs ONE forward pass on `[10, 21, 35, 44]` at `start_pos = 4` (`target_kv = 8`) returning `4` logit rows `[p_0, p_1, p_2, p_3]`:
     - `argmax(p_0) = 21 == d_1` -> **ACCEPT `21`**!
     - `argmax(p_1) = 35 == d_2` -> **ACCEPT `35`**!
     - `argmax(p_2) = 99 != d_3 (44)` -> **REJECT `44`**, emit target correction **`99`**, stop!
  3. Committed tokens from Round 1: `[21, 35, 99]` (`a = 2` draft accepted + `1` correction = `3` tokens).
  4. **Exact KV Rollback**: `10` (pos 4), `21` (pos 5), and `35` (pos 6) are all valid committed KV entries (`0..7`), while `44` (pos 7 in target KV) is INVALID!
     - Target KV rolls back `8 -> 7` (`pos + a + 1 = 4 + 2 + 1 = 7`).
     - Draft KV is ALREADY `7` (`pos + K = 7`, rolled back `7 -> 7`; if `a = 0` it rolls back `7 -> 5`!).
     - Next round starts with `last_token = 99` at `pos = 7` and `draft_kv == target_kv == 7`!
  5. **What if all `K = 3` accepted (`a = 3`)?**
     - Bonus token `b = argmax(p_3)` is emitted (`4` tokens committed: `[d_1, d_2, d_3, b]`).
     - Target KV holds `0..8` (including `d_3` at pos `7`). Draft KV holds `0..7` (missing `d_3` at pos `7`).
     - We pass `pending_draft_catchup = Some(d_3)` into the next round so draft's first step feeds `[d_3, b]` at `pos = 7` (`2` tokens in ONE pass -> `draft_kv = 9`, predicting next draft token from `b`!) — keeping `0` wasted kernel launches!

### 2. Why Rejection Sampling Needs the Residual Distribution $\max(0, p - q)$
Suppose vocabulary has 2 tokens `{A, B}` with Target $p = [0.6, 0.4]$ and Draft $q = [0.9, 0.1]$:
- Draft draws `A` (prob `0.9`), accepted with prob $\min(1, 0.6/0.9) = 2/3$ -> total accept-A prob $= 0.9 \times \frac{2}{3} = \mathbf{0.60}$!
- Draft draws `B` (prob `0.1`), accepted with prob $\min(1, 0.4/0.1) = 1.0$ -> total accept-B prob $= 0.1 \times 1.0 = \mathbf{0.10}$!
- Total rejection prob $= 1 - (0.60 + 0.10) = \mathbf{0.30}$.
- Normalized residual: $\max(0, p - q) = [\max(0, -0.3), \max(0, +0.3)] = [0.0, 0.3] \implies p_{\text{res}} = [0.0, 1.0]$!
- Final marginal distribution: $\Pr(A) = 0.60 + 0.30(0.0) = \mathbf{0.60} = p(A)$, $\Pr(B) = 0.10 + 0.30(1.0) = \mathbf{0.40} = p(B)$!
- If someone naively resampled from $p$ on rejection instead of $p_{\text{res}}$, $\Pr(A)$ would become $0.60 + 0.30(0.60) = 0.78 \neq 0.60$ (**biased**!).

## Architecture and data flow

### Proposed files to create / change
1. **`crates/ferrum-engine/src/speculative.rs`** (`#![forbid(unsafe_code)]`, exported from `ferrum-engine`):
   - `SpeculativeBackend` trait (clean object-safe / generic interface implemented for `CpuQwen2Engine`, `QuantizedCpuQwen2Engine`, `CudaQwen2Engine` [both contiguous & paged KV!], and `QuantizedCudaQwen2Engine` [both contiguous & paged KV!]):
     - `vocab_size(&self) -> usize`
     - `kv_len(&self) -> usize`
     - `forward_last_logits(&mut self, token_ids: &[u32]) -> Result<Vec<f32>>`
     - `forward_all_logits(&mut self, token_ids: &[u32]) -> Result<Vec<f32>>`
     - `rollback_kv(&mut self, target_len: usize) -> Result<usize>` (returns blocks freed for paged backends, `0` for contiguous).
   - `SpeculativeMode`:
     - `Greedy` (explicitly labeled greedy-only, NOT distribution-preserving).
     - `StochasticRejection { temperature: f32, top_k: usize, top_p: f32 }` (mathematically exact distribution-preserving rejection sampling with residual distribution).
   - `compute_filtered_probs(logits: &[f32], temperature, top_k, top_p) -> Result<Vec<f64>>` and `sample_residual_distribution(p, q, rng) -> Result<u32>`.
   - `SpeculativeConfig`, `SpeculativeStats` (proposed, accepted, acceptance_rate, rounds, bonus_tokens, rollback_count, kv_blocks_freed_on_rollback, draft_ms, target_verify_ms, draft_k_history), `SpeculativeResult`.
   - `generate_speculative(...)`: validates draft/target `vocab_size` match, executes exact prefill -> draft -> verify -> accept/reject/bonus -> KV rollback -> EOS/max_tokens termination.
   - `ContiguousCpuSpecBackend`, `QuantizedCpuSpecBackend`, `ContiguousCudaSpecBackend`, `PagedCudaSpecBackend`, `QuantizedPagedCudaSpecBackend` wrappers so speculative decoding works on BOTH contiguous KV AND real paged KV with `BlockAllocator::rollback_table` + `CudaEventFence`!
2. **`crates/ferrum-engine/src/forward_cuda.rs`**:
   - Add `forward_paged_all_logits(&self, token_ids: &[u32], start_pos: usize, block_table: &BlockTable, pool: &mut GpuPagedKvPool) -> Result<Vec<f32>>` so the target CUDA engine can verify `K + 1` tokens directly against a **Paged KV** `BlockTable` (using `BlockAllocator::rollback_table` on rejection!)!

### Expected tests
- Unit tests in `ferrum-engine::speculative`:
  1. `greedy_speculative_matches_target_baseline_exactly_with_forced_rejections_and_bonus`: synthetic smaller draft + larger target models (both CPU and CUDA), verifying 100% token-for-token parity against non-speculative target greedy decode, exercising partial acceptance, zero acceptance, and full `K`-acceptance bonus rounds!
  2. `paged_kv_speculative_rollback_releases_blocks_across_block_boundaries_with_zero_leaks`: forces repeated rejections across `block_size = 4` boundaries on a real `BlockAllocator` + `GpuPagedKvPool` / `CpuPagedKvPool`, verifying `rollback_table` frees trailing blocks cleanly, poisons reclaimed slots to prove no stale reads, and ends with `allocated_blocks == 0`!
  3. `stochastic_rejection_sampling_preserves_exact_target_distribution_chi_squared`: runs `N = 20,000` independent draws across strongly mismatched 5-category draft $q$ vs target $p$, verifying Pearson's $\chi^2 < 18.47$ ($p > 0.001$, 4 DoF) AND proving that naive resampling from $p$ instead of $\operatorname{norm}(\max(0, p - q))$ fails $\chi^2$ decisively!
  4. `rejects_incompatible_draft_target_vocab_sizes`.

## Implementation steps and code walkthrough

All symbols below live in [speculative.rs](../../crates/ferrum-engine/src/speculative.rs) unless stated otherwise. The file has `#![forbid(unsafe_code)]` through the crate rules. It contains no `unsafe` block.

| Step | Symbol (line) | What it does |
| :--- | :--- | :--- |
| 1 | `SpeculativeMode` (L38) | `Greedy` or `StochasticRejection { temperature, top_k, top_p }`. `validate()` (L58) rejects `temperature <= 0`, `top_p` outside `(0, 1]`. |
| 2 | `SpeculativeBackend` (L301) | Five methods: `vocab_size`, `kv_len`, `forward_last_logits`, `forward_all_logits`, `rollback_kv`. One trait covers CPU, quantized CPU, contiguous CUDA and paged CUDA engines. |
| 3 | `argmax_logits` (L316) | Greedy choice. Ties go to the lowest token id, so the result is deterministic. |
| 4 | `compute_filtered_probs` (L347) | Logits → temperature → top-k → top-p → normalized `f64` probabilities over the full vocabulary. Same filter for draft `q` and target `p`. |
| 5 | `sample_from_probs` (L447) | Inverse-CDF sample using `DeterministicRng` (seeded, reproducible). |
| 6 | `rejection_sample_step` (L476) | One draft token. Accept with probability `min(1, p[x] / q[x])`. On reject, sample from `norm(max(0, p - q))`. |
| 7 | `generate_speculative` (L534) | The round loop: draft `K` tokens → one target pass over `K + 1` tokens → accept/reject/bonus → roll back both KV caches. |
| 8 | `CpuSpecBackend` (L875), `QuantizedCpuSpecBackend` (L909), `ContiguousCudaSpecBackend` (L944), `PagedCudaSpecBackend` (L982), `QuantizedPagedCudaSpecBackend` (L1066) | Adapters. Paged backends own a `BlockTable` and call `BlockAllocator::rollback_table` on rollback. |

Supporting changes:

- `CpuKvCache::truncate` and `GpuKvCache::truncate` in [kv_cache.rs](../../crates/ferrum-engine/src/kv_cache.rs). They lower the logical length. Stale rows stay in memory but nothing reads them, because attention uses `kv_len`.
- `forward_all_logits` in [forward_cpu.rs](../../crates/ferrum-engine/src/forward_cpu.rs) and [forward_cuda.rs](../../crates/ferrum-engine/src/forward_cuda.rs). Normal prefill returns only the last row. Verification needs all `K + 1` rows.
- `CudaQwen2Engine::forward_paged_all_logits` in [forward_cuda.rs](../../crates/ferrum-engine/src/forward_cuda.rs). It runs a causal ragged paged pass with the P07 fused ops and returns `(K + 1) * vocab_size` logits.

### The round loop (`generate_speculative`)

```mermaid
flowchart TD
    A[Prefill draft and target] --> B[Draft proposes K tokens one by one]
    B --> C["Target verifies [last, d1..dK] in ONE pass"]
    C --> D{Mode}
    D -->|Greedy| E["accept d_i while d_i == argmax p_(i-1)"]
    D -->|Stochastic| F["accept d_i with prob min(1, p/q); on reject sample norm(max(0,p-q))"]
    E --> G{All K accepted?}
    F --> G
    G -->|yes| H["bonus token from last row p_K"]
    G -->|no| I["correction token (argmax or residual sample)"]
    H --> J[Roll back draft KV and target KV to committed length]
    I --> J
    J --> K2{EOS or max_tokens?}
    K2 -->|no| B
    K2 -->|yes| L[Release blocks, return stats]
```

Key invariant: at the start of each round, the target KV length equals the committed length. The draft KV length equals it too, except after a full-accept round. Then the draft is one token behind, and `pending_draft_catchup` (L625, L669, L833) feeds the missing token first. The GPU test checks `kv_len` against the committed length through rollbacks.

### Why the residual distribution is exact

For a token `v`, the total probability of emitting `v` is

`P(v) = q(v) * min(1, p(v)/q(v)) + P(reject) * res(v) = min(q(v), p(v)) + (sum_u max(0, p(u) - q(u))) * max(0, p(v) - q(v)) / (sum_u max(0, p(u) - q(u))) = min(q, p) + max(0, p - q) = p(v)`.

The proof needs the same filtered `p` and `q` that the draft really sampled from. That is why both go through `compute_filtered_probs`.

## Why this design? Alternatives and trade-offs

| Choice | Alternative | Reason |
| :--- | :--- | :--- |
| One trait, five adapters | Generic over engine types | The loop stays small and testable with synthetic CPU models. |
| `f64` probabilities | `f32` | `p - q` can cancel. `f64` keeps the residual stable on 151,936 tokens. |
| Two named modes | One "speculative" flag | Greedy is not distribution-preserving. The type system keeps the claim honest. |
| Roll back by length (`truncate`, `rollback_table`) | Copy the cache | Rollback costs `O(blocks freed)`, not `O(tokens)`. |
| Draft = quantized copy of the same model | Separate small model | Same tokenizer by construction. No small Qwen2 draft checkpoint is vendored. A vocab-size check (`rejects_incompatible_draft_target_vocab_sizes`) guards other pairs. |

## Safety, complexity and memory costs

- Safety: no `unsafe` in this file. GPU frees go through `BlockAllocator::rollback_table`, which uses event fences. A block is reused only after its last reader finishes.
- Time per round: `K` draft decodes + 1 target pass of `K + 1` rows. Expected committed tokens per round: `(1 - a^(K+1)) / (1 - a)` for acceptance rate `a`.
- Memory: two weight sets + two KV caches. Measured: BF16 target `942.3 MiB` + `W8A16` draft `732.6 MiB` = `1,674.9 MiB`. With `W4A16` draft `502.7 MiB` = `1,445.0 MiB`. The card has `8,151 MiB`.
- Stochastic sampling CPU cost: `compute_filtered_probs` is `O(V)` for softmax plus `O(V)` partition for top-k (`select_nth_unstable_by`), then a sort of only `k` items.

## Commands and actual test results

Environment: Windows, RTX 5070 Laptop GPU (`sm_120`, 8,151 MiB), CUDA 13.5, Rust 1.101, model `Qwen/Qwen2.5-0.5B-Instruct`.

```powershell
$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"
cargo test --locked -p ferrum-engine speculative
```
Result: `4 passed; 0 failed` (greedy parity, chi-squared, adaptive controller, vocab mismatch). After the top-k optimization it was run again: `4 passed`.

Chi-squared test (`stochastic_rejection_sampling_preserves_exact_target_distribution_chi_squared`, `N = 30,000`, 5 categories, 4 degrees of freedom, limit `18.47` at `p = 0.001`): exact residual passes (`chi2 < 18.47`). Naive "resample from `p`" fails (`chi2 > 200`).

```powershell
cargo test --locked -p ferrum-engine --features cuda --test qwen2_inference p08_t03
$cs = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\compute-sanitizer\compute-sanitizer.exe"
& $cs --tool memcheck --leak-check full <test-exe> p08_t03
```
Result: test `p08_t03_cuda_paged_speculative_greedy_rejection_and_rollback_zero_leaks` passed. It checks 100% greedy parity vs baseline in FP32, rollback across `block_size = 4` boundaries, `allocated_blocks == 0` at the end, an adaptive `W4A16` draft, and seeded stochastic reproducibility. `compute-sanitizer memcheck --leak-check full`: `0 bytes leaked`, `0 errors`.

Real-model benchmark (`max_tokens = 64`, target BF16, raw data in [p08_speculative_bench.json](../../benchmarks/results/p08_speculative_bench.json)):

```powershell
cargo run --release --locked -p ferrum-engine --features cuda --example p08_t03_t04_speculative_bench > benchmarks/results/p08_speculative_bench.json
```
See the full table in [P08-T04](P08-T04-adaptive-drafting-and-p08-gate.md). Highlights: `W8A16` draft with `K = 4` on `technical_gpu_explanation` reaches `100%` acceptance and `1.12x` the BF16 baseline. All `0` KV leaks across 14 runs.

## Failures and debugging notes

1. **Greedy mismatch at token 10 on `code_rust_binary_search` (real BF16 model).** Most draft settings emit the same first 10 tokens as the baseline, then diverge. Cause: the target verifies `M = K + 1` rows in one cuBLAS call. The baseline uses `M = 1`. BF16 Tensor Core reduction order depends on `M`, so two nearly tied logits can swap order. One run (`W4A16`, `fixed_k6`) matched all 64 tokens. In the FP32 synthetic tests the match is 100% and bit-exact. So this is BF16 batch non-associativity, not a logic bug. The result is reported as `exact_greedy_match_vs_baseline: false`. We do not hide it.
2. **Stochastic mode ran at `86–89 tok/s` (0.37x).** `compute_filtered_probs` sorted all 151,936 logits for every row. Fix: `select_nth_unstable_by(top_k - 1, ...)` then sort only `top_k` items. The order is total (token id breaks ties), so the kept set is deterministic. Result: `178–180 tok/s`, about 2x faster. It is still `0.74–0.77x` of baseline because softmax over `f64[151,936]` runs on the CPU for every draft and target row. Moving sampling to the GPU is future work.
3. **KV rollback of the draft after a full-accept round.** The draft never saw its last drafted token. The loop keeps `pending_draft_catchup` and feeds two tokens in the next draft step.

## Interview questions and answers

**Q1. Why can the target verify `K + 1` tokens for almost the price of one?**
A. Decode is memory-bound. Arithmetic intensity at `M = 5` is about `5` FLOP/byte, far below the compute ridge near `126`. The weights are read once either way.

**Q2. What does greedy speculative decoding guarantee? What does it not guarantee?**
A. It guarantees the same tokens as target greedy decoding, up to floating-point batching effects. It says nothing about sampling distributions. Use `StochasticRejection` for sampling.

**Q3. Why sample the correction token from `norm(max(0, p - q))`?**
A. The accepted path already gives each token `min(p, q)` of mass. The residual supplies exactly the missing `p - min(p, q)`. Sampling from `p` instead over-counts tokens that the draft already favored.

**Q4. What must be rolled back after a rejected round, and when is a paged block freed?**
A. Both KV caches go back to the committed length. For paged KV, blocks that lie wholly beyond that length return to the allocator after their fences complete.

**Q5. Why does a high acceptance rate still not guarantee a speedup?**
A. Cost matters too. With a `W4A16` draft only `1.70x` faster than the target, acceptance of `46–74%` is below break-even. `W8A16` accepts `96–100%`, so it wins.

## Hands-on exercise

Open `compute_filtered_probs`. Set `top_k = 0` and `top_p = 1.0` and run the chi-squared test. Then change `rejection_sample_step` to sample the correction token from `p` instead of the residual. Predict the new `chi2` first (hint: see the 2-token worked example). Run the test and compare.

## Sources and next step

- Leviathan, Kalman, Matias. *Fast Inference from Transformers via Speculative Decoding.* 2023.
- Chen et al. *Accelerating Large Language Model Decoding with Speculative Sampling.* 2023.
- Next: [P08-T04](P08-T04-adaptive-drafting-and-p08-gate.md) (adaptive `K` and the phase gate).
