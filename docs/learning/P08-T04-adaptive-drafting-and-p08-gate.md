# P08-T04: Adaptive Draft Length Control, End-to-End Speculative Benchmarking, and Phase P08 Gate
Status: verified

## What problem does this solve?

In [P08-T03](P08-T03-speculative-decoding-rejection-sampling-and-kv-rollback.md), speculative decoding accelerates a full-precision target model whenever the draft model's acceptance rate $\alpha$ is high and drafting is substantially faster than target verification. However, a **fixed** draft length $K$ (e.g., always drafting `K = 6`) has a well-known failure mode in real serving workloads:
- On **predictable / structured / code prompts** ($\alpha \approx 0.85$–$0.95$), drafting `K = 6..8` tokens accepts most of the block and achieves large speedups.
- On **unpredictable / high-entropy / creative prompts** ($\alpha \approx 0.25$–$0.45$), drafting `K = 6` wastes `4–5` draft steps every single round only to throw them away and roll back KV caches — making speculative decoding **slower** than standard target decoding!

An **adaptive draft length controller (`AdaptiveDraftController`)** continuously observes the real acceptance rate $\hat{\alpha}$ and real per-round timings ($\hat{t}_{\text{draft}}$ per draft token and $\hat{t}_{\text{verify}}(K)$ per target verification step) and chooses the optimal $K \in [K_{\min}, K_{\max}]$ dynamically on every round!

## Prerequisites and glossary

Read [P08-T01](P08-T01-weight-only-int8-int4-quantization-and-perplexity.md), [P08-T02](P08-T02-fused-dequant-gemm-and-blackwell-fp8-nvfp4.md), [P08-T03](P08-T03-speculative-decoding-rejection-sampling-and-kv-rollback.md), and [GLOSSARY.md](GLOSSARY.md) first.

| Term | Acronym | Plain definition |
| :--- | :--- | :--- |
| Expected Tokens Per Cycle | $E[\tau(K)]$ | Under i.i.d. acceptance probability $\alpha$, the expected number of committed tokens per verify round is $\frac{1 - \alpha^{K+1}}{1 - \alpha}$ (approaching $K + 1$ as $\alpha \to 1$). |
| Draft-to-Target Cost Ratio | $c = t_d / t_v$ | Ratio of one draft token's latency to one target verify pass latency; lower $c$ allows larger optimal $K$. |
| Adaptive Draft Controller | — | Closed-loop controller tracking EMA acceptance $\hat{\alpha}$ and measured latencies $(\hat{t}_d, \hat{t}_v)$ to select $K^* = \arg\max_{K \in [K_{\min}, K_{\max}]} \frac{E[\tau(K)]}{K \cdot \hat{t}_d + \hat{t}_v(K)}$. |
| Speculative Break-Even Point | — | Minimum acceptance rate $\alpha_{\min}$ where speculative throughput equals non-speculative target decode (`E[tau(K)] / (K*t_d + t_v) >= 1 / t_target`). |

## Worked example (small numbers)

Suppose target decode takes `t_target = 5.2 ms`, target verify takes `t_v(K) ≈ 5.5 + 0.15 * K ms`, and a quantized `W4A16` draft token takes `t_d = 2.0 ms`:
- **High acceptance ($\alpha = 0.90$)**:
  - `K = 1`: $E[\tau] = 1.90$ in $2.0 + 5.65 = 7.65\text{ ms}$ -> `248 tok/s` (`1.29x` vs `192 tok/s`).
  - `K = 4`: $E[\tau] = \frac{1 - 0.9^5}{0.1} = 4.095$ in $8.0 + 6.10 = 14.10\text{ ms}$ -> **`290 tok/s`** (**`1.51x`**!).
  - `K = 6`: $E[\tau] = 5.217$ in $12.0 + 6.40 = 18.40\text{ ms}$ -> `284 tok/s`.
  - Optimal $K^* = \mathbf{4}$!
- **Low acceptance ($\alpha = 0.30$)**:
  - `K = 6`: $E[\tau] = 1.428$ in $18.40\text{ ms}$ -> **`77.6 tok/s`** (`0.40x` — huge slowdown!).
  - `K = 1`: $E[\tau] = 1.300$ in $7.65\text{ ms}$ -> `170 tok/s` (`0.88x` — much smaller overhead, or `K = 0` bypass if below break-even!).
  - Controller shrinks $K \to K_{\min}$ automatically so bad prompts don't collapse!

## Architecture and data flow

### Proposed files to create / change
1. **`crates/ferrum-engine/src/speculative.rs`**:
   - Add `AdaptiveDraftConfig` (`min_k`, `max_k`, `initial_k`, `ema_alpha`, `warmup_rounds`, `allow_bypass_zero: bool`) and `AdaptiveDraftController`:
     - `select_k(&self) -> usize` (maximizes empirical expected `tokens / ms` over `K in [min_k, max_k]`, with optional `K = 0` target-only bypass when even `K = 1` falls below observed target speed).
     - `observe_round(&mut self, proposed_k: usize, accepted: usize, draft_ms: f64, verify_ms: f64)`.
   - Integrate `DraftLengthPolicy::{Fixed(usize), Adaptive(AdaptiveDraftConfig)}` directly into `SpeculativeConfig` and record `draft_k_history: Vec<usize>` in `SpeculativeStats`!
2. **`crates/ferrum-engine/examples/p08_t03_t04_speculative_bench.rs`**:
   - Benchmarks the **exact same target model (`Qwen/Qwen2.5-0.5B-Instruct` `BF16` P07 CUDA Graph)** and identical sampling settings across:
     1. Baseline `BF16` Target (non-speculative, P07 CUDA Graph)
     2. Speculative Greedy with `W4A16` quantized draft (`Fixed K = 2, 4, 6` and `Adaptive K`, BOTH fitting in `< 1.4 GiB` of our `7.93 GiB` VRAM!)
     3. Speculative Stochastic Rejection Sampling (`T = 0.8, top_k = 40, top_p = 0.9, seed = 42`)
   - Tests multiple prompt regimes (structured/code high-acceptance vs prose medium-acceptance), verifies **100% exact greedy token parity vs baseline**, reports exact acceptance rates, mean accepted tokens/round, KV rollback counts, `0` KV leaks, VRAM budgets, and honest end-to-end `tok/s` (including any negative results where `W4A16` draft latency is too close to `BF16` target!).
   - Exports `benchmarks/results/p08_speculative_bench.json`.

### Expected tests
- Unit tests in `ferrum-engine::speculative`:
  - `adaptive_controller_grows_k_on_high_acceptance_and_shrinks_on_low_acceptance` (deterministic synthetic latency/acceptance regimes).
  - End-to-end adaptive speculative test verifying `100%` greedy parity vs target baseline while `draft_k_history` dynamically adapts.
- Full P08 Gate checks: `cargo fmt --all -- --check`, CPU & CUDA `cargo clippy --workspace --all-targets -- -D warnings`, full CPU & CUDA `cargo test --workspace --locked`, and `compute-sanitizer` (`memcheck --leak-check full` & `racecheck`) with `0` errors/leaks/hazards.

## Implementation steps and code walkthrough

Symbols are in [speculative.rs](../../crates/ferrum-engine/src/speculative.rs).

| Symbol (line) | Role |
| :--- | :--- |
| `AdaptiveDraftConfig` (L82) | `min_k = 1`, `max_k = 6`, `initial_k = 4`, `ema_alpha = 0.30`, `allow_bypass_zero = false` by default. `validate()` (L110) checks bounds. |
| `DraftLengthPolicy` (L134) | `Fixed(K)` or `Adaptive(cfg)`. Stored in `SpeculativeConfig` (L238). |
| `AdaptiveDraftController` (L143) | Holds EMAs: acceptance, draft ms per token, verify base ms, verify slope ms per extra row. |
| `expected_tokens_per_round` (L171) | `(1 - a^(K+1)) / (1 - a)`. |
| `select_k` (L181) | Returns the current `K`. |
| `observe_round` (L191) | Updates the EMAs from one round, then picks the `K` in `[min_k, max_k]` that maximizes `E[tokens] / (K * t_draft + t_verify(K))`. |
| `SpeculativeStats.draft_k_history` (L253) | Records the `K` used in every round. |

The first round uses weight `1.0` for the EMAs (no stale prior). Later rounds use `ema_alpha`. The controller needs no extra GPU work. It only reads timings the loop already measures.

### Worked example check

With `t_target = 5.2 ms`, `t_v(K) = 5.5 + 0.15 K ms`, `t_d = 2.0 ms`, `a = 0.9`: `K = 4` gives `4.095 / 14.10 ms = 290 tok/s`, `K = 6` gives `284 tok/s`. At `a = 0.3`, `K = 6` gives `77.6 tok/s` and `K = 1` gives `170 tok/s`. The unit test `adaptive_controller_grows_k_on_high_acceptance_and_shrinks_on_low_acceptance` feeds such regimes and asserts the direction of `K`.

## Why this design? Alternatives and trade-offs

| Choice | Alternative | Trade-off |
| :--- | :--- | :--- |
| Throughput model from measured EMAs | Fixed `K` | Costs a few floating-point operations per round. Adapts to prompt type. |
| EMA with `alpha = 0.30` | Sliding window | Simple and constant memory. Reacts in about 3 rounds. |
| `K >= 1` by default | Allow `K = 0` bypass | `allow_bypass_zero` exists but is off. We did not measure a case that needs it. |
| i.i.d. acceptance model | Per-position acceptance | Real acceptance falls with position. The i.i.d. model is a simplification. Results below show it still helps. |

## Safety, complexity and memory costs

- No `unsafe`. The controller is plain `f64` arithmetic, `O(max_k)` per round, `O(1)` memory.
- `K` is clamped to `[min_k, max_k]`, so a bad timing sample cannot request an unbounded draft.
- KV blocks for `K` rows are bounded by `max_k + 1`.

## Commands and actual test results

Raw data: [p08_speculative_bench.json](../../benchmarks/results/p08_speculative_bench.json). Target: BF16 `Qwen/Qwen2.5-0.5B-Instruct`, CUDA Graph decode, `max_tokens = 64`, RTX 5070 Laptop. Baseline: `242.6 tok/s` on `code_rust_binary_search`, `232.8 tok/s` on `technical_gpu_explanation`.

Each row is one run. Numbers vary a few percent between runs (the baseline was `234.8` and `242.2` in an earlier run of the same code).

**`technical_gpu_explanation`** (baseline `232.8 tok/s`)

| Draft | Policy | Acceptance | Tokens/round | tok/s | vs baseline | Greedy match |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| W4A16 G128 | fixed K=2 | 74.0% | 2.42 | 201.2 | 0.86x | 64/64 |
| W4A16 G128 | fixed K=4 | 62.0% | 3.32 | 199.2 | 0.86x | 64/64 |
| W4A16 G128 | fixed K=6 | 46.4% | 3.50 | 169.0 | 0.73x | 64/64 |
| W4A16 G128 | adaptive 1..6 | 65.4% | 2.17 | 180.9 | 0.78x | 64/64 |
| W8A16 | fixed K=4 | 100.0% | 4.85 | 260.4 | **1.12x** | 64/64 |
| W8A16 | adaptive 1..6 | 100.0% | 6.30 | 274.9 | **1.18x** | 64/64 |
| W8A16 | stochastic T=0.8 k=40 p=0.9, adaptive | 98.1% | 6.30 | 178.5 | 0.77x | n/a (sampling) |

**`code_rust_binary_search`** (baseline `242.6 tok/s`)

| Draft | Policy | Acceptance | Tokens/round | tok/s | vs baseline | Greedy match |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| W4A16 G128 | fixed K=2 | 77.6% | 2.52 | 209.6 | 0.86x | first 10 tokens |
| W4A16 G128 | fixed K=4 | 64.3% | 3.50 | 206.1 | 0.85x | first 10 tokens |
| W4A16 G128 | fixed K=6 | 62.0% | 4.50 | 207.4 | 0.86x | 64/64 |
| W4A16 G128 | adaptive 1..6 | 76.5% | 2.63 | 201.2 | 0.83x | first 10 tokens |
| W8A16 | fixed K=4 | 96.2% | 4.85 | 251.8 | 1.04x | first 10 tokens |
| W8A16 | adaptive 1..6 | 96.0% | 4.20 | 245.0 | 1.01x | first 10 tokens |
| W8A16 | stochastic T=0.8 k=40 p=0.9, adaptive | 100.0% | 6.30 | 179.7 | 0.74x | n/a (sampling) |

Reading the tables:

1. **`W8A16` is a real lossless speedup on this card** (`1.04x`–`1.18x`). Combined weights: `1,674.9 MiB`.
2. **`W4A16` loses (`0.73x`–`0.86x`).** Acceptance is `46–77%` because 4-bit error moves the logits. The draft is only about `1.7x` faster than the target at `B = 1` (see P08-T02). That is below break-even for a 0.5B model. This is a negative result. It would likely change with a larger target model, where the draft-to-target cost ratio is much smaller.
3. **Adaptive `K` beat the best fixed `K` for `W8A16` on the first prompt** (`274.9` vs `260.4 tok/s`). The controller ramped `K` to 6 after high acceptance. It also beat `fixed_k6` for `W4A16` (`180.9` vs `169.0`). It did not beat `fixed_k2` for `W4A16` (`201.2`). The gain is real but not universal.
4. **Greedy parity on the second prompt:** all runs except one diverge after token 10. See P08-T03 "Failures", item 1. The cause is BF16 batching non-associativity (`M = 1` vs `M = K + 1`). FP32 tests match 100%.
5. **Stochastic rejection is correct but slow here.** Acceptance is `98–100%`. The CPU softmax over the full vocabulary limits speed (`0.74–0.77x`). The top-k partition fix doubled the speed from `86–89 tok/s`.
6. `0` KV leaks in all 14 speculative runs and both baselines.

### P08 gate evidence (this machine, final run)

| Check | Command | Result |
| :--- | :--- | :--- |
| Format | `cargo fmt --all -- --check` | clean (rc 0) |
| Clippy CPU | `cargo clippy --workspace --all-targets -- -D warnings` | clean |
| Clippy CUDA | `cargo clippy --workspace --all-targets --features ferrum-cli/cuda -- -D warnings` | clean |
| Tests CPU | `cargo test --workspace --locked` | **103 passed, 0 failed** |
| Tests CUDA | `cargo test --workspace --features ferrum-cli/cuda --locked` | **117 passed, 0 failed** |
| Sanitizer | `compute-sanitizer` memcheck `--leak-check full` and racecheck on P08 GPU tests | `0 errors`, `0 bytes leaked`, `0 hazards` (3 runs for T02, 1 run for T03) |
| Quality | HF `transformers 5.27.1` BF16 vs FERRUM BF16 perplexity | `104.57` vs `104.34` |
| Rollback | paged test, `block_size = 4` | `0` leaked blocks |

## Failures and debugging notes

1. **Flaky `cublasLtCreate` in the full CUDA test run.** When `p07_t02_...cublaslt...` and `p08_t02_...fp8_nvfp4_probe` ran in parallel, one failed with `CUBLAS_STATUS_NOT_INITIALIZED` about 80% of the time. Each passes alone and with `--test-threads=1`. I tried (a) taking the capture guard earlier in `CuBlasLtHandle::new`, (b) a process-wide mutex around create and destroy. Neither fixed it, so I reverted both. Remedy used: a test-only mutex `CUBLASLT_TEST_LOCK` in [gpu_ops.rs](../../crates/ferrum-cuda/tests/gpu_ops.rs). After that, `gpu_ops` passed 6 of 6 runs. **The root cause is not found.** It is listed as a known issue in [STATUS.md](../STATUS.md). The engine code never creates two Lt handles at the same time in one thread, and all engine tests passed.
2. **Clippy `needless_range_loop`** in `quant.rs`: the group index addresses several arrays with different strides. A module-level `allow` with a reason was added.
3. **Clippy on CPU-only builds** failed for the three P08 examples (unused imports, dead code, a `return`). Their CUDA parts are now behind `#[cfg(feature = "cuda")]` and the file allows dead code only when `cuda` is off.
4. **Benchmark JSON was not refreshed** at first because the example prints to stdout. The file is now written by redirecting stdout.

## Interview questions and answers

**Q1. Why does the controller use measured timings, not only the acceptance rate?**
A. Break-even depends on the cost ratio of draft to target, not on acceptance alone. The same `a = 0.62` is a win for a cheap draft and a loss for an expensive one.

**Q2. What is the expected number of tokens per round for `a = 0.9`, `K = 4`?**
A. `(1 - 0.9^5) / (1 - 0.9) = 4.095`.

**Q3. Why did `W4A16` lose while `W8A16` won?**
A. `W4A16` accepts fewer tokens (`46–77%` vs `96–100%`), and its draft is only modestly cheaper than the target on a 0.5B model.

**Q4. Why can greedy speculative output differ from baseline in BF16?**
A. The verify pass multiplies `K + 1` rows at once. BF16 accumulation order depends on that batch size. A near-tie logit can flip. The algorithm is still exact in real arithmetic. FP32 tests prove the logic.

**Q5. What does the P08 gate say about FP8 and NVFP4?**
A. Live `cublasLt` probes ran native FP8 E4M3 and NVFP4 E2M1 Tensor Core GEMMs on `sm_120` with `max_abs_err = 0.0` on the probe inputs (up to `94.5` and `129.1 TFLOPS` at `1024^3`). FERRUM's model path still stores weights as `INT8`/`INT4` and dequantizes in the kernel. The probes show hardware support, not an end-to-end FP8 model.

## Hands-on exercise

Run `cargo run --release --locked -p ferrum-engine --features cuda --example p08_t03_t04_speculative_bench` and open the JSON. For one `W4A16` run, compute `E[tokens] / (K * draft_ms_per_token + verify_ms)` from `draft_ms`, `target_verify_ms` and `rounds`. Compare it with the reported `decode_tok_per_sec`. Explain any gap.

## Sources and next step

- [IMPLEMENTATION.md](../../IMPLEMENTATION.md) Section 5, P08.
- [ADR 0009](../adr/0009-p08-quantization-blackwell-fp8-nvfp4-and-speculative-decoding.md).
- Next: P09 after owner review. Please explain P08 in your own words first.
