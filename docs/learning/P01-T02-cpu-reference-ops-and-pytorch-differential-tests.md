# P01-T02: CPU Reference Operators and PyTorch Differential Tests
Status: verified

## What problem does this solve?

Before writing custom CUDA C++ kernels in Phase P02, an inference runtime needs a **trusted CPU reference implementation** of every core Transformer operator:
- **Elementwise Add** (`add`, residual connections)
- **Matrix Multiplication** (`matmul`, linear projections and batched matrix products)
- **Numerically Stable Softmax** (`softmax`, attention probabilities and token sampling)
- **RMSNorm** (`rms_norm`, Root Mean Square Layer Normalization used in Qwen2.5 and Llama)
- **SiLU** (`silu`) and **SwiGLU** (`silu_mul`, gated feed-forward MLP activation)
- **RoPE** (`rope`, half-split Rotary Positional Embedding for Q and K)
- **Scaled Dot-Product Attention** (`attention`, supporting Grouped Query Attention and causal masking)

Why build simple CPU reference operators first?
1. **Oracle for GPU kernels**: In P02, every CUDA kernel will be validated directly against these CPU reference functions. Separating math correctness from GPU thread/synchronization debugging cuts debugging time dramatically.
2. **Numerical stability first**: Naive `exp(x)` overflows to `Inf` above `x ≈ 88.72` in FP32, turning softmax into `Inf / Inf = NaN`. Locking down stability on CPU prevents silent `NaN` propagation later.
3. **Differential validation against PyTorch**: Hand-computed fixtures prove understanding of every equation, while randomized **differential tests** against real **PyTorch** catch subtle edge cases (odd dimensions, negative values, causal prefill vs single-token decode offsets, GQA head grouping, RoPE frequency precision).

## Prerequisites and glossary

Read [P01-T01: Tensor Metadata and CPU Buffers](P01-T01-tensor-metadata-and-cpu-buffers.md) and [GLOSSARY.md](GLOSSARY.md) first.

| Term | Acronym | Plain definition |
| :--- | :--- | :--- |
| Absolute / Relative Tolerance | `atol` / `rtol` | Numeric pass criterion: $|a - b| \le \text{atol} + \text{rtol} \cdot |b|$ to account for valid floating-point summation order differences. |
| Causal Mask | — | Attention constraint forbidding query position $i$ from reading future keys $j > i$ by excluding/masking logits beyond the causal boundary. |
| Differential Testing | — | Comparing two independent implementations (FERRUM CPU vs PyTorch) on identical randomized inputs and asserting errors stay within declared tolerance. |
| Grouped Query Attention | GQA | Attention layout where multiple query heads (`H_q`) share each Key/Value head (`H_kv`), reducing KV cache VRAM by `H_q / H_kv` (for example `14 / 2 = 7` in Qwen2.5-0.5B). |
| Root Mean Square Normalization | RMSNorm | Normalization that divides each vector by $\sqrt{\frac{1}{D}\sum x_j^2 + \epsilon}$ (no mean subtraction) and scales by weight $w_j$. |
| Rotary Positional Embedding | RoPE | Position encoding that rotates pairs of head dimensions by angles $\theta_i = \text{pos} \cdot \text{base}^{-2i/d}$. |
| Sigmoid Linear Unit | SiLU | Smooth activation function $\text{SiLU}(x) = \frac{x}{1 + e^{-x}}$. |
| SwiGLU | — | Gated MLP activation computing $\text{SiLU}(\text{gate}) \odot \text{up}$. |

## Worked example (small numbers)

Every worked example below is verified directly by unit tests in `crates/ferrum-tensor/src/ops.rs`:

### 1. Matrix Multiplication (`[2, 3] x [3, 2] -> [2, 2]`)
$$A = \begin{bmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \end{bmatrix}, \quad B = \begin{bmatrix} 7 & 8 \\ 9 & 10 \\ 11 & 12 \end{bmatrix} \implies C = \begin{bmatrix} 58 & 64 \\ 139 & 154 \end{bmatrix}$$

### 2. Stable Softmax on extreme logits (`[1000.0, 1001.0, 1000.0]`)
- Subtract max $m = 1001.0$ -> `[-1.0, 0.0, -1.0]`.
- $e^{-1} \approx 0.367879$, $e^0 = 1.0$, sum $s \approx 1.735759$.
- Output: `[0.211942, 0.576117, 0.211942]` (sums to `1.0`, zero overflow!).

### 3. RMSNorm (`x = [3.0, 4.0]`, `weight = [2.0, 0.5]`, `eps = 1e-5`)
- Mean square = $(9 + 16)/2 = 12.5$; $\text{RMS} = \sqrt{12.50001} \approx 3.535535$.
- Output: `[1.697056, 0.565685]`.

### 4. SiLU and `silu_mul`
- `gate = [0.0, 1.0]`, `up = [5.0, 2.0]` -> `silu = [0.0, 0.731059]`, `silu_mul = [0.0, 1.462117]`.

### 5. Half-split RoPE (`head_dim = 4`, `pos = 1`, `rope_theta = 10000.0`)
- $\theta_0 = 1.0\text{ rad}$, $\theta_1 = 0.01\text{ rad}$.
- Input `[1.0, 0.0, 0.0, 1.0]` -> output `[0.540302, -0.010000, 0.841471, 0.999950]`.

## Architecture and data flow

```mermaid
flowchart LR
  Inputs["Contiguous CPU Tensors"] --> Validate["Contract Checks<br/>(Device, DType, Contiguous,<br/>Shape, eps/theta validity)"]
  Validate --> Ops["ferrum-tensor::ops<br/>add, matmul, softmax, rms_norm,<br/>silu, silu_mul, rope, attention"]
  Ops --> Output["New Owned CPU Tensor"]
  PyTorch["python/oracle/p01_oracle.py<br/>(PyTorch 2.12.0 CPU)"] -->|"1. Generates tiny fixtures<br/>tests/fixtures/p01_pytorch_reference.json"| IntTest["cargo test<br/>tests/pytorch_reference.rs"]
  PyTorch -->|"2. Streams 200 random JSON cases"| OpEval["target/debug/examples/op_eval<br/>(FERRUM CpuBackend)"]
```

### Data-flow trace (live differential test)
1. `python/oracle/p01_oracle.py --diff --cases 25 --seed 2026` generates 200 seeded random inputs covering all 8 operators (including 2-D and 3-D `matmul`, extreme-scale `softmax`, Qwen2.5 `rope_theta = 1_000_000.0`, causal prefill `S_q == S_kv`, causal decode `S_q == 1`, and non-causal GQA `attention`).
2. Python pipes the JSON batch into the compiled Rust binary `crates/ferrum-tensor/examples/op_eval.rs`, which evaluates every case through `ferrum_tensor::CpuBackend` and prints JSON outputs to stdout.
3. Python evaluates the exact same inputs in PyTorch `2.12.0` CPU, computes `max_abs_err` and `max_rel_err`, and verifies $|a - b| \le \text{atol} + \text{rtol} \cdot |b|$ for every element.

## Implementation steps and code walkthrough

### Files created in P01-T02
- [crates/ferrum-tensor/src/ops.rs](../../crates/ferrum-tensor/src/ops.rs):
  - Public FP32 `Tensor` APIs: `add` (`L11`), `matmul` (`L23`), `softmax` (`L31`), `rms_norm` (`L38`), `silu` (`L52`), `silu_mul` (`L59`), `rope` (`L71`), `attention` (`L82`).
  - Slice-level reference kernels (reused by `CpuBackend` for `F32`/`F16`/`Bf16`): `add_f32` (`L103`), `matmul_f32` (`L107`), `softmax_f32` (`L185`), `rms_norm_f32` (`L220`), `silu_f32` (`L274`), `silu_mul_f32` (`L278`), `rope_f32` (`L285`), `attention_f32` (`L361`).
  - Hand-computed unit tests and malformed-input rejection tests (`L500`–`L603`).
- [crates/ferrum-tensor/examples/op_eval.rs](../../crates/ferrum-tensor/examples/op_eval.rs): Pure-Rust JSON stdin/stdout runner for live differential testing.
- [python/oracle/p01_oracle.py](../../python/oracle/p01_oracle.py): PyTorch reference oracle (`--generate-fixtures` and `--diff` modes).
- [tests/fixtures/p01_pytorch_reference.json](../../tests/fixtures/p01_pytorch_reference.json): 24 tiny deterministic PyTorch fixtures (3 per op, seed `42`, torch `2.12.0.dev20260408+cu128`).
- [crates/ferrum-tensor/tests/pytorch_reference.rs](../../crates/ferrum-tensor/tests/pytorch_reference.rs): Cargo integration tests validating `F32`, `F16`, and `Bf16` outputs against the committed PyTorch fixtures on every `cargo test --workspace` run (including GPU-less CI).

#### Annotated excerpt — half-split RoPE angle precomputation (`crates/ferrum-tensor/src/ops.rs:321-355`)
```rust
let half = head_dim / 2;
let theta_f64 = f64::from(rope_theta);
// Compute inverse frequencies in f64 to avoid precision loss at rope_theta = 1_000_000.0
let inv_freq: Vec<f64> = (0..half)
    .map(|i| theta_f64.powf(-2.0 * (i as f64) / (head_dim as f64)))
    .collect();

let mut cos_table = Vec::with_capacity(seq_len * half);
let mut sin_table = Vec::with_capacity(seq_len * half);
for &pos in positions {
    let pos_f64 = f64::from(pos);
    for &freq in &inv_freq {
        let angle = pos_f64 * freq;
        cos_table.push(angle.cos() as f32);
        sin_table.push(angle.sin() as f32);
    }
}
```

## Why this design? Alternatives and trade-offs

| Decision | Chosen approach | Alternative considered | Trade-off |
| :--- | :--- | :--- | :--- |
| RoPE pairing convention | Half-split (`rotate_half`: `(i, i + d/2)`) | Interleaved (`(2i, 2i+1)`) | Matches HuggingFace Qwen2.5 and Llama directly; avoids channel permutation bugs in P03. |
| RoPE trig precision | `f64` angle computation -> cast `cos`/`sin` to `f32` | `f32` `powf` | Prevents frequency drift at large positions and Qwen2.5's `rope_theta = 1_000_000.0`. |
| Attention causal offset | `attended_len = (s_kv - s_q) + qi + 1` | Assume `s_q == s_kv` only | Supports prefill (`s_q == s_kv`), single-token decode (`s_q == 1`), and chunked prefill (`s_q < s_kv`) with one clean formula. |
| Oracle integration | Standalone `op_eval` example + tiny committed JSON fixtures | Embed PyO3 in `ferrum-tensor` | Keeps runtime crates 100% Python-free and lets CPU CI verify PyTorch parity without installing PyTorch in CI. |

## Safety, complexity and memory costs

- **Safety**: `#![forbid(unsafe_code)]`. All shapes, ranks, GQA divisibility, even RoPE `head_dim`, and finite `eps`/`rope_theta` values are validated before indexing.
- **Time complexity**:
  - `add`, `silu`, `silu_mul`, `rope`, `softmax`, `rms_norm`: $O(N)$.
  - `matmul` (`[B, M, K] x [B, K, N]`): $O(B \cdot M \cdot N \cdot K)$.
  - `attention` (`[B, H_q, S_q, D]` vs `[B, H_kv, S_kv, D]`): $O(B \cdot H_q \cdot S_q \cdot S_{kv} \cdot D)$.
- **Memory cost**: One output allocation per call; `attention_f32` uses an $O(S_{kv})$ reusable row scratch buffer instead of materializing the full $[B, H_q, S_q, S_{kv}]$ attention matrix.

## Commands and actual test results

Ran on `2026-12-26`, `rustc 1.101.0`, Python `3.13.14`, PyTorch `2.12.0.dev20260408+cu128`:

### 1. Deterministic PyTorch fixture generation and Cargo test suite
```text
> C:\Users\Lenovo\AppData\Local\Programs\Python\Python313\python.exe python/oracle/p01_oracle.py --generate-fixtures tests/fixtures/p01_pytorch_reference.json --seed 42 --cases 3
Generated 24 deterministic PyTorch fixtures (torch 2.12.0.dev20260408+cu128, seed=42) -> tests\fixtures\p01_pytorch_reference.json
Exit code: 0

> cargo test --workspace --locked
ferrum-tensor unit tests: 12 passed, 0 failed (includes all 7 ops.rs hand-computed & error tests)
ferrum-tensor pytorch_reference integration tests: 2 passed, 0 failed (24 F32 fixtures + F16/Bf16 bounds)
Exit code: 0
```

### 2. Live 200-case randomized differential test against PyTorch
```text
> cargo build --locked -p ferrum-tensor --example op_eval
> C:\Users\Lenovo\AppData\Local\Programs\Python\Python313\python.exe python/oracle/p01_oracle.py --diff --cases 25 --seed 2026
=== P01 PyTorch Differential Test Report (torch 2.12.0.dev20260408+cu128, seed=2026) ===
Operator      Cases    Max Abs Err    Max Rel Err           Declared Tol   Status
add              25      4.730e-07      5.616e-08 atol=1e-06, rtol=1e-06     PASS
matmul           25      2.059e-06      1.866e-06 atol=1e-04, rtol=1e-04     PASS
softmax          25      1.449e-07      3.016e-07 atol=1e-05, rtol=1e-05     PASS
rms_norm         25      4.703e-07      2.691e-07 atol=1e-05, rtol=1e-05     PASS
silu             25      2.383e-07      1.188e-07 atol=1e-06, rtol=1e-05     PASS
silu_mul         25      4.453e-07      1.273e-07 atol=1e-05, rtol=1e-05     PASS
rope             25      1.141e-07      5.695e-08 atol=1e-05, rtol=1e-05     PASS
attention        25      1.631e-07      2.801e-05 atol=1e-05, rtol=1e-05     PASS
Total cases: 200, Failures: 0
Exit code: 0
```

Note on `attention` `Max Rel Err = 2.801e-05`: that occurs on a near-zero entry where `abs_err <= 1.631e-07`, which is well inside `atol = 1e-05` (`diff <= atol + rtol * |expected|`).

## Failures and debugging notes

1. **Multiple Python installations on Windows**: Default `python` on `PATH` (`Python 3.14.6`) did not have `torch` installed, whereas `C:\Users\Lenovo\AppData\Local\Programs\Python\Python313\python.exe` (`Python 3.13.14`) already had PyTorch `2.12.0.dev20260408+cu128` installed. Remedy: probed all installed Python runtimes before downloading anything, used Python `3.13.14` to run the live differential oracle, and committed tiny deterministic JSON fixtures so `cargo test --workspace` never depends on the caller's Python `PATH`.

## Interview questions and answers

### Questions
1. Why does naive softmax (`exp(x_i) / sum(exp(x_j))`) fail in FP32, and why does subtracting `max(x)` preserve the exact mathematical result?
2. How does RMSNorm differ from standard LayerNorm, and why do modern LLMs like Qwen2.5 and Llama prefer RMSNorm?
3. What is the difference between **half-split RoPE** (`rotate_half`) and **interleaved RoPE**, and why must our runtime match the model family's exact convention?
4. In Grouped Query Attention (GQA) with `H_q = 14` and `H_kv = 2`, which KV head does query head `h = 9` attend to?
5. Why do we declare explicit tolerances (`atol`, `rtol`) when comparing FERRUM CPU FP32 matmul against PyTorch CPU FP32 matmul instead of requiring bit-for-bit equality?

### Answers
1. In FP32, `exp(x)` overflows to `+Inf` above `x ≈ 88.72`, causing `Inf / Inf = NaN`. Subtracting any constant $m$ multiplies numerator and denominator by $e^{-m}$, which cancels out algebraically while keeping every exponent $\le 0$ so `exp` stays in $(0, 1]$.
2. LayerNorm subtracts the mean and divides by standard deviation (requiring two reduction passes plus both $\gamma$ and $\beta$). RMSNorm skips mean centering and shift $\beta$, computing only $\sqrt{\frac{1}{D}\sum x_j^2 + \epsilon}$, reducing memory bandwidth while preserving LLM quality.
3. Half-split RoPE pairs dimension $i$ with $i + d/2$; interleaved RoPE pairs $2i$ with $2i + 1$. Using the wrong pairing rotates unrelated Q/K channels and corrupts attention scores even though tensor shapes look right.
4. Group size is $14 / 2 = 7$. Contiguous head grouping (`kv_head = q_head / 7`) maps query heads `0..7` to KV head `0` and `7..14` to KV head `1`, so `h = 9` maps to KV head `1`.
5. Floating-point addition is not associative. PyTorch CPU executes vectorized BLAS/FMA reductions in a different summation order than scalar Rust loops, producing tiny `~1e-6` rounding differences even when both formulas are mathematically identical.

## Hands-on exercise

1. Run the live PyTorch differential oracle yourself with a fresh seed and 30 cases per op (240 total cases):
   ```powershell
   cargo build --locked -p ferrum-tensor --example op_eval
   & "C:\Users\Lenovo\AppData\Local\Programs\Python\Python313\python.exe" python/oracle/p01_oracle.py --diff --cases 30 --seed 999
   ```
2. Inspect the `Max Abs Err` table and notice why `matmul` has slightly higher rounding error (`~2e-6`) than `add` (`~5e-7`) (hint: `matmul` sums `K` products per output element).

## Sources and next step

- Vaswani et al., *Attention Is All You Need*: https://arxiv.org/abs/1706.03762
- Zhang & Sennrich, *Root Mean Square Layer Normalization*: https://arxiv.org/abs/1910.07467
- Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding*: https://arxiv.org/abs/2104.09864
- Ainslie et al., *GQA: Training Generalized Multi-Query Transformer Models*: https://arxiv.org/abs/2305.13245
- Next step: [P01-T03: Backend Trait and Typed Device/DType Dispatch](P01-T03-backend-trait-and-typed-dispatch.md).
