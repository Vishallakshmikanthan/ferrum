# P11-T03: Engineering Case Study, Interview Guide, Owner-Led Demo, and Release Tag Gate
Status: verified (release tag withheld pending owner approval and fresh-checkout reproduction)

## What problem does this solve?

Building a working runtime and passing tests is only half of recruitment and open-source release readiness. Hiring panels, technical reviewers, and future maintainers want to see **how you think as a systems engineer**, not just a list of features:
1. **An honest engineering case study ([docs/CASE_STUDY.md](../CASE_STUDY.md))**: Explains one concrete profiler-proven bottleneck (P06 decode stalled at `105.1 tok/s` / `58.5 tok/s` at `ctx = 1024`), documents three real **failed/negative approaches** with raw numbers (`64x64x16` SIMT tiled GEMM trailing `cuBLASLt` by `4.15x–6.8x`, `W4A16` losing at `B = 8` at `0.75x–0.82x`, and `W4A16` speculative draft slowing decode to `0.73x–0.86x`), shows the **measured improvements** (`9.57x` Split-K attention, `147x` lower host dispatch via CUDA Graphs -> `191.1 tok/s` `B = 1` / `1,024.3 tok/s` `B = 8`, `423.3 tok/s` `W4A16` `B = 1`, `895.2 out/s` live HTTP/SSE), and states the **engineering trade-offs** cleanly.
2. **An interview guide & owner-led live demo runbook ([docs/INTERVIEW_GUIDE.md](../INTERVIEW_GUIDE.md))**: Prepares the owner to lead a crisp 10-minute live demonstration without relying on the coding agent, backed by first-principles system design Q&A across every phase (P00–P10).
3. **A strict pre-tag release gate ([docs/RELEASE_CHECKLIST.md](../RELEASE_CHECKLIST.md))**: Enforces `IMPLEMENTATION.md` Section 5's rule: **"publish tagged release only after owner approval; fresh checkout reproduction by owner; no fake numbers or unsupported claims."** Drafts exact `v0.1.0` release notes and tagging commands WITHOUT creating or pushing any git tag prematurely (`git tag` count verified `0`).

**Why this matters to AI infrastructure**: Great infrastructure engineers are measured by their ability to diagnose real bottlenecks with profilers, kill approaches that fail measurement, communicate trade-offs transparently, and leave behind reproducible systems anyone can verify independently.

## Prerequisites and glossary

Read [benchmarks/REPORT.md](../../benchmarks/REPORT.md), [docs/THREAT_MODEL.md](../THREAT_MODEL.md), [docs/MODEL_SUPPORT.md](../MODEL_SUPPORT.md), and [docs/STATUS.md](../STATUS.md) first.

| Term | Acronym | Plain definition |
| :--- | :--- | :--- |
| Engineering Case Study | — | Structured narrative linking profiler evidence -> hypothesis -> failed experiments -> winning optimizations -> trade-offs, backed strictly by raw benchmark files. |
| Owner-Led Demo | — | Repeatable 10-minute walkthrough the repository owner executes and explains end-to-end without an AI coding assistant. |
| Release Tag Gate | — | Mandatory stop point holding `git tag v0.1.0` until the owner runs a fresh-checkout reproduction and explicitly approves publishing the tag. |
| Fresh-Checkout Reproduction | — | Cloning the repository into a clean directory and verifying build, tests, and local serving purely from documented commands in `docs/INSTALL.md`. |

## Worked example (small numbers)

Follow the exact quantitative progression explained in [docs/CASE_STUDY.md](../CASE_STUDY.md) on `Qwen/Qwen2.5-0.5B-Instruct` (`BF16`, `942 MiB` weights, RTX 5070 `317.73 GB/s` empirical DRAM BW):
- **Physical BF16 bandwidth ceiling (`B = 1`)**: $\frac{317.73\text{ GB/s}}{0.988\text{ GB/token}} \approx 321\text{ tok/s}$ (`3.11 ms/token`).
- **P06 baseline (`B = 1, ctx = 1024`)**: `17.10 ms/tok` (`58.5 tok/s` — `18%` of DRAM ceiling). `nsys` exposed `40.4%` GPU time in low-occupancy paged attention + `3.49 ms` WDDM host launch latency.
- **After P07-T02 (Split-K FlashDecoding + vertical fusion + `cuBLASLt`)**: `6.17 ms/tok` (`162.1 tok/s` at `ctx = 1024`), still paying WDDM per-kernel launch overhead (`~340` launches/step).
- **After P07-T03 (CUDA Graphs `[1, 2, 4, 8]` + persistent metadata)**: **`5.30 ms/tok`** (**`188.7 tok/s`**, **`3.23x`** vs P06; `191.1 tok/s` at `ctx = 128`, `1,024.3 tok/s` at `B = 8`), collapsing host dispatch **`147x`** (`3,494.8 us -> 23.8 us`) with `max_logit_diff = 0.0`.
- **After P08-T02 (`W4A16` fused dequant-GEMV, `B = 1`)**: shrinks weight traffic `~3.8x`, breaking past the `321 tok/s` BF16 ceiling to **`423.3 tok/s` (`1.70x`)**—with explicit trade-offs of higher perplexity (`104.34 -> 143.05`) and losing to BF16 Tensor Cores at `B = 8` (`879.5 vs 1,173.0 tok/s`, `0.75x`).

## Architecture and data flow

```mermaid
flowchart LR
  Bottleneck["P06 Decode Wall<br/>58.5 tok/s @ ctx=1024<br/>(nsys: 40.4% attn + 3.49ms WDDM)"]
  Bottleneck --> Failed1["Negative #1: SIMT Tiled GEMM<br/>4.15x–6.8x slower than cuBLASLt"]
  Bottleneck --> Fix1["P07-T02: Split-K (9.57x) + Fusion + cuBLASLt"]
  Fix1 --> Fix2["P07-T03: CUDA Graphs (147x lower dispatch)<br/>191.1 tok/s B=1 | 1,024.3 tok/s B=8"]
  Fix2 --> Fix3["P08-T02: Fused W4A16 (B=1: 423.3 tok/s)<br/>P08-T04: W8A16 Speculative (1.18x lossless)"]
  Fix2 --> Failed2["Negative #2 & #3:<br/>W4A16 at B=8 (0.75x) & W4A16 Draft (0.73x)"]
```

## Implementation steps and code walkthrough

1. **Engineering Case Study** ([docs/CASE_STUDY.md](../CASE_STUDY.md)):
   - Traces P06's measured bottleneck -> `nsys 2026.5.2` + NVTX3 Roofline evidence -> 3 honest negative results (SIMT tiled GEMM, `W4A16` `B=8` crossover, `W4A16` draft & CPU-softmax stochastic speculative decoding) -> 4 winning optimizations -> 4 architectural trade-offs, cross-checked strictly against `benchmarks/REPORT.md` and `benchmarks/results/*.json`.
2. **Interview Guide & 10-Minute Owner-Led Live Demo Runbook** ([docs/INTERVIEW_GUIDE.md](../INTERVIEW_GUIDE.md)):
   - Provides a 30-second honest elevator pitch, 8 technical deep-dive Q&As spanning Rust/CUDA FFI, PagedAttention/CoW/ABA, continuous batching, CUDA Graphs, quantization/speculative decoding, CUDA Rust/Lean 4, and P10 disaggregation, plus a minute-by-minute live demo runbook built around [scripts/demo.ps1](../../scripts/demo.ps1).
3. **Pre-Tag Release Checklist & Draft Notes** ([docs/RELEASE_CHECKLIST.md](../RELEASE_CHECKLIST.md)):
   - Lists every automated gate passed, exact fresh-checkout clone & verification commands for the owner, draft `v0.1.0` release notes, and manual `git tag` commands withheld until explicit owner sign-off.

## Why this design? Alternatives and trade-offs

- **Withholding `git tag v0.1.0` until explicit owner approval**: Matches `IMPLEMENTATION.md` Section 5 ("publish tagged release only after owner approval") so the owner verifies fresh-checkout reproduction personally before immutable release tags are created.
- **Leading with negative results in `CASE_STUDY.md` and `INTERVIEW_GUIDE.md`**: Proactively explaining why SIMT GEMM lost to `cuBLASLt` and why `W4A16` lost at `B = 8` signals genuine Roofline mastery far more effectively than cherry-picking best-case numbers.

## Safety, complexity and memory costs

- Pure release engineering documentation and verification gates; zero runtime overhead.

## Commands and actual test results

- Verified zero premature git tags: `git tag -l` -> **`0` tags**.
- Verified zero broken relative markdown links across all P11 documentation, ADRs, lessons, `README.md`, `STATUS.md`, `INDEX.md`, and `benchmarks/REPORT.md`.
- Verified `CASE_STUDY.md` exact metrics against raw JSONs (`879.5–959.9 tok/s` vs `1,173.0 tok/s` BF16 at `B = 8`; caught and corrected a minor draft discrepancy against `p08_t02_quant_gpu_bench.json`!).

## Failures and debugging notes

- Caught a draft number mismatch in `docs/CASE_STUDY.md` (`894–974` vs `1,187`) while cross-checking the script-generated `benchmarks/REPORT.md` (`879.5–959.9` vs `1,173.0` from `p08_t02_quant_gpu_bench.json`) and fixed it immediately—reinforcing why script-generated reports catch human transcription drift.

## Interview questions and answers

### Questions
1. Why is `W4A16` faster than `BF16` at `B = 1` (`1.70x`) yet slower at `B = 8` (`0.75x`), and how should a production runtime exploit both?
2. Why did `nsys` show `3.49 ms` of CPU launch latency per decode step on Windows, and how did CUDA Graphs collapse it `147x` without breaking dynamic paged KV tables?
3. What makes `W8A16` a successful speculative draft (`1.18x` lossless) when `W4A16` failed (`0.73x–0.86x`) on `Qwen2.5-0.5B-Instruct`?
4. Why does FERRUM withhold `git tag v0.1.0` until after a fresh-checkout reproduction by the owner?
5. If an interviewer asks "Is FERRUM ready to replace vLLM in production?", what is the strongest honest answer?

### Answers
1. At `B = 1`, decode is DRAM-bandwidth-bound (`AI ≈ 1 FLOP/B`), so reading `4x` fewer weight bytes wins. At `B = 8`, `BF16` `cuBLAS` engages Blackwell Tensor Cores while SIMT `W4A16` hits a compute ceiling. A production runtime dispatches `W4A16` for small `M <= 4` and switches to Tensor Core BF16 / native FP8 / NVFP4 for `M >= 8`.
2. Submitting `~340` individual `cuLaunchKernel` calls per token through Windows WDDM's driver queue burns `~10 us` per launch. CUDA Graphs record all kernels once into a replayable `CUgraphExec` per shape bucket `[1, 2, 4, 8]` reading from fixed-address `PersistentRaggedMeta` buffers updated via async DMA, so one `cuGraphLaunch` (`22–24 us`) dispatches the entire Transformer pass.
3. On a small `0.5B` model, `W4` quantization hurts perplexity (`104.34 -> 143.05`) and drops draft acceptance to `46%–77%`, wasting target verification work on frequent rollbacks. `W8` keeps perplexity virtually lossless (`103.51`), yielding `96%–100%` acceptance so each verification pass amortizes weight reads cleanly.
4. A working local checkout can hide untracked files, local cache state, or undocumented environment tweaks. Requiring a clean `git clone` reproduction verifies that external users and reviewers can genuinely build and run the release before publishing an immutable tag.
5. "No—FERRUM is a research-grade single-node runtime built from first principles to master and verify every layer of AI serving (Rust FFI safety, custom CUDA kernels, PagedAttention, continuous batching, CUDA Graphs, quantization, speculative decoding, and disaggregated control planes). Unlike production vLLM/SGLang, it targets one verified model family (`Qwen2.5`), lacks multi-GPU NCCL/NIXL execution on this single-GPU laptop, and omits built-in TLS/RBAC—which are all explicitly documented in `docs/MODEL_SUPPORT.md` and `docs/THREAT_MODEL.md`."

## Hands-on exercise

Complete your **Owner Fresh-Checkout Reproduction** from [docs/RELEASE_CHECKLIST.md](../RELEASE_CHECKLIST.md) Section 2 in a fresh temporary clone (`ferrum-fresh-check`), run `scripts/demo.ps1` end-to-end, and practice delivering the 3-minute architecture + case-study walkthrough aloud from [docs/INTERVIEW_GUIDE.md](../INTERVIEW_GUIDE.md). Once satisfied, approve tagging `v0.1.0`!

## Sources and next step

- `IMPLEMENTATION.md` Section 5 (P11-T03) and Section 9
- **Final P11 Release Gate**: STOP here for owner fresh-checkout reproduction, review, explanation in your own words, and explicit approval before creating/pushing the `v0.1.0` git tag.
