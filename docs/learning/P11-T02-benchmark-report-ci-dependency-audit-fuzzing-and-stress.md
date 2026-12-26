# P11-T02: Benchmark Report (MD + CSV), Demo Script, CI CPU & GPU Jobs, Dependency Audit, Parser Fuzzing, and Scheduler Stress
Status: verified

## What problem does this solve?

Release readiness requires **automated, repeatable engineering evidence** rather than manual checklists:
1. **Consolidated, script-generated benchmark report + CSV**: Across Phases P03–P10, FERRUM accumulated `20` raw JSON artifacts under `benchmarks/results/`. Generating `benchmarks/REPORT.md` and `benchmarks/results/p11_summary_metrics.csv` programmatically from raw JSONs eliminates transcription errors and preserves every negative result and `BLOCKED` item honestly.
2. **Parser fuzzing against adversarial inputs**: External Safetensors headers, `config.json`, `tokenizer.json`, HTTP JSON chat requests, `X-Ferrum-Tenant` headers, and Bearer auth headers are untrusted inputs. Any missing overflow check or `unwrap()` becomes a DoS crash.
3. **High-load multi-tenant scheduler stress testing**: `ContinuousScheduler` + `PagedKvManager` must survive 128+ bursty multi-tenant requests under tight KV budgets, forced evictions, random mid-queue/mid-active cancellations, and bounded queue overload without leaking a single KV block or emitting duplicate terminal states.
4. **Automated dependency & `unsafe` policy audit + split CPU/GPU CI**: CI must enforce formatting, Clippy, fuzz/stress tests, isolated P10 distributed tests, dependency/license/`forbid(unsafe_code)` policy, RustSec advisory scanning, and provide an opt-in self-hosted GPU + `compute-sanitizer` workflow without blocking CPU-only PRs.
5. **Reproducible end-to-end live demo script**: One script (`scripts/demo.ps1`) demonstrating `doctor`, offline `model inspect`, streaming `run`, live `serve`, official Python `openai` SDK streaming, `bench`, and verified post-drain `0` KV leaks.

**Why this matters to AI infrastructure**: Deterministic parser fuzzing actually caught a real integer-overflow bug in `Qwen2Config::validate()` during this very task (`vocab_size = usize::MAX` passed validation before our fix!)—proving why release hardening is engineering, not paperwork.

## Prerequisites and glossary

Read [P04-T03](P04-T03-backpressure-cancellation-auth-rate-limits-and-clients.md), [P06-T02](P06-T02-chunked-prefill-fair-queueing-cancellation-and-backpressure.md), [P11-T01](P11-T01-release-docs-threat-model-license-and-limitations.md), and [benchmarks/MANIFEST.md](../../benchmarks/MANIFEST.md) first.

| Term | Acronym | Plain definition |
| :--- | :--- | :--- |
| Deterministic Mutation Fuzzing | — | Seeded corpus + byte/structural mutation harness exercising parsers with thousands of malformed inputs to prove zero panics and fail-closed `Err(...)` handling on stable Rust CI. |
| Stress Testing (Soak / Contention) | — | Driving a scheduler/allocator under heavy multi-tenant contention, tight KV budgets, overload, and random cancellations to verify conservation invariants and `0` leaks. |
| Dependency & Provenance Audit | — | Automated inspection (`scripts/dependency_audit.py`) of `Cargo.lock` / `cargo metadata --locked` verifying crates.io provenance, license allowlists, `#![forbid(unsafe_code)]` coverage, and RustSec advisories. |
| Optional GPU CI Workflow | — | Dedicated GitHub Actions workflow (`.github/workflows/gpu-optional.yml`, `workflow_dispatch`, self-hosted NVIDIA runner) exercising CUDA tests + `compute-sanitizer` without blocking CPU PRs. |

## Worked example (small numbers)

Look at the real parser bug caught by `crates/ferrum-model/tests/parser_fuzz.rs`:
- Input `config.json`: `{"architectures":["Qwen2ForCausalLM"],"model_type":"qwen2","vocab_size":18446744073709551615,"hidden_size":16,...}`.
- Before P11-T02: `Qwen2Config::validate()` checked `vocab_size == 0` (`false`) and `hidden_size % num_attention_heads == 0` (`true`), returning **`Ok(())`** even though `vocab_size * hidden_size * 4` overflows `usize`!
- Fix in [crates/ferrum-model/src/config.rs#L237-L272](../../crates/ferrum-model/src/config.rs#L237-L272): checked `u32::try_from(vocab_size)` plus checked `a.checked_mul(b).and_then(|e| e.checked_mul(4))` for `embed_tokens`, MLP, `q_proj`, `kv_proj`, and per-token KV cache -> now returns `Err(FerrumError::Overflow)` immediately!

## Architecture and data flow

```mermaid
flowchart LR
  subgraph Raw["Preserved Raw Evidence"]
    JSON["benchmarks/results/*.json (20 artifacts)"]
    LOCK["Cargo.lock + experiments/distributed/Cargo.lock"]
  end

  subgraph Scripts["P11-T02 Automated Generators & Audits"]
    RPT["scripts/generate_benchmark_report.py"] --> MD["benchmarks/REPORT.md"]
    RPT --> CSV["benchmarks/results/p11_summary_metrics.csv (87 rows)"]
    AUD["scripts/dependency_audit.py --strict"] --> AUDJSON["benchmarks/results/p11_dependency_audit.json"]
    DEMO["scripts/demo.ps1 (Live RTX 5070 Demo)"]
  end

  subgraph Tests["Stable Rust Fuzz & Stress Suites (Run in CI)"]
    F1["ferrum-model/tests/parser_fuzz.rs (1,000+ mutations)"]
    F2["ferrum-server/tests/protocol_fuzz.rs (1,000+ mutations + live HTTP)"]
    S1["ferrum-scheduler/tests/stress_scheduler.rs (128 reqs, 8 tenants, 20 KV blocks)"]
  end

  subgraph CI["GitHub Actions"]
    CPUCI[".github/workflows/ci.yml<br/>(CPU fmt/clippy/108 tests + P10 13 tests + audit + RustSec)"]
    GPUCI[".github/workflows/gpu-optional.yml<br/>(Manual self-hosted CUDA 122 tests + sanitizer)"]
  end

  JSON --> RPT
  LOCK --> AUD
  Tests --> CPUCI
  AUD --> CPUCI
```

## Implementation steps and code walkthrough

1. **Deterministic Model Parser Fuzzer & Real Overflow Hardening**:
   - [crates/ferrum-model/tests/parser_fuzz.rs](../../crates/ferrum-model/tests/parser_fuzz.rs): Exercises structured hostile configs, `500` seeded random `config.json` byte/truncation/UTF-8 mutations, explicit Safetensors header attacks (`0` B, `4` B, `u64::MAX`, `1 GiB` header, out-of-bounds `data_offsets`), `250` Safetensors mutations, `250` `tokenizer.json` mutations, and adversarial ChatML inputs.
   - Hardened [crates/ferrum-model/src/config.rs#L237-L272](../../crates/ferrum-model/src/config.rs#L237-L272) with checked overflow guards discovered directly by the fuzzer.
2. **HTTP/JSON Protocol Fuzzer & Live Adversarial Server Suite**:
   - [crates/ferrum-server/tests/protocol_fuzz.rs](../../crates/ferrum-server/tests/protocol_fuzz.rs): Exercises `26` structured OpenAI-subset violations, `1,000` seeded JSON mutations (truncation, byte flips, random binary, deep nesting DoS, `1e309` floats), `RateLimiter` burst stress, AND live loopback HTTP checks for malformed `Authorization` Bearer keys (`401`), hostile `X-Ferrum-Tenant` headers (`400`), garbage JSON (`400`), and post-attack `ferrum_kv_blocks_allocated 0`.
3. **128-Request Multi-Tenant Scheduler Stress Suite**:
   - [crates/ferrum-scheduler/tests/stress_scheduler.rs](../../crates/ferrum-scheduler/tests/stress_scheduler.rs): Drives `ContinuousScheduler` across `128` requests (`8` tenants, `45%` flooding tenant, `70%` shared prefixes, tight `20`-block KV pool, bounded `max_queue_depth = 16`, random mid-queue & mid-active cancellations via both `cancel_sequence` and raw `AtomicBool`), checking `kv_manager.assert_invariants()` and `allocated_blocks <= total_blocks` on EVERY iteration and confirming exact single-terminal-outcome conservation + `0` leaked KV blocks post-drain.
4. **Script-Driven Benchmark Report & CSV**:
   - [scripts/generate_benchmark_report.py](../../scripts/generate_benchmark_report.py) parses all raw JSONs under `benchmarks/results/` and `configs/environment-manifest.json` to emit [benchmarks/REPORT.md](../../benchmarks/REPORT.md) and [benchmarks/results/p11_summary_metrics.csv](../../benchmarks/results/p11_summary_metrics.csv) (`87` structured metric rows).
5. **Dependency, License, Provenance & `#![forbid(unsafe_code)]` Auditor**:
   - [scripts/dependency_audit.py](../../scripts/dependency_audit.py) writes [benchmarks/results/p11_dependency_audit.json](../../benchmarks/results/p11_dependency_audit.json): `0` violations across `270` stable external crates + `175` `experiments/distributed` external crates (`100%` `crates.io-index`, `0` GPL/AGPL/`UNSPECIFIED`, `colored 3.1.1` `MPL-2.0` explicitly disclosed, `9/9` safe crates verified `#![forbid(unsafe_code)]`, local `cargo-audit` honestly marked `BLOCKED` while GitHub CI runs `rustsec/audit-check@v2.0.0`).
6. **CI Workflows & Live End-to-End Demo Script**:
   - Upgraded [.github/workflows/ci.yml](../../.github/workflows/ci.yml) (Windows + Ubuntu CPU matrix + isolated `experiments/distributed` + `dependency_audit.py --strict` + `rustsec-audit` job).
   - Added [.github/workflows/gpu-optional.yml](../../.github/workflows/gpu-optional.yml) (manual `workflow_dispatch` on `[self-hosted, gpu, cuda]` with CUDA Clippy, tests, `doctor --require-gpu`, and optional `compute-sanitizer`).
   - Added [scripts/demo.ps1](../../scripts/demo.ps1) and ran it live on RTX 5070 + `Qwen2.5-0.5B-Instruct`.

## Why this design? Alternatives and trade-offs

- **Deterministic in-repo Rust mutation fuzz tests vs nightly-only `cargo-fuzz`**: Runs cleanly on pinned stable Rust `1.101.0` across Windows MSVC and Linux CI on every push instead of rotting in an unused nightly-only folder.
- **Separate `gpu-optional.yml` workflow vs conditional step inside `ci.yml`**: Keeps GitHub-hosted CPU PR checks fast and always green while letting any self-hosted NVIDIA GPU runner trigger full CUDA + sanitizer validation cleanly.

## Safety, complexity and memory costs

- Fuzz and stress tests run purely in `cargo test` (`< 4.1s` total across all 3 suites); zero runtime overhead added to `ferrum` binaries.
- Checked overflow validation in `Qwen2Config::validate()` adds 5 checked multiplications once at model load time (`< 100 ns`).

## Commands and actual test results

1. **Full CPU Workspace (`fmt`, `clippy -D warnings`, `108` tests)**:
   ```powershell
   cargo fmt --all -- --check
   cargo clippy --workspace --all-targets -- -D warnings
   cargo test --workspace --locked
   ```
   Actual result: Exit code **`0`** — **`108` passed, `0` failed** (including `parser_fuzz` `2/2` in `3.92s`, `stress_scheduler` `1/1` in `0.08s`, `protocol_fuzz` `2/2` in `0.04s`).

2. **Full CUDA GPU Workspace (`clippy -D warnings`, `122` tests on RTX 5070)**:
   ```powershell
   cargo clippy --workspace --all-targets --features ferrum-cli/cuda -- -D warnings
   cargo test --workspace --features ferrum-cli/cuda --locked
   ```
   Actual result: Exit code **`0`** — **`122` passed, `0` failed** (`gpu_ops` `10/10`, `qwen2_inference` `10/10`, all CPU/fuzz/stress/server/CLI tests passing).

3. **Benchmark Report Generator & Dependency Audit**:
   ```powershell
   py -3.13 scripts/generate_benchmark_report.py
   py -3.13 scripts/dependency_audit.py --strict --output benchmarks/results/p11_dependency_audit.json
   ```
   Actual result: Exit code **`0`** — wrote `benchmarks/REPORT.md` + `benchmarks/results/p11_summary_metrics.csv` (`87` CSV rows) + `benchmarks/results/p11_dependency_audit.json` (`policy_status: "PASS"`, `violations: []`, `local_cargo_audit: "BLOCKED"`).

4. **Live RTX 5070 End-to-End Demo (`scripts/demo.ps1`)**:
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts/demo.ps1
   ```
   Actual result: Exit code **`0`** (`cuda:0-bf16` on `Qwen2.5-0.5B-Instruct`):
   - `ferrum doctor`, `ferrum model inspect`, `ferrum run --stream`: all PASS.
   - Official Python `openai 3.76.1` SDK smoke suite: **`7/7` PASS** (`2 + 2 equals 4.`, 30 SSE streaming chunks, `tools` rejected with HTTP `400`).
   - Live concurrent SSE sweep (`max_tokens=24`, `0.0%` err): `C=1`: **`175.2 out/s`** (`TTFT p50 = 9.6 ms`, `TPOT p50 = 5.49 ms`); `C=2`: **`253.7 out/s`**; `C=4`: **`406.4 out/s`**.
   - Post-drain `/metrics`: `ferrum_requests_total 15`, `ferrum_active_requests 0`, **`ferrum_kv_blocks_allocated 0`**, `ferrum_kv_blocks_cached_evictable 3`, **`ferrum_prefix_cache_block_hits_total 24`**, `ferrum_scheduler_iterations_total 209`.

## Failures and debugging notes

1. **Real security bug caught by `parser_fuzz.rs`**: `vocab_size = usize::MAX` (`18446744073709551615`) bypassed `Qwen2Config::validate()`! Fixed by adding checked `u32::try_from(vocab_size)` and checked `a * b * 4` tensor byte-size overflow guards in [crates/ferrum-model/src/config.rs#L237-L272](../../crates/ferrum-model/src/config.rs#L237-L272).
2. **Real WDDM CUDA event visibility race caught during full parallel CUDA test run**: Under 10 parallel CUDA tests in `qwen2_inference.rs:1005`, calling non-blocking `g_alloc.poll_reclaim()` (`cuEventQuery`) immediately after `cuStreamSynchronize` briefly saw `5` blocks still `pending_reclaim` due to WDDM event-completion propagation lag. Switching line `1003` to `g_alloc.wait_and_reclaim_all()` (which executes explicit `cuEventSynchronize` on every pending fence) resolved the race cleanly and made all `122/122` CUDA tests pass!
3. **Script schema mismatches fixed on first run**: Adjusted `generate_benchmark_report.py` for nested `env["cuda"]["status"]["devices"][0]`, `v["perplexity"]["perplexity"]`, and `N=16777216` P09 shape keys.

## Interview questions and answers

### Questions
1. What real bug did FERRUM's deterministic parser fuzzer catch in `ferrum-model`, and why could it crash a server?
2. Why did `g_alloc.poll_reclaim()` fail intermittently right after `cuStreamSynchronize` under parallel WDDM GPU tests, and why did `wait_and_reclaim_all()` fix it?
3. Why does FERRUM generate `benchmarks/REPORT.md` and `p11_summary_metrics.csv` via Python script from raw JSONs instead of hand-editing Markdown tables?
4. What invariants must hold on every single iteration and post-drain in `stress_scheduler.rs`?
5. Why does FERRUM split `.github/workflows/ci.yml` (CPU) and `.github/workflows/gpu-optional.yml` (self-hosted GPU)?

### Answers
1. A hostile `config.json` with `vocab_size = usize::MAX` passed `Qwen2Config::validate()`. Downstream `vocab_size * hidden_size` byte calculations would overflow or attempt a massive allocation/DoS; adding checked overflow guards fails closed at config parse time.
2. `poll_reclaim()` uses non-blocking `cuEventQuery(event)`. On Windows WDDM under multi-thread contention, `cuStreamSynchronize` does not always make `cuEventQuery` immediately observe `CUDA_SUCCESS` on the next CPU instruction; `wait_and_reclaim_all()` calls blocking `cuEventSynchronize(event)`, establishing strict CUDA Driver API happens-before completion.
3. Programmatic generation directly from checked-in raw JSON artifacts eliminates copy-paste transcription drift, enforces reproducible provenance (`source_file` column in CSV), and automatically preserves negative results and `BLOCKED` statuses.
4. On every step: `kv_manager.assert_invariants()` holds, `allocated_blocks <= total_blocks`, `active_len <= max_active_sequences`, and no token emits after a terminal event. Post-drain: `finished + cancelled == accepted`, `accepted + overload_rejections == total_submissions`, `active_len == 0`, `queued_len == 0`, and `allocated_blocks == 0`.
5. Standard GitHub-hosted runners have no NVIDIA GPUs; putting CUDA tests in `ci.yml` would break every PR. Keeping CPU fmt/clippy/fuzz/stress/distributed/audit/RustSec mandatory in `ci.yml` and providing `gpu-optional.yml` (`workflow_dispatch`, `[self-hosted, gpu, cuda]`) gives both universal CPU CI and one-click GPU + `compute-sanitizer` validation.

## Hands-on exercise

1. In `crates/ferrum-model/tests/parser_fuzz.rs`, add an adversarial `config.json` where `hidden_size = 1_000_000_000` and `intermediate_size = 1_000_000_000` (fits in `u32` individually, overflows `hidden_size * intermediate_size * 4`!).
2. Run `cargo test --locked -p ferrum-model --test parser_fuzz` and confirm `Qwen2Config::validate()` catches it cleanly with `FerrumError::Overflow`.

## Sources and next step

- `IMPLEMENTATION.md` Section 5 (P11-T02) and Section 7
- Next step: [P11-T03](P11-T03-case-study-interview-guide-and-release-gate.md) — Engineering case study, interview guide, owner-led demo, and final pre-tag release gate.
