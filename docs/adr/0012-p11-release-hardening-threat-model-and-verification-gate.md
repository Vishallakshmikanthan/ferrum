# ADR 0012: Release Hardening, In-Repo Deterministic Fuzz/Stress Gates, Automated Benchmark Reporting, and Owner Tag Gate

- **Status**: Accepted (Phase P11, verified 2026-12-27)
- **Date**: 2026-12-27
- **Deciders**: FERRUM engineering & learning contract (`AGENTS.md`, `IMPLEMENTATION.md`)

## Context

Phase P11 prepares FERRUM (`v0.1.0`) for public release and technical recruitment review. We needed to decide:
1. How to fuzz untrusted parsers (`config.json`, Safetensors binary headers, `tokenizer.json`, HTTP/JSON chat requests, auth/tenant headers) and stress-test `ContinuousScheduler` reliably across Windows 11 and Linux CI without requiring nightly `cargo-fuzz`.
2. How to guarantee `benchmarks/REPORT.md` and summary CSV exports never drift from or fabricate raw measurements.
3. How to audit dependencies, licenses, and `#![forbid(unsafe_code)]` boundaries both locally (without requiring unapproved global tool installs) and in GitHub Actions CI.
4. When to create and push the immutable `v0.1.0` Git release tag.

## Decision

1. **Deterministic Seeded Mutation Fuzzing & Contention Stress Suites in `cargo test --workspace --locked`**:
   - Implemented `crates/ferrum-model/tests/parser_fuzz.rs`, `crates/ferrum-server/tests/protocol_fuzz.rs`, and `crates/ferrum-scheduler/tests/stress_scheduler.rs` in 100% safe Rust (`#![forbid(unsafe_code)]`) with deterministic PRNG seeds (`SplitMix64`) so every Windows and Linux CI run executes `2,000+` malformed parser mutations and a 128-request multi-tenant tight-KV scheduler stress soak automatically.
   - This decision paid off immediately: `parser_fuzz.rs` discovered a real integer-overflow gap in `Qwen2Config::validate()` (`vocab_size = usize::MAX` passed validation!), which we hardened with checked dimension/byte overflow guards (`crates/ferrum-model/src/config.rs`).
2. **Script-Generated Benchmark Report & CSV (`scripts/generate_benchmark_report.py`)**:
   - Generate `benchmarks/REPORT.md` and `benchmarks/results/p11_summary_metrics.csv` programmatically from preserved raw JSON artifacts in `benchmarks/results/` and `configs/environment-manifest.json`, automatically carrying forward negative results, single-host simulation disclaimers, and `BLOCKED` hardware items.
3. **Dual-Layer Dependency & Security Audit + Split CPU/GPU CI**:
   - `scripts/dependency_audit.py --strict` verifies `crates.io-index` provenance, license allowlists (explicitly disclosing transitive `colored 3.1.1` `MPL-2.0` in `NOTICE`), duplicate crates, and `#![forbid(unsafe_code)]` across all 8 non-CUDA stable crates + `experiments/distributed`, while `.github/workflows/ci.yml` adds `rustsec/audit-check@v2.0.0` for live advisory scanning.
   - Separated `.github/workflows/gpu-optional.yml` (`workflow_dispatch`, `[self-hosted, gpu, cuda]`) from CPU CI so PRs stay green on standard GitHub-hosted runners while NVIDIA runners can run full CUDA tests + `compute-sanitizer`.
4. **Explicit Owner Approval Gate Before Tagging (`docs/RELEASE_CHECKLIST.md`)**:
   - Do **not** create or push `v0.1.0` automatically. Hold tagging at the P11 gate until the owner runs a fresh-checkout reproduction and explicitly approves publishing `v0.1.0`.

## Consequences

- Every PR automatically runs format, Clippy (`-D warnings`), `108` CPU tests (including fuzz + stress), `13` isolated P10 distributed tests, `ferrum doctor --json`, dependency/license/`forbid(unsafe_code)` audit, and RustSec advisory checks.
- Documentation (`LICENSE-MIT`, `LICENSE-APACHE`, `NOTICE`, `docs/INSTALL.md`, `docs/MODEL_SUPPORT.md`, `docs/THREAT_MODEL.md`, `docs/CASE_STUDY.md`, `docs/INTERVIEW_GUIDE.md`, `docs/RELEASE_CHECKLIST.md`, `benchmarks/REPORT.md`) forms a cohesive, auditable release package with zero invented numbers or hidden limitations.

## Alternatives Considered
- **Nightly `cargo-fuzz` / `libFuzzer` only**: Rejected as primary gate because Windows MSVC support is fragile and nightly fuzzers rarely run on every PR; deterministic Rust mutation tests run everywhere on pinned stable Rust `1.101.0`.
- **Hand-written benchmark summary Markdown**: Rejected due to transcription risk; script generation directly from raw JSONs guarantees numerical provenance.

## References
- [P11-T01](../learning/P11-T01-release-docs-threat-model-license-and-limitations.md), [P11-T02](../learning/P11-T02-benchmark-report-ci-dependency-audit-fuzzing-and-stress.md), [P11-T03](../learning/P11-T03-case-study-interview-guide-and-release-gate.md)
- [docs/THREAT_MODEL.md](../THREAT_MODEL.md), [docs/CASE_STUDY.md](../CASE_STUDY.md), [docs/RELEASE_CHECKLIST.md](../RELEASE_CHECKLIST.md)
