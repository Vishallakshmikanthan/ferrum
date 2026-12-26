# FERRUM `v0.1.0` Release Checklist & Owner Approval Gate

> **MANDATORY GATE (`IMPLEMENTATION.md` Section 5, P11-T03)**:
> **Do NOT create or push a git release tag (`v0.1.0`) until the repository owner personally completes fresh-checkout reproduction and explicitly approves publishing the tag.**

## 1. Automated Pre-Release Verification Status

| Gate Check | Status | Evidence |
| :--- | :---: | :--- |
| Reproducible installation & verified CLI help (`docs/INSTALL.md`) | **PASS** | Verified against live `ferrum --help` & all 5 subcommands |
| Documented OpenAI-subset API (`docs/API.md`), model support & limitations (`docs/MODEL_SUPPORT.md`) | **PASS** | Matches `ferrum-server/src/protocol.rs` & `ferrum-model` |
| STRIDE Threat Model (`docs/THREAT_MODEL.md`) & Dual License (`LICENSE-MIT`, `LICENSE-APACHE`, `NOTICE`) | **PASS** | `270` crates audited via `cargo metadata --locked` |
| Script-generated benchmark report (`benchmarks/REPORT.md`) & raw CSV (`p11_summary_metrics.csv`) | **PASS** | Generated strictly from `benchmarks/results/*.json` (zero fake numbers) |
| Parser mutation fuzz tests (`parser_fuzz.rs`, `protocol_fuzz.rs`) & 128-req scheduler stress test (`stress_scheduler.rs`) | **PASS** | Included in `cargo test --workspace --locked` & CPU CI |
| Dependency, license, provenance & `#![forbid(unsafe_code)]` audit (`scripts/dependency_audit.py --strict`) | **PASS** | `0` violations; `p11_dependency_audit.json` saved (RustSec runs in GitHub CI) |
| CI CPU workflow (`.github/workflows/ci.yml`) & optional GPU workflow (`.github/workflows/gpu-optional.yml`) | **PASS** | Covers fmt, clippy, fuzz, stress, P10 distributed, dependency audit, RustSec, and opt-in CUDA + sanitizer |
| End-to-end live demo script (`scripts/demo.ps1`) verified on RTX 5070 | **PASS** | Verified live against local `Qwen2.5-0.5B-Instruct` with `0` KV leaks |
| Case Study (`docs/CASE_STUDY.md`) & Interview Guide + Owner-Led Demo (`docs/INTERVIEW_GUIDE.md`) | **PASS** | Includes bottlenecks, 3 negative results, measured improvements & trade-offs |
| **Owner fresh-checkout reproduction & explicit tag approval** | **PENDING OWNER** | Tag `v0.1.0` intentionally **NOT** created yet |

## 2. Owner Fresh-Checkout Reproduction Steps

Run these steps in a brand-new temporary folder (without the coding agent) to satisfy the P11 gate:

```powershell
# 1. Fresh clone into a clean directory
git clone https://github.com/Vishallakshmikanthan/ferrum.git ferrum-fresh-check
cd ferrum-fresh-check

# 2. Verify CPU-only build, format, lint, fuzz, stress, doctor & dependency audit
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --locked
cargo run --locked -p ferrum-cli -- doctor --json
py -3.13 scripts/dependency_audit.py --strict

# 3. Verify isolated P10 distributed workspace
Push-Location experiments\distributed
cargo test --locked
Pop-Location

# 4. (On NVIDIA GPU host) Verify CUDA build, tests, and live demo
cargo test --workspace --features ferrum-cli/cuda --locked
# Point -ModelDir at your local pinned Qwen2.5-0.5B-Instruct directory (or fetch via docs/INSTALL.md):
powershell -ExecutionPolicy Bypass -File scripts\demo.ps1 -ModelDir ..\ferrum\models\qwen2.5-0.5b-instruct
```

## 3. Draft `v0.1.0` Release Notes (Publish ONLY After Owner Approval)

### Highlights (`FERRUM v0.1.0` — Research-Grade Local LLM Inference Runtime)
- **Zero-`unsafe` Rust control plane** across 8 of 9 stable crates + custom **`sm_120` CUDA C++ CUBIN kernels** and dynamic `cuBLAS`/`cuBLASLt` (zero PyTorch in the runtime path).
- **Verified real-model inference** on pinned `Qwen/Qwen2.5-0.5B-Instruct` (`rev 7ae55760...`, Apache-2.0): CPU FP32 (`3.86e-5` max GPU FP32 logit diff vs HuggingFace Transformers), CUDA `F32`/`F16`/`BF16`, PagedAttention with tenant-scoped Automatic Prefix Caching (`X-Ferrum-Tenant`), continuous batching + chunked prefill, vertical kernel fusion, warp-cooperative Split-K FlashDecoding (`9.57x` at `B=1, T=2048`), and fixed-bucket `[1, 2, 4, 8]` decode CUDA Graphs (`191.1 tok/s` `B=1`, `1,024.3 tok/s` `B=8`, `895.2 out/s` live HTTP/SSE at `C=8`, `0` KV leaks, `0` `compute-sanitizer` findings).
- **Research extensions**: Weight-only `W8A16`/`W4A16` quantization (`423.3 tok/s` `B=1`), lossless adaptive speculative decoding (`1.18x` with `W8A16` draft), isolated P09 native CUDA Rust evaluation (`cutile-rs`, `cuda-oxide v0.5.0`, Lean 4 `#[verify]`), and isolated P10 disaggregated loopback TCP KV transfer, cache-aware routing, and labeled multi-worker simulation.
- **Hardening & transparency**: Fail-closed loopback-default HTTP/SSE server, STRIDE threat model, deterministic Safetensors/JSON parser fuzzing, 128-request multi-tenant scheduler stress test, dependency/license audit, honest negative results, and explicit `BLOCKED` hardware gates.

### Manual Tag Command (Run Only When Ready)
```powershell
git tag -a v0.1.0 -m "FERRUM v0.1.0 — verified research-grade local LLM inference runtime (P00–P11)"
git push origin v0.1.0
```
