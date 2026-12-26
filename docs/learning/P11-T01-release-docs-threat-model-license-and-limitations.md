# P11-T01: Reproducible Installation, CLI Help, API & Model Matrices, Threat Model, License/NOTICE, and Known Limitations
Status: verified

## What problem does this solve?

Phases P00–P10 built a working Rust + CUDA C++ LLM inference runtime, continuous-batching OpenAI-subset server, PagedAttention + prefix cache, CUDA Graph optimizations, weight-only quantization, speculative decoding, experimental CUDA Rust evaluation, and distributed inference research.

However, a systems project is **not releasable** when installation details, supported models, threat boundaries, legal notices, and known failure modes live scattered across 35 lesson files:
- A reviewer or fresh user cloning the repository needs a **single reproducible installation guide** with exact pinned toolchains (`rustc 1.101.0`, `--locked`, offline model commands) and complete CLI help.
- Security reviewers need an explicit **threat model** documenting attack surfaces (untrusted weights, HTTP parsing, multi-tenant prefix caching, remote binding, GPU memory bounds) and explicit non-goals.
- Open-source compliance requires standard **`LICENSE-MIT`**, **`LICENSE-APACHE`**, and **`NOTICE`** files attributing dual-licensed code, pinned open weights (`Qwen2.5-0.5B-Instruct` Apache-2.0), third-party Rust crates, and NVIDIA tooling.
- Engineering credibility requires an honest **model support table** and **known limitations ledger** that never hides `BLOCKED` features or negative benchmark results.

**Why this matters to AI infrastructure**: In production and recruitment reviews alike, clarity of operational contracts—what is supported, how it fails closed, how it is licensed, and how anyone reproduces it from a fresh checkout—separates serious systems engineering from unverified prototype demos.

## Prerequisites and glossary

Read [docs/API.md](../API.md), [docs/STATUS.md](../STATUS.md), [ARCHITECTURE.md](ARCHITECTURE.md), and [GLOSSARY.md](GLOSSARY.md) first.

| Term | Acronym | Plain definition |
| :--- | :--- | :--- |
| Threat Model | — | Structured analysis of assets, trust boundaries, adversary capabilities, concrete mitigations, and residual risks (using STRIDE categories). |
| Fail-Closed Security | — | Defaulting to denial whenever an invariant is missing or violated (e.g., refusing non-loopback binds without auth + rate limit, rejecting unknown JSON fields, refusing unpinned model downloads). |
| Reproducible Installation | — | Documented build procedure using pinned toolchains (`rust-toolchain.toml`), committed lockfiles (`Cargo.lock`, `--locked`), and SHA-256 verified weights so a fresh checkout builds identically. |
| Software Bill of Materials / NOTICE | SBOM / NOTICE | Legal attribution document listing the project's license (`MIT OR Apache-2.0`), third-party dependency license families, and pinned model licenses. |
| Known Limitations Ledger | — | Explicit, transparent inventory of unsupported models, hardware/OS blockers, open bugs, and negative benchmark results. |

## Worked example (small numbers)

Trace how FERRUM's fail-closed release boundaries protect a fresh user starting `ferrum serve`:
1. User runs `ferrum serve --model ./models/qwen2.5-0.5b-instruct --host 0.0.0.0 --port 8080` (forgetting `--api-key` and `--rate-limit-rpm`).
2. `ServerConfig::validate()` checks `ip.is_loopback()` -> `false` -> requires **both** `api_key.is_some()` AND `rate_limit_rpm.is_some()` -> immediately refuses startup with typed `FerrumError::InvalidInput` before binding a single socket.
3. User runs on loopback (`127.0.0.1:8080`) and a client sends `{"model": "ferrum-local", "messages": [...], "tools": []}`.
4. `ChatCompletionRequest` (`#[serde(deny_unknown_fields)]`) + `validate()` rejects unsupported `tools` explicitly with HTTP `400 Bad Request` instead of silently ignoring it.
5. Tenant `alice` sends a request with `X-Ferrum-Tenant: alice`; Tenant `bob` sends identical text with `X-Ferrum-Tenant: bob`. `PrefixNamespace` includes `tenant_id` plus exact collision verification, yielding `0` cross-tenant KV reuse.

## Architecture and data flow

```mermaid
flowchart TD
  subgraph TrustBoundaries["FERRUM Security & Release Trust Boundaries"]
    HF["External Model Hub<br/>(Untrusted until pinned 40-char SHA + SHA-256 .part)"]
    HTTP["HTTP/SSE Clients<br/>(Untrusted JSON + Headers)"]
    Loopback["Loopback 127.0.0.1 Default<br/>(Remote requires Bearer Auth + Token-Bucket RL)"]
    SafeRust["Safe Rust Control Plane (#![forbid(unsafe_code)])<br/>ferrum-core / tensor / model / kv / engine / scheduler / server / cli"]
    FFI["Checked FFI Gate (ferrum-cuda)<br/>Bounds + Dtype + Overflow + Pool Cap + Completion Events"]
    GPU["CUDA C++ sm_120 CUBIN + cuBLAS/cuBLASLt<br/>(compute-sanitizer memcheck & racecheck verified)"]
  end

  HF -->|"Safetensors only (zero pickle)"| SafeRust
  HTTP --> Loopback
  Loopback -->|"deny_unknown_fields + X-Ferrum-Tenant"| SafeRust
  SafeRust --> FFI
  FFI --> GPU
```

## Implementation steps and code walkthrough

1. **Dual Licensing & Third-Party Attribution**:
   - Created [LICENSE-MIT](../../LICENSE-MIT) and [LICENSE-APACHE](../../LICENSE-APACHE) matching root [Cargo.toml](../../Cargo.toml#L15-L21) (`license = "MIT OR Apache-2.0"`).
   - Created [NOTICE](../../NOTICE) backed by a live `cargo metadata --locked` audit of all `270` resolved external `crates.io` crates (`268` permissive MIT/Apache-2.0/BSD/Zlib/Unicode-3.0/BSL-1.0, `1` disjunctive `r-efi 7.2.0` under MIT/Apache-2.0, `1` unmodified weak-copyleft `colored 3.1.1` `MPL-2.0` transitive via `tokenizers`, `0` GPL/AGPL crates), plus `Qwen/Qwen2.5-0.5B-Instruct` Apache-2.0 attribution and NVIDIA runtime/header attribution.
2. **Reproducible Installation & Verified CLI Reference** ([docs/INSTALL.md](../INSTALL.md)):
   - Documents exact prerequisites (Windows 11 + Linux, pinned `rustc 1.101.0`, optional CUDA Toolkit `nvcc`), exact CPU-only & CUDA build commands using `--locked`, pinned `ferrum model fetch` SHA + verified SHA-256, and a verified CLI flag table checked directly against live `ferrum --help` and `ferrum <subcommand> --help` (`doctor`, `model`, `run`, `serve`, `bench` in [crates/ferrum-cli/src/main.rs](../../crates/ferrum-cli/src/main.rs#L17-L295)).
3. **Model Support Table & Known Limitations Ledger** ([docs/MODEL_SUPPORT.md](../MODEL_SUPPORT.md)):
   - Separates verified (`Qwen/Qwen2.5-0.5B-Instruct` + synthetic Qwen2 fixtures), schema-supported-but-unverified (`1.5B` Qwen2.5), and explicitly rejected architectures (Llama/Mistral/GGUF/pickle).
   - Documents every open issue (`cublasLtCreate` parallel-init `CUBLASLT_TEST_LOCK`), every blocked tool (`ncu`, Docker GPU, `triton`, `cute-rs` Windows, P10-T03 multi-GPU/NIXL/NCCL), and every honest negative benchmark (`W4A16` at `B = 8`, `W4A16` draft, `cutile-rs` RMSNorm).
4. **STRIDE Threat Model** ([docs/THREAT_MODEL.md](../THREAT_MODEL.md)):
   - Maps 7 concrete attack vectors (untrusted weights, unauthorized remote bind, cross-tenant KV reuse / hash collision, prompt logging, parser/disconnect DoS, GPU FFI corruption, cross-worker KV tampering) to exact code-level mitigations and verification tests, plus explicit residual risks (no built-in TLS termination, single static API key, hardware microarchitectural side channels).
5. **API Compatibility Matrix** ([docs/API.md](../API.md)):
   - Cross-checked against [crates/ferrum-server/src/protocol.rs](../../crates/ferrum-server/src/protocol.rs#L99-L360) and [crates/ferrum-server/src/router.rs](../../crates/ferrum-server/src/router.rs#L180-L360); all endpoints, flags, `X-Ferrum-Tenant`, Prometheus metrics, and rejected OpenAI fields match 100%.

## Why this design? Alternatives and trade-offs

- **Dedicated focused release docs (`INSTALL.md`, `MODEL_SUPPORT.md`, `THREAT_MODEL.md`, `API.md`, `NOTICE`) vs one monolithic README**: Keeps `README.md` fast to read while giving security reviewers, systems engineers, and fresh users dedicated, linkable, version-controlled references.
- **Explicitly calling out `colored 3.1.1` (`MPL-2.0`) in `NOTICE`**: Even though `MPL-2.0` is file-level weak copyleft and does not affect unmodified Rust crate usage, disclosing every non-MIT/Apache transitive license demonstrates real supply-chain hygiene.

## Safety, complexity and memory costs

- Pure documentation, license, and metadata verification — zero runtime overhead or code complexity added to the inference path.

## Commands and actual test results

1. **Verified CLI Help Output**:
   ```powershell
   cargo run --locked -q -p ferrum-cli -- --help
   foreach ($sub in @('doctor','model','run','serve','bench')) { cargo run --locked -q -p ferrum-cli -- $sub --help }
   ```
   Actual result: Exit code `0`; all 5 subcommands (`doctor`, `model`, `run`, `serve`, `bench`) and defaults (`127.0.0.1:8080`, `block_size=16`, `max_active=8`, `max_batch_tokens=256`, `prefill_chunk_size=64`, `max_queue=16`, `timeout_secs=60`) match [docs/INSTALL.md](../INSTALL.md) and [docs/API.md](../API.md).
2. **Verified Dependency License & Provenance Audit (`cargo metadata --locked`)**:
   - `9` workspace crates, `270` external crates (`100%` from `registry+https://github.com/rust-lang/crates.io-index`, `0` unpinned git/local external deps, `0` `UNSPECIFIED` licenses, `0` GPL/AGPL crates, `1` `MPL-2.0` unmodified transitive crate `colored 3.1.1`).

## Failures and debugging notes

- No failures during P11-T01 verification. Caught and documented the `colored 3.1.1` (`MPL-2.0`) transitive crate in `NOTICE` rather than assuming "all crates are MIT/Apache-2.0".

## Interview questions and answers

### Questions
1. Why does FERRUM refuse `ferrum serve --host 0.0.0.0` unless **both** `--api-key` and `--rate-limit-rpm` are provided?
2. Why does `NOTICE` list `colored 3.1.1` (`MPL-2.0`) separately from MIT/Apache-2.0 dependencies?
3. What threat does `PrefixNamespace` + exact hash-collision verification mitigate that a plain token-hash map does not?
4. Why does FERRUM refuse PyTorch `.bin`/`.pt` checkpoints even though many HuggingFace repos still ship them?
5. What are two concrete residual security risks even after FERRUM's fail-closed server guards are enabled?

### Answers
1. Authentication alone without rate limiting still allows a single authenticated caller (or brute-force/burst client) to exhaust bounded GPU VRAM and queues; rate limiting alone without auth lets any unauthenticated LAN/WAN client consume GPU compute. Requiring both enforces defense-in-depth on non-loopback binds.
2. `MPL-2.0` is a weak file-level copyleft license (unlike permissive MIT/Apache-2.0). Disclosing it explicitly in `NOTICE` and ensuring the crate is unmodified satisfies open-source compliance audits transparently.
3. A plain 64-bit token-hash map allows both **cross-tenant KV reuse** (Tenant B triggering a fast TTFT hit on Tenant A's secret system prompt) and **silent 64-bit hash-collision aliasing** (wrong KV vectors corrupting generation). Scoping by `(model_revision, adapter_id, dtype, tokenizer_config_hash, tenant_id)` and checking exact byte/token equality closes both holes.
4. PyTorch `.bin`/`.pt` files use Python's `pickle` format, which can execute arbitrary code during deserialization. Safetensors stores only a bounded JSON header and raw tensor bytes, eliminating deserialization RCE.
5. (1) No built-in TLS termination (cleartext HTTP if exposed beyond loopback without a TLS reverse proxy); (2) single static Bearer API key without per-tenant auth binding (an upstream gateway must enforce and overwrite `X-Ferrum-Tenant`).

## Hands-on exercise

1. Run `cargo run --locked -p ferrum-cli -- serve --model models/qwen2.5-0.5b-instruct --host 0.0.0.0 --port 8080` and confirm it fails closed before binding.
2. Inspect [docs/THREAT_MODEL.md](../THREAT_MODEL.md) and write one additional threat row for a reverse-proxy deployment where a client spoofs `X-Ferrum-Tenant` unless the proxy strips and sets the header.

## Sources and next step

- `IMPLEMENTATION.md` Section 5 (P11-T01) and Section 6
- Next step: [P11-T02](P11-T02-benchmark-report-ci-dependency-audit-fuzzing-and-stress.md) — Benchmark report (Markdown + CSV), reproducible dependency audit, parser fuzzing, scheduler stress testing, CI CPU + optional GPU workflows, and live demo script.
