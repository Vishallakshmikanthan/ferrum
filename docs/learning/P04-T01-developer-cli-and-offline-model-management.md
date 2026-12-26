# P04-T01: Developer CLI (`doctor`, `model`, `run`, `serve`, `bench`) and Offline Model Management
Status: verified

## What problem does this solve?

Phase P03 proved that FERRUM runs real `Qwen/Qwen2.5-0.5B-Instruct` inference on CPU and RTX 5070 GPU with verified accuracy against HuggingFace Transformers. However, invoking P03 required a developer-only `qwen_eval` example binary. A usable local AI runtime needs one cohesive CLI binary (`ferrum`) that works offline on local weights and handles every developer workflow:

1. `ferrum doctor`: probes host CPU/RAM, toolchain versions, and the CUDA Driver API, emitting an `EnvironmentManifest` JSON snapshot (built in P00).
2. `ferrum model fetch` and `ferrum model inspect`: downloads pinned HuggingFace revisions atomically with SHA-256 verification and audits local Safetensors directories offline.
3. `ferrum run`: runs local single-prompt text generation on CPU or CUDA (`F32`/`BF16`/`F16`) with live token streaming or machine-readable `--json` output.
4. `ferrum serve`: starts the loopback-default Axum HTTP/SSE server backed by a dedicated inference worker thread.
5. `ferrum bench`: runs an async HTTP/SSE concurrency sweep measuring TTFT, TPOT, end-to-end latency percentiles (`p50`/`p95`/`p99`), throughput, and error rate into raw JSON.

This matters to AI infrastructure because operators need reproducible model provenance, zero silent hardware fallbacks (requesting `--backend cuda` in a CPU build must fail loudly), and measurable end-to-end serving baselines before optimizing kernels or batching.

## Prerequisites and glossary

Read [P00-T02](P00-T02-workspace-doctor-and-manifest.md), [P03-T01](P03-T01-safetensors-weights-tokenizer-and-qwen2-schema.md), [P03-T03](P03-T03-prefill-decode-contiguous-kv-cache-and-sampling.md), and [GLOSSARY.md](GLOSSARY.md) first.

| Term | Acronym | Plain definition |
| :--- | :--- | :--- |
| Atomic File Write | — | Streaming downloaded bytes to `<file>.part`, verifying the SHA-256 hash, and renaming `<file>.part` to `<file>` so crashes never leave corrupt partial checkpoints. |
| Concurrency Sweep | — | Running fixed request batches across increasing levels of simultaneous clients (such as `1, 2`) to measure queue wait, tail latency, and throughput saturation. |
| Cooperative Streaming Callback | — | Synchronous per-token callback (`FnMut(TokenEvent) -> StreamControl`) inside `ferrum-engine` that emits each token immediately and stops decoding when asked to cancel. |
| Latency Percentiles | `p50`/`p95`/`p99` | Nearest-rank quantiles where 50%, 95%, or 99% of requests finish within the reported latency, exposing tail latency hidden by averages. |
| Offline-First Execution | — | Running `model inspect`, `run`, and `serve` strictly from a local model directory with zero outbound network requests. |

## Worked example (small numbers)

Consider three concrete commands on local `Qwen/Qwen2.5-0.5B-Instruct`:

1. **Offline inspection**: `ferrum model inspect models/qwen2.5-0.5b-instruct`
   - Reads `config.json`, `tokenizer.json`, and the Safetensors header table (`model.safetensors`).
   - Computes KV cache cost per token: `2 (K+V) * 24 layers * 2 kv_heads * 64 head_dim * 2 B (BF16) = 12,288 B/token` (`24,576 B/token` in `FP32`).
   - Reports `290` tensors, `494,032,768` parameters, `942.32 MiB` (`988,097,824 B`), and `LICENSE file: present`.
2. **Offline streaming generation**: `ferrum run --model models/qwen2.5-0.5b-instruct --backend cuda --dtype bf16 --prompt "Explain what a CUDA warp is in one sentence." --max-tokens 48 --temperature 0.0 --stream`
   - Encodes the Qwen2.5 ChatML prompt (`40` prompt tokens), runs prefill + 35 decode steps until `EosToken(151645)`, flushes decoded UTF-8 deltas live to `stdout`, and prints `[ferrum run | cuda-bf16 | prompt=40 tok | gen=35 tok | stop=EosToken(151645) | ttft=152.9 ms | tpot=7.22 ms (138.5 tok/s)]` to `stderr`.
3. **Nearest-rank percentile math in `ferrum bench`**:
   - Suppose 4 requests finish with E2E latencies `[217.9, 221.3, 254.0, 278.2]` ms.
   - Nearest-rank index for percentile $p$: $\text{rank} = \lceil \frac{p}{100} \cdot n \rceil - 1$.
   - For $p = 50, n = 4$: $\text{rank} = \lceil 2.0 \rceil - 1 = 1$ (or upper median index `2` depending on exact sample order; in our `p04_bench_sanity.json`, `p50` of `[217.9, 221.3, 254.0, 278.2]` selects `((50/100) * 4).ceil() - 1` vs `p95`: $\lceil 3.8 \rceil - 1 = 3 \rightarrow 278.2\text{ ms}$).

## Architecture and data flow

```mermaid
flowchart TD
  CLI["ferrum-cli (crates/ferrum-cli/src/main.rs)<br/>#![forbid(unsafe_code)] | clap v4.6.10"]
  CLI --> Doc["doctor (src/doctor.rs)<br/>Host + CUDA Driver API manifest"]
  CLI --> Mod["model fetch / inspect (src/model_cmd.rs)<br/>40-hex SHA pin + sha2 + atomic .part rename<br/>or offline Safetensors audit"]
  CLI --> Run["run (src/run_cmd.rs)<br/>ferrum-model + generate_tokens_streaming<br/>CPU FP32 or CUDA F32/BF16/F16"]
  CLI --> Srv["serve (src/serve_cmd.rs)<br/>Spawns ferrum-server worker + Axum listener"]
  CLI --> Bnc["bench (src/bench_cmd.rs)<br/>Tokio Semaphore + reqwest SSE parser -> JSON"]
```

### Data-flow trace (`ferrum run --stream`)
1. `main` (`crates/ferrum-cli/src/main.rs:253`) parses CLI flags via `clap` (`Cli` at line `20`, `Commands` at line `26`) and calls `run_cmd::execute_run`.
2. `resolve_backend_and_dtype` (`crates/ferrum-cli/src/run_cmd.rs:36`) resolves `--backend auto|cpu|cuda` and `--dtype auto|f32|bf16|f16`. In a CPU build, `--backend cuda` returns `FerrumError::Unsupported` immediately without falling back to CPU.
3. `execute_run` (`crates/ferrum-cli/src/run_cmd.rs:146`) loads `Qwen2Config`, `FerrumTokenizer`, and `Qwen2Weights` from disk offline, formats the ChatML prompt (unless `--raw`), and invokes `generate_tokens_streaming` (`crates/ferrum-engine/src/generate.rs:135`).
4. On every sampled token, `generate_tokens_streaming` emits `TokenEvent` (`crates/ferrum-engine/src/generate.rs:30`). The CLI callback buffers token IDs, checks `!decoded.ends_with('\u{FFFD}')` so multi-byte UTF-8 sequences are never split mid-character, writes clean UTF-8 deltas to `stdout`, and returns `StreamControl::Continue`.
5. When `EOS` or `max_new_tokens` terminates the loop, `execute_run` flushes any remaining suffix and prints either compact JSON (`--json`) or human timings to `stderr`.

## Implementation steps and code walkthrough

All code in `ferrum-engine` and `ferrum-cli` compiles with `#![forbid(unsafe_code)]`.

### 1. Cooperative streaming hook in `ferrum-engine`
- `crates/ferrum-engine/src/sampling.rs:112`: added `StopReason::Cancelled` alongside `EosToken(u32)` and `MaxTokens`.
- `crates/ferrum-engine/src/generate.rs:21-39`: added `StreamControl::{Continue, Cancel}` and `TokenEvent { step, token_id, is_eos, elapsed_ms }`.
- `crates/ferrum-engine/src/generate.rs:122-265`: refactored `generate_tokens` into a thin wrapper calling `generate_tokens_streaming` with `|_| StreamControl::Continue`. Keeping network/HTTP types completely out of `ferrum-engine` lets both `ferrum run` and `ferrum-server` share one zero-overhead streaming primitive.

```rust
// crates/ferrum-engine/src/generate.rs:235-256
while generated.len() < params.max_new_tokens {
    let logits = engine.decode(next_token, &mut cache)?;
    next_token = sample_next_token(&logits, params, &mut rng)?;
    let is_eos = params.is_eos(next_token);
    let step = generated.len();
    generated.push(next_token);
    decode_steps += 1;

    let ctrl = on_token(TokenEvent {
        step,
        token_id: next_token,
        is_eos,
        elapsed_ms: t_start.elapsed().as_secs_f64() * 1_000.0,
    });

    if is_eos {
        stop_reason = StopReason::EosToken(next_token);
        break;
    }
    if ctrl == StreamControl::Cancel {
        stop_reason = StopReason::Cancelled;
        break; // KV cache drops cleanly via RAII on function return.
    }
}
```

### 2. Pinned model download & offline audit (`crates/ferrum-cli/src/model_cmd.rs`)
- `ModelInspectReport` (`line 29`), `inspect_local_model` (`line 95`), and `format_inspect_report` (`line 133`): inspect local `config.json`, `tokenizer.json`, Safetensors headers, weight byte size, parameter count, KV bytes per token, and `LICENSE` presence completely offline.
- `is_pinned_commit_sha` (`line 178`): enforces a 40-character hexadecimal Git commit SHA unless `--allow-unpinned` is passed explicitly.
- `fetch_pinned_model` (`line 183`): queries HuggingFace's `/api/models/{repo}/tree/{rev}`, filters an explicit filename allowlist (`config.json`, `tokenizer.json`, `tokenizer_config.json`, `generation_config.json`, `LICENSE`, `model.safetensors.index.json`, `*.safetensors`), skips already-verified files whose local SHA-256 matches `lfs.oid`, streams downloads to `<file>.part`, verifies SHA-256 via `sha2 0.11.3`, renames atomically into place, and validates `Qwen2Config::from_dir(&dest_dir)`.
- `hash_file_sha256` (`line 351`) and `bytes_to_lower_hex` (`line 368`): stream-hash files in 64 KiB chunks without loading entire weights into RAM during checksum verification.

```rust
// crates/ferrum-cli/src/model_cmd.rs:297-331 (atomic .part download + SHA-256 check)
let actual_sha = bytes_to_lower_hex(&hasher.finalize());
if let Some(exp_sha) = expected_sha && actual_sha != exp_sha {
    let _ = fs::remove_file(&part_path);
    return Err(FerrumError::InvalidInput {
        message: format!("SHA-256 checksum mismatch for {}: expected {exp_sha}, got {actual_sha}", entry.path),
    });
}
if target_path.exists() {
    let _ = fs::remove_file(&target_path);
}
fs::rename(&part_path, &target_path)?;
```

### 3. Offline local inference (`crates/ferrum-cli/src/run_cmd.rs`)
- `ResolvedBackend` (`line 18`) and `resolve_backend_and_dtype` (`line 36`): handle `auto`/`cpu`/`cuda` and `auto`/`f32`/`bf16`/`f16`. In CUDA builds, `auto` probes `ferrum_cuda::probe_cuda_devices()`, selecting `Cuda(Bf16)` if a GPU is available and `Cpu(F32)` otherwise. Requesting `--backend cuda` when CUDA is unavailable fails immediately with a typed error.
- `RunOptions` (`line 112`), `RunReport` (`line 131`), and `execute_run` (`line 146`): run offline inference, stream clean UTF-8 deltas when `--stream` is set, and emit structured JSON when `--json` is set.

### 4. Server launcher & async HTTP/SSE benchmark (`serve_cmd.rs`, `bench_cmd.rs`, `main.rs`)
- `serve_cmd::execute_serve` (`crates/ferrum-cli/src/serve_cmd.rs:35`): builds `ServerConfig` (validating loopback/auth/quota policy before loading weights), spawns `InferenceWorker::spawn_qwen2`, binds the TCP listener, and listens for `Ctrl+C` graceful shutdown.
- `bench_cmd::execute_bench` (`crates/ferrum-cli/src/bench_cmd.rs:99`): uses `tokio::sync::Semaphore` per concurrency level to maintain exact concurrency `C`, spawns `run_one_request` (`line 226`) parsing SSE chunks incrementally to measure true client-observed `TTFT`, `TPOT`, and `E2E`, computes nearest-rank percentiles (`summarize_level` at `line 373`, `percentile` at `line 421`), prints a clean summary table (`format_bench_report` at `line 194`), and writes raw JSON to `--output`.
- `main.rs` (`line 253`, `run_async` at `line 489`): starts a Tokio runtime only for async subcommands (`model fetch`, `serve`, `bench`) so synchronous offline commands (`doctor`, `model inspect`, `run`) pay zero async runtime startup overhead.

## Why this design? Alternatives and trade-offs

| Decision | Chosen approach | Alternative considered | Trade-off |
| :--- | :--- | :--- | :--- |
| Pinned model fetch | Require 40-char hex commit SHA by default + verify LFS SHA-256 via `sha2` | Download floating `main` without hash check | Prevents silent weight drift and corrupt partial downloads; developers can still override with `--allow-unpinned`. |
| TLS backend in `reqwest 0.13.5` | `native-tls` (Windows SChannel / Linux OpenSSL) | `rustls` (`aws-lc-rs` C/ASM build) | Compiles reliably on Windows MSVC and Ubuntu CI without extra assembly toolchains. |
| Streaming boundary in `ferrum-engine` | Generic `FnMut(TokenEvent) -> StreamControl` callback | Passing `tokio::sync::mpsc` into `ferrum-engine` | Keeps `ferrum-engine` 100% async-free and network-free; zero overhead for non-streaming callers. |
| Backend flag semantics | `--backend cuda` fails loudly if CUDA is disabled/missing; `--backend auto` probes GPU once | Silently falling back to CPU on `--backend cuda` | Preserves the `AGENTS.md` rule against hidden fallbacks while keeping `--backend auto` ergonomic. |

## Safety, complexity and memory costs

- **Unsafe code**: `0` `unsafe` blocks in `ferrum-cli` and `ferrum-engine` (`#![forbid(unsafe_code)]`).
- **SHA-256 streaming complexity**: $O(B)$ time where $B$ is file byte size, and $O(1)$ RAM (`64 KiB` fixed read buffer during hashing and chunked network streaming).
- **Offline `model inspect` memory**: loads Safetensors weights via `Qwen2Weights::load_from_dir` to validate every tensor name/shape/dtype strictly (`~942 MiB` for `Qwen2.5-0.5B-Instruct` native BF16).
- **`ferrum bench` concurrency overhead**: $O(C)$ live HTTP connections bounded by `Semaphore::new(C)` and $O(R)$ stored `RequestSample` records per level.

## Commands and actual test results

Environment: Windows 11 Build 26300 (`x86_64`), `rustc 1.101.0`, RTX 5070 Laptop GPU (`sm_120`, 7.93 GiB VRAM), Driver `616.56` (CUDA API `13.4`), CUDA Toolkit `13.5.79`.

```powershell
# 1. Offline CLI unit + integration tests (CPU and CUDA builds)
cargo test --workspace
cargo test --workspace --features ferrum-cli/cuda
```

Actual output summary:
- `ferrum-cli` unit tests: **5 passed, 0 failed** (`validates_pinned_40_hex_commit_sha`, `parses_concurrency_lists_and_computes_percentiles`, plus 3 `doctor` parser tests).
- `ferrum-cli` `tests/cli_integration.rs`: **2 passed, 0 failed** (`offline_model_inspect_and_run_json_work_end_to_end`, `rejects_unpinned_fetch_and_remote_serve_without_auth_and_rate_limit`).
- `ferrum-engine` unit test: `generate::tests::streaming_callback_cancels_decode_loop_immediately` — **ok**.

```powershell
# 2. Release build + live RTX 5070 offline inspect & streaming run on pinned Qwen2.5-0.5B-Instruct
cargo build --release --locked -p ferrum-cli --features cuda
.\target\release\ferrum.exe model inspect models/qwen2.5-0.5b-instruct
.\target\release\ferrum.exe run --model models/qwen2.5-0.5b-instruct --backend cuda --dtype bf16 --prompt "Explain what a CUDA warp is in one sentence." --max-tokens 48 --temperature 0.0 --stream
```

Actual output:
```text
=== FERRUM Model Inspection (Offline) ===
  Directory     : models/qwen2.5-0.5b-instruct
  Architecture  : qwen2 (24 layers, hidden=896, intermediate=4864, vocab=151936)
  Attention     : 14 Q heads, 2 KV heads (GQA group=7, head_dim=64)
  Norm / RoPE   : rms_norm_eps=1.0e-6, rope_theta=1000000, tied_lm_head=true
  EOS Token IDs : [151645, 151643] (tokenizer vocab=151665)
  Weights       : 290 tensors, 494032768 params, native dtype=bf16, 942.32 MiB (988097824 B)
  KV Cost / Tok : 12288 B (native bf16) | 24576 B (f32)
  LICENSE file  : present

A CUDA warp is a specialized processing unit within the CUDA architecture, designed to handle data in parallel across multiple threads, enabling efficient computation and memory access in parallel computing environments.
[ferrum run | cuda-bf16 | prompt=40 tok | gen=35 tok | stop=EosToken(151645) | ttft=152.9 ms | tpot=7.22 ms (138.5 tok/s)]
```

## Failures and debugging notes

1. **`sha2 0.11.3` (`digest 0.11`) `LowerHex` and `std::io::Write` incompatibility**:
   - *Symptom*: `format!("{:x}", hasher.finalize())` and `std::io::copy(&mut file, &mut hasher)` failed to compile with `sha2 0.11.3` because `hybrid_array::Array<u8, U32>` does not implement `LowerHex` and `Sha256` does not implement `std::io::Write` under default features.
   - *Fix*: Replaced both with an explicit 64 KiB `file.read(&mut buf)` loop calling `hasher.update(&buf[..n])` (`crates/ferrum-cli/src/model_cmd.rs:351`) and a zero-dependency `bytes_to_lower_hex` helper (`line 368`).
2. **Unused `tracing` dependency in `ferrum-cli`**:
   - *Symptom*: `ferrum-cli` only initialized `tracing-subscriber` and did not call `tracing::*` macros directly, causing a clean audit removal.
   - *Fix*: Removed `tracing` from `crates/ferrum-cli/Cargo.toml` while keeping `tracing-subscriber` for server log initialization.

## Interview questions and answers

1. Why does `ferrum model fetch` write downloaded bytes to `<file>.part` and rename only after SHA-256 verification instead of writing directly to `model.safetensors`?
2. Why does `generate_tokens_streaming` accept a generic synchronous closure (`FnMut(TokenEvent) -> StreamControl`) instead of a Tokio `mpsc::Sender`?
3. Why must incremental streaming detokenizers check for `\u{FFFD}` (UTF-8 replacement character) before emitting a token slice?
4. What is the difference between `--backend auto` and `--backend cuda` in `ferrum run`, and why does that distinction matter in production benchmarks?
5. Why does `ferrum bench` report `p50`, `p95`, and `p99` latency instead of only mean latency?

### Answers

1. If a network drop or Ctrl+C interrupts a direct write, `model.safetensors` stays half-written on disk and looks present to later runs. Writing to `.part`, verifying the SHA-256 digest against HuggingFace LFS metadata, and renaming atomically ensures either the complete verified file exists or nothing corrupt replaces it.
2. Keeping `ferrum-engine` free of Tokio and HTTP dependencies keeps the core runtime synchronous, testable without an async executor, reusable by both CLI stdout streaming and HTTP SSE streaming, and free of async overhead inside the tight decode loop.
3. Byte-level BPE tokenizers (like Qwen2.5) can split a single 3- or 4-byte UTF-8 character (such as an emoji or non-ASCII letter) across two consecutive token IDs. Decoding only the first token produces `\u{FFFD}`; waiting until the trailing bytes arrive ensures clients always receive valid UTF-8 strings.
4. `--backend auto` probes for a CUDA GPU and selects CPU cleanly if none is available, logging the resolved backend. `--backend cuda` expresses an explicit contract and fails loudly if CUDA is disabled or missing, preventing silent CPU fallbacks that would invalidate GPU latency measurements.
5. Mean latency hides queue buildup and garbage-collection/driver spikes. Under concurrency (such as `concurrency=2` on a serial worker), tail percentiles (`p95`/`p99`) expose queueing delay immediately.

## Hands-on exercise

1. Run `cargo build --release --locked -p ferrum-cli --features cuda`.
2. Run `.\target\release\ferrum.exe model inspect models/qwen2.5-0.5b-instruct --json` and verify by hand that `kv_bytes_per_token_native == 2 * num_hidden_layers * num_key_value_heads * head_dim * 2`.
3. Run `.\target\release\ferrum.exe run --model models/qwen2.5-0.5b-instruct --backend cuda --dtype bf16 --prompt "List three systems properties of Rust." --max-tokens 40 --temperature 0.0 --json` and inspect `ttft_ms`, `tpot_ms`, and `decode_tokens_per_sec`.

## Sources and next step
- Clap derive documentation: https://docs.rs/clap/latest/clap/
- Rust `sha2` crate documentation: https://docs.rs/sha2/latest/sha2/
- Next step: [P04-T02](P04-T02-axum-http-sse-openai-subset-api.md).
