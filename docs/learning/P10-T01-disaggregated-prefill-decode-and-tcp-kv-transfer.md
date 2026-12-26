# P10-T01: Disaggregated Prefill/Decode Worker Interfaces and Versioned Loopback TCP KV Transfer
Status: verified

## What problem does this solve?

In Phases P05–P07, FERRUM executed **prefill** (compute-bound prompt processing) and **decode** (memory-bandwidth-bound autoregressive token generation) on the same worker and GPU. Even with P06 chunked prefill, running both phases inside one worker creates **prefill–decode interference**:
- A burst of long prompts consumes compute and KV allocation bandwidth, raising Time Per Output Token (TPOT) for active decode streams.
- Scaling decode throughput forces you to scale prefill capacity in lockstep, even when prompt lengths and output lengths shift independently.

Modern serving architectures (such as Splitwise, DistServe, and NVIDIA Dynamo) solve this with **disaggregated serving**:
1. **Prefill workers** process prompts, build the KV cache, emit the first token, and transfer the populated KV blocks to a decode worker.
2. **Decode workers** receive the KV cache, map it into their own physical paged KV pool, and run steady-state decode without prompt bursts interrupting TPOT.

Disaggregating prefill and decode introduces a hard systems boundary: **cross-worker KV transfer**. If two workers disagree on protocol version, model revision, adapter, tokenizer hash, dtype, or KV geometry—or if a packet corrupts a single byte, or a client disconnects mid-transfer—the decode worker could silently generate garbage or leak KV blocks forever.

**Why this matters to AI infrastructure**: Every disaggregated inference system (whether over TCP, NVLink, or GPUDirect RDMA/NIXL) needs a strict control-plane contract first: versioned metadata, exact model identity checks, end-to-end payload integrity checksums, cooperative cancellation, and leak-free physical block remapping. Building and verifying this contract over loopback TCP with CPU fixtures proves the control plane before introducing multi-GPU transport hardware.

## Prerequisites and glossary

Read [P05-T01](P05-T01-kv-memory-math-and-fragmentation.md), [P05-T02](P05-T02-block-allocator-tables-cow-and-event-reclaim.md), [P05-T04](P05-T04-tenant-prefix-cache-lru-eviction-and-metrics.md), and [GLOSSARY.md](GLOSSARY.md) first.

| Term | Acronym | Plain definition |
| :--- | :--- | :--- |
| Disaggregated Serving | P/D Split | Running prompt prefill and autoregressive decode on separate worker pools connected by a KV transfer channel so prompt bursts do not stall decode TPOT. |
| Prefill Worker | P-Worker | Worker dedicated to prompt prefill, initial KV construction, first-token emission, and KV cache handoff (`trait PrefillWorker`). |
| Decode Worker | D-Worker | Worker dedicated to receiving transferred KV state, mapping it into local physical paged blocks, and running token-by-token decode (`trait DecodeWorker`). |
| Versioned KV Transfer Metadata | — | Explicit JSON envelope (`KvTransferMetadata`) carrying `protocol_version`, `transfer_id`, `request_id`, `idempotency_key`, `tenant_id`, `ModelIdentity`, `num_tokens`, `first_token`, `rng_seed`, `rng_steps_consumed`, `payload_bytes`, and `payload_sha256`. |
| Model Identity | — | Strict compatibility tuple `(model_id, model_revision, adapter_id, tokenizer_config_hash, dtype, KvCacheGeometry)` verified before importing KV bytes. |
| Physical Block Remapping | — | Copying logical token KV tensors from the prefill worker's physical block IDs into fresh physical block IDs owned by the decode worker's `PagedKvManager`. |
| Loopback TCP Transport | — | Host-local `127.0.0.1` TCP socket transport used to validate framing, checksums, failure modes, and cancellation on a single machine without faking RDMA claims. |
| Cooperative Cancellation Flag | — | Shared `Arc<AtomicBool>` (`CancellationFlag`) checked between streaming transfer chunks and decode steps so aborted transfers stop quickly and release every allocated block. |

## Worked example (small numbers)

Take FERRUM's tiny synthetic Qwen2 fixture (`tiny_test_qwen2_config()`):
- Layers `L = 2`, KV heads `H_kv = 2`, head dim `D = 4`, `DType::F32` (`4` bytes), `block_size = 4`.
- Prompt length `P = 10` tokens (spans 2 full blocks of `4` tokens + 1 partial tail block of `2` tokens).
- Exact KV payload bytes across all layers (`K + V`):
  $$2 \times L \times H_{\text{kv}} \times P \times D \times 4 = 2 \times 2 \times 2 \times 10 \times 4 \times 4 = 1{,}280 \text{ bytes}.$$
- On **`CpuPrefillWorker`**:
  1. `PagedKvManager` allocates physical blocks `[0, 1, 2]`.
  2. `CpuQwen2Engine::forward_paged` writes `K` and `V` for positions `0..10` and outputs logits; `sample_next_token` picks `first_token` (step `0`) and records `rng_steps_consumed` (`0` for greedy, `1` for stochastic).
  3. `extract_paged_kv_f32` gathers logical positions `0..10` into a contiguous canonical little-endian byte buffer of `1,280` bytes (`layer 0 K`, `layer 0 V`, `layer 1 K`, `layer 1 V`, each `[H_kv, P, D]`), computes `SHA-256`, and sends the 2-step handshake over loopback TCP `127.0.0.1:<port>`.
  4. Prefill worker immediately releases its sequence block references (`allocated_blocks == 0`), keeping the 2 sealed full prefix blocks (`0..8`) in its tenant-scoped LRU prefix cache (`cached_evictable_blocks == 2`).
- On **`TcpDecodeServer` / `CpuDecodeWorker`**:
  1. Reads `[FKVT][version=1][header_len][KvTransferMetadata JSON]`, validates protocol version, `ModelIdentity`, capacity, and idempotency BEFORE any payload bytes cross the wire, and replies `TransferAck::Ready`.
  2. Streams `CHUNK_TAG_DATA` frames while updating incremental `Sha256` and checking cancellation.
  3. Verifies exact length (`1,280` B) and final `SHA-256 == metadata.payload_sha256`.
  4. Allocates fresh physical blocks (`[5, 6, 7]` in our parity test because 5 blocks were pinned to force distinct IDs!), scatters `K` and `V` via `CpuPagedKvPool::write_layer`, and replies `TransferAck::Accepted`.
  5. Runs `forward_paged(&[next_token], cur_pos, ...)` onward for steps `1..max_new_tokens`, advancing `DeterministicRng` by `rng_steps_consumed` so even seeded stochastic sampling matches monolithic execution!
- Result: Disaggregated tokens and stop reason match monolithic `CpuQwen2Engine::generate_tokens` bit-for-bit for BOTH greedy and seeded stochastic decoding, with `0` leaked KV blocks on both workers.

## Architecture and data flow

```mermaid
sequenceDiagram
  autonumber
  participant C as Caller / Client
  participant P as CpuPrefillWorker
  participant S as TcpDecodeServer (127.0.0.1)
  participant D as CpuDecodeWorker

  C->>P: run_prefill(PrefillRequest, CancelFlag)
  Note over P: PagedKvManager prefix match + CpuQwen2Engine::forward_paged<br/>extract_paged_kv_f32 + SHA-256 -> release prefill refs (0 active leaks)
  P-->>C: PrefillArtifact (KvTransferMetadata + canonical KV bytes)

  C->>S: Step 1: [FKVT | v1 | len | KvTransferMetadata JSON]
  S->>D: validate_incoming_header(metadata)
  alt Version / ModelIdentity / Capacity invalid
    D-->>S: Err(Rejected)
    S-->>C: [FAKV | TransferAck::Rejected] (0 payload bytes sent, 0 blocks leaked)
  else Idempotent duplicate
    D-->>S: Ok(DuplicateCached)
    S-->>C: [FAKV | TransferAck::DuplicateCached] (0 payload bytes sent)
  else Valid & capacity available
    S-->>C: [FAKV | TransferAck::Ready]
    loop Each chunk_bytes slice (checks CancelFlag)
      C->>S: [CHUNK_TAG_DATA | chunk_len | bytes] (or CHUNK_TAG_CANCEL)
    end
    C->>S: [CHUNK_TAG_EOF | 0]
    Note over S: Check exact byte count & SHA-256 == payload_sha256
    S->>D: import_kv_session(metadata, payload) -> fresh physical blocks
    D-->>S: TransferAck::Accepted { session_id, decode_block_ids }
    S-->>C: [FAKV | TransferAck::Accepted]
  end

  C->>D: run_decode(session_id, SamplingParams, CancelFlag)
  Note over D: Replay rng_steps_consumed -> forward_paged decode loop -> release all blocks
  D-->>C: DecodeOutput (bit-for-bit parity, allocated_blocks == 0)
```

## Implementation steps and code walkthrough

All P10 research code lives in a strictly isolated `#![forbid(unsafe_code)]` workspace under `experiments/distributed/` (`exclude = ["experiments"]` in root [Cargo.toml](../../Cargo.toml#L1-L4)), pinned to Rust `1.101.0` ([rust-toolchain.toml](../../experiments/distributed/rust-toolchain.toml#L1-L4)) with committed [Cargo.lock](../../experiments/distributed/Cargo.lock), reusing FERRUM's real `ferrum-core`, `ferrum-kv`, `ferrum-model`, and `ferrum-engine` crates without touching the stable runtime.

1. **Versioned wire protocol & model identity** ([protocol.rs](../../experiments/distributed/src/protocol.rs)):
   - `DistributedError` ([protocol.rs#L44-L157](../../experiments/distributed/src/protocol.rs#L44-L157)) provides typed errors and `is_retryable()` separating transient transport/capacity/checksum faults from non-retryable `UnsupportedVersion`, `ModelIdentityMismatch`, `Cancelled`, and `IdempotencyConflict` errors.
   - `CancellationFlag` ([protocol.rs#L164-L197](../../experiments/distributed/src/protocol.rs#L164-L197)) wraps `Arc<AtomicBool>` (`SeqCst`) for cooperative abort across prefill, TCP streaming chunks, and decode loops.
   - `ModelIdentity` ([protocol.rs#L202-L341](../../experiments/distributed/src/protocol.rs#L202-L341)) validates all identity axes (`model_id`, `model_revision`, `adapter_id`, `tokenizer_config_hash`, `dtype`, `num_layers`, `num_kv_heads`, `head_dim`) via `verify_compatible` while allowing prefill and decode workers to choose independent physical block IDs (and block sizes).
   - `KvTransferMetadata` ([protocol.rs#L344-L473](../../experiments/distributed/src/protocol.rs#L344-L473)) enforces `protocol_version == 1`, non-empty IDs, exact `prompt_tokens.len() == num_tokens`, checked `geometry.bytes_for_tokens(num_tokens) == payload_bytes <= MAX_PAYLOAD_BYTES` (`512 MiB`), and 64-char lowercase hex `payload_sha256`.
   - Bounded async framing (`write_header_frame` / `read_header_frame`, `write_ack_frame` / `read_ack_frame`, `write_chunk_frame` / `read_chunk_frame`, [protocol.rs#L537-L780](../../experiments/distributed/src/protocol.rs#L537-L780)) enforces `FKVT`/`FAKV` magic, `MAX_HEADER_BYTES = 64 KiB`, `MAX_CHUNK_BYTES = 4 MiB`, and explicit `CHUNK_TAG_DATA` / `CHUNK_TAG_EOF` / `CHUNK_TAG_CANCEL` tags.

2. **Canonical paged KV codec** ([kv_codec.rs](../../experiments/distributed/src/kv_codec.rs)):
   - `extract_paged_kv_f32` ([kv_codec.rs#L49-L125](../../experiments/distributed/src/kv_codec.rs#L49-L125)) pre-resolves logical positions `0..num_tokens` through `BlockTable::slot_for_position`, packs every layer's `K` and `V` tensors (`[H_kv, num_tokens, head_dim]`) in little-endian FP32 with zero block-tail waste, and computes `sha256_hex`.
   - `import_paged_kv_f32` ([kv_codec.rs#L130-L184](../../experiments/distributed/src/kv_codec.rs#L130-L184)) checks exact payload byte count, decodes little-endian FP32 chunks via `src.as_chunks::<4>()`, and scatters them into the decode worker's `CpuPagedKvPool::write_layer` using the decode worker's newly allocated `BlockTable`.

3. **Separate `PrefillWorker` & `DecodeWorker` interfaces and loopback TCP server/client** ([worker.rs](../../experiments/distributed/src/worker.rs)):
   - `PrefillWorker` ([worker.rs#L145-L162](../../experiments/distributed/src/worker.rs#L145-L162)) and `DecodeWorker` ([worker.rs#L165-L195](../../experiments/distributed/src/worker.rs#L165-L195)) define explicit, narrow boundaries with no fallback to monolithic execution.
   - `CpuPrefillWorker` ([worker.rs#L199-L355](../../experiments/distributed/src/worker.rs#L199-L355)) runs `PagedKvManager` tenant-scoped prefix matching, executes `CpuQwen2Engine::forward_paged`, extracts KV, and guarantees `release_sequence` + `assert_invariants()` on every exit path.
   - `CpuDecodeWorker` ([worker.rs#L383-L760](../../experiments/distributed/src/worker.rs#L383-L760)) validates headers before streaming (`validate_incoming_header`), verifies SHA-256 and imports into fresh physical blocks (`import_kv_session`), tracks per-tenant idempotency keys, replays `rng_steps_consumed` in `run_decode`, and guarantees leak-free block release on finish, cancel, or error.
   - `TcpDecodeServer` ([worker.rs#L786-L865](../../experiments/distributed/src/worker.rs#L786-L865)) refuses non-loopback binds (`0.0.0.0` etc.) unless `allow_non_loopback = true`, handles the 2-step versioned protocol inside `handle_kv_stream` ([worker.rs#L878-L1025](../../experiments/distributed/src/worker.rs#L878-L1025)), and pairs with `TcpKvTransferClient` ([worker.rs#L1052-L1237](../../experiments/distributed/src/worker.rs#L1052-L1237)) including deterministic fault hooks (`TransferFaultOptions`).

### Annotated excerpt: 2-step handshake + cooperative mid-stream cancel (`worker.rs`)
```rust
// Step 2: Validate protocol version, model identity, capacity, and idempotency BEFORE streaming bytes.
let precheck = match worker.validate_incoming_header(&metadata) {
    Ok(ack) => ack,
    Err(err) => {
        let ack = error_to_reject_ack(&err);
        let _ = write_ack_frame(stream, &ack).await;
        return Err(err); // 0 payload bytes transmitted, 0 decode KV blocks allocated
    }
};
```
```rust
// Client checks CancellationFlag before every streaming chunk and notifies peer cleanly:
if cancel.is_cancelled() {
    let _ = write_chunk_frame(&mut stream, CHUNK_TAG_CANCEL, &[]).await;
    let _ = tokio::io::AsyncWriteExt::flush(&mut stream).await;
    let _ = tokio::time::timeout(Duration::from_secs(2), read_ack_frame(&mut stream)).await;
    return Err(DistributedError::Cancelled {
        reason: format!("cancelled after {sent_chunks} chunks"),
    });
}
```

## Why this design? Alternatives and trade-offs

- **2-step handshake (`Header -> Ready/Reject -> Chunked Payload -> Accepted`) vs blind 1-way push**: A blind push streams megabytes of KV payload before discovering a version mismatch, wrong model revision, capacity exhaustion, or duplicate idempotent retry—and on Windows loopback sockets, closing a socket while the client still writes causes noisy `WSAECONNRESET` errors instead of clean typed `TransferRejectCode` replies. The 2-step handshake costs one tiny loopback RTT (`< 0.05 ms`) and cleanly mirrors NVIDIA Dynamo / NIXL's sideband metadata exchange.
- **Canonical logical-order `[L, 2, H_kv, P, D]` payload vs raw physical block dumps**: Canonical ordering eliminates internal block-tail waste on the wire and decouples prefill and decode physical block allocators completely. The trade-off is a gather/scatter CPU copy (`extract_paged_kv_f32` / `import_paged_kv_f32`), which is negligible on CPU fixtures and replaced by strided RDMA scatter-gather descriptors in NIXL (P10-T03).
- **SHA-256 payload integrity vs CRC32 / hardware ICRC**: `sha2 0.11.3` is already pinned in FERRUM and provides cryptographic end-to-end integrity. As measured below, CPU SHA-256 costs `2.89 ms` for `12 MiB` (`~4.1 GB/s`), proving why production 400 Gbps RDMA relies on NIC hardware ICRC rather than CPU hashing.

## Safety, complexity and memory costs

- **Memory safety**: `#![forbid(unsafe_code)]` across the entire `experiments/distributed` crate (`0` `unsafe` blocks). All lengths (`MAX_HEADER_BYTES = 64 KiB`, `MAX_PAYLOAD_BYTES = 512 MiB`, `MAX_CHUNK_BYTES = 4 MiB`) and byte sizes (`KvCacheGeometry::bytes_for_tokens`) are validated with checked arithmetic BEFORE allocating `Vec::with_capacity(expected_len)`.
- **Leak freedom**: Both `CpuPrefillWorker::run_prefill` and `CpuDecodeWorker::run_decode` wrap execution in closures whose outer scope unconditionally calls `manager.release_sequence(...)` and `manager.assert_invariants()`. Failed header checks, corrupt checksums, truncated TCP streams, and mid-stream cancellations never allocate decode KV blocks in the first place (`0` leaks verified).
- **Time & Space Complexity**:
  - Extraction + import: $O(L \cdot H_{\text{kv}} \cdot P \cdot D)$ time, exact payload size $M = 2 \cdot L \cdot H_{\text{kv}} \cdot P \cdot D \cdot b_{\text{elem}}$ bytes.
  - Peak transfer RAM per in-flight transfer: `~1x M` on prefill (`EncodedKvPayload`) + `~1x M` staging buffer on decode before `write_layer` into `CpuPagedKvPool`.

## Commands and actual test results

Environment: Windows 11 Build 26300 (`x86_64-pc-windows-msvc`), Intel Core Ultra 7 255HX, Rust `1.101.0`, `experiments/distributed` isolated workspace.

### 1. Format, Clippy (`-D warnings`), and P10-T01 Loopback TCP Tests
```powershell
cd experiments/distributed
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test --test p10_t01_transfer -- --nocapture
```
Actual output:
```text
running 4 tests
test refuses_non_loopback_bind_without_explicit_opt_in ... ok
test rejects_unsupported_protocol_version_and_model_identity_mismatches_with_zero_leaks ... ok
test disaggregated_loopback_tcp_matches_monolithic_greedy_and_seeded_bit_for_bit ... ok
test detects_corruption_truncation_and_mid_transfer_cancellation_with_zero_leaks ... ok

test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.08s
```

### 2. Loopback TCP KV Transfer Microbenchmark (`benchmarks/results/p10_t01_loopback_tcp_kv_bench.json`)
> **HONESTY LABEL**: Single-host CPU loopback TCP (`127.0.0.1`) fixture measurement — **NOT** GPU VRAM-to-VRAM transfer, NVLink, or InfiniBand/RoCE RDMA.

```powershell
cd experiments/distributed
cargo run --release --bin p10_t01_bench -- --output ../../benchmarks/results/p10_t01_loopback_tcp_kv_bench.json
```
Actual measured results (`5` warmup + `30` steady-state iterations per payload size, `chunk_bytes = 64 KiB`, includes 2-step handshake + TCP streaming + SHA-256 verification + `CpuPagedKvPool` import):

| Equiv. Qwen2.5-0.5B BF16 Tokens (`12 KiB/tok`) | Payload Size | Pure SHA-256 p50 (ms) | Full TCP + Verify + Import p50 (ms) | p95 (ms) | Mean (ms) | Effective Rate (MiB/s / Gbps) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `64` | `0.75 MiB` (`786,432` B) | `0.168` | `0.872` | `1.045` | `0.896` | `859.8 MiB/s` (`7.21 Gbps`) |
| `256` | `3.00 MiB` (`3,145,728` B) | `0.677` | `3.916` | `26.478` | `6.388` | `766.0 MiB/s` (`6.43 Gbps`) |
| `512` | `6.00 MiB` (`6,291,456` B) | `1.425` | `6.876` | `23.135` | `9.454` | `872.6 MiB/s` (`7.32 Gbps`) |
| `1,024` | `12.00 MiB` (`12,582,912` B) | `2.894` | `22.233` | `55.909` | `26.698` | `539.7 MiB/s` (`4.53 Gbps`) |
| `2,048` | `24.00 MiB` (`25,165,824` B) | `5.796` | `43.138` | `92.014` | `48.204` | `556.4 MiB/s` (`4.67 Gbps`) |

**Key systems takeaway from real data**:
- Even on zero-hop host loopback (`127.0.0.1`), transferring `12 MiB` of KV cache over TCP + CPU SHA-256 + CPU paged scatter costs **`22.2 ms` p50** (`55.9 ms` p95 due to Windows TCP buffer/OS scheduling jitter and CPU cache spill beyond L3), which is roughly equal to an entire RTX 5070 BF16 prefill!
- Notice also that `handle_kv_stream` hashes the stream incrementally AND `CpuDecodeWorker::import_kv_session` defensively re-verifies SHA-256 so direct trait callers cannot bypass integrity checks (`~2.9 ms` extra CPU cost at `12 MiB`). This empirically shows why high-throughput GPU disaggregation replaces host TCP + software SHA-256 with GPUDirect RDMA/NVLink + NIC hardware ICRC (analyzed in P10-T03).

## Failures and debugging notes

1. **Rust `1.101.0` Clippy lints caught during initial build**:
   - `clippy::chunks_exact_to_as_chunks` in `kv_codec.rs`: replaced `src.chunks_exact(4)` with Rust 1.88+ `src.as_chunks::<4>()` (gives compile-time `[u8; 4]` arrays with zero slice indexing).
   - `clippy::drain_collect` in `worker.rs`: replaced `drain(..).collect()` with `std::mem::take(...)` (zero reallocation).
   - `clippy::explicit_counter_loop` in `worker.rs`: replaced manual `sent_chunks += 1` with `.enumerate()`.
2. **`ferrum_model::load_qwen2_weights` signature**: Takes 3 arguments `(&dir, &cfg, WeightLoadDType::F32)` rather than 2; fixed in `tests/p10_t01_transfer.rs` and `src/bin/p10_t01_bench.rs`.

## Interview questions and answers

### Questions
1. Why must `KvTransferMetadata` validate `model_revision`, `adapter_id`, `tokenizer_config_hash`, `dtype`, and `KvCacheGeometry`—not just `model_id`?
2. Why does FERRUM's P10-T01 protocol use a 2-step handshake (`Header -> Ready/Rejected -> Payload -> Accepted`) instead of streaming the payload immediately after the header?
3. Why must the decode worker allocate its **own** physical block IDs instead of reusing the prefill worker's physical block IDs?
4. How does P10-T01 preserve exact token-for-token parity with monolithic execution when stochastic sampling (`temperature > 0`) is enabled?
5. Looking at the measured loopback TCP numbers (`22.2 ms` for `12 MiB`), why does TCP disaggregation struggle for short prompts on fast GPUs?

### Answers
1. Two checkpoints with the same human-readable `model_id` can differ in commit revision, attached LoRA adapter, tokenizer special-token IDs, precision (`FP16` vs `BF16` vs `FP32`), or KV layout. Importing KV tensors produced by mismatched weights or precision silently corrupts attention dot products without raising any runtime exception.
2. Validating version, `ModelIdentity`, capacity, and idempotency before streaming avoids wasting bandwidth on doomed transfers or duplicate retries, prevents allocating large staging buffers for invalid requests, and avoids TCP RST races when a receiver rejects a header while a sender is still writing megabytes of payload.
3. Each worker owns an independent `PagedKvManager` free list with different concurrent sequences active in memory; physical block `0` on `prefill-0` may already belong to an unrelated tenant's active decode sequence on `decode-0`. Remapping logical positions `0..num_tokens` onto fresh decode blocks prevents memory corruption and cross-tenant data leaks.
4. `CpuPrefillWorker` records `rng_seed` and `rng_steps_consumed` (`0` for greedy, `1` for stochastic first-token sampling) inside `KvTransferMetadata`. `CpuDecodeWorker` seeds `DeterministicRng::from_seed(rng_seed)` and advances it by `rng_steps_consumed` calls to `next_u64()` before step 1, keeping the exact PRNG trajectory identical to a single-node run.
5. For `1,024` tokens of Qwen2.5-0.5B BF16 (`12 MiB`), `22.2 ms` of TCP + SHA-256 + host staging latency roughly doubles TTFT relative to a `~20 ms` GPU prefill. Disaggregation pays off when (a) links are much faster (NVLink / 100–400 Gbps GPUDirect RDMA) or (b) long prompts would otherwise stall dozens of concurrent decode streams' TPOT.

## Hands-on exercise

In `experiments/distributed/tests/p10_t01_transfer.rs`:
1. Add a test that creates a `CpuPrefillWorker` with `block_size = 4` and a `CpuDecodeWorker` with `block_size = 8` (same `L, H_kv, D, dtype`, different `block_size`!).
2. Verify that `ModelIdentity::verify_compatible` accepts independent block sizes and that disaggregated decode still matches monolithic `CpuQwen2Engine::generate_tokens` bit-for-bit with `0` leaked KV blocks.
3. Run `cargo test --test p10_t01_transfer -- --nocapture` inside `experiments/distributed/` to verify your new test passes.

## Sources and next step

- NVIDIA Dynamo disaggregated serving docs: https://docs.nvidia.com/dynamo/latest/cli/disaggregated-serving
- PagedAttention (`vLLM`): https://arxiv.org/abs/2309.06180
- Next step: [P10-T02](P10-T02-cache-aware-routing-health-retries-and-simulation.md) — Cache-aware routing, worker health circuit breakers, bounded retries, idempotency, and labeled multi-worker discrete-event simulation.
