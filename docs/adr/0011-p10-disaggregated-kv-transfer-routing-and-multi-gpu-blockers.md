# ADR 0011: Isolating Phase P10 Disaggregated Inference Research, 2-Step Versioned KV Protocol, and Honest Multi-GPU/NIXL/NCCL Gate

- **Status**: Accepted (Phase P10, verified 2026-12-27)
- **Date**: 2026-12-27
- **Deciders**: FERRUM engineering & learning contract (`AGENTS.md`, `IMPLEMENTATION.md`)

## Context

Phase P10 (`IMPLEMENTATION.md` Section 5) explores distributed LLM inference research:
- **P10-T01**: Separate prefill/decode worker interfaces, versioned KV transfer metadata, checksum integrity, model identity enforcement, cooperative cancellation, and loopback TCP tests with CPU fixtures.
- **P10-T02**: Tenant-scoped cache-aware routing, worker health circuit breakers, bounded retries, idempotency, and labeled multi-worker scheduling simulation.
- **P10-T03**: Optional real two-GPU deployment, NVIDIA NIXL integration, or NCCL tensor parallel experiments strictly contingent on suitable multi-GPU hardware.

Our development machine is a single-GPU Windows 11 laptop (`1x NVIDIA GeForce RTX 5070 Laptop GPU`, `sm_120`, `7.93 GiB` VRAM, WDDM, `nccl = False`, `nixl = False`, `0` RDMA HCAs).

## Decision

1. **Strict isolation under `experiments/distributed/` (`#![forbid(unsafe_code)]`)**:
   - Place all P10 research code in a standalone pinned Rust `1.101.0` Cargo workspace (`experiments/distributed/`) excluded from root `Cargo.toml` (`exclude = ["experiments"]`), leaving FERRUM's stable 9-crate single-node runtime (`crates/ferrum-*`) completely untouched.
   - Reuse FERRUM's real `ferrum-core`, `ferrum-kv`, `ferrum-model`, and `ferrum-engine` crates via path dependencies so loopback disaggregated transfer runs real `CpuQwen2Engine` + `PagedKvManager` + `CpuPagedKvPool` inference rather than toy arrays.
2. **2-Step Versioned Wire Handshake (`FKVT`/`FAKV`) with Canonical Logical KV Payload**:
   - Validate `protocol_version == 1`, `ModelIdentity` (`model_id`, `model_revision`, `adapter_id`, `tokenizer_config_hash`, `dtype`, `L`, `H_kv`, `D`), decode pool capacity, and idempotency **before** streaming payload bytes (`Ready` / `DuplicateCached` / `Rejected`).
   - Transmit KV tensors in canonical `[L, 2, H_kv, P, D]` logical order with zero block-tail waste so prefill and decode workers independently manage physical block IDs (and even independent block sizes), guarded by `SHA-256` integrity checks and chunk-level cooperative cancellation (`CHUNK_TAG_CANCEL`).
   - Enforce loopback-only binding (`127.0.0.1` / `::1`) by default (`allow_non_loopback = false`), consistent with P04's fail-closed security contract.
3. **Tenant-Isolated Cache-Aware Routing, Rotating RR Tie-Breaking, Circuit Breakers & Bounded Failover**:
   - Score prefill workers by tenant-scoped prefix affinity minus active load and KV pressure, breaking exact score ties via a rotating round-robin cursor (preventing cold-start worker hotspots), and shedding traffic above `max_kv_utilization`.
   - Retry **only** retryable failures (`TransportIo`, `Timeout`, `NoHealthyWorker`, `CapacityExceeded`, `ChecksumMismatch`, `PayloadSizeMismatch`, `InternalError`) with capped exponential backoff (`RetryPolicy`), while failing fast on attempt `1` for `ModelIdentityMismatch`, `UnsupportedVersion`, `Cancelled`, and `IdempotencyConflict`.
   - Protect against duplicate execution and key reuse bugs via a bounded TTL `IdempotencyLedger` checking SHA-256 request fingerprints.
4. **Mandatory Simulation Disclaimers & Honest `BLOCKED` Multi-GPU/NIXL/NCCL Gate**:
   - Stamp every discrete-event simulation report (`benchmarks/results/p10_t02_routing_simulation.json`) with `SIMULATION_DISCLAIMER` clarifying single-host CPU simulation vs real multi-GPU hardware.
   - Implement an automated live probe (`p10_t03_audit`) writing `benchmarks/results/p10_t03_hardware_audit.json` that explicitly marks `two_gpu_deployment`, `nixl_integration`, and `nccl_tensor_parallel` as **`BLOCKED`** on this single-GPU Windows host, with zero fabricated RDMA or multi-GPU speedup claims.

## Consequences

### Verified Outcomes
- **P10-T01 (`4/4` tests pass)**: Bit-for-bit parity (`greedy` AND `seeded stochastic`) between disaggregated loopback TCP (`CpuPrefillWorker -> 127.0.0.1 -> TcpDecodeServer -> CpuDecodeWorker` on distinct physical block IDs) and monolithic `CpuQwen2Engine`, plus rejection of bad protocol version, all 5 `ModelIdentity` mismatch axes, 1-bit corruption, truncated TCP streams, mid-transfer cancellation, and non-loopback binds with **`0` leaked KV blocks**. Loopback TCP benchmark (`p10_t01_loopback_tcp_kv_bench.json`) measured `0.87 ms` (`0.75 MiB`) to `22.23 ms` (`12.0 MiB` = `1,024` Qwen2.5-0.5B BF16 tok) to `43.14 ms` (`24.0 MiB`), demonstrating empirically why fast GPUs need GPUDirect RDMA / NVLink instead of CPU-staged TCP + SHA-256.
- **P10-T02 (`5/5` tests pass)**: Verified live loopback TCP decode failover (`decode-0` down -> circuit open -> retry on `decode-1` -> exact parity), fail-fast on non-retryable `ModelIdentityMismatch`, per-tenant idempotency dedup & conflict rejection, tenant-isolated cache-aware routing, hotspot load-shedding, circuit-breaker recovery, and labeled `3P + 3D` discrete-event simulation (`CacheAware` improved simulated prefix hit rate **`2.62x`** from `21.68%` to `56.90%` and reduced simulated median TTFT by **`2.65x–3.65x`**, with an honest `+0.4–0.66 ms` `p95` tail spike during the injected `prefill-0` crash window).
- **P10-T03 (`4/4` tests pass; hardware execution `BLOCKED`)**: Automated probe confirmed `1` GPU (`RTX 5070 Laptop GPU`), Windows OS (`nccl = False`, `nixl = False`, `0` RDMA HCAs), and recorded all 3 multi-GPU/RDMA gates honestly as **`BLOCKED`** alongside verified first-principles KV transfer and `TP = 2` AllReduce equations.
- **Stable Workspace Impact**: Zero edits to `crates/ferrum-*`; all `103` stable CPU tests pass unchanged.

## Alternatives Considered
- **Faking multi-GPU disaggregation via two processes/streams on the single RTX 5070**: Rejected; violates `AGENTS.md` and `IMPLEMENTATION.md` ("Do not claim RDMA or multi-GPU speedup from single-GPU simulation") and would only measure WDDM GPU contention.
- **Adding `ferrum-distributed` directly to the root Cargo workspace**: Rejected; `IMPLEMENTATION.md` Section 3 places optional distributed research under `experiments/distributed/` so stable builds stay lean and minimal.

## References
- [P10-T01](../learning/P10-T01-disaggregated-prefill-decode-and-tcp-kv-transfer.md), [P10-T02](../learning/P10-T02-cache-aware-routing-health-retries-and-simulation.md), [P10-T03](../learning/P10-T03-multi-gpu-nixl-nccl-readiness-and-p10-gate.md)
- `https://docs.nvidia.com/dynamo/latest/cli/disaggregated-serving`
