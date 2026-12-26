# FERRUM Phase P10 — Distributed Inference Research Workspace

> **Research & Honesty Notice**: This isolated workspace (`exclude = ["experiments"]` in root `Cargo.toml`, `#![forbid(unsafe_code)]`) evaluates disaggregated prefill/decode control planes, loopback TCP KV transfer, tenant-scoped cache-aware routing, circuit breakers, bounded retries, idempotency, labeled multi-worker discrete-event simulation, and multi-GPU/NIXL/NCCL hardware readiness. Single-host loopback TCP numbers and discrete-event simulations are **never** presented as real multi-GPU, NVLink, or RDMA speedups.

## Contents

| Module / Binary | Phase Task | Purpose |
| :--- | :--- | :--- |
| `src/protocol.rs`, `src/kv_codec.rs`, `src/worker.rs` | **P10-T01** | Separate `PrefillWorker` / `DecodeWorker` traits, versioned `FKVT`/`FAKV` 2-step handshake, strict `ModelIdentity`, SHA-256 payload integrity, cooperative chunk cancellation, loopback-only `TcpDecodeServer`, and `CpuPagedKvPool` physical block remapping. |
| `src/health.rs`, `src/router.rs`, `src/simulator.rs` | **P10-T02** | `WorkerHealthTracker` circuit breakers (`Healthy -> Degraded -> OpenCircuit -> HalfOpen`), tenant-scoped `ClusterPrefixIndex`, `CacheAwareRouter` with hotspot load-shedding and RR tie-breaking, bounded `RetryPolicy`, `IdempotencyLedger`, live `DisaggregatedCoordinator`, and explicitly labeled discrete-event multi-worker simulator. |
| `src/hardware_audit.rs` | **P10-T03** | Live automated OS/GPU/NCCL/NIXL/RDMA readiness audit marking unsupported hardware experiments `BLOCKED`, plus exact analytical KV transfer and `TP = 2` AllReduce communication equations. |

## Reproduction Commands (Pinned Rust `1.101.0`, Zero `unsafe`)

```powershell
Push-Location experiments\distributed

# 1. Format, Clippy (-D warnings), and all 13 P10-T01..T03 tests
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test --locked -- --nocapture

# 2. P10-T01: Loopback TCP KV transfer microbenchmark (CPU fixtures only — NOT RDMA)
cargo run --release --locked --bin p10_t01_bench -- --output ..\..\benchmarks\results\p10_t01_loopback_tcp_kv_bench.json

# 3. P10-T02: Labeled 3P + 3D multi-worker routing & fault-recovery simulation
cargo run --release --locked --bin p10_t02_sim -- --output ..\..\benchmarks\results\p10_t02_routing_simulation.json

# 4. P10-T03: Live multi-GPU, NIXL, and NCCL hardware readiness audit
cargo run --release --locked --bin p10_t03_audit -- --output ..\..\benchmarks\results\p10_t03_hardware_audit.json

Pop-Location
```

## Hardware Gate Summary (Windows 11, Single RTX 5070 Laptop GPU)
- **P10-T01 (Loopback TCP KV Transfer)**: **VERIFIED** (`4/4` tests pass, bit-for-bit greedy & seeded parity vs monolithic `CpuQwen2Engine`, `0` leaked blocks).
- **P10-T02 (Cache-Aware Routing, Failover & Labeled Simulation)**: **VERIFIED** (`5/5` tests pass, live TCP failover + idempotency + labeled `3P + 3D` DES simulation).
- **P10-T03 (Two-GPU Deployment / NIXL / NCCL TP)**: **HONESTLY BLOCKED** on this host (`1` physical GPU, Windows OS — NCCL and NIXL are Linux-only, `0` RDMA HCAs). Real distributed GPU benchmarks require a `>= 2`-GPU Linux host with NCCL / NIXL.
