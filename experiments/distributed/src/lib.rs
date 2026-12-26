#![forbid(unsafe_code)]
//! Isolated Phase P10 distributed inference research crate for FERRUM.
//!
//! This workspace lives under `experiments/distributed/` (excluded from the root
//! FERRUM Cargo workspace) so distributed serving experiments never affect the
//! stable single-node runtime while reusing FERRUM's audited `ferrum-core`,
//! `ferrum-kv`, `ferrum-model`, and `ferrum-engine` primitives.
//!
//! Modules:
//! - [`protocol`] (P10-T01): versioned KV transfer metadata, strict model identity,
//!   bounded binary framing, SHA-256 checksums, and cooperative cancellation.
//! - [`kv_codec`] (P10-T01): canonical serialization and remapping of `CpuPagedKvPool`
//!   paged blocks across prefill and decode workers.
//! - [`worker`] (P10-T01): explicit `PrefillWorker` / `DecodeWorker` interfaces and
//!   loopback TCP (`127.0.0.1`) CPU disaggregated workers.
//! - [`health`] (P10-T02): worker health state machine, circuit breakers, heartbeat
//!   staleness detection, and EWMA latency tracking.
//! - [`router`] (P10-T02): tenant-scoped cache-aware prefix router, bounded retries,
//!   idempotency ledger, and live loopback disaggregated coordinator.
//! - [`simulator`] (P10-T02): explicitly labeled discrete-event multi-worker simulator.
//! - [`hardware_audit`] (P10-T03): automated multi-GPU, NIXL, and NCCL readiness audit
//!   plus first-principles analytical communication models.

pub mod hardware_audit;
pub mod health;
pub mod kv_codec;
pub mod protocol;
pub mod router;
pub mod simulator;
pub mod worker;

pub use hardware_audit::{
    ANALYTICAL_DISCLAIMER, AnalyticalKvTransferEstimate, AnalyticalTpAllReduceEstimate,
    CapabilityGate, CapabilityStatus, DetectedGpu, HardwareAuditReport, HostProbeFacts,
    build_analytical_tables, estimate_kv_transfer, estimate_tp2_all_reduce, evaluate_p10_t03_gates,
    run_live_hardware_audit,
};
pub use health::{HealthConfig, HealthState, WorkerHealthTracker, WorkerRole, WorkerSnapshot};
pub use kv_codec::{EncodedKvPayload, extract_paged_kv_f32, import_paged_kv_f32, sha256_hex};
pub use protocol::{
    CancellationFlag, DEFAULT_TRANSFER_CHUNK_BYTES, DistributedError, DistributedResult,
    KV_TRANSFER_MAGIC, KV_TRANSFER_PROTOCOL_VERSION, KvTransferMetadata, MAX_HEADER_BYTES,
    MAX_PAYLOAD_BYTES, ModelIdentity, TransferAck, TransferRejectCode,
};
pub use router::{
    CacheAwareRouter, ClusterPrefixIndex, DecodeEndpoint, DisaggregatedCoordinator,
    DisaggregatedResponse, IdempotencyLedger, PrefillRouteDecision, RetryPolicy, RoutingPolicy,
    compute_request_fingerprint,
};
pub use simulator::{
    InjectedFault, PolicySimulationSummary, SIMULATION_DISCLAIMER, SimRequest, SimulationConfig,
    SimulationModelParams, build_default_multi_tenant_trace, run_disaggregated_simulation,
};
pub use worker::{
    CpuDecodeWorker, CpuPrefillWorker, DecodeOutput, DecodeSessionInfo, DecodeWorker,
    DisaggregatedTimings, PrefillArtifact, PrefillRequest, PrefillWorker, TcpDecodeServer,
    TcpDecodeServerConfig, TcpKvTransferClient, TransferFaultOptions, WorkerKvStats,
};
