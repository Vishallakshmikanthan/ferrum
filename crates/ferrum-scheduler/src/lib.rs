#![forbid(unsafe_code)]
//! Iteration-level continuous batching scheduler, chunked prefill, fair multi-tenant
//! queueing with starvation prevention, cancellation, bounded backpressure, and
//! fixed-trace SLO goodput evaluation for FERRUM (Phase P06).
//!
//! This crate is 100% safe Rust (`#![forbid(unsafe_code)]`) and independent of HTTP/Tokio
//! transport details so both `ferrum-server` and offline trace benchmarks share one
//! audited scheduling state machine.

pub mod policy;
pub mod scheduler;
pub mod sequence;
pub mod trace;

pub use policy::{EnqueueError, SchedulerConfig, SchedulerMetricsSnapshot, SchedulingMode};
pub use scheduler::{ContinuousScheduler, EnqueueRequest, SequenceStepEvent, StepEvent};
pub use sequence::{Sequence, SequenceId, SequenceState};
pub use trace::{
    LatencyStats, RequestTraceOutcome, SloThresholds, TraceModeSummary, TraceRequest,
    run_fixed_trace,
};
