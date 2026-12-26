#![forbid(unsafe_code)]
//! Axum HTTP/SSE server and dedicated inference worker for FERRUM (Phase P04).
//!
//! Architectural invariants:
//! - `#![forbid(unsafe_code)]` across the entire server crate.
//! - Dedicated OS inference worker thread owns the model engine and (in CUDA mode)
//!   CUDA context/streams; Tokio async handlers never block on inference.
//! - Bounded request queue (`503` overload) and bounded per-request SSE channels.
//! - Cooperative disconnect and timeout cancellation releasing KV cache & gauges cleanly.
//! - Loopback bind (`127.0.0.1`) by default; non-loopback binds require both API key
//!   authentication and explicit rate limiting.
//! - Zero prompt logging by default.

pub mod config;
pub mod metrics;
pub mod protocol;
pub mod rate_limit;
pub mod router;
pub mod worker;

pub use config::{ServerConfig, is_loopback_host};
pub use metrics::ServerMetrics;
pub use protocol::{
    ApiErrorBody, ApiErrorResponse, ChatCompletionChoice, ChatCompletionChunk,
    ChatCompletionChunkChoice, ChatCompletionDelta, ChatCompletionMessage, ChatCompletionRequest,
    ChatCompletionResponse, ChatUsage, HealthResponse, ModelCard, ModelsResponse, ReadyResponse,
};
pub use rate_limit::RateLimiter;
pub use router::{AppState, build_router, serve_until};
pub use worker::{
    InferenceWorker, SubmitError, WorkerBackendKind, WorkerExecutor, WorkerJob, WorkerLaunchConfig,
    WorkerStreamEvent,
};
