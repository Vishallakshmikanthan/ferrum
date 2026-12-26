//! Lock-free atomic metrics and Prometheus text exposition renderer for `GET /metrics`.

use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};

/// Snapshot of live server metrics for structured assertions and telemetry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MetricsSnapshot {
    /// Total `/v1/chat/completions` requests received.
    pub requests_total: u64,
    /// Completed requests returning a valid generation.
    pub requests_succeeded: u64,
    /// Requests cancelled early by client disconnect or abort.
    pub requests_cancelled: u64,
    /// Requests terminated by per-request timeout (`504`).
    pub requests_timed_out: u64,
    /// Requests rejected because the bounded worker queue was full (`503`).
    pub requests_rejected_overload: u64,
    /// Requests rejected by the token-bucket rate limiter (`429`).
    pub requests_rejected_rate_limit: u64,
    /// Requests rejected by Bearer API key authentication (`401`).
    pub requests_rejected_auth: u64,
    /// Requests rejected due to invalid or unsupported parameters (`400`/`404`).
    pub requests_rejected_invalid: u64,
    /// Requests that failed internally (`500`).
    pub requests_failed: u64,
    /// Currently in-flight requests (must return to `0` after completion/cancellation).
    pub active_requests: i64,
    /// Currently queued jobs waiting for the inference worker thread.
    pub queued_requests: i64,
    /// Cumulative prompt tokens processed.
    pub prompt_tokens_total: u64,
    /// Cumulative generated completion tokens emitted.
    pub completion_tokens_total: u64,
}

/// Thread-safe Prometheus metrics registry for `ferrum-server`.
#[derive(Debug, Default)]
pub struct ServerMetrics {
    pub(crate) requests_total: AtomicU64,
    pub(crate) requests_succeeded: AtomicU64,
    pub(crate) requests_cancelled: AtomicU64,
    pub(crate) requests_timed_out: AtomicU64,
    pub(crate) requests_rejected_overload: AtomicU64,
    pub(crate) requests_rejected_rate_limit: AtomicU64,
    pub(crate) requests_rejected_auth: AtomicU64,
    pub(crate) requests_rejected_invalid: AtomicU64,
    pub(crate) requests_failed: AtomicU64,
    pub(crate) active_requests: AtomicI64,
    pub(crate) queued_requests: AtomicI64,
    pub(crate) prompt_tokens_total: AtomicU64,
    pub(crate) completion_tokens_total: AtomicU64,
    pub(crate) prefill_duration_ms_sum_micros: AtomicU64,
    pub(crate) decode_duration_ms_sum_micros: AtomicU64,
}

impl ServerMetrics {
    /// Creates a zero-initialized metrics registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Records prefill and decode durations (stored with microsecond precision).
    pub fn observe_inference_timing(&self, prefill_ms: f64, decode_ms: f64) {
        let p_us = (prefill_ms.max(0.0) * 1_000.0) as u64;
        let d_us = (decode_ms.max(0.0) * 1_000.0) as u64;
        self.prefill_duration_ms_sum_micros
            .fetch_add(p_us, Ordering::Relaxed);
        self.decode_duration_ms_sum_micros
            .fetch_add(d_us, Ordering::Relaxed);
    }

    /// Captures an atomic snapshot for unit/integration assertions.
    pub fn snapshot(&self) -> MetricsSnapshot {
        MetricsSnapshot {
            requests_total: self.requests_total.load(Ordering::Relaxed),
            requests_succeeded: self.requests_succeeded.load(Ordering::Relaxed),
            requests_cancelled: self.requests_cancelled.load(Ordering::Relaxed),
            requests_timed_out: self.requests_timed_out.load(Ordering::Relaxed),
            requests_rejected_overload: self.requests_rejected_overload.load(Ordering::Relaxed),
            requests_rejected_rate_limit: self.requests_rejected_rate_limit.load(Ordering::Relaxed),
            requests_rejected_auth: self.requests_rejected_auth.load(Ordering::Relaxed),
            requests_rejected_invalid: self.requests_rejected_invalid.load(Ordering::Relaxed),
            requests_failed: self.requests_failed.load(Ordering::Relaxed),
            active_requests: self.active_requests.load(Ordering::Relaxed),
            queued_requests: self.queued_requests.load(Ordering::Relaxed),
            prompt_tokens_total: self.prompt_tokens_total.load(Ordering::Relaxed),
            completion_tokens_total: self.completion_tokens_total.load(Ordering::Relaxed),
        }
    }

    /// Renders all metrics in standard Prometheus text exposition format (v0.0.4).
    pub fn render_prometheus(&self) -> String {
        let s = self.snapshot();
        let prefill_sec =
            (self.prefill_duration_ms_sum_micros.load(Ordering::Relaxed) as f64) / 1_000_000.0;
        let decode_sec =
            (self.decode_duration_ms_sum_micros.load(Ordering::Relaxed) as f64) / 1_000_000.0;

        format!(
            concat!(
                "# HELP ferrum_requests_total Total chat completion requests received.\n",
                "# TYPE ferrum_requests_total counter\n",
                "ferrum_requests_total {}\n",
                "# HELP ferrum_requests_outcome_total Completed or rejected requests by terminal outcome.\n",
                "# TYPE ferrum_requests_outcome_total counter\n",
                "ferrum_requests_outcome_total{{outcome=\"succeeded\"}} {}\n",
                "ferrum_requests_outcome_total{{outcome=\"cancelled\"}} {}\n",
                "ferrum_requests_outcome_total{{outcome=\"timed_out\"}} {}\n",
                "ferrum_requests_outcome_total{{outcome=\"overload\"}} {}\n",
                "ferrum_requests_outcome_total{{outcome=\"rate_limited\"}} {}\n",
                "ferrum_requests_outcome_total{{outcome=\"unauthorized\"}} {}\n",
                "ferrum_requests_outcome_total{{outcome=\"invalid\"}} {}\n",
                "ferrum_requests_outcome_total{{outcome=\"failed\"}} {}\n",
                "# HELP ferrum_active_requests Currently active in-flight requests.\n",
                "# TYPE ferrum_active_requests gauge\n",
                "ferrum_active_requests {}\n",
                "# HELP ferrum_queued_requests Requests currently waiting in the bounded worker queue.\n",
                "# TYPE ferrum_queued_requests gauge\n",
                "ferrum_queued_requests {}\n",
                "# HELP ferrum_prompt_tokens_total Cumulative prompt tokens processed.\n",
                "# TYPE ferrum_prompt_tokens_total counter\n",
                "ferrum_prompt_tokens_total {}\n",
                "# HELP ferrum_completion_tokens_total Cumulative completion tokens emitted.\n",
                "# TYPE ferrum_completion_tokens_total counter\n",
                "ferrum_completion_tokens_total {}\n",
                "# HELP ferrum_prefill_seconds_total Cumulative prefill execution time in seconds.\n",
                "# TYPE ferrum_prefill_seconds_total counter\n",
                "ferrum_prefill_seconds_total {:.6}\n",
                "# HELP ferrum_decode_seconds_total Cumulative decode execution time in seconds.\n",
                "# TYPE ferrum_decode_seconds_total counter\n",
                "ferrum_decode_seconds_total {:.6}\n",
            ),
            s.requests_total,
            s.requests_succeeded,
            s.requests_cancelled,
            s.requests_timed_out,
            s.requests_rejected_overload,
            s.requests_rejected_rate_limit,
            s.requests_rejected_auth,
            s.requests_rejected_invalid,
            s.requests_failed,
            s.active_requests,
            s.queued_requests,
            s.prompt_tokens_total,
            s.completion_tokens_total,
            prefill_sec,
            decode_sec,
        )
    }
}
