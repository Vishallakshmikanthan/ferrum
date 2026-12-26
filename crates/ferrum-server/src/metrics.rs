//! Lock-free atomic metrics and Prometheus text exposition renderer for `GET /metrics`.

use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};

use ferrum_kv::{AllocatorStats, PrefixCacheMetrics};
use ferrum_scheduler::SchedulerMetricsSnapshot;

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
    /// Total physical KV blocks in the paged pool.
    pub kv_blocks_total: u64,
    /// Physical KV blocks actively referenced by live sequences.
    pub kv_blocks_allocated: u64,
    /// Physical KV blocks immediately free.
    pub kv_blocks_free: u64,
    /// Sealed KV blocks resident in the prefix cache LRU pool (`ref_count == 0`).
    pub kv_blocks_cached_evictable: u64,
    /// Released KV blocks awaiting GPU completion fence reclamation.
    pub kv_blocks_pending_reclaim: u64,
    /// Cumulative prefix cache lookups.
    pub prefix_cache_lookups: u64,
    /// Cumulative full prefix blocks matched from cache.
    pub prefix_cache_block_hits: u64,
    /// Cumulative reusable prefix blocks that missed cache.
    pub prefix_cache_block_misses: u64,
    /// Cumulative prompt tokens skipped via prefix reuse.
    pub prefix_cache_tokens_reused: u64,
    /// Cumulative prefix blocks evicted by LRU.
    pub prefix_cache_evictions: u64,
    /// Currently active sequences inside the continuous batching scheduler.
    pub scheduler_active_sequences: u64,
    /// Currently queued sequences waiting inside the fair scheduler queue.
    pub scheduler_queued_sequences: u64,
    /// Total batched forward iterations executed by the scheduler.
    pub scheduler_iterations_total: u64,
    /// Cumulative prefill chunks executed across all iterations.
    pub scheduler_prefill_chunks_total: u64,
    /// Cumulative decode tokens executed inside batched iterations.
    pub scheduler_batched_decode_tokens_total: u64,
    /// Cumulative starvation-prevention aging boosts applied.
    pub scheduler_starvation_boosts_total: u64,
    /// Cumulative memory-pressure admission deferrals.
    pub scheduler_memory_deferrals_total: u64,
    /// Cumulative queue wait delay in microseconds across admitted requests.
    pub scheduler_queue_delay_micros_total: u64,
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
    pub(crate) kv_blocks_total: AtomicU64,
    pub(crate) kv_blocks_allocated: AtomicU64,
    pub(crate) kv_blocks_free: AtomicU64,
    pub(crate) kv_blocks_cached_evictable: AtomicU64,
    pub(crate) kv_blocks_pending_reclaim: AtomicU64,
    pub(crate) prefix_cache_lookups: AtomicU64,
    pub(crate) prefix_cache_block_hits: AtomicU64,
    pub(crate) prefix_cache_block_misses: AtomicU64,
    pub(crate) prefix_cache_tokens_reused: AtomicU64,
    pub(crate) prefix_cache_evictions: AtomicU64,
    pub(crate) scheduler_active_sequences: AtomicU64,
    pub(crate) scheduler_queued_sequences: AtomicU64,
    pub(crate) scheduler_iterations_total: AtomicU64,
    pub(crate) scheduler_prefill_chunks_total: AtomicU64,
    pub(crate) scheduler_batched_decode_tokens_total: AtomicU64,
    pub(crate) scheduler_starvation_boosts_total: AtomicU64,
    pub(crate) scheduler_memory_deferrals_total: AtomicU64,
    pub(crate) scheduler_queue_delay_micros_total: AtomicU64,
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

    /// Publishes latest paged KV allocator and prefix cache telemetry snapshots.
    pub fn observe_kv_state(&self, alloc: AllocatorStats, prefix: PrefixCacheMetrics) {
        self.kv_blocks_total
            .store(alloc.total_blocks as u64, Ordering::Relaxed);
        self.kv_blocks_allocated
            .store(alloc.allocated_blocks as u64, Ordering::Relaxed);
        self.kv_blocks_free
            .store(alloc.free_blocks as u64, Ordering::Relaxed);
        self.kv_blocks_cached_evictable
            .store(alloc.cached_evictable_blocks as u64, Ordering::Relaxed);
        self.kv_blocks_pending_reclaim
            .store(alloc.pending_reclaim_blocks as u64, Ordering::Relaxed);
        self.prefix_cache_lookups
            .store(prefix.lookups, Ordering::Relaxed);
        self.prefix_cache_block_hits
            .store(prefix.block_hits, Ordering::Relaxed);
        self.prefix_cache_block_misses
            .store(prefix.block_misses, Ordering::Relaxed);
        self.prefix_cache_tokens_reused
            .store(prefix.tokens_reused, Ordering::Relaxed);
        self.prefix_cache_evictions
            .store(prefix.evictions, Ordering::Relaxed);
    }

    /// Publishes latest continuous-batching scheduler metrics.
    pub fn observe_scheduler_state(&self, sched: &SchedulerMetricsSnapshot) {
        self.scheduler_active_sequences
            .store(sched.active_sequences as u64, Ordering::Relaxed);
        self.scheduler_queued_sequences
            .store(sched.queued_sequences as u64, Ordering::Relaxed);
        self.scheduler_iterations_total
            .store(sched.iterations_total, Ordering::Relaxed);
        self.scheduler_prefill_chunks_total
            .store(sched.prefill_chunks_executed, Ordering::Relaxed);
        self.scheduler_batched_decode_tokens_total
            .store(sched.decode_tokens_batched, Ordering::Relaxed);
        self.scheduler_starvation_boosts_total
            .store(sched.starvation_boosts_total, Ordering::Relaxed);
        self.scheduler_memory_deferrals_total
            .store(sched.memory_deferrals_total, Ordering::Relaxed);
        self.scheduler_queue_delay_micros_total.store(
            (sched.queue_delay_ms_sum.max(0.0) * 1_000.0) as u64,
            Ordering::Relaxed,
        );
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
            kv_blocks_total: self.kv_blocks_total.load(Ordering::Relaxed),
            kv_blocks_allocated: self.kv_blocks_allocated.load(Ordering::Relaxed),
            kv_blocks_free: self.kv_blocks_free.load(Ordering::Relaxed),
            kv_blocks_cached_evictable: self.kv_blocks_cached_evictable.load(Ordering::Relaxed),
            kv_blocks_pending_reclaim: self.kv_blocks_pending_reclaim.load(Ordering::Relaxed),
            prefix_cache_lookups: self.prefix_cache_lookups.load(Ordering::Relaxed),
            prefix_cache_block_hits: self.prefix_cache_block_hits.load(Ordering::Relaxed),
            prefix_cache_block_misses: self.prefix_cache_block_misses.load(Ordering::Relaxed),
            prefix_cache_tokens_reused: self.prefix_cache_tokens_reused.load(Ordering::Relaxed),
            prefix_cache_evictions: self.prefix_cache_evictions.load(Ordering::Relaxed),
            scheduler_active_sequences: self.scheduler_active_sequences.load(Ordering::Relaxed),
            scheduler_queued_sequences: self.scheduler_queued_sequences.load(Ordering::Relaxed),
            scheduler_iterations_total: self.scheduler_iterations_total.load(Ordering::Relaxed),
            scheduler_prefill_chunks_total: self
                .scheduler_prefill_chunks_total
                .load(Ordering::Relaxed),
            scheduler_batched_decode_tokens_total: self
                .scheduler_batched_decode_tokens_total
                .load(Ordering::Relaxed),
            scheduler_starvation_boosts_total: self
                .scheduler_starvation_boosts_total
                .load(Ordering::Relaxed),
            scheduler_memory_deferrals_total: self
                .scheduler_memory_deferrals_total
                .load(Ordering::Relaxed),
            scheduler_queue_delay_micros_total: self
                .scheduler_queue_delay_micros_total
                .load(Ordering::Relaxed),
        }
    }

    /// Renders all metrics in standard Prometheus text exposition format (v0.0.4).
    pub fn render_prometheus(&self) -> String {
        let s = self.snapshot();
        let prefill_sec =
            (self.prefill_duration_ms_sum_micros.load(Ordering::Relaxed) as f64) / 1_000_000.0;
        let decode_sec =
            (self.decode_duration_ms_sum_micros.load(Ordering::Relaxed) as f64) / 1_000_000.0;
        let queue_delay_sec = (s.scheduler_queue_delay_micros_total as f64) / 1_000_000.0;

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
                "# HELP ferrum_kv_blocks_total Total physical blocks in the paged KV pool.\n",
                "# TYPE ferrum_kv_blocks_total gauge\n",
                "ferrum_kv_blocks_total {}\n",
                "# HELP ferrum_kv_blocks_allocated Physical KV blocks currently referenced by active requests.\n",
                "# TYPE ferrum_kv_blocks_allocated gauge\n",
                "ferrum_kv_blocks_allocated {}\n",
                "# HELP ferrum_kv_blocks_free Physical KV blocks immediately free in the pool.\n",
                "# TYPE ferrum_kv_blocks_free gauge\n",
                "ferrum_kv_blocks_free {}\n",
                "# HELP ferrum_kv_blocks_cached_evictable Sealed KV blocks resident in the prefix cache LRU pool.\n",
                "# TYPE ferrum_kv_blocks_cached_evictable gauge\n",
                "ferrum_kv_blocks_cached_evictable {}\n",
                "# HELP ferrum_kv_blocks_pending_reclaim Released KV blocks waiting for GPU fence completion.\n",
                "# TYPE ferrum_kv_blocks_pending_reclaim gauge\n",
                "ferrum_kv_blocks_pending_reclaim {}\n",
                "# HELP ferrum_prefix_cache_lookups_total Total prefix cache lookups.\n",
                "# TYPE ferrum_prefix_cache_lookups_total counter\n",
                "ferrum_prefix_cache_lookups_total {}\n",
                "# HELP ferrum_prefix_cache_block_hits_total Full KV prefix blocks reused from cache.\n",
                "# TYPE ferrum_prefix_cache_block_hits_total counter\n",
                "ferrum_prefix_cache_block_hits_total {}\n",
                "# HELP ferrum_prefix_cache_block_misses_total Reusable KV prefix blocks missed in cache.\n",
                "# TYPE ferrum_prefix_cache_block_misses_total counter\n",
                "ferrum_prefix_cache_block_misses_total {}\n",
                "# HELP ferrum_prefix_cache_tokens_reused_total Prompt tokens skipped via prefix cache hits.\n",
                "# TYPE ferrum_prefix_cache_tokens_reused_total counter\n",
                "ferrum_prefix_cache_tokens_reused_total {}\n",
                "# HELP ferrum_prefix_cache_evictions_total Cached prefix blocks evicted via LRU.\n",
                "# TYPE ferrum_prefix_cache_evictions_total counter\n",
                "ferrum_prefix_cache_evictions_total {}\n",
                "# HELP ferrum_scheduler_active_sequences Active sequences batched inside the continuous scheduler.\n",
                "# TYPE ferrum_scheduler_active_sequences gauge\n",
                "ferrum_scheduler_active_sequences {}\n",
                "# HELP ferrum_scheduler_queued_sequences Sequences waiting inside the fair scheduler queue.\n",
                "# TYPE ferrum_scheduler_queued_sequences gauge\n",
                "ferrum_scheduler_queued_sequences {}\n",
                "# HELP ferrum_scheduler_iterations_total Total batched forward iterations executed.\n",
                "# TYPE ferrum_scheduler_iterations_total counter\n",
                "ferrum_scheduler_iterations_total {}\n",
                "# HELP ferrum_scheduler_prefill_chunks_total Cumulative prefill chunks executed.\n",
                "# TYPE ferrum_scheduler_prefill_chunks_total counter\n",
                "ferrum_scheduler_prefill_chunks_total {}\n",
                "# HELP ferrum_scheduler_batched_decode_tokens_total Cumulative decode tokens batched across iterations.\n",
                "# TYPE ferrum_scheduler_batched_decode_tokens_total counter\n",
                "ferrum_scheduler_batched_decode_tokens_total {}\n",
                "# HELP ferrum_scheduler_starvation_boosts_total Starvation-prevention aging boosts applied.\n",
                "# TYPE ferrum_scheduler_starvation_boosts_total counter\n",
                "ferrum_scheduler_starvation_boosts_total {}\n",
                "# HELP ferrum_scheduler_memory_deferrals_total Admission deferrals caused by KV memory headroom limits.\n",
                "# TYPE ferrum_scheduler_memory_deferrals_total counter\n",
                "ferrum_scheduler_memory_deferrals_total {}\n",
                "# HELP ferrum_scheduler_queue_delay_seconds_total Cumulative request queue wait delay in seconds.\n",
                "# TYPE ferrum_scheduler_queue_delay_seconds_total counter\n",
                "ferrum_scheduler_queue_delay_seconds_total {:.6}\n",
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
            s.kv_blocks_total,
            s.kv_blocks_allocated,
            s.kv_blocks_free,
            s.kv_blocks_cached_evictable,
            s.kv_blocks_pending_reclaim,
            s.prefix_cache_lookups,
            s.prefix_cache_block_hits,
            s.prefix_cache_block_misses,
            s.prefix_cache_tokens_reused,
            s.prefix_cache_evictions,
            s.scheduler_active_sequences,
            s.scheduler_queued_sequences,
            s.scheduler_iterations_total,
            s.scheduler_prefill_chunks_total,
            s.scheduler_batched_decode_tokens_total,
            s.scheduler_starvation_boosts_total,
            s.scheduler_memory_deferrals_total,
            queue_delay_sec,
        )
    }
}
