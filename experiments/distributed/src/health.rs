//! Worker health tracking, circuit breakers, heartbeat staleness detection,
//! and EWMA latency monitoring for disaggregated prefill/decode pools (P10-T02).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Disaggregated cluster worker role.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WorkerRole {
    /// Prompt prefill and KV export worker.
    Prefill,
    /// KV import and autoregressive decode worker.
    Decode,
}

/// Circuit breaker state for a single worker.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HealthState {
    /// Worker is healthy and eligible for full traffic.
    Healthy,
    /// Worker saw recent transient failures below `failure_threshold`; still eligible with penalty.
    Degraded {
        /// Number of consecutive transient failures observed.
        consecutive_failures: u32,
    },
    /// Circuit is open; worker is excluded from routing until `reopen_at_ms`.
    OpenCircuit {
        /// Monotonic virtual/wall clock timestamp (ms) when a half-open probe is permitted.
        reopen_at_ms: u64,
    },
    /// Cooldown elapsed; worker is eligible for one probe request to verify recovery.
    HalfOpen,
}

/// Configuration for [`WorkerHealthTracker`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HealthConfig {
    /// Consecutive failures required to trip the circuit to [`HealthState::OpenCircuit`].
    pub failure_threshold: u32,
    /// Cooldown duration (ms) before an open circuit transitions to [`HealthState::HalfOpen`].
    pub cooldown_ms: u64,
    /// Maximum age (ms) since last heartbeat before a worker is treated as stale/unhealthy.
    pub heartbeat_timeout_ms: u64,
    /// Maximum KV block utilization (`0.0..=1.0`) before hotspot load-shedding excludes the worker.
    pub max_kv_utilization: f64,
    /// EWMA smoothing factor (`0.0 < alpha <= 1.0`) for worker latency tracking.
    pub ewma_alpha: f64,
}

impl Default for HealthConfig {
    fn default() -> Self {
        Self {
            failure_threshold: 2,
            cooldown_ms: 500,
            heartbeat_timeout_ms: 5_000,
            max_kv_utilization: 0.90,
            ewma_alpha: 0.25,
        }
    }
}

/// Live health, load, and KV pressure snapshot for one registered worker.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorkerSnapshot {
    /// Stable worker identifier (e.g., `prefill-0`, `decode-1`).
    pub worker_id: String,
    /// Worker specialization role.
    pub role: WorkerRole,
    /// Current circuit breaker state.
    pub state: HealthState,
    /// Number of currently active in-flight requests on this worker.
    pub active_requests: usize,
    /// Hard upper cap on concurrent active requests.
    pub max_active_requests: usize,
    /// Currently allocated KV blocks on this worker.
    pub kv_blocks_used: usize,
    /// Total physical KV blocks in this worker's pool.
    pub kv_blocks_total: usize,
    /// Exponentially weighted moving average request latency (ms).
    pub ewma_latency_ms: f64,
    /// Last recorded heartbeat timestamp (ms).
    pub last_heartbeat_ms: u64,
    /// Total lifetime failures recorded against this worker.
    pub total_failures: u64,
    /// Total lifetime successes recorded against this worker.
    pub total_successes: u64,
    /// Total circuit-open transitions triggered for this worker.
    pub circuit_opens: u64,
}

impl WorkerSnapshot {
    /// Active request load ratio in `0.0..=1.0`.
    pub fn load_ratio(&self) -> f64 {
        if self.max_active_requests == 0 {
            1.0
        } else {
            (self.active_requests as f64) / (self.max_active_requests as f64)
        }
    }

    /// KV pool utilization ratio in `0.0..=1.0`.
    pub fn kv_utilization(&self) -> f64 {
        if self.kv_blocks_total == 0 {
            1.0
        } else {
            (self.kv_blocks_used as f64) / (self.kv_blocks_total as f64)
        }
    }
}

/// Registry and circuit-breaker state machine tracking all prefill and decode workers.
#[derive(Debug, Clone)]
pub struct WorkerHealthTracker {
    config: HealthConfig,
    workers: BTreeMap<String, WorkerSnapshot>,
}

impl WorkerHealthTracker {
    /// Creates a new tracker using `config`.
    pub fn new(config: HealthConfig) -> Self {
        Self {
            config,
            workers: BTreeMap::new(),
        }
    }

    /// Borrows the active health configuration.
    pub fn config(&self) -> HealthConfig {
        self.config
    }

    /// Registers (or replaces) a worker starting in [`HealthState::Healthy`].
    pub fn register_worker(
        &mut self,
        worker_id: impl Into<String>,
        role: WorkerRole,
        max_active_requests: usize,
        kv_blocks_total: usize,
        now_ms: u64,
    ) {
        let id = worker_id.into();
        self.workers.insert(
            id.clone(),
            WorkerSnapshot {
                worker_id: id,
                role,
                state: HealthState::Healthy,
                active_requests: 0,
                max_active_requests: max_active_requests.max(1),
                kv_blocks_used: 0,
                kv_blocks_total: kv_blocks_total.max(1),
                ewma_latency_ms: 0.0,
                last_heartbeat_ms: now_ms,
                total_failures: 0,
                total_successes: 0,
                circuit_opens: 0,
            },
        );
    }

    /// Updates a worker's heartbeat timestamp and live KV/load counters.
    pub fn record_heartbeat(
        &mut self,
        worker_id: &str,
        now_ms: u64,
        active_requests: usize,
        kv_blocks_used: usize,
    ) {
        if let Some(w) = self.workers.get_mut(worker_id) {
            w.last_heartbeat_ms = now_ms;
            w.active_requests = active_requests;
            w.kv_blocks_used = kv_blocks_used;
        }
    }

    /// Updates only a worker's active request count and KV usage (without refreshing heartbeat).
    pub fn update_load(&mut self, worker_id: &str, active_requests: usize, kv_blocks_used: usize) {
        if let Some(w) = self.workers.get_mut(worker_id) {
            w.active_requests = active_requests;
            w.kv_blocks_used = kv_blocks_used;
        }
    }

    /// Records a successful request completion, closing any half-open/degraded circuit and updating EWMA.
    pub fn record_success(&mut self, worker_id: &str, latency_ms: f64, now_ms: u64) {
        if let Some(w) = self.workers.get_mut(worker_id) {
            w.state = HealthState::Healthy;
            w.last_heartbeat_ms = now_ms;
            w.total_successes += 1;
            if w.ewma_latency_ms == 0.0 {
                w.ewma_latency_ms = latency_ms.max(0.0);
            } else {
                let a = self.config.ewma_alpha.clamp(0.01, 1.0);
                w.ewma_latency_ms = a * latency_ms.max(0.0) + (1.0 - a) * w.ewma_latency_ms;
            }
        }
    }

    /// Records a retryable/worker failure and advances the circuit breaker state machine.
    pub fn record_failure(&mut self, worker_id: &str, now_ms: u64) {
        if let Some(w) = self.workers.get_mut(worker_id) {
            w.total_failures += 1;
            let threshold = self.config.failure_threshold.max(1);
            match w.state {
                HealthState::Healthy => {
                    if threshold <= 1 {
                        w.state = HealthState::OpenCircuit {
                            reopen_at_ms: now_ms.saturating_add(self.config.cooldown_ms),
                        };
                        w.circuit_opens += 1;
                    } else {
                        w.state = HealthState::Degraded {
                            consecutive_failures: 1,
                        };
                    }
                }
                HealthState::Degraded {
                    consecutive_failures,
                } => {
                    let next = consecutive_failures.saturating_add(1);
                    if next >= threshold {
                        w.state = HealthState::OpenCircuit {
                            reopen_at_ms: now_ms.saturating_add(self.config.cooldown_ms),
                        };
                        w.circuit_opens += 1;
                    } else {
                        w.state = HealthState::Degraded {
                            consecutive_failures: next,
                        };
                    }
                }
                HealthState::HalfOpen | HealthState::OpenCircuit { .. } => {
                    // Half-open probe failed -> immediately re-open circuit for another cooldown.
                    w.state = HealthState::OpenCircuit {
                        reopen_at_ms: now_ms.saturating_add(self.config.cooldown_ms),
                    };
                    w.circuit_opens += 1;
                }
            }
        }
    }

    /// Advances any expired [`HealthState::OpenCircuit`] workers to [`HealthState::HalfOpen`].
    pub fn refresh_circuits(&mut self, now_ms: u64) {
        for w in self.workers.values_mut() {
            if let HealthState::OpenCircuit { reopen_at_ms } = w.state
                && now_ms >= reopen_at_ms
            {
                w.state = HealthState::HalfOpen;
            }
        }
    }

    /// Returns `true` if `worker_id` is alive (heartbeat fresh), circuit closed/half-open,
    /// and strictly below active-request and KV-utilization load-shedding caps.
    pub fn is_eligible(&mut self, worker_id: &str, now_ms: u64) -> bool {
        self.refresh_circuits(now_ms);
        let Some(w) = self.workers.get(worker_id) else {
            return false;
        };
        self.snapshot_is_eligible(w, now_ms)
    }

    /// Lists all eligible workers matching `role` in deterministic sorted `worker_id` order.
    pub fn eligible_workers(&mut self, role: WorkerRole, now_ms: u64) -> Vec<WorkerSnapshot> {
        self.refresh_circuits(now_ms);
        self.workers
            .values()
            .filter(|w| w.role == role && self.snapshot_is_eligible(w, now_ms))
            .cloned()
            .collect()
    }

    /// Looks up a single worker's current snapshot.
    pub fn snapshot(&self, worker_id: &str) -> Option<&WorkerSnapshot> {
        self.workers.get(worker_id)
    }

    /// Returns snapshots for every registered worker matching `role`.
    pub fn all_workers(&self, role: WorkerRole) -> Vec<WorkerSnapshot> {
        self.workers
            .values()
            .filter(|w| w.role == role)
            .cloned()
            .collect()
    }

    fn snapshot_is_eligible(&self, w: &WorkerSnapshot, now_ms: u64) -> bool {
        let heartbeat_age = now_ms.saturating_sub(w.last_heartbeat_ms);
        if heartbeat_age > self.config.heartbeat_timeout_ms {
            return false;
        }
        if matches!(w.state, HealthState::OpenCircuit { .. }) {
            return false;
        }
        if w.active_requests >= w.max_active_requests {
            return false;
        }
        if w.kv_utilization() > self.config.max_kv_utilization {
            return false;
        }
        true
    }
}
