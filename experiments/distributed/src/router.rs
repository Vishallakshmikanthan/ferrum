//! Cache-aware prefix router, bounded exponential-backoff retries, tenant-isolated
//! idempotency ledger, and live loopback disaggregated coordinator (P10-T02).

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use ferrum_engine::SamplingParams;
use ferrum_kv::{PrefixBlockKey, PrefixNamespace};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::health::{HealthConfig, HealthState, WorkerHealthTracker, WorkerRole, WorkerSnapshot};
use crate::kv_codec::bytes_to_hex;
use crate::protocol::{
    CancellationFlag, DistributedError, DistributedResult, ModelIdentity, TransferAck,
};
use crate::worker::{
    CpuDecodeWorker, CpuPrefillWorker, DecodeOutput, DecodeWorker, DisaggregatedTimings,
    PrefillRequest, PrefillWorker, TcpKvTransferClient,
};

/// Worker selection policy used by [`CacheAwareRouter`] and the P10-T02 simulator.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum RoutingPolicy {
    /// Stateless round-robin across eligible workers (baseline).
    RoundRobin,
    /// Pick eligible worker with lowest combined active-request load + KV utilization.
    LeastLoaded,
    /// Score each eligible worker by tenant-scoped prefix hit ratio minus load & KV pressure.
    CacheAware {
        /// Weight rewarding matched full prefix blocks (`matched_blocks / total_full_blocks`).
        hit_weight: f64,
        /// Penalty weight for active-request load ratio (`active / max_active`).
        load_weight: f64,
        /// Penalty weight for KV block utilization (`kv_used / kv_total`).
        kv_pressure_weight: f64,
    },
}

impl RoutingPolicy {
    /// Default cache-aware weights balancing prefix affinity against hotspot overload.
    pub fn default_cache_aware() -> Self {
        Self::CacheAware {
            hit_weight: 2.0,
            load_weight: 1.0,
            kv_pressure_weight: 1.0,
        }
    }
}

/// Bounded retry policy with deterministic capped exponential backoff.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetryPolicy {
    /// Hard cap on total attempts (`>= 1`; e.g., `3` = 1 initial + up to 2 failover retries).
    pub max_attempts: u32,
    /// Initial backoff delay before retry #1 in milliseconds.
    pub base_backoff_ms: u64,
    /// Upper cap on backoff delay in milliseconds.
    pub max_backoff_ms: u64,
}

impl Default for RetryPolicy {
    fn default() -> Self {
        Self {
            max_attempts: 3,
            base_backoff_ms: 10,
            max_backoff_ms: 200,
        }
    }
}

impl RetryPolicy {
    /// Computes deterministic exponential backoff `min(max_backoff_ms, base * 2^(attempt-1))`
    /// where `failed_attempt` is 1-indexed (`1` = first failure).
    pub fn backoff_ms(&self, failed_attempt: u32) -> u64 {
        let shift = failed_attempt.saturating_sub(1).min(20);
        let mult = 1u64.checked_shl(shift).unwrap_or(u64::MAX);
        self.base_backoff_ms
            .saturating_mul(mult)
            .min(self.max_backoff_ms)
    }
}

/// Tenant-scoped router-side prefix residency index mapping `(PrefixNamespace, block_hash)`
/// to the set of prefill worker IDs known to have cached that full block.
///
/// Strictly isolates tenants: Tenant B's `PrefixNamespace` produces distinct `PrefixBlockKey`
/// hashes and exact-scope lookups from Tenant A even for identical token arrays.
#[derive(Debug, Default, Clone)]
pub struct ClusterPrefixIndex {
    /// Keyed by `(PrefixNamespace, block_size, block_hash_u64)` -> set of worker IDs.
    entries: HashMap<(PrefixNamespace, usize, u64), BTreeSet<String>>,
    /// Reverse index per worker for O(cached_blocks) invalidation on worker eviction/reset.
    worker_keys: HashMap<String, Vec<(PrefixNamespace, usize, u64)>>,
}

impl ClusterPrefixIndex {
    /// Records every full prefix block of `prompt_tokens` as resident on `worker_id`.
    pub fn record_prefill_blocks(
        &mut self,
        worker_id: &str,
        namespace: &PrefixNamespace,
        block_size: usize,
        prompt_tokens: &[u32],
    ) -> DistributedResult<usize> {
        let full_blocks = prompt_tokens.len().saturating_sub(1) / block_size.max(1);
        let mut recorded = 0usize;
        for blk_idx in 0..full_blocks {
            let end = (blk_idx + 1) * block_size;
            let key = PrefixBlockKey::new(namespace.clone(), block_size, &prompt_tokens[..end])?;
            let index_key = (namespace.clone(), block_size, key.hash_u64());
            let inserted = self
                .entries
                .entry(index_key.clone())
                .or_default()
                .insert(worker_id.to_string());
            if inserted {
                self.worker_keys
                    .entry(worker_id.to_string())
                    .or_default()
                    .push(index_key);
                recorded += 1;
            }
        }
        Ok(recorded)
    }

    /// Counts the longest contiguous full-block prefix match cached on `worker_id`
    /// strictly inside `namespace` (zero cross-tenant hits).
    pub fn matched_full_blocks(
        &self,
        worker_id: &str,
        namespace: &PrefixNamespace,
        block_size: usize,
        prompt_tokens: &[u32],
    ) -> DistributedResult<usize> {
        if block_size == 0 || prompt_tokens.len() <= block_size {
            return Ok(0);
        }
        let max_blocks = prompt_tokens.len().saturating_sub(1) / block_size;
        let mut matched = 0usize;
        for blk_idx in 0..max_blocks {
            let end = (blk_idx + 1) * block_size;
            let key = PrefixBlockKey::new(namespace.clone(), block_size, &prompt_tokens[..end])?;
            let index_key = (namespace.clone(), block_size, key.hash_u64());
            let hit = self
                .entries
                .get(&index_key)
                .is_some_and(|workers| workers.contains(worker_id));
            if hit {
                matched += 1;
            } else {
                break;
            }
        }
        Ok(matched)
    }

    /// Clears all cached prefix hints attributed to `worker_id` (e.g. after worker restart).
    pub fn invalidate_worker(&mut self, worker_id: &str) {
        if let Some(keys) = self.worker_keys.remove(worker_id) {
            for k in keys {
                if let Some(set) = self.entries.get_mut(&k) {
                    set.remove(worker_id);
                    if set.is_empty() {
                        self.entries.remove(&k);
                    }
                }
            }
        }
    }
}

/// Deterministic request fingerprint binding an idempotency key to exact tenant,
/// prompt tokens, and sampling settings so accidental key reuse with different inputs fails closed.
pub fn compute_request_fingerprint(
    tenant_id: &str,
    prompt_tokens: &[u32],
    sampling: &SamplingParams,
) -> String {
    let mut hasher = Sha256::new();
    hasher.update((tenant_id.len() as u64).to_le_bytes());
    hasher.update(tenant_id.as_bytes());
    hasher.update((prompt_tokens.len() as u64).to_le_bytes());
    for &tok in prompt_tokens {
        hasher.update(tok.to_le_bytes());
    }
    hasher.update(sampling.temperature.to_bits().to_le_bytes());
    hasher.update((sampling.top_k as u64).to_le_bytes());
    hasher.update(sampling.top_p.to_bits().to_le_bytes());
    hasher.update(sampling.seed.to_le_bytes());
    hasher.update((sampling.max_new_tokens as u64).to_le_bytes());
    for &eos in &sampling.eos_token_ids {
        hasher.update(eos.to_le_bytes());
    }
    bytes_to_hex(&hasher.finalize())
}

/// End-to-end result of one routed disaggregated request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DisaggregatedResponse {
    /// Request identifier.
    pub request_id: String,
    /// Caller idempotency key.
    pub idempotency_key: String,
    /// Prefill worker that ran prompt prefill.
    pub prefill_worker_id: String,
    /// Decode worker that imported KV and generated output tokens.
    pub decode_worker_id: String,
    /// Total decode transfer attempts performed (`1` = no retries).
    pub decode_attempts: u32,
    /// `true` when this response was served from [`IdempotencyLedger`] without re-running inference.
    pub served_from_idempotency_cache: bool,
    /// Prompt tokens matched in the prefill worker's prefix cache.
    pub prefix_matched_tokens: usize,
    /// Complete generated token IDs.
    pub generated_tokens: Vec<u32>,
    /// Final stop reason.
    pub stop_reason: ferrum_engine::StopReason,
    /// Stage latency breakdown.
    pub timings: DisaggregatedTimings,
}

#[derive(Debug, Clone)]
struct IdempotencyEntry<T> {
    fingerprint: String,
    recorded_at_ms: u64,
    value: T,
}

/// Bounded TTL idempotency ledger keyed by `(tenant_id, idempotency_key)`.
#[derive(Debug, Clone)]
pub struct IdempotencyLedger<T: Clone> {
    max_entries: usize,
    ttl_ms: u64,
    entries: HashMap<(String, String), IdempotencyEntry<T>>,
    insertion_order: VecDeque<(String, String)>,
    dedup_hits: u64,
    conflicts_rejected: u64,
}

impl<T: Clone> IdempotencyLedger<T> {
    /// Creates a bounded ledger retaining at most `max_entries` entries for `ttl_ms`.
    pub fn new(max_entries: usize, ttl_ms: u64) -> Self {
        Self {
            max_entries: max_entries.max(1),
            ttl_ms,
            entries: HashMap::new(),
            insertion_order: VecDeque::new(),
            dedup_hits: 0,
            conflicts_rejected: 0,
        }
    }

    /// Checks whether `(tenant_id, key)` already completed; returns `Ok(Some(value))` on
    /// exact fingerprint match, `Err(IdempotencyConflict)` on fingerprint mismatch, or `Ok(None)`.
    pub fn lookup(
        &mut self,
        tenant_id: &str,
        key: &str,
        fingerprint: &str,
        now_ms: u64,
    ) -> DistributedResult<Option<T>> {
        self.evict_expired(now_ms);
        let composite = (tenant_id.to_string(), key.to_string());
        if let Some(entry) = self.entries.get(&composite) {
            if entry.fingerprint != fingerprint {
                self.conflicts_rejected += 1;
                return Err(DistributedError::IdempotencyConflict {
                    key: key.to_string(),
                });
            }
            self.dedup_hits += 1;
            return Ok(Some(entry.value.clone()));
        }
        Ok(None)
    }

    /// Commits a completed outcome under `(tenant_id, key)`, evicting oldest entries if full.
    pub fn record(
        &mut self,
        tenant_id: &str,
        key: &str,
        fingerprint: String,
        value: T,
        now_ms: u64,
    ) {
        self.evict_expired(now_ms);
        let composite = (tenant_id.to_string(), key.to_string());
        if !self.entries.contains_key(&composite) {
            while self.entries.len() >= self.max_entries {
                if let Some(oldest) = self.insertion_order.pop_front() {
                    self.entries.remove(&oldest);
                } else {
                    break;
                }
            }
            self.insertion_order.push_back(composite.clone());
        }
        self.entries.insert(
            composite,
            IdempotencyEntry {
                fingerprint,
                recorded_at_ms: now_ms,
                value,
            },
        );
    }

    /// Total duplicate retries satisfied from cache.
    pub fn dedup_hits(&self) -> u64 {
        self.dedup_hits
    }

    /// Total key conflicts rejected fail-closed.
    pub fn conflicts_rejected(&self) -> u64 {
        self.conflicts_rejected
    }

    /// Number of currently stored entries.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when no entries are stored.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn evict_expired(&mut self, now_ms: u64) {
        while let Some(front) = self.insertion_order.front() {
            let expired = self
                .entries
                .get(front)
                .is_none_or(|e| now_ms.saturating_sub(e.recorded_at_ms) > self.ttl_ms);
            if expired {
                if let Some(k) = self.insertion_order.pop_front() {
                    self.entries.remove(&k);
                }
            } else {
                break;
            }
        }
    }
}

/// Decision trace returned by [`CacheAwareRouter::select_prefill_worker`].
#[derive(Debug, Clone, PartialEq)]
pub struct PrefillRouteDecision {
    /// Selected prefill worker identifier.
    pub worker_id: String,
    /// Estimated matched full prefix blocks on the selected worker.
    pub estimated_matched_blocks: usize,
    /// Computed routing score (higher is better for `CacheAware`).
    pub score: f64,
}

/// Stateless-policy + stateful-prefix-index router shared by both the live loopback
/// coordinator and the discrete-event simulator.
#[derive(Debug, Clone)]
pub struct CacheAwareRouter {
    policy: RoutingPolicy,
    health: WorkerHealthTracker,
    prefix_index: ClusterPrefixIndex,
    prefill_rr_cursor: usize,
    decode_rr_cursor: usize,
}

impl CacheAwareRouter {
    /// Constructs a new router with `policy` and `health_config`.
    pub fn new(policy: RoutingPolicy, health_config: HealthConfig) -> Self {
        Self {
            policy,
            health: WorkerHealthTracker::new(health_config),
            prefix_index: ClusterPrefixIndex::default(),
            prefill_rr_cursor: 0,
            decode_rr_cursor: 0,
        }
    }

    /// Active routing policy.
    pub fn policy(&self) -> RoutingPolicy {
        self.policy
    }

    /// Mutable access to the health tracker.
    pub fn health_mut(&mut self) -> &mut WorkerHealthTracker {
        &mut self.health
    }

    /// Read-only access to the health tracker.
    pub fn health(&self) -> &WorkerHealthTracker {
        &self.health
    }

    /// Mutable access to the tenant-scoped prefix residency index.
    pub fn prefix_index_mut(&mut self) -> &mut ClusterPrefixIndex {
        &mut self.prefix_index
    }

    /// Selects the best eligible prefill worker according to `self.policy`, excluding any
    /// worker IDs in `exclude_workers` (already attempted during retry failover).
    pub fn select_prefill_worker(
        &mut self,
        namespace: &PrefixNamespace,
        block_size: usize,
        prompt_tokens: &[u32],
        exclude_workers: &BTreeSet<String>,
        now_ms: u64,
    ) -> DistributedResult<PrefillRouteDecision> {
        let candidates: Vec<WorkerSnapshot> = self
            .health
            .eligible_workers(WorkerRole::Prefill, now_ms)
            .into_iter()
            .filter(|w| !exclude_workers.contains(&w.worker_id))
            .collect();

        if candidates.is_empty() {
            return Err(DistributedError::NoHealthyWorker {
                role: "prefill".to_string(),
                reason: "all prefill workers are unhealthy, excluded, or above load/KV cap"
                    .to_string(),
            });
        }

        let total_full_blocks = (prompt_tokens.len().saturating_sub(1) / block_size.max(1)).max(1);

        match self.policy {
            RoutingPolicy::RoundRobin => {
                let idx = self.prefill_rr_cursor % candidates.len();
                self.prefill_rr_cursor = self.prefill_rr_cursor.wrapping_add(1);
                let chosen = &candidates[idx];
                let matched = self.prefix_index.matched_full_blocks(
                    &chosen.worker_id,
                    namespace,
                    block_size,
                    prompt_tokens,
                )?;
                Ok(PrefillRouteDecision {
                    worker_id: chosen.worker_id.clone(),
                    estimated_matched_blocks: matched,
                    score: 0.0,
                })
            }
            RoutingPolicy::LeastLoaded => {
                let n = candidates.len();
                let start = self.prefill_rr_cursor % n;
                self.prefill_rr_cursor = self.prefill_rr_cursor.wrapping_add(1);
                let mut best: Option<(f64, usize, String)> = None;
                for offset in 0..n {
                    let w = &candidates[(start + offset) % n];
                    let degraded_pen = degraded_penalty(w.state);
                    let score = -(w.load_ratio() + w.kv_utilization() + degraded_pen);
                    let matched = self.prefix_index.matched_full_blocks(
                        &w.worker_id,
                        namespace,
                        block_size,
                        prompt_tokens,
                    )?;
                    let replace = match &best {
                        None => true,
                        Some((best_s, _, _)) => score > *best_s + 1e-12,
                    };
                    if replace {
                        best = Some((score, matched, w.worker_id.clone()));
                    }
                }
                let (score, matched, worker_id) = best.expect("non-empty candidates");
                Ok(PrefillRouteDecision {
                    worker_id,
                    estimated_matched_blocks: matched,
                    score,
                })
            }
            RoutingPolicy::CacheAware {
                hit_weight,
                load_weight,
                kv_pressure_weight,
            } => {
                let n = candidates.len();
                let start = self.prefill_rr_cursor % n;
                self.prefill_rr_cursor = self.prefill_rr_cursor.wrapping_add(1);
                let mut best: Option<(f64, usize, String)> = None;
                for offset in 0..n {
                    let w = &candidates[(start + offset) % n];
                    let matched = self.prefix_index.matched_full_blocks(
                        &w.worker_id,
                        namespace,
                        block_size,
                        prompt_tokens,
                    )?;
                    let hit_ratio = (matched as f64) / (total_full_blocks as f64);
                    let degraded_pen = degraded_penalty(w.state);
                    let score = hit_weight * hit_ratio
                        - load_weight * w.load_ratio()
                        - kv_pressure_weight * w.kv_utilization()
                        - degraded_pen;
                    let replace = match &best {
                        None => true,
                        Some((best_s, _, _)) => score > *best_s + 1e-12,
                    };
                    if replace {
                        best = Some((score, matched, w.worker_id.clone()));
                    }
                }
                let (score, matched, worker_id) = best.expect("non-empty candidates");
                Ok(PrefillRouteDecision {
                    worker_id,
                    estimated_matched_blocks: matched,
                    score,
                })
            }
        }
    }

    /// Selects the best eligible decode worker (least-loaded / RR) excluding failed peers.
    pub fn select_decode_worker(
        &mut self,
        exclude_workers: &BTreeSet<String>,
        now_ms: u64,
    ) -> DistributedResult<String> {
        let candidates: Vec<WorkerSnapshot> = self
            .health
            .eligible_workers(WorkerRole::Decode, now_ms)
            .into_iter()
            .filter(|w| !exclude_workers.contains(&w.worker_id))
            .collect();

        if candidates.is_empty() {
            return Err(DistributedError::NoHealthyWorker {
                role: "decode".to_string(),
                reason: "all decode workers are unhealthy, excluded, or above load/KV cap"
                    .to_string(),
            });
        }

        match self.policy {
            RoutingPolicy::RoundRobin => {
                let idx = self.decode_rr_cursor % candidates.len();
                self.decode_rr_cursor = self.decode_rr_cursor.wrapping_add(1);
                Ok(candidates[idx].worker_id.clone())
            }
            RoutingPolicy::LeastLoaded | RoutingPolicy::CacheAware { .. } => {
                let n = candidates.len();
                let start = self.decode_rr_cursor % n;
                self.decode_rr_cursor = self.decode_rr_cursor.wrapping_add(1);
                let mut best: Option<(f64, String)> = None;
                for offset in 0..n {
                    let w = &candidates[(start + offset) % n];
                    let score = -(w.load_ratio() + w.kv_utilization() + degraded_penalty(w.state));
                    let replace = match &best {
                        None => true,
                        Some((best_s, _)) => score > *best_s + 1e-12,
                    };
                    if replace {
                        best = Some((score, w.worker_id.clone()));
                    }
                }
                Ok(best.expect("non-empty candidates").1)
            }
        }
    }
}

fn degraded_penalty(state: HealthState) -> f64 {
    match state {
        HealthState::Healthy => 0.0,
        HealthState::Degraded {
            consecutive_failures,
        } => 0.5 * (consecutive_failures as f64),
        HealthState::HalfOpen => 0.25,
        HealthState::OpenCircuit { .. } => 100.0,
    }
}

/// Registered loopback TCP decode worker endpoint managed by [`DisaggregatedCoordinator`].
#[derive(Debug, Clone)]
pub struct DecodeEndpoint {
    /// Stable worker identifier.
    pub worker_id: String,
    /// Loopback TCP address accepting KV handoffs.
    pub tcp_addr: SocketAddr,
    /// In-process handle to invoke `run_decode` after TCP import succeeds.
    pub worker: Arc<CpuDecodeWorker>,
}

/// Live coordinator routing requests across real `CpuPrefillWorker`s and loopback TCP
/// `TcpDecodeServer`s with health tracking, bounded retries, and idempotency.
#[derive(Debug)]
pub struct DisaggregatedCoordinator {
    identity: ModelIdentity,
    retry_policy: RetryPolicy,
    tcp_client: TcpKvTransferClient,
    started_at: Instant,
    prefill_workers: BTreeMap<String, Arc<CpuPrefillWorker>>,
    decode_endpoints: BTreeMap<String, DecodeEndpoint>,
    state: Mutex<CoordinatorState>,
}

#[derive(Debug)]
struct CoordinatorState {
    router: CacheAwareRouter,
    idempotency: IdempotencyLedger<DisaggregatedResponse>,
}

impl DisaggregatedCoordinator {
    /// Builds a live disaggregated coordinator over `prefill_workers` and `decode_endpoints`.
    pub fn new(
        identity: ModelIdentity,
        policy: RoutingPolicy,
        health_config: HealthConfig,
        retry_policy: RetryPolicy,
        prefill_workers: Vec<Arc<CpuPrefillWorker>>,
        decode_endpoints: Vec<DecodeEndpoint>,
    ) -> Self {
        let mut router = CacheAwareRouter::new(policy, health_config);
        let mut prefill_map = BTreeMap::new();
        for pw in prefill_workers {
            let stats = pw.kv_stats();
            let id = pw.worker_id().to_string();
            router.health_mut().register_worker(
                id.clone(),
                WorkerRole::Prefill,
                8,
                stats.total_blocks,
                0,
            );
            prefill_map.insert(id, pw);
        }
        let mut decode_map = BTreeMap::new();
        for de in decode_endpoints {
            let stats = de.worker.kv_stats();
            router.health_mut().register_worker(
                de.worker_id.clone(),
                WorkerRole::Decode,
                8,
                stats.total_blocks,
                0,
            );
            decode_map.insert(de.worker_id.clone(), de);
        }

        Self {
            identity,
            retry_policy,
            tcp_client: TcpKvTransferClient::default(),
            started_at: Instant::now(),
            prefill_workers: prefill_map,
            decode_endpoints: decode_map,
            state: Mutex::new(CoordinatorState {
                router,
                idempotency: IdempotencyLedger::new(1024, 60_000),
            }),
        }
    }

    /// Executes one full disaggregated request:
    /// 1. Idempotency lookup (deduplicates retries, rejects fingerprint conflicts).
    /// 2. Cache-aware prefill worker selection & prefill execution.
    /// 3. Bounded retry loop over healthy loopback TCP decode endpoints (retrying ONLY retryable errors).
    /// 4. Decode execution, health/prefix bookkeeping, and idempotency commit.
    pub async fn execute(
        &self,
        req: PrefillRequest,
        cancel: &CancellationFlag,
    ) -> DistributedResult<DisaggregatedResponse> {
        cancel.check("coordinator_start")?;
        let t_total = Instant::now();
        let now_ms = self.now_ms();
        let fingerprint =
            compute_request_fingerprint(&req.tenant_id, &req.prompt_tokens, &req.sampling);

        // Step 1: Idempotency check (strictly per-tenant + payload fingerprint).
        {
            let mut st = self.state.lock().expect("coordinator mutex poisoned");
            if let Some(mut cached) =
                st.idempotency
                    .lookup(&req.tenant_id, &req.idempotency_key, &fingerprint, now_ms)?
            {
                cached.served_from_idempotency_cache = true;
                return Ok(cached);
            }
        }

        // Step 2: Refresh live heartbeats and select prefill worker via CacheAwareRouter.
        let ns = self.identity.prefix_namespace(req.tenant_id.clone())?;
        let prefill_id = {
            let mut st = self.state.lock().expect("coordinator mutex poisoned");
            for (id, pw) in &self.prefill_workers {
                let s = pw.kv_stats();
                st.router
                    .health_mut()
                    .record_heartbeat(id, now_ms, 0, s.allocated_blocks);
            }
            for (id, de) in &self.decode_endpoints {
                let s = de.worker.kv_stats();
                st.router.health_mut().record_heartbeat(
                    id,
                    now_ms,
                    s.active_sessions,
                    s.allocated_blocks,
                );
            }
            let decision = st.router.select_prefill_worker(
                &ns,
                self.identity.geometry.block_size,
                &req.prompt_tokens,
                &BTreeSet::new(),
                now_ms,
            )?;
            decision.worker_id
        };

        let prefill_worker = self.prefill_workers.get(&prefill_id).ok_or_else(|| {
            DistributedError::NoHealthyWorker {
                role: "prefill".to_string(),
                reason: format!("unknown prefill worker `{prefill_id}`"),
            }
        })?;

        let artifact = match prefill_worker.run_prefill(&req, cancel) {
            Ok(art) => {
                let mut st = self.state.lock().expect("coordinator mutex poisoned");
                let ts = self.now_ms();
                st.router
                    .health_mut()
                    .record_success(&prefill_id, art.prefill_ms, ts);
                let _ = st.router.prefix_index_mut().record_prefill_blocks(
                    &prefill_id,
                    &ns,
                    self.identity.geometry.block_size,
                    &req.prompt_tokens,
                );
                art
            }
            Err(err) => {
                if err.is_retryable() {
                    let mut st = self.state.lock().expect("coordinator mutex poisoned");
                    st.router
                        .health_mut()
                        .record_failure(&prefill_id, self.now_ms());
                }
                return Err(err);
            }
        };

        // Step 3: Bounded retry loop transferring KV over loopback TCP to healthy decode workers.
        let max_attempts = self.retry_policy.max_attempts.max(1);
        let mut tried_decode: BTreeSet<String> = BTreeSet::new();
        let mut last_err: Option<DistributedError> = None;

        for attempt in 1..=max_attempts {
            cancel.check("coordinator_before_decode_attempt")?;
            let now_ms = self.now_ms();
            let decode_id = {
                let mut st = self.state.lock().expect("coordinator mutex poisoned");
                match st.router.select_decode_worker(&tried_decode, now_ms) {
                    Ok(id) => id,
                    Err(err) => {
                        return Err(last_err.unwrap_or(err));
                    }
                }
            };
            tried_decode.insert(decode_id.clone());

            let endpoint = match self.decode_endpoints.get(&decode_id) {
                Some(ep) => ep.clone(),
                None => continue,
            };

            match self
                .tcp_client
                .send_kv(endpoint.tcp_addr, &artifact, cancel)
                .await
            {
                Ok((ack, transfer_ms)) => {
                    let session_id = match ack {
                        TransferAck::Accepted { session_id, .. } => session_id,
                        TransferAck::DuplicateCached {
                            existing_session_id,
                            ..
                        } => existing_session_id,
                        TransferAck::Rejected { code, message } => {
                            let err = DistributedError::Rejected { code, message };
                            if !err.is_retryable() {
                                return Err(err);
                            }
                            last_err = Some(err);
                            continue;
                        }
                        TransferAck::Ready { .. } => {
                            return Err(DistributedError::InvalidFrame {
                                message: "unexpected Ready ack as final reply".to_string(),
                            });
                        }
                    };

                    let decode_out: DecodeOutput =
                        endpoint
                            .worker
                            .run_decode(&session_id, &req.sampling, cancel)?;

                    let total_ms = t_total.elapsed().as_secs_f64() * 1_000.0;
                    let response = DisaggregatedResponse {
                        request_id: req.request_id.clone(),
                        idempotency_key: req.idempotency_key.clone(),
                        prefill_worker_id: prefill_id.clone(),
                        decode_worker_id: decode_id.clone(),
                        decode_attempts: attempt,
                        served_from_idempotency_cache: false,
                        prefix_matched_tokens: artifact.prefix_matched_tokens,
                        generated_tokens: decode_out.generated_tokens,
                        stop_reason: decode_out.stop_reason,
                        timings: DisaggregatedTimings {
                            prefill_ms: artifact.prefill_ms,
                            transfer_ms,
                            decode_ms: decode_out.decode_ms,
                            total_ms,
                            payload_bytes: artifact.metadata.payload_bytes,
                        },
                    };

                    let mut st = self.state.lock().expect("coordinator mutex poisoned");
                    let ts = self.now_ms();
                    st.router.health_mut().record_success(
                        &decode_id,
                        transfer_ms + decode_out.decode_ms,
                        ts,
                    );
                    st.idempotency.record(
                        &req.tenant_id,
                        &req.idempotency_key,
                        fingerprint,
                        response.clone(),
                        ts,
                    );
                    return Ok(response);
                }
                Err(err) => {
                    if !err.is_retryable() {
                        // Fail fast on deterministic protocol/model/cancel errors (attempt 1!).
                        return Err(err);
                    }
                    {
                        let mut st = self.state.lock().expect("coordinator mutex poisoned");
                        st.router
                            .health_mut()
                            .record_failure(&decode_id, self.now_ms());
                    }
                    last_err = Some(err);
                    if attempt < max_attempts {
                        let backoff = self.retry_policy.backoff_ms(attempt);
                        if backoff > 0 {
                            tokio::time::sleep(Duration::from_millis(backoff)).await;
                        }
                    }
                }
            }
        }

        Err(
            last_err.unwrap_or_else(|| DistributedError::NoHealthyWorker {
                role: "decode".to_string(),
                reason: "bounded retry attempts exhausted".to_string(),
            }),
        )
    }

    /// Returns a snapshot of worker health for observability and assertions.
    pub fn worker_snapshot(&self, worker_id: &str) -> Option<WorkerSnapshot> {
        let st = self.state.lock().expect("coordinator mutex poisoned");
        st.router.health().snapshot(worker_id).cloned()
    }

    /// Returns `(dedup_hits, conflicts_rejected)` from the idempotency ledger.
    pub fn idempotency_stats(&self) -> (u64, u64) {
        let st = self.state.lock().expect("coordinator mutex poisoned");
        (
            st.idempotency.dedup_hits(),
            st.idempotency.conflicts_rejected(),
        )
    }

    fn now_ms(&self) -> u64 {
        self.started_at.elapsed().as_millis() as u64
    }
}
