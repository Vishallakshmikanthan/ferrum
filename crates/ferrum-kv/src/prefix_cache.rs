//! Tenant-scoped Automatic Prefix Cache (APC) with exact token-prefix verification on
//! hash collisions, O(log N) LRU eviction of unreferenced (`ref_count == 0`) blocks,
//! and structured cache hit metrics.
//!
//! Security and correctness invariants (`IMPLEMENTATION.md` Section 4):
//! - Every prefix key includes `model_revision`, `adapter_id`, `dtype`,
//!   `tokenizer_config_hash`, `block_size`, exact `token_prefix`, and `tenant_id`.
//! - Hash buckets (`HashMap<u64, Vec<CachedEntry>>`) ALWAYS verify exact structural
//!   equality on lookup so hash collisions NEVER return false hits.
//! - Active blocks (`ref_count >= 1`) can NEVER be evicted; only unreferenced
//!   `CachedEvictable` blocks with completed GPU fences are eligible for LRU eviction.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use ferrum_core::{DType, FerrumError, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::allocator::{
    AllocatorStats, AppendPlan, BlockAllocator, BlockHandle, BlockTable, ReleaseOutcome,
    SharedFence,
};

/// Security and compatibility scope isolating prefix cache entries by model, adapter,
/// dtype, tokenizer/config fingerprint, and tenant identity.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PrefixNamespace {
    /// Pinned model revision (e.g., 40-char Git SHA or local directory fingerprint).
    pub model_revision: String,
    /// Optional adapter identifier (`"base"` when no adapter is applied).
    pub adapter_id: String,
    /// KV cache storage precision (`F32`, `F16`, or `Bf16`).
    pub dtype: DType,
    /// Deterministic SHA-256 fingerprint of model `config.json` + tokenizer metadata.
    pub tokenizer_config_hash: String,
    /// Strict tenant isolation scope (cross-tenant matches are forbidden).
    pub tenant_id: String,
}

impl PrefixNamespace {
    /// Constructs and validates a [`PrefixNamespace`].
    pub fn new(
        model_revision: impl Into<String>,
        adapter_id: impl Into<String>,
        dtype: DType,
        tokenizer_config_hash: impl Into<String>,
        tenant_id: impl Into<String>,
    ) -> Result<Self> {
        let ns = Self {
            model_revision: model_revision.into(),
            adapter_id: adapter_id.into(),
            dtype,
            tokenizer_config_hash: tokenizer_config_hash.into(),
            tenant_id: tenant_id.into(),
        };
        ns.validate()?;
        Ok(ns)
    }

    /// Validates that no namespace identifier is empty or whitespace-only and dtype is valid.
    pub fn validate(&self) -> Result<()> {
        for (field, val) in [
            ("model_revision", self.model_revision.as_str()),
            ("adapter_id", self.adapter_id.as_str()),
            ("tokenizer_config_hash", self.tokenizer_config_hash.as_str()),
            ("tenant_id", self.tenant_id.as_str()),
        ] {
            if val.trim().is_empty() {
                return Err(FerrumError::invalid_input(format!(
                    "PrefixNamespace `{field}` must not be empty"
                )));
            }
        }
        if !matches!(self.dtype, DType::F32 | DType::F16 | DType::Bf16) {
            return Err(FerrumError::Unsupported {
                feature: format!("PrefixNamespace dtype {}", self.dtype),
            });
        }
        Ok(())
    }

    /// Returns a cloned namespace scoped to a different `tenant_id`.
    pub fn with_tenant(&self, tenant_id: impl Into<String>) -> Result<Self> {
        let mut cloned = self.clone();
        cloned.tenant_id = tenant_id.into();
        cloned.validate()?;
        Ok(cloned)
    }

    /// Computes a deterministic SHA-256 lowercase hex fingerprint over arbitrary byte slices
    /// (for example, serialized `config.json` + tokenizer vocabulary metadata).
    pub fn fingerprint_bytes(parts: &[&[u8]]) -> String {
        let mut hasher = Sha256::new();
        for part in parts {
            hasher.update((part.len() as u64).to_le_bytes());
            hasher.update(part);
        }
        let digest = hasher.finalize();
        let mut hex = String::with_capacity(digest.len() * 2);
        const HEX: &[u8; 16] = b"0123456789abcdef";
        for &b in &digest {
            hex.push(HEX[(b >> 4) as usize] as char);
            hex.push(HEX[(b & 0x0f) as usize] as char);
        }
        hex
    }
}

/// Exact key identifying one sealed full KV block covering `token_prefix[0..len]`
/// (where `len` is a positive multiple of `block_size`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixBlockKey {
    /// Tenant + model + adapter + dtype + tokenizer/config isolation scope.
    pub namespace: PrefixNamespace,
    /// Block size `B` (included so different block layouts never alias).
    pub block_size: usize,
    /// Exact full token prefix from position `0` through the end of this block.
    pub token_prefix: Arc<[u32]>,
}

impl PrefixBlockKey {
    /// Builds a validated [`PrefixBlockKey`].
    pub fn new(
        namespace: PrefixNamespace,
        block_size: usize,
        token_prefix: &[u32],
    ) -> Result<Self> {
        namespace.validate()?;
        if block_size == 0
            || token_prefix.is_empty()
            || !token_prefix.len().is_multiple_of(block_size)
        {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "PrefixBlockKey requires non-empty token_prefix length ({}) divisible by block_size ({block_size})",
                    token_prefix.len()
                ),
            });
        }
        Ok(Self {
            namespace,
            block_size,
            token_prefix: Arc::from(token_prefix),
        })
    }

    /// Computes a collision-resistant SHA-256 64-bit bucket hash over every field of the key.
    pub fn hash_u64(&self) -> u64 {
        let mut hasher = Sha256::new();
        hash_len_prefixed(&mut hasher, self.namespace.model_revision.as_bytes());
        hash_len_prefixed(&mut hasher, self.namespace.adapter_id.as_bytes());
        hash_len_prefixed(&mut hasher, self.namespace.dtype.name().as_bytes());
        hash_len_prefixed(&mut hasher, self.namespace.tokenizer_config_hash.as_bytes());
        hash_len_prefixed(&mut hasher, self.namespace.tenant_id.as_bytes());
        hasher.update((self.block_size as u64).to_le_bytes());
        hasher.update((self.token_prefix.len() as u64).to_le_bytes());
        for &tok in self.token_prefix.iter() {
            hasher.update(tok.to_le_bytes());
        }
        let digest = hasher.finalize();
        u64::from_le_bytes([
            digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
        ])
    }
}

fn hash_len_prefixed(hasher: &mut Sha256, bytes: &[u8]) {
    hasher.update((bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
}

/// Live prefix cache hit/miss, reuse, eviction, and collision-rejection metrics.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefixCacheMetrics {
    /// Total prompt prefix lookups executed.
    pub lookups: u64,
    /// Total reusable full blocks satisfied from the prefix cache (prefill skipped).
    pub block_hits: u64,
    /// Total reusable full blocks that missed the prefix cache.
    pub block_misses: u64,
    /// Cumulative prompt tokens reused from cached KV blocks.
    pub tokens_reused: u64,
    /// Cumulative prompt tokens evaluated across all lookups.
    pub tokens_total_prompt: u64,
    /// Total cached unreferenced blocks evicted via LRU to satisfy new allocations.
    pub evictions: u64,
    /// Total hash-bucket candidates rejected because exact key/token equality failed.
    pub hash_collisions_rejected: u64,
}

impl PrefixCacheMetrics {
    /// Fraction of reusable prefix blocks satisfied from cache (`0.0..=1.0`).
    pub fn block_hit_rate(&self) -> f64 {
        let total = self.block_hits + self.block_misses;
        if total == 0 {
            0.0
        } else {
            (self.block_hits as f64) / (total as f64)
        }
    }

    /// Fraction of total prompt tokens reused from cache (`0.0..=1.0`).
    pub fn token_hit_rate(&self) -> f64 {
        if self.tokens_total_prompt == 0 {
            0.0
        } else {
            (self.tokens_reused as f64) / (self.tokens_total_prompt as f64)
        }
    }
}

/// Result of matching an incoming prompt against [`PagedKvManager`]'s prefix cache.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixMatchResult {
    /// Sequence [`BlockTable`] pre-populated with all acquired matched full prefix blocks.
    pub block_table: BlockTable,
    /// Number of full prefix blocks reused (`matched_tokens / block_size`).
    pub matched_blocks: usize,
    /// Number of prompt tokens whose K/V states are already resident in `block_table`.
    /// Always strictly `< prompt_tokens.len()` so at least 1 suffix token runs prefill.
    pub matched_tokens: usize,
}

#[derive(Debug, Clone)]
struct CachedEntry {
    key: PrefixBlockKey,
    handle: BlockHandle,
}

/// Unified Paged KV Manager combining [`BlockAllocator`] with a tenant-scoped
/// Automatic Prefix Cache (APC) and O(log N) LRU eviction of unreferenced blocks.
#[derive(Debug)]
pub struct PagedKvManager {
    allocator: BlockAllocator,
    buckets: HashMap<u64, Vec<CachedEntry>>,
    handle_to_bucket: HashMap<BlockHandle, (u64, PrefixBlockKey)>,
    lru_by_tick: BTreeMap<u64, BlockHandle>,
    tick_by_handle: HashMap<BlockHandle, u64>,
    lru_clock: u64,
    metrics: PrefixCacheMetrics,
}

impl PagedKvManager {
    /// Creates a new [`PagedKvManager`] managing `num_blocks` physical blocks of `block_size` tokens.
    pub fn new(num_blocks: usize, block_size: usize) -> Result<Self> {
        let allocator = BlockAllocator::new(num_blocks, block_size)?;
        Ok(Self {
            allocator,
            buckets: HashMap::new(),
            handle_to_bucket: HashMap::new(),
            lru_by_tick: BTreeMap::new(),
            tick_by_handle: HashMap::new(),
            lru_clock: 0,
            metrics: PrefixCacheMetrics::default(),
        })
    }

    /// Tokens per physical block (`B`).
    pub fn block_size(&self) -> usize {
        self.allocator.block_size()
    }

    /// Total physical blocks in the pool.
    pub fn total_blocks(&self) -> usize {
        self.allocator.total_blocks()
    }

    /// Current allocator accounting snapshot.
    pub fn allocator_stats(&self) -> AllocatorStats {
        self.allocator.stats()
    }

    /// Current prefix cache telemetry counters.
    pub fn prefix_metrics(&self) -> PrefixCacheMetrics {
        self.metrics
    }

    /// Number of distinct full blocks currently indexed in the prefix cache (active + evictable).
    pub fn cached_index_entries(&self) -> usize {
        self.handle_to_bucket.len()
    }

    /// Polls pending GPU fences for released blocks without blocking.
    pub fn poll_reclaim(&mut self) -> Result<usize> {
        self.allocator.poll_reclaim()
    }

    /// Waits for all pending reclamation fences to finish.
    pub fn wait_and_reclaim_all(&mut self) -> Result<usize> {
        self.allocator.wait_and_reclaim_all()
    }

    /// Matches the longest contiguous full-block prefix of `prompt_tokens` under `namespace`,
    /// acquiring references on matched blocks and reviving any `CachedEvictable` hits out of LRU.
    ///
    /// Always leaves at least 1 trailing suffix token unmatched (`matched_tokens < prompt_tokens.len()`)
    /// so the engine's suffix prefill computes the final prompt token's next-token logits.
    pub fn match_and_acquire_prefix(
        &mut self,
        namespace: &PrefixNamespace,
        prompt_tokens: &[u32],
    ) -> Result<PrefixMatchResult> {
        namespace.validate()?;
        if prompt_tokens.is_empty() {
            return Err(FerrumError::invalid_input(
                "prefix cache lookup requires non-empty prompt_tokens",
            ));
        }

        let block_size = self.allocator.block_size();
        // Leave >= 1 trailing token so suffix prefill always produces final-token logits.
        let max_reusable_blocks = prompt_tokens.len().saturating_sub(1) / block_size;
        let mut matched_handles = Vec::with_capacity(max_reusable_blocks);

        self.metrics.lookups += 1;
        self.metrics.tokens_total_prompt += prompt_tokens.len() as u64;

        for block_idx in 0..max_reusable_blocks {
            let prefix_end = (block_idx + 1) * block_size;
            let key =
                PrefixBlockKey::new(namespace.clone(), block_size, &prompt_tokens[..prefix_end])?;
            let bucket_hash = key.hash_u64();

            match self.lookup_exact_in_bucket(bucket_hash, &key) {
                Some(handle) => {
                    let acquired = self.allocator.acquire_cached_block(handle)?;
                    self.remove_from_lru(acquired);
                    matched_handles.push(acquired);
                    self.metrics.block_hits += 1;
                }
                None => {
                    let remaining_misses = (max_reusable_blocks - block_idx) as u64;
                    self.metrics.block_misses += remaining_misses;
                    break;
                }
            }
        }

        let matched_blocks = matched_handles.len();
        let matched_tokens = matched_blocks * block_size;
        self.metrics.tokens_reused += matched_tokens as u64;

        let block_table = BlockTable::from_full_blocks(block_size, matched_handles)?;
        Ok(PrefixMatchResult {
            block_table,
            matched_blocks,
            matched_tokens,
        })
    }

    /// Prepares `table` to append `new_tokens`, automatically polling completed fences and
    /// evicting oldest unreferenced (`ref_count == 0`) cached prefix blocks via LRU if needed.
    ///
    /// Preserves prefix cache residency if CoW retires a sealed cached block. For asynchronous
    /// GPU callers that need to keep the CoW source block pinned until the GPU block-copy kernel
    /// records a completion fence, prefer [`PagedKvManager::prepare_append_deferred_cow`].
    pub fn prepare_append(
        &mut self,
        table: &mut BlockTable,
        new_tokens: usize,
        wait_if_evict_fence_pending: bool,
    ) -> Result<AppendPlan> {
        let (plan, retired_tail) =
            self.prepare_append_deferred_cow(table, new_tokens, wait_if_evict_fence_pending)?;
        if let Some(old_tail) = retired_tail {
            self.release_handle(old_tail, None)?;
        }
        Ok(plan)
    }

    /// Like [`PagedKvManager::prepare_append`], but returns any CoW-retired source block handle
    /// still pinned (`ref_count >= 1`) so an async GPU caller can enqueue `paged_kv_copy_block`,
    /// record a completion fence, and then call [`PagedKvManager::release_handle`].
    pub fn prepare_append_deferred_cow(
        &mut self,
        table: &mut BlockTable,
        new_tokens: usize,
        wait_if_evict_fence_pending: bool,
    ) -> Result<(AppendPlan, Option<BlockHandle>)> {
        let _ = self.allocator.poll_reclaim()?;
        let needed = self
            .allocator
            .blocks_required_for_append(table, new_tokens)?;
        self.ensure_free_blocks(needed, wait_if_evict_fence_pending)?;
        self.allocator
            .append_tokens_plan_deferred(table, new_tokens)
    }

    /// Releases one active block handle (for example, a CoW source handle returned by
    /// [`PagedKvManager::prepare_append_deferred_cow`]) guarded by `fence`, preserving
    /// prefix-cache LRU residency if the handle is indexed and sealed.
    pub fn release_handle(
        &mut self,
        handle: BlockHandle,
        fence: Option<SharedFence>,
    ) -> Result<()> {
        self.release_single_handle(handle, fence)
    }

    /// Seals and indexes all newly completed full blocks in `table` covering `tokens` under `namespace`.
    ///
    /// Returns the number of newly inserted prefix cache entries.
    pub fn insert_full_prefix_blocks(
        &mut self,
        namespace: &PrefixNamespace,
        table: &BlockTable,
        tokens: &[u32],
    ) -> Result<usize> {
        namespace.validate()?;
        let block_size = self.allocator.block_size();
        if table.block_size() != block_size {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "insert_full_prefix_blocks block_size mismatch: table={} vs manager={block_size}",
                    table.block_size()
                ),
            });
        }
        let usable_full_blocks = table.full_block_count().min(tokens.len() / block_size);
        let mut inserted = 0usize;

        for block_idx in 0..usable_full_blocks {
            let handle = table.handles()[block_idx];
            self.allocator.seal_block(handle)?;

            if self.handle_to_bucket.contains_key(&handle) {
                continue;
            }

            let prefix_end = (block_idx + 1) * block_size;
            let key = PrefixBlockKey::new(namespace.clone(), block_size, &tokens[..prefix_end])?;
            let bucket_hash = key.hash_u64();

            // If another concurrent request already cached an identical prefix block, skip duplicate index.
            if self
                .lookup_exact_in_bucket_no_metrics(bucket_hash, &key)
                .is_some()
            {
                continue;
            }

            self.insert_entry_at_bucket(bucket_hash, key, handle);
            inserted += 1;
        }

        Ok(inserted)
    }

    /// Zero-copy forks `src` by incrementing reference counts on all its blocks.
    pub fn fork_table(&mut self, src: &BlockTable) -> Result<BlockTable> {
        self.allocator.fork_table(src)
    }

    /// Rolls `table` back to `target_tokens`, releasing trailing blocks guarded by `fence`
    /// while retaining sealed prefix-cached blocks in the LRU pool when their refcount hits `0`.
    pub fn rollback_table(
        &mut self,
        table: &mut BlockTable,
        target_tokens: usize,
        fence: Option<SharedFence>,
    ) -> Result<usize> {
        let popped = table.truncate_and_take_trailing(target_tokens)?;
        let count = popped.len();
        for handle in popped {
            self.release_single_handle(handle, fence.clone())?;
        }
        Ok(count)
    }

    /// Releases every block owned by `table` guarded by `fence`.
    ///
    /// Sealed blocks indexed in the prefix cache transition to `CachedEvictable` (LRU)
    /// when their last active reference drops; uncached/partial blocks go to `PendingReclaim`/`Free`.
    pub fn release_sequence(
        &mut self,
        table: &mut BlockTable,
        fence: Option<SharedFence>,
    ) -> Result<usize> {
        let handles = table.drain_all();
        let count = handles.len();
        for handle in handles {
            self.release_single_handle(handle, fence.clone())?;
        }
        Ok(count)
    }

    /// Evicts one least-recently-used unreferenced (`ref_count == 0`) cached block back to `Free`.
    ///
    /// Returns `Ok(true)` if a block was evicted, `Ok(false)` if no evictable block could be reclaimed.
    pub fn evict_one_lru(&mut self, wait_if_fence_pending: bool) -> Result<bool> {
        if self.lru_by_tick.is_empty() {
            return Ok(false);
        }

        // Pass 1: try to evict the oldest block whose GPU fence is already complete (non-blocking).
        let candidates: Vec<(u64, BlockHandle)> =
            self.lru_by_tick.iter().map(|(&t, &h)| (t, h)).collect();
        for (tick, handle) in &candidates {
            if self.allocator.evict_cached_block(*handle, false)? {
                self.finish_eviction_bookkeeping(*tick, *handle);
                return Ok(true);
            }
        }

        // Pass 2: if all evictable blocks still have in-flight GPU fences and waiting is allowed,
        // wait on the oldest LRU victim so GPU work completes safely before reuse.
        if wait_if_fence_pending
            && let Some((oldest_tick, oldest_handle)) = candidates.first().copied()
            && self.allocator.evict_cached_block(oldest_handle, true)?
        {
            self.finish_eviction_bookkeeping(oldest_tick, oldest_handle);
            return Ok(true);
        }

        Ok(false)
    }

    /// Verifies both underlying [`BlockAllocator`] conservation invariants AND prefix-cache /
    /// LRU bookkeeping invariants (`lru_by_tick.len() == cached_evictable_blocks`, all indexed
    /// handles resident).
    pub fn assert_invariants(&self) -> Result<()> {
        self.allocator.assert_invariants()?;
        let stats = self.allocator.stats();
        if self.lru_by_tick.len() != self.tick_by_handle.len()
            || self.lru_by_tick.len() != stats.cached_evictable_blocks
        {
            return Err(FerrumError::Internal {
                message: format!(
                    "LRU count mismatch: lru_by_tick={}, tick_by_handle={}, cached_evictable={}",
                    self.lru_by_tick.len(),
                    self.tick_by_handle.len(),
                    stats.cached_evictable_blocks
                ),
            });
        }
        for (&handle, (bucket_hash, key)) in &self.handle_to_bucket {
            if !self.allocator.is_handle_resident(handle) {
                return Err(FerrumError::Internal {
                    message: format!("prefix cache references non-resident handle {:?}", handle),
                });
            }
            let in_bucket = self
                .buckets
                .get(bucket_hash)
                .is_some_and(|chain| chain.iter().any(|e| e.handle == handle && e.key == *key));
            if !in_bucket {
                return Err(FerrumError::Internal {
                    message: format!(
                        "handle_to_bucket entry {:?} missing from hash bucket",
                        handle
                    ),
                });
            }
        }
        Ok(())
    }

    fn ensure_free_blocks(&mut self, needed: usize, wait_if_fence_pending: bool) -> Result<()> {
        while self.allocator.free_blocks() < needed {
            if !self.evict_one_lru(wait_if_fence_pending)? {
                break;
            }
        }
        Ok(())
    }

    fn release_single_handle(
        &mut self,
        handle: BlockHandle,
        fence: Option<SharedFence>,
    ) -> Result<()> {
        if self.handle_to_bucket.contains_key(&handle) {
            let outcome = self.allocator.release_to_prefix_cache(handle, fence)?;
            if outcome == ReleaseOutcome::RetainedInPrefixCache {
                self.push_to_lru(handle);
            }
        } else {
            let _ = self.allocator.release_block(handle, fence)?;
        }
        Ok(())
    }

    fn lookup_exact_in_bucket(
        &mut self,
        bucket_hash: u64,
        key: &PrefixBlockKey,
    ) -> Option<BlockHandle> {
        let chain = self.buckets.get(&bucket_hash)?;
        for entry in chain {
            if entry.key == *key {
                return Some(entry.handle);
            }
            // Same 64-bit hash bucket, different key/tenant/tokens -> explicit collision rejection!
            self.metrics.hash_collisions_rejected += 1;
        }
        None
    }

    fn lookup_exact_in_bucket_no_metrics(
        &self,
        bucket_hash: u64,
        key: &PrefixBlockKey,
    ) -> Option<BlockHandle> {
        let chain = self.buckets.get(&bucket_hash)?;
        chain
            .iter()
            .find(|entry| entry.key == *key)
            .map(|entry| entry.handle)
    }

    fn insert_entry_at_bucket(
        &mut self,
        bucket_hash: u64,
        key: PrefixBlockKey,
        handle: BlockHandle,
    ) {
        self.buckets
            .entry(bucket_hash)
            .or_default()
            .push(CachedEntry {
                key: key.clone(),
                handle,
            });
        self.handle_to_bucket.insert(handle, (bucket_hash, key));
    }

    fn push_to_lru(&mut self, handle: BlockHandle) {
        self.remove_from_lru(handle);
        self.lru_clock += 1;
        let tick = self.lru_clock;
        self.lru_by_tick.insert(tick, handle);
        self.tick_by_handle.insert(handle, tick);
    }

    fn remove_from_lru(&mut self, handle: BlockHandle) {
        if let Some(tick) = self.tick_by_handle.remove(&handle) {
            self.lru_by_tick.remove(&tick);
        }
    }

    fn finish_eviction_bookkeeping(&mut self, tick: u64, handle: BlockHandle) {
        self.lru_by_tick.remove(&tick);
        self.tick_by_handle.remove(&handle);
        if let Some((bucket_hash, _)) = self.handle_to_bucket.remove(&handle)
            && let Some(chain) = self.buckets.get_mut(&bucket_hash)
        {
            chain.retain(|e| e.handle != handle);
            if chain.is_empty() {
                self.buckets.remove(&bucket_hash);
            }
        }
        self.metrics.evictions += 1;
    }

    #[cfg(test)]
    fn insert_forced_bucket_collision_for_test(
        &mut self,
        forced_hash: u64,
        key: PrefixBlockKey,
        handle: BlockHandle,
    ) {
        self.insert_entry_at_bucket(forced_hash, key, handle);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::allocator::ManualFence;

    fn base_ns(tenant: &str) -> PrefixNamespace {
        PrefixNamespace::new(
            "7ae557604adf67be50417f59c2c2f167def9a775",
            "base",
            DType::Bf16,
            PrefixNamespace::fingerprint_bytes(&[b"qwen2-0.5b-cfg", b"tok-v1"]),
            tenant,
        )
        .expect("namespace")
    }

    #[test]
    fn matches_exact_prefix_blocks_leaves_trailing_token_and_isolates_all_namespace_axes() {
        let mut mgr = PagedKvManager::new(16, 4).expect("mgr");
        let ns_alice = base_ns("tenant-alice");

        // 10 tokens with block_size=4 -> 2 full blocks ([0..4], [4..8]) + 2-token tail ([8..10]).
        let prompt1 = [10u32, 11, 12, 13, 20, 21, 22, 23, 30, 31];
        let m1 = mgr
            .match_and_acquire_prefix(&ns_alice, &prompt1)
            .expect("cold lookup");
        assert_eq!(m1.matched_blocks, 0);
        assert_eq!(m1.matched_tokens, 0);

        let mut t1 = m1.block_table;
        mgr.prepare_append(&mut t1, prompt1.len(), true)
            .expect("append");
        assert_eq!(
            mgr.insert_full_prefix_blocks(&ns_alice, &t1, &prompt1)
                .expect("insert"),
            2
        );
        let b0_handle = t1.handles()[0];
        let b1_handle = t1.handles()[1];
        mgr.release_sequence(&mut t1, None).expect("release");
        assert_eq!(mgr.allocator_stats().cached_evictable_blocks, 2);
        assert_eq!(mgr.allocator_stats().free_blocks, 14);

        // Same tenant, same 8-token prefix + different 2-token question -> 2 blocks HIT!
        let prompt2 = [10u32, 11, 12, 13, 20, 21, 22, 23, 99, 100];
        let m2 = mgr
            .match_and_acquire_prefix(&ns_alice, &prompt2)
            .expect("warm lookup");
        assert_eq!(m2.matched_blocks, 2);
        assert_eq!(m2.matched_tokens, 8);
        assert_eq!(m2.block_table.handles(), &[b0_handle, b1_handle]);
        let mut t2 = m2.block_table;

        // Exact block-multiple prompt (8 tokens) MUST leave >= 1 trailing token (so max 1 block reused = 4 tokens)!
        let exact_8 = [10u32, 11, 12, 13, 20, 21, 22, 23];
        let m_exact = mgr
            .match_and_acquire_prefix(&ns_alice, &exact_8)
            .expect("exact 8");
        assert_eq!(m_exact.matched_blocks, 1);
        assert_eq!(m_exact.matched_tokens, 4);
        let mut t_exact = m_exact.block_table;
        mgr.release_sequence(&mut t_exact, None)
            .expect("release exact");

        // Strict isolation across ALL 5 namespace fields!
        let isolated_namespaces = [
            ns_alice.with_tenant("tenant-bob").expect("diff tenant"),
            PrefixNamespace::new(
                "different-rev-sha",
                &ns_alice.adapter_id,
                ns_alice.dtype,
                &ns_alice.tokenizer_config_hash,
                &ns_alice.tenant_id,
            )
            .expect("diff rev"),
            PrefixNamespace::new(
                &ns_alice.model_revision,
                "lora-v2",
                ns_alice.dtype,
                &ns_alice.tokenizer_config_hash,
                &ns_alice.tenant_id,
            )
            .expect("diff adapter"),
            PrefixNamespace::new(
                &ns_alice.model_revision,
                &ns_alice.adapter_id,
                DType::F16,
                &ns_alice.tokenizer_config_hash,
                &ns_alice.tenant_id,
            )
            .expect("diff dtype"),
            PrefixNamespace::new(
                &ns_alice.model_revision,
                &ns_alice.adapter_id,
                ns_alice.dtype,
                "different-tokenizer-hash",
                &ns_alice.tenant_id,
            )
            .expect("diff tok"),
        ];

        for iso_ns in &isolated_namespaces {
            let miss = mgr
                .match_and_acquire_prefix(iso_ns, &prompt2)
                .expect("isolated lookup");
            assert_eq!(
                miss.matched_blocks, 0,
                "cross-scope prefix reuse MUST NEVER occur for {:?}",
                iso_ns
            );
        }

        mgr.release_sequence(&mut t2, None).expect("release t2");
        mgr.assert_invariants().expect("invariants");
        assert!(mgr.prefix_metrics().block_hit_rate() > 0.0);
    }

    #[test]
    fn rejects_forced_hash_collision_via_exact_equality_check() {
        let mut mgr = PagedKvManager::new(8, 4).expect("mgr");
        let ns = base_ns("tenant-a");

        // Allocate a real sealed block for prefix A = [1, 2, 3, 4].
        let mut t = BlockTable::new(4).expect("t");
        mgr.prepare_append(&mut t, 4, true).expect("append");
        let h_a = t.handles()[0];
        mgr.allocator.seal_block(h_a).expect("seal");

        let key_a = PrefixBlockKey::new(ns.clone(), 4, &[1, 2, 3, 4]).expect("key_a");
        let key_b = PrefixBlockKey::new(ns.clone(), 4, &[9, 9, 9, 9]).expect("key_b");
        // Force key_a into key_b's exact 64-bit hash bucket!
        let colliding_hash = key_b.hash_u64();
        mgr.insert_forced_bucket_collision_for_test(colliding_hash, key_a, h_a);
        mgr.release_sequence(&mut t, None).expect("release");

        // Lookup for prompt starting with [9, 9, 9, 9, 5] lands in the exact same hash bucket
        // as key_a, MUST verify exact token equality, reject the collision, and return 0 hits!
        let m = mgr
            .match_and_acquire_prefix(&ns, &[9, 9, 9, 9, 5])
            .expect("collision lookup");
        assert_eq!(m.matched_blocks, 0);
        assert_eq!(mgr.prefix_metrics().hash_collisions_rejected, 1);
        mgr.assert_invariants().expect("invariants");
    }

    #[test]
    fn lru_evicts_oldest_unreferenced_blocks_never_evicts_pinned_and_respects_gpu_fences() {
        let mut mgr = PagedKvManager::new(3, 4).expect("3-block pool");
        let ns = base_ns("tenant-lru");

        // Insert block A ([1,2,3,4]), release with incomplete fence F_a (oldest in LRU).
        let mut ta = BlockTable::new(4).expect("ta");
        mgr.prepare_append(&mut ta, 4, false).expect("a");
        mgr.insert_full_prefix_blocks(&ns, &ta, &[1, 2, 3, 4])
            .expect("cache a");
        let fence_a = ManualFence::new();
        mgr.release_sequence(&mut ta, Some(fence_a.clone()))
            .expect("rel a");

        // Insert block B ([5,6,7,8]), release with ready fence (newer in LRU, immediately evictable).
        let mut tb = BlockTable::new(4).expect("tb");
        mgr.prepare_append(&mut tb, 4, false).expect("b");
        mgr.insert_full_prefix_blocks(&ns, &tb, &[5, 6, 7, 8])
            .expect("cache b");
        mgr.release_sequence(&mut tb, None).expect("rel b");

        // Allocate block C ([9,10,11,12]) and KEEP IT PINNED (ref_count == 1).
        let mut tc = BlockTable::new(4).expect("tc");
        mgr.prepare_append(&mut tc, 4, false).expect("c");
        mgr.insert_full_prefix_blocks(&ns, &tc, &[9, 10, 11, 12])
            .expect("cache c");
        assert_eq!(mgr.allocator_stats().free_blocks, 0);
        assert_eq!(mgr.allocator_stats().cached_evictable_blocks, 2);

        // Request 1 new block with wait_if_evict_fence_pending = false:
        // Block A's GPU fence is still pending, so non-blocking eviction MUST skip A and evict B!
        let mut td = BlockTable::new(4).expect("td");
        mgr.prepare_append(&mut td, 4, false)
            .expect("evict idle B while skipping pending A");
        assert_eq!(mgr.prefix_metrics().evictions, 1);

        // Verify A is STILL cached (not overwritten while GPU fence pending!) and B was evicted!
        let hit_a = mgr
            .match_and_acquire_prefix(&ns, &[1, 2, 3, 4, 99])
            .expect("hit a");
        assert_eq!(hit_a.matched_blocks, 1);
        let mut t_hit_a = hit_a.block_table;
        let miss_b = mgr
            .match_and_acquire_prefix(&ns, &[5, 6, 7, 8, 99])
            .expect("miss b");
        assert_eq!(miss_b.matched_blocks, 0);

        // Now all 3 physical blocks are actively referenced (tc, td, t_hit_a -> ref_count == 1).
        // Requesting another block MUST fail OOM (never evict active ref_count >= 1 blocks!).
        let mut te = BlockTable::new(4).expect("te");
        assert!(matches!(
            mgr.prepare_append(&mut te, 4, true),
            Err(FerrumError::OutOfBounds { .. })
        ));

        // Release everything cleanly and signal fence_a.
        fence_a.signal();
        mgr.release_sequence(&mut t_hit_a, None).expect("rel hit a");
        mgr.release_sequence(&mut tc, None).expect("rel tc");
        mgr.release_sequence(&mut td, None).expect("rel td");
        mgr.assert_invariants().expect("invariants");
        assert_eq!(mgr.allocator_stats().allocated_blocks, 0);
    }

    #[test]
    fn deferred_cow_release_pins_source_block_until_copy_fence_completes() {
        let mut mgr = PagedKvManager::new(2, 4).expect("2-block pool");
        let ns = base_ns("tenant-cow");

        // Allocate 1 full block [1, 2, 3, 4], seal & index it, then roll back mid-block to 2 tokens.
        let mut t = BlockTable::new(4).expect("t");
        mgr.prepare_append(&mut t, 4, false).expect("append 4");
        mgr.insert_full_prefix_blocks(&ns, &t, &[1, 2, 3, 4])
            .expect("seal & index");
        let orig_handle = t.handles()[0];
        mgr.rollback_table(&mut t, 2, None)
            .expect("rollback inside sealed block");

        // Deferred CoW append allocates block 1 and keeps orig_handle pinned (ref_count == 1)!
        let (plan, retired) = mgr
            .prepare_append_deferred_cow(&mut t, 1, false)
            .expect("deferred cow");
        assert!(plan.cow_copy.is_some());
        let old_src = retired.expect("retired CoW source handle");
        assert_eq!(old_src, orig_handle);
        assert_eq!(mgr.allocator_stats().allocated_blocks, 2);
        assert_eq!(mgr.allocator_stats().cached_evictable_blocks, 0);

        // Caller runs async GPU copy kernel, records fence, and releases old_src guarded by fence.
        let cow_fence = ManualFence::new();
        mgr.release_handle(old_src, Some(cow_fence.clone()))
            .expect("release old_src with fence");
        assert_eq!(mgr.allocator_stats().allocated_blocks, 1);
        assert_eq!(mgr.allocator_stats().cached_evictable_blocks, 1);

        // Non-blocking eviction MUST refuse to overwrite old_src while cow_fence is incomplete!
        assert!(!mgr.evict_one_lru(false).expect("non-blocking evict"));
        cow_fence.signal();
        assert!(mgr.evict_one_lru(false).expect("evict after fence"));

        mgr.release_sequence(&mut t, None).expect("cleanup");
        mgr.assert_invariants().expect("invariants");
        assert_eq!(mgr.allocator_stats().free_blocks, 2);
    }

    #[test]
    fn property_test_multitenant_prefix_cache_lru_cow_fences_and_zero_leaks() {
        struct SplitMix64(u64);
        impl SplitMix64 {
            fn next_u64(&mut self) -> u64 {
                self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = self.0;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^ (z >> 31)
            }
            fn gen_range(&mut self, n: usize) -> usize {
                (self.next_u64() as usize) % n
            }
        }

        const BLOCK_SIZE: usize = 4;
        const NUM_BLOCKS: usize = 16;
        const STEPS: usize = 1_500;

        let tenants = [
            base_ns("tenant-0"),
            base_ns("tenant-1"),
            base_ns("tenant-2"),
            base_ns("tenant-3"),
        ];
        // Shared system prompts per tenant (each 8 tokens = 2 full blocks) to generate realistic hits.
        let shared_prefixes: [[u32; 8]; 4] = [
            [100, 101, 102, 103, 104, 105, 106, 107],
            [100, 101, 102, 103, 104, 105, 106, 107], // identical tokens, DIFFERENT tenant!
            [200, 201, 202, 203, 204, 205, 206, 207],
            [300, 301, 302, 303, 304, 305, 306, 307],
        ];

        let mut rng = SplitMix64(0x5055_0504_CAFE_BABE);
        let mut mgr = PagedKvManager::new(NUM_BLOCKS, BLOCK_SIZE).expect("mgr");
        // Physical shadow memory stores `(tenant_idx, token_id)` per `(phys_block, slot)` so ANY
        // cross-tenant hit or CoW corruption fails immediately!
        let mut phys_shadow = vec![[(usize::MAX, 0u32); BLOCK_SIZE]; NUM_BLOCKS];
        let mut active: Vec<(usize, BlockTable, Vec<u32>)> = Vec::new();
        let mut fences: Vec<Arc<ManualFence>> = Vec::new();

        for _ in 0..STEPS {
            match rng.gen_range(100) {
                // 0..34: New prompt arrival with prefix lookup + suffix append + prefix insert
                0..=33 if active.len() < 6 => {
                    let t_idx = rng.gen_range(tenants.len());
                    let suffix_len = 1 + rng.gen_range(7);
                    let mut prompt = shared_prefixes[t_idx].to_vec();
                    for _ in 0..suffix_len {
                        prompt.push(1000 + (rng.gen_range(20) as u32));
                    }

                    let matched = mgr
                        .match_and_acquire_prefix(&tenants[t_idx], &prompt)
                        .expect("match");
                    // Verify EVERY matched prefix token came from THIS tenant and exact token value!
                    for (pos, &tok) in prompt.iter().enumerate().take(matched.matched_tokens) {
                        let (bid, off) = matched.block_table.slot_for_position(pos).expect("slot");
                        assert_eq!(
                            phys_shadow[bid.as_usize()][off],
                            (t_idx, tok),
                            "cross-tenant leak or corrupt prefix block at pos {pos}!"
                        );
                    }

                    let mut table = matched.block_table;
                    let suffix = &prompt[matched.matched_tokens..];
                    match mgr.prepare_append_deferred_cow(&mut table, suffix.len(), false) {
                        Ok((plan, retired)) => {
                            if let Some(cow) = plan.cow_copy {
                                for s in 0..cow.valid_tokens {
                                    phys_shadow[cow.dst_block.as_usize()][s] =
                                        phys_shadow[cow.src_block.as_usize()][s];
                                }
                            }
                            if let Some(old) = retired {
                                let mf = ManualFence::new();
                                fences.push(mf.clone());
                                mgr.release_handle(old, Some(mf)).expect("rel cow");
                            }
                            for (i, &tok) in suffix.iter().enumerate() {
                                let (bid, off) =
                                    table.slot_for_position(plan.start_pos + i).expect("slot");
                                phys_shadow[bid.as_usize()][off] = (t_idx, tok);
                            }
                            let _ = mgr
                                .insert_full_prefix_blocks(&tenants[t_idx], &table, &prompt)
                                .expect("insert prefix");
                            active.push((t_idx, table, prompt));
                        }
                        Err(FerrumError::OutOfBounds { .. }) => {
                            mgr.release_sequence(&mut table, None).expect("release OOM");
                        }
                        Err(err) => panic!("unexpected error: {err}"),
                    }
                }
                // 34..58: Append 1..3 decode tokens (exercising CoW & LRU eviction under pressure)
                34..=57 if !active.is_empty() => {
                    let idx = rng.gen_range(active.len());
                    let count = 1 + rng.gen_range(3);
                    let (t_idx, ref mut table, ref mut tokens) = active[idx];
                    match mgr.prepare_append_deferred_cow(table, count, false) {
                        Ok((plan, retired)) => {
                            if let Some(cow) = plan.cow_copy {
                                for s in 0..cow.valid_tokens {
                                    phys_shadow[cow.dst_block.as_usize()][s] =
                                        phys_shadow[cow.src_block.as_usize()][s];
                                }
                            }
                            if let Some(old) = retired {
                                mgr.release_handle(old, None).expect("rel cow");
                            }
                            for i in 0..count {
                                let tok = 2000 + (rng.gen_range(500) as u32);
                                let (bid, off) =
                                    table.slot_for_position(plan.start_pos + i).expect("slot");
                                phys_shadow[bid.as_usize()][off] = (t_idx, tok);
                                tokens.push(tok);
                            }
                        }
                        Err(FerrumError::OutOfBounds { .. }) => {}
                        Err(err) => panic!("unexpected decode append error: {err}"),
                    }
                }
                // 58..68: Fork an active sequence (same tenant)
                58..=67 if !active.is_empty() && active.len() < 7 => {
                    let idx = rng.gen_range(active.len());
                    let (t_idx, ref table, ref tokens) = active[idx];
                    let forked = mgr.fork_table(table).expect("fork");
                    active.push((t_idx, forked, tokens.clone()));
                }
                // 68..88: Release a sequence with optional async fence
                68..=87 if !active.is_empty() => {
                    let idx = rng.gen_range(active.len());
                    let (_, mut table, _) = active.swap_remove(idx);
                    let fence: Option<SharedFence> = if rng.gen_range(2) == 0 {
                        let mf = ManualFence::new();
                        fences.push(mf.clone());
                        Some(mf)
                    } else {
                        None
                    };
                    mgr.release_sequence(&mut table, fence).expect("release");
                }
                // 88..100: Signal pending fences and poll reclamation
                _ => {
                    if !fences.is_empty() {
                        let idx = rng.gen_range(fences.len());
                        let mf = fences.swap_remove(idx);
                        mf.signal();
                    }
                    let _ = mgr.poll_reclaim().expect("poll");
                }
            }

            mgr.assert_invariants().expect("step invariants");
            for (t_idx, table, tokens) in &active {
                assert_eq!(table.num_tokens(), tokens.len());
                for (pos, &tok) in tokens.iter().enumerate() {
                    let (bid, off) = table.slot_for_position(pos).expect("pos");
                    assert_eq!(phys_shadow[bid.as_usize()][off], (*t_idx, tok));
                }
            }
        }

        // Shutdown: release all active sequences, signal all fences, drain LRU, verify ZERO leaks!
        for (_, mut table, _) in active.drain(..) {
            mgr.release_sequence(&mut table, None).expect("cleanup");
        }
        for mf in fences.drain(..) {
            mf.signal();
        }
        let _ = mgr.wait_and_reclaim_all().expect("reclaim all");
        while mgr.evict_one_lru(true).expect("evict all") {}
        mgr.assert_invariants().expect("final invariants");
        assert_eq!(mgr.allocator_stats().free_blocks, NUM_BLOCKS);
        assert_eq!(mgr.allocator_stats().allocated_blocks, 0);
        assert!(mgr.prefix_metrics().block_hits > 0, "must hit prefix cache");
        assert!(
            mgr.prefix_metrics().evictions > 0,
            "must exercise LRU eviction"
        );
    }
}
