//! Separate Prefill and Decode worker interfaces plus loopback TCP (`127.0.0.1`)
//! CPU disaggregated workers with RAII leak-free KV cleanup (P10-T01).

use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use ferrum_engine::{
    CpuPagedKvPool, CpuQwen2Engine, DeterministicRng, SamplingParams, StopReason, sample_next_token,
};
use ferrum_kv::{BlockTable, PagedKvManager};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::oneshot;
use tokio::task::JoinHandle;

use crate::kv_codec::{bytes_to_hex, extract_paged_kv_f32, import_paged_kv_f32};
use crate::protocol::{
    CHUNK_TAG_CANCEL, CHUNK_TAG_DATA, CHUNK_TAG_EOF, CancellationFlag, ChunkFrame,
    DEFAULT_TRANSFER_CHUNK_BYTES, DistributedError, DistributedResult,
    KV_TRANSFER_PROTOCOL_VERSION, KvTransferMetadata, ModelIdentity, TransferAck,
    TransferRejectCode, read_ack_frame, read_chunk_frame, read_header_frame, write_ack_frame,
    write_chunk_frame, write_header_frame,
};

/// Live KV pool accounting snapshot exported by a prefill or decode worker.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkerKvStats {
    /// Total physical blocks configured in the worker's pool.
    pub total_blocks: usize,
    /// Blocks currently owned by active in-flight sequences.
    pub allocated_blocks: usize,
    /// Free blocks available immediately.
    pub free_blocks: usize,
    /// Sealed prefix blocks cached in LRU (`ref_count == 0`, evictable).
    pub cached_evictable_blocks: usize,
    /// Number of active imported decode sessions waiting for or running decode.
    pub active_sessions: usize,
}

/// Request submitted to a [`PrefillWorker`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PrefillRequest {
    /// Unique request identifier.
    pub request_id: String,
    /// Caller idempotency key propagated into KV transfer metadata.
    pub idempotency_key: String,
    /// Strict tenant scope for prefix cache isolation.
    pub tenant_id: String,
    /// Tokenized prompt IDs (`non-empty`).
    pub prompt_tokens: Vec<u32>,
    /// Sampling parameters used to pick the first token after prefill.
    pub sampling: SamplingParams,
    /// Streaming TCP chunk size in bytes.
    pub chunk_bytes: usize,
}

impl PrefillRequest {
    /// Builds a [`PrefillRequest`] with the default `64 KiB` chunk size.
    pub fn new(
        request_id: impl Into<String>,
        idempotency_key: impl Into<String>,
        tenant_id: impl Into<String>,
        prompt_tokens: Vec<u32>,
        sampling: SamplingParams,
    ) -> Self {
        Self {
            request_id: request_id.into(),
            idempotency_key: idempotency_key.into(),
            tenant_id: tenant_id.into(),
            prompt_tokens,
            sampling,
            chunk_bytes: DEFAULT_TRANSFER_CHUNK_BYTES,
        }
    }
}

/// Output produced by a [`PrefillWorker`] ready for cross-worker KV transfer.
#[derive(Debug, Clone)]
pub struct PrefillArtifact {
    /// Versioned KV transfer envelope including SHA-256 digest and model identity.
    pub metadata: KvTransferMetadata,
    /// Canonical little-endian KV bytes.
    pub payload_bytes: Vec<u8>,
    /// Number of prompt tokens satisfied from this prefill worker's local prefix cache.
    pub prefix_matched_tokens: usize,
    /// Wall-clock prefill compute + serialization duration in milliseconds.
    pub prefill_ms: f64,
    /// Physical block IDs temporarily used on the prefill worker (for observability/tests).
    pub prefill_block_ids: Vec<u32>,
}

/// Metadata for an accepted KV session resident on a [`DecodeWorker`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecodeSessionInfo {
    /// Unique decode session identifier.
    pub session_id: String,
    /// Associated transfer identifier.
    pub transfer_id: String,
    /// Associated request identifier.
    pub request_id: String,
    /// Associated idempotency key.
    pub idempotency_key: String,
    /// Physical block IDs allocated on the decode worker.
    pub decode_block_ids: Vec<u32>,
    /// Logical prompt tokens loaded into this session.
    pub num_prompt_tokens: usize,
}

/// Wall-clock stage breakdown for one disaggregated inference request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DisaggregatedTimings {
    /// Prefill compute + KV extraction duration (ms).
    pub prefill_ms: f64,
    /// Loopback TCP transfer + decode-side SHA-256 + block import duration (ms).
    pub transfer_ms: f64,
    /// Autoregressive decode loop duration on the decode worker (ms).
    pub decode_ms: f64,
    /// End-to-end duration across prefill + transfer + decode (ms).
    pub total_ms: f64,
    /// Payload size transmitted over TCP in bytes.
    pub payload_bytes: u64,
}

/// Final generation output returned by a [`DecodeWorker`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecodeOutput {
    /// Decode session identifier that ran this sequence.
    pub session_id: String,
    /// Complete generated token sequence (starting with `first_token` from prefill).
    pub generated_tokens: Vec<u32>,
    /// Final decode step's logits (empty if stopped at step `0` on `first_token` or `max_new_tokens <= 1`).
    pub last_decode_logits: Vec<f32>,
    /// Explicit terminal outcome (`EosToken`, `MaxTokens`, or `Cancelled`).
    pub stop_reason: StopReason,
    /// Decode-only wall-clock latency in milliseconds.
    pub decode_ms: f64,
}

/// Explicit Prefill Worker contract separating prompt prefill & KV export from decode.
pub trait PrefillWorker: Send + Sync {
    /// Worker identifier.
    fn worker_id(&self) -> &str;

    /// Strict model identity served by this worker.
    fn model_identity(&self) -> &ModelIdentity;

    /// Runs prompt prefill, samples the first token, serializes canonical KV bytes,
    /// and releases transient prefill KV allocations before returning.
    fn run_prefill(
        &self,
        req: &PrefillRequest,
        cancel: &CancellationFlag,
    ) -> DistributedResult<PrefillArtifact>;

    /// Current KV pool accounting snapshot.
    fn kv_stats(&self) -> WorkerKvStats;
}

/// Explicit Decode Worker contract separating KV import & token-by-token decode from prefill.
pub trait DecodeWorker: Send + Sync {
    /// Worker identifier.
    fn worker_id(&self) -> &str;

    /// Strict model identity served by this worker.
    fn model_identity(&self) -> &ModelIdentity;

    /// Imports a checksum-verified KV payload into fresh physical decode blocks and
    /// registers a decode session.
    fn import_kv_session(
        &self,
        metadata: KvTransferMetadata,
        payload: &[u8],
    ) -> DistributedResult<TransferAck>;

    /// Executes autoregressive decode for an imported session and releases all KV blocks
    /// on completion, cancellation, or error.
    fn run_decode(
        &self,
        session_id: &str,
        sampling: &SamplingParams,
        cancel: &CancellationFlag,
    ) -> DistributedResult<DecodeOutput>;

    /// Releases an unconsumed decode session (for example, if caller cancels after transfer).
    fn abort_session(&self, session_id: &str) -> DistributedResult<bool>;

    /// Current KV pool accounting snapshot.
    fn kv_stats(&self) -> WorkerKvStats;
}

/// Pure-Rust CPU prefill worker backed by FERRUM's real `CpuQwen2Engine`, `PagedKvManager`,
/// and `CpuPagedKvPool`.
#[derive(Debug)]
pub struct CpuPrefillWorker {
    worker_id: String,
    identity: ModelIdentity,
    engine: Arc<CpuQwen2Engine>,
    enable_prefix_cache: bool,
    kv_state: Mutex<PrefillKvState>,
    next_transfer_seq: AtomicU64,
}

#[derive(Debug)]
struct PrefillKvState {
    manager: PagedKvManager,
    pool: CpuPagedKvPool,
}

impl CpuPrefillWorker {
    /// Creates a new [`CpuPrefillWorker`] with `num_blocks` physical KV blocks.
    pub fn new(
        worker_id: impl Into<String>,
        identity: ModelIdentity,
        engine: Arc<CpuQwen2Engine>,
        num_blocks: usize,
        enable_prefix_cache: bool,
    ) -> DistributedResult<Self> {
        identity.validate()?;
        let block_size = identity.geometry.block_size;
        let manager = PagedKvManager::new(num_blocks, block_size)?;
        let pool = engine.create_paged_kv_pool(num_blocks, block_size)?;
        Ok(Self {
            worker_id: worker_id.into(),
            identity,
            engine,
            enable_prefix_cache,
            kv_state: Mutex::new(PrefillKvState { manager, pool }),
            next_transfer_seq: AtomicU64::new(1),
        })
    }
}

impl PrefillWorker for CpuPrefillWorker {
    fn worker_id(&self) -> &str {
        &self.worker_id
    }

    fn model_identity(&self) -> &ModelIdentity {
        &self.identity
    }

    fn run_prefill(
        &self,
        req: &PrefillRequest,
        cancel: &CancellationFlag,
    ) -> DistributedResult<PrefillArtifact> {
        cancel.check("prefill_start")?;
        req.sampling.validate()?;
        if req.prompt_tokens.is_empty() {
            return Err(DistributedError::Rejected {
                code: TransferRejectCode::InvalidMetadata,
                message: "prompt_tokens must not be empty".to_string(),
            });
        }

        let t0 = Instant::now();
        let ns = self.identity.prefix_namespace(req.tenant_id.clone())?;
        let mut state = self.kv_state.lock().expect("prefill kv mutex poisoned");

        let (mut table, matched_tokens) = if self.enable_prefix_cache {
            let m = state
                .manager
                .match_and_acquire_prefix(&ns, &req.prompt_tokens)?;
            (m.block_table, m.matched_tokens)
        } else {
            (BlockTable::new(self.identity.geometry.block_size)?, 0)
        };

        // Ensure all acquired blocks are released on every exit path (success, error, or cancel).
        let run_result = (|| -> DistributedResult<PrefillArtifact> {
            cancel.check("prefill_before_alloc")?;
            let suffix = &req.prompt_tokens[matched_tokens..];
            let plan = state
                .manager
                .prepare_append(&mut table, suffix.len(), true)?;
            if let Some(cow) = plan.cow_copy {
                state.pool.apply_cow_copy(cow)?;
            }

            cancel.check("prefill_before_forward")?;
            let logits =
                self.engine
                    .forward_paged(suffix, matched_tokens, &table, &mut state.pool)?;

            if self.enable_prefix_cache {
                let _ = state
                    .manager
                    .insert_full_prefix_blocks(&ns, &table, &req.prompt_tokens)?;
            }

            let mut rng = DeterministicRng::from_seed(req.sampling.seed);
            let first_token = sample_next_token(&logits, &req.sampling, &mut rng)?;
            let rng_steps_consumed = if req.sampling.temperature == 0.0 || req.sampling.top_k == 1 {
                0
            } else {
                1
            };

            cancel.check("prefill_before_extract")?;
            let prefill_block_ids = table.physical_block_ids();
            let encoded = extract_paged_kv_f32(&state.pool, &table, req.prompt_tokens.len())?;

            let seq = self.next_transfer_seq.fetch_add(1, Ordering::Relaxed);
            let transfer_id = format!("{}-xfer-{seq}", self.worker_id);
            let metadata = KvTransferMetadata {
                protocol_version: KV_TRANSFER_PROTOCOL_VERSION,
                transfer_id,
                request_id: req.request_id.clone(),
                idempotency_key: req.idempotency_key.clone(),
                tenant_id: req.tenant_id.clone(),
                source_worker_id: self.worker_id.clone(),
                model_identity: self.identity.clone(),
                num_tokens: req.prompt_tokens.len(),
                prompt_tokens: req.prompt_tokens.clone(),
                first_token,
                rng_seed: req.sampling.seed,
                rng_steps_consumed,
                payload_bytes: encoded.bytes.len() as u64,
                payload_sha256: encoded.sha256_hex,
                chunk_bytes: req.chunk_bytes,
            };
            metadata.validate()?;

            Ok(PrefillArtifact {
                metadata,
                payload_bytes: encoded.bytes,
                prefix_matched_tokens: matched_tokens,
                prefill_ms: t0.elapsed().as_secs_f64() * 1_000.0,
                prefill_block_ids,
            })
        })();

        // Always release active sequence refs (preserving sealed prefix blocks in LRU if enabled).
        let _ = state.manager.release_sequence(&mut table, None);
        let _ = state.manager.assert_invariants();
        run_result
    }

    fn kv_stats(&self) -> WorkerKvStats {
        let state = self.kv_state.lock().expect("prefill kv mutex poisoned");
        let s = state.manager.allocator_stats();
        WorkerKvStats {
            total_blocks: s.total_blocks,
            allocated_blocks: s.allocated_blocks,
            free_blocks: s.free_blocks,
            cached_evictable_blocks: s.cached_evictable_blocks,
            active_sessions: 0,
        }
    }
}

#[derive(Debug)]
struct ActiveDecodeSession {
    metadata: KvTransferMetadata,
    block_table: BlockTable,
}

#[derive(Debug, Clone)]
struct RecordedIdempotency {
    session_id: String,
    payload_sha256: String,
    decode_block_ids: Vec<u32>,
}

#[derive(Debug)]
struct DecodeKvState {
    manager: PagedKvManager,
    pool: CpuPagedKvPool,
    sessions: HashMap<String, ActiveDecodeSession>,
    idempotency: HashMap<(String, String), RecordedIdempotency>,
    /// Optional dummy blocks reserved at startup (used in tests to guarantee distinct physical IDs).
    reserved_offset_blocks: Vec<ferrum_kv::BlockTable>,
}

/// Pure-Rust CPU decode worker backed by FERRUM's real `CpuQwen2Engine`, `PagedKvManager`,
/// and `CpuPagedKvPool`, with per-session RAII cleanup and idempotent import deduplication.
#[derive(Debug)]
pub struct CpuDecodeWorker {
    worker_id: String,
    identity: ModelIdentity,
    engine: Arc<CpuQwen2Engine>,
    max_active_sessions: usize,
    kv_state: Mutex<DecodeKvState>,
    next_session_seq: AtomicU64,
}

impl CpuDecodeWorker {
    /// Creates a new [`CpuDecodeWorker`] with `num_blocks` physical KV blocks.
    pub fn new(
        worker_id: impl Into<String>,
        identity: ModelIdentity,
        engine: Arc<CpuQwen2Engine>,
        num_blocks: usize,
        max_active_sessions: usize,
    ) -> DistributedResult<Self> {
        identity.validate()?;
        let block_size = identity.geometry.block_size;
        let manager = PagedKvManager::new(num_blocks, block_size)?;
        let pool = engine.create_paged_kv_pool(num_blocks, block_size)?;
        Ok(Self {
            worker_id: worker_id.into(),
            identity,
            engine,
            max_active_sessions: max_active_sessions.max(1),
            kv_state: Mutex::new(DecodeKvState {
                manager,
                pool,
                sessions: HashMap::new(),
                idempotency: HashMap::new(),
                reserved_offset_blocks: Vec::new(),
            }),
            next_session_seq: AtomicU64::new(1),
        })
    }

    /// Allocates and immediately frees `skip_blocks` dummy allocations or pins `pin_blocks`
    /// so tests can prove incoming KV remaps onto distinct physical block IDs.
    pub fn shift_physical_block_ids_for_test(&self, pin_blocks: usize) -> DistributedResult<()> {
        let mut state = self.kv_state.lock().expect("decode kv mutex poisoned");
        let bs = self.identity.geometry.block_size;
        let mut table = BlockTable::new(bs)?;
        if pin_blocks > 0 {
            let _ = state
                .manager
                .prepare_append(&mut table, pin_blocks * bs, true)?;
            state.reserved_offset_blocks.push(table);
        }
        Ok(())
    }

    /// Releases any dummy offset blocks allocated by [`Self::shift_physical_block_ids_for_test`].
    pub fn release_test_offset_blocks(&self) -> DistributedResult<()> {
        let mut state = self.kv_state.lock().expect("decode kv mutex poisoned");
        let drained = std::mem::take(&mut state.reserved_offset_blocks);
        for mut table in drained {
            let _ = state.manager.release_sequence(&mut table, None)?;
        }
        state.manager.assert_invariants()?;
        Ok(())
    }

    /// Validates an incoming header BEFORE payload streaming begins (Step 2 of the 2-step handshake).
    pub fn validate_incoming_header(
        &self,
        metadata: &KvTransferMetadata,
    ) -> DistributedResult<TransferAck> {
        metadata.validate()?;
        self.identity.verify_compatible(&metadata.model_identity)?;

        let state = self.kv_state.lock().expect("decode kv mutex poisoned");
        let idem_key = (metadata.tenant_id.clone(), metadata.idempotency_key.clone());
        if let Some(existing) = state.idempotency.get(&idem_key) {
            if existing.payload_sha256 != metadata.payload_sha256 {
                return Err(DistributedError::Rejected {
                    code: TransferRejectCode::IdempotencyConflict,
                    message: format!(
                        "idempotency_key `{}` already bound to payload sha256 {}, got {}",
                        metadata.idempotency_key, existing.payload_sha256, metadata.payload_sha256
                    ),
                });
            }
            return Ok(TransferAck::DuplicateCached {
                transfer_id: metadata.transfer_id.clone(),
                existing_session_id: existing.session_id.clone(),
                decode_block_ids: existing.decode_block_ids.clone(),
            });
        }

        if state.sessions.len() >= self.max_active_sessions {
            return Err(DistributedError::Rejected {
                code: TransferRejectCode::CapacityExceeded,
                message: format!(
                    "decode worker `{}` at max_active_sessions ({})",
                    self.worker_id, self.max_active_sessions
                ),
            });
        }

        let blocks_needed = self
            .identity
            .geometry
            .blocks_needed_for_tokens(metadata.num_tokens);
        let stats = state.manager.allocator_stats();
        let reclaimable = stats.free_blocks + stats.cached_evictable_blocks;
        if blocks_needed > reclaimable {
            return Err(DistributedError::Rejected {
                code: TransferRejectCode::CapacityExceeded,
                message: format!(
                    "decode worker `{}` needs {blocks_needed} KV blocks, only {reclaimable} free/evictable",
                    self.worker_id
                ),
            });
        }

        Ok(TransferAck::Ready {
            transfer_id: metadata.transfer_id.clone(),
        })
    }
}

impl DecodeWorker for CpuDecodeWorker {
    fn worker_id(&self) -> &str {
        &self.worker_id
    }

    fn model_identity(&self) -> &ModelIdentity {
        &self.identity
    }

    fn import_kv_session(
        &self,
        metadata: KvTransferMetadata,
        payload: &[u8],
    ) -> DistributedResult<TransferAck> {
        metadata.validate()?;
        self.identity.verify_compatible(&metadata.model_identity)?;

        if payload.len() as u64 != metadata.payload_bytes {
            return Err(DistributedError::Rejected {
                code: TransferRejectCode::PayloadSizeMismatch,
                message: format!(
                    "payload len ({}) != metadata.payload_bytes ({})",
                    payload.len(),
                    metadata.payload_bytes
                ),
            });
        }

        let actual_sha = bytes_to_hex(&Sha256::digest(payload));
        if actual_sha != metadata.payload_sha256 {
            return Err(DistributedError::Rejected {
                code: TransferRejectCode::ChecksumMismatch,
                message: format!(
                    "SHA-256 mismatch: expected {}, computed {actual_sha}",
                    metadata.payload_sha256
                ),
            });
        }

        let mut state = self.kv_state.lock().expect("decode kv mutex poisoned");
        let idem_key = (metadata.tenant_id.clone(), metadata.idempotency_key.clone());
        if let Some(existing) = state.idempotency.get(&idem_key) {
            if existing.payload_sha256 != actual_sha {
                return Err(DistributedError::Rejected {
                    code: TransferRejectCode::IdempotencyConflict,
                    message: format!(
                        "idempotency_key `{}` conflict during import",
                        metadata.idempotency_key
                    ),
                });
            }
            return Ok(TransferAck::DuplicateCached {
                transfer_id: metadata.transfer_id,
                existing_session_id: existing.session_id.clone(),
                decode_block_ids: existing.decode_block_ids.clone(),
            });
        }

        if state.sessions.len() >= self.max_active_sessions {
            return Err(DistributedError::Rejected {
                code: TransferRejectCode::CapacityExceeded,
                message: format!(
                    "decode worker `{}` at max_active_sessions ({})",
                    self.worker_id, self.max_active_sessions
                ),
            });
        }

        let bs = self.identity.geometry.block_size;
        let mut table = BlockTable::new(bs)?;
        if let Err(err) = state
            .manager
            .prepare_append(&mut table, metadata.num_tokens, true)
        {
            let _ = state.manager.release_sequence(&mut table, None);
            return Err(DistributedError::Rejected {
                code: TransferRejectCode::CapacityExceeded,
                message: format!("KV block allocation failed: {err}"),
            });
        }

        if let Err(err) = import_paged_kv_f32(&mut state.pool, &table, metadata.num_tokens, payload)
        {
            let _ = state.manager.release_sequence(&mut table, None);
            return Err(err);
        }

        let decode_block_ids = table.physical_block_ids();
        let seq = self.next_session_seq.fetch_add(1, Ordering::Relaxed);
        let session_id = format!("{}-sess-{seq}", self.worker_id);
        let transfer_id = metadata.transfer_id.clone();
        let bytes_received = payload.len() as u64;

        state.idempotency.insert(
            idem_key,
            RecordedIdempotency {
                session_id: session_id.clone(),
                payload_sha256: actual_sha.clone(),
                decode_block_ids: decode_block_ids.clone(),
            },
        );
        state.sessions.insert(
            session_id.clone(),
            ActiveDecodeSession {
                metadata,
                block_table: table,
            },
        );
        state.manager.assert_invariants()?;

        Ok(TransferAck::Accepted {
            transfer_id,
            session_id,
            bytes_received,
            verified_sha256: actual_sha,
            decode_block_ids,
        })
    }

    fn run_decode(
        &self,
        session_id: &str,
        sampling: &SamplingParams,
        cancel: &CancellationFlag,
    ) -> DistributedResult<DecodeOutput> {
        sampling.validate()?;
        let t0 = Instant::now();

        let mut state = self.kv_state.lock().expect("decode kv mutex poisoned");
        let mut session =
            state
                .sessions
                .remove(session_id)
                .ok_or_else(|| DistributedError::Rejected {
                    code: TransferRejectCode::InvalidMetadata,
                    message: format!("unknown decode session `{session_id}`"),
                })?;

        let result = (|| -> DistributedResult<DecodeOutput> {
            if sampling.max_new_tokens == 0 {
                return Ok(DecodeOutput {
                    session_id: session_id.to_string(),
                    generated_tokens: Vec::new(),
                    last_decode_logits: Vec::new(),
                    stop_reason: StopReason::MaxTokens,
                    decode_ms: t0.elapsed().as_secs_f64() * 1_000.0,
                });
            }

            let mut rng = DeterministicRng::from_seed(session.metadata.rng_seed);
            for _ in 0..session.metadata.rng_steps_consumed {
                let _ = rng.next_u64();
            }

            let mut generated = Vec::with_capacity(sampling.max_new_tokens);
            let mut next_token = session.metadata.first_token;
            generated.push(next_token);

            if sampling.is_eos(next_token) {
                return Ok(DecodeOutput {
                    session_id: session_id.to_string(),
                    generated_tokens: generated,
                    last_decode_logits: Vec::new(),
                    stop_reason: StopReason::EosToken(next_token),
                    decode_ms: t0.elapsed().as_secs_f64() * 1_000.0,
                });
            }
            if cancel.is_cancelled() {
                return Ok(DecodeOutput {
                    session_id: session_id.to_string(),
                    generated_tokens: generated,
                    last_decode_logits: Vec::new(),
                    stop_reason: StopReason::Cancelled,
                    decode_ms: t0.elapsed().as_secs_f64() * 1_000.0,
                });
            }

            let mut stop_reason = StopReason::MaxTokens;
            let mut last_logits = Vec::new();
            let mut cur_pos = session.metadata.num_tokens;

            while generated.len() < sampling.max_new_tokens {
                if cancel.is_cancelled() {
                    stop_reason = StopReason::Cancelled;
                    break;
                }
                let plan = state
                    .manager
                    .prepare_append(&mut session.block_table, 1, true)?;
                if let Some(cow) = plan.cow_copy {
                    state.pool.apply_cow_copy(cow)?;
                }
                let logits = self.engine.forward_paged(
                    &[next_token],
                    cur_pos,
                    &session.block_table,
                    &mut state.pool,
                )?;
                cur_pos += 1;
                next_token = sample_next_token(&logits, sampling, &mut rng)?;
                last_logits = logits;
                generated.push(next_token);
                if sampling.is_eos(next_token) {
                    stop_reason = StopReason::EosToken(next_token);
                    break;
                }
            }

            Ok(DecodeOutput {
                session_id: session_id.to_string(),
                generated_tokens: generated,
                last_decode_logits: last_logits,
                stop_reason,
                decode_ms: t0.elapsed().as_secs_f64() * 1_000.0,
            })
        })();

        // Guaranteed leak-free release on completion, cancellation, or error.
        let _ = state
            .manager
            .release_sequence(&mut session.block_table, None);
        let _ = state.manager.assert_invariants();
        result
    }

    fn abort_session(&self, session_id: &str) -> DistributedResult<bool> {
        let mut state = self.kv_state.lock().expect("decode kv mutex poisoned");
        if let Some(mut session) = state.sessions.remove(session_id) {
            let _ = state
                .manager
                .release_sequence(&mut session.block_table, None)?;
            state.manager.assert_invariants()?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    fn kv_stats(&self) -> WorkerKvStats {
        let state = self.kv_state.lock().expect("decode kv mutex poisoned");
        let s = state.manager.allocator_stats();
        let reserved: usize = state
            .reserved_offset_blocks
            .iter()
            .map(|t| t.handles().len())
            .sum();
        WorkerKvStats {
            total_blocks: s.total_blocks,
            allocated_blocks: s.allocated_blocks.saturating_sub(reserved),
            free_blocks: s.free_blocks,
            cached_evictable_blocks: s.cached_evictable_blocks,
            active_sessions: state.sessions.len(),
        }
    }
}

/// Configuration for [`TcpDecodeServer`] enforcing loopback-only binding by default.
#[derive(Debug, Clone)]
pub struct TcpDecodeServerConfig {
    /// Socket bind address (must be loopback `127.0.0.1` or `::1` unless `allow_non_loopback` is true).
    pub bind_addr: SocketAddr,
    /// Explicit opt-in required to bind a non-loopback address (fail-closed `false` by default).
    pub allow_non_loopback: bool,
    /// Per-transfer read/write timeout.
    pub io_timeout: Duration,
}

impl TcpDecodeServerConfig {
    /// Default loopback-only ephemeral-port configuration (`127.0.0.1:0`).
    pub fn loopback_ephemeral() -> Self {
        Self {
            bind_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
            allow_non_loopback: false,
            io_timeout: Duration::from_secs(10),
        }
    }
}

/// Async loopback TCP server wrapping a [`CpuDecodeWorker`] for real wire-level KV transfer tests.
#[derive(Debug)]
pub struct TcpDecodeServer {
    local_addr: SocketAddr,
    worker: Arc<CpuDecodeWorker>,
    shutdown_tx: Option<oneshot::Sender<()>>,
    join_handle: Option<JoinHandle<()>>,
}

impl TcpDecodeServer {
    /// Binds and spawns a [`TcpDecodeServer`] enforcing the loopback-only policy.
    pub async fn start(
        config: TcpDecodeServerConfig,
        worker: Arc<CpuDecodeWorker>,
    ) -> DistributedResult<Self> {
        if !config.bind_addr.ip().is_loopback() && !config.allow_non_loopback {
            return Err(DistributedError::UnsafeBindAddress {
                addr: config.bind_addr.to_string(),
                reason: "non-loopback bind refused by default (set allow_non_loopback=true only with auth/TLS)".to_string(),
            });
        }

        let listener = TcpListener::bind(config.bind_addr)
            .await
            .map_err(|e| DistributedError::io("bind TcpDecodeServer", e))?;
        let local_addr = listener
            .local_addr()
            .map_err(|e| DistributedError::io("query TcpDecodeServer local_addr", e))?;

        let (shutdown_tx, mut shutdown_rx) = oneshot::channel::<()>();
        let worker_clone = Arc::clone(&worker);
        let io_timeout = config.io_timeout;

        let join_handle = tokio::spawn(async move {
            loop {
                tokio::select! {
                    _ = &mut shutdown_rx => {
                        break;
                    }
                    accepted = listener.accept() => {
                        match accepted {
                            Ok((stream, _peer)) => {
                                let w = Arc::clone(&worker_clone);
                                tokio::spawn(async move {
                                    let _ = handle_kv_connection(stream, w, io_timeout).await;
                                });
                            }
                            Err(_) => break,
                        }
                    }
                }
            }
        });

        Ok(Self {
            local_addr,
            worker,
            shutdown_tx: Some(shutdown_tx),
            join_handle: Some(join_handle),
        })
    }

    /// Actual bound loopback socket address (including ephemeral port).
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Borrows the underlying [`CpuDecodeWorker`].
    pub fn worker(&self) -> &Arc<CpuDecodeWorker> {
        &self.worker
    }

    /// Gracefully shuts down the TCP accept loop.
    pub async fn shutdown(mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        if let Some(handle) = self.join_handle.take() {
            let _ = handle.await;
        }
    }
}

async fn handle_kv_connection(
    mut stream: TcpStream,
    worker: Arc<CpuDecodeWorker>,
    io_timeout: Duration,
) -> DistributedResult<()> {
    let _ = stream.set_nodelay(true);
    let cancel = CancellationFlag::new();
    handle_kv_stream(&mut stream, &worker, &cancel, io_timeout).await
}

/// Core 2-step versioned KV transfer receiver operating over any `AsyncRead + AsyncWrite`.
pub async fn handle_kv_stream<S: AsyncRead + AsyncWrite + Unpin>(
    stream: &mut S,
    worker: &CpuDecodeWorker,
    server_cancel: &CancellationFlag,
    io_timeout: Duration,
) -> DistributedResult<()> {
    // Step 1: Read and validate request header frame.
    let header_res = tokio::time::timeout(io_timeout, read_header_frame(stream))
        .await
        .map_err(|_| DistributedError::Timeout {
            context: "read_header_frame".to_string(),
            timeout_ms: io_timeout.as_millis() as u64,
        })?;

    let metadata = match header_res {
        Ok((_ver, meta)) => meta,
        Err(err) => {
            let ack = error_to_reject_ack(&err);
            let _ = write_ack_frame(stream, &ack).await;
            return Err(err);
        }
    };

    // Step 2: Validate protocol version, model identity, capacity, and idempotency before streaming bytes.
    let precheck = match worker.validate_incoming_header(&metadata) {
        Ok(ack) => ack,
        Err(err) => {
            let ack = error_to_reject_ack(&err);
            let _ = write_ack_frame(stream, &ack).await;
            return Err(err);
        }
    };

    match &precheck {
        TransferAck::Ready { .. } => {
            write_ack_frame(stream, &precheck).await?;
        }
        TransferAck::DuplicateCached { .. } | TransferAck::Rejected { .. } => {
            write_ack_frame(stream, &precheck).await?;
            return Ok(());
        }
        TransferAck::Accepted { .. } => {
            write_ack_frame(stream, &precheck).await?;
            return Ok(());
        }
    }

    // Step 3: Stream payload chunks with bounded allocation, incremental SHA-256, and cancellation checks.
    let expected_len = metadata.payload_bytes as usize;
    let mut payload = Vec::with_capacity(expected_len);
    let mut hasher = Sha256::new();

    loop {
        if server_cancel.is_cancelled() {
            let ack = TransferAck::Rejected {
                code: TransferRejectCode::Cancelled,
                message: "decode worker cancelled in-flight KV transfer".to_string(),
            };
            let _ = write_ack_frame(stream, &ack).await;
            return Err(DistributedError::Cancelled {
                reason: "server_cancel_mid_stream".to_string(),
            });
        }

        let chunk = tokio::time::timeout(io_timeout, read_chunk_frame(stream))
            .await
            .map_err(|_| DistributedError::Timeout {
                context: "read_chunk_frame".to_string(),
                timeout_ms: io_timeout.as_millis() as u64,
            })??;

        match chunk {
            ChunkFrame::Data(bytes) => {
                if payload.len().saturating_add(bytes.len()) > expected_len {
                    let ack = TransferAck::Rejected {
                        code: TransferRejectCode::PayloadSizeMismatch,
                        message: format!(
                            "streamed payload exceeded declared {} bytes",
                            expected_len
                        ),
                    };
                    let _ = write_ack_frame(stream, &ack).await;
                    return Err(DistributedError::Rejected {
                        code: TransferRejectCode::PayloadSizeMismatch,
                        message: "streamed payload exceeded declared size".to_string(),
                    });
                }
                hasher.update(&bytes);
                payload.extend_from_slice(&bytes);
            }
            ChunkFrame::Eof => break,
            ChunkFrame::Cancel => {
                let ack = TransferAck::Rejected {
                    code: TransferRejectCode::Cancelled,
                    message: "sender cancelled KV transfer mid-stream".to_string(),
                };
                let _ = write_ack_frame(stream, &ack).await;
                return Err(DistributedError::Cancelled {
                    reason: "sender_cancelled_mid_stream".to_string(),
                });
            }
        }
    }

    // Step 4: Verify exact length and SHA-256 before importing into decode worker KV blocks.
    if payload.len() != expected_len {
        let ack = TransferAck::Rejected {
            code: TransferRejectCode::PayloadSizeMismatch,
            message: format!(
                "short KV payload: expected {expected_len} bytes, received {}",
                payload.len()
            ),
        };
        let _ = write_ack_frame(stream, &ack).await;
        return Err(DistributedError::Rejected {
            code: TransferRejectCode::PayloadSizeMismatch,
            message: "short KV payload".to_string(),
        });
    }

    let computed_sha = bytes_to_hex(&hasher.finalize());
    if computed_sha != metadata.payload_sha256 {
        let ack = TransferAck::Rejected {
            code: TransferRejectCode::ChecksumMismatch,
            message: format!(
                "KV payload SHA-256 mismatch: expected {}, got {computed_sha}",
                metadata.payload_sha256
            ),
        };
        let _ = write_ack_frame(stream, &ack).await;
        return Err(DistributedError::Rejected {
            code: TransferRejectCode::ChecksumMismatch,
            message: "KV payload SHA-256 mismatch".to_string(),
        });
    }

    match worker.import_kv_session(metadata, &payload) {
        Ok(ack) => {
            write_ack_frame(stream, &ack).await?;
            Ok(())
        }
        Err(err) => {
            let ack = error_to_reject_ack(&err);
            let _ = write_ack_frame(stream, &ack).await;
            Err(err)
        }
    }
}

fn error_to_reject_ack(err: &DistributedError) -> TransferAck {
    match err {
        DistributedError::Rejected { code, message } => TransferAck::Rejected {
            code: *code,
            message: message.clone(),
        },
        DistributedError::Cancelled { reason } => TransferAck::Rejected {
            code: TransferRejectCode::Cancelled,
            message: reason.clone(),
        },
        DistributedError::InvalidFrame { message }
        | DistributedError::Serialization { message, .. } => TransferAck::Rejected {
            code: TransferRejectCode::InvalidMetadata,
            message: message.clone(),
        },
        other => TransferAck::Rejected {
            code: TransferRejectCode::InternalError,
            message: other.to_string(),
        },
    }
}

/// Loopback TCP client sending prefill KV artifacts to a [`TcpDecodeServer`] with
/// optional fault hooks (for deterministic corruption, truncation, and mid-stream cancel tests).
#[derive(Debug, Clone)]
pub struct TcpKvTransferClient {
    /// Per-operation TCP timeout.
    pub io_timeout: Duration,
}

impl Default for TcpKvTransferClient {
    fn default() -> Self {
        Self {
            io_timeout: Duration::from_secs(10),
        }
    }
}

/// Optional deterministic fault injector for wire-level negative testing.
#[derive(Debug, Clone, Copy, Default)]
pub struct TransferFaultOptions {
    /// Override the wire protocol version byte header (tests version mismatch rejection).
    pub override_wire_version: Option<u16>,
    /// Flip one bit at this byte offset in the streamed payload (tests SHA-256 corruption).
    pub corrupt_payload_byte_at: Option<usize>,
    /// Stop streaming and drop the TCP socket after sending this many chunks (tests truncation).
    pub truncate_after_chunks: Option<usize>,
    /// Trigger cancellation automatically after sending this many chunks (tests mid-stream cancel).
    pub cancel_after_chunks: Option<usize>,
}

impl TcpKvTransferClient {
    /// Transfers `artifact` over loopback TCP to `addr` with cooperative cancellation.
    pub async fn send_kv(
        &self,
        addr: SocketAddr,
        artifact: &PrefillArtifact,
        cancel: &CancellationFlag,
    ) -> DistributedResult<(TransferAck, f64)> {
        self.send_kv_with_faults(addr, artifact, cancel, TransferFaultOptions::default())
            .await
    }

    /// Transfers `artifact` over TCP with optional deterministic fault injection for tests.
    pub async fn send_kv_with_faults(
        &self,
        addr: SocketAddr,
        artifact: &PrefillArtifact,
        cancel: &CancellationFlag,
        faults: TransferFaultOptions,
    ) -> DistributedResult<(TransferAck, f64)> {
        cancel.check("tcp_send_before_connect")?;
        let t0 = Instant::now();

        let mut stream = tokio::time::timeout(self.io_timeout, TcpStream::connect(addr))
            .await
            .map_err(|_| DistributedError::Timeout {
                context: format!("TcpStream::connect({addr})"),
                timeout_ms: self.io_timeout.as_millis() as u64,
            })?
            .map_err(|e| DistributedError::io(format!("connect to {addr}"), e))?;
        let _ = stream.set_nodelay(true);

        let wire_version = faults
            .override_wire_version
            .unwrap_or(artifact.metadata.protocol_version);

        // Step 1: Send versioned metadata header.
        tokio::time::timeout(
            self.io_timeout,
            write_header_frame(&mut stream, wire_version, &artifact.metadata),
        )
        .await
        .map_err(|_| DistributedError::Timeout {
            context: "write_header_frame".to_string(),
            timeout_ms: self.io_timeout.as_millis() as u64,
        })??;

        // Step 2: Read pre-transfer handshake reply (`Ready`, `DuplicateCached`, or `Rejected`).
        let first_ack = tokio::time::timeout(self.io_timeout, read_ack_frame(&mut stream))
            .await
            .map_err(|_| DistributedError::Timeout {
                context: "read_handshake_ack".to_string(),
                timeout_ms: self.io_timeout.as_millis() as u64,
            })??;

        match first_ack {
            TransferAck::Ready { .. } => {}
            TransferAck::DuplicateCached { .. } => {
                return Ok((first_ack, t0.elapsed().as_secs_f64() * 1_000.0));
            }
            TransferAck::Rejected { code, message } => {
                return Err(DistributedError::Rejected { code, message });
            }
            TransferAck::Accepted { .. } => {
                return Ok((first_ack, t0.elapsed().as_secs_f64() * 1_000.0));
            }
        }

        // Step 3: Stream payload chunks with cooperative cancellation checks between chunks.
        let chunk_size = artifact.metadata.chunk_bytes.max(1);
        let mut byte_offset = 0usize;

        for (sent_chunks, raw_chunk) in artifact.payload_bytes.chunks(chunk_size).enumerate() {
            if faults
                .cancel_after_chunks
                .is_some_and(|limit| sent_chunks >= limit)
            {
                cancel.cancel();
            }
            if cancel.is_cancelled() {
                let _ = write_chunk_frame(&mut stream, CHUNK_TAG_CANCEL, &[]).await;
                let _ = tokio::io::AsyncWriteExt::flush(&mut stream).await;
                let _ =
                    tokio::time::timeout(Duration::from_secs(2), read_ack_frame(&mut stream)).await;
                return Err(DistributedError::Cancelled {
                    reason: format!("cancelled after {sent_chunks} chunks"),
                });
            }
            if faults
                .truncate_after_chunks
                .is_some_and(|limit| sent_chunks >= limit)
            {
                drop(stream);
                return Err(DistributedError::io(
                    "injected mid-stream truncation",
                    std::io::Error::new(
                        std::io::ErrorKind::UnexpectedEof,
                        "injected client truncation",
                    ),
                ));
            }

            let maybe_corrupted: Vec<u8>;
            let slice_to_send = if let Some(corrupt_idx) = faults.corrupt_payload_byte_at
                && corrupt_idx >= byte_offset
                && corrupt_idx < byte_offset + raw_chunk.len()
            {
                maybe_corrupted = {
                    let mut copy = raw_chunk.to_vec();
                    copy[corrupt_idx - byte_offset] ^= 0x01;
                    copy
                };
                &maybe_corrupted[..]
            } else {
                raw_chunk
            };

            tokio::time::timeout(
                self.io_timeout,
                write_chunk_frame(&mut stream, CHUNK_TAG_DATA, slice_to_send),
            )
            .await
            .map_err(|_| DistributedError::Timeout {
                context: "write_chunk_frame".to_string(),
                timeout_ms: self.io_timeout.as_millis() as u64,
            })??;

            byte_offset += raw_chunk.len();
        }

        tokio::time::timeout(
            self.io_timeout,
            write_chunk_frame(&mut stream, CHUNK_TAG_EOF, &[]),
        )
        .await
        .map_err(|_| DistributedError::Timeout {
            context: "write_eof_frame".to_string(),
            timeout_ms: self.io_timeout.as_millis() as u64,
        })??;
        tokio::io::AsyncWriteExt::flush(&mut stream)
            .await
            .map_err(|e| DistributedError::io("flush EOF frame", e))?;

        // Step 4: Read final verification + import acknowledgment.
        let final_ack = tokio::time::timeout(self.io_timeout, read_ack_frame(&mut stream))
            .await
            .map_err(|_| DistributedError::Timeout {
                context: "read_final_ack".to_string(),
                timeout_ms: self.io_timeout.as_millis() as u64,
            })??;

        let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
        match final_ack {
            TransferAck::Rejected { code, message } => {
                Err(DistributedError::Rejected { code, message })
            }
            other => Ok((other, elapsed_ms)),
        }
    }
}
