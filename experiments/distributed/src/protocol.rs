//! Versioned KV transfer wire protocol, strict model identity validation,
//! bounded framing, SHA-256 integrity fields, and cooperative cancellation (P10-T01).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use ferrum_core::{DType, FerrumError};
use ferrum_kv::{KvCacheGeometry, PrefixNamespace};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

/// 4-byte wire magic identifying a FERRUM KV transfer request frame (`"FKVT"`).
pub const KV_TRANSFER_MAGIC: [u8; 4] = *b"FKVT";

/// 4-byte wire magic identifying a FERRUM KV transfer reply frame (`"FAKV"`).
pub const KV_ACK_MAGIC: [u8; 4] = *b"FAKV";

/// Current wire protocol version. Any other version is rejected fail-closed.
pub const KV_TRANSFER_PROTOCOL_VERSION: u16 = 1;

/// Hard upper bound on serialized metadata header size (`64 KiB`) against OOM header DoS.
pub const MAX_HEADER_BYTES: usize = 64 * 1024;

/// Hard upper bound on a single transferred KV payload (`512 MiB`).
pub const MAX_PAYLOAD_BYTES: usize = 512 * 1024 * 1024;

/// Hard upper bound on one streaming chunk (`4 MiB`).
pub const MAX_CHUNK_BYTES: usize = 4 * 1024 * 1024;

/// Default streaming chunk size (`64 KiB`), balancing TCP syscall amortization
/// with responsive cooperative cancellation checks.
pub const DEFAULT_TRANSFER_CHUNK_BYTES: usize = 64 * 1024;

/// Chunk frame tag: payload data slice follows (`u32` byte length + bytes).
pub const CHUNK_TAG_DATA: u8 = 0x01;
/// Chunk frame tag: sender finished streaming all payload bytes (`len == 0`).
pub const CHUNK_TAG_EOF: u8 = 0x02;
/// Chunk frame tag: sender cancelled transfer mid-flight (`len == 0`).
pub const CHUNK_TAG_CANCEL: u8 = 0x03;

/// Typed errors for FERRUM's distributed research crate.
#[derive(Debug, Error)]
pub enum DistributedError {
    /// Underlying FERRUM core/kv/model/engine error.
    #[error("ferrum error: {0}")]
    Ferrum(#[from] FerrumError),

    /// Wire framing or I/O error over the transport socket.
    #[error("transport I/O error ({context}): {source}")]
    TransportIo {
        /// Short operation context.
        context: String,
        /// Underlying OS I/O error.
        #[source]
        source: std::io::Error,
    },

    /// JSON serialization/deserialization error.
    #[error("protocol serialization error ({context}): {message}")]
    Serialization {
        /// Short operation context.
        context: String,
        /// Underlying error string.
        message: String,
    },

    /// Protocol header or wire contract violation.
    #[error("invalid protocol frame: {message}")]
    InvalidFrame {
        /// Human-readable reason.
        message: String,
    },

    /// Remote worker explicitly rejected the KV transfer.
    #[error("transfer rejected ({code:?}): {message}")]
    Rejected {
        /// Machine-readable rejection code.
        code: TransferRejectCode,
        /// Human-readable rejection reason.
        message: String,
    },

    /// Cooperative cancellation was triggered before or during work.
    #[error("operation cancelled: {reason}")]
    Cancelled {
        /// Stage where cancellation was observed.
        reason: String,
    },

    /// Request or transfer exceeded a configured timeout.
    #[error("operation timed out after {timeout_ms} ms ({context})")]
    Timeout {
        /// Stage that timed out.
        context: String,
        /// Configured timeout in milliseconds.
        timeout_ms: u64,
    },

    /// Router could not find any healthy worker with available capacity.
    #[error("no healthy worker available for role {role}: {reason}")]
    NoHealthyWorker {
        /// Worker role (`prefill` or `decode`).
        role: String,
        /// Diagnostic details.
        reason: String,
    },

    /// Caller reused an idempotency key with a different request fingerprint.
    #[error("idempotency key `{key}` conflict: payload fingerprint mismatch")]
    IdempotencyConflict {
        /// Conflicting idempotency key.
        key: String,
    },

    /// Refused unsafe network bind (fail-closed loopback-only policy).
    #[error("unsafe bind address `{addr}` rejected: {reason}")]
    UnsafeBindAddress {
        /// Requested socket address.
        addr: String,
        /// Policy explanation.
        reason: String,
    },
}

/// Convenience result alias for `ferrum-distributed`.
pub type DistributedResult<T> = std::result::Result<T, DistributedError>;

impl DistributedError {
    /// Helper for transport I/O errors.
    pub fn io(context: impl Into<String>, source: std::io::Error) -> Self {
        Self::TransportIo {
            context: context.into(),
            source,
        }
    }

    /// Returns `true` when retrying on another healthy worker is safe and meaningful.
    ///
    /// Deterministic client/protocol bugs (`ModelIdentityMismatch`, `UnsupportedVersion`,
    /// `InvalidMetadata`, `IdempotencyConflict`, `Cancelled`) are NEVER retried.
    pub fn is_retryable(&self) -> bool {
        match self {
            Self::TransportIo { .. } | Self::Timeout { .. } | Self::NoHealthyWorker { .. } => true,
            Self::Rejected { code, .. } => matches!(
                code,
                TransferRejectCode::CapacityExceeded
                    | TransferRejectCode::ChecksumMismatch
                    | TransferRejectCode::PayloadSizeMismatch
                    | TransferRejectCode::InternalError
            ),
            Self::Ferrum(_)
            | Self::Serialization { .. }
            | Self::InvalidFrame { .. }
            | Self::Cancelled { .. }
            | Self::IdempotencyConflict { .. }
            | Self::UnsafeBindAddress { .. } => false,
        }
    }
}

/// Shared cooperative cancellation flag polled across transfer chunks and decode steps.
#[derive(Debug, Clone, Default)]
pub struct CancellationFlag {
    cancelled: Arc<AtomicBool>,
}

impl CancellationFlag {
    /// Creates an active (uncancelled) flag.
    pub fn new() -> Self {
        Self {
            cancelled: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Signals cancellation immediately across all cloned handles.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
    }

    /// Returns `true` once [`Self::cancel`] has been called.
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }

    /// Returns `Err(DistributedError::Cancelled)` if cancelled.
    pub fn check(&self, stage: &'static str) -> DistributedResult<()> {
        if self.is_cancelled() {
            Err(DistributedError::Cancelled {
                reason: stage.to_string(),
            })
        } else {
            Ok(())
        }
    }
}

/// Strict compatibility identity shared by prefill and decode workers.
///
/// Every axis must match identically before a decode worker accepts KV bytes.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ModelIdentity {
    /// Logical model name or alias (e.g., `Qwen/Qwen2.5-0.5B-Instruct`).
    pub model_id: String,
    /// Pinned 40-char Git revision SHA or deterministic local checkpoint fingerprint.
    pub model_revision: String,
    /// Optional LoRA/adapter identifier (`"base"` when none).
    pub adapter_id: String,
    /// Deterministic SHA-256 fingerprint of `config.json` + tokenizer metadata.
    pub tokenizer_config_hash: String,
    /// KV tensor element type (`F32`, `F16`, or `Bf16`).
    pub dtype: DType,
    /// Transformer KV cache dimensions (`L`, `H_kv`, `D`, `dtype`, `block_size`).
    pub geometry: KvCacheGeometry,
}

impl ModelIdentity {
    /// Constructs and validates a [`ModelIdentity`].
    pub fn new(
        model_id: impl Into<String>,
        model_revision: impl Into<String>,
        adapter_id: impl Into<String>,
        tokenizer_config_hash: impl Into<String>,
        geometry: KvCacheGeometry,
    ) -> DistributedResult<Self> {
        let identity = Self {
            model_id: model_id.into(),
            model_revision: model_revision.into(),
            adapter_id: adapter_id.into(),
            tokenizer_config_hash: tokenizer_config_hash.into(),
            dtype: geometry.dtype,
            geometry,
        };
        identity.validate()?;
        Ok(identity)
    }

    /// Validates that no identity string is empty and `dtype == geometry.dtype`.
    pub fn validate(&self) -> DistributedResult<()> {
        for (field, val) in [
            ("model_id", self.model_id.as_str()),
            ("model_revision", self.model_revision.as_str()),
            ("adapter_id", self.adapter_id.as_str()),
            ("tokenizer_config_hash", self.tokenizer_config_hash.as_str()),
        ] {
            if val.trim().is_empty() {
                return Err(DistributedError::InvalidFrame {
                    message: format!("ModelIdentity `{field}` must not be empty"),
                });
            }
        }
        self.geometry.validate()?;
        if self.dtype != self.geometry.dtype {
            return Err(DistributedError::InvalidFrame {
                message: format!(
                    "ModelIdentity dtype ({}) != geometry.dtype ({})",
                    self.dtype, self.geometry.dtype
                ),
            });
        }
        Ok(())
    }

    /// Checks strict compatibility between two workers' identities, allowing independent
    /// local `block_size` while requiring identical model, revision, adapter, tokenizer,
    /// dtype, layers, KV heads, and head dimension.
    pub fn verify_compatible(&self, incoming: &Self) -> DistributedResult<()> {
        if self.model_id != incoming.model_id {
            return Err(DistributedError::Rejected {
                code: TransferRejectCode::ModelIdentityMismatch,
                message: format!(
                    "model_id mismatch: expected `{}`, got `{}`",
                    self.model_id, incoming.model_id
                ),
            });
        }
        if self.model_revision != incoming.model_revision {
            return Err(DistributedError::Rejected {
                code: TransferRejectCode::ModelIdentityMismatch,
                message: format!(
                    "model_revision mismatch: expected `{}`, got `{}`",
                    self.model_revision, incoming.model_revision
                ),
            });
        }
        if self.adapter_id != incoming.adapter_id {
            return Err(DistributedError::Rejected {
                code: TransferRejectCode::ModelIdentityMismatch,
                message: format!(
                    "adapter_id mismatch: expected `{}`, got `{}`",
                    self.adapter_id, incoming.adapter_id
                ),
            });
        }
        if self.tokenizer_config_hash != incoming.tokenizer_config_hash {
            return Err(DistributedError::Rejected {
                code: TransferRejectCode::ModelIdentityMismatch,
                message: format!(
                    "tokenizer_config_hash mismatch: expected `{}`, got `{}`",
                    self.tokenizer_config_hash, incoming.tokenizer_config_hash
                ),
            });
        }
        if self.dtype != incoming.dtype
            || self.geometry.num_layers != incoming.geometry.num_layers
            || self.geometry.num_kv_heads != incoming.geometry.num_kv_heads
            || self.geometry.head_dim != incoming.geometry.head_dim
        {
            return Err(DistributedError::Rejected {
                code: TransferRejectCode::ModelIdentityMismatch,
                message: format!(
                    "KV tensor geometry/dtype mismatch: expected ({}, L={}, H_kv={}, D={}), got ({}, L={}, H_kv={}, D={})",
                    self.dtype,
                    self.geometry.num_layers,
                    self.geometry.num_kv_heads,
                    self.geometry.head_dim,
                    incoming.dtype,
                    incoming.geometry.num_layers,
                    incoming.geometry.num_kv_heads,
                    incoming.geometry.head_dim
                ),
            });
        }
        Ok(())
    }

    /// Derives a tenant-scoped `ferrum_kv::PrefixNamespace` from this model identity.
    pub fn prefix_namespace(
        &self,
        tenant_id: impl Into<String>,
    ) -> DistributedResult<PrefixNamespace> {
        Ok(PrefixNamespace::new(
            self.model_revision.clone(),
            self.adapter_id.clone(),
            self.dtype,
            self.tokenizer_config_hash.clone(),
            tenant_id,
        )?)
    }
}

/// Versioned metadata envelope sent before KV payload bytes during disaggregated handoff.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvTransferMetadata {
    /// Wire protocol version (`KV_TRANSFER_PROTOCOL_VERSION`).
    pub protocol_version: u16,
    /// Unique identifier for this transfer attempt.
    pub transfer_id: String,
    /// Logical inference request identifier.
    pub request_id: String,
    /// Caller-supplied idempotency key preventing duplicate decode sessions on retry.
    pub idempotency_key: String,
    /// Strict tenant isolation identifier.
    pub tenant_id: String,
    /// Source prefill worker identifier (observability/audit trail).
    pub source_worker_id: String,
    /// Full model + geometry identity verified by the decode worker.
    pub model_identity: ModelIdentity,
    /// Number of prompt tokens whose KV states are encoded in the payload.
    pub num_tokens: usize,
    /// Exact prompt token IDs so the decode worker can safely index sealed prefix blocks.
    pub prompt_tokens: Vec<u32>,
    /// First output token sampled immediately after prefill on the prefill worker.
    pub first_token: u32,
    /// Sampling RNG seed for deterministic stochastic decode continuation.
    pub rng_seed: u64,
    /// Number of `DeterministicRng::next_u64` calls already consumed during prefill sampling.
    pub rng_steps_consumed: u64,
    /// Exact expected byte length of the raw canonical KV payload.
    pub payload_bytes: u64,
    /// Lowercase 64-character SHA-256 hex digest of the raw KV payload bytes.
    pub payload_sha256: String,
    /// Streaming chunk size in bytes used by the sender.
    pub chunk_bytes: usize,
}

impl KvTransferMetadata {
    /// Validates every structural and checked-arithmetic invariant before accepting bytes.
    pub fn validate(&self) -> DistributedResult<()> {
        if self.protocol_version != KV_TRANSFER_PROTOCOL_VERSION {
            return Err(DistributedError::Rejected {
                code: TransferRejectCode::UnsupportedVersion,
                message: format!(
                    "unsupported protocol_version {}, expected {}",
                    self.protocol_version, KV_TRANSFER_PROTOCOL_VERSION
                ),
            });
        }
        for (field, val) in [
            ("transfer_id", self.transfer_id.as_str()),
            ("request_id", self.request_id.as_str()),
            ("idempotency_key", self.idempotency_key.as_str()),
            ("tenant_id", self.tenant_id.as_str()),
            ("source_worker_id", self.source_worker_id.as_str()),
        ] {
            if val.trim().is_empty() {
                return Err(DistributedError::Rejected {
                    code: TransferRejectCode::InvalidMetadata,
                    message: format!("KvTransferMetadata `{field}` must not be empty"),
                });
            }
        }
        self.model_identity
            .validate()
            .map_err(|e| DistributedError::Rejected {
                code: TransferRejectCode::InvalidMetadata,
                message: e.to_string(),
            })?;
        if self.num_tokens == 0 {
            return Err(DistributedError::Rejected {
                code: TransferRejectCode::InvalidMetadata,
                message: "num_tokens must be > 0".to_string(),
            });
        }
        if self.prompt_tokens.len() != self.num_tokens {
            return Err(DistributedError::Rejected {
                code: TransferRejectCode::InvalidMetadata,
                message: format!(
                    "prompt_tokens.len() ({}) != num_tokens ({})",
                    self.prompt_tokens.len(),
                    self.num_tokens
                ),
            });
        }
        if self.chunk_bytes == 0 || self.chunk_bytes > MAX_CHUNK_BYTES {
            return Err(DistributedError::Rejected {
                code: TransferRejectCode::InvalidMetadata,
                message: format!(
                    "chunk_bytes ({}) must be in 1..={MAX_CHUNK_BYTES}",
                    self.chunk_bytes
                ),
            });
        }
        let expected_bytes = self
            .model_identity
            .geometry
            .bytes_for_tokens(self.num_tokens)
            .map_err(|e| DistributedError::Rejected {
                code: TransferRejectCode::InvalidMetadata,
                message: e.to_string(),
            })?;
        if expected_bytes > MAX_PAYLOAD_BYTES {
            return Err(DistributedError::Rejected {
                code: TransferRejectCode::PayloadSizeMismatch,
                message: format!(
                    "payload_bytes ({expected_bytes}) exceeds MAX_PAYLOAD_BYTES ({MAX_PAYLOAD_BYTES})"
                ),
            });
        }
        if self.payload_bytes != expected_bytes as u64 {
            return Err(DistributedError::Rejected {
                code: TransferRejectCode::PayloadSizeMismatch,
                message: format!(
                    "declared payload_bytes ({}) != geometry bytes_for_tokens({}) ({expected_bytes})",
                    self.payload_bytes, self.num_tokens
                ),
            });
        }
        if self.payload_sha256.len() != 64
            || !self
                .payload_sha256
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        {
            return Err(DistributedError::Rejected {
                code: TransferRejectCode::InvalidMetadata,
                message: "payload_sha256 must be a 64-char lowercase hex string".to_string(),
            });
        }
        Ok(())
    }
}

/// Machine-readable rejection reason returned by a decode worker.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TransferRejectCode {
    /// Sender used an unknown or unsupported wire protocol version.
    UnsupportedVersion,
    /// Model revision, adapter, tokenizer hash, dtype, or KV geometry did not match.
    ModelIdentityMismatch,
    /// Verified payload SHA-256 did not match `KvTransferMetadata::payload_sha256`.
    ChecksumMismatch,
    /// Received byte count did not match declared geometry byte count.
    PayloadSizeMismatch,
    /// Transfer was aborted by cooperative cancellation.
    Cancelled,
    /// Decode worker has insufficient free KV blocks or active session capacity.
    CapacityExceeded,
    /// Malformed metadata fields or invalid sizes.
    InvalidMetadata,
    /// Idempotency key already exists with a different payload digest/request.
    IdempotencyConflict,
    /// Unexpected internal decode worker failure.
    InternalError,
}

/// Control-plane acknowledgment emitted by a decode worker during the 2-step handshake.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum TransferAck {
    /// Header passed version, model identity, and capacity checks; ready for payload chunks.
    Ready {
        /// Echoed transfer identifier.
        transfer_id: String,
    },
    /// Payload streamed, SHA-256 verified, and imported into fresh decode KV blocks.
    Accepted {
        /// Echoed transfer identifier.
        transfer_id: String,
        /// Unique decode session handle created on this decode worker.
        session_id: String,
        /// Exact bytes verified and imported.
        bytes_received: u64,
        /// Verified SHA-256 hex digest.
        verified_sha256: String,
        /// Physical block IDs allocated on the decode worker (independent of prefill IDs).
        decode_block_ids: Vec<u32>,
    },
    /// Idempotent retry matched an existing accepted session on this decode worker.
    DuplicateCached {
        /// Echoed transfer identifier.
        transfer_id: String,
        /// Previously created session identifier.
        existing_session_id: String,
        /// Physical block IDs of the existing session (if still live).
        decode_block_ids: Vec<u32>,
    },
    /// Transfer rejected with explicit machine-readable code; zero KV blocks leaked.
    Rejected {
        /// Machine-readable failure class.
        code: TransferRejectCode,
        /// Diagnostic message.
        message: String,
    },
}

/// Writes the versioned request header frame: `[FKVT 4B][version u16 LE][len u32 LE][json]`.
pub async fn write_header_frame<W: AsyncWrite + Unpin>(
    writer: &mut W,
    wire_version: u16,
    metadata: &KvTransferMetadata,
) -> DistributedResult<()> {
    let json = serde_json::to_vec(metadata).map_err(|e| DistributedError::Serialization {
        context: "serialize KvTransferMetadata".to_string(),
        message: e.to_string(),
    })?;
    if json.is_empty() || json.len() > MAX_HEADER_BYTES {
        return Err(DistributedError::InvalidFrame {
            message: format!(
                "serialized header length ({}) out of bounds 1..={MAX_HEADER_BYTES}",
                json.len()
            ),
        });
    }
    let len_u32 = u32::try_from(json.len()).map_err(|_| DistributedError::InvalidFrame {
        message: "header length exceeds u32".to_string(),
    })?;
    writer
        .write_all(&KV_TRANSFER_MAGIC)
        .await
        .map_err(|e| DistributedError::io("write header magic", e))?;
    writer
        .write_all(&wire_version.to_le_bytes())
        .await
        .map_err(|e| DistributedError::io("write header version", e))?;
    writer
        .write_all(&len_u32.to_le_bytes())
        .await
        .map_err(|e| DistributedError::io("write header length", e))?;
    writer
        .write_all(&json)
        .await
        .map_err(|e| DistributedError::io("write header JSON", e))?;
    writer
        .flush()
        .await
        .map_err(|e| DistributedError::io("flush header frame", e))?;
    Ok(())
}

/// Reads and bounds-checks the request header frame, returning `(wire_version, metadata)`.
pub async fn read_header_frame<R: AsyncRead + Unpin>(
    reader: &mut R,
) -> DistributedResult<(u16, KvTransferMetadata)> {
    let mut prefix = [0u8; 10];
    reader
        .read_exact(&mut prefix)
        .await
        .map_err(|e| DistributedError::io("read header prefix", e))?;
    if prefix[0..4] != KV_TRANSFER_MAGIC {
        return Err(DistributedError::InvalidFrame {
            message: format!("invalid KV transfer magic: {:?}", &prefix[0..4]),
        });
    }
    let wire_version = u16::from_le_bytes([prefix[4], prefix[5]]);
    let header_len = u32::from_le_bytes([prefix[6], prefix[7], prefix[8], prefix[9]]) as usize;
    if header_len == 0 || header_len > MAX_HEADER_BYTES {
        return Err(DistributedError::InvalidFrame {
            message: format!(
                "header length ({header_len}) outside allowed bounds 1..={MAX_HEADER_BYTES}"
            ),
        });
    }
    let mut buf = vec![0u8; header_len];
    reader
        .read_exact(&mut buf)
        .await
        .map_err(|e| DistributedError::io("read header JSON body", e))?;
    if wire_version != KV_TRANSFER_PROTOCOL_VERSION {
        return Err(DistributedError::Rejected {
            code: TransferRejectCode::UnsupportedVersion,
            message: format!(
                "unsupported wire protocol version {wire_version}, expected {KV_TRANSFER_PROTOCOL_VERSION}"
            ),
        });
    }
    let metadata: KvTransferMetadata =
        serde_json::from_slice(&buf).map_err(|e| DistributedError::Serialization {
            context: "deserialize KvTransferMetadata".to_string(),
            message: e.to_string(),
        })?;
    Ok((wire_version, metadata))
}

/// Writes a bounded reply frame: `[FAKV 4B][len u32 LE][TransferAck JSON]`.
pub async fn write_ack_frame<W: AsyncWrite + Unpin>(
    writer: &mut W,
    ack: &TransferAck,
) -> DistributedResult<()> {
    let json = serde_json::to_vec(ack).map_err(|e| DistributedError::Serialization {
        context: "serialize TransferAck".to_string(),
        message: e.to_string(),
    })?;
    if json.is_empty() || json.len() > MAX_HEADER_BYTES {
        return Err(DistributedError::InvalidFrame {
            message: format!("ack length ({}) out of bounds", json.len()),
        });
    }
    let len_u32 = u32::try_from(json.len()).map_err(|_| DistributedError::InvalidFrame {
        message: "ack length exceeds u32".to_string(),
    })?;
    writer
        .write_all(&KV_ACK_MAGIC)
        .await
        .map_err(|e| DistributedError::io("write ack magic", e))?;
    writer
        .write_all(&len_u32.to_le_bytes())
        .await
        .map_err(|e| DistributedError::io("write ack length", e))?;
    writer
        .write_all(&json)
        .await
        .map_err(|e| DistributedError::io("write ack JSON", e))?;
    writer
        .flush()
        .await
        .map_err(|e| DistributedError::io("flush ack frame", e))?;
    Ok(())
}

/// Reads and bounds-checks a reply frame from a decode worker.
pub async fn read_ack_frame<R: AsyncRead + Unpin>(
    reader: &mut R,
) -> DistributedResult<TransferAck> {
    let mut prefix = [0u8; 8];
    reader
        .read_exact(&mut prefix)
        .await
        .map_err(|e| DistributedError::io("read ack prefix", e))?;
    if prefix[0..4] != KV_ACK_MAGIC {
        return Err(DistributedError::InvalidFrame {
            message: format!("invalid KV ack magic: {:?}", &prefix[0..4]),
        });
    }
    let len = u32::from_le_bytes([prefix[4], prefix[5], prefix[6], prefix[7]]) as usize;
    if len == 0 || len > MAX_HEADER_BYTES {
        return Err(DistributedError::InvalidFrame {
            message: format!("ack length ({len}) outside allowed bounds"),
        });
    }
    let mut buf = vec![0u8; len];
    reader
        .read_exact(&mut buf)
        .await
        .map_err(|e| DistributedError::io("read ack JSON body", e))?;
    serde_json::from_slice(&buf).map_err(|e| DistributedError::Serialization {
        context: "deserialize TransferAck".to_string(),
        message: e.to_string(),
    })
}

/// Writes one payload chunk (`CHUNK_TAG_DATA`), EOF (`CHUNK_TAG_EOF`), or cancel (`CHUNK_TAG_CANCEL`).
pub async fn write_chunk_frame<W: AsyncWrite + Unpin>(
    writer: &mut W,
    tag: u8,
    data: &[u8],
) -> DistributedResult<()> {
    if data.len() > MAX_CHUNK_BYTES {
        return Err(DistributedError::InvalidFrame {
            message: format!(
                "chunk size ({}) exceeds MAX_CHUNK_BYTES ({MAX_CHUNK_BYTES})",
                data.len()
            ),
        });
    }
    let len_u32 = u32::try_from(data.len()).map_err(|_| DistributedError::InvalidFrame {
        message: "chunk length exceeds u32".to_string(),
    })?;
    let mut hdr = [0u8; 5];
    hdr[0] = tag;
    hdr[1..5].copy_from_slice(&len_u32.to_le_bytes());
    writer
        .write_all(&hdr)
        .await
        .map_err(|e| DistributedError::io("write chunk header", e))?;
    if !data.is_empty() {
        writer
            .write_all(data)
            .await
            .map_err(|e| DistributedError::io("write chunk data", e))?;
    }
    Ok(())
}

/// One decoded chunk frame read from the wire.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChunkFrame {
    /// Raw payload bytes.
    Data(Vec<u8>),
    /// Clean end-of-payload marker.
    Eof,
    /// Explicit mid-flight sender cancellation.
    Cancel,
}

/// Reads the next chunk frame while enforcing `MAX_CHUNK_BYTES`.
pub async fn read_chunk_frame<R: AsyncRead + Unpin>(
    reader: &mut R,
) -> DistributedResult<ChunkFrame> {
    let mut hdr = [0u8; 5];
    reader
        .read_exact(&mut hdr)
        .await
        .map_err(|e| DistributedError::io("read chunk header", e))?;
    let tag = hdr[0];
    let len = u32::from_le_bytes([hdr[1], hdr[2], hdr[3], hdr[4]]) as usize;
    match tag {
        CHUNK_TAG_DATA => {
            if len == 0 || len > MAX_CHUNK_BYTES {
                return Err(DistributedError::InvalidFrame {
                    message: format!("invalid DATA chunk length {len}"),
                });
            }
            let mut data = vec![0u8; len];
            reader
                .read_exact(&mut data)
                .await
                .map_err(|e| DistributedError::io("read chunk data", e))?;
            Ok(ChunkFrame::Data(data))
        }
        CHUNK_TAG_EOF => {
            if len != 0 {
                return Err(DistributedError::InvalidFrame {
                    message: format!("EOF chunk must have len 0, got {len}"),
                });
            }
            Ok(ChunkFrame::Eof)
        }
        CHUNK_TAG_CANCEL => {
            if len != 0 {
                return Err(DistributedError::InvalidFrame {
                    message: format!("CANCEL chunk must have len 0, got {len}"),
                });
            }
            Ok(ChunkFrame::Cancel)
        }
        other => Err(DistributedError::InvalidFrame {
            message: format!("unknown chunk frame tag 0x{other:02x}"),
        }),
    }
}
