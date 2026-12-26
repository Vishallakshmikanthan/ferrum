//! P10-T01 integration tests: disaggregated prefill/decode worker interfaces,
//! versioned loopback TCP KV transfer, bit-for-bit parity vs monolithic execution,
//! model identity checks, SHA-256 corruption detection, truncation recovery,
//! cooperative mid-transfer cancellation, and fail-closed loopback bind checks.

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use ferrum_core::DType;
use ferrum_distributed::{
    CancellationFlag, CpuDecodeWorker, CpuPrefillWorker, DecodeWorker, DistributedError,
    ModelIdentity, PrefillRequest, PrefillWorker, TcpDecodeServer, TcpDecodeServerConfig,
    TcpKvTransferClient, TransferAck, TransferFaultOptions,
};
use ferrum_engine::{CpuQwen2Engine, SamplingParams, generate_tokens};
use ferrum_kv::{KvCacheGeometry, PrefixNamespace};
use ferrum_model::fixture::{tiny_test_qwen2_config, write_synthetic_qwen2_checkpoint};
use ferrum_model::{WeightLoadDType, load_qwen2_weights};

struct FixtureBundle {
    engine: Arc<CpuQwen2Engine>,
    identity: ModelIdentity,
    eos_ids: Vec<u32>,
}

fn build_synthetic_fixture(tag: &str) -> FixtureBundle {
    let tmp = std::env::temp_dir().join(format!("ferrum_p10_t01_{}_{}", tag, std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let cfg = tiny_test_qwen2_config();
    write_synthetic_qwen2_checkpoint(&tmp, &cfg, DType::F32, 4242).expect("write fixture");
    let weights = load_qwen2_weights(&tmp, &cfg, WeightLoadDType::F32).expect("load weights");
    let engine = Arc::new(CpuQwen2Engine::from_weights(&weights).expect("cpu engine"));
    let _ = std::fs::remove_dir_all(&tmp);

    let geom = KvCacheGeometry::new(
        cfg.num_hidden_layers,
        cfg.num_key_value_heads,
        cfg.head_dim(),
        DType::F32,
        4, // block_size=4 so a 10-token prompt exercises 2 full blocks + 2-token partial tail
    )
    .expect("geometry");

    let tok_hash = PrefixNamespace::fingerprint_bytes(&[b"tiny-qwen2-cfg-v1", b"synthetic-tok"]);
    let identity = ModelIdentity::new(
        "synthetic/qwen2-tiny",
        "0123456789abcdef0123456789abcdef01234567",
        "base",
        tok_hash,
        geom,
    )
    .expect("identity");

    FixtureBundle {
        engine,
        identity,
        eos_ids: cfg.eos_token_ids(),
    }
}

#[tokio::test]
async fn disaggregated_loopback_tcp_matches_monolithic_greedy_and_seeded_bit_for_bit() {
    let fx = build_synthetic_fixture("parity");
    let prompt = vec![4u32, 7, 11, 15, 19, 23, 27, 5, 9, 13]; // 10 tokens (2 full blocks + 2 tail)

    let prefill_worker = CpuPrefillWorker::new(
        "prefill-0",
        fx.identity.clone(),
        Arc::clone(&fx.engine),
        32,
        true,
    )
    .expect("prefill worker");
    let decode_worker = Arc::new(
        CpuDecodeWorker::new(
            "decode-0",
            fx.identity.clone(),
            Arc::clone(&fx.engine),
            32,
            8,
        )
        .expect("decode worker"),
    );
    // Pin 5 dummy blocks on decode worker so incoming KV MUST remap onto distinct physical IDs!
    decode_worker
        .shift_physical_block_ids_for_test(5)
        .expect("shift block ids");

    let server = TcpDecodeServer::start(
        TcpDecodeServerConfig::loopback_ephemeral(),
        Arc::clone(&decode_worker),
    )
    .await
    .expect("start loopback decode server");
    let client = TcpKvTransferClient::default();

    // Test BOTH greedy and seeded stochastic decoding!
    let sampling_modes = [
        ("greedy", SamplingParams::greedy(12, fx.eos_ids.clone())),
        (
            "seeded-stochastic",
            SamplingParams {
                temperature: 0.8,
                top_k: 8,
                top_p: 0.9,
                seed: 1337,
                max_new_tokens: 12,
                eos_token_ids: fx.eos_ids.clone(),
            },
        ),
    ];

    for (idx, (label, params)) in sampling_modes.iter().enumerate() {
        let mono =
            generate_tokens(fx.engine.as_ref(), &prompt, params, 64).expect("monolithic generate");

        let req = PrefillRequest::new(
            format!("req-{label}"),
            format!("idem-{label}-{idx}"),
            "tenant-alpha",
            prompt.clone(),
            params.clone(),
        );
        let cancel = CancellationFlag::new();
        let artifact = prefill_worker
            .run_prefill(&req, &cancel)
            .expect("prefill artifact");

        // Second request under same tenant reuses 2 full blocks (8 tokens) from prefill prefix cache!
        if idx == 0 {
            assert_eq!(artifact.prefix_matched_tokens, 0);
        } else {
            assert_eq!(artifact.prefix_matched_tokens, 8);
        }

        // Prefill worker already released active sequence blocks (only sealed prefix blocks remain in LRU).
        assert_eq!(prefill_worker.kv_stats().allocated_blocks, 0);
        assert_eq!(prefill_worker.kv_stats().cached_evictable_blocks, 2);

        let (ack, _xfer_ms) = client
            .send_kv(server.local_addr(), &artifact, &cancel)
            .await
            .expect("tcp transfer");

        let (session_id, decode_blocks) = match ack {
            TransferAck::Accepted {
                session_id,
                bytes_received,
                verified_sha256,
                decode_block_ids,
                ..
            } => {
                assert_eq!(bytes_received, artifact.metadata.payload_bytes);
                assert_eq!(verified_sha256, artifact.metadata.payload_sha256);
                (session_id, decode_block_ids)
            }
            other => panic!("expected TransferAck::Accepted for {label}, got {other:?}"),
        };

        // Prove physical block IDs are completely independent across workers!
        assert_ne!(
            decode_blocks, artifact.prefill_block_ids,
            "decode worker must remap KV onto its own physical block IDs"
        );
        assert_eq!(decode_worker.kv_stats().active_sessions, 1);

        let disagg = decode_worker
            .run_decode(&session_id, params, &cancel)
            .expect("decode run");

        assert_eq!(
            disagg.generated_tokens, mono.generated_tokens,
            "{label}: disaggregated tokens must match monolithic bit-for-bit"
        );
        assert_eq!(disagg.stop_reason, mono.stop_reason);

        // Zero leaked KV blocks after decode completes.
        assert_eq!(decode_worker.kv_stats().allocated_blocks, 0);
        assert_eq!(decode_worker.kv_stats().active_sessions, 0);
    }

    // Verify strict tenant isolation on prefill worker's local prefix cache.
    let other_tenant_req = PrefillRequest::new(
        "req-beta",
        "idem-beta",
        "tenant-beta",
        prompt,
        SamplingParams::greedy(4, fx.eos_ids.clone()),
    );
    let beta_artifact = prefill_worker
        .run_prefill(&other_tenant_req, &CancellationFlag::new())
        .expect("beta prefill");
    assert_eq!(
        beta_artifact.prefix_matched_tokens, 0,
        "tenant-beta must NEVER hit tenant-alpha's prefix blocks"
    );

    decode_worker
        .release_test_offset_blocks()
        .expect("release offset");
    assert_eq!(decode_worker.kv_stats().allocated_blocks, 0);
    server.shutdown().await;
}

#[tokio::test]
async fn rejects_unsupported_protocol_version_and_model_identity_mismatches_with_zero_leaks() {
    let fx = build_synthetic_fixture("rejects");
    let prefill_worker = CpuPrefillWorker::new(
        "prefill-0",
        fx.identity.clone(),
        Arc::clone(&fx.engine),
        16,
        false,
    )
    .expect("prefill");
    let decode_worker = Arc::new(
        CpuDecodeWorker::new(
            "decode-0",
            fx.identity.clone(),
            Arc::clone(&fx.engine),
            16,
            4,
        )
        .expect("decode"),
    );
    let server = TcpDecodeServer::start(
        TcpDecodeServerConfig::loopback_ephemeral(),
        Arc::clone(&decode_worker),
    )
    .await
    .expect("server");
    let client = TcpKvTransferClient::default();

    let req = PrefillRequest::new(
        "req-1",
        "idem-1",
        "tenant-a",
        vec![4, 5, 6, 7, 8, 9],
        SamplingParams::greedy(4, fx.eos_ids.clone()),
    );
    let base_artifact = prefill_worker
        .run_prefill(&req, &CancellationFlag::new())
        .expect("prefill");

    // 1. Unsupported wire version (99)
    let err = client
        .send_kv_with_faults(
            server.local_addr(),
            &base_artifact,
            &CancellationFlag::new(),
            TransferFaultOptions {
                override_wire_version: Some(99),
                ..Default::default()
            },
        )
        .await
        .expect_err("version 99 must fail");
    assert!(matches!(
        err,
        DistributedError::Rejected {
            code: ferrum_distributed::TransferRejectCode::UnsupportedVersion,
            ..
        }
    ));
    assert!(!err.is_retryable());
    assert_eq!(decode_worker.kv_stats().allocated_blocks, 0);

    // 2. Every ModelIdentity mismatch axis must fail with ModelIdentityMismatch & 0 leaks.
    let mut bad_rev = base_artifact.clone();
    bad_rev.metadata.model_identity.model_revision = "deadbeef".repeat(5);

    let mut bad_adapter = base_artifact.clone();
    bad_adapter.metadata.model_identity.adapter_id = "lora-v9".to_string();

    let mut bad_tok = base_artifact.clone();
    bad_tok.metadata.model_identity.tokenizer_config_hash = "00".repeat(32);

    let mut bad_model = base_artifact.clone();
    bad_model.metadata.model_identity.model_id = "other/model".to_string();

    let mut bad_dtype = base_artifact.clone();
    bad_dtype.metadata.model_identity.dtype = DType::Bf16;
    bad_dtype.metadata.model_identity.geometry.dtype = DType::Bf16;
    bad_dtype.metadata.payload_bytes /= 2;

    for (name, bad) in [
        ("revision", bad_rev),
        ("adapter", bad_adapter),
        ("tokenizer", bad_tok),
        ("model_id", bad_model),
        ("dtype", bad_dtype),
    ] {
        let err = client
            .send_kv(server.local_addr(), &bad, &CancellationFlag::new())
            .await
            .expect_err(&format!("{name} mismatch must be rejected"));
        assert!(
            matches!(
                err,
                DistributedError::Rejected {
                    code: ferrum_distributed::TransferRejectCode::ModelIdentityMismatch,
                    ..
                }
            ),
            "{name} expected ModelIdentityMismatch, got {err:?}"
        );
        assert!(!err.is_retryable());
        assert_eq!(decode_worker.kv_stats().allocated_blocks, 0);
        assert_eq!(decode_worker.kv_stats().active_sessions, 0);
    }

    server.shutdown().await;
}

#[tokio::test]
async fn detects_corruption_truncation_and_mid_transfer_cancellation_with_zero_leaks() {
    let fx = build_synthetic_fixture("faults");
    let prefill_worker = CpuPrefillWorker::new(
        "prefill-0",
        fx.identity.clone(),
        Arc::clone(&fx.engine),
        16,
        false,
    )
    .expect("prefill");
    let decode_worker = Arc::new(
        CpuDecodeWorker::new(
            "decode-0",
            fx.identity.clone(),
            Arc::clone(&fx.engine),
            16,
            4,
        )
        .expect("decode"),
    );
    let server = TcpDecodeServer::start(
        TcpDecodeServerConfig::loopback_ephemeral(),
        Arc::clone(&decode_worker),
    )
    .await
    .expect("server");
    let client = TcpKvTransferClient::default();

    // 10 tokens = 1,280 bytes; chunk_bytes = 128 -> 10 streaming TCP chunks.
    let mut req = PrefillRequest::new(
        "req-faults",
        "idem-corrupt",
        "tenant-a",
        vec![4, 5, 6, 7, 8, 9, 10, 11, 12, 13],
        SamplingParams::greedy(4, fx.eos_ids.clone()),
    );
    req.chunk_bytes = 128;
    let artifact = prefill_worker
        .run_prefill(&req, &CancellationFlag::new())
        .expect("prefill");
    assert_eq!(artifact.payload_bytes.len(), 1280);

    // 1. Single-bit payload corruption -> ChecksumMismatch + 0 leaks
    let err = client
        .send_kv_with_faults(
            server.local_addr(),
            &artifact,
            &CancellationFlag::new(),
            TransferFaultOptions {
                corrupt_payload_byte_at: Some(500),
                ..Default::default()
            },
        )
        .await
        .expect_err("corrupted byte must fail SHA-256");
    assert!(matches!(
        err,
        DistributedError::Rejected {
            code: ferrum_distributed::TransferRejectCode::ChecksumMismatch,
            ..
        }
    ));
    assert!(err.is_retryable());
    assert_eq!(decode_worker.kv_stats().allocated_blocks, 0);

    // 2. Mid-stream TCP truncation -> TransportIo error + 0 server leaks
    let err = client
        .send_kv_with_faults(
            server.local_addr(),
            &artifact,
            &CancellationFlag::new(),
            TransferFaultOptions {
                truncate_after_chunks: Some(3),
                ..Default::default()
            },
        )
        .await
        .expect_err("truncated stream must fail");
    assert!(matches!(err, DistributedError::TransportIo { .. }));
    tokio::time::sleep(Duration::from_millis(30)).await;
    assert_eq!(decode_worker.kv_stats().allocated_blocks, 0);
    assert_eq!(decode_worker.kv_stats().active_sessions, 0);

    // 3. Cooperative mid-transfer cancellation -> Cancelled + 0 leaks on both workers
    let cancel = CancellationFlag::new();
    let err = client
        .send_kv_with_faults(
            server.local_addr(),
            &artifact,
            &cancel,
            TransferFaultOptions {
                cancel_after_chunks: Some(4),
                ..Default::default()
            },
        )
        .await
        .expect_err("cancelled transfer must abort");
    assert!(matches!(err, DistributedError::Cancelled { .. }));
    assert!(!err.is_retryable());
    assert!(cancel.is_cancelled());
    tokio::time::sleep(Duration::from_millis(30)).await;
    assert_eq!(prefill_worker.kv_stats().allocated_blocks, 0);
    assert_eq!(decode_worker.kv_stats().allocated_blocks, 0);
    assert_eq!(decode_worker.kv_stats().active_sessions, 0);

    // 4. Server remains 100% healthy and accepts the clean retry immediately after all 3 faults!
    let (ack, _) = client
        .send_kv(server.local_addr(), &artifact, &CancellationFlag::new())
        .await
        .expect("clean retry after faults must succeed");
    let session_id = match ack {
        TransferAck::Accepted { session_id, .. } => session_id,
        other => panic!("expected Accepted, got {other:?}"),
    };
    assert!(
        decode_worker
            .abort_session(&session_id)
            .expect("abort session")
    );
    assert_eq!(decode_worker.kv_stats().allocated_blocks, 0);
    assert_eq!(decode_worker.kv_stats().active_sessions, 0);

    server.shutdown().await;
}

#[tokio::test]
async fn refuses_non_loopback_bind_without_explicit_opt_in() {
    let fx = build_synthetic_fixture("bind");
    let decode_worker = Arc::new(
        CpuDecodeWorker::new("decode-0", fx.identity, Arc::clone(&fx.engine), 8, 2)
            .expect("decode"),
    );
    let cfg = TcpDecodeServerConfig {
        bind_addr: SocketAddr::from(([0, 0, 0, 0], 0)),
        allow_non_loopback: false,
        io_timeout: Duration::from_secs(5),
    };
    let err = TcpDecodeServer::start(cfg, decode_worker)
        .await
        .expect_err("0.0.0.0 bind must be refused by default");
    assert!(matches!(err, DistributedError::UnsafeBindAddress { .. }));
}
