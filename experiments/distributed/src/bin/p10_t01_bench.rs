//! P10-T01 Loopback TCP KV Transfer Microbenchmark (CPU Fixtures Only).
//!
//! Measures real single-host `127.0.0.1` TCP KV transfer latency, SHA-256 verification
//! cost, and effective throughput across Qwen2.5-0.5B-scale KV payload sizes
//! (`0.75 MiB` through `24.0 MiB`, matching `64..2048` tokens of Qwen2.5-0.5B BF16 KV).
//!
//! HONESTY LABEL: This measures host CPU loopback TCP sockets (`127.0.0.1`), NOT GPU
//! VRAM-to-VRAM transfer, NVLink, or InfiniBand/RoCE GPUDirect RDMA.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use ferrum_core::DType;
use ferrum_distributed::{
    CancellationFlag, CpuDecodeWorker, DEFAULT_TRANSFER_CHUNK_BYTES, DecodeWorker,
    KV_TRANSFER_PROTOCOL_VERSION, KvTransferMetadata, ModelIdentity, PrefillArtifact,
    TcpDecodeServer, TcpDecodeServerConfig, TcpKvTransferClient, TransferAck, sha256_hex,
};
use ferrum_engine::CpuQwen2Engine;
use ferrum_kv::{KvCacheGeometry, PrefixNamespace};
use ferrum_model::fixture::write_synthetic_qwen2_checkpoint;
use ferrum_model::{Qwen2Config, WeightLoadDType, load_qwen2_weights};
use serde::Serialize;

#[derive(Debug, Serialize)]
struct SizeBenchmarkRow {
    equivalent_qwen05b_bf16_tokens: usize,
    cpu_f32_fixture_tokens: usize,
    payload_bytes: usize,
    payload_mib: f64,
    warmup_iters: usize,
    measured_iters: usize,
    sha256_only_median_ms: f64,
    transfer_p50_ms: f64,
    transfer_p95_ms: f64,
    transfer_mean_ms: f64,
    effective_mib_per_sec: f64,
    effective_gbps: f64,
}

#[derive(Debug, Serialize)]
struct LoopbackBenchReport {
    experiment: &'static str,
    disclaimer: &'static str,
    transport: &'static str,
    chunk_bytes: usize,
    checksum: &'static str,
    rows: Vec<SizeBenchmarkRow>,
}

fn percentile_ms(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

#[tokio::main]
async fn main() {
    let mut output_path: Option<PathBuf> = None;
    let args: Vec<String> = std::env::args().collect();
    for i in 1..args.len() {
        if args[i] == "--output" && i + 1 < args.len() {
            output_path = Some(PathBuf::from(&args[i + 1]));
        }
    }

    // Build a tiny-vocab / full-KV-geometry Qwen2 fixture matching Qwen2.5-0.5B's KV dims:
    // L = 24, H_kv = 2, head_dim = 64 -> in CPU FP32: 24 KiB/token (exact 2x BF16's 12 KiB/token).
    // So 32..1024 FP32 tokens span the exact byte range 0.75 MiB..24.0 MiB (64..2048 BF16 tokens)!
    let cfg = Qwen2Config::new_validated(
        32,          // tiny vocab so weights stay < 1 MiB
        128,         // hidden_size = 2 * 64
        128,         // intermediate_size
        24,          // num_hidden_layers (matches Qwen2.5-0.5B)
        2,           // num_attention_heads
        2,           // num_key_value_heads (matches Qwen2.5-0.5B)
        2048,        // max_position_embeddings
        1e-6,        // rms_norm_eps
        1_000_000.0, // rope_theta
        true,        // tie_word_embeddings
        vec![2, 1],
    )
    .expect("valid bench config");

    let tmp = std::env::temp_dir().join(format!("ferrum_p10_t01_bench_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    write_synthetic_qwen2_checkpoint(&tmp, &cfg, DType::F32, 777).expect("write bench fixture");
    let weights = load_qwen2_weights(&tmp, &cfg, WeightLoadDType::F32).expect("load bench weights");
    let engine = Arc::new(CpuQwen2Engine::from_weights(&weights).expect("bench engine"));
    let _ = std::fs::remove_dir_all(&tmp);

    let geom = KvCacheGeometry::new(24, 2, 64, DType::F32, 16).expect("geom");
    assert_eq!(geom.bytes_per_token().expect("bpt"), 24 * 1024);

    let identity = ModelIdentity::new(
        "bench/qwen2-kv-geometry-f32",
        "bench-fixture-p10-t01-v1",
        "base",
        PrefixNamespace::fingerprint_bytes(&[b"p10-t01-bench-v1"]),
        geom,
    )
    .expect("identity");

    // 96 blocks * 16 tokens = 1,536 token slots (36 MiB CPU pool) -> comfortably holds 1,024 tokens.
    let decode_worker = Arc::new(
        CpuDecodeWorker::new(
            "decode-bench-0",
            identity.clone(),
            Arc::clone(&engine),
            96,
            4,
        )
        .expect("decode worker"),
    );
    let server = TcpDecodeServer::start(
        TcpDecodeServerConfig::loopback_ephemeral(),
        Arc::clone(&decode_worker),
    )
    .await
    .expect("start loopback server");
    let client = TcpKvTransferClient::default();

    let token_counts = [32usize, 128, 256, 512, 1024]; // 0.75, 3.0, 6.0, 12.0, 24.0 MiB
    let warmup_iters = 5usize;
    let measured_iters = 30usize;
    let mut rows = Vec::new();

    for &f32_tokens in &token_counts {
        let payload_bytes = geom.bytes_for_tokens(f32_tokens).expect("bytes");
        let payload: Vec<u8> = (0..payload_bytes)
            .map(|i| ((i * 31) & 0xFF) as u8)
            .collect();

        // Measure pure CPU SHA-256 baseline over the payload.
        let mut sha_samples = Vec::with_capacity(measured_iters);
        let mut digest = String::new();
        for _ in 0..warmup_iters {
            digest = sha256_hex(&payload);
        }
        for _ in 0..measured_iters {
            let t0 = Instant::now();
            digest = sha256_hex(&payload);
            sha_samples.push(t0.elapsed().as_secs_f64() * 1_000.0);
        }
        sha_samples.sort_by(f64::total_cmp);
        let sha256_only_median_ms = percentile_ms(&sha_samples, 0.50);

        let prompt_tokens: Vec<u32> = (0..f32_tokens).map(|i| ((i % 24) + 4) as u32).collect();
        let mut samples = Vec::with_capacity(measured_iters);

        for iter in 0..(warmup_iters + measured_iters) {
            let metadata = KvTransferMetadata {
                protocol_version: KV_TRANSFER_PROTOCOL_VERSION,
                transfer_id: format!("bench-{f32_tokens}-{iter}"),
                request_id: format!("req-{f32_tokens}-{iter}"),
                idempotency_key: format!("idem-{f32_tokens}-{iter}"),
                tenant_id: "bench-tenant".to_string(),
                source_worker_id: "prefill-bench-0".to_string(),
                model_identity: identity.clone(),
                num_tokens: f32_tokens,
                prompt_tokens: prompt_tokens.clone(),
                first_token: 4,
                rng_seed: 0,
                rng_steps_consumed: 0,
                payload_bytes: payload.len() as u64,
                payload_sha256: digest.clone(),
                chunk_bytes: DEFAULT_TRANSFER_CHUNK_BYTES,
            };
            let artifact = PrefillArtifact {
                metadata,
                payload_bytes: payload.clone(),
                prefix_matched_tokens: 0,
                prefill_ms: 0.0,
                prefill_block_ids: Vec::new(),
            };

            let (ack, xfer_ms) = client
                .send_kv(server.local_addr(), &artifact, &CancellationFlag::new())
                .await
                .expect("bench send_kv");
            let session_id = match ack {
                TransferAck::Accepted { session_id, .. } => session_id,
                other => panic!("unexpected ack: {other:?}"),
            };
            decode_worker
                .abort_session(&session_id)
                .expect("release bench session");

            if iter >= warmup_iters {
                samples.push(xfer_ms);
            }
        }

        assert_eq!(decode_worker.kv_stats().allocated_blocks, 0);
        samples.sort_by(f64::total_cmp);
        let p50 = percentile_ms(&samples, 0.50);
        let p95 = percentile_ms(&samples, 0.95);
        let mean = samples.iter().sum::<f64>() / (samples.len() as f64);
        let mib = payload_bytes as f64 / (1024.0 * 1024.0);
        let eff_mib_s = mib / (p50 / 1_000.0);
        let eff_gbps = (payload_bytes as f64 * 8.0) / (p50 * 1_000_000.0);

        rows.push(SizeBenchmarkRow {
            equivalent_qwen05b_bf16_tokens: f32_tokens * 2,
            cpu_f32_fixture_tokens: f32_tokens,
            payload_bytes,
            payload_mib: (mib * 100.0).round() / 100.0,
            warmup_iters,
            measured_iters,
            sha256_only_median_ms: (sha256_only_median_ms * 1000.0).round() / 1000.0,
            transfer_p50_ms: (p50 * 1000.0).round() / 1000.0,
            transfer_p95_ms: (p95 * 1000.0).round() / 1000.0,
            transfer_mean_ms: (mean * 1000.0).round() / 1000.0,
            effective_mib_per_sec: (eff_mib_s * 10.0).round() / 10.0,
            effective_gbps: (eff_gbps * 100.0).round() / 100.0,
        });
    }

    server.shutdown().await;

    let report = LoopbackBenchReport {
        experiment: "P10-T01 Loopback TCP KV Transfer Microbenchmark",
        disclaimer: "SINGLE-HOST CPU LOOPBACK TCP (127.0.0.1) FIXTURE MEASUREMENT — NOT GPU RDMA, NVLINK, OR MULTI-GPU HARDWARE",
        transport: "TCP 127.0.0.1 (TCP_NODELAY, 2-step versioned handshake + chunked stream + SHA-256 + CpuPagedKvPool import)",
        chunk_bytes: DEFAULT_TRANSFER_CHUNK_BYTES,
        checksum: "SHA-256 (sha2 0.11.3)",
        rows,
    };

    let json = serde_json::to_string_pretty(&report).expect("serialize json");
    if let Some(path) = output_path {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).expect("create output dir");
        }
        std::fs::write(&path, &json).expect("write output json");
        eprintln!(
            "Wrote P10-T01 loopback TCP KV benchmark to {}",
            path.display()
        );
    }
    println!("{json}");
}
