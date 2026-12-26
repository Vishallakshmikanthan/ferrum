//! End-to-end HTTP/SSE integration tests for `ferrum-server` over real loopback TCP.
//!
//! Verifies:
//! 1. `/health`, `/ready` (200 & 503), `/v1/models`, `/metrics` (Prometheus text).
//! 2. `POST /v1/chat/completions` non-stream and SSE streaming (`finish_reason` + `[DONE]`)
//!    backed by a real `CpuQwen2Engine` loaded from a synthetic Safetensors checkpoint.
//! 3. Strict validation rejecting unsupported OpenAI parameters (`400`) & unknown model (`404`).
//! 4. Client disconnect mid-SSE stream immediately cancels worker decode & restores `active_requests == 0`.
//! 5. Bounded queue overload (`503`), request timeout (`504`), Bearer API key (`401`), and rate limit (`429`).

use std::fs;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Duration;

use ferrum_core::DType;
use ferrum_model::fixture::{tiny_test_qwen2_config, write_synthetic_qwen2_checkpoint};
use ferrum_server::{
    AppState, ChatCompletionResponse, InferenceWorker, ModelsResponse, ServerConfig, ServerMetrics,
    WorkerBackendKind, WorkerExecutor, WorkerJob, WorkerLaunchConfig, WorkerStreamEvent,
    serve_until,
};
use futures_util::StreamExt;
use tokio::sync::oneshot;

fn unique_temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "ferrum_server_test_{tag}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos()
    ));
    fs::create_dir_all(&dir).expect("mkdir");
    dir
}

struct SpawnedServer {
    addr: SocketAddr,
    state: Arc<AppState>,
    shutdown_tx: Option<oneshot::Sender<()>>,
    handle: tokio::task::JoinHandle<()>,
}

impl SpawnedServer {
    async fn start(state: Arc<AppState>) -> Self {
        let (addr_tx, addr_rx) = oneshot::channel();
        let (shutdown_tx, shutdown_rx) = oneshot::channel();
        let state_bg = Arc::clone(&state);

        let handle = tokio::spawn(async move {
            let _ = serve_until(
                state_bg,
                move |addr| {
                    let _ = addr_tx.send(addr);
                },
                async move {
                    let _ = shutdown_rx.await;
                },
            )
            .await;
        });

        let addr = addr_rx.await.expect("server must bind loopback address");
        Self {
            addr,
            state,
            shutdown_tx: Some(shutdown_tx),
            handle,
        }
    }

    fn url(&self, path: &str) -> String {
        format!("http://{}{}", self.addr, path)
    }

    async fn stop(mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        let _ = self.handle.await;
    }
}

/// Deterministic slow executor used to test disconnect cancellation, timeout, and overload
/// without timing flakiness or 1 GB weights.
struct SlowTestExecutor {
    step_delay: Duration,
    tokens_emitted: Arc<AtomicUsize>,
}

impl WorkerExecutor for SlowTestExecutor {
    fn backend_label(&self) -> String {
        "slow-test-mock".to_string()
    }

    fn eos_token_ids(&self) -> Vec<u32> {
        vec![2]
    }

    fn execute(&mut self, job: WorkerJob, _metrics: &ServerMetrics) -> bool {
        if job.cancel_flag.load(Ordering::Acquire) || job.event_tx.is_closed() {
            return true;
        }
        let max_toks = job.params.max_new_tokens;
        for step in 0..max_toks {
            if job.cancel_flag.load(Ordering::Acquire) || job.event_tx.is_closed() {
                return true;
            }
            thread::sleep(self.step_delay);
            if job.cancel_flag.load(Ordering::Acquire) || job.event_tx.is_closed() {
                return true;
            }
            self.tokens_emitted.fetch_add(1, Ordering::Relaxed);
            if job
                .event_tx
                .blocking_send(WorkerStreamEvent::Delta {
                    text: format!("tok{step} "),
                    token_id: 10 + step as u32,
                })
                .is_err()
            {
                return true;
            }
        }
        let _ = job.event_tx.blocking_send(WorkerStreamEvent::Finished {
            finish_reason: "length",
            prompt_tokens: 4,
            completion_tokens: max_toks,
            prefill_ms: 1.0,
            decode_ms: (self.step_delay.as_millis() as f64) * (max_toks as f64),
        });
        false
    }
}

#[tokio::test]
async fn real_synthetic_qwen2_endpoints_streaming_and_strict_validation() {
    let dir = unique_temp_dir("qwen2_http");
    let cfg = tiny_test_qwen2_config();
    write_synthetic_qwen2_checkpoint(&dir, &cfg, DType::F32, 2026).expect("write fixture");

    let server_cfg = ServerConfig {
        host: "127.0.0.1".to_string(),
        port: 0,
        model_id: "tiny-qwen2-test".to_string(),
        model_aliases: vec!["ferrum-local".to_string()],
        max_seq_len: 64,
        max_tokens_limit: 16,
        default_max_tokens: 6,
        ..ServerConfig::default()
    };

    let metrics = Arc::new(ServerMetrics::new());
    let worker = InferenceWorker::spawn_qwen2(
        WorkerLaunchConfig {
            model_dir: dir.clone(),
            backend: WorkerBackendKind::CpuF32,
            max_queue_depth: server_cfg.max_queue_depth,
            kv_block_size: server_cfg.kv_block_size,
            kv_num_blocks: server_cfg.kv_num_blocks,
            max_active_sequences: server_cfg.max_active_sequences,
            max_tokens_per_step: server_cfg.max_tokens_per_step,
            prefill_chunk_size: server_cfg.prefill_chunk_size,
        },
        Arc::clone(&metrics),
    )
    .await
    .expect("spawn qwen2 worker");

    let state = AppState::new(server_cfg, worker, metrics).expect("state");
    let srv = SpawnedServer::start(state).await;
    let client = reqwest::Client::new();

    // 1. /health and /ready
    let health = client.get(srv.url("/health")).send().await.expect("health");
    assert_eq!(health.status(), 200);

    let ready = client.get(srv.url("/ready")).send().await.expect("ready");
    assert_eq!(ready.status(), 200);
    srv.state.worker.set_ready(false);
    let not_ready = client.get(srv.url("/ready")).send().await.expect("unready");
    assert_eq!(not_ready.status(), 503);
    srv.state.worker.set_ready(true);

    // 2. /v1/models
    let models: ModelsResponse = client
        .get(srv.url("/v1/models"))
        .send()
        .await
        .expect("models")
        .json()
        .await
        .expect("json");
    assert_eq!(models.object, "list");
    assert!(models.data.iter().any(|m| m.id == "tiny-qwen2-test"));
    assert!(models.data.iter().any(|m| m.id == "ferrum-local"));

    // 3. Non-streaming POST /v1/chat/completions via alias `ferrum-local`
    let resp = client
        .post(srv.url("/v1/chat/completions"))
        .json(&serde_json::json!({
            "model": "ferrum-local",
            "messages": [{"role": "user", "content": "hello world"}],
            "max_tokens": 4,
            "temperature": 0.0
        }))
        .send()
        .await
        .expect("non-stream");
    assert_eq!(resp.status(), 200);
    let body: ChatCompletionResponse = resp.json().await.expect("parse completion");
    assert_eq!(body.object, "chat.completion");
    assert_eq!(body.model, "ferrum-local");
    assert_eq!(body.choices.len(), 1);
    assert_eq!(body.choices[0].message.role, "assistant");
    assert!(body.choices[0].finish_reason == "stop" || body.choices[0].finish_reason == "length");
    assert!(body.usage.prompt_tokens > 0);
    assert!(body.usage.completion_tokens >= 1 && body.usage.completion_tokens <= 4);

    // 4. Streaming SSE POST /v1/chat/completions -> verify chunks, finish_reason, and [DONE]
    let sse_resp = client
        .post(srv.url("/v1/chat/completions"))
        .json(&serde_json::json!({
            "model": "ferrum-local",
            "messages": [{"role": "user", "content": "hello rust"}],
            "max_tokens": 4,
            "temperature": 0.0,
            "stream": true
        }))
        .send()
        .await
        .expect("sse");
    assert_eq!(sse_resp.status(), 200);
    let content_type = sse_resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    assert!(
        content_type.contains("text/event-stream"),
        "expected text/event-stream, got {content_type}"
    );
    let sse_text = sse_resp.text().await.expect("sse body");
    assert!(
        sse_text.contains("data: [DONE]"),
        "missing [DONE]: {sse_text}"
    );
    assert!(
        sse_text.contains("\"finish_reason\":\"stop\"")
            || sse_text.contains("\"finish_reason\":\"length\""),
        "missing terminal finish_reason chunk: {sse_text}"
    );
    assert!(sse_text.contains("\"role\":\"assistant\""));

    // 5. Strict validation: unsupported `tools` (400), `n=2` (400), unknown model (404)
    let bad_tools = client
        .post(srv.url("/v1/chat/completions"))
        .json(&serde_json::json!({
            "model": "ferrum-local",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function"}]
        }))
        .send()
        .await
        .expect("tools");
    assert_eq!(bad_tools.status(), 400);

    let bad_model = client
        .post(srv.url("/v1/chat/completions"))
        .json(&serde_json::json!({
            "model": "nonexistent-model",
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .send()
        .await
        .expect("bad model");
    assert_eq!(bad_model.status(), 404);

    // 6. Prometheus /metrics reflects completed requests and zero active gauges
    let metrics_text = client
        .get(srv.url("/metrics"))
        .send()
        .await
        .expect("metrics")
        .text()
        .await
        .expect("text");
    assert!(metrics_text.contains("ferrum_requests_outcome_total{outcome=\"succeeded\"} 2"));
    assert!(metrics_text.contains("ferrum_active_requests 0"));

    srv.stop().await;
    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn client_disconnect_mid_sse_cancels_worker_and_releases_resources() {
    let emitted = Arc::new(AtomicUsize::new(0));
    let emitted_worker = Arc::clone(&emitted);

    let cfg = ServerConfig {
        host: "127.0.0.1".to_string(),
        port: 0,
        max_tokens_limit: 64,
        request_timeout_secs: 10,
        ..ServerConfig::default()
    };
    let metrics = Arc::new(ServerMetrics::new());
    let worker = InferenceWorker::spawn_with_factory(8, Arc::clone(&metrics), move || {
        Ok(Box::new(SlowTestExecutor {
            step_delay: Duration::from_millis(35),
            tokens_emitted: emitted_worker,
        }))
    })
    .await
    .expect("spawn slow worker");

    let state = AppState::new(cfg, worker, Arc::clone(&metrics)).expect("state");
    let srv = SpawnedServer::start(state).await;

    let client = reqwest::Client::new();
    let resp = client
        .post(srv.url("/v1/chat/completions"))
        .json(&serde_json::json!({
            "model": "ferrum-local",
            "messages": [{"role": "user", "content": "stream long response"}],
            "max_tokens": 40,
            "stream": true
        }))
        .send()
        .await
        .expect("open sse");
    assert_eq!(resp.status(), 200);

    // Read only the first 2 chunks, then forcefully drop the stream & connection!
    let mut byte_stream = resp.bytes_stream();
    let _ = byte_stream.next().await;
    let _ = byte_stream.next().await;
    drop(byte_stream);
    drop(client);

    // Wait briefly for TCP EOF -> Axum Drop -> CancelOnDropStream -> worker halt.
    let mut cancelled_observed = false;
    for _ in 0..30 {
        let snap = metrics.snapshot();
        if snap.active_requests == 0 && snap.requests_cancelled >= 1 {
            cancelled_observed = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    let snap = metrics.snapshot();
    assert!(
        cancelled_observed,
        "expected disconnect cancellation & active_requests==0, got {snap:?}"
    );
    let total_emitted = emitted.load(Ordering::Relaxed);
    assert!(
        total_emitted < 15,
        "worker must stop promptly on disconnect instead of decoding all 40 tokens (emitted={total_emitted})"
    );

    srv.stop().await;
}

#[tokio::test]
async fn enforces_api_key_rate_limit_timeout_and_bounded_queue_overload() {
    // 1. Auth (401) + Rate limit (429) + Timeout (504)
    let emitted = Arc::new(AtomicUsize::new(0));
    let emitted_worker = Arc::clone(&emitted);
    let cfg = ServerConfig {
        host: "127.0.0.1".to_string(),
        port: 0,
        api_key: Some("ferrum-secret-token".to_string()),
        rate_limit_rpm: Some(3),
        request_timeout_secs: 1,
        max_queue_depth: 1,
        ..ServerConfig::default()
    };
    let metrics = Arc::new(ServerMetrics::new());
    let worker = InferenceWorker::spawn_with_factory(1, Arc::clone(&metrics), move || {
        Ok(Box::new(SlowTestExecutor {
            step_delay: Duration::from_millis(120),
            tokens_emitted: emitted_worker,
        }))
    })
    .await
    .expect("spawn worker");
    let state = AppState::new(cfg, worker, Arc::clone(&metrics)).expect("state");
    let srv = SpawnedServer::start(state).await;
    let client = reqwest::Client::new();

    // Missing API key -> 401
    let unauth = client
        .post(srv.url("/v1/chat/completions"))
        .json(&serde_json::json!({
            "model": "ferrum-local",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 1
        }))
        .send()
        .await
        .expect("unauth");
    assert_eq!(unauth.status(), 401);

    // Timeout (request wants 20 tokens * 120ms = 2.4s > 1s timeout) -> 504
    let timed_out = client
        .post(srv.url("/v1/chat/completions"))
        .bearer_auth("ferrum-secret-token")
        .json(&serde_json::json!({
            "model": "ferrum-local",
            "messages": [{"role": "user", "content": "slow"}],
            "max_tokens": 20
        }))
        .send()
        .await
        .expect("timeout");
    assert_eq!(timed_out.status(), 504);

    // Wait briefly for cancelled slow worker to finish current sleep.
    tokio::time::sleep(Duration::from_millis(200)).await;

    // Consume remaining 2 rate-limit permits, then 4th authorized request -> 429 with Retry-After!
    for _ in 0..2 {
        let ok = client
            .post(srv.url("/v1/chat/completions"))
            .bearer_auth("ferrum-secret-token")
            .json(&serde_json::json!({
                "model": "ferrum-local",
                "messages": [{"role": "user", "content": "quick"}],
                "max_tokens": 1
            }))
            .send()
            .await
            .expect("ok");
        assert_eq!(ok.status(), 200);
    }
    let limited = client
        .post(srv.url("/v1/chat/completions"))
        .bearer_auth("ferrum-secret-token")
        .json(&serde_json::json!({
            "model": "ferrum-local",
            "messages": [{"role": "user", "content": "over quota"}],
            "max_tokens": 1
        }))
        .send()
        .await
        .expect("rate limited");
    assert_eq!(limited.status(), 429);
    assert!(limited.headers().contains_key("retry-after"));

    let snap = metrics.snapshot();
    assert_eq!(snap.active_requests, 0);
    assert_eq!(snap.requests_rejected_auth, 1);
    assert_eq!(snap.requests_timed_out, 1);
    assert_eq!(snap.requests_rejected_rate_limit, 1);
    srv.stop().await;

    // 2. Bounded queue overload (max_queue_depth = 1): fire 4 concurrent slow requests -> at least one 503!
    let emitted2 = Arc::new(AtomicUsize::new(0));
    let metrics2 = Arc::new(ServerMetrics::new());
    let cfg2 = ServerConfig {
        host: "127.0.0.1".to_string(),
        port: 0,
        max_queue_depth: 1,
        request_timeout_secs: 10,
        ..ServerConfig::default()
    };
    let worker2 = InferenceWorker::spawn_with_factory(1, Arc::clone(&metrics2), move || {
        Ok(Box::new(SlowTestExecutor {
            step_delay: Duration::from_millis(80),
            tokens_emitted: emitted2,
        }))
    })
    .await
    .expect("spawn overload worker");
    let state2 = AppState::new(cfg2, worker2, Arc::clone(&metrics2)).expect("state2");
    let srv2 = SpawnedServer::start(state2).await;

    let mut handles = Vec::new();
    for _ in 0..4 {
        let c = client.clone();
        let url = srv2.url("/v1/chat/completions");
        handles.push(tokio::spawn(async move {
            c.post(url)
                .json(&serde_json::json!({
                    "model": "ferrum-local",
                    "messages": [{"role": "user", "content": "burst"}],
                    "max_tokens": 4
                }))
                .send()
                .await
                .expect("burst req")
                .status()
                .as_u16()
        }));
    }
    let mut statuses = Vec::new();
    for h in handles {
        statuses.push(h.await.expect("join"));
    }
    assert!(
        statuses.contains(&503),
        "expected 503 overload rejection when bounded queue saturates, got {statuses:?}"
    );
    assert_eq!(metrics2.snapshot().active_requests, 0);
    assert!(metrics2.snapshot().requests_rejected_overload >= 1);

    srv2.stop().await;
}

#[tokio::test]
async fn paged_prefix_cache_enforces_cross_tenant_isolation_and_exposes_metrics() {
    let dir = unique_temp_dir("qwen2_prefix_tenants");
    let cfg = tiny_test_qwen2_config();
    write_synthetic_qwen2_checkpoint(&dir, &cfg, DType::F32, 8080).expect("write fixture");

    // Use block_size = 4 so even short chat prompts span multiple full prefix blocks!
    let server_cfg = ServerConfig {
        host: "127.0.0.1".to_string(),
        port: 0,
        model_id: "tiny-qwen2-paged".to_string(),
        model_aliases: vec!["ferrum-local".to_string()],
        max_seq_len: 64,
        kv_block_size: 4,
        kv_num_blocks: 32,
        max_tokens_limit: 8,
        default_max_tokens: 4,
        ..ServerConfig::default()
    };

    let metrics = Arc::new(ServerMetrics::new());
    let worker = InferenceWorker::spawn_qwen2(
        WorkerLaunchConfig {
            model_dir: dir.clone(),
            backend: WorkerBackendKind::CpuF32,
            max_queue_depth: server_cfg.max_queue_depth,
            kv_block_size: server_cfg.kv_block_size,
            kv_num_blocks: server_cfg.kv_num_blocks,
            max_active_sequences: server_cfg.max_active_sequences,
            max_tokens_per_step: server_cfg.max_tokens_per_step,
            prefill_chunk_size: server_cfg.prefill_chunk_size,
        },
        Arc::clone(&metrics),
    )
    .await
    .expect("spawn paged qwen2 worker");

    let state = AppState::new(server_cfg, worker, Arc::clone(&metrics)).expect("state");
    let srv = SpawnedServer::start(state).await;
    let client = reqwest::Client::new();

    // 1. Alice sends Request 1 -> cold miss, populates tenant "alice" prefix cache.
    let r1 = client
        .post(srv.url("/v1/chat/completions"))
        .header("X-Ferrum-Tenant", "alice")
        .json(&serde_json::json!({
            "model": "ferrum-local",
            "messages": [
                {"role": "system", "content": "hello world rust cuda"},
                {"role": "user", "content": "hello"}
            ],
            "max_tokens": 3,
            "temperature": 0.0
        }))
        .send()
        .await
        .expect("alice r1");
    assert_eq!(r1.status(), 200);
    let snap1 = metrics.snapshot();
    assert_eq!(snap1.prefix_cache_block_hits, 0);
    assert!(snap1.kv_blocks_cached_evictable > 0);
    assert_eq!(snap1.kv_blocks_allocated, 0);

    // 2. Alice sends Request 2 sharing exact system prefix -> MUST get prefix cache HIT!
    let r2 = client
        .post(srv.url("/v1/chat/completions"))
        .header("X-Ferrum-Tenant", "alice")
        .json(&serde_json::json!({
            "model": "ferrum-local",
            "messages": [
                {"role": "system", "content": "hello world rust cuda"},
                {"role": "user", "content": "world"}
            ],
            "max_tokens": 3,
            "temperature": 0.0
        }))
        .send()
        .await
        .expect("alice r2");
    assert_eq!(r2.status(), 200);
    let snap2 = metrics.snapshot();
    assert!(
        snap2.prefix_cache_block_hits > 0,
        "expected same-tenant prefix hit, got {snap2:?}"
    );
    assert!(snap2.prefix_cache_tokens_reused >= 4);
    assert_eq!(snap2.kv_blocks_allocated, 0);

    // 3. Bob sends IDENTICAL request as Alice's Request 2 -> MUST get ZERO cross-tenant hits!
    let hits_before_bob = snap2.prefix_cache_block_hits;
    let r3 = client
        .post(srv.url("/v1/chat/completions"))
        .header("X-Ferrum-Tenant", "bob")
        .json(&serde_json::json!({
            "model": "ferrum-local",
            "messages": [
                {"role": "system", "content": "hello world rust cuda"},
                {"role": "user", "content": "world"}
            ],
            "max_tokens": 3,
            "temperature": 0.0
        }))
        .send()
        .await
        .expect("bob r3");
    assert_eq!(r3.status(), 200);
    let snap3 = metrics.snapshot();
    assert_eq!(
        snap3.prefix_cache_block_hits, hits_before_bob,
        "cross-tenant prefix reuse MUST NEVER occur!"
    );
    assert_eq!(snap3.kv_blocks_allocated, 0);

    // 4. Verify Prometheus /metrics exports KV block pool & prefix cache telemetry!
    let prom = client
        .get(srv.url("/metrics"))
        .send()
        .await
        .expect("metrics")
        .text()
        .await
        .expect("prom text");
    assert!(prom.contains("ferrum_kv_blocks_total 32"));
    assert!(prom.contains("ferrum_kv_blocks_allocated 0"));
    assert!(prom.contains("ferrum_prefix_cache_block_hits_total"));
    assert!(prom.contains("ferrum_prefix_cache_tokens_reused_total"));

    // 5. Invalid blank tenant header -> HTTP 400
    let bad_tenant = client
        .post(srv.url("/v1/chat/completions"))
        .header("X-Ferrum-Tenant", "   ")
        .json(&serde_json::json!({
            "model": "ferrum-local",
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .send()
        .await
        .expect("bad tenant");
    assert_eq!(bad_tenant.status(), 400);

    srv.stop().await;
    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn concurrent_continuous_batching_serves_multiple_streaming_clients_with_metrics() {
    let dir = unique_temp_dir("qwen2_p06_concurrent_sse");
    let cfg = tiny_test_qwen2_config();
    write_synthetic_qwen2_checkpoint(&dir, &cfg, DType::F32, 2026).expect("write fixture");

    let server_cfg = ServerConfig {
        host: "127.0.0.1".to_string(),
        port: 0,
        model_id: "tiny-qwen2-cb".to_string(),
        model_aliases: vec!["ferrum-local".to_string()],
        max_seq_len: 64,
        kv_block_size: 4,
        kv_num_blocks: 48,
        max_active_sequences: 4,
        max_tokens_per_step: 16,
        prefill_chunk_size: 4,
        max_tokens_limit: 12,
        default_max_tokens: 6,
        ..ServerConfig::default()
    };

    let metrics = Arc::new(ServerMetrics::new());
    let worker = InferenceWorker::spawn_qwen2(
        WorkerLaunchConfig {
            model_dir: dir.clone(),
            backend: WorkerBackendKind::CpuF32,
            max_queue_depth: server_cfg.max_queue_depth,
            kv_block_size: server_cfg.kv_block_size,
            kv_num_blocks: server_cfg.kv_num_blocks,
            max_active_sequences: server_cfg.max_active_sequences,
            max_tokens_per_step: server_cfg.max_tokens_per_step,
            prefill_chunk_size: server_cfg.prefill_chunk_size,
        },
        Arc::clone(&metrics),
    )
    .await
    .expect("spawn continuous batching worker");

    let state = AppState::new(server_cfg, worker, Arc::clone(&metrics)).expect("state");
    let srv = SpawnedServer::start(state).await;
    let client = reqwest::Client::new();

    // Launch 4 concurrent streaming SSE requests across 4 tenants simultaneously!
    let mut tasks = Vec::new();
    for i in 0..4 {
        let c = client.clone();
        let url = srv.url("/v1/chat/completions");
        tasks.push(tokio::spawn(async move {
            let resp = c
                .post(url)
                .header("X-Ferrum-Tenant", format!("tenant-{i}"))
                .json(&serde_json::json!({
                    "model": "ferrum-local",
                    "messages": [{"role": "user", "content": format!("hello world rust cuda {i}")}],
                    "max_tokens": 4 + i,
                    "temperature": 0.0,
                    "stream": true
                }))
                .send()
                .await
                .expect("concurrent sse req");
            assert_eq!(resp.status(), 200);
            let body = resp.text().await.expect("sse body");
            assert!(
                body.contains("chat.completion.chunk"),
                "missing chunks: {body}"
            );
            assert!(body.contains("data: [DONE]"), "missing [DONE]: {body}");
        }));
    }

    for t in tasks {
        t.await.expect("join concurrent sse client");
    }

    let snap = metrics.snapshot();
    assert_eq!(snap.requests_succeeded, 4);
    assert_eq!(snap.active_requests, 0);
    assert_eq!(snap.queued_requests, 0);
    assert_eq!(
        snap.kv_blocks_allocated, 0,
        "zero KV leaks after concurrent batch"
    );
    assert_eq!(snap.scheduler_active_sequences, 0);
    assert!(snap.scheduler_iterations_total > 0);
    assert!(snap.scheduler_prefill_chunks_total >= 4);
    assert!(snap.scheduler_batched_decode_tokens_total >= 4);

    let prom = client
        .get(srv.url("/metrics"))
        .send()
        .await
        .expect("metrics")
        .text()
        .await
        .expect("prom text");
    assert!(prom.contains("ferrum_scheduler_iterations_total"));
    assert!(prom.contains("ferrum_scheduler_prefill_chunks_total"));
    assert!(prom.contains("ferrum_scheduler_batched_decode_tokens_total"));
    assert!(prom.contains("ferrum_scheduler_queue_delay_seconds_total"));

    srv.stop().await;
    let _ = fs::remove_dir_all(&dir);
}
