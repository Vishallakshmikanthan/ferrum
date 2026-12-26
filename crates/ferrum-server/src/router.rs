//! Axum HTTP/SSE router, auth/rate-limit admission control, timeout enforcement,
//! and RAII disconnect-cancellation streams.

use std::convert::Infallible;
use std::future::Future;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::task::{Context, Poll};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::State;
use axum::http::header::{AUTHORIZATION, CONTENT_TYPE, RETRY_AFTER};
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use ferrum_core::{FerrumError, Result};
use ferrum_engine::SamplingParams;
use futures_util::Stream;
use tokio::net::TcpListener;
use tokio::sync::mpsc;
use tokio::time::{Instant as TokioInstant, Sleep};
use tracing::info;

use crate::config::ServerConfig;
use crate::metrics::ServerMetrics;
use crate::protocol::{
    ApiErrorResponse, ChatCompletionChoice, ChatCompletionChunk, ChatCompletionChunkChoice,
    ChatCompletionDelta, ChatCompletionMessage, ChatCompletionRequest, ChatCompletionResponse,
    ChatUsage, HealthResponse, ModelCard, ModelsResponse, ReadyResponse, RequestValidationError,
    ValidatedChatRequest,
};
use crate::rate_limit::RateLimiter;
use crate::worker::{InferenceWorker, SubmitError, WorkerJob, WorkerStreamEvent};

/// Shared immutable state held by every Axum route handler.
#[derive(Debug)]
pub struct AppState {
    /// Validated server configuration.
    pub config: ServerConfig,
    /// Dedicated background inference worker handle.
    pub worker: InferenceWorker,
    /// Lock-free Prometheus metrics registry.
    pub metrics: Arc<ServerMetrics>,
    /// Optional token-bucket rate limiter.
    pub rate_limiter: Option<RateLimiter>,
    /// Monotonic request ID sequence counter.
    next_request_id: AtomicU64,
    /// Server startup UNIX timestamp (for `/v1/models`).
    started_at_unix_secs: u64,
}

impl AppState {
    /// Constructs validated shared state combining `config`, `worker`, and `metrics`.
    pub fn new(
        config: ServerConfig,
        worker: InferenceWorker,
        metrics: Arc<ServerMetrics>,
    ) -> Result<Arc<Self>> {
        config.validate()?;
        let rate_limiter = config.rate_limit_rpm.map(RateLimiter::new);
        Ok(Arc::new(Self {
            config,
            worker,
            metrics,
            rate_limiter,
            next_request_id: AtomicU64::new(1),
            started_at_unix_secs: unix_now_secs(),
        }))
    }

    fn next_completion_id(&self) -> String {
        let id = self.next_request_id.fetch_add(1, Ordering::Relaxed);
        format!("chatcmpl-ferrum-{id}")
    }
}

/// Builds the complete Axum [`Router`] with all P04 endpoints.
pub fn build_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/health", get(health_handler))
        .route("/ready", get(ready_handler))
        .route("/v1/models", get(models_handler))
        .route("/metrics", get(metrics_handler))
        .route("/v1/chat/completions", post(chat_completions_handler))
        .with_state(state)
}

/// Binds `state.config.bind_addr()` and serves requests until `shutdown_signal` resolves.
///
/// Returns the bound [`SocketAddr`] via `on_bound` so callers and tests using port `0`
/// know the exact ephemeral port.
pub async fn serve_until<F, B>(state: Arc<AppState>, on_bound: B, shutdown_signal: F) -> Result<()>
where
    B: FnOnce(SocketAddr),
    F: Future<Output = ()> + Send + 'static,
{
    state.config.validate()?;
    let addr = state.config.bind_addr()?;
    let listener = TcpListener::bind(addr)
        .await
        .map_err(|err| FerrumError::Io {
            path: Some(addr.to_string()),
            source: err,
        })?;
    let local_addr = listener.local_addr().map_err(|err| FerrumError::Io {
        path: Some(addr.to_string()),
        source: err,
    })?;
    on_bound(local_addr);

    let router = build_router(Arc::clone(&state));
    axum::serve(listener, router)
        .with_graceful_shutdown(async move {
            shutdown_signal.await;
            state.worker.set_ready(false);
        })
        .await
        .map_err(|err| FerrumError::Io {
            path: Some(local_addr.to_string()),
            source: err,
        })
}

async fn health_handler() -> Json<HealthResponse> {
    Json(HealthResponse {
        status: "ok".to_string(),
        version: env!("CARGO_PKG_VERSION").to_string(),
    })
}

async fn ready_handler(State(state): State<Arc<AppState>>) -> Response {
    let ready = state.worker.is_ready();
    let body = ReadyResponse {
        status: if ready { "ready" } else { "not_ready" }.to_string(),
        model: state.config.model_id.clone(),
        backend: state.worker.backend_label().to_string(),
    };
    let status = if ready {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    (status, Json(body)).into_response()
}

async fn models_handler(State(state): State<Arc<AppState>>) -> Json<ModelsResponse> {
    let data = state
        .config
        .advertised_models()
        .into_iter()
        .map(|id| ModelCard {
            id,
            object: "model".to_string(),
            created: state.started_at_unix_secs,
            owned_by: "ferrum-local".to_string(),
        })
        .collect();
    Json(ModelsResponse {
        object: "list".to_string(),
        data,
    })
}

async fn metrics_handler(State(state): State<Arc<AppState>>) -> Response {
    let body = state.metrics.render_prometheus();
    (
        StatusCode::OK,
        [(
            CONTENT_TYPE,
            HeaderValue::from_static("text/plain; version=0.0.4; charset=utf-8"),
        )],
        body,
    )
        .into_response()
}

/// RAII guard tracking one active in-flight request and propagating cancellation on `Drop`.
struct ActiveRequestGuard {
    metrics: Arc<ServerMetrics>,
    cancel_flag: Arc<AtomicBool>,
    completed_normally: bool,
}

impl ActiveRequestGuard {
    fn enter(metrics: Arc<ServerMetrics>, cancel_flag: Arc<AtomicBool>) -> Self {
        metrics.active_requests.fetch_add(1, Ordering::Relaxed);
        Self {
            metrics,
            cancel_flag,
            completed_normally: false,
        }
    }

    fn mark_completed(&mut self) {
        self.completed_normally = true;
    }
}

impl Drop for ActiveRequestGuard {
    fn drop(&mut self) {
        if !self.completed_normally {
            self.cancel_flag.store(true, Ordering::Release);
        }
        self.metrics.active_requests.fetch_sub(1, Ordering::Relaxed);
    }
}

async fn chat_completions_handler(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    payload: std::result::Result<
        Json<ChatCompletionRequest>,
        axum::extract::rejection::JsonRejection,
    >,
) -> Response {
    state.metrics.requests_total.fetch_add(1, Ordering::Relaxed);

    // 1. Optional Bearer API key authentication.
    if let Some(ref expected_key) = state.config.api_key
        && !verify_bearer_auth(&headers, expected_key)
    {
        state
            .metrics
            .requests_rejected_auth
            .fetch_add(1, Ordering::Relaxed);
        return json_error(
            StatusCode::UNAUTHORIZED,
            "missing or invalid Authorization Bearer API key",
            "authentication_error",
            Some("invalid_api_key"),
        );
    }

    // 2. Optional token-bucket rate limiting.
    if let Some(ref limiter) = state.rate_limiter
        && let Err(retry_after) = limiter.check_and_consume()
    {
        state
            .metrics
            .requests_rejected_rate_limit
            .fetch_add(1, Ordering::Relaxed);
        let mut resp = json_error(
            StatusCode::TOO_MANY_REQUESTS,
            format!("rate limit exceeded; retry after {retry_after}s"),
            "rate_limit_error",
            Some("rate_limit_exceeded"),
        );
        if let Ok(val) = HeaderValue::from_str(&retry_after.to_string()) {
            resp.headers_mut().insert(RETRY_AFTER, val);
        }
        return resp;
    }

    // 3. Parse JSON body & strictly validate OpenAI subset fields.
    let req = match payload {
        Ok(Json(req)) => req,
        Err(err) => {
            state
                .metrics
                .requests_rejected_invalid
                .fetch_add(1, Ordering::Relaxed);
            return json_error(
                StatusCode::BAD_REQUEST,
                format!("invalid request JSON: {err}"),
                "invalid_request_error",
                Some("invalid_json"),
            );
        }
    };

    let validated = match req.validate(&state.config) {
        Ok(v) => v,
        Err(RequestValidationError::ModelNotFound(msg)) => {
            state
                .metrics
                .requests_rejected_invalid
                .fetch_add(1, Ordering::Relaxed);
            return json_error(
                StatusCode::NOT_FOUND,
                msg,
                "invalid_request_error",
                Some("model_not_found"),
            );
        }
        Err(RequestValidationError::BadRequest(msg)) => {
            state
                .metrics
                .requests_rejected_invalid
                .fetch_add(1, Ordering::Relaxed);
            return json_error(
                StatusCode::BAD_REQUEST,
                msg,
                "invalid_request_error",
                Some("unsupported_or_invalid_parameter"),
            );
        }
    };

    // 4. Optional tenant isolation scope header (`X-Ferrum-Tenant`, defaults to `"default"`).
    let tenant_id = match extract_tenant_id(&headers) {
        Ok(id) => id,
        Err(msg) => {
            state
                .metrics
                .requests_rejected_invalid
                .fetch_add(1, Ordering::Relaxed);
            return json_error(
                StatusCode::BAD_REQUEST,
                msg,
                "invalid_request_error",
                Some("invalid_tenant_header"),
            );
        }
    };

    // 5. Readiness check.
    if !state.worker.is_ready() {
        state
            .metrics
            .requests_rejected_overload
            .fetch_add(1, Ordering::Relaxed);
        return json_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "inference worker is not ready",
            "server_error",
            Some("service_unavailable"),
        );
    }

    // 5. Submit job over bounded worker queue (`try_send` -> 503 overload backpressure).
    let request_id = state.next_completion_id();
    let created = unix_now_secs();
    let cancel_flag = Arc::new(AtomicBool::new(false));
    let (event_tx, event_rx) = mpsc::channel(state.config.stream_channel_capacity);

    let params = SamplingParams {
        temperature: validated.temperature,
        top_k: validated.top_k,
        top_p: validated.top_p,
        seed: validated.seed,
        max_new_tokens: validated.max_new_tokens,
        eos_token_ids: Vec::new(), // populated by worker from model config
    };

    let job = WorkerJob {
        request_id: request_id.clone(),
        tenant_id,
        messages: validated.messages.clone(),
        params,
        max_seq_len: state.config.max_seq_len,
        cancel_flag: Arc::clone(&cancel_flag),
        event_tx,
    };

    if let Err(err) = state.worker.try_submit(job) {
        state
            .metrics
            .requests_rejected_overload
            .fetch_add(1, Ordering::Relaxed);
        let msg = match err {
            SubmitError::QueueFull => {
                "server overloaded: bounded inference queue is full (try again later)"
            }
            SubmitError::WorkerClosed => "inference worker is shutting down",
        };
        return json_error(
            StatusCode::SERVICE_UNAVAILABLE,
            msg,
            "server_error",
            Some("overloaded"),
        );
    }

    // Privacy invariant: NEVER log prompt content unless explicitly enabled.
    if state.config.log_prompts {
        info!(
            request_id = %request_id,
            model = %validated.model,
            stream = validated.stream,
            messages = ?validated.messages,
            "accepted chat completion request"
        );
    } else {
        info!(
            request_id = %request_id,
            model = %validated.model,
            stream = validated.stream,
            message_count = validated.messages.len(),
            max_tokens = validated.max_new_tokens,
            "accepted chat completion request"
        );
    }

    let guard = ActiveRequestGuard::enter(Arc::clone(&state.metrics), Arc::clone(&cancel_flag));

    if validated.stream {
        let stream = SseCompletionStream::new(
            request_id,
            created,
            validated.model,
            event_rx,
            guard,
            Arc::clone(&state.metrics),
            state.config.request_timeout(),
        );
        Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response()
    } else {
        handle_non_streaming(state, validated, request_id, created, event_rx, guard).await
    }
}

async fn handle_non_streaming(
    state: Arc<AppState>,
    validated: ValidatedChatRequest,
    request_id: String,
    created: u64,
    mut event_rx: mpsc::Receiver<WorkerStreamEvent>,
    mut guard: ActiveRequestGuard,
) -> Response {
    let timeout = state.config.request_timeout();
    let collected = tokio::time::timeout(timeout, async {
        let mut text = String::new();
        while let Some(ev) = event_rx.recv().await {
            match ev {
                WorkerStreamEvent::Delta { text: delta, .. } => text.push_str(&delta),
                WorkerStreamEvent::Finished {
                    finish_reason,
                    prompt_tokens,
                    completion_tokens,
                    ..
                } => {
                    return Ok((text, finish_reason, prompt_tokens, completion_tokens));
                }
                WorkerStreamEvent::Failed { message } => {
                    return Err(message);
                }
            }
        }
        Err("inference stream ended unexpectedly before completion".to_string())
    })
    .await;

    match collected {
        Ok(Ok((content, finish_reason, prompt_tokens, completion_tokens))) => {
            guard.mark_completed();
            state
                .metrics
                .requests_succeeded
                .fetch_add(1, Ordering::Relaxed);
            state
                .metrics
                .prompt_tokens_total
                .fetch_add(prompt_tokens as u64, Ordering::Relaxed);
            state
                .metrics
                .completion_tokens_total
                .fetch_add(completion_tokens as u64, Ordering::Relaxed);

            let resp = ChatCompletionResponse {
                id: request_id,
                object: "chat.completion".to_string(),
                created,
                model: validated.model,
                choices: vec![ChatCompletionChoice {
                    index: 0,
                    message: ChatCompletionMessage {
                        role: "assistant".to_string(),
                        content,
                    },
                    finish_reason: finish_reason.to_string(),
                }],
                usage: ChatUsage {
                    prompt_tokens,
                    completion_tokens,
                    total_tokens: prompt_tokens + completion_tokens,
                },
            };
            (StatusCode::OK, Json(resp)).into_response()
        }
        Ok(Err(message)) => {
            guard.mark_completed();
            state
                .metrics
                .requests_failed
                .fetch_add(1, Ordering::Relaxed);
            json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                message,
                "server_error",
                Some("inference_failed"),
            )
        }
        Err(_) => {
            // Request timed out: cancel worker immediately and return 504!
            guard.cancel_flag.store(true, Ordering::Release);
            guard.mark_completed();
            state
                .metrics
                .requests_timed_out
                .fetch_add(1, Ordering::Relaxed);
            json_error(
                StatusCode::GATEWAY_TIMEOUT,
                format!(
                    "request timed out after {}s",
                    state.config.request_timeout_secs
                ),
                "timeout_error",
                Some("request_timeout"),
            )
        }
    }
}

/// Streaming SSE state machine emitting OpenAI `chat.completion.chunk` events,
/// terminal `finish_reason`, and `data: [DONE]`, with RAII cancel-on-drop and deadline.
enum SsePhase {
    EmitRole,
    Streaming,
    EmitDone,
    Done,
}

struct SseCompletionStream {
    id: String,
    created: u64,
    model: String,
    rx: mpsc::Receiver<WorkerStreamEvent>,
    guard: ActiveRequestGuard,
    metrics: Arc<ServerMetrics>,
    deadline: Pin<Box<Sleep>>,
    phase: SsePhase,
}

impl SseCompletionStream {
    fn new(
        id: String,
        created: u64,
        model: String,
        rx: mpsc::Receiver<WorkerStreamEvent>,
        guard: ActiveRequestGuard,
        metrics: Arc<ServerMetrics>,
        timeout: std::time::Duration,
    ) -> Self {
        Self {
            id,
            created,
            model,
            rx,
            guard,
            metrics,
            deadline: Box::pin(tokio::time::sleep_until(TokioInstant::now() + timeout)),
            phase: SsePhase::EmitRole,
        }
    }

    fn make_chunk(&self, delta: ChatCompletionDelta, finish_reason: Option<&'static str>) -> Event {
        let chunk = ChatCompletionChunk {
            id: self.id.clone(),
            object: "chat.completion.chunk".to_string(),
            created: self.created,
            model: self.model.clone(),
            choices: vec![ChatCompletionChunkChoice {
                index: 0,
                delta,
                finish_reason: finish_reason.map(ToOwned::to_owned),
            }],
        };
        let payload = serde_json::to_string(&chunk).unwrap_or_else(|_| "{}".to_string());
        Event::default().data(payload)
    }
}

impl Stream for SseCompletionStream {
    type Item = std::result::Result<Event, Infallible>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();

        match this.phase {
            SsePhase::Done => Poll::Ready(None),
            SsePhase::EmitRole => {
                this.phase = SsePhase::Streaming;
                let ev = this.make_chunk(
                    ChatCompletionDelta {
                        role: Some("assistant".to_string()),
                        content: Some(String::new()),
                    },
                    None,
                );
                Poll::Ready(Some(Ok(ev)))
            }
            SsePhase::EmitDone => {
                this.phase = SsePhase::Done;
                this.guard.mark_completed();
                Poll::Ready(Some(Ok(Event::default().data("[DONE]"))))
            }
            SsePhase::Streaming => {
                if this.deadline.as_mut().poll(cx).is_ready() {
                    this.guard.cancel_flag.store(true, Ordering::Release);
                    this.guard.mark_completed();
                    this.metrics
                        .requests_timed_out
                        .fetch_add(1, Ordering::Relaxed);
                    this.phase = SsePhase::Done;
                    return Poll::Ready(None);
                }

                match Pin::new(&mut this.rx).poll_recv(cx) {
                    Poll::Pending => Poll::Pending,
                    Poll::Ready(Some(WorkerStreamEvent::Delta { text, .. })) => {
                        let ev = this.make_chunk(
                            ChatCompletionDelta {
                                role: None,
                                content: Some(text),
                            },
                            None,
                        );
                        Poll::Ready(Some(Ok(ev)))
                    }
                    Poll::Ready(Some(WorkerStreamEvent::Finished {
                        finish_reason,
                        prompt_tokens,
                        completion_tokens,
                        ..
                    })) => {
                        this.metrics
                            .requests_succeeded
                            .fetch_add(1, Ordering::Relaxed);
                        this.metrics
                            .prompt_tokens_total
                            .fetch_add(prompt_tokens as u64, Ordering::Relaxed);
                        this.metrics
                            .completion_tokens_total
                            .fetch_add(completion_tokens as u64, Ordering::Relaxed);
                        this.phase = SsePhase::EmitDone;
                        let ev =
                            this.make_chunk(ChatCompletionDelta::default(), Some(finish_reason));
                        Poll::Ready(Some(Ok(ev)))
                    }
                    Poll::Ready(Some(WorkerStreamEvent::Failed { .. })) => {
                        this.guard.mark_completed();
                        this.metrics.requests_failed.fetch_add(1, Ordering::Relaxed);
                        this.phase = SsePhase::Done;
                        Poll::Ready(None)
                    }
                    Poll::Ready(None) => {
                        this.phase = SsePhase::Done;
                        Poll::Ready(None)
                    }
                }
            }
        }
    }
}

fn extract_tenant_id(headers: &HeaderMap) -> std::result::Result<String, String> {
    let Some(raw) = headers.get("x-ferrum-tenant") else {
        return Ok("default".to_string());
    };
    let val = raw
        .to_str()
        .map_err(|_| "X-Ferrum-Tenant header must be valid ASCII".to_string())?
        .trim();
    if val.is_empty() || val.len() > 128 || val.bytes().any(|b| b.is_ascii_control()) {
        return Err(
            "X-Ferrum-Tenant header must be 1..=128 printable ASCII characters".to_string(),
        );
    }
    Ok(val.to_string())
}

fn verify_bearer_auth(headers: &HeaderMap, expected_key: &str) -> bool {
    let Some(raw) = headers.get(AUTHORIZATION) else {
        return false;
    };
    let Ok(val) = raw.to_str() else {
        return false;
    };
    let Some(token) = val.strip_prefix("Bearer ") else {
        return false;
    };
    constant_time_eq(token.as_bytes(), expected_key.as_bytes())
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn json_error(
    status: StatusCode,
    message: impl Into<String>,
    error_type: &'static str,
    code: Option<&str>,
) -> Response {
    (
        status,
        Json(ApiErrorResponse::new(message, error_type, code)),
    )
        .into_response()
}

fn unix_now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}
