//! Dedicated OS inference worker thread running iteration-level continuous batching
//! over bounded Tokio channels (Phase P06).
//!
//! Architectural invariant (`IMPLEMENTATION.md` Sections 2 & 5):
//! - The async HTTP runtime NEVER executes model forward passes or CUDA calls.
//! - One dedicated OS thread owns the engine (`CpuQwen2Engine` or `CudaQwen2Engine`),
//!   paged KV physical pool, [`ContinuousScheduler`], CUDA context/streams, and tokenizer.
//! - Incoming jobs arrive over a bounded `mpsc` channel (`try_send` -> HTTP `503` when full).
//!   When idle, the worker sleeps on `blocking_recv()`; whenever active or queued work exists,
//!   it drains newly arrived concurrent jobs with `try_recv()` between iterations, executes
//!   ONE packed ragged batched forward pass across active sequences, and fans out live token
//!   deltas over bounded per-request SSE channels with immediate cancel-on-disconnect cleanup.

use std::collections::HashMap;
use std::fmt;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};

use ferrum_core::{DType, FerrumError, Result};
use ferrum_engine::{CpuPagedKvPool, CpuQwen2Engine, SamplingParams, StopReason};
use ferrum_kv::{PagedKvManager, PrefixNamespace};
use ferrum_model::{
    ChatMessage, FerrumTokenizer, Qwen2Config, WeightLoadDType, load_qwen2_weights,
};
use ferrum_scheduler::{
    ContinuousScheduler, EnqueueRequest, SchedulerConfig, SchedulingMode, SequenceId,
    SequenceStepEvent,
};
use tokio::sync::{mpsc, oneshot};

#[cfg(feature = "cuda")]
use ferrum_engine::{CudaQwen2Engine, GpuPagedKvPool};

use crate::metrics::ServerMetrics;

/// Target execution backend for launching a real Qwen2 inference worker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkerBackendKind {
    /// Pure-Rust FP32 CPU reference backend.
    CpuF32,
    /// GPU CUDA backend in `F32`, `Bf16`, or `F16` (requires `--features cuda`).
    Cuda {
        /// Zero-based CUDA device ordinal.
        device_ordinal: i32,
        /// Compute and storage floating-point dtype (`F32`, `Bf16`, `F16`).
        dtype: DType,
    },
}

impl WorkerBackendKind {
    /// Human-readable backend identifier reported on `/ready`.
    pub fn label(self) -> String {
        match self {
            Self::CpuF32 => "cpu-f32".to_string(),
            Self::Cuda {
                device_ordinal,
                dtype,
            } => format!("cuda:{device_ordinal}-{}", dtype.name()),
        }
    }
}

/// Configuration for spawning a real local Qwen2 continuous-batching [`InferenceWorker`].
#[derive(Debug, Clone)]
pub struct WorkerLaunchConfig {
    /// Local offline model directory (`config.json`, `tokenizer.json`, `model.safetensors`).
    pub model_dir: PathBuf,
    /// Target CPU or CUDA backend + dtype.
    pub backend: WorkerBackendKind,
    /// Bounded request queue depth (`try_send` rejects with `503` when full).
    pub max_queue_depth: usize,
    /// Fixed token slots per physical KV cache block (`B`, default `16`).
    pub kv_block_size: usize,
    /// Total physical KV blocks pre-allocated in the paged pool (`default 128`).
    pub kv_num_blocks: usize,
    /// Maximum concurrently active sequences batched in one continuous-batching loop.
    pub max_active_sequences: usize,
    /// Maximum packed tokens processed per forward iteration (token budget).
    pub max_tokens_per_step: usize,
    /// Maximum prompt tokens per sequence in one chunked-prefill iteration.
    pub prefill_chunk_size: usize,
}

/// Incremental stream event emitted from the worker thread to an HTTP handler.
#[derive(Debug, Clone)]
pub enum WorkerStreamEvent {
    /// Next UTF-8 text delta produced by detokenizing generated tokens.
    Delta {
        /// Incremental UTF-8 text slice.
        text: String,
        /// Most recently generated vocabulary token ID.
        token_id: u32,
    },
    /// Terminal successful completion event.
    Finished {
        /// OpenAI `finish_reason` (`"stop"` or `"length"`).
        finish_reason: &'static str,
        /// Prompt token count.
        prompt_tokens: usize,
        /// Completion token count.
        completion_tokens: usize,
        /// Prefill latency in milliseconds.
        prefill_ms: f64,
        /// Cumulative decode latency in milliseconds.
        decode_ms: f64,
    },
    /// Terminal internal execution error.
    Failed {
        /// Human-readable failure reason.
        message: String,
    },
}

/// One queued chat completion job submitted from Axum to the inference worker.
#[derive(Debug)]
pub struct WorkerJob {
    /// Unique request ID (`chatcmpl-...`).
    pub request_id: String,
    /// Tenant isolation scope for fair queueing and prefix caching (`"default"` if omitted).
    pub tenant_id: String,
    /// Validated ChatML messages (tokenized inside the worker).
    pub messages: Vec<ChatMessage>,
    /// Sampling parameters (`temperature`, `top_k`, `top_p`, `seed`, `max_new_tokens`).
    pub params: SamplingParams,
    /// Maximum sequence length for the request's KV cache.
    pub max_seq_len: usize,
    /// Cooperative cancellation flag flipped on client disconnect or request timeout.
    pub cancel_flag: Arc<AtomicBool>,
    /// Bounded response channel carrying incremental deltas and terminal status.
    pub event_tx: mpsc::Sender<WorkerStreamEvent>,
}

/// Dependency-injected serial execution trait for deterministic mock worker tests.
pub trait WorkerExecutor {
    /// Human-readable backend description (for example, `"mock-slow"`).
    fn backend_label(&self) -> String;

    /// Model EOS stop token IDs merged into each request's sampling parameters.
    fn eos_token_ids(&self) -> Vec<u32>;

    /// Executes one job, streaming events to `job.event_tx` and honoring `job.cancel_flag`.
    ///
    /// Returns `true` if the job ended via cancellation (`cancel_flag` or closed receiver).
    fn execute(&mut self, job: WorkerJob, metrics: &ServerMetrics) -> bool;
}

/// Real Qwen2 engine + physical paged KV pool owned exclusively by the dedicated worker thread.
enum RealEngine {
    Cpu {
        engine: Box<CpuQwen2Engine>,
        pool: CpuPagedKvPool,
    },
    #[cfg(feature = "cuda")]
    Cuda {
        engine: Box<CudaQwen2Engine>,
        pool: GpuPagedKvPool,
    },
}

struct ActiveStreamState {
    event_tx: mpsc::Sender<WorkerStreamEvent>,
    cancel_flag: Arc<AtomicBool>,
    emitted_ids: Vec<u32>,
    emitted_bytes: usize,
}

struct ContinuousQwen2Worker {
    engine: RealEngine,
    scheduler: ContinuousScheduler,
    base_namespace: PrefixNamespace,
    tokenizer: FerrumTokenizer,
    config: Qwen2Config,
    backend_label: String,
    streams: HashMap<SequenceId, ActiveStreamState>,
}

impl ContinuousQwen2Worker {
    fn load(cfg: &WorkerLaunchConfig, metrics: &ServerMetrics) -> Result<Self> {
        let model_cfg = Qwen2Config::from_dir(&cfg.model_dir)?;
        let tokenizer = FerrumTokenizer::from_dir(&cfg.model_dir)?;

        let cfg_bytes = fs::read(cfg.model_dir.join("config.json")).unwrap_or_default();
        let tok_bytes = fs::read(cfg.model_dir.join("tokenizer.json")).unwrap_or_default();
        let tokenizer_config_hash = PrefixNamespace::fingerprint_bytes(&[&cfg_bytes, &tok_bytes]);
        let model_revision = cfg
            .model_dir
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("local-model")
            .to_string();

        let (engine, compute_dtype, backend_label) = match cfg.backend {
            WorkerBackendKind::CpuF32 => {
                let weights = load_qwen2_weights(&cfg.model_dir, &model_cfg, WeightLoadDType::F32)?;
                let cpu = CpuQwen2Engine::from_weights(&weights)?;
                let pool = cpu.create_paged_kv_pool(cfg.kv_num_blocks, cfg.kv_block_size)?;
                (
                    RealEngine::Cpu {
                        engine: Box::new(cpu),
                        pool,
                    },
                    DType::F32,
                    cfg.backend.label(),
                )
            }
            WorkerBackendKind::Cuda {
                device_ordinal,
                dtype,
            } => {
                #[cfg(feature = "cuda")]
                {
                    let weights =
                        load_qwen2_weights(&cfg.model_dir, &model_cfg, WeightLoadDType::Native)?;
                    let gpu = CudaQwen2Engine::from_weights(&weights, device_ordinal, dtype)?;
                    let pool = gpu.create_paged_kv_pool(cfg.kv_num_blocks, cfg.kv_block_size)?;
                    (
                        RealEngine::Cuda {
                            engine: Box::new(gpu),
                            pool,
                        },
                        dtype,
                        cfg.backend.label(),
                    )
                }
                #[cfg(not(feature = "cuda"))]
                {
                    let _ = (device_ordinal, dtype);
                    return Err(FerrumError::cuda_unavailable(
                        "CUDA backend requested, but ferrum-server was compiled without --features cuda.",
                        "Rebuild with `--features cuda` or select `--backend cpu`.",
                    ));
                }
            }
        };

        let kv_manager = PagedKvManager::new(cfg.kv_num_blocks, cfg.kv_block_size)?;
        let sched_cfg = SchedulerConfig {
            mode: SchedulingMode::Continuous,
            max_queue_depth: cfg.max_queue_depth.max(1),
            max_active_sequences: cfg.max_active_sequences.max(1),
            max_tokens_per_step: cfg.max_tokens_per_step.max(1),
            prefill_chunk_size: cfg
                .prefill_chunk_size
                .max(1)
                .min(cfg.max_tokens_per_step.max(1)),
            ..SchedulerConfig::default()
        };
        let scheduler = ContinuousScheduler::new(sched_cfg, kv_manager)?;
        let base_namespace = PrefixNamespace::new(
            model_revision,
            "base",
            compute_dtype,
            tokenizer_config_hash,
            "default",
        )?;

        metrics.observe_kv_state(scheduler.allocator_stats(), scheduler.prefix_metrics());
        metrics.observe_scheduler_state(&scheduler.metrics());

        Ok(Self {
            engine,
            scheduler,
            base_namespace,
            tokenizer,
            config: model_cfg,
            backend_label,
            streams: HashMap::new(),
        })
    }

    fn has_pending_work(&self) -> bool {
        self.scheduler.has_pending_work()
    }

    fn admit_incoming_job(&mut self, mut job: WorkerJob, metrics: &ServerMetrics) {
        if job.cancel_flag.load(Ordering::Acquire) || job.event_tx.is_closed() {
            metrics.requests_cancelled.fetch_add(1, Ordering::Relaxed);
            return;
        }

        let prompt_tokens = match self.tokenizer.encode_chat(&job.messages, true) {
            Ok(ids) => ids,
            Err(err) => {
                let _ = job.event_tx.blocking_send(WorkerStreamEvent::Failed {
                    message: format!("failed to tokenize chat messages: {err}"),
                });
                return;
            }
        };

        if prompt_tokens.len() >= job.max_seq_len {
            let _ = job.event_tx.blocking_send(WorkerStreamEvent::Failed {
                message: format!(
                    "prompt length ({} tokens) reaches or exceeds server max_seq_len ({})",
                    prompt_tokens.len(),
                    job.max_seq_len
                ),
            });
            return;
        }

        if job.params.eos_token_ids.is_empty() {
            job.params.eos_token_ids = self.config.eos_token_ids();
        }
        let remaining_kv = job.max_seq_len.saturating_sub(prompt_tokens.len());
        job.params.max_new_tokens = job.params.max_new_tokens.min(remaining_kv);

        let tenant_ns = match self.base_namespace.with_tenant(&job.tenant_id) {
            Ok(ns) => ns,
            Err(err) => {
                let _ = job.event_tx.blocking_send(WorkerStreamEvent::Failed {
                    message: format!("invalid tenant namespace: {err}"),
                });
                return;
            }
        };

        let max_new = job.params.max_new_tokens;
        let cancel_flag = Arc::clone(&job.cancel_flag);
        match self.scheduler.enqueue(EnqueueRequest {
            request_id: job.request_id,
            tenant_id: job.tenant_id,
            namespace: tenant_ns,
            prompt_tokens,
            sampling_params: job.params,
            max_seq_len: job.max_seq_len,
            cancel_flag: Arc::clone(&cancel_flag),
            arrival_time: None,
        }) {
            Ok(seq_id) => {
                self.streams.insert(
                    seq_id,
                    ActiveStreamState {
                        event_tx: job.event_tx,
                        cancel_flag,
                        emitted_ids: Vec::with_capacity(max_new),
                        emitted_bytes: 0,
                    },
                );
            }
            Err(err) => {
                let _ = job.event_tx.blocking_send(WorkerStreamEvent::Failed {
                    message: err.to_string(),
                });
            }
        }
    }

    fn sync_closed_receivers(&mut self) {
        for state in self.streams.values() {
            if state.event_tx.is_closed() {
                state.cancel_flag.store(true, Ordering::Release);
            }
        }
    }

    fn step_once(&mut self, metrics: &ServerMetrics) {
        let step_res = match &mut self.engine {
            RealEngine::Cpu { engine, pool } => self.scheduler.step(engine.as_ref(), pool),
            #[cfg(feature = "cuda")]
            RealEngine::Cuda { engine, pool } => self.scheduler.step(engine.as_ref(), pool),
        };

        match step_res {
            Ok(events) => {
                for ev in events {
                    match ev.event {
                        SequenceStepEvent::Token {
                            token_id, is_eos, ..
                        } => {
                            if let Some(stream) = self.streams.get_mut(&ev.seq_id)
                                && !is_eos
                            {
                                stream.emitted_ids.push(token_id);
                                if let Ok(decoded) =
                                    self.tokenizer.decode(&stream.emitted_ids, true)
                                    && !decoded.ends_with('\u{FFFD}')
                                    && decoded.len() > stream.emitted_bytes
                                    && decoded.is_char_boundary(stream.emitted_bytes)
                                {
                                    let delta = decoded[stream.emitted_bytes..].to_string();
                                    stream.emitted_bytes = decoded.len();
                                    if stream
                                        .event_tx
                                        .blocking_send(WorkerStreamEvent::Delta {
                                            text: delta,
                                            token_id,
                                        })
                                        .is_err()
                                    {
                                        stream.cancel_flag.store(true, Ordering::Release);
                                    }
                                }
                            }
                        }
                        SequenceStepEvent::Finished {
                            stop_reason,
                            prompt_tokens,
                            generated_tokens,
                            ttft_ms,
                            e2e_ms,
                            ..
                        } => {
                            if let Some(stream) = self.streams.remove(&ev.seq_id) {
                                // Flush any remaining buffered UTF-8 suffix cleanly.
                                if let Ok(decoded) =
                                    self.tokenizer.decode(&stream.emitted_ids, true)
                                    && decoded.len() > stream.emitted_bytes
                                    && decoded.is_char_boundary(stream.emitted_bytes)
                                {
                                    let tail = decoded[stream.emitted_bytes..].to_string();
                                    if !tail.is_empty()
                                        && let Some(&last_id) = stream.emitted_ids.last()
                                    {
                                        let _ = stream.event_tx.blocking_send(
                                            WorkerStreamEvent::Delta {
                                                text: tail,
                                                token_id: last_id,
                                            },
                                        );
                                    }
                                }
                                let finish_reason = match stop_reason {
                                    StopReason::EosToken(_) => "stop",
                                    StopReason::MaxTokens => "length",
                                    StopReason::Cancelled => {
                                        metrics.requests_cancelled.fetch_add(1, Ordering::Relaxed);
                                        continue;
                                    }
                                };
                                let decode_ms = (e2e_ms - ttft_ms).max(0.0);
                                metrics.observe_inference_timing(ttft_ms, decode_ms);
                                let _ =
                                    stream.event_tx.blocking_send(WorkerStreamEvent::Finished {
                                        finish_reason,
                                        prompt_tokens,
                                        completion_tokens: generated_tokens.len(),
                                        prefill_ms: ttft_ms,
                                        decode_ms,
                                    });
                            }
                        }
                        SequenceStepEvent::Cancelled { .. } => {
                            let _ = self.streams.remove(&ev.seq_id);
                            metrics.requests_cancelled.fetch_add(1, Ordering::Relaxed);
                        }
                        SequenceStepEvent::Failed { message } => {
                            if let Some(stream) = self.streams.remove(&ev.seq_id) {
                                let _ = stream
                                    .event_tx
                                    .blocking_send(WorkerStreamEvent::Failed { message });
                            }
                        }
                    }
                }
            }
            Err(err) => {
                // Fail remaining streams gracefully if the backend returned an unrecoverable error.
                let msg = err.to_string();
                for (_, stream) in self.streams.drain() {
                    let _ = stream.event_tx.blocking_send(WorkerStreamEvent::Failed {
                        message: msg.clone(),
                    });
                }
            }
        }

        metrics.observe_kv_state(
            self.scheduler.allocator_stats(),
            self.scheduler.prefix_metrics(),
        );
        metrics.observe_scheduler_state(&self.scheduler.metrics());
    }
}

/// Compact error returned when [`InferenceWorker::try_submit`] cannot enqueue a job.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubmitError {
    /// Bounded request queue is full (maps to HTTP `503 Service Unavailable`).
    QueueFull,
    /// Inference worker channel is closed during shutdown.
    WorkerClosed,
}

/// Handle to the dedicated background inference worker thread.
pub struct InferenceWorker {
    tx: Option<mpsc::Sender<WorkerJob>>,
    ready: Arc<AtomicBool>,
    backend_label: String,
    metrics: Arc<ServerMetrics>,
    join_handle: Option<JoinHandle<()>>,
}

impl fmt::Debug for InferenceWorker {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("InferenceWorker")
            .field("backend_label", &self.backend_label)
            .field("ready", &self.is_ready())
            .finish()
    }
}

impl InferenceWorker {
    /// Spawns a dedicated OS thread that loads the local Qwen2 model and serves concurrent
    /// requests via iteration-level continuous batching over a bounded queue (`max_queue_depth`).
    pub async fn spawn_qwen2(cfg: WorkerLaunchConfig, metrics: Arc<ServerMetrics>) -> Result<Self> {
        if cfg.max_queue_depth == 0 {
            return Err(FerrumError::invalid_input("max_queue_depth must be > 0"));
        }

        let (tx, mut rx) = mpsc::channel::<WorkerJob>(cfg.max_queue_depth);
        let ready = Arc::new(AtomicBool::new(false));
        let ready_worker = Arc::clone(&ready);
        let metrics_worker = Arc::clone(&metrics);
        let (init_tx, init_rx) = oneshot::channel::<Result<String>>();

        let join_handle = thread::Builder::new()
            .name("ferrum-inference-worker".to_string())
            .spawn(move || {
                let mut worker = match ContinuousQwen2Worker::load(&cfg, &metrics_worker) {
                    Ok(w) => {
                        let label = w.backend_label.clone();
                        ready_worker.store(true, Ordering::Release);
                        let _ = init_tx.send(Ok(label));
                        w
                    }
                    Err(err) => {
                        let _ = init_tx.send(Err(err));
                        return;
                    }
                };

                loop {
                    if !worker.has_pending_work() {
                        match rx.blocking_recv() {
                            Some(job) => {
                                metrics_worker
                                    .queued_requests
                                    .fetch_sub(1, Ordering::Relaxed);
                                worker.admit_incoming_job(job, &metrics_worker);
                            }
                            None => break,
                        }
                    }

                    // Drain any concurrently arrived requests before executing the next batch step.
                    while let Ok(job) = rx.try_recv() {
                        metrics_worker
                            .queued_requests
                            .fetch_sub(1, Ordering::Relaxed);
                        worker.admit_incoming_job(job, &metrics_worker);
                    }

                    worker.sync_closed_receivers();
                    worker.step_once(&metrics_worker);
                }

                let _ = worker.scheduler.kv_manager_mut().wait_and_reclaim_all();
                ready_worker.store(false, Ordering::Release);
            })
            .map_err(|err| FerrumError::Io {
                path: None,
                source: err,
            })?;

        let backend_label = init_rx.await.map_err(|_| FerrumError::Internal {
            message: "inference worker exited unexpectedly during initialization".to_string(),
        })??;

        Ok(Self {
            tx: Some(tx),
            ready,
            backend_label,
            metrics,
            join_handle: Some(join_handle),
        })
    }

    /// Spawns a dedicated OS thread backed by any custom [`WorkerExecutor`] factory
    /// (enables deterministic cancellation/timeout/overload testing without 1 GB weights).
    pub async fn spawn_with_factory<F>(
        max_queue_depth: usize,
        metrics: Arc<ServerMetrics>,
        factory: F,
    ) -> Result<Self>
    where
        F: FnOnce() -> Result<Box<dyn WorkerExecutor>> + Send + 'static,
    {
        if max_queue_depth == 0 {
            return Err(FerrumError::invalid_input("max_queue_depth must be > 0"));
        }

        let (tx, mut rx) = mpsc::channel::<WorkerJob>(max_queue_depth);
        let ready = Arc::new(AtomicBool::new(false));
        let ready_worker = Arc::clone(&ready);
        let metrics_worker = Arc::clone(&metrics);
        let (init_tx, init_rx) = oneshot::channel::<Result<String>>();

        let join_handle = thread::Builder::new()
            .name("ferrum-inference-worker".to_string())
            .spawn(move || {
                let mut executor = match factory() {
                    Ok(exec) => {
                        let label = exec.backend_label();
                        ready_worker.store(true, Ordering::Release);
                        let _ = init_tx.send(Ok(label));
                        exec
                    }
                    Err(err) => {
                        let _ = init_tx.send(Err(err));
                        return;
                    }
                };

                while let Some(job) = rx.blocking_recv() {
                    metrics_worker
                        .queued_requests
                        .fetch_sub(1, Ordering::Relaxed);
                    let was_cancelled = executor.execute(job, &metrics_worker);
                    if was_cancelled {
                        metrics_worker
                            .requests_cancelled
                            .fetch_add(1, Ordering::Relaxed);
                    }
                }

                ready_worker.store(false, Ordering::Release);
            })
            .map_err(|err| FerrumError::Io {
                path: None,
                source: err,
            })?;

        let backend_label = init_rx.await.map_err(|_| FerrumError::Internal {
            message: "inference worker exited unexpectedly during initialization".to_string(),
        })??;

        Ok(Self {
            tx: Some(tx),
            ready,
            backend_label,
            metrics,
            join_handle: Some(join_handle),
        })
    }

    /// Returns `true` while the inference worker is initialized and accepting jobs.
    pub fn is_ready(&self) -> bool {
        self.ready.load(Ordering::Acquire)
    }

    /// Marks the worker unready (for graceful drain / readiness testing).
    pub fn set_ready(&self, ready: bool) {
        self.ready.store(ready, Ordering::Release);
    }

    /// Returns the human-readable backend identifier (for example, `"cuda:0-bf16"`).
    pub fn backend_label(&self) -> &str {
        &self.backend_label
    }

    /// Non-blocking submission into the bounded worker queue.
    ///
    /// Returns `Err(SubmitError::QueueFull)` immediately when the queue is saturated so the
    /// HTTP layer can respond with `503 Service Unavailable` instead of buffering unboundedly.
    pub fn try_submit(&self, job: WorkerJob) -> std::result::Result<(), SubmitError> {
        let Some(ref tx) = self.tx else {
            return Err(SubmitError::WorkerClosed);
        };
        match tx.try_send(job) {
            Ok(()) => {
                self.metrics.queued_requests.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }
            Err(mpsc::error::TrySendError::Full(_)) => Err(SubmitError::QueueFull),
            Err(mpsc::error::TrySendError::Closed(_)) => Err(SubmitError::WorkerClosed),
        }
    }
}

impl Drop for InferenceWorker {
    fn drop(&mut self) {
        self.ready.store(false, Ordering::Release);
        // Drop sender first so the worker's `blocking_recv()` unblocks and exits cleanly.
        let _ = self.tx.take();
        if let Some(handle) = self.join_handle.take() {
            let _ = handle.join();
        }
    }
}
