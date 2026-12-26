//! Dedicated OS inference worker thread communicating over bounded Tokio channels.
//!
//! Architectural invariant (`IMPLEMENTATION.md` Section 2):
//! - The async HTTP runtime NEVER executes model forward passes or CUDA calls.
//! - One dedicated OS thread owns the engine (`CpuQwen2Engine` or `CudaQwen2Engine`),
//!   CUDA context/streams, and tokenizer cleanly until shutdown.
//! - Requests arrive over a bounded `mpsc` channel (`try_send` -> HTTP `503` when full)
//!   and stream tokens back over bounded per-request channels with cooperative
//!   cancellation on client disconnect or request timeout.

use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};

use ferrum_core::{DType, FerrumError, Result};
use ferrum_engine::{
    CpuQwen2Engine, SamplingParams, StopReason, StreamControl, generate_tokens_streaming,
};
use ferrum_model::{
    ChatMessage, FerrumTokenizer, Qwen2Config, WeightLoadDType, load_qwen2_weights,
};
use tokio::sync::{mpsc, oneshot};

#[cfg(feature = "cuda")]
use ferrum_engine::CudaQwen2Engine;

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

/// Configuration for spawning a real local Qwen2 [`InferenceWorker`].
#[derive(Debug, Clone)]
pub struct WorkerLaunchConfig {
    /// Local offline model directory (`config.json`, `tokenizer.json`, `model.safetensors`).
    pub model_dir: PathBuf,
    /// Target CPU or CUDA backend + dtype.
    pub backend: WorkerBackendKind,
    /// Bounded request queue depth (`try_send` rejects with `503` when full).
    pub max_queue_depth: usize,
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
    /// Validated ChatML messages (tokenized inside the worker or pre-tokenized).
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

/// Dependency-injected execution trait run strictly on the dedicated worker OS thread.
///
/// Implemented by [`Qwen2WorkerExecutor`] (CPU & CUDA) and mock executors in tests.
pub trait WorkerExecutor {
    /// Human-readable backend description (for example, `"cuda:0-bf16"`).
    fn backend_label(&self) -> String;

    /// Model EOS stop token IDs merged into each request's sampling parameters.
    fn eos_token_ids(&self) -> Vec<u32>;

    /// Executes one job, streaming events to `job.event_tx` and honoring `job.cancel_flag`.
    ///
    /// Returns `true` if the job ended via cancellation (`cancel_flag` or closed receiver).
    fn execute(&mut self, job: WorkerJob, metrics: &ServerMetrics) -> bool;
}

/// Real Qwen2 executor owned exclusively by the dedicated worker thread.
enum RealEngine {
    Cpu(Box<CpuQwen2Engine>),
    #[cfg(feature = "cuda")]
    Cuda(Box<CudaQwen2Engine>),
}

struct Qwen2WorkerExecutor {
    engine: RealEngine,
    tokenizer: FerrumTokenizer,
    config: Qwen2Config,
    backend_label: String,
}

impl Qwen2WorkerExecutor {
    fn load(cfg: &WorkerLaunchConfig) -> Result<Self> {
        let model_cfg = Qwen2Config::from_dir(&cfg.model_dir)?;
        let tokenizer = FerrumTokenizer::from_dir(&cfg.model_dir)?;

        let (engine, backend_label) = match cfg.backend {
            WorkerBackendKind::CpuF32 => {
                let weights = load_qwen2_weights(&cfg.model_dir, &model_cfg, WeightLoadDType::F32)?;
                let cpu = CpuQwen2Engine::from_weights(&weights)?;
                (RealEngine::Cpu(Box::new(cpu)), cfg.backend.label())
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
                    (RealEngine::Cuda(Box::new(gpu)), cfg.backend.label())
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

        Ok(Self {
            engine,
            tokenizer,
            config: model_cfg,
            backend_label,
        })
    }
}

impl WorkerExecutor for Qwen2WorkerExecutor {
    fn backend_label(&self) -> String {
        self.backend_label.clone()
    }

    fn eos_token_ids(&self) -> Vec<u32> {
        self.config.eos_token_ids()
    }

    fn execute(&mut self, mut job: WorkerJob, metrics: &ServerMetrics) -> bool {
        if job.cancel_flag.load(Ordering::Acquire) || job.event_tx.is_closed() {
            return true;
        }

        let prompt_tokens = match self.tokenizer.encode_chat(&job.messages, true) {
            Ok(ids) => ids,
            Err(err) => {
                let _ = job.event_tx.blocking_send(WorkerStreamEvent::Failed {
                    message: format!("failed to tokenize chat messages: {err}"),
                });
                return false;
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
            return false;
        }

        if job.params.eos_token_ids.is_empty() {
            job.params.eos_token_ids = self.config.eos_token_ids();
        }
        // Cap generation so total length never exceeds max_seq_len KV capacity.
        let remaining_kv = job.max_seq_len.saturating_sub(prompt_tokens.len());
        job.params.max_new_tokens = job.params.max_new_tokens.min(remaining_kv);

        let mut emitted_ids: Vec<u32> = Vec::with_capacity(job.params.max_new_tokens);
        let mut emitted_bytes = 0usize;
        let mut cancelled = false;

        let tokenizer = &self.tokenizer;
        let event_tx = &job.event_tx;
        let cancel_flag = &job.cancel_flag;

        let mut on_token = |ev: ferrum_engine::TokenEvent| -> StreamControl {
            if cancel_flag.load(Ordering::Acquire) || event_tx.is_closed() {
                cancelled = true;
                return StreamControl::Cancel;
            }

            if !ev.is_eos {
                emitted_ids.push(ev.token_id);
                if let Ok(decoded) = tokenizer.decode(&emitted_ids, true)
                    && !decoded.ends_with('\u{FFFD}')
                    && decoded.len() > emitted_bytes
                    && decoded.is_char_boundary(emitted_bytes)
                {
                    let delta = decoded[emitted_bytes..].to_string();
                    emitted_bytes = decoded.len();
                    if event_tx
                        .blocking_send(WorkerStreamEvent::Delta {
                            text: delta,
                            token_id: ev.token_id,
                        })
                        .is_err()
                    {
                        cancelled = true;
                        return StreamControl::Cancel;
                    }
                }
            }

            if cancel_flag.load(Ordering::Acquire) || event_tx.is_closed() {
                cancelled = true;
                StreamControl::Cancel
            } else {
                StreamControl::Continue
            }
        };

        let gen_result = match &self.engine {
            RealEngine::Cpu(cpu) => generate_tokens_streaming(
                cpu.as_ref(),
                &prompt_tokens,
                &job.params,
                job.max_seq_len,
                &mut on_token,
            ),
            #[cfg(feature = "cuda")]
            RealEngine::Cuda(gpu) => generate_tokens_streaming(
                gpu.as_ref(),
                &prompt_tokens,
                &job.params,
                job.max_seq_len,
                &mut on_token,
            ),
        };

        match gen_result {
            Ok(res) => {
                if cancelled || res.stop_reason == StopReason::Cancelled {
                    return true;
                }

                // Flush any buffered UTF-8 suffix if the last token ended cleanly.
                if let Ok(decoded) = self.tokenizer.decode(&emitted_ids, true)
                    && decoded.len() > emitted_bytes
                    && decoded.is_char_boundary(emitted_bytes)
                {
                    let tail = decoded[emitted_bytes..].to_string();
                    if !tail.is_empty()
                        && let Some(&last_id) = emitted_ids.last()
                    {
                        let _ = job.event_tx.blocking_send(WorkerStreamEvent::Delta {
                            text: tail,
                            token_id: last_id,
                        });
                    }
                }

                let finish_reason = match res.stop_reason {
                    StopReason::EosToken(_) => "stop",
                    StopReason::MaxTokens => "length",
                    StopReason::Cancelled => return true,
                };
                metrics.observe_inference_timing(res.timings.prefill_ms, res.timings.decode_ms);
                let _ = job.event_tx.blocking_send(WorkerStreamEvent::Finished {
                    finish_reason,
                    prompt_tokens: res.timings.prompt_tokens,
                    completion_tokens: res.timings.generated_tokens,
                    prefill_ms: res.timings.prefill_ms,
                    decode_ms: res.timings.decode_ms,
                });
                false
            }
            Err(err) => {
                let _ = job.event_tx.blocking_send(WorkerStreamEvent::Failed {
                    message: err.to_string(),
                });
                false
            }
        }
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
    /// Spawns a dedicated OS thread that loads the local Qwen2 model and serves jobs
    /// over a bounded queue (`max_queue_depth`).
    pub async fn spawn_qwen2(cfg: WorkerLaunchConfig, metrics: Arc<ServerMetrics>) -> Result<Self> {
        let queue_depth = cfg.max_queue_depth;
        Self::spawn_with_factory(queue_depth, metrics, move || {
            Ok(Box::new(Qwen2WorkerExecutor::load(&cfg)?))
        })
        .await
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
