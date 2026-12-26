//! Implementation of `ferrum serve` launching the loopback-default Axum HTTP/SSE server.

use std::path::PathBuf;
use std::sync::Arc;

use ferrum_core::Result;
use ferrum_server::{
    AppState, InferenceWorker, ServerConfig, ServerMetrics, WorkerBackendKind, WorkerLaunchConfig,
    serve_until,
};
use tracing_subscriber::EnvFilter;

use crate::run_cmd::{ResolvedBackend, resolve_backend_and_dtype};

/// CLI options for `ferrum serve`.
#[derive(Debug, Clone)]
pub struct ServeOptions {
    pub model_dir: PathBuf,
    pub host: String,
    pub port: u16,
    pub backend: String,
    pub dtype: String,
    pub model_id: Option<String>,
    pub model_alias: String,
    pub max_seq: usize,
    pub block_size: usize,
    pub kv_blocks: Option<usize>,
    pub max_active: usize,
    pub max_batch_tokens: usize,
    pub prefill_chunk_size: usize,
    pub max_tokens: usize,
    pub default_max_tokens: usize,
    pub max_queue: usize,
    pub timeout_secs: u64,
    pub api_key: Option<String>,
    pub rate_limit_rpm: Option<u32>,
}

/// Validates config, spawns dedicated inference worker, and serves until Ctrl+C.
pub async fn execute_serve(opts: ServeOptions) -> Result<()> {
    let _ = tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .try_init();

    let resolved = resolve_backend_and_dtype(&opts.backend, &opts.dtype)?;
    let model_id = opts.model_id.unwrap_or_else(|| {
        opts.model_dir
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("ferrum-model")
            .to_string()
    });

    let min_blocks = opts.max_seq.div_ceil(opts.block_size.max(1));
    let kv_num_blocks = opts.kv_blocks.unwrap_or_else(|| (min_blocks * 4).max(128));

    let server_cfg = ServerConfig {
        host: opts.host,
        port: opts.port,
        model_id: model_id.clone(),
        model_aliases: vec![opts.model_alias.clone()],
        max_queue_depth: opts.max_queue,
        max_seq_len: opts.max_seq,
        kv_block_size: opts.block_size,
        kv_num_blocks,
        max_active_sequences: opts.max_active,
        max_tokens_per_step: opts.max_batch_tokens,
        prefill_chunk_size: opts.prefill_chunk_size,
        max_tokens_limit: opts.max_tokens,
        default_max_tokens: opts.default_max_tokens.min(opts.max_tokens),
        request_timeout_secs: opts.timeout_secs,
        api_key: opts.api_key,
        rate_limit_rpm: opts.rate_limit_rpm,
        ..ServerConfig::default()
    };
    server_cfg.validate()?;

    let worker_backend = match resolved {
        ResolvedBackend::CpuF32 => WorkerBackendKind::CpuF32,
        ResolvedBackend::Cuda { dtype } => WorkerBackendKind::Cuda {
            device_ordinal: 0,
            dtype,
        },
    };

    eprintln!(
        "Loading local model from {} on {}...",
        opts.model_dir.display(),
        worker_backend.label()
    );
    let metrics = Arc::new(ServerMetrics::new());
    let worker = InferenceWorker::spawn_qwen2(
        WorkerLaunchConfig {
            model_dir: opts.model_dir,
            backend: worker_backend,
            max_queue_depth: server_cfg.max_queue_depth,
            kv_block_size: server_cfg.kv_block_size,
            kv_num_blocks: server_cfg.kv_num_blocks,
            max_active_sequences: server_cfg.max_active_sequences,
            max_tokens_per_step: server_cfg.max_tokens_per_step,
            prefill_chunk_size: server_cfg.prefill_chunk_size,
        },
        Arc::clone(&metrics),
    )
    .await?;

    let auth_label = if server_cfg.api_key.is_some() {
        "enabled (Bearer)"
    } else {
        "disabled (loopback-only)"
    };
    let rl_label = server_cfg
        .rate_limit_rpm
        .map(|rpm| format!("{rpm} req/min"))
        .unwrap_or_else(|| "disabled".to_string());
    let aliases = server_cfg.advertised_models();
    let backend_str = worker.backend_label().to_string();

    let state = AppState::new(server_cfg, worker, metrics)?;
    serve_until(
        state,
        move |addr| {
            eprintln!("=== FERRUM Server Listening ===");
            eprintln!("  Base URL   : http://{addr}");
            eprintln!("  Backend    : {backend_str}");
            eprintln!("  Models     : {aliases:?}");
            eprintln!("  Auth       : {auth_label}");
            eprintln!("  Rate Limit : {rl_label}");
            eprintln!("  Endpoints  : GET /health, /ready, /v1/models, /metrics | POST /v1/chat/completions");
            eprintln!("  Press Ctrl+C to stop cleanly.");
        },
        async {
            let _ = tokio::signal::ctrl_c().await;
            eprintln!("\nShutdown signal received; draining and releasing resources...");
        },
    )
    .await
}
