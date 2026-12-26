#![forbid(unsafe_code)]
//! Command-line entrypoint for FERRUM (`doctor`, `model`, `run`, `serve`, `bench`).

mod bench_cmd;
mod doctor;
mod model_cmd;
mod run_cmd;
mod serve_cmd;

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use ferrum_core::CudaProbeStatus;
use ferrum_server::config::{DEFAULT_HOST, DEFAULT_MODEL_ALIAS, DEFAULT_PORT};

/// FERRUM — local LLM inference runtime built in Rust and CUDA C++.
#[derive(Debug, Parser)]
#[command(name = "ferrum", version, about)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Inspect host hardware, toolchains, and CUDA Driver API capabilities.
    Doctor {
        /// Print the complete environment manifest as machine-readable JSON.
        #[arg(long)]
        json: bool,

        /// Write the JSON environment manifest to the specified file path.
        #[arg(long, value_name = "PATH")]
        write_manifest: Option<PathBuf>,

        /// Exit with a non-zero status code if the live CUDA GPU probe is blocked.
        #[arg(long)]
        require_gpu: bool,
    },

    /// Fetch pinned checkpoints from HuggingFace Hub or inspect local offline models.
    Model {
        #[command(subcommand)]
        action: ModelAction,
    },

    /// Run offline single-prompt local inference on CPU or CUDA GPU (zero PyTorch).
    Run {
        /// Local model directory containing config.json, tokenizer.json, and model.safetensors.
        #[arg(long, value_name = "DIR")]
        model: PathBuf,

        /// Input prompt text.
        #[arg(long)]
        prompt: String,

        /// Optional system prompt (used in ChatML mode unless --raw is set).
        #[arg(long)]
        system: Option<String>,

        /// Bypass Qwen2.5 ChatML formatting and tokenize the prompt verbatim.
        #[arg(long)]
        raw: bool,

        /// Execution backend: `auto`, `cpu`, or `cuda` (no silent fallback if `cuda` is requested).
        #[arg(long, default_value = "auto")]
        backend: String,

        /// Compute precision: `auto`, `f32`, `bf16`, or `f16`.
        #[arg(long, default_value = "auto")]
        dtype: String,

        /// Maximum number of new tokens to generate.
        #[arg(long, default_value_t = 64)]
        max_tokens: usize,

        /// Maximum KV cache sequence length (`prompt + completion`).
        #[arg(long, default_value_t = 512)]
        max_seq: usize,

        /// Sampling temperature (`0.0` = deterministic greedy decoding).
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,

        /// Top-k sampling cutoff (`0` disables top-k).
        #[arg(long, default_value_t = 0)]
        top_k: usize,

        /// Nucleus top-p sampling cutoff in `(0.0, 1.0]`.
        #[arg(long, default_value_t = 1.0)]
        top_p: f32,

        /// Deterministic PRNG seed for stochastic sampling.
        #[arg(long, default_value_t = 42)]
        seed: u64,

        /// Stream generated tokens live to stdout (ignored when --json is set).
        #[arg(long)]
        stream: bool,

        /// Emit structured JSON output instead of plain text.
        #[arg(long)]
        json: bool,
    },

    /// Launch the loopback-default Axum HTTP/SSE OpenAI-compatible subset server.
    Serve {
        /// Local offline model directory.
        #[arg(long, value_name = "DIR")]
        model: PathBuf,

        /// Host IP to bind (loopback 127.0.0.1 by default; non-loopback requires auth + rate limit).
        #[arg(long, default_value = DEFAULT_HOST)]
        host: String,

        /// TCP port to bind.
        #[arg(long, default_value_t = DEFAULT_PORT)]
        port: u16,

        /// Execution backend: `auto`, `cpu`, or `cuda`.
        #[arg(long, default_value = "auto")]
        backend: String,

        /// Compute precision: `auto`, `f32`, `bf16`, or `f16`.
        #[arg(long, default_value = "auto")]
        dtype: String,

        /// Optional primary model ID advertised on `/v1/models` (defaults to directory name).
        #[arg(long)]
        model_id: Option<String>,

        /// Additional model alias accepted on `/v1/chat/completions`.
        #[arg(long, default_value = DEFAULT_MODEL_ALIAS)]
        model_alias: String,

        /// Maximum KV cache sequence length per request.
        #[arg(long, default_value_t = 512)]
        max_seq: usize,

        /// Maximum `max_tokens` accepted per request.
        #[arg(long, default_value_t = 256)]
        max_tokens: usize,

        /// Fixed tokens per physical paged KV block.
        #[arg(long, default_value_t = 16)]
        block_size: usize,

        /// Optional total physical KV blocks in the paged pool (auto-sized if omitted).
        #[arg(long)]
        kv_blocks: Option<usize>,

        /// Maximum concurrently active sequences batched in continuous scheduling (default 8).
        #[arg(long, default_value_t = 8)]
        max_active: usize,

        /// Maximum packed tokens processed per batched iteration (default 256).
        #[arg(long, default_value_t = 256)]
        max_batch_tokens: usize,

        /// Maximum prompt tokens per sequence per chunked-prefill step (default 64).
        #[arg(long, default_value_t = 64)]
        prefill_chunk_size: usize,

        /// Default `max_tokens` when omitted in client requests.
        #[arg(long, default_value_t = 64)]
        default_max_tokens: usize,

        /// Bounded worker queue capacity (returns HTTP 503 when saturated).
        #[arg(long, default_value_t = 16)]
        max_queue: usize,

        /// Hard per-request timeout in seconds.
        #[arg(long, default_value_t = 60)]
        timeout_secs: u64,

        /// Optional Bearer API key (`Authorization: Bearer <key>`). Required for non-loopback hosts.
        #[arg(long)]
        api_key: Option<String>,

        /// Optional requests-per-minute token-bucket rate limit. Required for non-loopback hosts.
        #[arg(long)]
        rate_limit_rpm: Option<u32>,
    },

    /// Run a concurrent HTTP/SSE benchmark sweep against a live `ferrum serve` endpoint.
    Bench {
        /// Base URL of the running FERRUM server (for example, `http://127.0.0.1:8080`).
        #[arg(long, default_value = "http://127.0.0.1:8080")]
        url: String,

        /// Model ID or alias to benchmark.
        #[arg(long, default_value = DEFAULT_MODEL_ALIAS)]
        model: String,

        /// Fixed prompt sent on every request for reproducible measurement.
        #[arg(long, default_value = "Explain what a CUDA warp is in one sentence.")]
        prompt: String,

        /// Maximum generated tokens per request.
        #[arg(long, default_value_t = 32)]
        max_tokens: usize,

        /// Sampling temperature (`0.0` = deterministic greedy).
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,

        /// Comma-separated concurrency levels to sweep (for example, `1,2,4`).
        #[arg(long, default_value = "1,2")]
        concurrency: String,

        /// Number of total requests to issue at each concurrency level.
        #[arg(long, default_value_t = 4)]
        requests_per_level: usize,

        /// Disable SSE streaming and measure non-streaming JSON responses instead.
        #[arg(long)]
        no_stream: bool,

        /// Optional Bearer API key if the target server requires authentication.
        #[arg(long)]
        api_key: Option<String>,

        /// Per-request HTTP timeout in seconds.
        #[arg(long, default_value_t = 60)]
        timeout_secs: u64,

        /// Optional path to save raw JSON benchmark results.
        #[arg(long, value_name = "PATH")]
        output: Option<PathBuf>,

        /// Print full JSON report to stdout instead of human table.
        #[arg(long)]
        json: bool,
    },
}

#[derive(Debug, Subcommand)]
enum ModelAction {
    /// Download a pinned HuggingFace model revision atomically with SHA-256 verification.
    Fetch {
        /// HuggingFace repository ID (for example, `Qwen/Qwen2.5-0.5B-Instruct`).
        repo_id: String,

        /// Pinned 40-character Git commit SHA.
        #[arg(long)]
        revision: String,

        /// Target local directory (defaults to `models/<lowercase-model-name>`).
        #[arg(long, value_name = "DIR")]
        output: Option<PathBuf>,

        /// Allow non-SHA branch/tag revisions (discouraged for reproducibility).
        #[arg(long)]
        allow_unpinned: bool,

        /// Emit machine-readable JSON summary.
        #[arg(long)]
        json: bool,
    },

    /// Validate and inspect an offline local model directory (zero network calls).
    Inspect {
        /// Local model directory path.
        path: PathBuf,

        /// Emit machine-readable JSON inspection report.
        #[arg(long)]
        json: bool,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();

    match cli.command {
        Commands::Doctor {
            json,
            write_manifest,
            require_gpu,
        } => {
            let manifest = doctor::collect_manifest();

            if let Some(path) = write_manifest.as_deref()
                && let Err(err) = doctor::write_manifest_file(path, &manifest)
            {
                eprintln!("error: {err}");
                return ExitCode::FAILURE;
            }

            if json {
                match serde_json::to_string_pretty(&manifest) {
                    Ok(rendered) => println!("{rendered}"),
                    Err(err) => {
                        eprintln!("error: failed to serialize manifest to JSON: {err}");
                        return ExitCode::FAILURE;
                    }
                }
            } else {
                println!("{}", doctor::format_human_report(&manifest));
                if let Some(path) = write_manifest {
                    println!("Manifest written to: {}", path.display());
                }
            }

            if require_gpu && matches!(manifest.cuda.status, CudaProbeStatus::Blocked { .. }) {
                eprintln!("error: --require-gpu set, but CUDA probe status is BLOCKED.");
                return ExitCode::FAILURE;
            }

            ExitCode::SUCCESS
        }

        Commands::Model { action } => match action {
            ModelAction::Inspect { path, json } => match model_cmd::inspect_local_model(&path) {
                Ok(report) => {
                    if json {
                        println!(
                            "{}",
                            serde_json::to_string_pretty(&report).expect("serialize inspect")
                        );
                    } else {
                        print!("{}", model_cmd::format_inspect_report(&report));
                    }
                    ExitCode::SUCCESS
                }
                Err(err) => {
                    eprintln!("error: {err}");
                    ExitCode::FAILURE
                }
            },
            ModelAction::Fetch {
                repo_id,
                revision,
                output,
                allow_unpinned,
                json,
            } => run_async(async move {
                let report =
                    model_cmd::fetch_pinned_model(&repo_id, &revision, output, allow_unpinned)
                        .await?;
                if json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&report).expect("serialize fetch")
                    );
                } else {
                    println!(
                        "Fetched {}@{} -> {} ({} files, {} bytes)",
                        report.repo_id,
                        report.revision,
                        report.output_dir,
                        report.files.len(),
                        report.total_bytes
                    );
                }
                Ok(())
            }),
        },

        Commands::Run {
            model,
            prompt,
            system,
            raw,
            backend,
            dtype,
            max_tokens,
            max_seq,
            temperature,
            top_k,
            top_p,
            seed,
            stream,
            json,
        } => {
            let opts = run_cmd::RunOptions {
                model_dir: &model,
                prompt: &prompt,
                system: system.as_deref(),
                raw,
                backend: &backend,
                dtype: &dtype,
                max_tokens,
                max_seq,
                temperature,
                top_k,
                top_p,
                seed,
                stream_stdout: stream,
                json,
            };
            match run_cmd::execute_run(&opts) {
                Ok(report) => {
                    if json {
                        println!(
                            "{}",
                            serde_json::to_string_pretty(&report).expect("serialize run")
                        );
                    } else {
                        if !stream {
                            println!("{}", report.decoded_text);
                        }
                        eprintln!(
                            "[ferrum run | {} | prompt={} tok | gen={} tok | stop={} | ttft={:.1} ms | tpot={:.2} ms ({:.1} tok/s)]",
                            report.backend,
                            report.prompt_tokens,
                            report.generated_tokens.len(),
                            report.stop_reason,
                            report.ttft_ms,
                            report.tpot_ms,
                            report.decode_tokens_per_sec
                        );
                    }
                    ExitCode::SUCCESS
                }
                Err(err) => {
                    eprintln!("error: {err}");
                    ExitCode::FAILURE
                }
            }
        }

        Commands::Serve {
            model,
            host,
            port,
            backend,
            dtype,
            model_id,
            model_alias,
            max_seq,
            max_tokens,
            block_size,
            kv_blocks,
            max_active,
            max_batch_tokens,
            prefill_chunk_size,
            default_max_tokens,
            max_queue,
            timeout_secs,
            api_key,
            rate_limit_rpm,
        } => run_async(serve_cmd::execute_serve(serve_cmd::ServeOptions {
            model_dir: model,
            host,
            port,
            backend,
            dtype,
            model_id,
            model_alias,
            max_seq,
            block_size,
            kv_blocks,
            max_active,
            max_batch_tokens,
            prefill_chunk_size,
            max_tokens,
            default_max_tokens,
            max_queue,
            timeout_secs,
            api_key,
            rate_limit_rpm,
        })),

        Commands::Bench {
            url,
            model,
            prompt,
            max_tokens,
            temperature,
            concurrency,
            requests_per_level,
            no_stream,
            api_key,
            timeout_secs,
            output,
            json,
        } => {
            let levels = match bench_cmd::parse_concurrency_list(&concurrency) {
                Ok(v) => v,
                Err(err) => {
                    eprintln!("error: {err}");
                    return ExitCode::FAILURE;
                }
            };
            run_async(async move {
                let report = bench_cmd::execute_bench(bench_cmd::BenchOptions {
                    url,
                    model,
                    prompt,
                    max_tokens,
                    temperature,
                    concurrency_levels: levels,
                    requests_per_level,
                    stream: !no_stream,
                    api_key,
                    timeout_secs,
                    output: output.clone(),
                })
                .await?;
                if json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&report).expect("serialize bench")
                    );
                } else {
                    print!("{}", bench_cmd::format_bench_report(&report));
                    if let Some(path) = output {
                        println!("Raw JSON results written to: {}", path.display());
                    }
                }
                Ok(())
            })
        }
    }
}

fn run_async<F>(fut: F) -> ExitCode
where
    F: std::future::Future<Output = ferrum_core::Result<()>>,
{
    let rt = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(err) => {
            eprintln!("error: failed to initialize Tokio runtime: {err}");
            return ExitCode::FAILURE;
        }
    };
    match rt.block_on(fut) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
