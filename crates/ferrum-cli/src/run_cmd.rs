//! Offline local inference runner for `ferrum run`.

use std::io::{self, Write};
use std::path::Path;

use ferrum_core::{CudaProbeStatus, DType, FerrumError, Result};
use ferrum_engine::{CpuQwen2Engine, SamplingParams, StreamControl, generate_tokens_streaming};
use ferrum_model::{
    ChatMessage, FerrumTokenizer, Qwen2Config, WeightLoadDType, load_qwen2_weights,
};
use serde::Serialize;

#[cfg(feature = "cuda")]
use ferrum_engine::CudaQwen2Engine;

/// Resolved backend and precision chosen for execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolvedBackend {
    /// CPU FP32 reference engine.
    CpuF32,
    /// GPU CUDA engine on ordinal 0 with selected dtype (`F32`, `Bf16`, `F16`).
    Cuda { dtype: DType },
}

impl ResolvedBackend {
    /// Human-readable label (`"cpu-f32"`, `"cuda-bf16"`, etc.).
    pub fn label(self) -> String {
        match self {
            Self::CpuF32 => "cpu-f32".to_string(),
            Self::Cuda { dtype } => format!("cuda-{}", dtype.name()),
        }
    }
}

/// Resolves `--backend` and `--dtype` without ever silently falling back when `cuda` is requested.
pub fn resolve_backend_and_dtype(backend: &str, dtype: &str) -> Result<ResolvedBackend> {
    let parsed_dtype = match dtype {
        "auto" => None,
        "f32" => Some(DType::F32),
        "bf16" => Some(DType::Bf16),
        "f16" => Some(DType::F16),
        other => {
            return Err(FerrumError::invalid_input(format!(
                "unsupported --dtype {other:?} (supported: auto, f32, bf16, f16)"
            )));
        }
    };

    match backend {
        "cpu" => {
            if let Some(dt) = parsed_dtype
                && dt != DType::F32
            {
                return Err(FerrumError::Unsupported {
                    feature: format!(
                        "CPU inference engine runs FP32 reference only (got --dtype {dt})"
                    ),
                });
            }
            Ok(ResolvedBackend::CpuF32)
        }
        "cuda" => {
            if !ferrum_cuda::is_cuda_feature_enabled() {
                return Err(FerrumError::cuda_unavailable(
                    "CUDA backend requested, but `ferrum` was built without `--features cuda`.",
                    "Rebuild with `cargo build --release --features cuda` or pass `--backend cpu`.",
                ));
            }
            let probe = ferrum_cuda::probe_cuda();
            if let CudaProbeStatus::Blocked {
                reason,
                remediation,
            } = probe.status
            {
                return Err(FerrumError::cuda_unavailable(reason, remediation));
            }
            Ok(ResolvedBackend::Cuda {
                dtype: parsed_dtype.unwrap_or(DType::Bf16),
            })
        }
        "auto" => {
            if ferrum_cuda::is_cuda_feature_enabled()
                && matches!(
                    ferrum_cuda::probe_cuda().status,
                    CudaProbeStatus::Available { .. }
                )
            {
                Ok(ResolvedBackend::Cuda {
                    dtype: parsed_dtype.unwrap_or(DType::Bf16),
                })
            } else {
                if let Some(dt) = parsed_dtype
                    && dt != DType::F32
                {
                    return Err(FerrumError::Unsupported {
                        feature: format!(
                            "auto-selected CPU backend only supports f32 (got --dtype {dt}); pass --backend cuda on a CUDA build"
                        ),
                    });
                }
                Ok(ResolvedBackend::CpuF32)
            }
        }
        other => Err(FerrumError::invalid_input(format!(
            "unsupported --backend {other:?} (supported: auto, cpu, cuda)"
        ))),
    }
}

/// Parameters for `ferrum run`.
#[derive(Debug, Clone)]
pub struct RunOptions<'a> {
    pub model_dir: &'a Path,
    pub prompt: &'a str,
    pub system: Option<&'a str>,
    pub raw: bool,
    pub backend: &'a str,
    pub dtype: &'a str,
    pub max_tokens: usize,
    pub max_seq: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub seed: u64,
    pub stream_stdout: bool,
    pub json: bool,
}

/// Machine-readable result emitted by `ferrum run --json`.
#[derive(Debug, Serialize)]
pub struct RunReport {
    pub model_dir: String,
    pub backend: String,
    pub prompt_tokens: usize,
    pub generated_tokens: Vec<u32>,
    pub decoded_text: String,
    pub stop_reason: String,
    pub prefill_ms: f64,
    pub ttft_ms: f64,
    pub decode_ms: f64,
    pub tpot_ms: f64,
    pub decode_tokens_per_sec: f64,
}

/// Executes offline local inference against `opts.model_dir`.
pub fn execute_run(opts: &RunOptions<'_>) -> Result<RunReport> {
    let resolved = resolve_backend_and_dtype(opts.backend, opts.dtype)?;
    let config = Qwen2Config::from_dir(opts.model_dir)?;
    let tokenizer = FerrumTokenizer::from_dir(opts.model_dir)?;

    let prompt_tokens = if opts.raw {
        tokenizer.encode(opts.prompt, false)?
    } else {
        let mut msgs = Vec::new();
        if let Some(sys) = opts.system {
            msgs.push(ChatMessage::system(sys));
        }
        msgs.push(ChatMessage::user(opts.prompt));
        tokenizer.encode_chat(&msgs, true)?
    };

    let params = SamplingParams {
        temperature: opts.temperature,
        top_k: opts.top_k,
        top_p: opts.top_p,
        seed: opts.seed,
        max_new_tokens: opts.max_tokens,
        eos_token_ids: config.eos_token_ids(),
    };
    params.validate()?;

    let stream_live = opts.stream_stdout && !opts.json;
    let mut emitted_ids = Vec::with_capacity(opts.max_tokens);
    let mut emitted_bytes = 0usize;

    let mut on_token = |ev: ferrum_engine::TokenEvent| -> StreamControl {
        if stream_live && !ev.is_eos {
            emitted_ids.push(ev.token_id);
            if let Ok(decoded) = tokenizer.decode(&emitted_ids, true)
                && !decoded.ends_with('\u{FFFD}')
                && decoded.len() > emitted_bytes
                && decoded.is_char_boundary(emitted_bytes)
            {
                let delta = &decoded[emitted_bytes..];
                emitted_bytes = decoded.len();
                let mut stdout = io::stdout();
                let _ = stdout.write_all(delta.as_bytes());
                let _ = stdout.flush();
            }
        }
        StreamControl::Continue
    };

    let result = match resolved {
        ResolvedBackend::CpuF32 => {
            let weights = load_qwen2_weights(opts.model_dir, &config, WeightLoadDType::F32)?;
            let engine = CpuQwen2Engine::from_weights(&weights)?;
            generate_tokens_streaming(
                &engine,
                &prompt_tokens,
                &params,
                opts.max_seq,
                &mut on_token,
            )?
        }
        ResolvedBackend::Cuda { dtype } => {
            #[cfg(feature = "cuda")]
            {
                let weights = load_qwen2_weights(opts.model_dir, &config, WeightLoadDType::Native)?;
                let engine = CudaQwen2Engine::from_weights(&weights, 0, dtype)?;
                generate_tokens_streaming(
                    &engine,
                    &prompt_tokens,
                    &params,
                    opts.max_seq,
                    &mut on_token,
                )?
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = dtype;
                unreachable!("resolve_backend_and_dtype blocks CUDA when feature is disabled")
            }
        }
    };

    let decoded_text = tokenizer.decode(&result.generated_tokens, true)?;
    if stream_live {
        if decoded_text.len() > emitted_bytes && decoded_text.is_char_boundary(emitted_bytes) {
            let _ = io::stdout().write_all(&decoded_text.as_bytes()[emitted_bytes..]);
        }
        println!();
    }

    Ok(RunReport {
        model_dir: opts.model_dir.display().to_string(),
        backend: resolved.label(),
        prompt_tokens: result.prompt_tokens.len(),
        generated_tokens: result.generated_tokens,
        decoded_text,
        stop_reason: format!("{:?}", result.stop_reason),
        prefill_ms: result.timings.prefill_ms,
        ttft_ms: result.timings.ttft_ms,
        decode_ms: result.timings.decode_ms,
        tpot_ms: result.timings.tpot_ms,
        decode_tokens_per_sec: result.timings.decode_tokens_per_sec,
    })
}
