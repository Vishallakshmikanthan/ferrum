//! Standalone FERRUM P03 Qwen2 evaluation & text-generation binary (zero Python/PyTorch).
//!
//! Used both for direct local generation without PyTorch and by `python/oracle/p03_oracle.py`
//! to compare all 24 layer hidden states, logits, tokenization, and greedy outputs against
//! HuggingFace Transformers.

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use ferrum_core::DType;
use ferrum_engine::{CpuQwen2Engine, SamplingParams, generate_tokens};
use ferrum_model::{
    ChatMessage, FerrumTokenizer, Qwen2Config, WeightLoadDType, format_qwen2_chat_prompt,
    load_qwen2_weights,
};
use serde::Serialize;

#[cfg(feature = "cuda")]
use ferrum_engine::CudaQwen2Engine;

#[derive(Debug, Serialize)]
struct TraceReport {
    backend: String,
    dtype: String,
    device: String,
    model_dir: String,
    tensor_count: usize,
    total_parameters: u64,
    weight_vram_bytes: Option<usize>,
    token_ids: Vec<u32>,
    formatted_prompt: Option<String>,
    /// Last-token hidden state after embedding (`[hidden_size]`).
    embedding_last_token: Vec<f32>,
    /// Last-token hidden state after each decoder layer (`[num_layers][hidden_size]`).
    layer_last_token: Vec<Vec<f32>>,
    /// Last-token hidden state after final RMSNorm (`[hidden_size]`).
    final_norm_last_token: Vec<f32>,
    /// Top-10 `(token_id, logit)` pairs sorted descending.
    top10_logits: Vec<(u32, f32)>,
    /// Optional binary file path where full FP32 `[vocab_size]` logits were written.
    logits_f32_path: Option<String>,
}

#[derive(Debug, Serialize)]
struct GenerateReport {
    backend: String,
    dtype: String,
    device: String,
    prompt_tokens: Vec<u32>,
    generated_tokens: Vec<u32>,
    decoded_text: String,
    stop_reason: String,
    weight_vram_bytes: Option<usize>,
    kv_cache_bytes: usize,
    prefill_ms: f64,
    ttft_ms: f64,
    decode_ms: f64,
    tpot_ms: f64,
    decode_tokens_per_sec: f64,
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("qwen_eval error: {msg}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    let get_arg = |flag: &str| -> Option<String> {
        args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
    };
    let has_flag = |flag: &str| args.iter().any(|a| a == flag);

    let mode = get_arg("--mode").unwrap_or_else(|| "generate".to_string());
    let model_dir = PathBuf::from(
        get_arg("--model").unwrap_or_else(|| "models/qwen2.5-0.5b-instruct".to_string()),
    );
    let backend = get_arg("--backend").unwrap_or_else(|| "cpu".to_string());
    let dtype_str = get_arg("--dtype").unwrap_or_else(|| "f32".to_string());
    let max_seq_len: usize = get_arg("--max-seq")
        .as_deref()
        .unwrap_or("512")
        .parse()
        .map_err(|e| format!("invalid --max-seq: {e}"))?;

    let dtype = match dtype_str.as_str() {
        "f32" => DType::F32,
        "bf16" => DType::Bf16,
        "f16" => DType::F16,
        other => return Err(format!("unsupported --dtype {other} (use f32, bf16, f16)")),
    };

    let config = Qwen2Config::from_dir(&model_dir).map_err(|e| e.to_string())?;
    let tokenizer = FerrumTokenizer::from_dir(&model_dir).map_err(|e| e.to_string())?;

    let (token_ids, formatted_prompt) = if let Some(tok_csv) = get_arg("--tokens") {
        let ids: Vec<u32> = tok_csv
            .split(',')
            .filter(|s| !s.trim().is_empty())
            .map(|s| s.trim().parse::<u32>())
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("invalid --tokens: {e}"))?;
        (ids, None)
    } else {
        let prompt =
            get_arg("--prompt").unwrap_or_else(|| "Explain GPU memory briefly.".to_string());
        if has_flag("--chat") {
            let messages = match get_arg("--system") {
                Some(sys) => vec![ChatMessage::system(sys), ChatMessage::user(prompt)],
                None => vec![ChatMessage::user(prompt)],
            };
            let formatted = format_qwen2_chat_prompt(&messages, true).map_err(|e| e.to_string())?;
            let ids = tokenizer
                .encode(&formatted, true)
                .map_err(|e| e.to_string())?;
            (ids, Some(formatted))
        } else {
            let ids = tokenizer
                .encode(&prompt, false)
                .map_err(|e| e.to_string())?;
            (ids, Some(prompt))
        }
    };

    if mode == "tokenize" {
        let out = serde_json::json!({
            "formatted_prompt": formatted_prompt,
            "token_ids": token_ids,
        });
        println!(
            "{}",
            serde_json::to_string(&out).map_err(|e| e.to_string())?
        );
        return Ok(());
    }

    let load_dtype = if backend == "cpu" {
        WeightLoadDType::F32
    } else {
        WeightLoadDType::Native
    };
    let weights = load_qwen2_weights(&model_dir, &config, load_dtype).map_err(|e| e.to_string())?;

    if mode == "trace" {
        let logits_dump_path = get_arg("--dump-logits-f32");
        let (trace, device_name, weight_vram_bytes) = match backend.as_str() {
            "cpu" => {
                if dtype != DType::F32 {
                    return Err("cpu backend only supports --dtype f32 in qwen_eval".to_string());
                }
                let engine = CpuQwen2Engine::from_weights(&weights).map_err(|e| e.to_string())?;
                let mut cache = engine
                    .create_kv_cache(max_seq_len)
                    .map_err(|e| e.to_string())?;
                let tr = engine
                    .forward_with_trace(&token_ids, &mut cache)
                    .map_err(|e| e.to_string())?;
                (tr, "cpu-reference".to_string(), None)
            }
            "cuda" => {
                #[cfg(feature = "cuda")]
                {
                    let engine = CudaQwen2Engine::from_weights(&weights, 0, dtype)
                        .map_err(|e| e.to_string())?;
                    let mut cache = engine
                        .create_kv_cache(max_seq_len)
                        .map_err(|e| e.to_string())?;
                    let tr = engine
                        .forward_with_trace(&token_ids, &mut cache)
                        .map_err(|e| e.to_string())?;
                    let dev = engine.device_name().to_string();
                    let vram = Some(engine.weight_vram_bytes());
                    (tr, dev, vram)
                }
                #[cfg(not(feature = "cuda"))]
                {
                    return Err(
                        "qwen_eval was compiled without --features cuda; rebuild with --features cuda"
                            .to_string(),
                    );
                }
            }
            other => return Err(format!("unknown --backend {other} (use cpu or cuda)")),
        };

        let hidden = config.hidden_size;
        let last_off = (trace.seq_len - 1) * hidden;
        let embedding_last_token = trace.embedding_hidden[last_off..last_off + hidden].to_vec();
        let layer_last_token: Vec<Vec<f32>> = trace
            .layer_outputs
            .iter()
            .map(|h| h[last_off..last_off + hidden].to_vec())
            .collect();
        let final_norm_last_token = trace.final_norm_hidden[last_off..last_off + hidden].to_vec();

        let mut indexed: Vec<(u32, f32)> = trace
            .last_token_logits
            .iter()
            .enumerate()
            .map(|(i, &v)| (i as u32, v))
            .collect();
        indexed.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        indexed.truncate(10);

        if let Some(ref dump_path) = logits_dump_path {
            let mut bytes = Vec::with_capacity(trace.last_token_logits.len() * 4);
            for &v in &trace.last_token_logits {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            fs::write(dump_path, bytes).map_err(|e| format!("write logits dump: {e}"))?;
        }

        let report = TraceReport {
            backend,
            dtype: dtype.name().to_string(),
            device: device_name,
            model_dir: model_dir.display().to_string(),
            tensor_count: weights.inventory.tensor_count,
            total_parameters: weights.inventory.total_parameters,
            weight_vram_bytes,
            token_ids,
            formatted_prompt,
            embedding_last_token,
            layer_last_token,
            final_norm_last_token,
            top10_logits: indexed,
            logits_f32_path: logits_dump_path,
        };
        println!(
            "{}",
            serde_json::to_string(&report).map_err(|e| e.to_string())?
        );
        return Ok(());
    }

    // Generate mode
    let max_new_tokens: usize = get_arg("--max-tokens")
        .as_deref()
        .unwrap_or("32")
        .parse()
        .map_err(|e| format!("invalid --max-tokens: {e}"))?;
    let temperature: f32 = get_arg("--temperature")
        .as_deref()
        .unwrap_or("0.0")
        .parse()
        .map_err(|e| format!("invalid --temperature: {e}"))?;
    let top_k: usize = get_arg("--top-k")
        .as_deref()
        .unwrap_or("0")
        .parse()
        .map_err(|e| format!("invalid --top-k: {e}"))?;
    let top_p: f32 = get_arg("--top-p")
        .as_deref()
        .unwrap_or("1.0")
        .parse()
        .map_err(|e| format!("invalid --top-p: {e}"))?;
    let seed: u64 = get_arg("--seed")
        .as_deref()
        .unwrap_or("42")
        .parse()
        .map_err(|e| format!("invalid --seed: {e}"))?;

    let params = SamplingParams {
        temperature,
        top_k,
        top_p,
        seed,
        max_new_tokens,
        eos_token_ids: config.eos_token_ids(),
    };

    let (gen_res, device_name, weight_vram_bytes, kv_cache_bytes) = match backend.as_str() {
        "cpu" => {
            let engine = CpuQwen2Engine::from_weights(&weights).map_err(|e| e.to_string())?;
            let kv_bytes = engine
                .create_kv_cache(max_seq_len)
                .map_err(|e| e.to_string())?
                .memory_bytes();
            let res = generate_tokens(&engine, &token_ids, &params, max_seq_len)
                .map_err(|e| e.to_string())?;
            (res, "cpu-reference".to_string(), None, kv_bytes)
        }
        "cuda" => {
            #[cfg(feature = "cuda")]
            {
                let engine =
                    CudaQwen2Engine::from_weights(&weights, 0, dtype).map_err(|e| e.to_string())?;
                let kv_bytes = engine
                    .create_kv_cache(max_seq_len)
                    .map_err(|e| e.to_string())?
                    .memory_bytes();
                let res = generate_tokens(&engine, &token_ids, &params, max_seq_len)
                    .map_err(|e| e.to_string())?;
                (
                    res,
                    engine.device_name().to_string(),
                    Some(engine.weight_vram_bytes()),
                    kv_bytes,
                )
            }
            #[cfg(not(feature = "cuda"))]
            {
                return Err(
                    "qwen_eval was compiled without --features cuda; rebuild with --features cuda"
                        .to_string(),
                );
            }
        }
        other => return Err(format!("unknown --backend {other}")),
    };

    let decoded_text = tokenizer
        .decode(&gen_res.generated_tokens, true)
        .map_err(|e| e.to_string())?;
    let report = GenerateReport {
        backend,
        dtype: dtype.name().to_string(),
        device: device_name,
        prompt_tokens: gen_res.prompt_tokens,
        generated_tokens: gen_res.generated_tokens,
        decoded_text,
        stop_reason: format!("{:?}", gen_res.stop_reason),
        weight_vram_bytes,
        kv_cache_bytes,
        prefill_ms: gen_res.timings.prefill_ms,
        ttft_ms: gen_res.timings.ttft_ms,
        decode_ms: gen_res.timings.decode_ms,
        tpot_ms: gen_res.timings.tpot_ms,
        decode_tokens_per_sec: gen_res.timings.decode_tokens_per_sec,
    };
    println!(
        "{}",
        serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
    );
    Ok(())
}
