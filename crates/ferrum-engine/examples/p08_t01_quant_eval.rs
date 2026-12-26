#![forbid(unsafe_code)]
//! Phase P08-T01 Weight-Only INT8 & Groupwise INT4 Quantization Evaluation:
//! - Quantizes pinned `Qwen/Qwen2.5-0.5B-Instruct` across:
//!   - `BF16` baseline
//!   - `W8` per-row symmetric INT8 (`quantize_lm_head = false` & `true`)
//!   - `W4` groupwise symmetric INT4 `G = 128` (`quantize_lm_head = false` & `true`)
//!   - `W4` groupwise symmetric INT4 `G = 64` (`quantize_lm_head = false` & `true`)
//! - Computes exact memory footprints, weight RMSE / max abs error / cosine similarity,
//!   teacher-forced perplexity on `tests/fixtures/p08_perplexity_sample.txt`,
//!   CPU reference matmul latency (`1x896x4864`), and CPU vs GPU dequantized parity.

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

#[cfg(feature = "cuda")]
use ferrum_core::DType;
use ferrum_engine::{
    PerplexityMetrics, QuantizedCpuQwen2Engine, QuantizedMemoryReport, QuantizedWeightConfig,
    evaluate_perplexity_from_logits,
};
use ferrum_model::{FerrumTokenizer, Qwen2Config, WeightLoadDType, load_qwen2_weights};
#[cfg(feature = "cuda")]
use ferrum_tensor::compute_quant_error_stats;
use ferrum_tensor::{QuantScheme, QuantizedInt4Matrix, QuantizedInt8Matrix};
use serde::Serialize;

#[cfg(feature = "cuda")]
use ferrum_engine::CudaQwen2Engine;

#[derive(Debug, Serialize)]
struct CpuMatmulBenchRow {
    label: String,
    shape: String,
    iters: usize,
    p50_ms: f64,
    storage_bytes: usize,
    compression_vs_bf16: f64,
    weight_rmse: f64,
    weight_cosine: f64,
}

#[derive(Debug, Serialize)]
struct QuantVariantEval {
    label: String,
    quantize_lm_head: bool,
    eval_backend: String,
    memory: Option<QuantizedMemoryReport>,
    perplexity: PerplexityMetrics,
    perplexity_delta_vs_bf16: f64,
    eval_ms: f64,
    cpu_direct_vs_gpu_deq_max_diff_first_token: Option<f32>,
}

#[derive(Debug, Serialize)]
struct P08T01Report {
    phase: String,
    model_dir: String,
    fixture_path: String,
    fixture_tokens: usize,
    cpu_matmul_bench: Vec<CpuMatmulBenchRow>,
    variants: Vec<QuantVariantEval>,
}

fn median_f64(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

fn bench_cpu_linear(
    layer0_gate: &[f32],
    rows: usize,
    cols: usize,
    iters: usize,
) -> Vec<CpuMatmulBenchRow> {
    let x: Vec<f32> = (0..cols)
        .map(|i| ((i as f32) * 0.031).sin() * 0.5)
        .collect();
    let bf16_bytes = rows * cols * 2;
    let mut out = vec![0.0_f32; rows];

    // 1. FP32 baseline
    let mut fp32_times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        for r in 0..rows {
            let w_row = &layer0_gate[r * cols..(r + 1) * cols];
            let mut acc = 0.0_f32;
            for i in 0..cols {
                acc += x[i] * w_row[i];
            }
            out[r] = acc;
        }
        std::hint::black_box(&out);
        fp32_times.push(t0.elapsed().as_secs_f64() * 1_000.0);
    }

    let q8 = QuantizedInt8Matrix::quantize_f32(layer0_gate, rows, cols).expect("q8");
    let s8 = q8.error_stats_against(layer0_gate).expect("s8");
    let mut q8_times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        q8.linear_nt_into(&x, None, &mut out, 1).expect("q8 lin");
        std::hint::black_box(&out);
        q8_times.push(t0.elapsed().as_secs_f64() * 1_000.0);
    }

    let q4_128 = QuantizedInt4Matrix::quantize_f32(layer0_gate, rows, cols, 128).expect("q4_128");
    let s4_128 = q4_128.error_stats_against(layer0_gate).expect("s4_128");
    let mut q4_128_times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        q4_128
            .linear_nt_into(&x, None, &mut out, 1)
            .expect("q4_128 lin");
        std::hint::black_box(&out);
        q4_128_times.push(t0.elapsed().as_secs_f64() * 1_000.0);
    }

    let q4_64 = QuantizedInt4Matrix::quantize_f32(layer0_gate, rows, cols, 64).expect("q4_64");
    let s4_64 = q4_64.error_stats_against(layer0_gate).expect("s4_64");
    let mut q4_64_times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        q4_64
            .linear_nt_into(&x, None, &mut out, 1)
            .expect("q4_64 lin");
        std::hint::black_box(&out);
        q4_64_times.push(t0.elapsed().as_secs_f64() * 1_000.0);
    }

    let shape = format!("1x{cols}x{rows}");
    vec![
        CpuMatmulBenchRow {
            label: "cpu_fp32_linear".to_string(),
            shape: shape.clone(),
            iters,
            p50_ms: median_f64(fp32_times),
            storage_bytes: rows * cols * 4,
            compression_vs_bf16: 0.5,
            weight_rmse: 0.0,
            weight_cosine: 1.0,
        },
        CpuMatmulBenchRow {
            label: "cpu_w8_per_row_linear".to_string(),
            shape: shape.clone(),
            iters,
            p50_ms: median_f64(q8_times),
            storage_bytes: q8.storage_bytes_fp16_scales(),
            compression_vs_bf16: (bf16_bytes as f64) / (q8.storage_bytes_fp16_scales() as f64),
            weight_rmse: s8.rmse,
            weight_cosine: s8.cosine_similarity,
        },
        CpuMatmulBenchRow {
            label: "cpu_w4_g128_linear".to_string(),
            shape: shape.clone(),
            iters,
            p50_ms: median_f64(q4_128_times),
            storage_bytes: q4_128.storage_bytes_fp16_scales(),
            compression_vs_bf16: (bf16_bytes as f64) / (q4_128.storage_bytes_fp16_scales() as f64),
            weight_rmse: s4_128.rmse,
            weight_cosine: s4_128.cosine_similarity,
        },
        CpuMatmulBenchRow {
            label: "cpu_w4_g64_linear".to_string(),
            shape,
            iters,
            p50_ms: median_f64(q4_64_times),
            storage_bytes: q4_64.storage_bytes_fp16_scales(),
            compression_vs_bf16: (bf16_bytes as f64) / (q4_64.storage_bytes_fp16_scales() as f64),
            weight_rmse: s4_64.rmse,
            weight_cosine: s4_64.cosine_similarity,
        },
    ]
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    let mut model_dir = PathBuf::from("models/qwen2.5-0.5b-instruct");
    let mut fixture_path = PathBuf::from("tests/fixtures/p08_perplexity_sample.txt");
    let mut output_path: Option<PathBuf> = None;
    let mut idx = 1;
    while idx < args.len() {
        match args[idx].as_str() {
            "--model" if idx + 1 < args.len() => {
                model_dir = PathBuf::from(&args[idx + 1]);
                idx += 2;
            }
            "--fixture" if idx + 1 < args.len() => {
                fixture_path = PathBuf::from(&args[idx + 1]);
                idx += 2;
            }
            "--output" if idx + 1 < args.len() => {
                output_path = Some(PathBuf::from(&args[idx + 1]));
                idx += 2;
            }
            _ => idx += 1,
        }
    }

    if !model_dir.is_dir() {
        eprintln!("Model directory not found: {}", model_dir.display());
        return ExitCode::FAILURE;
    }

    let text = match fs::read_to_string(&fixture_path) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("Failed to read fixture {}: {e}", fixture_path.display());
            return ExitCode::FAILURE;
        }
    };

    let tokenizer = FerrumTokenizer::from_dir(&model_dir).expect("load tokenizer");
    let tokens = tokenizer.encode(&text, false).expect("tokenize fixture");
    let config = Qwen2Config::from_dir(&model_dir).expect("load config");
    let weights_native =
        load_qwen2_weights(&model_dir, &config, WeightLoadDType::Native).expect("weights");
    let vocab_size = weights_native.config.vocab_size;

    // 1. CPU reference quantized matmul benchmark on real Layer 0 gate_proj [4864, 896].
    let l0_gate = weights_native.layers[0]
        .gate_proj_weight
        .to_vec_f32()
        .expect("l0 gate");
    let cpu_matmul_bench = bench_cpu_linear(
        &l0_gate,
        weights_native.config.intermediate_size,
        weights_native.config.hidden_size,
        15,
    );

    let mut variants = Vec::new();

    #[cfg(feature = "cuda")]
    let bf16_ppl = {
        let eng = CudaQwen2Engine::from_weights(&weights_native, 0, DType::Bf16).expect("cuda");
        let mut cache = eng.create_kv_cache(tokens.len() + 16).expect("kv");
        let t0 = Instant::now();
        let all_logits = eng.forward_all_logits(&tokens, &mut cache).expect("bf16");
        let eval_ms = t0.elapsed().as_secs_f64() * 1_000.0;
        let ppl = evaluate_perplexity_from_logits(&tokens, &all_logits, vocab_size).expect("ppl");
        let base_ppl = ppl.perplexity;
        variants.push(QuantVariantEval {
            label: "bf16_baseline".to_string(),
            quantize_lm_head: false,
            eval_backend: "cuda_bf16".to_string(),
            memory: None,
            perplexity: ppl,
            perplexity_delta_vs_bf16: 0.0,
            eval_ms,
            cpu_direct_vs_gpu_deq_max_diff_first_token: None,
        });
        base_ppl
    };

    #[cfg(not(feature = "cuda"))]
    let bf16_ppl = {
        let eng = ferrum_engine::CpuQwen2Engine::from_weights(&weights_native).expect("cpu");
        let mut cache = eng.create_kv_cache(tokens.len() + 16).expect("kv");
        let t0 = Instant::now();
        let all_logits = eng.forward_all_logits(&tokens, &mut cache).expect("fp32");
        let eval_ms = t0.elapsed().as_secs_f64() * 1_000.0;
        let ppl = evaluate_perplexity_from_logits(&tokens, &all_logits, vocab_size).expect("ppl");
        let base_ppl = ppl.perplexity;
        variants.push(QuantVariantEval {
            label: "fp32_cpu_baseline".to_string(),
            quantize_lm_head: false,
            eval_backend: "cpu_fp32".to_string(),
            memory: None,
            perplexity: ppl,
            perplexity_delta_vs_bf16: 0.0,
            eval_ms,
            cpu_direct_vs_gpu_deq_max_diff_first_token: None,
        });
        base_ppl
    };

    let configs = [
        ("w8_per_row_lm_fp16", QuantScheme::Int8PerRow, false),
        ("w8_per_row_lm_int8", QuantScheme::Int8PerRow, true),
        (
            "w4_g128_lm_fp16",
            QuantScheme::Int4Groupwise { group_size: 128 },
            false,
        ),
        (
            "w4_g128_lm_int4",
            QuantScheme::Int4Groupwise { group_size: 128 },
            true,
        ),
        (
            "w4_g64_lm_fp16",
            QuantScheme::Int4Groupwise { group_size: 64 },
            false,
        ),
        (
            "w4_g64_lm_int4",
            QuantScheme::Int4Groupwise { group_size: 64 },
            true,
        ),
    ];

    for (label, scheme, quantize_lm_head) in configs {
        let qcfg = QuantizedWeightConfig {
            scheme,
            quantize_lm_head,
        };
        let qeng = QuantizedCpuQwen2Engine::from_weights(&weights_native, qcfg).expect("quantize");
        let report = qeng.memory_report().clone();

        #[cfg(feature = "cuda")]
        let (eval_backend, ppl, eval_ms, parity_diff) = {
            // Evaluate exact dequantized FP32 weights on GPU for fast, exact perplexity,
            // and cross-check the first token directly against `QuantizedCpuQwen2Engine`!
            let deq_w = qeng.to_dequantized_weights(&weights_native).expect("deq");
            let gpu_eng = CudaQwen2Engine::from_weights(&deq_w, 0, DType::F32).expect("gpu f32");
            let mut cache = gpu_eng.create_kv_cache(tokens.len() + 16).expect("kv");
            let t0 = Instant::now();
            let all_logits = gpu_eng
                .forward_all_logits(&tokens, &mut cache)
                .expect("gpu all");
            let ms = t0.elapsed().as_secs_f64() * 1_000.0;
            let ppl =
                evaluate_perplexity_from_logits(&tokens, &all_logits, vocab_size).expect("ppl");

            // Cross-check 1-token CPU quantized reference vs GPU dequantized F32!
            let mut cpu_c = qeng.create_kv_cache(4).expect("cpu kv");
            let cpu_tok0 = qeng
                .forward_prefill(&tokens[..1], &mut cpu_c)
                .expect("cpu0");
            let diff = compute_quant_error_stats(&all_logits[..vocab_size], &cpu_tok0)
                .expect("diff")
                .max_abs_err;

            (
                "cuda_f32_dequant_verified_vs_cpu".to_string(),
                ppl,
                ms,
                Some(diff),
            )
        };

        #[cfg(not(feature = "cuda"))]
        let (eval_backend, ppl, eval_ms, parity_diff) = {
            let mut cache = qeng.create_kv_cache(tokens.len() + 16).expect("kv");
            let t0 = Instant::now();
            let all_logits = qeng.forward_all_logits(&tokens, &mut cache).expect("cpu");
            let ms = t0.elapsed().as_secs_f64() * 1_000.0;
            let ppl =
                evaluate_perplexity_from_logits(&tokens, &all_logits, vocab_size).expect("ppl");
            ("cpu_quantized_reference".to_string(), ppl, ms, None)
        };

        let delta = ppl.perplexity - bf16_ppl;
        variants.push(QuantVariantEval {
            label: label.to_string(),
            quantize_lm_head,
            eval_backend,
            memory: Some(report),
            perplexity: ppl,
            perplexity_delta_vs_bf16: delta,
            eval_ms,
            cpu_direct_vs_gpu_deq_max_diff_first_token: parity_diff,
        });
    }

    let report = P08T01Report {
        phase: "P08-T01".to_string(),
        model_dir: model_dir.display().to_string(),
        fixture_path: fixture_path.display().to_string(),
        fixture_tokens: tokens.len(),
        cpu_matmul_bench,
        variants,
    };

    let json = serde_json::to_string_pretty(&report).expect("serialize");
    if let Some(path) = output_path {
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        fs::write(&path, &json).expect("write json");
    }
    println!("{json}");
    ExitCode::SUCCESS
}
