#![forbid(unsafe_code)]
#![cfg_attr(not(feature = "cuda"), allow(dead_code, unused_imports))]
//! Phases P08-T03 & P08-T04 Real-Model Speculative Decoding & Adaptive Draft Benchmark:
//! Compares the **exact same target model (`Qwen/Qwen2.5-0.5B-Instruct` BF16)** and identical
//! sampling settings across:
//!   1. Baseline BF16 Target (P07 CUDA Graph `B = 1`)
//!   2. Speculative Greedy with `W4A16 (G=128, lm_w4)` draft (`Fixed K = 2, 4, 6` & `Adaptive K`)
//!   3. Speculative Greedy with `W8A16 (lm_w8)` draft (`Fixed K = 4` & `Adaptive K`)
//!   4. Speculative Stochastic Rejection Sampling (`T = 0.8, top_k = 40, top_p = 0.9, seed = 42`)
//!
//! Both target (`942 MiB`) and quantized draft (`503–733 MiB`) fit easily in `7.93 GiB` VRAM.
//! Verifies greedy token parity, exact KV rollback with `0` leaks, acceptance rates, and
//! honest end-to-end throughput!

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use ferrum_engine::SpeculativeStats;
use serde::Serialize;

#[cfg(feature = "cuda")]
use std::time::Instant;

#[cfg(feature = "cuda")]
use ferrum_core::DType;
#[cfg(feature = "cuda")]
use ferrum_engine::{
    AdaptiveDraftConfig, CudaQwen2Engine, DraftLengthPolicy, PagedBatchEntry, PagedCudaSpecBackend,
    QuantizedCudaQwen2Engine, QuantizedPagedCudaSpecBackend, QuantizedWeightConfig,
    SpeculativeConfig, SpeculativeMode, generate_speculative,
};
#[cfg(feature = "cuda")]
use ferrum_kv::{BlockAllocator, BlockTable};
#[cfg(feature = "cuda")]
use ferrum_model::{
    ChatMessage, FerrumTokenizer, Qwen2Config, WeightLoadDType, load_qwen2_weights,
};
#[cfg(feature = "cuda")]
use ferrum_tensor::QuantScheme;

#[derive(Debug, Serialize)]
struct BaselineRun {
    prompt_label: String,
    prompt_tokens: usize,
    generated_tokens: usize,
    decode_wall_ms: f64,
    decode_tok_per_sec: f64,
    zero_kv_leaks: bool,
}

#[derive(Debug, Serialize)]
struct SpeculativeBenchRow {
    prompt_label: String,
    draft_label: String,
    mode_label: String,
    policy_label: String,
    target_vram_mib: f64,
    draft_vram_mib: f64,
    combined_vram_mib: f64,
    generated_tokens: usize,
    exact_greedy_match_vs_baseline: Option<bool>,
    matching_prefix_tokens: Option<usize>,
    speedup_vs_baseline_x: f64,
    zero_kv_leaks: bool,
    stats: SpeculativeStats,
}

#[derive(Debug, Serialize)]
struct P08SpecReport {
    phase: String,
    backend_status: String,
    device_name: Option<String>,
    model_dir: String,
    baselines: Vec<BaselineRun>,
    speculative_runs: Vec<SpeculativeBenchRow>,
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    let mut model_dir = PathBuf::from("models/qwen2.5-0.5b-instruct");
    let mut output_path: Option<PathBuf> = None;
    let mut max_tokens = 64usize;
    let mut idx = 1;
    while idx < args.len() {
        match args[idx].as_str() {
            "--model" if idx + 1 < args.len() => {
                model_dir = PathBuf::from(&args[idx + 1]);
                idx += 2;
            }
            "--output" if idx + 1 < args.len() => {
                output_path = Some(PathBuf::from(&args[idx + 1]));
                idx += 2;
            }
            "--max-tokens" if idx + 1 < args.len() => {
                max_tokens = args[idx + 1].parse().unwrap_or(64);
                idx += 2;
            }
            _ => idx += 1,
        }
    }

    #[cfg(not(feature = "cuda"))]
    {
        let _ = (model_dir, output_path, max_tokens);
        eprintln!("p08_t03_t04_speculative_bench requires --features cuda");
        ExitCode::FAILURE
    }

    #[cfg(feature = "cuda")]
    {
        let report = run_gpu(&model_dir, max_tokens);
        let json = serde_json::to_string_pretty(&report).expect("json");
        if let Some(path) = output_path {
            if let Some(parent) = path.parent() {
                let _ = fs::create_dir_all(parent);
            }
            fs::write(&path, &json).expect("write json");
        }
        println!("{json}");
        ExitCode::SUCCESS
    }
}

#[cfg(feature = "cuda")]
fn run_baseline_bf16_paged(
    target: &CudaQwen2Engine,
    prompt_tokens: &[u32],
    max_new_tokens: usize,
    eos_ids: &[u32],
) -> (Vec<u32>, f64, bool) {
    let block_size = 16usize;
    let num_blocks = 128usize;
    let mut alloc = BlockAllocator::new(num_blocks, block_size).expect("alloc");
    let mut pool = target
        .create_paged_kv_pool(num_blocks, block_size)
        .expect("pool");
    let mut bt = BlockTable::new(block_size).expect("bt");

    alloc
        .append_tokens_plan(&mut bt, prompt_tokens.len())
        .expect("pre");
    let mut out = target
        .forward_paged_batch(
            &[PagedBatchEntry {
                token_ids: prompt_tokens,
                start_pos: 0,
                block_table: &bt,
                compute_logits: true,
            }],
            &mut pool,
        )
        .expect("pre fwd");
    let logits0 = out.pop().flatten().expect("l0");
    let mut tok = argmax(&logits0);
    let mut generated = vec![tok];

    // Warmup bucket 1 graph cleanly before timing? Actually run 1 warmup pass on a separate table first!
    let t_dec = Instant::now();
    let mut pos = prompt_tokens.len();
    while generated.len() < max_new_tokens && !eos_ids.contains(&tok) {
        alloc.append_tokens_plan(&mut bt, 1).expect("dec");
        let mut r = target
            .forward_paged_batch(
                &[PagedBatchEntry {
                    token_ids: &[tok],
                    start_pos: pos,
                    block_table: &bt,
                    compute_logits: true,
                }],
                &mut pool,
            )
            .expect("dec fwd");
        let l = r.pop().flatten().expect("l");
        tok = argmax(&l);
        generated.push(tok);
        pos += 1;
    }
    let decode_ms = t_dec.elapsed().as_secs_f64() * 1_000.0;

    let fence = target.record_kv_fence(&pool).expect("fence");
    alloc.free_table(&mut bt, Some(fence)).expect("free");
    target.cuda_stream().synchronize().expect("sync");
    let _ = alloc.poll_reclaim().expect("poll");
    let zero_leaks =
        alloc.stats().allocated_blocks == 0 && alloc.stats().pending_reclaim_blocks == 0;
    (generated, decode_ms, zero_leaks)
}

#[cfg(feature = "cuda")]
fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|(i_a, a), (i_b, b)| a.total_cmp(b).then_with(|| i_b.cmp(i_a)))
        .map_or(0, |(i, _)| i as u32)
}

#[cfg(feature = "cuda")]
fn run_gpu(model_dir: &std::path::Path, max_tokens: usize) -> P08SpecReport {
    let config = Qwen2Config::from_dir(model_dir).expect("cfg");
    let tokenizer = FerrumTokenizer::from_dir(model_dir).expect("tok");
    let weights = load_qwen2_weights(model_dir, &config, WeightLoadDType::Native).expect("weights");
    let eos_ids = config.eos_token_ids();

    // Target: full-precision BF16 Qwen2.5-0.5B-Instruct (942 MiB VRAM).
    let target = CudaQwen2Engine::from_weights(&weights, 0, DType::Bf16).expect("target bf16");
    let target_mib = (target.weight_vram_bytes() as f64) / (1024.0 * 1024.0);

    // Draft A: Fast W4A16 (G=128, lm_w4) Qwen2.5-0.5B (503 MiB VRAM, 423 tok/s B=1).
    let draft_w4 = QuantizedCudaQwen2Engine::from_weights(
        &weights,
        0,
        DType::Bf16,
        QuantizedWeightConfig {
            scheme: QuantScheme::Int4Groupwise { group_size: 128 },
            quantize_lm_head: true,
        },
    )
    .expect("draft w4");
    let w4_mib = (draft_w4.weight_vram_bytes() as f64) / (1024.0 * 1024.0);

    // Draft B: Ultra-high-acceptance W8A16 (lm_w8) Qwen2.5-0.5B (733 MiB VRAM, 344 tok/s B=1).
    let draft_w8 = QuantizedCudaQwen2Engine::from_weights(
        &weights,
        0,
        DType::Bf16,
        QuantizedWeightConfig {
            scheme: QuantScheme::Int8PerRow,
            quantize_lm_head: true,
        },
    )
    .expect("draft w8");
    let w8_mib = (draft_w8.weight_vram_bytes() as f64) / (1024.0 * 1024.0);

    // Two distinct prompt regimes: structured/code vs explanatory technical prose.
    let prompts: Vec<(&str, Vec<u32>)> = vec![
        (
            "code_rust_binary_search",
            tokenizer
                .encode_chat(
                    &[
                        ChatMessage::system("You are a concise Rust systems programmer."),
                        ChatMessage::user(
                            "Write a clean generic Rust function `binary_search<T: Ord>(slice: &[T], target: &T) -> Option<usize>` with brief comments.",
                        ),
                    ],
                    true,
                )
                .expect("enc1"),
        ),
        (
            "technical_gpu_explanation",
            tokenizer
                .encode_chat(
                    &[
                        ChatMessage::system("You are a concise GPU systems engineer."),
                        ChatMessage::user(
                            "Explain in three numbered bullet points why LLM decode is memory-bandwidth bound on a GPU.",
                        ),
                    ],
                    true,
                )
                .expect("enc2"),
        ),
    ];

    // Warm up CUDA Graph bucket 1 on all three engines so cold capture doesn't distort steady timings!
    {
        let _ = run_baseline_bf16_paged(&target, &prompts[0].1, 4, &eos_ids);
        for d_eng in [&draft_w4, &draft_w8] {
            let mut ta = BlockAllocator::new(64, 16).expect("ta");
            let mut da = BlockAllocator::new(64, 16).expect("da");
            let mut tp = target.create_paged_kv_pool(64, 16).expect("tp");
            let mut dp = d_eng.create_paged_kv_pool(64, 16).expect("dp");
            let mut tbe = PagedCudaSpecBackend::new(&target, &mut ta, &mut tp).expect("tbe");
            let mut dbe = QuantizedPagedCudaSpecBackend::new(d_eng, &mut da, &mut dp).expect("dbe");
            let _ = generate_speculative(
                &mut dbe,
                &mut tbe,
                &prompts[0].1,
                &SpeculativeConfig {
                    mode: SpeculativeMode::Greedy,
                    draft_policy: DraftLengthPolicy::Fixed(2),
                    max_new_tokens: 6,
                    seed: 0,
                    eos_token_ids: eos_ids.clone(),
                },
            )
            .expect("warmup");
            let _ = tbe.release_all();
            let _ = dbe.release_all();
        }
    }

    let mut baselines = Vec::new();
    let mut spec_rows = Vec::new();

    for (prompt_label, prompt_tokens) in &prompts {
        // 1. Baseline BF16 target greedy run (same target model & prompt).
        let (base_toks, base_ms, base_zero_leaks) =
            run_baseline_bf16_paged(&target, prompt_tokens, max_tokens, &eos_ids);
        let base_tps = (base_toks.len().saturating_sub(1) as f64) / (base_ms / 1_000.0).max(1e-9);
        baselines.push(BaselineRun {
            prompt_label: (*prompt_label).to_string(),
            prompt_tokens: prompt_tokens.len(),
            generated_tokens: base_toks.len(),
            decode_wall_ms: base_ms,
            decode_tok_per_sec: base_tps,
            zero_kv_leaks: base_zero_leaks,
        });

        // 2. Speculative suite comparing Fixed K=2,4,6 & Adaptive K on both W4A16 and W8A16 drafts!
        let runs: Vec<(
            &str,
            &QuantizedCudaQwen2Engine,
            f64,
            &str,
            SpeculativeMode,
            &str,
            DraftLengthPolicy,
        )> = vec![
            (
                "w4a16_g128_lm_w4",
                &draft_w4,
                w4_mib,
                "greedy",
                SpeculativeMode::Greedy,
                "fixed_k2",
                DraftLengthPolicy::Fixed(2),
            ),
            (
                "w4a16_g128_lm_w4",
                &draft_w4,
                w4_mib,
                "greedy",
                SpeculativeMode::Greedy,
                "fixed_k4",
                DraftLengthPolicy::Fixed(4),
            ),
            (
                "w4a16_g128_lm_w4",
                &draft_w4,
                w4_mib,
                "greedy",
                SpeculativeMode::Greedy,
                "fixed_k6",
                DraftLengthPolicy::Fixed(6),
            ),
            (
                "w4a16_g128_lm_w4",
                &draft_w4,
                w4_mib,
                "greedy",
                SpeculativeMode::Greedy,
                "adaptive_k1_6",
                DraftLengthPolicy::Adaptive(AdaptiveDraftConfig::default()),
            ),
            (
                "w8a16_lm_w8",
                &draft_w8,
                w8_mib,
                "greedy",
                SpeculativeMode::Greedy,
                "fixed_k4",
                DraftLengthPolicy::Fixed(4),
            ),
            (
                "w8a16_lm_w8",
                &draft_w8,
                w8_mib,
                "greedy",
                SpeculativeMode::Greedy,
                "adaptive_k1_6",
                DraftLengthPolicy::Adaptive(AdaptiveDraftConfig::default()),
            ),
            (
                "w8a16_lm_w8",
                &draft_w8,
                w8_mib,
                "stochastic_rejection_t0.8_k40_p0.9",
                SpeculativeMode::StochasticRejection {
                    temperature: 0.8,
                    top_k: 40,
                    top_p: 0.9,
                },
                "adaptive_k1_6",
                DraftLengthPolicy::Adaptive(AdaptiveDraftConfig::default()),
            ),
        ];

        for (draft_label, draft_eng, draft_mib, mode_label, mode, policy_label, draft_policy) in
            runs
        {
            let mut ta = BlockAllocator::new(128, 16).expect("ta");
            let mut da = BlockAllocator::new(128, 16).expect("da");
            let mut tp = target.create_paged_kv_pool(128, 16).expect("tp");
            let mut dp = draft_eng.create_paged_kv_pool(128, 16).expect("dp");

            let res = {
                let mut tbe = PagedCudaSpecBackend::new(&target, &mut ta, &mut tp).expect("tbe");
                let mut dbe =
                    QuantizedPagedCudaSpecBackend::new(draft_eng, &mut da, &mut dp).expect("dbe");
                let r = generate_speculative(
                    &mut dbe,
                    &mut tbe,
                    prompt_tokens,
                    &SpeculativeConfig {
                        mode,
                        draft_policy,
                        max_new_tokens: max_tokens,
                        seed: 42,
                        eos_token_ids: eos_ids.clone(),
                    },
                )
                .expect("spec run");
                tbe.release_all().expect("rel t");
                dbe.release_all().expect("rel d");
                r
            };

            let zero_leaks = ta.stats().allocated_blocks == 0
                && ta.stats().pending_reclaim_blocks == 0
                && da.stats().allocated_blocks == 0
                && da.stats().pending_reclaim_blocks == 0;

            let (exact_match, prefix_match) = if matches!(mode, SpeculativeMode::Greedy) {
                let mut pref = 0usize;
                for (a, b) in res.generated_tokens.iter().zip(base_toks.iter()) {
                    if a == b {
                        pref += 1;
                    } else {
                        break;
                    }
                }
                (Some(res.generated_tokens == base_toks), Some(pref))
            } else {
                (None, None)
            };

            let speedup = res.stats.decode_tok_per_sec / base_tps.max(1e-9);
            spec_rows.push(SpeculativeBenchRow {
                prompt_label: (*prompt_label).to_string(),
                draft_label: draft_label.to_string(),
                mode_label: mode_label.to_string(),
                policy_label: policy_label.to_string(),
                target_vram_mib: target_mib,
                draft_vram_mib: draft_mib,
                combined_vram_mib: target_mib + draft_mib,
                generated_tokens: res.generated_tokens.len(),
                exact_greedy_match_vs_baseline: exact_match,
                matching_prefix_tokens: prefix_match,
                speedup_vs_baseline_x: speedup,
                zero_kv_leaks: zero_leaks,
                stats: res.stats,
            });
        }
    }

    P08SpecReport {
        phase: "P08-T03-T04".to_string(),
        backend_status: "CUDA_VERIFIED".to_string(),
        device_name: Some(target.device_name().to_string()),
        model_dir: model_dir.display().to_string(),
        baselines,
        speculative_runs: spec_rows,
    }
}
