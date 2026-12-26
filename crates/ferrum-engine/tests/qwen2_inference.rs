//! Integration tests for `ferrum-engine`:
//! - Synthetic Qwen2 prefill vs step-by-step KV-cached decode equivalence
//! - CPU FP32 vs GPU (F32, Bf16, F16) layer-by-layer & logit parity
//! - Greedy & seeded top-k/top-p generation, EOS/MaxTokens stopping, and bounds errors
//! - Optional live verification on pinned local `models/qwen2.5-0.5b-instruct` if present

use std::fs;
use std::path::PathBuf;

use ferrum_core::{DType, FerrumError};
use ferrum_engine::{CpuQwen2Engine, SamplingParams, StopReason, generate_tokens};
use ferrum_model::fixture::{tiny_test_qwen2_config, write_synthetic_qwen2_checkpoint};
use ferrum_model::{
    ChatMessage, FerrumTokenizer, Qwen2Config, WeightLoadDType, load_qwen2_weights,
};

#[cfg(feature = "cuda")]
use ferrum_engine::CudaQwen2Engine;

fn temp_model_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "ferrum_engine_{tag}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos()
    ));
    fs::create_dir_all(&dir).expect("mkdir");
    dir
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

#[test]
fn cpu_prefill_matches_incremental_kv_cached_decode_and_handles_stopping() {
    let dir = temp_model_dir("cpu_kv");
    let cfg = tiny_test_qwen2_config();
    write_synthetic_qwen2_checkpoint(&dir, &cfg, DType::F32, 2026).expect("write fixture");

    let loaded_cfg = Qwen2Config::from_dir(&dir).expect("config");
    let weights = load_qwen2_weights(&dir, &loaded_cfg, WeightLoadDType::F32).expect("weights");
    let tok = FerrumTokenizer::from_dir(&dir).expect("tokenizer");
    assert_eq!(tok.vocab_size(), 32);

    let engine = CpuQwen2Engine::from_weights(&weights).expect("cpu engine");

    // Full-sequence single-shot prefill on 5 tokens.
    let tokens = [4u32, 5, 6, 7, 8];
    let mut full_cache = engine.create_kv_cache(16).expect("full cache");
    let full_logits = engine
        .forward_prefill(&tokens, &mut full_cache)
        .expect("full prefill");
    assert_eq!(full_cache.seq_len(), 5);

    // Split into prefill(3 tokens) + decode(1) + decode(1).
    let mut split_cache = engine.create_kv_cache(16).expect("split cache");
    let _ = engine
        .forward_prefill(&tokens[..3], &mut split_cache)
        .expect("prefill 3");
    let _ = engine
        .forward_decode(tokens[3], &mut split_cache)
        .expect("decode 4th");
    let split_logits = engine
        .forward_decode(tokens[4], &mut split_cache)
        .expect("decode 5th");
    assert_eq!(split_cache.seq_len(), 5);

    let diff = max_abs_diff(&full_logits, &split_logits);
    assert!(
        diff <= 1e-5,
        "prefill vs KV-cached decode mismatch: max_abs_diff={diff}"
    );

    // Generation with MaxTokens stop + seeded sampling reproducibility.
    let greedy = SamplingParams::greedy(4, vec![999]); // unreachable EOS -> MaxTokens
    let gen_greedy_1 = generate_tokens(&engine, &tokens[..3], &greedy, 16).expect("gen1");
    let gen_greedy_2 = generate_tokens(&engine, &tokens[..3], &greedy, 16).expect("gen2");
    assert_eq!(gen_greedy_1.generated_tokens, gen_greedy_2.generated_tokens);
    assert_eq!(gen_greedy_1.generated_tokens.len(), 4);
    assert_eq!(gen_greedy_1.stop_reason, StopReason::MaxTokens);

    // EOS stop: mark the very first greedy token as EOS and verify immediate termination.
    let first_tok = gen_greedy_1.generated_tokens[0];
    let eos_params = SamplingParams::greedy(8, vec![first_tok]);
    let gen_eos = generate_tokens(&engine, &tokens[..3], &eos_params, 16).expect("gen eos");
    assert_eq!(gen_eos.generated_tokens, vec![first_tok]);
    assert_eq!(gen_eos.stop_reason, StopReason::EosToken(first_tok));

    // Seeded stochastic sampling reproducibility.
    let stoch = SamplingParams {
        temperature: 0.8,
        top_k: 8,
        top_p: 0.9,
        seed: 777,
        max_new_tokens: 5,
        eos_token_ids: vec![],
    };
    let s1 = generate_tokens(&engine, &tokens[..2], &stoch, 16).expect("s1");
    let s2 = generate_tokens(&engine, &tokens[..2], &stoch, 16).expect("s2");
    assert_eq!(s1.generated_tokens, s2.generated_tokens);

    // Bounds checks: KV cache overflow & out-of-vocab token ID.
    let mut tiny_cache = engine.create_kv_cache(3).expect("tiny cache");
    assert!(matches!(
        engine.forward_prefill(&tokens, &mut tiny_cache),
        Err(FerrumError::OutOfBounds { .. })
    ));
    let mut ok_cache = engine.create_kv_cache(8).expect("ok cache");
    assert!(matches!(
        engine.forward_prefill(&[loaded_cfg.vocab_size as u32], &mut ok_cache),
        Err(FerrumError::OutOfBounds { .. })
    ));

    let _ = fs::remove_dir_all(&dir);
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_f32_bf16_and_f16_match_cpu_reference_and_kv_decode_equivalence() {
    let dir = temp_model_dir("cuda_parity");
    let cfg = tiny_test_qwen2_config();
    write_synthetic_qwen2_checkpoint(&dir, &cfg, DType::F32, 99).expect("write fixture");

    let loaded_cfg = Qwen2Config::from_dir(&dir).expect("config");
    let weights = load_qwen2_weights(&dir, &loaded_cfg, WeightLoadDType::F32).expect("weights");
    let cpu = CpuQwen2Engine::from_weights(&weights).expect("cpu engine");

    let prompt = [4u32, 5, 6, 7, 8, 9];
    let mut cpu_cache = cpu.create_kv_cache(16).expect("cpu cache");
    let cpu_trace = cpu
        .forward_with_trace(&prompt, &mut cpu_cache)
        .expect("cpu trace");

    for (dtype, layer_tol, logit_tol) in [
        (DType::F32, 1e-4_f32, 1e-4_f32),
        (DType::F16, 2e-2_f32, 2e-2_f32),
        (DType::Bf16, 6e-2_f32, 6e-2_f32),
    ] {
        let gpu = CudaQwen2Engine::from_weights(&weights, 0, dtype).expect("cuda engine");
        let mut gpu_cache = gpu.create_kv_cache(16).expect("gpu cache");
        let gpu_trace = gpu
            .forward_with_trace(&prompt, &mut gpu_cache)
            .expect("gpu trace");

        assert_eq!(gpu_trace.layer_outputs.len(), cpu_trace.layer_outputs.len());
        for (layer_idx, (c_h, g_h)) in cpu_trace
            .layer_outputs
            .iter()
            .zip(gpu_trace.layer_outputs.iter())
            .enumerate()
        {
            let diff = max_abs_diff(c_h, g_h);
            assert!(
                diff <= layer_tol,
                "GPU {dtype} layer {layer_idx} diff {diff} > tol {layer_tol}"
            );
        }

        let logit_diff = max_abs_diff(&cpu_trace.last_token_logits, &gpu_trace.last_token_logits);
        assert!(
            logit_diff <= logit_tol,
            "GPU {dtype} final logits diff {logit_diff} > tol {logit_tol}"
        );

        // Verify GPU prefill vs incremental KV-cached decode equivalence!
        let mut split_cache = gpu.create_kv_cache(16).expect("gpu split cache");
        let _ = gpu
            .forward_prefill(&prompt[..4], &mut split_cache)
            .expect("gpu prefill 4");
        let _ = gpu
            .forward_decode(prompt[4], &mut split_cache)
            .expect("gpu decode 5");
        let split_logits = gpu
            .forward_decode(prompt[5], &mut split_cache)
            .expect("gpu decode 6");

        let kv_diff = max_abs_diff(&gpu_trace.last_token_logits, &split_logits);
        let kv_tol = if dtype == DType::F32 { 1e-4 } else { 2e-2 };
        assert!(
            kv_diff <= kv_tol,
            "GPU {dtype} prefill vs KV-cached decode diff {kv_diff} > tol {kv_tol}"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn real_qwen2_5_schema_tokenizer_and_chat_template_when_local_model_present() {
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("models")
        .join("qwen2.5-0.5b-instruct");
    if !model_dir.join("model.safetensors").is_file() {
        eprintln!(
            "skipping live Qwen2.5-0.5B-Instruct test: {} not present (offline CI)",
            model_dir.display()
        );
        return;
    }

    let cfg = Qwen2Config::from_dir(&model_dir).expect("load real Qwen2.5 config");
    assert_eq!(cfg.num_hidden_layers, 24);
    assert_eq!(cfg.hidden_size, 896);
    assert_eq!(cfg.num_attention_heads, 14);
    assert_eq!(cfg.num_key_value_heads, 2);
    assert_eq!(cfg.head_dim(), 64);
    assert_eq!(cfg.vocab_size, 151_936);
    assert!(cfg.tie_word_embeddings);
    assert_eq!(cfg.eos_token_ids(), vec![151_645, 151_643]);

    let tok = FerrumTokenizer::from_dir(&model_dir).expect("load real Qwen2.5 tokenizer");
    assert_eq!(tok.token_to_id("<|im_start|>"), Some(151_644));
    assert_eq!(tok.token_to_id("<|im_end|>"), Some(151_645));
    assert_eq!(tok.token_to_id("<|endoftext|>"), Some(151_643));

    let chat_ids = tok
        .encode_chat(&[ChatMessage::user("What is 2 + 2?")], true)
        .expect("encode chat");
    assert_eq!(chat_ids.first().copied(), Some(151_644));
    assert!(chat_ids.contains(&151_645));

    let weights = load_qwen2_weights(&model_dir, &cfg, WeightLoadDType::Native)
        .expect("validate all 290 BF16 tensors");
    assert_eq!(weights.inventory.tensor_count, 290);
    assert_eq!(weights.inventory.total_parameters, 494_032_768);
    assert_eq!(weights.inventory.native_dtype, DType::Bf16);
    assert!(weights.inventory.license_file_present);
}
