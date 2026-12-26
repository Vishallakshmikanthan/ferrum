//! Deterministic synthetic Qwen2 checkpoint generator for offline unit and CI tests.
//!
//! Creates a tiny valid local model directory (`config.json`, `generation_config.json`,
//! `tokenizer.json`, `model.safetensors`, `LICENSE`) without storing any large weights
//! in git.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use ferrum_core::{DType, FerrumError, Result};
use half::{bf16, f16};
use safetensors::Dtype as SafeDtype;
use safetensors::tensor::TensorView;

use crate::config::Qwen2Config;
use crate::weights::expected_qwen2_tensors;

/// Returns a tiny validated 2-layer Qwen2 configuration matching Qwen2.5 structural ratios
/// (`GQA = 4 / 2 = 2`, `head_dim = 4`, `rope_theta = 1_000_000.0`, tied embeddings).
pub fn tiny_test_qwen2_config() -> Qwen2Config {
    Qwen2Config::new_validated(
        32,          // vocab_size
        16,          // hidden_size
        24,          // intermediate_size
        2,           // num_hidden_layers
        4,           // num_attention_heads
        2,           // num_key_value_heads (GQA group size 2)
        64,          // max_position_embeddings
        1e-6,        // rms_norm_eps
        1_000_000.0, // rope_theta
        true,        // tie_word_embeddings
        vec![2, 1],  // EOS tokens (<|im_end|>=2, <|endoftext|>=1)
    )
    .expect("tiny synthetic Qwen2 config is valid")
}

/// Writes a complete deterministic synthetic Qwen2 checkpoint into `dir`.
pub fn write_synthetic_qwen2_checkpoint(
    dir: impl AsRef<Path>,
    config: &Qwen2Config,
    dtype: DType,
    seed: u64,
) -> Result<()> {
    config.validate()?;
    let dir = dir.as_ref();
    fs::create_dir_all(dir)
        .map_err(|err| FerrumError::io_with_path(dir.display().to_string(), err))?;

    // 1. config.json
    let cfg_json = serde_json::to_string_pretty(config).map_err(|err| FerrumError::Internal {
        message: format!("serialize synthetic config.json: {err}"),
    })?;
    let cfg_path = dir.join("config.json");
    fs::write(&cfg_path, cfg_json)
        .map_err(|err| FerrumError::io_with_path(cfg_path.display().to_string(), err))?;

    // 2. generation_config.json
    let gen_json = serde_json::json!({
        "eos_token_id": config.eos_token_ids(),
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20
    });
    let gen_path = dir.join("generation_config.json");
    fs::write(
        &gen_path,
        serde_json::to_string_pretty(&gen_json).expect("json"),
    )
    .map_err(|err| FerrumError::io_with_path(gen_path.display().to_string(), err))?;

    // 3. Minimal valid HuggingFace `tokenizer.json` (WordLevel with special tokens).
    let tokenizer_json = build_synthetic_tokenizer_json(config.vocab_size);
    let tok_path = dir.join("tokenizer.json");
    fs::write(&tok_path, tokenizer_json)
        .map_err(|err| FerrumError::io_with_path(tok_path.display().to_string(), err))?;

    // 4. Placeholder LICENSE file for inventory metadata test.
    let lic_path = dir.join("LICENSE");
    fs::write(
        &lic_path,
        "Synthetic test fixture — not real model weights.\n",
    )
    .map_err(|err| FerrumError::io_with_path(lic_path.display().to_string(), err))?;

    // 5. Deterministic `model.safetensors`.
    let specs = expected_qwen2_tensors(config);
    let mut raw_buffers: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::with_capacity(specs.len());
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);

    let safe_dtype = match dtype {
        DType::F32 => SafeDtype::F32,
        DType::F16 => SafeDtype::F16,
        DType::Bf16 => SafeDtype::BF16,
        other => {
            return Err(FerrumError::Unsupported {
                feature: format!("synthetic checkpoint dtype {other}"),
            });
        }
    };

    for spec in specs {
        let numel: usize = spec.shape.iter().product();
        let is_norm = spec.name.ends_with("layernorm.weight") || spec.name == "model.norm.weight";
        let mut bytes = Vec::with_capacity(numel * dtype.size_bytes());

        for _ in 0..numel {
            let u = next_splitmix64(&mut state);
            // Uniform in [-1, 1] scaled appropriately (norms centered around 1.0, weights small).
            let signed = ((u >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0;
            let val = if is_norm {
                1.0 + 0.1 * signed
            } else {
                0.25 * signed
            };
            match dtype {
                DType::F32 => bytes.extend_from_slice(&val.to_le_bytes()),
                DType::F16 => bytes.extend_from_slice(&f16::from_f32(val).to_bits().to_le_bytes()),
                DType::Bf16 => {
                    bytes.extend_from_slice(&bf16::from_f32(val).to_bits().to_le_bytes())
                }
                _ => unreachable!(),
            }
        }
        raw_buffers.push((spec.name, spec.shape, bytes));
    }

    let views: Vec<(&str, TensorView<'_>)> = raw_buffers
        .iter()
        .map(|(name, shape, bytes)| {
            let view = TensorView::new(safe_dtype, shape.clone(), bytes).map_err(|err| {
                FerrumError::Internal {
                    message: format!("build TensorView for {name}: {err}"),
                }
            })?;
            Ok((name.as_str(), view))
        })
        .collect::<Result<Vec<_>>>()?;

    let serialized = safetensors::serialize(views, None).map_err(|err| FerrumError::Internal {
        message: format!("serialize synthetic model.safetensors: {err}"),
    })?;
    let st_path = dir.join("model.safetensors");
    fs::write(&st_path, serialized)
        .map_err(|err| FerrumError::io_with_path(st_path.display().to_string(), err))?;

    Ok(())
}

fn next_splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn build_synthetic_tokenizer_json(vocab_size: usize) -> String {
    let mut vocab: BTreeMap<String, u32> = BTreeMap::new();
    let base_tokens = [
        "<unk>",
        "<|endoftext|>",
        "<|im_end|>",
        "<|im_start|>",
        "hello",
        "world",
        "ferrum",
        "rust",
        "cuda",
        "gpu",
        "system",
        "user",
        "assistant",
    ];
    for (idx, tok) in base_tokens.iter().enumerate() {
        if idx < vocab_size {
            vocab.insert((*tok).to_string(), idx as u32);
        }
    }
    for idx in base_tokens.len()..vocab_size {
        vocab.insert(format!("tok_{idx}"), idx as u32);
    }

    let doc = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [
            {"id": 1, "content": "<|endoftext|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 2, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 3, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        ],
        "normalizer": null,
        "pre_tokenizer": {"type": "WhitespaceSplit"},
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": vocab,
            "unk_token": "<unk>"
        }
    });
    serde_json::to_string_pretty(&doc).expect("synthetic tokenizer json")
}
