//! Safe, schema-validated Safetensors weight loader for `Qwen2ForCausalLM`.
//!
//! Validates every expected tensor name, exact shape, and supported floating-point
//! dtype (`F32`, `F16`, `Bf16`) before returning a [`Qwen2Weights`] bundle. Rejects
//! missing tensors, unexpected extra tensors, path-traversal shard entries, and
//! unsupported dtypes without executing any model code.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path, PathBuf};

use ferrum_core::{DType, FerrumError, Result, Shape};
use ferrum_tensor::Tensor;
use half::{bf16, f16};
use safetensors::{Dtype as SafeDtype, SafeTensors};
use serde::Deserialize;

use crate::config::Qwen2Config;

/// Target CPU representation when materializing weights from Safetensors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightLoadDType {
    /// Preserve the checkpoint's native floating-point dtype (`Bf16`, `F16`, or `F32`).
    Native,
    /// Convert all floating-point weights to `F32` (used by the CPU FP32 reference path).
    F32,
}

/// One required tensor entry in the validated Qwen2 checkpoint schema.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpectedTensorSpec {
    /// Exact Safetensors tensor key (for example, `"model.layers.0.self_attn.q_proj.weight"`).
    pub name: String,
    /// Exact required dimensions.
    pub shape: Vec<usize>,
}

/// Auditable provenance and storage summary recorded at checkpoint load time.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelInventory {
    /// Local directory from which the checkpoint was loaded.
    pub model_dir: PathBuf,
    /// Total number of validated tensors loaded from Safetensors.
    pub tensor_count: usize,
    /// Sum of `numel()` across all loaded Safetensors tensors.
    pub total_parameters: u64,
    /// Safetensors file names read from `model_dir`.
    pub safetensors_files: Vec<String>,
    /// Total size on disk across all read Safetensors files in bytes.
    pub safetensors_total_bytes: u64,
    /// Native floating-point dtype stored inside the Safetensors checkpoint.
    pub native_dtype: DType,
    /// Materialized dtype held in [`Qwen2Weights`].
    pub loaded_dtype: DType,
    /// Whether a `LICENSE` file was found alongside the model weights.
    pub license_file_present: bool,
}

/// Validated weight tensors for one `Qwen2DecoderLayer`.
#[derive(Debug, Clone)]
pub struct Qwen2LayerWeights {
    /// Pre-attention RMSNorm scale (`[hidden_size]`).
    pub input_layernorm: Tensor,
    /// Query projection matrix (`[q_dim, hidden_size]`).
    pub q_proj_weight: Tensor,
    /// Query projection bias (`[q_dim]`, Qwen2-specific).
    pub q_proj_bias: Tensor,
    /// Key projection matrix (`[kv_dim, hidden_size]`).
    pub k_proj_weight: Tensor,
    /// Key projection bias (`[kv_dim]`, Qwen2-specific).
    pub k_proj_bias: Tensor,
    /// Value projection matrix (`[kv_dim, hidden_size]`).
    pub v_proj_weight: Tensor,
    /// Value projection bias (`[kv_dim]`, Qwen2-specific).
    pub v_proj_bias: Tensor,
    /// Attention output projection matrix (`[hidden_size, q_dim]`, no bias in Qwen2).
    pub o_proj_weight: Tensor,
    /// Pre-MLP RMSNorm scale (`[hidden_size]`).
    pub post_attention_layernorm: Tensor,
    /// SwiGLU gate projection matrix (`[intermediate_size, hidden_size]`).
    pub gate_proj_weight: Tensor,
    /// SwiGLU up projection matrix (`[intermediate_size, hidden_size]`).
    pub up_proj_weight: Tensor,
    /// SwiGLU down projection matrix (`[hidden_size, intermediate_size]`).
    pub down_proj_weight: Tensor,
}

/// Complete validated set of CPU weights for a `Qwen2ForCausalLM` checkpoint.
#[derive(Debug, Clone)]
pub struct Qwen2Weights {
    /// Validated model hyperparameters.
    pub config: Qwen2Config,
    /// Load-time inventory metadata (tensor counts, parameter total, file bytes, license flag).
    pub inventory: ModelInventory,
    /// Token embedding matrix (`[vocab_size, hidden_size]`).
    pub embed_tokens: Tensor,
    /// Ordered decoder layers (`0..config.num_hidden_layers`).
    pub layers: Vec<Qwen2LayerWeights>,
    /// Final RMSNorm scale (`[hidden_size]`).
    pub final_norm: Tensor,
    /// Output LM head matrix (`[vocab_size, hidden_size]`).
    ///
    /// When `config.tie_word_embeddings == true`, this is an O(1) zero-copy clone of
    /// `embed_tokens` sharing the same `Arc<Storage>`.
    pub lm_head: Tensor,
}

#[derive(Debug, Deserialize)]
struct SafetensorsIndex {
    weight_map: BTreeMap<String, String>,
}

/// Enumerates every required tensor name and exact shape for a validated [`Qwen2Config`].
pub fn expected_qwen2_tensors(cfg: &Qwen2Config) -> Vec<ExpectedTensorSpec> {
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();

    let extra = usize::from(!cfg.tie_word_embeddings);
    let mut specs = Vec::with_capacity(2 + extra + cfg.num_hidden_layers * 12);

    specs.push(ExpectedTensorSpec {
        name: "model.embed_tokens.weight".to_string(),
        shape: vec![cfg.vocab_size, h],
    });

    for layer in 0..cfg.num_hidden_layers {
        let p = format!("model.layers.{layer}");
        specs.push(ExpectedTensorSpec {
            name: format!("{p}.input_layernorm.weight"),
            shape: vec![h],
        });
        specs.push(ExpectedTensorSpec {
            name: format!("{p}.self_attn.q_proj.weight"),
            shape: vec![q_dim, h],
        });
        specs.push(ExpectedTensorSpec {
            name: format!("{p}.self_attn.q_proj.bias"),
            shape: vec![q_dim],
        });
        specs.push(ExpectedTensorSpec {
            name: format!("{p}.self_attn.k_proj.weight"),
            shape: vec![kv_dim, h],
        });
        specs.push(ExpectedTensorSpec {
            name: format!("{p}.self_attn.k_proj.bias"),
            shape: vec![kv_dim],
        });
        specs.push(ExpectedTensorSpec {
            name: format!("{p}.self_attn.v_proj.weight"),
            shape: vec![kv_dim, h],
        });
        specs.push(ExpectedTensorSpec {
            name: format!("{p}.self_attn.v_proj.bias"),
            shape: vec![kv_dim],
        });
        specs.push(ExpectedTensorSpec {
            name: format!("{p}.self_attn.o_proj.weight"),
            shape: vec![h, q_dim],
        });
        specs.push(ExpectedTensorSpec {
            name: format!("{p}.post_attention_layernorm.weight"),
            shape: vec![h],
        });
        specs.push(ExpectedTensorSpec {
            name: format!("{p}.mlp.gate_proj.weight"),
            shape: vec![inter, h],
        });
        specs.push(ExpectedTensorSpec {
            name: format!("{p}.mlp.up_proj.weight"),
            shape: vec![inter, h],
        });
        specs.push(ExpectedTensorSpec {
            name: format!("{p}.mlp.down_proj.weight"),
            shape: vec![h, inter],
        });
    }

    specs.push(ExpectedTensorSpec {
        name: "model.norm.weight".to_string(),
        shape: vec![h],
    });

    if !cfg.tie_word_embeddings {
        specs.push(ExpectedTensorSpec {
            name: "lm_head.weight".to_string(),
            shape: vec![cfg.vocab_size, h],
        });
    }

    specs
}

/// Loads and strictly validates all Safetensors weights for `config` from `model_dir`.
///
/// Supports either a single `model.safetensors` file or a sharded checkpoint described
/// by `model.safetensors.index.json`.
pub fn load_qwen2_weights(
    model_dir: impl AsRef<Path>,
    config: &Qwen2Config,
    load_dtype: WeightLoadDType,
) -> Result<Qwen2Weights> {
    config.validate()?;
    let dir = model_dir.as_ref();
    let shard_files = discover_safetensors_files(dir)?;

    let expected_specs = expected_qwen2_tensors(config);
    let expected_map: BTreeMap<&str, &[usize]> = expected_specs
        .iter()
        .map(|s| (s.name.as_str(), s.shape.as_slice()))
        .collect();

    let mut loaded_tensors: BTreeMap<String, Tensor> = BTreeMap::new();
    let mut native_dtype: Option<DType> = None;
    let mut total_bytes: u64 = 0;
    let mut total_parameters: u64 = 0;

    for filename in &shard_files {
        let shard_path = dir.join(filename);
        let raw_bytes = fs::read(&shard_path)
            .map_err(|err| FerrumError::io_with_path(shard_path.display().to_string(), err))?;
        total_bytes = total_bytes
            .checked_add(
                u64::try_from(raw_bytes.len()).map_err(|_| FerrumError::Overflow {
                    context: "safetensors file byte count",
                })?,
            )
            .ok_or(FerrumError::Overflow {
                context: "total safetensors byte count",
            })?;

        let st = SafeTensors::deserialize(&raw_bytes).map_err(|err| {
            FerrumError::invalid_input(format!(
                "invalid Safetensors archive {}: {err}",
                shard_path.display()
            ))
        })?;

        for (name, view) in st.tensors() {
            let Some(&expected_shape) = expected_map.get(name.as_str()) else {
                return Err(FerrumError::InvalidInput {
                    message: format!(
                        "unexpected tensor {name:?} in {} (strict Qwen2 schema forbids unknown weights)",
                        shard_path.display()
                    ),
                });
            };

            if loaded_tensors.contains_key(&name) {
                return Err(FerrumError::InvalidInput {
                    message: format!("duplicate tensor {name:?} across Safetensors shards"),
                });
            }

            if view.shape() != expected_shape {
                return Err(FerrumError::InvalidShape {
                    message: format!(
                        "tensor {name:?} has shape {:?}, expected {expected_shape:?}",
                        view.shape()
                    ),
                });
            }

            let tensor_native_dtype = map_safe_dtype(view.dtype(), &name)?;
            match native_dtype {
                None => native_dtype = Some(tensor_native_dtype),
                Some(prev) if prev == tensor_native_dtype => {}
                Some(prev) => {
                    return Err(FerrumError::DTypeMismatch {
                        expected: prev,
                        actual: tensor_native_dtype,
                    });
                }
            }

            let tensor = decode_safetensors_view(
                &name,
                tensor_native_dtype,
                view.shape(),
                view.data(),
                load_dtype,
            )?;

            let params = u64::try_from(tensor.numel()).map_err(|_| FerrumError::Overflow {
                context: "tensor parameter count",
            })?;
            total_parameters =
                total_parameters
                    .checked_add(params)
                    .ok_or(FerrumError::Overflow {
                        context: "total model parameter count",
                    })?;

            loaded_tensors.insert(name, tensor);
        }
    }

    // Verify zero missing tensors.
    let missing: Vec<&str> = expected_specs
        .iter()
        .filter(|spec| !loaded_tensors.contains_key(&spec.name))
        .map(|spec| spec.name.as_str())
        .collect();
    if !missing.is_empty() {
        let preview: Vec<&str> = missing.iter().take(5).copied().collect();
        return Err(FerrumError::InvalidInput {
            message: format!(
                "missing {} required Qwen2 tensor(s) in {} (first missing: {:?})",
                missing.len(),
                dir.display(),
                preview
            ),
        });
    }

    let mut take = |name: &str| -> Result<Tensor> {
        loaded_tensors
            .remove(name)
            .ok_or_else(|| FerrumError::Internal {
                message: format!("validated tensor {name:?} missing during assembly"),
            })
    };

    let embed_tokens = take("model.embed_tokens.weight")?;
    let mut layers = Vec::with_capacity(config.num_hidden_layers);
    for layer in 0..config.num_hidden_layers {
        let p = format!("model.layers.{layer}");
        layers.push(Qwen2LayerWeights {
            input_layernorm: take(&format!("{p}.input_layernorm.weight"))?,
            q_proj_weight: take(&format!("{p}.self_attn.q_proj.weight"))?,
            q_proj_bias: take(&format!("{p}.self_attn.q_proj.bias"))?,
            k_proj_weight: take(&format!("{p}.self_attn.k_proj.weight"))?,
            k_proj_bias: take(&format!("{p}.self_attn.k_proj.bias"))?,
            v_proj_weight: take(&format!("{p}.self_attn.v_proj.weight"))?,
            v_proj_bias: take(&format!("{p}.self_attn.v_proj.bias"))?,
            o_proj_weight: take(&format!("{p}.self_attn.o_proj.weight"))?,
            post_attention_layernorm: take(&format!("{p}.post_attention_layernorm.weight"))?,
            gate_proj_weight: take(&format!("{p}.mlp.gate_proj.weight"))?,
            up_proj_weight: take(&format!("{p}.mlp.up_proj.weight"))?,
            down_proj_weight: take(&format!("{p}.mlp.down_proj.weight"))?,
        });
    }
    let final_norm = take("model.norm.weight")?;
    let lm_head = if config.tie_word_embeddings {
        embed_tokens.clone()
    } else {
        take("lm_head.weight")?
    };

    let native_dt = native_dtype.ok_or_else(|| FerrumError::Internal {
        message: "no tensors loaded from Safetensors checkpoint".to_string(),
    })?;
    let loaded_dt = match load_dtype {
        WeightLoadDType::Native => native_dt,
        WeightLoadDType::F32 => DType::F32,
    };

    let inventory = ModelInventory {
        model_dir: dir.to_path_buf(),
        tensor_count: expected_specs.len(),
        total_parameters,
        safetensors_files: shard_files,
        safetensors_total_bytes: total_bytes,
        native_dtype: native_dt,
        loaded_dtype: loaded_dt,
        license_file_present: dir.join("LICENSE").is_file(),
    };

    Ok(Qwen2Weights {
        config: config.clone(),
        inventory,
        embed_tokens,
        layers,
        final_norm,
        lm_head,
    })
}

fn discover_safetensors_files(dir: &Path) -> Result<Vec<String>> {
    let single = dir.join("model.safetensors");
    if single.is_file() {
        return Ok(vec!["model.safetensors".to_string()]);
    }

    let index_path = dir.join("model.safetensors.index.json");
    if index_path.is_file() {
        let raw = fs::read_to_string(&index_path)
            .map_err(|err| FerrumError::io_with_path(index_path.display().to_string(), err))?;
        let index: SafetensorsIndex = serde_json::from_str(&raw).map_err(|err| {
            FerrumError::invalid_input(format!("failed to parse {}: {err}", index_path.display()))
        })?;
        let mut unique_shards = BTreeSet::new();
        for shard in index.weight_map.values() {
            validate_shard_filename(shard)?;
            unique_shards.insert(shard.clone());
        }
        if unique_shards.is_empty() {
            return Err(FerrumError::invalid_input(format!(
                "{} contains an empty weight_map",
                index_path.display()
            )));
        }
        return Ok(unique_shards.into_iter().collect());
    }

    Err(FerrumError::invalid_input(format!(
        "no model.safetensors or model.safetensors.index.json found in {}",
        dir.display()
    )))
}

fn validate_shard_filename(name: &str) -> Result<()> {
    let path = Path::new(name);
    let mut components = path.components();
    match (components.next(), components.next()) {
        (Some(Component::Normal(_)), None) if name.ends_with(".safetensors") => Ok(()),
        _ => Err(FerrumError::invalid_input(format!(
            "unsafe or invalid Safetensors shard filename {name:?}"
        ))),
    }
}

fn map_safe_dtype(dtype: SafeDtype, name: &str) -> Result<DType> {
    match dtype {
        SafeDtype::F32 => Ok(DType::F32),
        SafeDtype::F16 => Ok(DType::F16),
        SafeDtype::BF16 => Ok(DType::Bf16),
        other => Err(FerrumError::Unsupported {
            feature: format!(
                "Safetensors dtype {other:?} on tensor {name:?} (supported in P03: F32, F16, BF16)"
            ),
        }),
    }
}

fn decode_safetensors_view(
    name: &str,
    native_dtype: DType,
    dims: &[usize],
    bytes: &[u8],
    load_dtype: WeightLoadDType,
) -> Result<Tensor> {
    let shape = Shape::new(dims)?;
    let expected_bytes = shape.checked_byte_len(native_dtype)?;
    if bytes.len() != expected_bytes {
        return Err(FerrumError::InvalidInput {
            message: format!(
                "tensor {name:?} byte length ({}) does not match shape {shape} * {native_dtype} ({expected_bytes} bytes)",
                bytes.len()
            ),
        });
    }

    match (native_dtype, load_dtype) {
        (DType::F32, WeightLoadDType::Native | WeightLoadDType::F32) => {
            let (chunks, _) = bytes.as_chunks::<4>();
            let out: Vec<f32> = chunks.iter().copied().map(f32::from_le_bytes).collect();
            Tensor::from_f32(out, dims)
        }
        (DType::Bf16, WeightLoadDType::Native) => {
            let (chunks, _) = bytes.as_chunks::<2>();
            let out: Vec<bf16> = chunks
                .iter()
                .copied()
                .map(|b| bf16::from_bits(u16::from_le_bytes(b)))
                .collect();
            Tensor::from_bf16(out, dims)
        }
        (DType::Bf16, WeightLoadDType::F32) => {
            let (chunks, _) = bytes.as_chunks::<2>();
            let out: Vec<f32> = chunks
                .iter()
                .copied()
                .map(|b| bf16::from_bits(u16::from_le_bytes(b)).to_f32())
                .collect();
            Tensor::from_f32(out, dims)
        }
        (DType::F16, WeightLoadDType::Native) => {
            let (chunks, _) = bytes.as_chunks::<2>();
            let out: Vec<f16> = chunks
                .iter()
                .copied()
                .map(|b| f16::from_bits(u16::from_le_bytes(b)))
                .collect();
            Tensor::from_f16(out, dims)
        }
        (DType::F16, WeightLoadDType::F32) => {
            let (chunks, _) = bytes.as_chunks::<2>();
            let out: Vec<f32> = chunks
                .iter()
                .copied()
                .map(|b| f16::from_bits(u16::from_le_bytes(b)).to_f32())
                .collect();
            Tensor::from_f32(out, dims)
        }
        (other, _) => Err(FerrumError::Unsupported {
            feature: format!("unsupported weight dtype {other} for {name:?}"),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture::{tiny_test_qwen2_config, write_synthetic_qwen2_checkpoint};
    use safetensors::tensor::TensorView;

    fn unique_temp_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "ferrum_model_{label}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("clock")
                .as_nanos()
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn loads_and_validates_synthetic_qwen2_checkpoint_native_and_f32() {
        let dir = unique_temp_dir("valid");
        let cfg = tiny_test_qwen2_config();
        write_synthetic_qwen2_checkpoint(&dir, &cfg, DType::Bf16, 42).expect("write fixture");

        let parsed_cfg = Qwen2Config::from_dir(&dir).expect("load config");
        assert_eq!(parsed_cfg.num_hidden_layers, 2);
        assert_eq!(parsed_cfg.gqa_group_size(), 2);

        let native = load_qwen2_weights(&dir, &parsed_cfg, WeightLoadDType::Native)
            .expect("load native bf16");
        assert_eq!(native.inventory.tensor_count, 2 + 12 * 2);
        assert_eq!(native.inventory.native_dtype, DType::Bf16);
        assert_eq!(native.inventory.loaded_dtype, DType::Bf16);
        // Tied embeddings share storage with zero copy (`Arc` strong count == 2).
        assert_eq!(native.embed_tokens.storage_ref_count(), 2);
        assert_eq!(native.lm_head.storage_ref_count(), 2);

        let f32_weights =
            load_qwen2_weights(&dir, &parsed_cfg, WeightLoadDType::F32).expect("load f32");
        assert_eq!(f32_weights.inventory.native_dtype, DType::Bf16);
        assert_eq!(f32_weights.inventory.loaded_dtype, DType::F32);
        assert_eq!(f32_weights.embed_tokens.dtype(), DType::F32);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_missing_tensor_extra_tensor_and_wrong_shape() {
        let cfg = tiny_test_qwen2_config();

        // 1. Missing tensor
        let dir_missing = unique_temp_dir("missing");
        let empty_bytes =
            safetensors::serialize(std::iter::empty::<(&str, TensorView<'_>)>(), None)
                .expect("serialize empty");
        fs::write(dir_missing.join("model.safetensors"), empty_bytes).expect("write");
        let err = load_qwen2_weights(&dir_missing, &cfg, WeightLoadDType::Native)
            .expect_err("must reject missing tensors");
        assert!(matches!(err, FerrumError::InvalidInput { .. }));
        let _ = fs::remove_dir_all(&dir_missing);

        // 2. Unexpected extra tensor
        let dir_extra = unique_temp_dir("extra");
        let bogus_bytes = [0u8; 8];
        let bogus_view = TensorView::new(SafeDtype::F32, vec![2], &bogus_bytes).expect("view");
        let serialized =
            safetensors::serialize([("model.unexpected.weight", bogus_view)], None).expect("ser");
        fs::write(dir_extra.join("model.safetensors"), serialized).expect("write");
        let err = load_qwen2_weights(&dir_extra, &cfg, WeightLoadDType::Native)
            .expect_err("must reject unknown tensor");
        assert!(matches!(err, FerrumError::InvalidInput { .. }));
        let _ = fs::remove_dir_all(&dir_extra);

        // 3. Wrong shape on a real tensor name
        let dir_shape = unique_temp_dir("shape");
        let wrong_view = TensorView::new(SafeDtype::F32, vec![2], &bogus_bytes).expect("view");
        let serialized =
            safetensors::serialize([("model.norm.weight", wrong_view)], None).expect("ser");
        fs::write(dir_shape.join("model.safetensors"), serialized).expect("write");
        let err = load_qwen2_weights(&dir_shape, &cfg, WeightLoadDType::Native)
            .expect_err("must reject wrong shape");
        assert!(matches!(err, FerrumError::InvalidShape { .. }));
        let _ = fs::remove_dir_all(&dir_shape);
    }

    #[test]
    fn rejects_shard_path_traversal() {
        assert!(validate_shard_filename("model-00001-of-00002.safetensors").is_ok());
        assert!(validate_shard_filename("../escape.safetensors").is_err());
        assert!(validate_shard_filename("sub/file.safetensors").is_err());
        assert!(validate_shard_filename("not_safe.bin").is_err());
    }
}
