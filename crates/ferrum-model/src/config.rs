//! Strict Qwen2 (`Qwen2ForCausalLM`) model configuration parser and invariant validator.
//!
//! Rejects unsupported architectures, activation functions, sliding-window settings,
//! invalid GQA head ratios, or odd RoPE head dimensions rather than guessing.

use std::fs;
use std::path::Path;

use ferrum_core::{FerrumError, Result};
use serde::{Deserialize, Serialize};

/// EOS token field in HuggingFace JSON configs, which may be a single ID or a list.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum EosTokenId {
    /// Single EOS token ID (as in Qwen2.5 `config.json`).
    Single(u32),
    /// Multiple EOS token IDs (as in Qwen2.5 `generation_config.json`).
    Multiple(Vec<u32>),
}

impl EosTokenId {
    /// Returns all EOS token IDs as a `Vec<u32>`.
    pub fn to_vec(&self) -> Vec<u32> {
        match self {
            Self::Single(id) => vec![*id],
            Self::Multiple(ids) => ids.clone(),
        }
    }
}

/// Optional sampling/stopping defaults loaded from `generation_config.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenerationDefaults {
    /// Optional BOS token ID.
    #[serde(default)]
    pub bos_token_id: Option<u32>,
    /// Optional EOS token ID or list of EOS token IDs.
    #[serde(default)]
    pub eos_token_id: Option<EosTokenId>,
    /// Optional default sampling temperature.
    #[serde(default)]
    pub temperature: Option<f32>,
    /// Optional default top-k cutoff.
    #[serde(default)]
    pub top_k: Option<usize>,
    /// Optional default top-p nucleus threshold.
    #[serde(default)]
    pub top_p: Option<f32>,
}

/// Validated `Qwen2ForCausalLM` configuration parsed from `config.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Qwen2Config {
    /// Supported architecture names (must contain `"Qwen2ForCausalLM"`).
    #[serde(default)]
    pub architectures: Vec<String>,
    /// Model family identifier (must equal `"qwen2"`).
    pub model_type: String,
    /// Vocabulary size (`embed_tokens` rows and `lm_head` output size).
    pub vocab_size: usize,
    /// Residual stream / hidden representation width (`H`).
    pub hidden_size: usize,
    /// SwiGLU MLP intermediate projection width (`I`).
    pub intermediate_size: usize,
    /// Number of stacked Transformer decoder layers (`L`).
    pub num_hidden_layers: usize,
    /// Number of query attention heads (`H_q`).
    pub num_attention_heads: usize,
    /// Number of key/value attention heads (`H_kv`, dividing `H_q`).
    pub num_key_value_heads: usize,
    /// Maximum supported rotary position embedding length.
    pub max_position_embeddings: usize,
    /// RMSNorm epsilon constant (for example, `1e-6` in Qwen2.5).
    pub rms_norm_eps: f32,
    /// RoPE base frequency (`theta`, for example `1_000_000.0` in Qwen2.5).
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    /// MLP activation function (must be `"silu"`).
    pub hidden_act: String,
    /// Whether `lm_head.weight` shares storage with `model.embed_tokens.weight`.
    #[serde(default)]
    pub tie_word_embeddings: bool,
    /// Whether sliding-window attention is active (rejected if `true` in P03).
    #[serde(default)]
    pub use_sliding_window: bool,
    /// Optional BOS token ID from `config.json`.
    #[serde(default)]
    pub bos_token_id: Option<u32>,
    /// Optional EOS token ID(s) from `config.json`.
    #[serde(default)]
    pub eos_token_id: Option<EosTokenId>,
    /// Declared checkpoint weight dtype string (for example, `"bfloat16"`).
    #[serde(default)]
    pub torch_dtype: Option<String>,
    /// Merged EOS token IDs from `config.json` and optional `generation_config.json`.
    #[serde(skip)]
    merged_eos_token_ids: Vec<u32>,
}

fn default_rope_theta() -> f32 {
    10_000.0
}

impl Qwen2Config {
    /// Loads and validates `config.json` (plus optional `generation_config.json`)
    /// from a local model directory.
    pub fn from_dir(model_dir: impl AsRef<Path>) -> Result<Self> {
        let dir = model_dir.as_ref();
        let config_path = dir.join("config.json");
        let raw = fs::read_to_string(&config_path)
            .map_err(|err| FerrumError::io_with_path(config_path.display().to_string(), err))?;

        let mut cfg: Self = serde_json::from_str(&raw).map_err(|err| {
            FerrumError::invalid_input(format!("failed to parse {}: {err}", config_path.display()))
        })?;

        let gen_path = dir.join("generation_config.json");
        let gen_defaults = if gen_path.is_file() {
            let gen_raw = fs::read_to_string(&gen_path)
                .map_err(|err| FerrumError::io_with_path(gen_path.display().to_string(), err))?;
            let parsed: GenerationDefaults = serde_json::from_str(&gen_raw).map_err(|err| {
                FerrumError::invalid_input(format!("failed to parse {}: {err}", gen_path.display()))
            })?;
            Some(parsed)
        } else {
            None
        };

        cfg.populate_merged_eos(gen_defaults.as_ref());
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validates all architectural invariants required for safe Qwen2 execution.
    pub fn validate(&self) -> Result<()> {
        if self.model_type != "qwen2" {
            return Err(FerrumError::Unsupported {
                feature: format!(
                    "model_type {:?} (only \"qwen2\" is supported in P03)",
                    self.model_type
                ),
            });
        }

        if !self.architectures.is_empty()
            && !self
                .architectures
                .iter()
                .any(|arch| arch == "Qwen2ForCausalLM")
        {
            return Err(FerrumError::Unsupported {
                feature: format!(
                    "architectures {:?} (expected \"Qwen2ForCausalLM\")",
                    self.architectures
                ),
            });
        }

        if self.hidden_act != "silu" {
            return Err(FerrumError::Unsupported {
                feature: format!(
                    "hidden_act {:?} (only SwiGLU \"silu\" is supported in P03)",
                    self.hidden_act
                ),
            });
        }

        if self.use_sliding_window {
            return Err(FerrumError::Unsupported {
                feature:
                    "sliding-window attention (use_sliding_window=true) is not supported in P03"
                        .to_string(),
            });
        }

        for (field, value) in [
            ("vocab_size", self.vocab_size),
            ("hidden_size", self.hidden_size),
            ("intermediate_size", self.intermediate_size),
            ("num_hidden_layers", self.num_hidden_layers),
            ("num_attention_heads", self.num_attention_heads),
            ("num_key_value_heads", self.num_key_value_heads),
            ("max_position_embeddings", self.max_position_embeddings),
        ] {
            if value == 0 {
                return Err(FerrumError::InvalidShape {
                    message: format!("Qwen2 config `{field}` must be > 0, got 0"),
                });
            }
        }

        if !self.hidden_size.is_multiple_of(self.num_attention_heads) {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "hidden_size ({}) must be divisible by num_attention_heads ({})",
                    self.hidden_size, self.num_attention_heads
                ),
            });
        }

        let head_dim = self.hidden_size / self.num_attention_heads;
        if head_dim == 0 || !head_dim.is_multiple_of(2) {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "derived head_dim ({head_dim}) must be positive and even for half-split RoPE"
                ),
            });
        }

        if !self
            .num_attention_heads
            .is_multiple_of(self.num_key_value_heads)
        {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "num_attention_heads ({}) must be divisible by num_key_value_heads ({}) for GQA",
                    self.num_attention_heads, self.num_key_value_heads
                ),
            });
        }

        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(FerrumError::invalid_input(format!(
                "rms_norm_eps must be finite and > 0.0, got {}",
                self.rms_norm_eps
            )));
        }

        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(FerrumError::invalid_input(format!(
                "rope_theta must be finite and > 0.0, got {}",
                self.rope_theta
            )));
        }

        // Checked overflow guards for all derived tensor element counts and byte sizes
        // (discovered via P11-T02 parser fuzzing: rejects hostile `usize::MAX` config dimensions).
        if u32::try_from(self.vocab_size).is_err() {
            return Err(FerrumError::Overflow {
                context: "Qwen2 config vocab_size exceeds u32 token ID range",
            });
        }
        let kv_dim =
            self.num_key_value_heads
                .checked_mul(head_dim)
                .ok_or(FerrumError::Overflow {
                    context: "Qwen2 config kv_dim",
                })?;
        for (ctx, a, b) in [
            ("embed_tokens byte size", self.vocab_size, self.hidden_size),
            (
                "mlp weight byte size",
                self.hidden_size,
                self.intermediate_size,
            ),
            ("q_proj byte size", self.hidden_size, self.hidden_size),
            ("kv_proj byte size", self.hidden_size, kv_dim),
            (
                "kv cache per-token byte size",
                self.num_hidden_layers,
                kv_dim,
            ),
        ] {
            let _ = a
                .checked_mul(b)
                .and_then(|elems| elems.checked_mul(4))
                .ok_or(FerrumError::Overflow { context: ctx })?;
        }

        // Validate that every EOS token ID sits inside vocabulary bounds.
        for &eos in &self.merged_eos_token_ids {
            if (eos as usize) >= self.vocab_size {
                return Err(FerrumError::OutOfBounds {
                    message: format!(
                        "EOS token ID {eos} is out of bounds for vocab_size {}",
                        self.vocab_size
                    ),
                });
            }
        }

        Ok(())
    }

    /// Derived attention head dimension (`hidden_size / num_attention_heads`).
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    /// Query projection output width (`num_attention_heads * head_dim == hidden_size`).
    pub fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim()
    }

    /// Key/value projection output width (`num_key_value_heads * head_dim`).
    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim()
    }

    /// Number of query heads sharing each KV head (`num_attention_heads / num_key_value_heads`).
    pub fn gqa_group_size(&self) -> usize {
        self.num_attention_heads / self.num_key_value_heads
    }

    /// Returns all unique EOS token IDs configured for this model.
    pub fn eos_token_ids(&self) -> Vec<u32> {
        if !self.merged_eos_token_ids.is_empty() {
            return self.merged_eos_token_ids.clone();
        }
        self.eos_token_id
            .as_ref()
            .map(EosTokenId::to_vec)
            .unwrap_or_default()
    }

    /// Creates a validated configuration directly in memory (useful for synthetic test fixtures).
    #[allow(clippy::too_many_arguments)]
    pub fn new_validated(
        vocab_size: usize,
        hidden_size: usize,
        intermediate_size: usize,
        num_hidden_layers: usize,
        num_attention_heads: usize,
        num_key_value_heads: usize,
        max_position_embeddings: usize,
        rms_norm_eps: f32,
        rope_theta: f32,
        tie_word_embeddings: bool,
        eos_token_ids: Vec<u32>,
    ) -> Result<Self> {
        let eos_field = match eos_token_ids.as_slice() {
            [] => None,
            [single] => Some(EosTokenId::Single(*single)),
            many => Some(EosTokenId::Multiple(many.to_vec())),
        };
        let mut cfg = Self {
            architectures: vec!["Qwen2ForCausalLM".to_string()],
            model_type: "qwen2".to_string(),
            vocab_size,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            max_position_embeddings,
            rms_norm_eps,
            rope_theta,
            hidden_act: "silu".to_string(),
            tie_word_embeddings,
            use_sliding_window: false,
            bos_token_id: None,
            eos_token_id: eos_field,
            torch_dtype: Some("bfloat16".to_string()),
            merged_eos_token_ids: Vec::new(),
        };
        cfg.populate_merged_eos(None);
        cfg.validate()?;
        Ok(cfg)
    }

    fn populate_merged_eos(&mut self, gen_defaults: Option<&GenerationDefaults>) {
        let mut merged = Vec::new();
        if let Some(ref eos) = self.eos_token_id {
            for id in eos.to_vec() {
                if !merged.contains(&id) {
                    merged.push(id);
                }
            }
        }
        if let Some(gen_cfg) = gen_defaults
            && let Some(ref eos) = gen_cfg.eos_token_id
        {
            for id in eos.to_vec() {
                if !merged.contains(&id) {
                    merged.push(id);
                }
            }
        }
        self.merged_eos_token_ids = merged;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_qwen2_0_5b_json() -> &'static str {
        r#"{
            "architectures": ["Qwen2ForCausalLM"],
            "hidden_act": "silu",
            "hidden_size": 896,
            "intermediate_size": 4864,
            "max_position_embeddings": 32768,
            "model_type": "qwen2",
            "num_attention_heads": 14,
            "num_hidden_layers": 24,
            "num_key_value_heads": 2,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "tie_word_embeddings": true,
            "torch_dtype": "bfloat16",
            "use_sliding_window": false,
            "vocab_size": 151936,
            "eos_token_id": 151645
        }"#
    }

    #[test]
    fn validates_qwen2_0_5b_config_and_derives_exact_dimensions() {
        let mut cfg: Qwen2Config =
            serde_json::from_str(sample_qwen2_0_5b_json()).expect("parse config");
        cfg.populate_merged_eos(None);
        cfg.validate().expect("valid Qwen2.5-0.5B config");

        assert_eq!(cfg.head_dim(), 64);
        assert_eq!(cfg.q_dim(), 896);
        assert_eq!(cfg.kv_dim(), 128);
        assert_eq!(cfg.gqa_group_size(), 7);
        assert_eq!(cfg.eos_token_ids(), vec![151645]);
    }

    #[test]
    fn rejects_unsupported_arch_activation_sliding_window_and_bad_gqa() {
        let mut bad_type: Qwen2Config =
            serde_json::from_str(sample_qwen2_0_5b_json()).expect("parse");
        bad_type.model_type = "llama".to_string();
        assert!(matches!(
            bad_type.validate(),
            Err(FerrumError::Unsupported { .. })
        ));

        let mut bad_act: Qwen2Config =
            serde_json::from_str(sample_qwen2_0_5b_json()).expect("parse");
        bad_act.hidden_act = "gelu".to_string();
        assert!(matches!(
            bad_act.validate(),
            Err(FerrumError::Unsupported { .. })
        ));

        let mut bad_sw: Qwen2Config =
            serde_json::from_str(sample_qwen2_0_5b_json()).expect("parse");
        bad_sw.use_sliding_window = true;
        assert!(matches!(
            bad_sw.validate(),
            Err(FerrumError::Unsupported { .. })
        ));

        let mut bad_gqa: Qwen2Config =
            serde_json::from_str(sample_qwen2_0_5b_json()).expect("parse");
        bad_gqa.num_key_value_heads = 3; // 14 % 3 != 0
        assert!(matches!(
            bad_gqa.validate(),
            Err(FerrumError::InvalidShape { .. })
        ));

        let mut odd_head: Qwen2Config =
            serde_json::from_str(sample_qwen2_0_5b_json()).expect("parse");
        odd_head.hidden_size = 14 * 63; // odd head_dim = 63
        assert!(matches!(
            odd_head.validate(),
            Err(FerrumError::InvalidShape { .. })
        ));
    }
}
