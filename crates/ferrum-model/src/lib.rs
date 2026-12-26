#![forbid(unsafe_code)]
//! Safetensors model loader, strict Qwen2 configuration/schema validation,
//! tokenizer wrapper, and deterministic ChatML prompt formatter for FERRUM.
//!
//! This crate contains **zero `unsafe` code** and never executes untrusted model code
//! or Python pickle archives. Every weight tensor name, shape, and dtype is validated
//! against the model's `config.json` before returning a [`Qwen2Weights`] bundle.

pub mod config;
pub mod fixture;
pub mod tokenizer;
pub mod weights;

pub use config::{EosTokenId, GenerationDefaults, Qwen2Config};
pub use tokenizer::{
    ChatMessage, ChatRole, DEFAULT_QWEN2_SYSTEM_PROMPT, FerrumTokenizer, format_qwen2_chat_prompt,
};
pub use weights::{
    ExpectedTensorSpec, ModelInventory, Qwen2LayerWeights, Qwen2Weights, WeightLoadDType,
    expected_qwen2_tensors, load_qwen2_weights,
};
