//! Tokenizer wrapper (`tokenizers` crate) and Qwen2.5 ChatML prompt formatter.
//!
//! Loads strictly from local `tokenizer.json` with zero remote code execution.

use std::fmt;
use std::path::Path;

use ferrum_core::{FerrumError, Result};
use serde::{Deserialize, Serialize};
use tokenizers::{DecodeOptions, EncodeOptions, Tokenizer};

/// Default Qwen2.5-Instruct system prompt from `tokenizer_config.json`.
pub const DEFAULT_QWEN2_SYSTEM_PROMPT: &str =
    "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.";

/// Conversation role for Qwen2.5 ChatML formatting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChatRole {
    /// System instruction turn.
    System,
    /// User input turn.
    User,
    /// Assistant response turn.
    Assistant,
}

impl ChatRole {
    /// Canonical lowercase role label emitted inside `<|im_start|>{role}\n`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
        }
    }
}

/// Single chat turn (`role` + `content`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    /// Speaker role.
    pub role: ChatRole,
    /// Plain text content for this turn.
    pub content: String,
}

impl ChatMessage {
    /// Convenience constructor for a system message.
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::System,
            content: content.into(),
        }
    }

    /// Convenience constructor for a user message.
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::User,
            content: content.into(),
        }
    }

    /// Convenience constructor for an assistant message.
    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::Assistant,
            content: content.into(),
        }
    }
}

/// Formats multi-turn messages using the exact `Qwen2.5-0.5B-Instruct` ChatML template.
///
/// Mirrors `tokenizer_config.json` (when `tools` are absent):
/// - If `messages[0]` has role `System`, emits it once as the opening system block.
/// - Otherwise prepends [`DEFAULT_QWEN2_SYSTEM_PROMPT`].
/// - Emits every remaining turn as `<|im_start|>{role}\n{content}<|im_end|>\n`.
/// - When `add_generation_prompt == true`, appends `<|im_start|>assistant\n`.
pub fn format_qwen2_chat_prompt(
    messages: &[ChatMessage],
    add_generation_prompt: bool,
) -> Result<String> {
    if messages.is_empty() {
        return Err(FerrumError::invalid_input(
            "chat prompt requires at least one message",
        ));
    }

    let mut out = String::new();
    let start_idx = if messages[0].role == ChatRole::System {
        out.push_str("<|im_start|>system\n");
        out.push_str(&messages[0].content);
        out.push_str("<|im_end|>\n");
        1
    } else {
        out.push_str("<|im_start|>system\n");
        out.push_str(DEFAULT_QWEN2_SYSTEM_PROMPT);
        out.push_str("<|im_end|>\n");
        0
    };

    for msg in &messages[start_idx..] {
        out.push_str("<|im_start|>");
        out.push_str(msg.role.as_str());
        out.push('\n');
        out.push_str(&msg.content);
        out.push_str("<|im_end|>\n");
    }

    if add_generation_prompt {
        out.push_str("<|im_start|>assistant\n");
    }

    Ok(out)
}

/// Safe wrapper around HuggingFace's Rust `tokenizers::Tokenizer`.
pub struct FerrumTokenizer {
    inner: Tokenizer,
}

impl fmt::Debug for FerrumTokenizer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FerrumTokenizer")
            .field("vocab_size", &self.vocab_size())
            .finish()
    }
}

impl FerrumTokenizer {
    /// Loads `tokenizer.json` from a local model directory.
    pub fn from_dir(model_dir: impl AsRef<Path>) -> Result<Self> {
        let path = model_dir.as_ref().join("tokenizer.json");
        Self::from_file(&path)
    }

    /// Loads a HuggingFace `tokenizer.json` file directly.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let inner = tokenizers::from_file(path).map_err(|err| {
            FerrumError::invalid_input(format!(
                "failed to load tokenizer {}: {err}",
                path.display()
            ))
        })?;
        Ok(Self { inner })
    }

    /// Encodes `text` into integer token IDs.
    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        let options = EncodeOptions::default().with_add_special_tokens(add_special_tokens);
        let encodings = self
            .inner
            .encode(text, &options)
            .wait()
            .map_err(|err| FerrumError::invalid_input(format!("tokenization failed: {err}")))?;
        let first = encodings.first().ok_or_else(|| FerrumError::Internal {
            message: "tokenizer returned zero encodings for single input".to_string(),
        })?;
        Ok(first.ids().to_vec())
    }

    /// Formats `messages` with Qwen2.5 ChatML and encodes them (recognizing `<|im_start|>` / `<|im_end|>`).
    pub fn encode_chat(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
    ) -> Result<Vec<u32>> {
        let prompt = format_qwen2_chat_prompt(messages, add_generation_prompt)?;
        self.encode(&prompt, true)
    }

    /// Decodes token IDs back into a UTF-8 string.
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        let options = DecodeOptions::default().with_skip_special_tokens(skip_special_tokens);
        self.inner
            .decode(ids, &options)
            .map_err(|err| FerrumError::invalid_input(format!("detokenization failed: {err}")))
    }

    /// Returns total vocabulary size including added special tokens.
    pub fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)
    }

    /// Looks up the integer ID of a vocabulary or special token.
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_qwen2_chat_prompt_with_default_and_custom_system() {
        let with_default =
            format_qwen2_chat_prompt(&[ChatMessage::user("Hello!")], true).expect("format");
        assert_eq!(
            with_default,
            "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\nHello!<|im_end|>\n<|im_start|>assistant\n"
        );

        let with_custom = format_qwen2_chat_prompt(
            &[
                ChatMessage::system("Be concise."),
                ChatMessage::user("2 + 2 = ?"),
                ChatMessage::assistant("4"),
                ChatMessage::user("3 + 3 = ?"),
            ],
            true,
        )
        .expect("format");
        assert_eq!(
            with_custom,
            "<|im_start|>system\nBe concise.<|im_end|>\n<|im_start|>user\n2 + 2 = ?<|im_end|>\n<|im_start|>assistant\n4<|im_end|>\n<|im_start|>user\n3 + 3 = ?<|im_end|>\n<|im_start|>assistant\n"
        );
    }

    #[test]
    fn rejects_empty_chat_messages() {
        assert!(matches!(
            format_qwen2_chat_prompt(&[], true),
            Err(FerrumError::InvalidInput { .. })
        ));
    }
}
