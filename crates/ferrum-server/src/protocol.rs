//! Typed HTTP/JSON and OpenAI-compatible subset protocol definitions + strict validation.
//!
//! Compatibility note (`IMPLEMENTATION.md` Section 4): FERRUM exposes a documented
//! subset of the OpenAI Chat Completions API. Unsupported fields (`tools`, `tool_choice`,
//! `functions`, `function_call`, `response_format`, `logprobs`, `top_logprobs`,
//! `logit_bias`, non-zero penalties, `stop`, `n != 1`, and unknown fields) are
//! rejected explicitly with HTTP `400 Bad Request` rather than ignored silently.

use ferrum_model::{ChatMessage, ChatRole};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::config::ServerConfig;

/// JSON response for `GET /health`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealthResponse {
    /// Always `"ok"` when the HTTP process is alive.
    pub status: String,
    /// FERRUM crate version.
    pub version: String,
}

/// JSON response for `GET /ready`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReadyResponse {
    /// `"ready"` (`200`) or `"not_ready"` (`503`).
    pub status: String,
    /// Primary served model ID.
    pub model: String,
    /// Active inference backend label (`"cpu-f32"`, `"cuda-bf16"`, etc.).
    pub backend: String,
}

/// One advertised model entry in `GET /v1/models`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelCard {
    /// Model identifier or alias.
    pub id: String,
    /// OpenAI object type (`"model"`).
    pub object: String,
    /// Creation timestamp (UNIX seconds).
    pub created: u64,
    /// Local runtime owner tag.
    pub owned_by: String,
}

/// Response body for `GET /v1/models`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelsResponse {
    /// OpenAI list object type (`"list"`).
    pub object: String,
    /// Advertised model IDs and aliases.
    pub data: Vec<ModelCard>,
}

/// OpenAI-style structured error envelope.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApiErrorResponse {
    /// Error object.
    pub error: ApiErrorBody,
}

/// Inner OpenAI-style error fields.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApiErrorBody {
    /// Human-readable reason.
    pub message: String,
    /// Machine-readable error category.
    #[serde(rename = "type")]
    pub error_type: String,
    /// Optional machine-readable error code.
    pub code: Option<String>,
}

impl ApiErrorResponse {
    /// Builds a typed error JSON response.
    pub fn new(
        message: impl Into<String>,
        error_type: impl Into<String>,
        code: Option<&str>,
    ) -> Self {
        Self {
            error: ApiErrorBody {
                message: message.into(),
                error_type: error_type.into(),
                code: code.map(ToOwned::to_owned),
            },
        }
    }
}

/// Single chat message in `POST /v1/chat/completions`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatCompletionMessage {
    /// Speaker role (`"system"`, `"user"`, or `"assistant"`).
    pub role: String,
    /// Plain UTF-8 message text.
    pub content: String,
}

/// Request payload for `POST /v1/chat/completions` (strict documented subset).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatCompletionRequest {
    /// Target model ID or alias (for example, `"ferrum-local"`).
    pub model: String,
    /// Ordered conversation turns.
    pub messages: Vec<ChatCompletionMessage>,
    /// Maximum tokens to generate (`1..=max_tokens_limit`).
    #[serde(default)]
    pub max_tokens: Option<usize>,
    /// Newer OpenAI SDK alias for `max_tokens`.
    #[serde(default)]
    pub max_completion_tokens: Option<usize>,
    /// Softmax temperature in `[0.0, 2.0]` (`0.0` = greedy).
    #[serde(default)]
    pub temperature: Option<f32>,
    /// Nucleus sampling cutoff in `(0.0, 1.0]`.
    #[serde(default)]
    pub top_p: Option<f32>,
    /// Optional FERRUM top-k cutoff (`0` disables top-k).
    #[serde(default)]
    pub top_k: Option<usize>,
    /// Optional deterministic sampling seed.
    #[serde(default)]
    pub seed: Option<u64>,
    /// Enable SSE token streaming (`false` by default).
    #[serde(default)]
    pub stream: bool,
    /// Number of choices (only `1` supported).
    #[serde(default)]
    pub n: Option<usize>,
    /// Optional caller tenant identifier (metadata only, never logged with prompt).
    #[serde(default)]
    pub user: Option<String>,

    // Explicitly recognized unsupported OpenAI fields -> clean 400 with exact explanation.
    #[serde(default)]
    pub tools: Option<Value>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    #[serde(default)]
    pub functions: Option<Value>,
    #[serde(default)]
    pub function_call: Option<Value>,
    #[serde(default)]
    pub response_format: Option<Value>,
    #[serde(default)]
    pub logprobs: Option<Value>,
    #[serde(default)]
    pub top_logprobs: Option<Value>,
    #[serde(default)]
    pub logit_bias: Option<Value>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    #[serde(default)]
    pub stop: Option<Value>,
    #[serde(default)]
    pub stream_options: Option<Value>,
}

/// Validated, normalized request ready to tokenize and submit to the inference worker.
#[derive(Debug, Clone)]
pub struct ValidatedChatRequest {
    /// Requested model string echoed in responses.
    pub model: String,
    /// Validated ChatML messages.
    pub messages: Vec<ChatMessage>,
    /// Maximum tokens to generate.
    pub max_new_tokens: usize,
    /// Sampling temperature (`0.0` = greedy).
    pub temperature: f32,
    /// Nucleus sampling threshold.
    pub top_p: f32,
    /// Top-k cutoff.
    pub top_k: usize,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Whether caller requested SSE streaming.
    pub stream: bool,
}

/// Validation failure mapped cleanly to HTTP `400` or `404`.
#[derive(Debug, Clone)]
pub enum RequestValidationError {
    /// Unknown model name -> HTTP `404 Not Found`.
    ModelNotFound(String),
    /// Invalid or unsupported parameter -> HTTP `400 Bad Request`.
    BadRequest(String),
}

impl ChatCompletionRequest {
    /// Validates every parameter and rejects unsupported OpenAI features cleanly.
    pub fn validate(
        &self,
        cfg: &ServerConfig,
    ) -> Result<ValidatedChatRequest, RequestValidationError> {
        if !cfg.accepts_model(&self.model) {
            return Err(RequestValidationError::ModelNotFound(format!(
                "model {:?} is not loaded (available: {:?})",
                self.model,
                cfg.advertised_models()
            )));
        }

        // Explicitly reject unsupported OpenAI features rather than silently ignoring them.
        for (name, present) in [
            ("tools", self.tools.is_some()),
            ("tool_choice", self.tool_choice.is_some()),
            ("functions", self.functions.is_some()),
            ("function_call", self.function_call.is_some()),
            ("response_format", self.response_format.is_some()),
            ("logprobs", self.logprobs.is_some()),
            ("top_logprobs", self.top_logprobs.is_some()),
            ("logit_bias", self.logit_bias.is_some()),
            ("stop", self.stop.is_some()),
            ("stream_options", self.stream_options.is_some()),
        ] {
            if present {
                return Err(RequestValidationError::BadRequest(format!(
                    "unsupported parameter `{name}`: not part of FERRUM's documented OpenAI-compatible subset"
                )));
            }
        }

        if let Some(p) = self.presence_penalty
            && p != 0.0
        {
            return Err(RequestValidationError::BadRequest(
                "unsupported parameter `presence_penalty`: non-zero penalties are not supported"
                    .to_string(),
            ));
        }
        if let Some(p) = self.frequency_penalty
            && p != 0.0
        {
            return Err(RequestValidationError::BadRequest(
                "unsupported parameter `frequency_penalty`: non-zero penalties are not supported"
                    .to_string(),
            ));
        }
        if let Some(n) = self.n
            && n != 1
        {
            return Err(RequestValidationError::BadRequest(format!(
                "unsupported parameter `n={n}`: only n=1 is supported"
            )));
        }

        if self.messages.is_empty() {
            return Err(RequestValidationError::BadRequest(
                "`messages` must contain at least one message".to_string(),
            ));
        }
        if self.messages.len() > cfg.max_messages {
            return Err(RequestValidationError::BadRequest(format!(
                "`messages` length ({}) exceeds limit ({})",
                self.messages.len(),
                cfg.max_messages
            )));
        }

        let mut total_chars = 0usize;
        let mut parsed_messages = Vec::with_capacity(self.messages.len());
        for msg in &self.messages {
            let role = match msg.role.as_str() {
                "system" => ChatRole::System,
                "user" => ChatRole::User,
                "assistant" => ChatRole::Assistant,
                other => {
                    return Err(RequestValidationError::BadRequest(format!(
                        "unsupported message role {other:?} (supported: \"system\", \"user\", \"assistant\")"
                    )));
                }
            };
            total_chars = total_chars.saturating_add(msg.content.chars().count());
            if total_chars > cfg.max_prompt_chars {
                return Err(RequestValidationError::BadRequest(format!(
                    "total message characters ({total_chars}) exceed server limit ({})",
                    cfg.max_prompt_chars
                )));
            }
            parsed_messages.push(ChatMessage {
                role,
                content: msg.content.clone(),
            });
        }

        if self.max_tokens.is_some() && self.max_completion_tokens.is_some() {
            return Err(RequestValidationError::BadRequest(
                "specify either `max_tokens` or `max_completion_tokens`, not both".to_string(),
            ));
        }
        let max_new_tokens = self
            .max_tokens
            .or(self.max_completion_tokens)
            .unwrap_or(cfg.default_max_tokens);
        if max_new_tokens == 0 || max_new_tokens > cfg.max_tokens_limit {
            return Err(RequestValidationError::BadRequest(format!(
                "`max_tokens` ({max_new_tokens}) must be in 1..={}",
                cfg.max_tokens_limit
            )));
        }

        let temperature = self.temperature.unwrap_or(0.0);
        if !temperature.is_finite() || !(0.0..=2.0).contains(&temperature) {
            return Err(RequestValidationError::BadRequest(format!(
                "`temperature` ({temperature}) must be finite and in [0.0, 2.0]"
            )));
        }

        let top_p = self.top_p.unwrap_or(1.0);
        if !top_p.is_finite() || top_p <= 0.0 || top_p > 1.0 {
            return Err(RequestValidationError::BadRequest(format!(
                "`top_p` ({top_p}) must be finite and in (0.0, 1.0]"
            )));
        }

        let top_k = self.top_k.unwrap_or(0);
        let seed = self.seed.unwrap_or(0);

        Ok(ValidatedChatRequest {
            model: self.model.clone(),
            messages: parsed_messages,
            max_new_tokens,
            temperature,
            top_p,
            top_k,
            seed,
            stream: self.stream,
        })
    }
}

/// Token usage counts reported in non-streaming `ChatCompletionResponse`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatUsage {
    /// Prompt tokens consumed.
    pub prompt_tokens: usize,
    /// Newly generated completion tokens.
    pub completion_tokens: usize,
    /// `prompt_tokens + completion_tokens`.
    pub total_tokens: usize,
}

/// One choice entry in a non-streaming `ChatCompletionResponse`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionChoice {
    /// Choice index (`0`).
    pub index: usize,
    /// Assistant output message.
    pub message: ChatCompletionMessage,
    /// `"stop"` (EOS) or `"length"` (`max_tokens`).
    pub finish_reason: String,
}

/// Non-streaming OpenAI-compatible response for `POST /v1/chat/completions`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionResponse {
    /// Unique completion ID (`"chatcmpl-..."`).
    pub id: String,
    /// `"chat.completion"`.
    pub object: String,
    /// Creation timestamp (UNIX seconds).
    pub created: u64,
    /// Served model name echoed from request.
    pub model: String,
    /// Completion choices (length 1).
    pub choices: Vec<ChatCompletionChoice>,
    /// Token accounting.
    pub usage: ChatUsage,
}

/// Incremental delta payload inside an SSE `ChatCompletionChunk`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ChatCompletionDelta {
    /// Role emitted on the opening chunk (`Some("assistant")`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    /// Incremental UTF-8 text chunk.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
}

/// One choice delta inside an SSE `ChatCompletionChunk`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionChunkChoice {
    /// Choice index (`0`).
    pub index: usize,
    /// Incremental role/content delta.
    pub delta: ChatCompletionDelta,
    /// `None` during generation; `Some("stop")` or `Some("length")` on the terminal chunk.
    pub finish_reason: Option<String>,
}

/// SSE chunk payload for `POST /v1/chat/completions` with `"stream": true`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionChunk {
    /// Unique completion ID (`"chatcmpl-..."`).
    pub id: String,
    /// `"chat.completion.chunk"`.
    pub object: String,
    /// Creation timestamp (UNIX seconds).
    pub created: u64,
    /// Served model name echoed from request.
    pub model: String,
    /// Streaming choice delta (length 1).
    pub choices: Vec<ChatCompletionChunkChoice>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_request_json(extra: &str) -> String {
        format!(
            r#"{{
                "model": "ferrum-local",
                "messages": [{{"role": "user", "content": "Hello"}}]{extra}
            }}"#
        )
    }

    #[test]
    fn validates_supported_subset_and_rejects_unsupported_fields() {
        let cfg = ServerConfig::default();

        let ok_req: ChatCompletionRequest = serde_json::from_str(&base_request_json(
            r#", "max_tokens": 16, "temperature": 0.0"#,
        ))
        .expect("parse valid");
        let validated = ok_req.validate(&cfg).expect("valid");
        assert_eq!(validated.max_new_tokens, 16);
        assert_eq!(validated.temperature, 0.0);

        let tools_req: ChatCompletionRequest =
            serde_json::from_str(&base_request_json(r#", "tools": []"#)).expect("parse tools");
        assert!(matches!(
            tools_req.validate(&cfg),
            Err(RequestValidationError::BadRequest(msg)) if msg.contains("tools")
        ));

        let bad_n: ChatCompletionRequest =
            serde_json::from_str(&base_request_json(r#", "n": 2"#)).expect("parse n=2");
        assert!(matches!(
            bad_n.validate(&cfg),
            Err(RequestValidationError::BadRequest(msg)) if msg.contains("n=2")
        ));

        let bad_model: ChatCompletionRequest = serde_json::from_str(
            r#"{"model": "gpt-4", "messages": [{"role": "user", "content": "hi"}]}"#,
        )
        .expect("parse");
        assert!(matches!(
            bad_model.validate(&cfg),
            Err(RequestValidationError::ModelNotFound(_))
        ));

        // Unknown fields rejected cleanly at deserialization (`deny_unknown_fields`).
        assert!(
            serde_json::from_str::<ChatCompletionRequest>(&base_request_json(
                r#", "unknown_magic": true"#
            ))
            .is_err()
        );
    }
}
