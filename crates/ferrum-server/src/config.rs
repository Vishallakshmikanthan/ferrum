//! Validated server configuration enforcing loopback-by-default security and explicit bounds.

use std::net::{IpAddr, SocketAddr};
use std::time::Duration;

use ferrum_core::{FerrumError, Result};
use serde::{Deserialize, Serialize};

/// Default loopback bind host (`127.0.0.1`, local-only).
pub const DEFAULT_HOST: &str = "127.0.0.1";
/// Default HTTP server port (`8080`).
pub const DEFAULT_PORT: u16 = 8080;
/// Default OpenAI-compatible local model alias (`"ferrum-local"`).
pub const DEFAULT_MODEL_ALIAS: &str = "ferrum-local";

/// Validated runtime configuration for `ferrum-server`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ServerConfig {
    /// Interface host/IP to bind (defaults to loopback `"127.0.0.1"`).
    pub host: String,
    /// TCP port to bind (`0` lets the OS pick an ephemeral port in tests).
    pub port: u16,
    /// Primary served model identifier exposed on `/v1/models`.
    pub model_id: String,
    /// Accepted model aliases (for example, `["ferrum-local"]`).
    pub model_aliases: Vec<String>,
    /// Bounded worker request queue capacity (returns HTTP `503` when full).
    pub max_queue_depth: usize,
    /// Bounded per-request streaming event channel capacity (backpressure).
    pub stream_channel_capacity: usize,
    /// Maximum KV cache sequence length (`prompt + completion`).
    pub max_seq_len: usize,
    /// Fixed token slots per physical KV cache block (default `16`).
    pub kv_block_size: usize,
    /// Total physical KV blocks in the paged pool (default `128`).
    pub kv_num_blocks: usize,
    /// Maximum concurrently active sequences batched in the continuous scheduler (default `8`).
    pub max_active_sequences: usize,
    /// Hard token budget per forward iteration across chunked prefills + decodes (default `256`).
    pub max_tokens_per_step: usize,
    /// Maximum prompt tokens processed per sequence in a single chunked-prefill step (default `64`).
    pub prefill_chunk_size: usize,
    /// Maximum allowed `max_tokens` per request.
    pub max_tokens_limit: usize,
    /// Default `max_tokens` when omitted by the client.
    pub default_max_tokens: usize,
    /// Maximum number of messages accepted per chat completion request.
    pub max_messages: usize,
    /// Maximum cumulative character length across all messages in one request.
    pub max_prompt_chars: usize,
    /// Hard wall-clock deadline per request in seconds.
    pub request_timeout_secs: u64,
    /// Optional Bearer API key (`Authorization: Bearer <key>`). Required for non-loopback hosts.
    pub api_key: Option<String>,
    /// Optional requests-per-minute rate limit. Required for non-loopback hosts.
    pub rate_limit_rpm: Option<u32>,
    /// Whether to log raw prompt text (always `false` by default for privacy).
    pub log_prompts: bool,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: DEFAULT_HOST.to_string(),
            port: DEFAULT_PORT,
            model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
            model_aliases: vec![DEFAULT_MODEL_ALIAS.to_string()],
            max_queue_depth: 16,
            stream_channel_capacity: 32,
            max_seq_len: 512,
            kv_block_size: 16,
            kv_num_blocks: 128,
            max_active_sequences: 8,
            max_tokens_per_step: 256,
            prefill_chunk_size: 64,
            max_tokens_limit: 256,
            default_max_tokens: 64,
            max_messages: 64,
            max_prompt_chars: 32_768,
            request_timeout_secs: 60,
            api_key: None,
            rate_limit_rpm: None,
            log_prompts: false,
        }
    }
}

impl ServerConfig {
    /// Validates all server bounds and enforces fail-closed security for non-loopback binds.
    pub fn validate(&self) -> Result<()> {
        if self.host.trim().is_empty() {
            return Err(FerrumError::invalid_input("server host must not be empty"));
        }
        if self.model_id.trim().is_empty() {
            return Err(FerrumError::invalid_input("model_id must not be empty"));
        }
        if self.max_queue_depth == 0 {
            return Err(FerrumError::invalid_input("max_queue_depth must be > 0"));
        }
        if self.stream_channel_capacity == 0 {
            return Err(FerrumError::invalid_input(
                "stream_channel_capacity must be > 0",
            ));
        }
        if self.max_seq_len == 0 {
            return Err(FerrumError::invalid_input("max_seq_len must be > 0"));
        }
        if self.kv_block_size == 0 || self.kv_num_blocks == 0 {
            return Err(FerrumError::invalid_input(
                "kv_block_size and kv_num_blocks must be > 0",
            ));
        }
        let min_blocks = self.max_seq_len.div_ceil(self.kv_block_size);
        if self.kv_num_blocks < min_blocks {
            return Err(FerrumError::invalid_input(format!(
                "kv_num_blocks ({}) is too small for max_seq_len ({}) at kv_block_size ({}) — need at least {min_blocks} blocks",
                self.kv_num_blocks, self.max_seq_len, self.kv_block_size
            )));
        }
        if self.max_active_sequences == 0
            || self.max_tokens_per_step == 0
            || self.prefill_chunk_size == 0
        {
            return Err(FerrumError::invalid_input(
                "max_active_sequences, max_tokens_per_step, and prefill_chunk_size must be > 0",
            ));
        }
        if self.prefill_chunk_size > self.max_tokens_per_step {
            return Err(FerrumError::invalid_input(format!(
                "prefill_chunk_size ({}) cannot exceed max_tokens_per_step ({})",
                self.prefill_chunk_size, self.max_tokens_per_step
            )));
        }
        if self.max_tokens_limit == 0 || self.default_max_tokens == 0 {
            return Err(FerrumError::invalid_input(
                "max_tokens_limit and default_max_tokens must be > 0",
            ));
        }
        if self.default_max_tokens > self.max_tokens_limit {
            return Err(FerrumError::invalid_input(format!(
                "default_max_tokens ({}) cannot exceed max_tokens_limit ({})",
                self.default_max_tokens, self.max_tokens_limit
            )));
        }
        if self.max_messages == 0 || self.max_prompt_chars == 0 {
            return Err(FerrumError::invalid_input(
                "max_messages and max_prompt_chars must be > 0",
            ));
        }
        if self.request_timeout_secs == 0 {
            return Err(FerrumError::invalid_input(
                "request_timeout_secs must be > 0",
            ));
        }
        if let Some(ref key) = self.api_key
            && key.trim().is_empty()
        {
            return Err(FerrumError::invalid_input(
                "api_key cannot be empty or whitespace",
            ));
        }
        if let Some(rpm) = self.rate_limit_rpm
            && rpm == 0
        {
            return Err(FerrumError::invalid_input(
                "rate_limit_rpm must be > 0 when configured",
            ));
        }

        // Fail-closed security policy: non-loopback network exposure requires BOTH auth and quotas.
        if !is_loopback_host(&self.host)
            && (self.api_key.is_none() || self.rate_limit_rpm.is_none())
        {
            return Err(FerrumError::invalid_input(format!(
                "refusing to bind non-loopback host {:?} without BOTH --api-key and --rate-limit-rpm (use 127.0.0.1 for local-only access)",
                self.host
            )));
        }

        Ok(())
    }

    /// Parses `(host, port)` into a `SocketAddr` (mapping `"localhost"` -> `127.0.0.1`).
    pub fn bind_addr(&self) -> Result<SocketAddr> {
        let host_norm = if self.host.eq_ignore_ascii_case("localhost") {
            "127.0.0.1"
        } else {
            self.host.as_str()
        };
        let ip: IpAddr = host_norm.parse().map_err(|err| {
            FerrumError::invalid_input(format!(
                "invalid bind host {:?}: {err} (expected IPv4, IPv6, or \"localhost\")",
                self.host
            ))
        })?;
        Ok(SocketAddr::new(ip, self.port))
    }

    /// Returns `true` if `requested` matches `model_id` or any configured `model_aliases`.
    pub fn accepts_model(&self, requested: &str) -> bool {
        requested == self.model_id || self.model_aliases.iter().any(|alias| alias == requested)
    }

    /// Returns all unique advertised model names (`model_id` + `model_aliases`).
    pub fn advertised_models(&self) -> Vec<String> {
        let mut names = vec![self.model_id.clone()];
        for alias in &self.model_aliases {
            if !names.contains(alias) {
                names.push(alias.clone());
            }
        }
        names
    }

    /// Returns per-request deadline as a [`Duration`].
    pub fn request_timeout(&self) -> Duration {
        Duration::from_secs(self.request_timeout_secs)
    }
}

/// Returns `true` strictly for loopback hosts (`127.x.x.x`, `::1`, or `"localhost"`).
pub fn is_loopback_host(host: &str) -> bool {
    let trimmed = host.trim();
    if trimmed.eq_ignore_ascii_case("localhost") {
        return true;
    }
    trimmed.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_is_loopback_and_valid() {
        let cfg = ServerConfig::default();
        assert!(is_loopback_host(&cfg.host));
        assert!(!cfg.log_prompts);
        assert!(cfg.validate().is_ok());
        assert!(cfg.accepts_model("ferrum-local"));
    }

    #[test]
    fn refuses_non_loopback_bind_without_auth_and_rate_limit() {
        let mut cfg = ServerConfig {
            host: "0.0.0.0".to_string(),
            ..ServerConfig::default()
        };
        assert!(cfg.validate().is_err());

        cfg.api_key = Some("secret-key".to_string());
        assert!(cfg.validate().is_err(), "still missing rate_limit_rpm");

        cfg.rate_limit_rpm = Some(60);
        assert!(
            cfg.validate().is_ok(),
            "remote bind allowed once both auth and rate limit are set"
        );
    }
}
