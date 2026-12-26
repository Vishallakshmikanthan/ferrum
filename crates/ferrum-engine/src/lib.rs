#![forbid(unsafe_code)]
//! Transformer forward pass, contiguous KV cache, seeded sampling, and autoregressive
//! generation engine for FERRUM (Phase P03).
//!
//! This crate contains **zero `unsafe` code** even when `--features cuda` is enabled:
//! all CUDA FFI stays quarantined inside `ferrum-cuda`.

pub mod forward_cpu;
#[cfg(feature = "cuda")]
pub mod forward_cuda;
pub mod generate;
pub mod kv_cache;
pub mod sampling;

pub use forward_cpu::{CpuQwen2Engine, ForwardTrace};
#[cfg(feature = "cuda")]
pub use forward_cuda::CudaQwen2Engine;
pub use generate::{
    GenerationResult, GenerationTimings, Qwen2BackendRunner, StreamControl, TokenEvent,
    generate_tokens, generate_tokens_streaming,
};
pub use kv_cache::CpuKvCache;
#[cfg(feature = "cuda")]
pub use kv_cache::GpuKvCache;
pub use sampling::{DeterministicRng, SamplingParams, StopReason, sample_next_token};
