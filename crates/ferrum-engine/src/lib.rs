#![forbid(unsafe_code)]
//! Transformer forward pass, contiguous & paged KV caches, seeded sampling, and
//! autoregressive generation engine for FERRUM (Phases P03–P05).
//!
//! This crate contains **zero `unsafe` code** even when `--features cuda` is enabled:
//! all CUDA FFI stays quarantined inside `ferrum-cuda`.

pub mod forward_cpu;
#[cfg(feature = "cuda")]
pub mod forward_cuda;
pub mod generate;
pub mod kv_cache;
pub mod paged_kv;
pub mod quant_cpu;
#[cfg(feature = "cuda")]
pub mod quant_cuda;
pub mod sampling;
pub mod speculative;

pub use forward_cpu::{CpuQwen2Engine, ForwardTrace};
#[cfg(feature = "cuda")]
pub use forward_cuda::{CudaGraphStats, CudaOptimizationConfig, CudaQwen2Engine};
pub use generate::{
    BatchedPagedRunner, GenerationResult, GenerationTimings, PagedBackendRunner, PagedBatchEntry,
    PagedGenerationResult, Qwen2BackendRunner, StreamControl, TokenEvent, generate_tokens,
    generate_tokens_paged_streaming, generate_tokens_streaming,
};
pub use kv_cache::CpuKvCache;
#[cfg(feature = "cuda")]
pub use kv_cache::GpuKvCache;
pub use paged_kv::CpuPagedKvPool;
#[cfg(feature = "cuda")]
pub use paged_kv::{CudaEventFence, GpuPagedKvPool};
pub use quant_cpu::{
    PerplexityMetrics, QuantizedCpuQwen2Engine, QuantizedMemoryReport, QuantizedWeightConfig,
    evaluate_perplexity_from_logits,
};
#[cfg(feature = "cuda")]
pub use quant_cuda::QuantizedCudaQwen2Engine;
pub use sampling::{DeterministicRng, SamplingParams, StopReason, sample_next_token};
pub use speculative::{
    AdaptiveDraftConfig, AdaptiveDraftController, CpuSpecBackend, DraftLengthPolicy,
    QuantizedCpuSpecBackend, SpeculativeBackend, SpeculativeConfig, SpeculativeMode,
    SpeculativeResult, SpeculativeStats, compute_filtered_probs, generate_speculative,
    rejection_sample_step, sample_from_probs,
};
#[cfg(feature = "cuda")]
pub use speculative::{
    ContiguousCudaSpecBackend, PagedCudaSpecBackend, QuantizedPagedCudaSpecBackend,
};
