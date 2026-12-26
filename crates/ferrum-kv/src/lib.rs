#![forbid(unsafe_code)]
//! Paged Key-Value (KV) cache control plane, memory/fragmentation model, block allocator,
//! copy-on-write block tables, and tenant-scoped prefix cache for FERRUM (Phase P05).
//!
//! This crate is 100% safe Rust (`#![forbid(unsafe_code)]`). Hardware synchronization
//! hooks (such as CUDA events for GPU event-safe block reclamation) are injected via
//! small traits so CPU builds, deterministic unit/property tests, and live GPU pools
//! share one audited control plane.

pub mod allocator;
pub mod memory;
pub mod prefix_cache;

pub use allocator::{
    AllocatorStats, AppendPlan, BlockAllocator, BlockGeneration, BlockHandle, BlockId, BlockTable,
    CompletionFence, CowCopyAction, ImmediateFence, ManualFence, ReleaseOutcome, SharedFence,
};
pub use memory::{
    ContiguousFreeSegment, ContiguousSlabSimulator, DEFAULT_KV_BLOCK_SIZE, FragmentationComparison,
    KvCacheGeometry, KvMemoryBudget,
};
pub use prefix_cache::{
    PagedKvManager, PrefixBlockKey, PrefixCacheMetrics, PrefixMatchResult, PrefixNamespace,
};
