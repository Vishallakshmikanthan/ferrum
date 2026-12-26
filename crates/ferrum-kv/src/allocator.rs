//! Paged KV cache physical block allocator, logical-to-physical block tables,
//! generation IDs, reference counts, event-safe reclamation, copy-on-write (CoW),
//! and rollback support.
//!
//! All control-plane logic here is 100% safe Rust (`#![forbid(unsafe_code)]`).

use std::collections::VecDeque;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use ferrum_core::{FerrumError, Result};
use serde::{Deserialize, Serialize};

/// Typed physical KV block identifier (`0..num_blocks`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct BlockId(pub u32);

impl BlockId {
    /// Converts this block ID to `usize` for slice indexing.
    pub fn as_usize(self) -> usize {
        self.0 as usize
    }

    /// Returns the raw `u32` block ID for GPU block-table uploads.
    pub fn as_u32(self) -> u32 {
        self.0
    }
}

/// Strictly monotonic per-slot generation ID preventing ABA stale-handle and double-free bugs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct BlockGeneration(pub u64);

/// Capability handle pairing a physical [`BlockId`] with the exact [`BlockGeneration`]
/// active when the block was allocated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BlockHandle {
    /// Physical pool slot index.
    pub block_id: BlockId,
    /// Generation active at allocation time.
    pub generation: BlockGeneration,
}

/// Hardware-independent synchronization fence guarding asynchronous block reclamation.
///
/// On CUDA, `ferrum-engine` implements this trait with a real `CudaEvent` (`cuEventQuery` /
/// `cuEventSynchronize`). On CPU and in deterministic tests, [`ImmediateFence`] or
/// [`ManualFence`] implements it with zero `unsafe` code.
pub trait CompletionFence: Send + Sync + fmt::Debug {
    /// Non-blocking completion check (`true` when all GPU/async readers of the block finished).
    fn is_complete(&self) -> Result<bool>;

    /// Blocks until completion (used only during forced eviction or pool shutdown).
    fn wait(&self) -> Result<()>;
}

/// Reference-counted completion fence shared across all blocks freed by one sequence step.
pub type SharedFence = Arc<dyn CompletionFence>;

/// Always-complete fence for synchronous CPU execution.
#[derive(Debug, Default)]
pub struct ImmediateFence;

impl CompletionFence for ImmediateFence {
    fn is_complete(&self) -> Result<bool> {
        Ok(true)
    }

    fn wait(&self) -> Result<()> {
        Ok(())
    }
}

/// Controllable asynchronous fence for deterministic tests of event-safe reclamation.
#[derive(Debug, Default)]
pub struct ManualFence {
    complete: AtomicBool,
}

impl ManualFence {
    /// Creates an incomplete fence (`is_complete() == false` until [`ManualFence::signal`]).
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            complete: AtomicBool::new(false),
        })
    }

    /// Marks the simulated asynchronous GPU work as completed.
    pub fn signal(&self) {
        self.complete.store(true, Ordering::Release);
    }
}

impl CompletionFence for ManualFence {
    fn is_complete(&self) -> Result<bool> {
        Ok(self.complete.load(Ordering::Acquire))
    }

    fn wait(&self) -> Result<()> {
        if self.complete.load(Ordering::Acquire) {
            Ok(())
        } else {
            Err(FerrumError::Internal {
                message: "ManualFence::wait() called before signal() in single-threaded test"
                    .to_string(),
            })
        }
    }
}

/// Copy-on-Write action emitted when a sequence mutates a shared or sealed partial tail block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CowCopyAction {
    /// Source physical block containing the existing `valid_tokens` K/V prefix.
    pub src_block: BlockId,
    /// Newly allocated exclusive physical block that will receive the copy and new tokens.
    pub dst_block: BlockId,
    /// Exact number of valid token slots (`1..block_size`) to copy from `src_block` to `dst_block`.
    pub valid_tokens: usize,
}

/// Result of preparing a [`BlockTable`] to append `new_tokens` tokens.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AppendPlan {
    /// Token position where writing begins (`table.num_tokens()` before this append).
    pub start_pos: usize,
    /// Number of new tokens scheduled to be written.
    pub new_tokens: usize,
    /// Optional CoW copy that MUST execute before writing new tokens into the tail block.
    pub cow_copy: Option<CowCopyAction>,
    /// Newly allocated physical blocks appended beyond the previous logical block count.
    pub newly_allocated_blocks: Vec<BlockHandle>,
}

/// Outcome of releasing a [`BlockHandle`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReleaseOutcome {
    /// Block is still referenced by at least one other sequence (`remaining_refs >= 1`).
    StillReferenced {
        /// Remaining live reference count.
        remaining_refs: usize,
    },
    /// Last reference dropped and block is immediately idle in the free list.
    FreedImmediately,
    /// Last reference dropped, but block is quarantined until its completion fence signals.
    QuarantinedPendingReclaim,
    /// Last active reference dropped; sealed block remains resident in prefix cache LRU pool.
    RetainedInPrefixCache,
}

/// Logical-to-physical block mapping for one sequence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockTable {
    block_size: usize,
    num_tokens: usize,
    blocks: Vec<BlockHandle>,
}

impl BlockTable {
    /// Creates an empty block table for a sequence with `block_size` tokens per block.
    pub fn new(block_size: usize) -> Result<Self> {
        if block_size == 0 {
            return Err(FerrumError::InvalidShape {
                message: "BlockTable block_size must be > 0".to_string(),
            });
        }
        Ok(Self {
            block_size,
            num_tokens: 0,
            blocks: Vec::new(),
        })
    }

    /// Creates a block table pre-populated with `prefix_blocks` (each full with `block_size` tokens).
    pub fn from_full_blocks(block_size: usize, prefix_blocks: Vec<BlockHandle>) -> Result<Self> {
        if block_size == 0 {
            return Err(FerrumError::InvalidShape {
                message: "BlockTable block_size must be > 0".to_string(),
            });
        }
        let num_tokens =
            prefix_blocks
                .len()
                .checked_mul(block_size)
                .ok_or(FerrumError::Overflow {
                    context: "BlockTable prefix token count",
                })?;
        Ok(Self {
            block_size,
            num_tokens,
            blocks: prefix_blocks,
        })
    }

    /// Fixed tokens per physical block (`B`).
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// Current logical token count stored in this sequence.
    pub fn num_tokens(&self) -> usize {
        self.num_tokens
    }

    /// Number of logical blocks currently mapped (`ceil(num_tokens / block_size)`).
    pub fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    /// Number of completely full logical blocks (`num_tokens / block_size`).
    pub fn full_block_count(&self) -> usize {
        self.num_tokens / self.block_size
    }

    /// Number of valid tokens inside the final logical block (`0` if empty, `1..=block_size` otherwise).
    pub fn tail_block_valid_tokens(&self) -> usize {
        if self.num_tokens == 0 {
            0
        } else {
            let rem = self.num_tokens % self.block_size;
            if rem == 0 { self.block_size } else { rem }
        }
    }

    /// Borrows the slice of logical-to-physical [`BlockHandle`] entries.
    pub fn handles(&self) -> &[BlockHandle] {
        &self.blocks
    }

    /// Returns raw physical `u32` block IDs ordered by logical block index (for GPU upload).
    pub fn physical_block_ids(&self) -> Vec<u32> {
        self.blocks.iter().map(|h| h.block_id.as_u32()).collect()
    }

    /// Maps logical token position `pos` (`< num_tokens`) to `(physical_block_id, offset_in_block)`.
    pub fn slot_for_position(&self, pos: usize) -> Result<(BlockId, usize)> {
        if pos >= self.num_tokens {
            return Err(FerrumError::OutOfBounds {
                message: format!(
                    "token position {pos} out of bounds for BlockTable num_tokens={}",
                    self.num_tokens
                ),
            });
        }
        let logical_block = pos / self.block_size;
        let offset = pos % self.block_size;
        Ok((self.blocks[logical_block].block_id, offset))
    }

    /// Returns the flat physical slot index `physical_block_id * block_size + offset` for `pos`.
    pub fn flat_slot_for_position(&self, pos: usize) -> Result<usize> {
        let (block_id, offset) = self.slot_for_position(pos)?;
        block_id
            .as_usize()
            .checked_mul(self.block_size)
            .and_then(|v| v.checked_add(offset))
            .ok_or(FerrumError::Overflow {
                context: "BlockTable flat slot calculation",
            })
    }

    /// Drains all block handles out of this table and resets `num_tokens = 0`.
    pub(crate) fn drain_all(&mut self) -> Vec<BlockHandle> {
        self.num_tokens = 0;
        std::mem::take(&mut self.blocks)
    }

    /// Truncates `self` to `target_tokens`, returning any trailing block handles popped.
    pub(crate) fn truncate_and_take_trailing(
        &mut self,
        target_tokens: usize,
    ) -> Result<Vec<BlockHandle>> {
        if target_tokens > self.num_tokens {
            return Err(FerrumError::InvalidInput {
                message: format!(
                    "rollback target_tokens ({target_tokens}) exceeds current num_tokens ({})",
                    self.num_tokens
                ),
            });
        }
        let keep_blocks = if target_tokens == 0 {
            0
        } else {
            target_tokens.div_ceil(self.block_size)
        };
        let popped = self.blocks.split_off(keep_blocks);
        self.num_tokens = target_tokens;
        Ok(popped)
    }
}

/// Live accounting snapshot of [`BlockAllocator`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AllocatorStats {
    /// Total fixed physical blocks in the pool.
    pub total_blocks: usize,
    /// Blocks immediately ready in the free list.
    pub free_blocks: usize,
    /// Active blocks with `ref_count >= 1`.
    pub allocated_blocks: usize,
    /// Released blocks waiting for async GPU completion fences before reuse.
    pub pending_reclaim_blocks: usize,
    /// Sealed blocks at `ref_count == 0` held by the prefix cache LRU pool.
    pub cached_evictable_blocks: usize,
    /// Cumulative successful allocations.
    pub total_allocations: u64,
    /// Cumulative Copy-on-Write splits performed.
    pub total_cow_copies: u64,
    /// Cumulative blocks reclaimed from `PendingReclaim` into `Free`.
    pub total_reclaimed: u64,
}

#[derive(Debug)]
enum SlotState {
    Free,
    Allocated { ref_count: usize, sealed: bool },
    PendingReclaim { fence: SharedFence },
    CachedEvictable { fence: Option<SharedFence> },
}

#[derive(Debug)]
struct PhysicalBlockSlot {
    generation: BlockGeneration,
    state: SlotState,
}

/// Fixed-size physical KV block allocator enforcing generation IDs, reference counting,
/// event-safe asynchronous reclamation, Copy-on-Write, and atomic OOM rollback.
pub struct BlockAllocator {
    block_size: usize,
    slots: Vec<PhysicalBlockSlot>,
    free_list: VecDeque<BlockId>,
    pending_reclaim_queue: VecDeque<BlockHandle>,
    allocated_count: usize,
    cached_evictable_count: usize,
    total_allocations: u64,
    total_cow_copies: u64,
    total_reclaimed: u64,
}

impl fmt::Debug for BlockAllocator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BlockAllocator")
            .field("block_size", &self.block_size)
            .field("stats", &self.stats())
            .finish()
    }
}

impl BlockAllocator {
    /// Creates a new physical block pool containing `num_blocks` blocks of `block_size` tokens.
    pub fn new(num_blocks: usize, block_size: usize) -> Result<Self> {
        if num_blocks == 0 {
            return Err(FerrumError::InvalidShape {
                message: "BlockAllocator num_blocks must be > 0".to_string(),
            });
        }
        if block_size == 0 {
            return Err(FerrumError::InvalidShape {
                message: "BlockAllocator block_size must be > 0".to_string(),
            });
        }
        let max_id = u32::try_from(num_blocks).map_err(|_| FerrumError::Overflow {
            context: "BlockAllocator num_blocks u32 conversion",
        })?;

        let mut slots = Vec::with_capacity(num_blocks);
        let mut free_list = VecDeque::with_capacity(num_blocks);
        for id in 0..max_id {
            slots.push(PhysicalBlockSlot {
                generation: BlockGeneration(0),
                state: SlotState::Free,
            });
            free_list.push_back(BlockId(id));
        }

        Ok(Self {
            block_size,
            slots,
            free_list,
            pending_reclaim_queue: VecDeque::new(),
            allocated_count: 0,
            cached_evictable_count: 0,
            total_allocations: 0,
            total_cow_copies: 0,
            total_reclaimed: 0,
        })
    }

    /// Tokens stored per physical block (`B`).
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// Total physical blocks managed by this pool.
    pub fn total_blocks(&self) -> usize {
        self.slots.len()
    }

    /// Number of physical blocks currently ready in the free list.
    pub fn free_blocks(&self) -> usize {
        self.free_list.len()
    }

    /// Returns a live accounting snapshot obeying the conservation law:
    /// `free + allocated + pending_reclaim + cached_evictable == total_blocks`.
    pub fn stats(&self) -> AllocatorStats {
        AllocatorStats {
            total_blocks: self.slots.len(),
            free_blocks: self.free_list.len(),
            allocated_blocks: self.allocated_count,
            pending_reclaim_blocks: self.pending_reclaim_queue.len(),
            cached_evictable_blocks: self.cached_evictable_count,
            total_allocations: self.total_allocations,
            total_cow_copies: self.total_cow_copies,
            total_reclaimed: self.total_reclaimed,
        }
    }

    /// Polls all quarantined `PendingReclaim` fences without blocking and returns completed
    /// blocks to the free list.
    pub fn poll_reclaim(&mut self) -> Result<usize> {
        let mut reclaimed = 0usize;
        let mut still_pending = VecDeque::with_capacity(self.pending_reclaim_queue.len());

        while let Some(handle) = self.pending_reclaim_queue.pop_front() {
            let idx = handle.block_id.as_usize();
            let slot = &self.slots[idx];
            let ready = match &slot.state {
                SlotState::PendingReclaim { fence } if slot.generation == handle.generation => {
                    fence.is_complete()?
                }
                _ => {
                    return Err(FerrumError::Internal {
                        message: format!("pending_reclaim_queue invariant broken for {:?}", handle),
                    });
                }
            };

            if ready {
                self.slots[idx].state = SlotState::Free;
                self.free_list.push_back(handle.block_id);
                self.total_reclaimed += 1;
                reclaimed += 1;
            } else {
                still_pending.push_back(handle);
            }
        }

        self.pending_reclaim_queue = still_pending;
        Ok(reclaimed)
    }

    /// Synchronously waits on all pending reclamation fences and recycles them into the free list.
    pub fn wait_and_reclaim_all(&mut self) -> Result<usize> {
        let mut reclaimed = 0usize;
        while let Some(handle) = self.pending_reclaim_queue.pop_front() {
            let idx = handle.block_id.as_usize();
            let fence = match &self.slots[idx].state {
                SlotState::PendingReclaim { fence }
                    if self.slots[idx].generation == handle.generation =>
                {
                    Arc::clone(fence)
                }
                _ => {
                    return Err(FerrumError::Internal {
                        message: format!("wait_and_reclaim_all invariant broken for {:?}", handle),
                    });
                }
            };
            fence.wait()?;
            self.slots[idx].state = SlotState::Free;
            self.free_list.push_back(handle.block_id);
            self.total_reclaimed += 1;
            reclaimed += 1;
        }
        Ok(reclaimed)
    }

    /// Allocates one exclusive physical block (`ref_count = 1`, `sealed = false`), bumping
    /// its monotonic generation ID. Automatically polls pending fences first.
    pub fn allocate_block(&mut self) -> Result<BlockHandle> {
        let _ = self.poll_reclaim()?;
        let Some(block_id) = self.free_list.pop_front() else {
            return Err(FerrumError::OutOfBounds {
                message: format!(
                    "KV block pool exhausted: 0 free blocks (allocated={}, pending_reclaim={}, cached_evictable={}, total={})",
                    self.allocated_count,
                    self.pending_reclaim_queue.len(),
                    self.cached_evictable_count,
                    self.slots.len()
                ),
            });
        };

        let slot = &mut self.slots[block_id.as_usize()];
        let next_gen = slot
            .generation
            .0
            .checked_add(1)
            .ok_or(FerrumError::Overflow {
                context: "BlockGeneration counter",
            })?;
        slot.generation = BlockGeneration(next_gen);
        slot.state = SlotState::Allocated {
            ref_count: 1,
            sealed: false,
        };
        self.allocated_count += 1;
        self.total_allocations += 1;

        Ok(BlockHandle {
            block_id,
            generation: slot.generation,
        })
    }

    /// Increments the reference count of a live allocated block handle.
    pub fn share_block(&mut self, handle: BlockHandle) -> Result<BlockHandle> {
        let slot = self.validate_allocated_slot_mut(handle, "share_block")?;
        if let SlotState::Allocated {
            ref mut ref_count, ..
        } = slot.state
        {
            *ref_count = ref_count.checked_add(1).ok_or(FerrumError::Overflow {
                context: "block ref_count increment",
            })?;
        }
        Ok(handle)
    }

    /// Marks an active full block immutable (`sealed = true`) so it can never be mutated in place.
    pub fn seal_block(&mut self, handle: BlockHandle) -> Result<()> {
        let slot = self.validate_allocated_slot_mut(handle, "seal_block")?;
        if let SlotState::Allocated { ref mut sealed, .. } = slot.state {
            *sealed = true;
        }
        Ok(())
    }

    /// Returns `(ref_count, sealed)` for a validated active [`BlockHandle`].
    pub fn inspect_allocated(&self, handle: BlockHandle) -> Result<(usize, bool)> {
        let slot = self.validate_slot(handle, "inspect_allocated")?;
        match slot.state {
            SlotState::Allocated { ref_count, sealed } => Ok((ref_count, sealed)),
            _ => Err(FerrumError::invalid_input(format!(
                "inspect_allocated: {:?} is not in Allocated state",
                handle
            ))),
        }
    }

    /// Returns `true` if `handle` matches the current live generation in either
    /// `Allocated` or `CachedEvictable` state.
    pub fn is_handle_resident(&self, handle: BlockHandle) -> bool {
        let idx = handle.block_id.as_usize();
        if idx >= self.slots.len() {
            return false;
        }
        let slot = &self.slots[idx];
        slot.generation == handle.generation
            && matches!(
                slot.state,
                SlotState::Allocated { .. } | SlotState::CachedEvictable { .. }
            )
    }

    /// Releases one reference to `handle`. When `ref_count` reaches `0`, either recycles the
    /// block immediately (if `fence` is `None` or already complete) or quarantines it in
    /// `PendingReclaim` until `fence.is_complete()` becomes `true`.
    pub fn release_block(
        &mut self,
        handle: BlockHandle,
        fence: Option<SharedFence>,
    ) -> Result<ReleaseOutcome> {
        let idx = self.validate_allocated_index(handle, "release_block")?;
        let remaining = match &mut self.slots[idx].state {
            SlotState::Allocated { ref_count, .. } => {
                *ref_count -= 1;
                *ref_count
            }
            _ => unreachable!("validated Allocated state above"),
        };

        if remaining > 0 {
            return Ok(ReleaseOutcome::StillReferenced {
                remaining_refs: remaining,
            });
        }

        self.allocated_count -= 1;
        if let Some(f) = fence
            && !f.is_complete()?
        {
            self.slots[idx].state = SlotState::PendingReclaim { fence: f };
            self.pending_reclaim_queue.push_back(handle);
            return Ok(ReleaseOutcome::QuarantinedPendingReclaim);
        }

        self.slots[idx].state = SlotState::Free;
        self.free_list.push_back(handle.block_id);
        Ok(ReleaseOutcome::FreedImmediately)
    }

    /// Releases one reference to a **sealed** block that is indexed in the prefix cache.
    ///
    /// When `ref_count` drops from `1 -> 0`, the block moves into `CachedEvictable` rather
    /// than `Free` so subsequent matching prompts can revive it in $O(1)$ without recompute.
    pub fn release_to_prefix_cache(
        &mut self,
        handle: BlockHandle,
        fence: Option<SharedFence>,
    ) -> Result<ReleaseOutcome> {
        let idx = self.validate_allocated_index(handle, "release_to_prefix_cache")?;
        let (remaining, is_sealed) = match &mut self.slots[idx].state {
            SlotState::Allocated { ref_count, sealed } => {
                if !*sealed {
                    return Err(FerrumError::invalid_input(format!(
                        "release_to_prefix_cache requires a sealed block, got unsealed {:?}",
                        handle
                    )));
                }
                *ref_count -= 1;
                (*ref_count, *sealed)
            }
            _ => unreachable!("validated Allocated state above"),
        };
        debug_assert!(is_sealed);

        if remaining > 0 {
            return Ok(ReleaseOutcome::StillReferenced {
                remaining_refs: remaining,
            });
        }

        self.allocated_count -= 1;
        self.cached_evictable_count += 1;
        let stored_fence = match fence {
            Some(f) if !f.is_complete()? => Some(f),
            _ => None,
        };
        self.slots[idx].state = SlotState::CachedEvictable {
            fence: stored_fence,
        };
        Ok(ReleaseOutcome::RetainedInPrefixCache)
    }

    /// Acquires a reference to a sealed prefix-cached block (either reviving a `CachedEvictable`
    /// block back to `Allocated { ref_count: 1, sealed: true }` or incrementing `ref_count`
    /// if already active).
    pub fn acquire_cached_block(&mut self, handle: BlockHandle) -> Result<BlockHandle> {
        let idx = handle.block_id.as_usize();
        if idx >= self.slots.len() {
            return Err(FerrumError::OutOfBounds {
                message: format!("acquire_cached_block: {:?} out of range", handle.block_id),
            });
        }
        let slot = &mut self.slots[idx];
        if slot.generation != handle.generation {
            return Err(FerrumError::invalid_input(format!(
                "acquire_cached_block: stale generation for {:?} (current={:?})",
                handle, slot.generation
            )));
        }

        match &mut slot.state {
            SlotState::CachedEvictable { .. } => {
                slot.state = SlotState::Allocated {
                    ref_count: 1,
                    sealed: true,
                };
                self.cached_evictable_count -= 1;
                self.allocated_count += 1;
                Ok(handle)
            }
            SlotState::Allocated {
                ref_count,
                sealed: true,
            } => {
                *ref_count = ref_count.checked_add(1).ok_or(FerrumError::Overflow {
                    context: "cached block ref_count increment",
                })?;
                Ok(handle)
            }
            _ => Err(FerrumError::invalid_input(format!(
                "acquire_cached_block: {:?} is neither CachedEvictable nor sealed Allocated",
                handle
            ))),
        }
    }

    /// Evicts a `CachedEvictable` block back into the free list after verifying its fence.
    ///
    /// Returns `Ok(true)` if evicted into `Free`, or `Ok(false)` if `wait_if_pending == false`
    /// and the block's GPU completion fence has not completed yet.
    pub fn evict_cached_block(
        &mut self,
        handle: BlockHandle,
        wait_if_pending: bool,
    ) -> Result<bool> {
        let idx = handle.block_id.as_usize();
        if idx >= self.slots.len() {
            return Err(FerrumError::OutOfBounds {
                message: format!("evict_cached_block: {:?} out of range", handle.block_id),
            });
        }
        if self.slots[idx].generation != handle.generation {
            return Err(FerrumError::invalid_input(format!(
                "evict_cached_block: stale generation for {:?} (current={:?})",
                handle, self.slots[idx].generation
            )));
        }

        let fence = match &self.slots[idx].state {
            SlotState::CachedEvictable { fence } => fence.clone(),
            _ => {
                return Err(FerrumError::invalid_input(format!(
                    "evict_cached_block: {:?} is not in CachedEvictable state",
                    handle
                )));
            }
        };

        if let Some(f) = fence
            && !f.is_complete()?
        {
            if !wait_if_pending {
                return Ok(false);
            }
            f.wait()?;
        }

        self.slots[idx].state = SlotState::Free;
        self.cached_evictable_count -= 1;
        self.free_list.push_back(handle.block_id);
        Ok(true)
    }

    /// Computes how many fresh free blocks [`BlockAllocator::append_tokens_plan`] requires
    /// for appending `new_tokens` to `table` (including any CoW split block).
    pub fn blocks_required_for_append(
        &self,
        table: &BlockTable,
        new_tokens: usize,
    ) -> Result<usize> {
        if table.block_size != self.block_size {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "BlockTable block_size ({}) does not match allocator block_size ({})",
                    table.block_size, self.block_size
                ),
            });
        }
        if new_tokens == 0 {
            return Ok(0);
        }

        let new_total = table
            .num_tokens
            .checked_add(new_tokens)
            .ok_or(FerrumError::Overflow {
                context: "BlockTable append token count",
            })?;
        let needed_logical_blocks = new_total.div_ceil(self.block_size);
        let extra_blocks = needed_logical_blocks.saturating_sub(table.blocks.len());

        let tail_offset = table.num_tokens % self.block_size;
        let needs_cow = if tail_offset > 0 {
            let tail = *table.blocks.last().ok_or_else(|| FerrumError::Internal {
                message: "non-empty BlockTable missing tail handle".to_string(),
            })?;
            let (ref_count, sealed) = self.inspect_allocated(tail)?;
            ref_count > 1 || sealed
        } else {
            false
        };

        extra_blocks
            .checked_add(usize::from(needs_cow))
            .ok_or(FerrumError::Overflow {
                context: "blocks_required_for_append",
            })
    }

    /// Atomically prepares `table` to append `new_tokens`, performing Copy-on-Write if the
    /// partial tail block is shared (`ref_count > 1`) or immutable (`sealed`), and allocating
    /// any additional physical blocks needed.
    ///
    /// **Atomicity invariant**: If the pool lacks enough free blocks (after polling completed
    /// fences), returns `Err(FerrumError::OutOfBounds)` without modifying `table` or leaking
    /// any blocks.
    pub fn append_tokens_plan(
        &mut self,
        table: &mut BlockTable,
        new_tokens: usize,
    ) -> Result<AppendPlan> {
        let (plan, retired_tail) = self.append_tokens_plan_deferred(table, new_tokens)?;
        if let Some(old_tail) = retired_tail {
            let _ = self.release_block(old_tail, None)?;
        }
        Ok(plan)
    }

    /// Like [`BlockAllocator::append_tokens_plan`], but returns any CoW-retired old tail
    /// handle instead of releasing it directly so [`crate::PagedKvManager`] can retain
    /// prefix-cached sealed blocks in its LRU pool.
    pub(crate) fn append_tokens_plan_deferred(
        &mut self,
        table: &mut BlockTable,
        new_tokens: usize,
    ) -> Result<(AppendPlan, Option<BlockHandle>)> {
        if table.block_size != self.block_size {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "BlockTable block_size ({}) does not match allocator block_size ({})",
                    table.block_size, self.block_size
                ),
            });
        }
        let start_pos = table.num_tokens;
        if new_tokens == 0 {
            return Ok((
                AppendPlan {
                    start_pos,
                    new_tokens: 0,
                    cow_copy: None,
                    newly_allocated_blocks: Vec::new(),
                },
                None,
            ));
        }

        let _ = self.poll_reclaim()?;
        let total_needed = self.blocks_required_for_append(table, new_tokens)?;
        if self.free_list.len() < total_needed {
            return Err(FerrumError::OutOfBounds {
                message: format!(
                    "KV pool OOM: append of {new_tokens} tokens needs {total_needed} free blocks, only {} free (pending_reclaim={}, cached_evictable={})",
                    self.free_list.len(),
                    self.pending_reclaim_queue.len(),
                    self.cached_evictable_count
                ),
            });
        }

        let mut cow_copy = None;
        let mut retired_tail: Option<BlockHandle> = None;
        let tail_offset = table.num_tokens % self.block_size;
        if tail_offset > 0 {
            let tail_handle = *table.blocks.last().expect("validated in blocks_required");
            let (ref_count, sealed) = self.inspect_allocated(tail_handle)?;
            if ref_count > 1 || sealed {
                let dst_handle = self.allocate_block()?;
                *table.blocks.last_mut().expect("tail exists") = dst_handle;
                self.total_cow_copies += 1;
                retired_tail = Some(tail_handle);
                cow_copy = Some(CowCopyAction {
                    src_block: tail_handle.block_id,
                    dst_block: dst_handle.block_id,
                    valid_tokens: tail_offset,
                });
            }
        }

        let new_total = table.num_tokens + new_tokens;
        let target_logical_blocks = new_total.div_ceil(self.block_size);
        let extra_blocks = target_logical_blocks - table.blocks.len();
        let mut newly_allocated_blocks = Vec::with_capacity(extra_blocks);
        for _ in 0..extra_blocks {
            let handle = self.allocate_block()?;
            table.blocks.push(handle);
            newly_allocated_blocks.push(handle);
        }

        table.num_tokens = new_total;
        Ok((
            AppendPlan {
                start_pos,
                new_tokens,
                cow_copy,
                newly_allocated_blocks,
            },
            retired_tail,
        ))
    }

    /// Zero-copy forks `src` into a new independent [`BlockTable`] by incrementing
    /// `ref_count` on every block in `src`. Subsequent writes to a shared partial tail
    /// block automatically trigger Copy-on-Write.
    pub fn fork_table(&mut self, src: &BlockTable) -> Result<BlockTable> {
        if src.block_size != self.block_size {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "fork_table block_size mismatch: table={} vs allocator={}",
                    src.block_size, self.block_size
                ),
            });
        }
        // Validate every handle before mutating any refcount (all-or-nothing).
        for &handle in &src.blocks {
            let _ = self.inspect_allocated(handle)?;
        }
        for &handle in &src.blocks {
            let _ = self.share_block(handle)?;
        }
        Ok(src.clone())
    }

    /// Rolls `table` back to `target_tokens` (`<= table.num_tokens()`), releasing any
    /// trailing blocks past `ceil(target_tokens / block_size)` guarded by `fence`.
    ///
    /// Returns the number of blocks released.
    pub fn rollback_table(
        &mut self,
        table: &mut BlockTable,
        target_tokens: usize,
        fence: Option<SharedFence>,
    ) -> Result<usize> {
        if table.block_size != self.block_size {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "rollback_table block_size mismatch: table={} vs allocator={}",
                    table.block_size, self.block_size
                ),
            });
        }
        if target_tokens > table.num_tokens {
            return Err(FerrumError::InvalidInput {
                message: format!(
                    "rollback_table target_tokens ({target_tokens}) exceeds current num_tokens ({})",
                    table.num_tokens
                ),
            });
        }

        let keep_blocks = if target_tokens == 0 {
            0
        } else {
            target_tokens.div_ceil(self.block_size)
        };
        let mut released = 0usize;
        while table.blocks.len() > keep_blocks {
            let handle = table.blocks.pop().expect("len > keep_blocks");
            let _ = self.release_block(handle, fence.clone())?;
            released += 1;
        }
        table.num_tokens = target_tokens;
        Ok(released)
    }

    /// Releases every block owned by `table` guarded by `fence`, resetting `table` to empty.
    pub fn free_table(
        &mut self,
        table: &mut BlockTable,
        fence: Option<SharedFence>,
    ) -> Result<usize> {
        self.rollback_table(table, 0, fence)
    }

    /// Verifies every internal allocator invariant (block conservation, uniqueness in queues,
    /// non-zero refcounts in `Allocated`, matching generations in pending queue).
    pub fn assert_invariants(&self) -> Result<()> {
        let total = self.slots.len();
        let mut seen_free = 0usize;
        let mut seen_alloc = 0usize;
        let mut seen_pending = 0usize;
        let mut seen_cached = 0usize;

        for (idx, slot) in self.slots.iter().enumerate() {
            match &slot.state {
                SlotState::Free => seen_free += 1,
                SlotState::Allocated { ref_count, .. } => {
                    if *ref_count == 0 {
                        return Err(FerrumError::Internal {
                            message: format!("slot {idx} is Allocated with ref_count == 0"),
                        });
                    }
                    if slot.generation.0 == 0 {
                        return Err(FerrumError::Internal {
                            message: format!("slot {idx} is Allocated with generation == 0"),
                        });
                    }
                    seen_alloc += 1;
                }
                SlotState::PendingReclaim { .. } => seen_pending += 1,
                SlotState::CachedEvictable { .. } => seen_cached += 1,
            }
        }

        if seen_free != self.free_list.len()
            || seen_alloc != self.allocated_count
            || seen_pending != self.pending_reclaim_queue.len()
            || seen_cached != self.cached_evictable_count
            || seen_free + seen_alloc + seen_pending + seen_cached != total
        {
            return Err(FerrumError::Internal {
                message: format!(
                    "allocator conservation invariant violated: slots(free={seen_free}, alloc={seen_alloc}, pending={seen_pending}, cached={seen_cached}) vs counters({:?})",
                    self.stats()
                ),
            });
        }

        // Verify every free_list entry is distinct and genuinely Free.
        let mut free_bitmap = vec![false; total];
        for &bid in &self.free_list {
            let idx = bid.as_usize();
            if idx >= total || free_bitmap[idx] || !matches!(self.slots[idx].state, SlotState::Free)
            {
                return Err(FerrumError::Internal {
                    message: format!("corrupt free_list entry {:?}", bid),
                });
            }
            free_bitmap[idx] = true;
        }

        // Verify every pending_reclaim entry is distinct, PendingReclaim, and generation-matched.
        let mut pending_bitmap = vec![false; total];
        for &handle in &self.pending_reclaim_queue {
            let idx = handle.block_id.as_usize();
            if idx >= total
                || pending_bitmap[idx]
                || self.slots[idx].generation != handle.generation
                || !matches!(self.slots[idx].state, SlotState::PendingReclaim { .. })
            {
                return Err(FerrumError::Internal {
                    message: format!("corrupt pending_reclaim_queue entry {:?}", handle),
                });
            }
            pending_bitmap[idx] = true;
        }

        Ok(())
    }

    fn validate_slot(&self, handle: BlockHandle, op: &str) -> Result<&PhysicalBlockSlot> {
        let idx = handle.block_id.as_usize();
        if idx >= self.slots.len() {
            return Err(FerrumError::OutOfBounds {
                message: format!(
                    "{op}: {:?} out of bounds for pool size {}",
                    handle.block_id,
                    self.slots.len()
                ),
            });
        }
        let slot = &self.slots[idx];
        if slot.generation != handle.generation {
            return Err(FerrumError::invalid_input(format!(
                "{op}: stale generation handle {:?} (current slot generation={:?})",
                handle, slot.generation
            )));
        }
        Ok(slot)
    }

    fn validate_allocated_index(&self, handle: BlockHandle, op: &str) -> Result<usize> {
        let slot = self.validate_slot(handle, op)?;
        if !matches!(slot.state, SlotState::Allocated { .. }) {
            return Err(FerrumError::invalid_input(format!(
                "{op}: double-free or invalid state for {:?}",
                handle
            )));
        }
        Ok(handle.block_id.as_usize())
    }

    fn validate_allocated_slot_mut(
        &mut self,
        handle: BlockHandle,
        op: &str,
    ) -> Result<&mut PhysicalBlockSlot> {
        let idx = self.validate_allocated_index(handle, op)?;
        Ok(&mut self.slots[idx])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic SplitMix64 PRNG for reproducible property testing (zero external deps).
    struct SplitMix64(u64);

    impl SplitMix64 {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn gen_range(&mut self, upper: usize) -> usize {
            (self.next_u64() as usize) % upper
        }
    }

    #[test]
    fn rejects_double_free_and_aba_stale_generation_handles() {
        let mut alloc = BlockAllocator::new(2, 4).expect("alloc");
        let h1 = alloc.allocate_block().expect("h1");
        assert_eq!(h1.generation, BlockGeneration(1));

        // Release once -> succeeds immediately.
        assert_eq!(
            alloc.release_block(h1, None).expect("release"),
            ReleaseOutcome::FreedImmediately
        );
        // Second release with same handle -> MUST fail as double-free!
        assert!(alloc.release_block(h1, None).is_err());

        // Reallocate same physical block -> generation bumps to 2 (catches ABA).
        let h2 = alloc.allocate_block().expect("h2");
        let h3 = alloc.allocate_block().expect("h3");
        let reused = if h2.block_id == h1.block_id { h2 } else { h3 };
        assert_eq!(reused.block_id, h1.block_id);
        assert_eq!(reused.generation, BlockGeneration(2));

        // Attempting to release or share using stale `h1` (gen 1) MUST fail!
        assert!(alloc.release_block(h1, None).is_err());
        assert!(alloc.share_block(h1).is_err());
        assert!(alloc.seal_block(h1).is_err());

        alloc.release_block(h2, None).expect("release h2");
        alloc.release_block(h3, None).expect("release h3");
        alloc.assert_invariants().expect("invariants");
        assert_eq!(alloc.free_blocks(), 2);
    }

    #[test]
    fn event_safe_reclaim_quarantines_blocks_until_fence_signals() {
        let mut alloc = BlockAllocator::new(1, 4).expect("1-block pool");
        let h1 = alloc.allocate_block().expect("h1");
        let fence = ManualFence::new();

        let outcome = alloc
            .release_block(h1, Some(fence.clone()))
            .expect("quarantine");
        assert_eq!(outcome, ReleaseOutcome::QuarantinedPendingReclaim);
        assert_eq!(alloc.stats().free_blocks, 0);
        assert_eq!(alloc.stats().pending_reclaim_blocks, 1);

        // Pool MUST refuse allocation while GPU fence is incomplete!
        assert!(matches!(
            alloc.allocate_block(),
            Err(FerrumError::OutOfBounds { .. })
        ));
        assert_eq!(alloc.poll_reclaim().expect("poll"), 0);

        // Once GPU event completes, block returns to free list with bumped generation.
        fence.signal();
        let h2 = alloc.allocate_block().expect("reclaimed");
        assert_eq!(h2.block_id, h1.block_id);
        assert_eq!(h2.generation, BlockGeneration(2));
        assert_eq!(alloc.stats().total_reclaimed, 1);

        alloc.release_block(h2, None).expect("free");
        alloc.assert_invariants().expect("invariants");
    }

    #[test]
    fn cow_and_atomic_oom_rollback_preserve_sibling_and_pool_integrity() {
        let mut alloc = BlockAllocator::new(4, 4).expect("pool");
        let mut seq_a = BlockTable::new(4).expect("a");
        let plan_a = alloc.append_tokens_plan(&mut seq_a, 6).expect("6 tokens");
        assert_eq!(plan_a.cow_copy, None);
        assert_eq!(seq_a.num_blocks(), 2);
        alloc.seal_block(seq_a.handles()[0]).expect("seal full B0");

        // Fork seq_b -> shares both B0 (full) and B1 (partial, 2 valid tokens).
        let mut seq_b = alloc.fork_table(&seq_a).expect("fork");
        assert_eq!(alloc.free_blocks(), 2);

        // Appending 1 token to seq_a triggers CoW on B1 with valid_tokens == 2.
        let cow_plan = alloc.append_tokens_plan(&mut seq_a, 1).expect("cow append");
        let cow = cow_plan.cow_copy.expect("must emit CowCopyAction");
        assert_eq!(cow.src_block, seq_b.handles()[1].block_id);
        assert_eq!(cow.dst_block, seq_a.handles()[1].block_id);
        assert_ne!(cow.src_block, cow.dst_block);
        assert_eq!(cow.valid_tokens, 2);
        assert_eq!(alloc.stats().total_cow_copies, 1);
        assert_eq!(alloc.free_blocks(), 1);

        // Atomic OOM check: seq_b asking for 10 more tokens needs 3 extra blocks (only 1 free).
        let before_b = seq_b.clone();
        assert!(matches!(
            alloc.append_tokens_plan(&mut seq_b, 10),
            Err(FerrumError::OutOfBounds { .. })
        ));
        assert_eq!(seq_b, before_b, "OOM must leave BlockTable unchanged");
        assert_eq!(alloc.free_blocks(), 1, "OOM must leak zero blocks");

        // Rollback seq_a from 7 -> 3 tokens frees its private tail block cleanly.
        let freed = alloc.rollback_table(&mut seq_a, 3, None).expect("rollback");
        assert_eq!(freed, 1);
        assert_eq!(seq_a.num_tokens(), 3);
        assert_eq!(seq_a.num_blocks(), 1);
        assert_eq!(alloc.free_blocks(), 2);

        alloc.free_table(&mut seq_a, None).expect("free a");
        alloc.free_table(&mut seq_b, None).expect("free b");
        alloc.assert_invariants().expect("invariants");
        assert_eq!(alloc.free_blocks(), 4);
    }

    #[test]
    fn property_test_random_allocate_fork_cow_rollback_free_and_reclaim_sequences() {
        const BLOCK_SIZE: usize = 4;
        const NUM_BLOCKS: usize = 24;
        const STEPS: usize = 2_500;

        let mut rng = SplitMix64(0x5055_5035_F3BB_0002);
        let mut alloc = BlockAllocator::new(NUM_BLOCKS, BLOCK_SIZE).expect("pool");
        // Shadow physical KV store: `phys_tokens[block_id][slot] = token_value`
        let mut phys_tokens = vec![[0u32; BLOCK_SIZE]; NUM_BLOCKS];
        // Active sequences: `(BlockTable, shadow_expected_tokens)`
        let mut seqs: Vec<(BlockTable, Vec<u32>)> = Vec::new();
        let mut pending_fences: Vec<Arc<ManualFence>> = Vec::new();
        let mut next_tok: u32 = 1;

        for _step in 0..STEPS {
            let op = rng.gen_range(100);
            match op {
                // 0..24: Create a new sequence and append 1..10 tokens
                0..=23 if seqs.len() < 10 => {
                    let count = 1 + rng.gen_range(10);
                    let mut table = BlockTable::new(BLOCK_SIZE).expect("table");
                    if let Ok(plan) = alloc.append_tokens_plan(&mut table, count) {
                        assert!(plan.cow_copy.is_none());
                        let mut expected = Vec::with_capacity(count);
                        for i in 0..count {
                            let tok = next_tok;
                            next_tok += 1;
                            let (bid, off) = table.slot_for_position(i).expect("slot");
                            phys_tokens[bid.as_usize()][off] = tok;
                            expected.push(tok);
                        }
                        // Seal any full blocks (demonstrating immutability).
                        for b in 0..table.full_block_count() {
                            alloc.seal_block(table.handles()[b]).expect("seal");
                        }
                        seqs.push((table, expected));
                    }
                }
                // 24..49: Append 1..6 tokens to an existing sequence (exercising CoW!)
                24..=48 if !seqs.is_empty() => {
                    let idx = rng.gen_range(seqs.len());
                    let count = 1 + rng.gen_range(6);
                    let (ref mut table, ref mut expected) = seqs[idx];
                    let before_table = table.clone();
                    match alloc.append_tokens_plan(table, count) {
                        Ok(plan) => {
                            if let Some(cow) = plan.cow_copy {
                                for s in 0..cow.valid_tokens {
                                    phys_tokens[cow.dst_block.as_usize()][s] =
                                        phys_tokens[cow.src_block.as_usize()][s];
                                }
                            }
                            for i in 0..count {
                                let pos = plan.start_pos + i;
                                let tok = next_tok;
                                next_tok += 1;
                                let (bid, off) = table.slot_for_position(pos).expect("slot");
                                phys_tokens[bid.as_usize()][off] = tok;
                                expected.push(tok);
                            }
                            for b in 0..table.full_block_count() {
                                alloc.seal_block(table.handles()[b]).expect("seal");
                            }
                        }
                        Err(FerrumError::OutOfBounds { .. }) => {
                            assert_eq!(*table, before_table);
                        }
                        Err(other) => panic!("unexpected append error: {other}"),
                    }
                }
                // 49..67: Fork an existing sequence (shares both full and partial blocks!)
                49..=66 if !seqs.is_empty() && seqs.len() < 12 => {
                    let idx = rng.gen_range(seqs.len());
                    let forked = alloc.fork_table(&seqs[idx].0).expect("fork");
                    let expected = seqs[idx].1.clone();
                    seqs.push((forked, expected));
                }
                // 67..81: Rollback an existing sequence to a random shorter length
                67..=80 if !seqs.is_empty() => {
                    let idx = rng.gen_range(seqs.len());
                    let cur_len = seqs[idx].0.num_tokens();
                    let target = if cur_len == 0 {
                        0
                    } else {
                        rng.gen_range(cur_len + 1)
                    };
                    let fence: Option<SharedFence> = if rng.gen_range(2) == 0 {
                        let mf = ManualFence::new();
                        pending_fences.push(mf.clone());
                        Some(mf)
                    } else {
                        None
                    };
                    let (ref mut table, ref mut expected) = seqs[idx];
                    alloc
                        .rollback_table(table, target, fence)
                        .expect("rollback");
                    expected.truncate(target);
                }
                // 81..92: Free an entire sequence with optional async fence
                81..=91 if !seqs.is_empty() => {
                    let idx = rng.gen_range(seqs.len());
                    let (mut table, _) = seqs.swap_remove(idx);
                    let fence: Option<SharedFence> = if rng.gen_range(2) == 0 {
                        let mf = ManualFence::new();
                        pending_fences.push(mf.clone());
                        Some(mf)
                    } else {
                        None
                    };
                    alloc.free_table(&mut table, fence).expect("free_table");
                }
                // 92..100: Signal a random pending fence & poll reclamation
                _ => {
                    if !pending_fences.is_empty() {
                        let idx = rng.gen_range(pending_fences.len());
                        let mf = pending_fences.swap_remove(idx);
                        mf.signal();
                    }
                    let _ = alloc.poll_reclaim().expect("poll_reclaim");
                }
            }

            // Assert allocator invariants AND exact physical token integrity for EVERY sequence!
            alloc.assert_invariants().expect("step invariants");
            for (table, expected) in &seqs {
                assert_eq!(table.num_tokens(), expected.len());
                for (pos, &exp_tok) in expected.iter().enumerate() {
                    let (bid, off) = table.slot_for_position(pos).expect("valid pos");
                    assert_eq!(
                        phys_tokens[bid.as_usize()][off],
                        exp_tok,
                        "token mismatch at pos {pos}: shared block corrupted!"
                    );
                }
            }
        }

        // Clean shutdown: free every remaining sequence, signal all fences, verify ZERO leaks!
        for (mut table, _) in seqs.drain(..) {
            alloc.free_table(&mut table, None).expect("cleanup free");
        }
        for mf in pending_fences.drain(..) {
            mf.signal();
        }
        let _ = alloc.wait_and_reclaim_all().expect("reclaim all");
        alloc.assert_invariants().expect("final invariants");
        assert_eq!(alloc.free_blocks(), NUM_BLOCKS, "ZERO blocks may leak!");
        assert_eq!(alloc.stats().allocated_blocks, 0);
        assert_eq!(alloc.stats().pending_reclaim_blocks, 0);
        assert!(alloc.stats().total_cow_copies > 0, "must exercise CoW");
        assert!(
            alloc.stats().total_reclaimed > 0,
            "must exercise async reclaim"
        );
    }
}
