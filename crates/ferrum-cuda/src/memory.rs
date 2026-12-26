//! RAII GPU device buffers, page-locked (pinned) host buffers, and an event-safe
//! VRAM memory pool with hard budget enforcement.

use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::fmt;
use std::marker::PhantomData;
use std::slice;
use std::sync::Arc;

use ferrum_core::{DType, FerrumError, Result};
use half::{bf16, f16};

use crate::context::{CudaContext, CudaEvent, CudaStream};
use crate::ffi::{CU_MEMHOSTALLOC_PORTABLE, CuDevicePtr};

/// Bucket alignment (256 bytes) matching NVIDIA global memory transaction alignment.
pub const POOL_BUCKET_ALIGNMENT: usize = 256;

/// RAII owning buffer in GPU VRAM (`CUdeviceptr`).
///
/// Guarantees checked byte lengths, zero-initialized or fully-copied allocation,
/// and deterministic `cuMemFree_v2` on `Drop` while keeping `Arc<CudaContext>` alive.
pub struct DeviceBuffer<T: Copy> {
    ptr: CuDevicePtr,
    len: usize,
    byte_len: usize,
    ctx: Arc<CudaContext>,
    _marker: PhantomData<T>,
}

// SAFETY: `CUdeviceptr` is a GPU virtual address owned exclusively by this buffer.
unsafe impl<T: Copy + Send> Send for DeviceBuffer<T> {}

impl<T: Copy> fmt::Debug for DeviceBuffer<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DeviceBuffer")
            .field("len", &self.len)
            .field("byte_len", &self.byte_len)
            .field("device_ordinal", &self.ctx.ordinal())
            .finish()
    }
}

impl<T: Copy> DeviceBuffer<T> {
    /// Allocates a zero-initialized GPU buffer of `len` elements on `stream`.
    ///
    /// Zeroes all bytes via `cuMemsetD8Async` so no uninitialized VRAM is exposed.
    pub fn alloc_zeros(ctx: Arc<CudaContext>, len: usize, stream: &CudaStream) -> Result<Self> {
        let byte_len = checked_element_bytes::<T>(len)?;
        ctx.make_current()?;
        let ptr = ctx.api().mem_alloc(byte_len)?;
        if byte_len > 0 {
            // SAFETY: `ptr` was just allocated with `byte_len` writable device bytes
            // on the active context, and `stream` is live.
            if let Err(err) = unsafe { ctx.api().memset_d8_async(ptr, 0, byte_len, stream.raw()) } {
                // SAFETY: `ptr` failed initialization before exposure; free it immediately.
                let _ = unsafe { ctx.api().mem_free(ptr) };
                return Err(err);
            }
        }
        Ok(Self {
            ptr,
            len,
            byte_len,
            ctx,
            _marker: PhantomData,
        })
    }

    /// Allocates a GPU buffer and copies `data` synchronously from pageable host memory.
    ///
    /// Synchronizes `stream` before returning so the caller's `&[T]` slice is safe to
    /// drop or reuse immediately after this call returns.
    pub fn from_host_slice(ctx: Arc<CudaContext>, data: &[T], stream: &CudaStream) -> Result<Self> {
        let byte_len = checked_element_bytes::<T>(data.len())?;
        ctx.make_current()?;
        let ptr = ctx.api().mem_alloc(byte_len)?;
        if byte_len > 0 {
            // SAFETY: `ptr` has `byte_len` allocated device bytes, `data.as_ptr()` has
            // `byte_len` readable host bytes, and we synchronize `stream` right below
            // before returning so `data` stays alive for the entire H2D transfer.
            let copy_res = unsafe {
                ctx.api()
                    .memcpy_htod_async(ptr, data.as_ptr().cast(), byte_len, stream.raw())
            };
            if let Err(err) = copy_res {
                // SAFETY: Transfer failed; free freshly allocated device pointer.
                let _ = unsafe { ctx.api().mem_free(ptr) };
                return Err(err);
            }
            if let Err(err) = stream.synchronize() {
                // SAFETY: Stream sync failed; free freshly allocated device pointer.
                let _ = unsafe { ctx.api().mem_free(ptr) };
                return Err(err);
            }
        }
        Ok(Self {
            ptr,
            len: data.len(),
            byte_len,
            ctx,
            _marker: PhantomData,
        })
    }

    /// Copies the first `count` elements from GPU VRAM back into a newly allocated host `Vec<T>`.
    ///
    /// Synchronizes `stream` before returning so every copied element is complete.
    pub fn copy_prefix_to_host_vec(&self, count: usize, stream: &CudaStream) -> Result<Vec<T>>
    where
        T: Default,
    {
        if count > self.len {
            return Err(FerrumError::OutOfBounds {
                message: format!(
                    "copy_prefix_to_host_vec count ({count}) exceeds device buffer len ({})",
                    self.len
                ),
            });
        }
        let mut out = vec![T::default(); count];
        let copy_bytes = checked_element_bytes::<T>(count)?;
        if copy_bytes > 0 {
            self.ctx.make_current()?;
            // SAFETY: `out` has `copy_bytes` writable host bytes and `self.ptr` has at least
            // `copy_bytes <= self.byte_len` readable device bytes; we sync `stream` immediately.
            unsafe {
                self.ctx.api().memcpy_dtoh_async(
                    out.as_mut_ptr().cast(),
                    self.ptr,
                    copy_bytes,
                    stream.raw(),
                )?;
            }
            stream.synchronize()?;
        }
        Ok(out)
    }

    /// Copies all elements from GPU VRAM back into a newly allocated host `Vec<T>`.
    ///
    /// Synchronizes `stream` before returning so every element is completely written.
    pub fn copy_to_host_vec(&self, stream: &CudaStream) -> Result<Vec<T>>
    where
        T: Default,
    {
        self.copy_prefix_to_host_vec(self.len, stream)
    }

    /// Enqueues a true asynchronous H2D DMA transfer of `count` elements (`0..count`) from a
    /// [`PinnedHostBuffer`] into the prefix of this fixed-address device buffer.
    ///
    /// Performs **zero allocations** and **zero host stream synchronization** (recording a
    /// completion fence on `src` so host writes wait cleanly before overwriting `src`).
    pub fn copy_prefix_from_pinned_async(
        &mut self,
        src: &mut PinnedHostBuffer<T>,
        count: usize,
        stream: &CudaStream,
    ) -> Result<()>
    where
        T: Default,
    {
        if count > self.len || count > src.len() {
            return Err(FerrumError::OutOfBounds {
                message: format!(
                    "copy_prefix_from_pinned_async count ({count}) exceeds device ({}) or pinned ({}) len",
                    self.len,
                    src.len()
                ),
            });
        }
        let copy_bytes = checked_element_bytes::<T>(count)?;
        if copy_bytes == 0 {
            return Ok(());
        }
        self.ctx.make_current()?;
        // SAFETY: `self.ptr` has >= `copy_bytes` writable VRAM bytes, `src.raw_ptr()` is
        // page-locked host memory with >= `copy_bytes` initialized bytes, and we record a
        // completion fence event on `src` right below guarding future host writes and `Drop`.
        unsafe {
            self.ctx.api().memcpy_htod_async(
                self.ptr,
                src.raw_ptr().cast_const(),
                copy_bytes,
                stream.raw(),
            )?;
        }
        let fence = self.ctx.create_event(false)?;
        fence.record(stream)?;
        src.set_in_flight_fence(fence);
        Ok(())
    }

    /// Enqueues a true asynchronous H2D DMA transfer from a [`PinnedHostBuffer`].
    ///
    /// Records a completion fence event on `src` so `src` cannot be mutated or freed
    /// until the GPU finishes reading it.
    pub fn copy_from_pinned_async(
        &mut self,
        src: &mut PinnedHostBuffer<T>,
        stream: &CudaStream,
    ) -> Result<()>
    where
        T: Default,
    {
        if src.len() != self.len {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "copy_from_pinned_async length mismatch: device len {} != pinned host len {}",
                    self.len,
                    src.len()
                ),
            });
        }
        if self.byte_len == 0 {
            return Ok(());
        }
        self.ctx.make_current()?;
        // SAFETY: `self.ptr` has `self.byte_len` writable device bytes, `src.raw_ptr()`
        // is page-locked host memory of equal byte length, and we immediately record a
        // completion fence event on `src` guarding future host writes and `Drop`.
        unsafe {
            self.ctx.api().memcpy_htod_async(
                self.ptr,
                src.raw_ptr().cast_const(),
                self.byte_len,
                stream.raw(),
            )?;
        }
        let fence = self.ctx.create_event(false)?;
        fence.record(stream)?;
        src.set_in_flight_fence(fence);
        Ok(())
    }

    /// Enqueues a true asynchronous D2H DMA transfer into a [`PinnedHostBuffer`].
    ///
    /// Waits on any prior fence on `dst`, launches DMA, and attaches a new fence so
    /// host reads (`dst.as_slice()`) automatically wait for completion.
    pub fn copy_to_pinned_async(
        &self,
        dst: &mut PinnedHostBuffer<T>,
        stream: &CudaStream,
    ) -> Result<()>
    where
        T: Default,
    {
        if dst.len() != self.len {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "copy_to_pinned_async length mismatch: device len {} != pinned host len {}",
                    self.len,
                    dst.len()
                ),
            });
        }
        if self.byte_len == 0 {
            return Ok(());
        }
        dst.wait_in_flight()?;
        self.ctx.make_current()?;
        // SAFETY: `dst.raw_ptr()` is page-locked writable host memory of `self.byte_len`
        // bytes, `self.ptr` has `self.byte_len` readable device bytes, and we record a
        // completion fence event on `dst` so host reads/drops wait for DMA completion.
        unsafe {
            self.ctx.api().memcpy_dtoh_async(
                dst.raw_ptr(),
                self.ptr,
                self.byte_len,
                stream.raw(),
            )?;
        }
        let fence = self.ctx.create_event(false)?;
        fence.record(stream)?;
        dst.set_in_flight_fence(fence);
        Ok(())
    }

    /// Returns the number of typed elements in this buffer.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if `len == 0`.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the exact allocation size in bytes.
    pub fn byte_len(&self) -> usize {
        self.byte_len
    }

    /// Returns the raw `CUdeviceptr` GPU address.
    pub fn device_ptr(&self) -> CuDevicePtr {
        self.ptr
    }

    /// Borrows the owning [`CudaContext`].
    pub fn context(&self) -> &Arc<CudaContext> {
        &self.ctx
    }
}

impl<T: Copy> Drop for DeviceBuffer<T> {
    fn drop(&mut self) {
        if self.ptr != 0 {
            let _ = self.ctx.make_current();
            // SAFETY: `self.ptr` was allocated by `mem_alloc` and is owned exclusively by `self`.
            let _ = unsafe { self.ctx.api().mem_free(self.ptr) };
            self.ptr = 0;
        }
    }
}

/// RAII page-locked (pinned) host memory buffer (`cuMemHostAlloc`) with async DMA fence tracking.
///
/// Tracks an optional `in_flight_fence` recorded whenever this buffer participates in
/// an asynchronous H2D/D2H copy. Host slice access and `Drop` wait on the fence so the
/// host can never race with or free memory underneath an active PCIe DMA engine.
pub struct PinnedHostBuffer<T: Copy + Default> {
    ptr: *mut T,
    len: usize,
    byte_len: usize,
    in_flight_fence: Option<CudaEvent>,
    ctx: Arc<CudaContext>,
}

// SAFETY: `PinnedHostBuffer` owns its page-locked host allocation exclusively.
unsafe impl<T: Copy + Default + Send> Send for PinnedHostBuffer<T> {}

impl<T: Copy + Default> fmt::Debug for PinnedHostBuffer<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PinnedHostBuffer")
            .field("len", &self.len)
            .field("byte_len", &self.byte_len)
            .field("has_in_flight_fence", &self.in_flight_fence.is_some())
            .finish()
    }
}

impl<T: Copy + Default> PinnedHostBuffer<T> {
    /// Allocates and zero-initializes `len` elements in page-locked host RAM.
    pub fn alloc_zeros(ctx: Arc<CudaContext>, len: usize) -> Result<Self> {
        let byte_len = checked_element_bytes::<T>(len)?;
        ctx.make_current()?;
        let raw = ctx
            .api()
            .mem_host_alloc(byte_len, CU_MEMHOSTALLOC_PORTABLE)?;
        let ptr = raw.cast::<T>();

        if len > 0 {
            // SAFETY: `cuMemHostAlloc` returns page-aligned memory (4 KiB+ aligned,
            // satisfying any `T: Copy + Default` alignment) of `byte_len == len * size_of::<T>()`
            // writable bytes. Initializing every element eliminates uninitialized reads.
            let slice_mut = unsafe { slice::from_raw_parts_mut(ptr, len) };
            slice_mut.fill(T::default());
        }

        Ok(Self {
            ptr,
            len,
            byte_len,
            in_flight_fence: None,
            ctx,
        })
    }

    /// Allocates pinned host memory initialized from a host slice.
    pub fn from_slice(ctx: Arc<CudaContext>, data: &[T]) -> Result<Self> {
        let mut buf = Self::alloc_zeros(ctx, data.len())?;
        buf.as_mut_slice()?.copy_from_slice(data);
        Ok(buf)
    }

    /// Waits for any in-flight async DMA transfer referencing this buffer to finish.
    pub fn wait_in_flight(&mut self) -> Result<()> {
        if let Some(fence) = self.in_flight_fence.take() {
            fence.synchronize()?;
        }
        Ok(())
    }

    /// Synchronizes any pending async DMA fence and returns a shared host slice.
    pub fn as_slice(&mut self) -> Result<&[T]> {
        self.wait_in_flight()?;
        if self.len == 0 {
            return Ok(&[]);
        }
        // SAFETY: `self.ptr` points to `self.len` initialized elements and no DMA
        // transfer is in flight after `wait_in_flight()`.
        Ok(unsafe { slice::from_raw_parts(self.ptr, self.len) })
    }

    /// Synchronizes any pending async DMA fence and returns a mutable host slice.
    pub fn as_mut_slice(&mut self) -> Result<&mut [T]> {
        self.wait_in_flight()?;
        if self.len == 0 {
            return Ok(&mut []);
        }
        // SAFETY: `self.ptr` points to `self.len` initialized elements, `&mut self`
        // guarantees exclusivity, and no DMA transfer is in flight.
        Ok(unsafe { slice::from_raw_parts_mut(self.ptr, self.len) })
    }

    /// Returns the number of elements.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if `len == 0`.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns allocation byte size.
    pub fn byte_len(&self) -> usize {
        self.byte_len
    }

    pub(crate) fn raw_ptr(&mut self) -> *mut c_void {
        self.ptr.cast()
    }

    pub(crate) fn set_in_flight_fence(&mut self, fence: CudaEvent) {
        self.in_flight_fence = Some(fence);
    }
}

impl<T: Copy + Default> Drop for PinnedHostBuffer<T> {
    fn drop(&mut self) {
        // Must wait for any active async DMA transfer before freeing page-locked memory!
        if let Some(fence) = self.in_flight_fence.take() {
            let _ = fence.synchronize();
        }
        if !self.ptr.is_null() {
            let _ = self.ctx.make_current();
            // SAFETY: `self.ptr` came from `mem_host_alloc` and any in-flight DMA has completed.
            let _ = unsafe { self.ctx.api().mem_free_host(self.ptr.cast()) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

/// Live telemetry snapshot for [`CudaMemoryPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolStats {
    /// Configured maximum VRAM budget in bytes.
    pub max_budget_bytes: usize,
    /// Total VRAM currently held from the CUDA driver (`in_use + cached_free + pending_reclaim`).
    pub allocated_bytes: usize,
    /// VRAM currently checked out by active [`PooledBuffer`] handles.
    pub in_use_bytes: usize,
    /// Idle VRAM sitting in free lists ready for instant O(1) reuse.
    pub cached_free_bytes: usize,
    /// Released VRAM waiting for GPU completion events before returning to free lists.
    pub pending_reclaim_bytes: usize,
    /// Number of allocations satisfied from cached free lists (zero driver `cuMemAlloc`).
    pub cache_hits: u64,
    /// Number of allocations requiring a fresh `cuMemAlloc_v2`.
    pub cache_misses: u64,
    /// Number of blocks successfully reclaimed after their completion events finished.
    pub reclaimed_blocks: u64,
}

struct PendingBlock {
    ptr: CuDevicePtr,
    bucket_bytes: usize,
    ready_event: CudaEvent,
}

/// A GPU device buffer leased from [`CudaMemoryPool`].
///
/// Return it to the pool via `pool.release(buf, stream)` to enable event-safe reuse.
/// If dropped directly without calling `release`, it frees its VRAM safely so it
/// cannot leak (at the cost of bypassing the pool cache).
pub struct PooledBuffer<T: Copy> {
    ptr: CuDevicePtr,
    len: usize,
    byte_len: usize,
    bucket_bytes: usize,
    ctx: Arc<CudaContext>,
    _marker: PhantomData<T>,
}

impl<T: Copy> fmt::Debug for PooledBuffer<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PooledBuffer")
            .field("len", &self.len)
            .field("byte_len", &self.byte_len)
            .field("bucket_bytes", &self.bucket_bytes)
            .finish()
    }
}

impl<T: Copy> PooledBuffer<T> {
    /// Number of logical elements.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if empty.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Logical byte length (`len * size_of::<T>()`).
    pub fn byte_len(&self) -> usize {
        self.byte_len
    }

    /// Bucket capacity in bytes allocated from the pool.
    pub fn bucket_bytes(&self) -> usize {
        self.bucket_bytes
    }

    /// Raw GPU device pointer.
    pub fn device_ptr(&self) -> CuDevicePtr {
        self.ptr
    }

    fn take_raw_parts(mut self) -> (CuDevicePtr, usize) {
        let ptr = self.ptr;
        let bucket = self.bucket_bytes;
        self.ptr = 0;
        self.bucket_bytes = 0;
        (ptr, bucket)
    }
}

impl<T: Copy> Drop for PooledBuffer<T> {
    fn drop(&mut self) {
        if self.ptr != 0 {
            let _ = self.ctx.make_current();
            // SAFETY: Fallback cleanup if caller dropped a `PooledBuffer` without calling
            // `pool.release(...)`. Synchronizes context conservatively before freeing.
            let _ = self.ctx.api().ctx_synchronize();
            // SAFETY: `self.ptr` is owned by `self` and idle after `ctx_synchronize`.
            let _ = unsafe { self.ctx.api().mem_free(self.ptr) };
            self.ptr = 0;
        }
    }
}

/// Caching GPU memory pool with hard byte budget enforcement and event-based
/// asynchronous lifetime reclamation.
pub struct CudaMemoryPool {
    ctx: Arc<CudaContext>,
    max_budget_bytes: usize,
    allocated_bytes: usize,
    in_use_bytes: usize,
    cached_free_bytes: usize,
    pending_reclaim_bytes: usize,
    cache_hits: u64,
    cache_misses: u64,
    reclaimed_blocks: u64,
    free_lists: BTreeMap<usize, Vec<CuDevicePtr>>,
    pending_reclaim: VecDeque<PendingBlock>,
}

impl fmt::Debug for CudaMemoryPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaMemoryPool")
            .field("stats", &self.stats())
            .finish()
    }
}

impl CudaMemoryPool {
    /// Creates a new memory pool capped strictly at `max_budget_bytes` of GPU VRAM.
    pub fn new(ctx: Arc<CudaContext>, max_budget_bytes: usize) -> Self {
        Self {
            ctx,
            max_budget_bytes,
            allocated_bytes: 0,
            in_use_bytes: 0,
            cached_free_bytes: 0,
            pending_reclaim_bytes: 0,
            cache_hits: 0,
            cache_misses: 0,
            reclaimed_blocks: 0,
            free_lists: BTreeMap::new(),
            pending_reclaim: VecDeque::new(),
        }
    }

    /// Rounds `bytes` up to a 256-byte bucket boundary using checked arithmetic.
    pub fn align_bucket(bytes: usize) -> Result<usize> {
        if bytes == 0 {
            return Ok(0);
        }
        let rem = bytes % POOL_BUCKET_ALIGNMENT;
        if rem == 0 {
            Ok(bytes)
        } else {
            bytes
                .checked_add(POOL_BUCKET_ALIGNMENT - rem)
                .ok_or(FerrumError::Overflow {
                    context: "CUDA memory pool bucket alignment",
                })
        }
    }

    /// Polls all pending completion events (`cuEventQuery`) and recycles finished
    /// blocks back into reusable free lists without blocking the CPU.
    pub fn poll_reclaim(&mut self) -> Result<usize> {
        let mut reclaimed_now = 0usize;
        let mut still_pending = VecDeque::with_capacity(self.pending_reclaim.len());

        while let Some(block) = self.pending_reclaim.pop_front() {
            if block.ready_event.is_complete()? {
                self.pending_reclaim_bytes -= block.bucket_bytes;
                self.cached_free_bytes += block.bucket_bytes;
                self.reclaimed_blocks += 1;
                reclaimed_now += 1;
                self.free_lists
                    .entry(block.bucket_bytes)
                    .or_default()
                    .push(block.ptr);
            } else {
                still_pending.push_back(block);
            }
        }

        self.pending_reclaim = still_pending;
        Ok(reclaimed_now)
    }

    /// Allocates a zero-initialized [`PooledBuffer`] within `max_budget_bytes`.
    pub fn alloc_zeros<T: Copy>(
        &mut self,
        len: usize,
        stream: &CudaStream,
    ) -> Result<PooledBuffer<T>> {
        let byte_len = checked_element_bytes::<T>(len)?;
        if byte_len == 0 {
            return Ok(PooledBuffer {
                ptr: 0,
                len: 0,
                byte_len: 0,
                bucket_bytes: 0,
                ctx: Arc::clone(&self.ctx),
                _marker: PhantomData,
            });
        }

        let bucket_bytes = Self::align_bucket(byte_len)?;
        let _ = self.poll_reclaim()?;

        // 1. Try instant cache hit from exact-size free list.
        if let Some(list) = self.free_lists.get_mut(&bucket_bytes)
            && let Some(ptr) = list.pop()
        {
            self.cached_free_bytes -= bucket_bytes;
            self.in_use_bytes += bucket_bytes;
            self.cache_hits += 1;
            self.zero_device_region(ptr, byte_len, stream)?;
            return Ok(PooledBuffer {
                ptr,
                len,
                byte_len,
                bucket_bytes,
                ctx: Arc::clone(&self.ctx),
                _marker: PhantomData,
            });
        }

        // 2. Enforce strict hard VRAM budget; evict idle cached blocks if needed.
        if self.allocated_bytes.saturating_add(bucket_bytes) > self.max_budget_bytes {
            self.evict_unused_free_blocks()?;
        }
        if self.allocated_bytes.saturating_add(bucket_bytes) > self.max_budget_bytes {
            return Err(FerrumError::invalid_input(format!(
                "CUDA memory pool budget exceeded: requested bucket {bucket_bytes} B with {} B already allocated ({} B in use, {} B pending reclaim) against cap {} B",
                self.allocated_bytes,
                self.in_use_bytes,
                self.pending_reclaim_bytes,
                self.max_budget_bytes
            )));
        }

        // 3. Cache miss: allocate fresh VRAM block from driver.
        self.ctx.make_current()?;
        let ptr = self.ctx.api().mem_alloc(bucket_bytes)?;
        if let Err(err) = self.zero_device_region(ptr, byte_len, stream) {
            // SAFETY: Initialization failed; free freshly allocated block.
            let _ = unsafe { self.ctx.api().mem_free(ptr) };
            return Err(err);
        }

        self.allocated_bytes += bucket_bytes;
        self.in_use_bytes += bucket_bytes;
        self.cache_misses += 1;

        Ok(PooledBuffer {
            ptr,
            len,
            byte_len,
            bucket_bytes,
            ctx: Arc::clone(&self.ctx),
            _marker: PhantomData,
        })
    }

    /// Returns a [`PooledBuffer`] to the pool guarded by a newly recorded completion
    /// [`CudaEvent`] on `stream`.
    ///
    /// The underlying VRAM pointer will NOT be reused until `stream` passes that event.
    pub fn release<T: Copy>(&mut self, buf: PooledBuffer<T>, stream: &CudaStream) -> Result<()> {
        let (ptr, bucket_bytes) = buf.take_raw_parts();
        if ptr == 0 || bucket_bytes == 0 {
            return Ok(());
        }

        let ready_event = self.ctx.create_event(false)?;
        ready_event.record(stream)?;

        self.in_use_bytes = self.in_use_bytes.saturating_sub(bucket_bytes);
        self.pending_reclaim_bytes += bucket_bytes;
        self.pending_reclaim.push_back(PendingBlock {
            ptr,
            bucket_bytes,
            ready_event,
        });
        Ok(())
    }

    /// Returns current pool telemetry.
    pub fn stats(&self) -> PoolStats {
        PoolStats {
            max_budget_bytes: self.max_budget_bytes,
            allocated_bytes: self.allocated_bytes,
            in_use_bytes: self.in_use_bytes,
            cached_free_bytes: self.cached_free_bytes,
            pending_reclaim_bytes: self.pending_reclaim_bytes,
            cache_hits: self.cache_hits,
            cache_misses: self.cache_misses,
            reclaimed_blocks: self.reclaimed_blocks,
        }
    }

    fn zero_device_region(
        &self,
        ptr: CuDevicePtr,
        byte_len: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        self.ctx.make_current()?;
        // SAFETY: `ptr` has at least `byte_len` allocated writable device bytes.
        unsafe {
            self.ctx
                .api()
                .memset_d8_async(ptr, 0, byte_len, stream.raw())
        }
    }

    fn evict_unused_free_blocks(&mut self) -> Result<()> {
        self.ctx.make_current()?;
        let free_lists = std::mem::take(&mut self.free_lists);
        for (bucket_bytes, ptrs) in free_lists {
            for ptr in ptrs {
                // SAFETY: Every pointer in `free_lists` already completed its readiness event.
                unsafe { self.ctx.api().mem_free(ptr)? };
                self.cached_free_bytes -= bucket_bytes;
                self.allocated_bytes -= bucket_bytes;
            }
        }
        Ok(())
    }
}

impl Drop for CudaMemoryPool {
    fn drop(&mut self) {
        let _ = self.ctx.make_current();
        while let Some(block) = self.pending_reclaim.pop_front() {
            // Wait for GPU completion before freeing quarantined VRAM!
            let _ = block.ready_event.synchronize();
            // SAFETY: Event synchronized above; block is idle and owned by pool.
            let _ = unsafe { self.ctx.api().mem_free(block.ptr) };
        }
        let free_lists = std::mem::take(&mut self.free_lists);
        for (_, ptrs) in free_lists {
            for ptr in ptrs {
                // SAFETY: Idle block owned by pool.
                let _ = unsafe { self.ctx.api().mem_free(ptr) };
            }
        }
    }
}

fn checked_element_bytes<T>(len: usize) -> Result<usize> {
    len.checked_mul(std::mem::size_of::<T>())
        .ok_or(FerrumError::Overflow {
            context: "CUDA buffer byte size calculation",
        })
}

/// Type-erased RAII GPU buffer holding `F32`, `F16`, or `Bf16` elements in VRAM.
///
/// Stores `F16` and `Bf16` as raw IEEE 754 `u16` bit patterns so `ferrum-engine`
/// can execute the full Transformer graph across `F32`, `F16`, and `Bf16` with zero
/// `unsafe` code outside `ferrum-cuda`.
#[derive(Debug)]
pub enum GpuFloatBuffer {
    /// 32-bit single-precision floating-point VRAM buffer.
    F32(DeviceBuffer<f32>),
    /// 16-bit IEEE half-precision VRAM buffer (`f16` bit patterns).
    F16(DeviceBuffer<u16>),
    /// 16-bit bfloat16 VRAM buffer (`bf16` bit patterns).
    Bf16(DeviceBuffer<u16>),
}

impl GpuFloatBuffer {
    /// Allocates a zero-initialized GPU floating-point buffer of `len` elements.
    pub fn alloc_zeros(
        ctx: Arc<CudaContext>,
        dtype: DType,
        len: usize,
        stream: &CudaStream,
    ) -> Result<Self> {
        match dtype {
            DType::F32 => Ok(Self::F32(DeviceBuffer::alloc_zeros(ctx, len, stream)?)),
            DType::F16 => Ok(Self::F16(DeviceBuffer::alloc_zeros(ctx, len, stream)?)),
            DType::Bf16 => Ok(Self::Bf16(DeviceBuffer::alloc_zeros(ctx, len, stream)?)),
            other => Err(FerrumError::Unsupported {
                feature: format!("GpuFloatBuffer does not support non-float dtype {other}"),
            }),
        }
    }

    /// Uploads a host `f32` slice onto GPU VRAM, converting to `dtype` if `F16` or `Bf16`.
    pub fn from_f32_slice(
        ctx: Arc<CudaContext>,
        dtype: DType,
        data: &[f32],
        stream: &CudaStream,
    ) -> Result<Self> {
        match dtype {
            DType::F32 => Ok(Self::F32(DeviceBuffer::from_host_slice(ctx, data, stream)?)),
            DType::F16 => {
                let bits: Vec<u16> = data.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
                Ok(Self::F16(DeviceBuffer::from_host_slice(
                    ctx, &bits, stream,
                )?))
            }
            DType::Bf16 => {
                let bits: Vec<u16> = data.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
                Ok(Self::Bf16(DeviceBuffer::from_host_slice(
                    ctx, &bits, stream,
                )?))
            }
            other => Err(FerrumError::Unsupported {
                feature: format!("GpuFloatBuffer does not support non-float dtype {other}"),
            }),
        }
    }

    /// Uploads native host `f16` elements directly to GPU VRAM without rounding.
    pub fn from_f16_slice(
        ctx: Arc<CudaContext>,
        data: &[f16],
        stream: &CudaStream,
    ) -> Result<Self> {
        let bits: Vec<u16> = data.iter().map(|v| v.to_bits()).collect();
        Ok(Self::F16(DeviceBuffer::from_host_slice(
            ctx, &bits, stream,
        )?))
    }

    /// Uploads native host `bf16` elements directly to GPU VRAM without rounding.
    pub fn from_bf16_slice(
        ctx: Arc<CudaContext>,
        data: &[bf16],
        stream: &CudaStream,
    ) -> Result<Self> {
        let bits: Vec<u16> = data.iter().map(|v| v.to_bits()).collect();
        Ok(Self::Bf16(DeviceBuffer::from_host_slice(
            ctx, &bits, stream,
        )?))
    }

    /// Downloads the first `count` GPU elements to host RAM and converts to `Vec<f32>`.
    pub fn copy_prefix_to_host_f32(&self, count: usize, stream: &CudaStream) -> Result<Vec<f32>> {
        match self {
            Self::F32(buf) => buf.copy_prefix_to_host_vec(count, stream),
            Self::F16(buf) => {
                let bits = buf.copy_prefix_to_host_vec(count, stream)?;
                Ok(bits
                    .into_iter()
                    .map(|b| f16::from_bits(b).to_f32())
                    .collect())
            }
            Self::Bf16(buf) => {
                let bits = buf.copy_prefix_to_host_vec(count, stream)?;
                Ok(bits
                    .into_iter()
                    .map(|b| bf16::from_bits(b).to_f32())
                    .collect())
            }
        }
    }

    /// Downloads GPU elements to host RAM and converts to `Vec<f32>`.
    pub fn copy_to_host_f32(&self, stream: &CudaStream) -> Result<Vec<f32>> {
        self.copy_prefix_to_host_f32(self.len(), stream)
    }

    /// Returns the floating-point [`DType`] stored in this buffer.
    pub fn dtype(&self) -> DType {
        match self {
            Self::F32(_) => DType::F32,
            Self::F16(_) => DType::F16,
            Self::Bf16(_) => DType::Bf16,
        }
    }

    /// Returns the number of elements.
    pub fn len(&self) -> usize {
        match self {
            Self::F32(b) => b.len(),
            Self::F16(b) | Self::Bf16(b) => b.len(),
        }
    }

    /// Returns `true` if `len == 0`.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns exact allocated byte size in GPU VRAM.
    pub fn byte_len(&self) -> usize {
        match self {
            Self::F32(b) => b.byte_len(),
            Self::F16(b) | Self::Bf16(b) => b.byte_len(),
        }
    }

    /// Returns the raw `CUdeviceptr` GPU virtual address.
    pub fn device_ptr(&self) -> CuDevicePtr {
        match self {
            Self::F32(b) => b.device_ptr(),
            Self::F16(b) | Self::Bf16(b) => b.device_ptr(),
        }
    }

    /// Borrows the owning [`CudaContext`].
    pub fn context(&self) -> &Arc<CudaContext> {
        match self {
            Self::F32(b) => b.context(),
            Self::F16(b) | Self::Bf16(b) => b.context(),
        }
    }
}
