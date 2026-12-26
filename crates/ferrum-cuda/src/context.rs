//! RAII wrappers for CUDA Primary Contexts, Streams, and Events.
//!
//! Every child GPU resource (`CudaStream`, `CudaEvent`, `DeviceBuffer`,
//! `CudaKernels`, `CuBlasHandle`) holds an `Arc<CudaContext>` so the primary
//! CUDA context cannot be released while any child resource is still alive.

use std::fmt;
use std::sync::Arc;

use ferrum_core::{FerrumError, Result};

use crate::ffi::{
    CU_EVENT_DEFAULT, CU_EVENT_DISABLE_TIMING, CU_STREAM_NON_BLOCKING, CuContext, CuDevice,
    CuEvent, CuStream, CudaDriverApi, DeviceAttribute,
};
use crate::roofline::GpuHardwareSpec;

/// Owning handle to a retained CUDA Primary Context on a specific GPU ordinal.
///
/// Using the device's **primary context** guarantees interoperability with
/// `cuBLAS` without dual-context switching overhead.
pub struct CudaContext {
    api: CudaDriverApi,
    device: CuDevice,
    ordinal: i32,
    raw_ctx: CuContext,
    device_name: String,
    compute_capability: (i32, i32),
    sm_count: u32,
    l2_cache_bytes: u64,
    clock_rate_khz: u64,
    memory_clock_rate_khz: u64,
    memory_bus_width_bits: u32,
    max_threads_per_block: u32,
    max_grid_dim_x: u32,
    max_grid_dim_y: u32,
    max_shared_memory_per_block: u32,
}

// SAFETY: `CudaContext` binds its `CUcontext` explicitly via `make_current()` on
// any thread that performs CUDA calls, and primary contexts are thread-safe to
// share across threads in CUDA Driver API.
unsafe impl Send for CudaContext {}
// SAFETY: Shared references invoke `make_current()` before any Driver API call.
unsafe impl Sync for CudaContext {}

impl fmt::Debug for CudaContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaContext")
            .field("ordinal", &self.ordinal)
            .field("device_name", &self.device_name)
            .field("compute_capability", &self.compute_capability)
            .finish()
    }
}

impl CudaContext {
    /// Initializes the CUDA Driver API, retains the primary context for `ordinal`,
    /// binds it to the current thread, and queries runtime device launch limits.
    pub fn new(ordinal: i32) -> Result<Arc<Self>> {
        let api = CudaDriverApi::load()?;
        api.init()?;

        let count = api.device_count()?;
        if ordinal < 0 || ordinal >= count {
            return Err(FerrumError::invalid_input(format!(
                "requested CUDA device ordinal {ordinal}, but driver reported {count} device(s)"
            )));
        }

        let device = api.device_get(ordinal)?;
        let device_name = api.device_name(device)?;
        let cc_major = api.device_attribute(device, DeviceAttribute::ComputeCapabilityMajor)?;
        let cc_minor = api.device_attribute(device, DeviceAttribute::ComputeCapabilityMinor)?;
        let sm_count =
            u32::try_from(api.device_attribute(device, DeviceAttribute::MultiprocessorCount)?)
                .map_err(|_| FerrumError::Internal {
                    message: "driver reported negative MULTIPROCESSOR_COUNT".to_string(),
                })?;
        let l2_cache_bytes =
            u64::try_from(api.device_attribute(device, DeviceAttribute::L2CacheSizeBytes)?)
                .unwrap_or(0);
        let clock_rate_khz =
            u64::try_from(api.device_attribute(device, DeviceAttribute::ClockRateKhz)?)
                .unwrap_or(0);
        let memory_clock_rate_khz =
            u64::try_from(api.device_attribute(device, DeviceAttribute::MemoryClockRateKhz)?)
                .unwrap_or(0);
        let memory_bus_width_bits =
            u32::try_from(api.device_attribute(device, DeviceAttribute::GlobalMemoryBusWidthBits)?)
                .unwrap_or(0);
        let max_threads_per_block =
            u32::try_from(api.device_attribute(device, DeviceAttribute::MaxThreadsPerBlock)?)
                .map_err(|_| FerrumError::Internal {
                    message: "driver reported negative MAX_THREADS_PER_BLOCK".to_string(),
                })?;
        let max_grid_dim_x = u32::try_from(
            api.device_attribute(device, DeviceAttribute::MaxGridDimX)?,
        )
        .map_err(|_| FerrumError::Internal {
            message: "driver reported negative MAX_GRID_DIM_X".to_string(),
        })?;
        let max_grid_dim_y = u32::try_from(
            api.device_attribute(device, DeviceAttribute::MaxGridDimY)?,
        )
        .map_err(|_| FerrumError::Internal {
            message: "driver reported negative MAX_GRID_DIM_Y".to_string(),
        })?;
        let max_shared_memory_per_block =
            u32::try_from(api.device_attribute(device, DeviceAttribute::MaxSharedMemoryPerBlock)?)
                .map_err(|_| FerrumError::Internal {
                    message: "driver reported negative MAX_SHARED_MEMORY_PER_BLOCK".to_string(),
                })?;

        let raw_ctx = api.primary_ctx_retain(device)?;
        // SAFETY: `raw_ctx` was just retained via `primary_ctx_retain(device)`.
        if let Err(err) = unsafe { api.ctx_set_current(raw_ctx) } {
            let _ = api.primary_ctx_release(device);
            return Err(err);
        }

        Ok(Arc::new(Self {
            api,
            device,
            ordinal,
            raw_ctx,
            device_name,
            compute_capability: (cc_major, cc_minor),
            sm_count,
            l2_cache_bytes,
            clock_rate_khz,
            memory_clock_rate_khz,
            memory_bus_width_bits,
            max_threads_per_block,
            max_grid_dim_x,
            max_grid_dim_y,
            max_shared_memory_per_block,
        }))
    }

    /// Binds this primary context to the calling OS thread (`cuCtxSetCurrent`).
    pub fn make_current(&self) -> Result<()> {
        // SAFETY: `self.raw_ctx` remains retained until `CudaContext::drop`.
        unsafe { self.api.ctx_set_current(self.raw_ctx) }
    }

    /// Synchronizes all streams on this context (`cuCtxSynchronize`).
    pub fn synchronize(&self) -> Result<()> {
        self.make_current()?;
        self.api.ctx_synchronize()
    }

    /// Creates a new non-blocking [`CudaStream`] tied to this context.
    pub fn create_stream(self: &Arc<Self>) -> Result<CudaStream> {
        self.make_current()?;
        let raw = self.api.stream_create(CU_STREAM_NON_BLOCKING)?;
        Ok(CudaStream {
            raw,
            ctx: Arc::clone(self),
        })
    }

    /// Creates a new [`CudaEvent`] tied to this context.
    ///
    /// Pass `enable_timing = true` for `GpuTimer` measurements (`CU_EVENT_DEFAULT`),
    /// or `false` for lower-overhead sync/reclamation fences (`CU_EVENT_DISABLE_TIMING`).
    pub fn create_event(self: &Arc<Self>, enable_timing: bool) -> Result<CudaEvent> {
        self.make_current()?;
        let flags = if enable_timing {
            CU_EVENT_DEFAULT
        } else {
            CU_EVENT_DISABLE_TIMING
        };
        let raw = self.api.event_create(flags)?;
        Ok(CudaEvent {
            raw,
            timing_enabled: enable_timing,
            ctx: Arc::clone(self),
        })
    }

    /// Returns the zero-based CUDA device ordinal.
    pub fn ordinal(&self) -> i32 {
        self.ordinal
    }

    /// Returns the queried GPU name (never hardcoded).
    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    /// Returns the queried `(major, minor)` compute capability.
    pub fn compute_capability(&self) -> (i32, i32) {
        self.compute_capability
    }

    /// Returns the queried `MAX_THREADS_PER_BLOCK` limit.
    pub fn max_threads_per_block(&self) -> u32 {
        self.max_threads_per_block
    }

    /// Returns the queried `MAX_GRID_DIM_X` limit.
    pub fn max_grid_dim_x(&self) -> u32 {
        self.max_grid_dim_x
    }

    /// Returns the queried `MAX_GRID_DIM_Y` limit.
    pub fn max_grid_dim_y(&self) -> u32 {
        self.max_grid_dim_y
    }

    /// Returns the queried `MAX_SHARED_MEMORY_PER_BLOCK` limit in bytes.
    pub fn max_shared_memory_per_block(&self) -> u32 {
        self.max_shared_memory_per_block
    }

    /// Returns the queried Streaming Multiprocessor count.
    pub fn sm_count(&self) -> u32 {
        self.sm_count
    }

    /// Returns the queried L2 cache size in bytes.
    pub fn l2_cache_bytes(&self) -> u64 {
        self.l2_cache_bytes
    }

    /// Builds a [`GpuHardwareSpec`] snapshot from live Driver API attributes.
    pub fn hardware_spec(&self) -> GpuHardwareSpec {
        GpuHardwareSpec {
            device_name: self.device_name.clone(),
            compute_capability: self.compute_capability,
            sm_count: self.sm_count,
            l2_cache_bytes: self.l2_cache_bytes,
            clock_rate_khz: self.clock_rate_khz,
            memory_clock_rate_khz: self.memory_clock_rate_khz,
            memory_bus_width_bits: self.memory_bus_width_bits,
            theoretical_dram_bw_gbps: GpuHardwareSpec::compute_theoretical_bw_gbps(
                self.memory_clock_rate_khz,
                self.memory_bus_width_bits,
            ),
            empirical_dram_bw_gbps: None,
        }
    }

    /// Borrows the underlying Driver API table.
    pub(crate) fn api(&self) -> &CudaDriverApi {
        &self.api
    }
}

impl Drop for CudaContext {
    fn drop(&mut self) {
        let _ = self.api.primary_ctx_release(self.device);
    }
}

/// RAII handle for a non-blocking CUDA execution stream (`CUstream`).
pub struct CudaStream {
    raw: CuStream,
    ctx: Arc<CudaContext>,
}

// SAFETY: `CUstream` handles are thread-safe to move across threads when context
// binding is enforced before calls.
unsafe impl Send for CudaStream {}

impl fmt::Debug for CudaStream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaStream")
            .field("device_ordinal", &self.ctx.ordinal())
            .finish()
    }
}

impl CudaStream {
    /// Blocks the calling host thread until all queued GPU work on this stream completes.
    pub fn synchronize(&self) -> Result<()> {
        self.ctx.make_current()?;
        // SAFETY: `self.raw` is a live `CUstream` owned by `self` until `Drop`.
        unsafe { self.ctx.api().stream_synchronize(self.raw) }
    }

    /// Enqueues a GPU-side dependency so future work on `self` waits for `event`.
    pub fn wait_event(&self, event: &CudaEvent) -> Result<()> {
        self.ctx.make_current()?;
        // SAFETY: Both `self.raw` and `event.raw` are live handles on the active context.
        unsafe { self.ctx.api().stream_wait_event(self.raw, event.raw()) }
    }

    /// Records `event` at the current tail of this stream.
    pub fn record_event(&self, event: &CudaEvent) -> Result<()> {
        event.record(self)
    }

    /// Returns the raw `CUstream` handle for FFI / `cuBLAS` stream binding.
    pub fn raw(&self) -> CuStream {
        self.raw
    }

    /// Borrows the owning [`CudaContext`].
    pub fn context(&self) -> &Arc<CudaContext> {
        &self.ctx
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        let _ = self.ctx.make_current();
        // SAFETY: `self.raw` was created by `stream_create` and is destroyed exactly once here.
        let _ = unsafe { self.ctx.api().stream_destroy(self.raw) };
    }
}

/// RAII handle for a CUDA event (`CUevent`) used for completion fences or device timing.
pub struct CudaEvent {
    raw: CuEvent,
    timing_enabled: bool,
    ctx: Arc<CudaContext>,
}

// SAFETY: `CUevent` handles can safely be sent across threads in CUDA Driver API.
unsafe impl Send for CudaEvent {}

impl fmt::Debug for CudaEvent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaEvent")
            .field("timing_enabled", &self.timing_enabled)
            .finish()
    }
}

impl CudaEvent {
    /// Records this event into `stream`.
    pub fn record(&self, stream: &CudaStream) -> Result<()> {
        self.ctx.make_current()?;
        // SAFETY: `self.raw` and `stream.raw()` are live handles on the active context.
        unsafe { self.ctx.api().event_record(self.raw, stream.raw()) }
    }

    /// Blocks the host thread until this recorded event finishes on the GPU.
    pub fn synchronize(&self) -> Result<()> {
        self.ctx.make_current()?;
        // SAFETY: `self.raw` is a live `CUevent` owned by `self`.
        unsafe { self.ctx.api().event_synchronize(self.raw) }
    }

    /// Non-blocking completion check: returns `Ok(true)` once GPU work before this event finishes.
    pub fn is_complete(&self) -> Result<bool> {
        self.ctx.make_current()?;
        // SAFETY: `self.raw` is a live `CUevent` owned by `self`.
        unsafe { self.ctx.api().event_query(self.raw) }
    }

    /// Returns elapsed GPU milliseconds between `start` and `self` (both must be completed timing events).
    pub fn elapsed_ms_since(&self, start: &CudaEvent) -> Result<f32> {
        if !self.timing_enabled || !start.timing_enabled {
            return Err(FerrumError::invalid_input(
                "elapsed_ms_since requires both start and end events to be created with enable_timing = true",
            ));
        }
        self.ctx.make_current()?;
        // SAFETY: Both `start.raw` and `self.raw` are live timing-enabled `CUevent` handles.
        unsafe { self.ctx.api().event_elapsed_ms(start.raw, self.raw) }
    }

    /// Returns the raw `CUevent` handle.
    pub fn raw(&self) -> CuEvent {
        self.raw
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        let _ = self.ctx.make_current();
        // SAFETY: `self.raw` was created by `event_create` and is destroyed exactly once here.
        let _ = unsafe { self.ctx.api().event_destroy(self.raw) };
    }
}
