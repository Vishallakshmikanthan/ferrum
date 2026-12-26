//! Paired CUDA-event device timing and host wall-clock timing utilities.
//!
//! GPU kernels launch asynchronously: timing only with CPU `Instant` without
//! synchronization measures launch overhead rather than execution time. `GpuTimer`
//! measures both true GPU stream time (`cuEventElapsedTime_v2`) and end-to-end
//! wall-clock time (`std::time::Instant`).

use std::sync::Arc;
use std::time::Instant;

use ferrum_core::Result;

use crate::context::{CudaContext, CudaEvent, CudaStream};

/// Dual timing measurement separating GPU execution time from host end-to-end latency.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TimingReport {
    /// Elapsed milliseconds on the GPU stream between start and stop CUDA events.
    pub device_elapsed_ms: f32,
    /// End-to-end wall-clock milliseconds measured on the host CPU (including sync).
    pub wall_elapsed_ms: f64,
}

/// Reusable pair of timing-enabled CUDA events for benchmarking stream workloads.
#[derive(Debug)]
pub struct GpuTimer {
    start: CudaEvent,
    stop: CudaEvent,
}

impl GpuTimer {
    /// Creates a new [`GpuTimer`] with timing-enabled start and stop [`CudaEvent`]s.
    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self> {
        Ok(Self {
            start: ctx.create_event(true)?,
            stop: ctx.create_event(true)?,
        })
    }

    /// Executes `work` on `stream`, synchronizes completion, and returns both
    /// GPU device elapsed time and host wall-clock elapsed time.
    pub fn measure<F>(&self, stream: &CudaStream, work: F) -> Result<TimingReport>
    where
        F: FnOnce(&CudaStream) -> Result<()>,
    {
        let wall_start = Instant::now();
        self.start.record(stream)?;
        work(stream)?;
        self.stop.record(stream)?;
        self.stop.synchronize()?;
        let wall_elapsed_ms = wall_start.elapsed().as_secs_f64() * 1000.0;
        let device_elapsed_ms = self.stop.elapsed_ms_since(&self.start)?;
        Ok(TimingReport {
            device_elapsed_ms,
            wall_elapsed_ms,
        })
    }
}
