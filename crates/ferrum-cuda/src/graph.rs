//! RAII wrappers for CUDA Graphs (`CUgraph` / `CUgraphExec`) and error-safe
//! stream capture (`CudaStream::capture_graph`).
//!
//! Captures an entire sequence of GPU kernels into a DAG once and replays all
//! nodes via a single `cuGraphLaunch` call, eliminating per-kernel WDDM host
//! dispatch overhead on stable fixed-address decode shape buckets.

use std::cell::Cell;
use std::fmt;
use std::sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard};

use ferrum_core::{FerrumError, Result};

use crate::context::{CudaContext, CudaStream};
use crate::ffi::{
    CU_STREAM_CAPTURE_MODE_THREAD_LOCAL, CU_STREAM_CAPTURE_STATUS_ACTIVE,
    CU_STREAM_CAPTURE_STATUS_INVALIDATED, CU_STREAM_CAPTURE_STATUS_NONE, CuGraph, CuGraphExec,
};

/// Process-wide capture coordination lock preventing legacy context-synchronizing
/// CUDA calls on sibling threads (`cuMemAlloc_v2`, `cuMemFree_v2`, `cuModuleLoadData`,
/// `cuModuleUnload`, `cuCtxSynchronize`, `cublasCreate/Destroy`, etc.) from invalidating
/// an active stream capture on the shared primary context (`CUDA_ERROR_STREAM_CAPTURE_INVALIDATED`).
///
/// Normal concurrent threads acquire shared read access (`RwLock::read`, parallel and
/// uncontended), while [`CudaStream::capture_graph`] takes exclusive write access strictly
/// for the brief capture window. Hot-path steady-state replay (`cuGraphLaunch`) never locks.
static CAPTURE_LOCK: RwLock<()> = RwLock::new(());

thread_local! {
    static THREAD_IN_CAPTURE: Cell<bool> = const { Cell::new(false) };
}

/// Acquires a shared non-capture read guard for CUDA APIs that can synchronize or allocate
/// on the shared primary context.
///
/// Returns `None` if the *calling* thread is already inside `capture_graph`, preventing
/// self-deadlock so CUDA itself reports `CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED` on misuse.
pub(crate) fn acquire_non_capture_guard() -> Option<RwLockReadGuard<'static, ()>> {
    if THREAD_IN_CAPTURE.with(Cell::get) {
        None
    } else {
        Some(
            CAPTURE_LOCK
                .read()
                .unwrap_or_else(|poisoned| poisoned.into_inner()),
        )
    }
}

struct CaptureScopeGuard {
    _write_lock: RwLockWriteGuard<'static, ()>,
}

impl CaptureScopeGuard {
    fn enter() -> Result<Self> {
        if THREAD_IN_CAPTURE.with(Cell::get) {
            return Err(FerrumError::invalid_input(
                "nested CudaStream::capture_graph on the same thread is not supported",
            ));
        }
        let write_lock = CAPTURE_LOCK
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        THREAD_IN_CAPTURE.with(|flag| flag.set(true));
        Ok(Self {
            _write_lock: write_lock,
        })
    }
}

impl Drop for CaptureScopeGuard {
    fn drop(&mut self) {
        THREAD_IN_CAPTURE.with(|flag| flag.set(false));
    }
}

/// Current capture state of a [`CudaStream`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamCaptureStatus {
    /// Stream is executing normally (not capturing).
    None,
    /// Stream is actively recording work into a CUDA Graph.
    Active,
    /// Stream capture was invalidated by an unsupported operation inside capture.
    Invalidated,
}

/// Owning RAII handle to a captured (uninstantiated) CUDA Graph (`CUgraph`).
pub struct CudaGraph {
    raw: CuGraph,
    node_count: usize,
    ctx: Arc<CudaContext>,
}

// SAFETY: `CUgraph` handles belong to `self.ctx` and can be moved between threads safely.
unsafe impl Send for CudaGraph {}

impl fmt::Debug for CudaGraph {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaGraph")
            .field("node_count", &self.node_count)
            .field("device_ordinal", &self.ctx.ordinal())
            .finish()
    }
}

impl CudaGraph {
    /// Returns the number of GPU nodes recorded inside this graph.
    pub fn node_count(&self) -> usize {
        self.node_count
    }

    /// Instantiates this graph into a replayable [`CudaGraphExec`].
    pub fn instantiate(&self) -> Result<CudaGraphExec> {
        self.instantiate_with_bindings(Vec::new())
    }

    /// Instantiates this graph together with an explicit `(device_ptr, byte_len)` binding
    /// fingerprint of every external GPU buffer referenced by the captured nodes.
    ///
    /// Callers in `#![forbid(unsafe_code)]` crates can then replay safely via
    /// [`CudaGraphExec::launch_verified`] by passing the live references' current
    /// `(device_ptr, byte_len)` pairs.
    pub fn instantiate_with_bindings(
        &self,
        captured_bindings: Vec<(u64, usize)>,
    ) -> Result<CudaGraphExec> {
        self.ctx.make_current()?;
        // SAFETY: `self.raw` is a live captured `CUgraph` owned by `self`.
        let exec = unsafe { self.ctx.api().graph_instantiate(self.raw, 0)? };
        Ok(CudaGraphExec {
            raw: exec,
            node_count: self.node_count,
            captured_bindings,
            ctx: Arc::clone(&self.ctx),
        })
    }
}

impl Drop for CudaGraph {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            let _ = self.ctx.make_current();
            // SAFETY: `self.raw` was returned by `cuStreamEndCapture` and is destroyed once here.
            let _ = unsafe { self.ctx.api().graph_destroy(self.raw) };
            self.raw = std::ptr::null_mut();
        }
    }
}

/// Owning RAII handle to an instantiated, replayable CUDA Graph (`CUgraphExec`).
///
/// Safety invariant for callers: every device pointer captured inside this graph
/// must remain allocated at the exact same GPU virtual address for the entire
/// lifetime of every launch execution.
pub struct CudaGraphExec {
    raw: CuGraphExec,
    node_count: usize,
    captured_bindings: Vec<(u64, usize)>,
    ctx: Arc<CudaContext>,
}

// SAFETY: `CUgraphExec` belongs to `self.ctx` and is bound to caller streams explicitly.
unsafe impl Send for CudaGraphExec {}

impl fmt::Debug for CudaGraphExec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaGraphExec")
            .field("node_count", &self.node_count)
            .field("binding_count", &self.captured_bindings.len())
            .field("device_ordinal", &self.ctx.ordinal())
            .finish()
    }
}

impl CudaGraphExec {
    /// Returns the number of captured GPU nodes in this executable graph.
    pub fn node_count(&self) -> usize {
        self.node_count
    }

    /// Replays the captured GPU DAG after verifying that every live `(device_ptr, byte_len)`
    /// matches the exact bindings captured at instantiation time.
    ///
    /// Returns `Err(FerrumError::InvalidInput)` rather than launching if any address or size
    /// drifted, enabling zero-`unsafe` replay from `#![forbid(unsafe_code)]` crates.
    pub fn launch_verified(
        &self,
        stream: &CudaStream,
        live_bindings: &[(u64, usize)],
    ) -> Result<()> {
        if self.captured_bindings.is_empty() || self.captured_bindings.as_slice() != live_bindings {
            return Err(FerrumError::invalid_input(
                "CUDA Graph replay aborted: live GPU buffer bindings do not match captured addresses",
            ));
        }
        // SAFETY: `live_bindings` matches `self.captured_bindings` identically, proving every
        // captured buffer pointer and byte size matches the caller's currently live Rust references.
        unsafe { self.launch(stream) }
    }

    /// Replays the entire captured GPU DAG on `stream` via a single `cuGraphLaunch` call.
    ///
    /// # Safety
    /// Every device buffer address captured into this graph (weights, scratch, fixed-address
    /// metadata buffers, and physical paged KV pool layers) must still be live and unfreed
    /// until `stream` completes this launch.
    pub unsafe fn launch(&self, stream: &CudaStream) -> Result<()> {
        self.ctx.make_current()?;
        // SAFETY: Caller upholds the lifetime invariant of every captured device address;
        // `self.raw` and `stream.raw()` are live handles on the active context.
        unsafe { self.ctx.api().graph_launch(self.raw, stream.raw()) }
    }
}

impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            let _ = self.ctx.make_current();
            // Synchronize conservatively so no in-flight graph execution can race with destroy.
            let _ = self.ctx.synchronize();
            // SAFETY: Context is synchronized and `self.raw` is owned exclusively by `self`.
            let _ = unsafe { self.ctx.api().graph_exec_destroy(self.raw) };
            self.raw = std::ptr::null_mut();
        }
    }
}

impl CudaStream {
    /// Queries whether this stream is currently capturing a CUDA Graph.
    pub fn capture_status(&self) -> Result<StreamCaptureStatus> {
        self.context().make_current()?;
        // SAFETY: `self.raw()` is a live `CUstream`.
        let raw = unsafe { self.context().api().stream_is_capturing(self.raw())? };
        match raw {
            CU_STREAM_CAPTURE_STATUS_NONE => Ok(StreamCaptureStatus::None),
            CU_STREAM_CAPTURE_STATUS_ACTIVE => Ok(StreamCaptureStatus::Active),
            CU_STREAM_CAPTURE_STATUS_INVALIDATED => Ok(StreamCaptureStatus::Invalidated),
            other => Err(FerrumError::Internal {
                message: format!("unexpected CUstreamCaptureStatus value: {other}"),
            }),
        }
    }

    /// Captures all GPU operations enqueued onto `self` by `record_fn` into a [`CudaGraph`]
    /// using `CU_STREAM_CAPTURE_MODE_THREAD_LOCAL`.
    ///
    /// Always calls `cuStreamEndCapture` even if `record_fn` returns `Err(...)`, ensuring
    /// the stream is never left stuck in capture mode.
    pub fn capture_graph<F>(&self, record_fn: F) -> Result<CudaGraph>
    where
        F: FnOnce(&CudaStream) -> Result<()>,
    {
        let _capture_scope = CaptureScopeGuard::enter()?;
        let ctx = self.context();
        ctx.make_current()?;
        // SAFETY: `self.raw()` is a live non-blocking `CUstream` on the active context.
        unsafe {
            ctx.api()
                .stream_begin_capture(self.raw(), CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        }

        let body_res = record_fn(self);

        // Always terminate capture before propagating `body_res` so stream stays usable!
        // SAFETY: `stream_begin_capture` succeeded above on `self.raw()`.
        let end_res = unsafe { ctx.api().stream_end_capture(self.raw()) };

        // Release `_capture_scope` right after `stream_end_capture` (before graph queries/cleanup).
        drop(_capture_scope);

        match (body_res, end_res) {
            (Ok(()), Ok(raw_graph)) => {
                // SAFETY: `raw_graph` was just returned by `stream_end_capture`.
                let node_count = unsafe { ctx.api().graph_node_count(raw_graph) };
                match node_count {
                    Ok(count) => Ok(CudaGraph {
                        raw: raw_graph,
                        node_count: count,
                        ctx: Arc::clone(ctx),
                    }),
                    Err(err) => {
                        // SAFETY: Clean up `raw_graph` on query error.
                        let _ = unsafe { ctx.api().graph_destroy(raw_graph) };
                        Err(err)
                    }
                }
            }
            (Err(body_err), Ok(raw_graph)) => {
                // SAFETY: Body failed; destroy partial captured graph cleanly.
                let _ = unsafe { ctx.api().graph_destroy(raw_graph) };
                Err(body_err)
            }
            (Err(body_err), Err(_)) => Err(body_err),
            (Ok(()), Err(end_err)) => Err(end_err),
        }
    }
}
