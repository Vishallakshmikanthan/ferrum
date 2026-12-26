//! Loaded CUDA CUBIN modules and host-validated kernel launch wrappers.
//!
//! Every launcher validates shapes, buffer lengths, block/grid dimensions, and
//! scalar parameters (`eps`, `rope_theta`) in safe Rust BEFORE calling `cuLaunchKernel`.

use std::ffi::{CStr, c_void};
use std::fmt;
use std::sync::Arc;

use ferrum_core::{FerrumError, Result};

use crate::context::{CudaContext, CudaStream};
use crate::ffi::{CuFunction, CuModule};
use crate::memory::DeviceBuffer;

#[cfg(ferrum_cuda_kernels)]
mod embedded {
    include!(concat!(env!("OUT_DIR"), "/kernels_manifest.rs"));
}

const DEFAULT_BLOCK_SIZE: u32 = 256;

/// Returns the `sm_XY` architecture compiled into the embedded CUBINs, if available.
pub fn compiled_cuda_arch() -> Option<&'static str> {
    #[cfg(ferrum_cuda_kernels)]
    {
        Some(embedded::COMPILED_CUDA_ARCH)
    }
    #[cfg(not(ferrum_cuda_kernels))]
    {
        None
    }
}

/// RAII container owning loaded CUDA modules and resolved kernel handles.
pub struct CudaKernels {
    ctx: Arc<CudaContext>,
    mod_elementwise: CuModule,
    mod_reductions: CuModule,
    mod_rope: CuModule,

    fn_vector_add_f32: CuFunction,
    fn_silu_f32: CuFunction,
    fn_silu_mul_f32: CuFunction,
    fn_reduce_sum_f32: CuFunction,
    fn_softmax_f32: CuFunction,
    fn_rms_norm_f32: CuFunction,
    fn_rope_f32: CuFunction,
}

// SAFETY: `CUmodule` and `CUfunction` handles belong to `self.ctx` and are immutable
// after loading until `Drop`.
unsafe impl Send for CudaKernels {}
// SAFETY: Launching kernels via `self` binds `self.ctx` explicitly and passes stream handles.
unsafe impl Sync for CudaKernels {}

impl fmt::Debug for CudaKernels {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaKernels")
            .field("device_ordinal", &self.ctx.ordinal())
            .field("compiled_arch", &compiled_cuda_arch())
            .finish()
    }
}

impl CudaKernels {
    /// Loads the embedded native CUBIN modules into `ctx` and resolves all P02 kernels.
    pub fn load(ctx: Arc<CudaContext>) -> Result<Self> {
        #[cfg(not(ferrum_cuda_kernels))]
        {
            let _ = ctx;
            Err(FerrumError::cuda_unavailable(
                "Custom CUDA CUBIN kernels were not compiled into this binary (nvcc or GPU arch unavailable at build time).",
                "Ensure CUDA Toolkit `nvcc` is installed and rebuild with `cargo test --features cuda` (or set FERRUM_CUDA_ARCH=sm_XX).",
            ))
        }

        #[cfg(ferrum_cuda_kernels)]
        {
            ctx.make_current()?;
            let api = ctx.api();

            let mod_elementwise = api.module_load_data(embedded::ELEMENTWISE_CUBIN)?;
            let mod_reductions = match api.module_load_data(embedded::REDUCTIONS_CUBIN) {
                Ok(m) => m,
                Err(err) => {
                    // SAFETY: `mod_elementwise` was just loaded and has no running kernels.
                    let _ = unsafe { api.module_unload(mod_elementwise) };
                    return Err(err);
                }
            };
            let mod_rope = match api.module_load_data(embedded::ROPE_CUBIN) {
                Ok(m) => m,
                Err(err) => {
                    // SAFETY: Both modules were just loaded and have no running kernels.
                    let _ = unsafe { api.module_unload(mod_reductions) };
                    // SAFETY: `mod_elementwise` was just loaded and has no running kernels.
                    let _ = unsafe { api.module_unload(mod_elementwise) };
                    return Err(err);
                }
            };

            let lookup = |module: CuModule, name: &CStr| -> Result<CuFunction> {
                // SAFETY: `module` is a live `CUmodule` loaded on the active context above.
                unsafe { api.module_get_function(module, name) }
            };

            let fn_vector_add_f32 = lookup(mod_elementwise, c"ferrum_vector_add_f32")?;
            let fn_silu_f32 = lookup(mod_elementwise, c"ferrum_silu_f32")?;
            let fn_silu_mul_f32 = lookup(mod_elementwise, c"ferrum_silu_mul_f32")?;
            let fn_reduce_sum_f32 = lookup(mod_reductions, c"ferrum_reduce_sum_f32")?;
            let fn_softmax_f32 = lookup(mod_reductions, c"ferrum_softmax_f32")?;
            let fn_rms_norm_f32 = lookup(mod_reductions, c"ferrum_rms_norm_f32")?;
            let fn_rope_f32 = lookup(mod_rope, c"ferrum_rope_f32")?;

            Ok(Self {
                ctx,
                mod_elementwise,
                mod_reductions,
                mod_rope,
                fn_vector_add_f32,
                fn_silu_f32,
                fn_silu_mul_f32,
                fn_reduce_sum_f32,
                fn_softmax_f32,
                fn_rms_norm_f32,
                fn_rope_f32,
            })
        }
    }

    /// Launches elementwise vector/residual addition: `out[i] = a[i] + b[i]`.
    pub fn vector_add_f32(
        &self,
        a: &DeviceBuffer<f32>,
        b: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        stream: &CudaStream,
    ) -> Result<()> {
        if a.len() != b.len() || a.len() != out.len() {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "vector_add_f32 requires equal lengths, got a={}, b={}, out={}",
                    a.len(),
                    b.len(),
                    out.len()
                ),
            });
        }
        let n = a.len();
        if n == 0 {
            return Ok(());
        }

        let grid_x = checked_grid_1d(n, DEFAULT_BLOCK_SIZE, self.ctx.max_grid_dim_x())?;
        let mut a_ptr = a.device_ptr();
        let mut b_ptr = b.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut n_u64 = n as u64;
        let mut params: [*mut c_void; 4] = [
            std::ptr::from_mut(&mut a_ptr).cast(),
            std::ptr::from_mut(&mut b_ptr).cast(),
            std::ptr::from_mut(&mut out_ptr).cast(),
            std::ptr::from_mut(&mut n_u64).cast(),
        ];

        self.ctx.make_current()?;
        // SAFETY: Parameter layout matches `ferrum_vector_add_f32(const float*, const float*, float*, unsigned long long)`
        // in `kernels/cuda/elementwise.cu`. All lengths (`n`) and grid dims are validated above.
        unsafe {
            self.ctx.api().launch_kernel(
                self.fn_vector_add_f32,
                [grid_x, 1, 1],
                [DEFAULT_BLOCK_SIZE, 1, 1],
                0,
                stream.raw(),
                &mut params,
            )
        }
    }

    /// Launches elementwise SiLU: `out[i] = x[i] / (1 + exp(-x[i]))`.
    pub fn silu_f32(
        &self,
        x: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        stream: &CudaStream,
    ) -> Result<()> {
        if x.len() != out.len() {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "silu_f32 requires equal lengths, got x={}, out={}",
                    x.len(),
                    out.len()
                ),
            });
        }
        let n = x.len();
        if n == 0 {
            return Ok(());
        }

        let grid_x = checked_grid_1d(n, DEFAULT_BLOCK_SIZE, self.ctx.max_grid_dim_x())?;
        let mut x_ptr = x.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut n_u64 = n as u64;
        let mut params: [*mut c_void; 3] = [
            std::ptr::from_mut(&mut x_ptr).cast(),
            std::ptr::from_mut(&mut out_ptr).cast(),
            std::ptr::from_mut(&mut n_u64).cast(),
        ];

        self.ctx.make_current()?;
        // SAFETY: Parameter layout matches `ferrum_silu_f32(const float*, float*, unsigned long long)`
        // in `kernels/cuda/elementwise.cu`. Lengths and grid bounds are validated above.
        unsafe {
            self.ctx.api().launch_kernel(
                self.fn_silu_f32,
                [grid_x, 1, 1],
                [DEFAULT_BLOCK_SIZE, 1, 1],
                0,
                stream.raw(),
                &mut params,
            )
        }
    }

    /// Launches fused SwiGLU activation: `out[i] = silu(gate[i]) * up[i]`.
    pub fn silu_mul_f32(
        &self,
        gate: &DeviceBuffer<f32>,
        up: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        stream: &CudaStream,
    ) -> Result<()> {
        if gate.len() != up.len() || gate.len() != out.len() {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "silu_mul_f32 requires equal lengths, got gate={}, up={}, out={}",
                    gate.len(),
                    up.len(),
                    out.len()
                ),
            });
        }
        let n = gate.len();
        if n == 0 {
            return Ok(());
        }

        let grid_x = checked_grid_1d(n, DEFAULT_BLOCK_SIZE, self.ctx.max_grid_dim_x())?;
        let mut gate_ptr = gate.device_ptr();
        let mut up_ptr = up.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut n_u64 = n as u64;
        let mut params: [*mut c_void; 4] = [
            std::ptr::from_mut(&mut gate_ptr).cast(),
            std::ptr::from_mut(&mut up_ptr).cast(),
            std::ptr::from_mut(&mut out_ptr).cast(),
            std::ptr::from_mut(&mut n_u64).cast(),
        ];

        self.ctx.make_current()?;
        // SAFETY: Parameter layout matches `ferrum_silu_mul_f32(const float*, const float*, float*, unsigned long long)`
        // in `kernels/cuda/elementwise.cu`. Lengths and grid bounds are validated above.
        unsafe {
            self.ctx.api().launch_kernel(
                self.fn_silu_mul_f32,
                [grid_x, 1, 1],
                [DEFAULT_BLOCK_SIZE, 1, 1],
                0,
                stream.raw(),
                &mut params,
            )
        }
    }

    /// Computes parallel GPU sum reduction over all elements of `x` using two-pass tree reduction.
    pub fn reduce_sum_f32(&self, x: &DeviceBuffer<f32>, stream: &CudaStream) -> Result<f32> {
        let n = x.len();
        if n == 0 {
            return Ok(0.0);
        }

        let max_blocks = 1024usize;
        let blocks = n.div_ceil(DEFAULT_BLOCK_SIZE as usize).min(max_blocks);
        let grid_x = u32::try_from(blocks).map_err(|_| FerrumError::Overflow {
            context: "reduce_sum_f32 grid_x",
        })?;

        let partials = DeviceBuffer::<f32>::alloc_zeros(Arc::clone(&self.ctx), blocks, stream)?;
        self.launch_reduce_pass(
            x.device_ptr(),
            partials.device_ptr(),
            n as u64,
            grid_x,
            stream,
        )?;

        let result_buf = if blocks == 1 {
            partials
        } else {
            let final_buf = DeviceBuffer::<f32>::alloc_zeros(Arc::clone(&self.ctx), 1, stream)?;
            self.launch_reduce_pass(
                partials.device_ptr(),
                final_buf.device_ptr(),
                blocks as u64,
                1,
                stream,
            )?;
            // Keep `partials` alive until the second pass completes on `stream`!
            stream.synchronize()?;
            drop(partials);
            final_buf
        };

        let host = result_buf.copy_to_host_vec(stream)?;
        Ok(host[0])
    }

    fn launch_reduce_pass(
        &self,
        in_ptr: u64,
        out_ptr: u64,
        n_u64: u64,
        grid_x: u32,
        stream: &CudaStream,
    ) -> Result<()> {
        let mut x_ptr = in_ptr;
        let mut block_sums_ptr = out_ptr;
        let mut n = n_u64;
        let mut params: [*mut c_void; 3] = [
            std::ptr::from_mut(&mut x_ptr).cast(),
            std::ptr::from_mut(&mut block_sums_ptr).cast(),
            std::ptr::from_mut(&mut n).cast(),
        ];

        self.ctx.make_current()?;
        // SAFETY: Parameter layout matches `ferrum_reduce_sum_f32(const float*, float*, unsigned long long)`
        // in `kernels/cuda/reductions.cu`. `blockDim.x = 256` is a multiple of 32 as required.
        unsafe {
            self.ctx.api().launch_kernel(
                self.fn_reduce_sum_f32,
                [grid_x, 1, 1],
                [DEFAULT_BLOCK_SIZE, 1, 1],
                0,
                stream.raw(),
                &mut params,
            )
        }
    }

    /// Launches numerically stable row-wise softmax over `[rows, cols]`.
    pub fn softmax_f32(
        &self,
        x: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        rows: usize,
        cols: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        if cols == 0 {
            return Err(FerrumError::InvalidShape {
                message: "softmax_f32 requires non-zero cols".to_string(),
            });
        }
        let expected = rows.checked_mul(cols).ok_or(FerrumError::Overflow {
            context: "softmax_f32 rows * cols",
        })?;
        if x.len() != expected || out.len() != expected {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "softmax_f32 buffer length mismatch for [{rows}, {cols}]: x={}, out={}",
                    x.len(),
                    out.len()
                ),
            });
        }
        if rows == 0 {
            return Ok(());
        }

        let grid_x = checked_rows_grid(rows, self.ctx.max_grid_dim_x())?;
        let mut x_ptr = x.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut rows_u64 = rows as u64;
        let mut cols_u64 = cols as u64;
        let mut params: [*mut c_void; 4] = [
            std::ptr::from_mut(&mut x_ptr).cast(),
            std::ptr::from_mut(&mut out_ptr).cast(),
            std::ptr::from_mut(&mut rows_u64).cast(),
            std::ptr::from_mut(&mut cols_u64).cast(),
        ];

        self.ctx.make_current()?;
        // SAFETY: Parameter layout matches `ferrum_softmax_f32(const float*, float*, unsigned long long, unsigned long long)`
        // in `kernels/cuda/reductions.cu`. `blockDim.x = 256` is a multiple of 32 and lengths are validated.
        unsafe {
            self.ctx.api().launch_kernel(
                self.fn_softmax_f32,
                [grid_x, 1, 1],
                [DEFAULT_BLOCK_SIZE, 1, 1],
                0,
                stream.raw(),
                &mut params,
            )
        }
    }

    /// Launches row-wise RMSNorm over `[rows, hidden]` with weight `[hidden]`.
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm_f32(
        &self,
        x: &DeviceBuffer<f32>,
        weight: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        rows: usize,
        hidden: usize,
        eps: f32,
        stream: &CudaStream,
    ) -> Result<()> {
        if hidden == 0 {
            return Err(FerrumError::InvalidShape {
                message: "rms_norm_f32 requires non-zero hidden size".to_string(),
            });
        }
        if !eps.is_finite() || eps < 0.0 {
            return Err(FerrumError::invalid_input(format!(
                "rms_norm_f32 eps must be finite and >= 0.0, got {eps}"
            )));
        }
        let expected = rows.checked_mul(hidden).ok_or(FerrumError::Overflow {
            context: "rms_norm_f32 rows * hidden",
        })?;
        if x.len() != expected || out.len() != expected || weight.len() != hidden {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "rms_norm_f32 buffer length mismatch for [{rows}, {hidden}]: x={}, weight={}, out={}",
                    x.len(),
                    weight.len(),
                    out.len()
                ),
            });
        }
        if rows == 0 {
            return Ok(());
        }

        let grid_x = checked_rows_grid(rows, self.ctx.max_grid_dim_x())?;
        let mut x_ptr = x.device_ptr();
        let mut w_ptr = weight.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut rows_u64 = rows as u64;
        let mut hidden_u64 = hidden as u64;
        let mut eps_val = eps;
        let mut params: [*mut c_void; 6] = [
            std::ptr::from_mut(&mut x_ptr).cast(),
            std::ptr::from_mut(&mut w_ptr).cast(),
            std::ptr::from_mut(&mut out_ptr).cast(),
            std::ptr::from_mut(&mut rows_u64).cast(),
            std::ptr::from_mut(&mut hidden_u64).cast(),
            std::ptr::from_mut(&mut eps_val).cast(),
        ];

        self.ctx.make_current()?;
        // SAFETY: Parameter layout matches `ferrum_rms_norm_f32(const float*, const float*, float*, unsigned long long, unsigned long long, float)`
        // in `kernels/cuda/reductions.cu`. Lengths, eps, and grid bounds are validated above.
        unsafe {
            self.ctx.api().launch_kernel(
                self.fn_rms_norm_f32,
                [grid_x, 1, 1],
                [DEFAULT_BLOCK_SIZE, 1, 1],
                0,
                stream.raw(),
                &mut params,
            )
        }
    }

    /// Launches half-split RoPE on contiguous `[batch, heads, seq_len, head_dim]`.
    pub fn rope_f32(
        &self,
        x: &DeviceBuffer<f32>,
        positions: &DeviceBuffer<u32>,
        out: &mut DeviceBuffer<f32>,
        dims: [usize; 4],
        rope_theta: f32,
        stream: &CudaStream,
    ) -> Result<()> {
        let [batch, heads, seq_len, head_dim] = dims;
        if head_dim == 0 || !head_dim.is_multiple_of(2) {
            return Err(FerrumError::InvalidShape {
                message: format!("rope_f32 requires positive even head_dim, got {head_dim}"),
            });
        }
        if !rope_theta.is_finite() || rope_theta <= 0.0 {
            return Err(FerrumError::invalid_input(format!(
                "rope_f32 rope_theta must be finite and > 0.0, got {rope_theta}"
            )));
        }
        if positions.len() != seq_len {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "rope_f32 positions length ({}) must match seq_len ({seq_len})",
                    positions.len()
                ),
            });
        }
        let expected = batch
            .checked_mul(heads)
            .and_then(|v| v.checked_mul(seq_len))
            .and_then(|v| v.checked_mul(head_dim))
            .ok_or(FerrumError::Overflow {
                context: "rope_f32 element count",
            })?;
        if x.len() != expected || out.len() != expected {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "rope_f32 buffer length mismatch for {dims:?}: x={}, out={}",
                    x.len(),
                    out.len()
                ),
            });
        }
        if expected == 0 {
            return Ok(());
        }

        let total_pairs = expected / 2;
        let grid_x = checked_grid_1d(total_pairs, DEFAULT_BLOCK_SIZE, self.ctx.max_grid_dim_x())?;

        let mut x_ptr = x.device_ptr();
        let mut pos_ptr = positions.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut b_u64 = batch as u64;
        let mut h_u64 = heads as u64;
        let mut s_u64 = seq_len as u64;
        let mut d_u64 = head_dim as u64;
        let mut theta_val = rope_theta;
        let mut params: [*mut c_void; 8] = [
            std::ptr::from_mut(&mut x_ptr).cast(),
            std::ptr::from_mut(&mut pos_ptr).cast(),
            std::ptr::from_mut(&mut out_ptr).cast(),
            std::ptr::from_mut(&mut b_u64).cast(),
            std::ptr::from_mut(&mut h_u64).cast(),
            std::ptr::from_mut(&mut s_u64).cast(),
            std::ptr::from_mut(&mut d_u64).cast(),
            std::ptr::from_mut(&mut theta_val).cast(),
        ];

        self.ctx.make_current()?;
        // SAFETY: Parameter layout matches `ferrum_rope_f32` in `kernels/cuda/rope.cu`.
        // Shapes, even head_dim, positions length, and grid dims are validated above.
        unsafe {
            self.ctx.api().launch_kernel(
                self.fn_rope_f32,
                [grid_x, 1, 1],
                [DEFAULT_BLOCK_SIZE, 1, 1],
                0,
                stream.raw(),
                &mut params,
            )
        }
    }
}

impl Drop for CudaKernels {
    fn drop(&mut self) {
        let _ = self.ctx.make_current();
        let _ = self.ctx.synchronize();
        // SAFETY: All three modules were loaded by `CudaKernels::load` and context is synchronized.
        let _ = unsafe { self.ctx.api().module_unload(self.mod_rope) };
        // SAFETY: Module owned by `self` and context is synchronized.
        let _ = unsafe { self.ctx.api().module_unload(self.mod_reductions) };
        // SAFETY: Module owned by `self` and context is synchronized.
        let _ = unsafe { self.ctx.api().module_unload(self.mod_elementwise) };
    }
}

fn checked_grid_1d(work_items: usize, block_size: u32, max_grid_x: u32) -> Result<u32> {
    let blocks = work_items.div_ceil(block_size as usize);
    let grid_x = u32::try_from(blocks).map_err(|_| FerrumError::Overflow {
        context: "CUDA 1-D grid dimension",
    })?;
    if grid_x > max_grid_x {
        return Err(FerrumError::InvalidShape {
            message: format!("gridDim.x ({grid_x}) exceeds device MAX_GRID_DIM_X ({max_grid_x})"),
        });
    }
    Ok(grid_x)
}

fn checked_rows_grid(rows: usize, max_grid_x: u32) -> Result<u32> {
    let grid_x = u32::try_from(rows).map_err(|_| FerrumError::Overflow {
        context: "CUDA row grid dimension",
    })?;
    if grid_x > max_grid_x {
        return Err(FerrumError::InvalidShape {
            message: format!("row count ({grid_x}) exceeds device MAX_GRID_DIM_X ({max_grid_x})"),
        });
    }
    Ok(grid_x)
}
