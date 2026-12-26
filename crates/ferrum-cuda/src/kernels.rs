//! Loaded CUDA CUBIN modules and host-validated kernel launch wrappers.
//!
//! Every launcher validates shapes, buffer lengths, dtypes, shared-memory caps,
//! block/grid dimensions, and scalar parameters (`eps`, `rope_theta`) in safe
//! Rust BEFORE calling `cuLaunchKernel`.

use std::ffi::{CStr, c_void};
use std::fmt;
use std::sync::Arc;

use ferrum_core::{DType, FerrumError, Result};

use crate::context::{CudaContext, CudaStream};
use crate::ffi::{CuFunction, CuModule};
use crate::memory::{DeviceBuffer, GpuFloatBuffer};

#[cfg(ferrum_cuda_kernels)]
mod embedded {
    include!(concat!(env!("OUT_DIR"), "/kernels_manifest.rs"));
}

const DEFAULT_BLOCK_SIZE: u32 = 256;
const ATTENTION_STATIC_SMEM_BYTES: u32 = (256 + 32) * 4;
const PAGED_ATTENTION_STATIC_SMEM_BYTES: u32 = (256 * 3 + 32) * 4;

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

#[derive(Clone, Copy)]
struct TypedKernelTriple {
    f32_fn: CuFunction,
    f16_fn: CuFunction,
    bf16_fn: CuFunction,
}

impl TypedKernelTriple {
    fn select(self, dtype: DType) -> Result<CuFunction> {
        match dtype {
            DType::F32 => Ok(self.f32_fn),
            DType::F16 => Ok(self.f16_fn),
            DType::Bf16 => Ok(self.bf16_fn),
            other => Err(FerrumError::Unsupported {
                feature: format!("CUDA transformer kernel does not support dtype {other}"),
            }),
        }
    }
}

/// RAII container owning loaded CUDA modules and resolved kernel handles.
pub struct CudaKernels {
    ctx: Arc<CudaContext>,
    mod_elementwise: CuModule,
    mod_reductions: CuModule,
    mod_rope: CuModule,
    mod_transformer: CuModule,
    mod_paged_attention: CuModule,
    mod_fused_ops: CuModule,
    mod_gemm_tiled: CuModule,
    mod_quant_gemm: CuModule,

    // P02 core FP32 kernels
    fn_vector_add_f32: CuFunction,
    fn_silu_f32: CuFunction,
    fn_silu_mul_f32: CuFunction,
    fn_mem_copy_f32: CuFunction,
    fn_reduce_sum_f32: CuFunction,
    fn_softmax_f32: CuFunction,
    fn_rms_norm_f32: CuFunction,
    fn_rope_f32: CuFunction,

    // P03 typed FP32/FP16/BF16 Transformer kernels
    fn_embedding: TypedKernelTriple,
    fn_add_bias_inplace: TypedKernelTriple,
    fn_add_inplace: TypedKernelTriple,
    fn_silu_mul: TypedKernelTriple,
    fn_rms_norm: TypedKernelTriple,
    fn_rope: TypedKernelTriple,
    fn_transpose_shd_to_hsd: TypedKernelTriple,
    fn_kv_cache_append: TypedKernelTriple,
    fn_causal_gqa_attention: TypedKernelTriple,
    fn_slice_row: TypedKernelTriple,

    // P05 typed FP32/FP16/BF16 Paged KV & Paged GQA Attention kernels
    fn_paged_kv_write: TypedKernelTriple,
    fn_paged_kv_copy_block: TypedKernelTriple,
    fn_paged_gqa_attention: TypedKernelTriple,

    // P06 typed FP32/FP16/BF16 Ragged Batched Paged KV & Gather kernels
    fn_paged_kv_write_ragged: TypedKernelTriple,
    fn_paged_gqa_attention_ragged: TypedKernelTriple,
    fn_gather_rows: TypedKernelTriple,

    // P07-T02 fused ops, warp-cooperative & split-K paged attention, and tiled GEMM
    fn_fused_add_rms_norm: TypedKernelTriple,
    fn_fused_q_bias_rope: TypedKernelTriple,
    fn_fused_kv_bias_rope_paged_write_ragged: TypedKernelTriple,
    fn_paged_gqa_attention_ragged_v2: TypedKernelTriple,
    fn_paged_gqa_attention_splitk: TypedKernelTriple,
    fn_paged_gqa_splitk_reduce: TypedKernelTriple,
    fn_tiled_gemm_nt: TypedKernelTriple,

    // P08-T02 weight-only INT8 / INT4 dequantization & fused warp-cooperative GEMV/GEMM
    fn_dequant_w8: TypedKernelTriple,
    fn_dequant_w4: TypedKernelTriple,
    fn_w8a16_linear_nt: TypedKernelTriple,
    fn_w4a16_linear_nt: TypedKernelTriple,
}

/// GPU CSR metadata describing a packed ragged batch across `num_seqs` active sequences
/// (`total_tokens` flattened tokens with zero padding).
#[derive(Debug, Clone, Copy)]
pub struct RaggedPagedKvMeta<'a> {
    /// Per-token sequence index (`[total_tokens]`, each `< num_seqs`).
    pub token_seq_ids: &'a DeviceBuffer<u32>,
    /// Per-token logical sequence position (`[total_tokens]`; causal `attended_len = pos + 1`).
    pub token_positions: &'a DeviceBuffer<u32>,
    /// CSR-packed physical block IDs across all active sequences.
    pub flat_block_tables: &'a DeviceBuffer<u32>,
    /// Starting offset into `flat_block_tables` for each sequence (`[num_seqs]`).
    pub bt_offsets: &'a DeviceBuffer<u32>,
    /// Logical block count for each sequence (`[num_seqs]`).
    pub bt_lens: &'a DeviceBuffer<u32>,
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
    /// Loads the embedded native CUBIN modules into `ctx` and resolves all P02 & P03 kernels.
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

            let mut loaded_modules: Vec<CuModule> = Vec::with_capacity(7);
            let mut load_mod = |bytes: &[u8]| -> Result<CuModule> {
                match api.module_load_data(bytes) {
                    Ok(m) => {
                        loaded_modules.push(m);
                        Ok(m)
                    }
                    Err(err) => {
                        for m in loaded_modules.drain(..).rev() {
                            // SAFETY: Module was just loaded on the active context with no kernels running.
                            let _ = unsafe { api.module_unload(m) };
                        }
                        Err(err)
                    }
                }
            };

            let mod_elementwise = load_mod(embedded::ELEMENTWISE_CUBIN)?;
            let mod_reductions = load_mod(embedded::REDUCTIONS_CUBIN)?;
            let mod_rope = load_mod(embedded::ROPE_CUBIN)?;
            let mod_transformer = load_mod(embedded::TRANSFORMER_CUBIN)?;
            let mod_paged_attention = load_mod(embedded::PAGED_ATTENTION_CUBIN)?;
            let mod_fused_ops = load_mod(embedded::FUSED_OPS_CUBIN)?;
            let mod_gemm_tiled = load_mod(embedded::GEMM_TILED_CUBIN)?;
            let mod_quant_gemm = load_mod(embedded::QUANT_GEMM_CUBIN)?;

            let lookup = |module: CuModule, name: &CStr| -> Result<CuFunction> {
                // SAFETY: `module` is a live `CUmodule` loaded on the active context above.
                unsafe { api.module_get_function(module, name) }
            };

            let fn_vector_add_f32 = lookup(mod_elementwise, c"ferrum_vector_add_f32")?;
            let fn_silu_f32 = lookup(mod_elementwise, c"ferrum_silu_f32")?;
            let fn_silu_mul_f32 = lookup(mod_elementwise, c"ferrum_silu_mul_f32")?;
            let fn_mem_copy_f32 = lookup(mod_elementwise, c"ferrum_mem_copy_f32")?;
            let fn_reduce_sum_f32 = lookup(mod_reductions, c"ferrum_reduce_sum_f32")?;
            let fn_softmax_f32 = lookup(mod_reductions, c"ferrum_softmax_f32")?;
            let fn_rms_norm_f32 = lookup(mod_reductions, c"ferrum_rms_norm_f32")?;
            let fn_rope_f32 = lookup(mod_rope, c"ferrum_rope_f32")?;

            let fn_embedding = TypedKernelTriple {
                f32_fn: lookup(mod_transformer, c"ferrum_embedding_f32")?,
                f16_fn: lookup(mod_transformer, c"ferrum_embedding_f16")?,
                bf16_fn: lookup(mod_transformer, c"ferrum_embedding_bf16")?,
            };
            let fn_add_bias_inplace = TypedKernelTriple {
                f32_fn: lookup(mod_transformer, c"ferrum_add_bias_inplace_f32")?,
                f16_fn: lookup(mod_transformer, c"ferrum_add_bias_inplace_f16")?,
                bf16_fn: lookup(mod_transformer, c"ferrum_add_bias_inplace_bf16")?,
            };
            let fn_add_inplace = TypedKernelTriple {
                f32_fn: lookup(mod_transformer, c"ferrum_add_inplace_f32")?,
                f16_fn: lookup(mod_transformer, c"ferrum_add_inplace_f16")?,
                bf16_fn: lookup(mod_transformer, c"ferrum_add_inplace_bf16")?,
            };
            let fn_silu_mul = TypedKernelTriple {
                f32_fn: fn_silu_mul_f32,
                f16_fn: lookup(mod_transformer, c"ferrum_silu_mul_f16")?,
                bf16_fn: lookup(mod_transformer, c"ferrum_silu_mul_bf16")?,
            };
            let fn_rms_norm = TypedKernelTriple {
                f32_fn: fn_rms_norm_f32,
                f16_fn: lookup(mod_transformer, c"ferrum_rms_norm_f16")?,
                bf16_fn: lookup(mod_transformer, c"ferrum_rms_norm_bf16")?,
            };
            let fn_rope = TypedKernelTriple {
                f32_fn: fn_rope_f32,
                f16_fn: lookup(mod_transformer, c"ferrum_rope_f16")?,
                bf16_fn: lookup(mod_transformer, c"ferrum_rope_bf16")?,
            };
            let fn_transpose_shd_to_hsd = TypedKernelTriple {
                f32_fn: lookup(mod_transformer, c"ferrum_transpose_shd_to_hsd_f32")?,
                f16_fn: lookup(mod_transformer, c"ferrum_transpose_shd_to_hsd_f16")?,
                bf16_fn: lookup(mod_transformer, c"ferrum_transpose_shd_to_hsd_bf16")?,
            };
            let fn_kv_cache_append = TypedKernelTriple {
                f32_fn: lookup(mod_transformer, c"ferrum_kv_cache_append_f32")?,
                f16_fn: lookup(mod_transformer, c"ferrum_kv_cache_append_f16")?,
                bf16_fn: lookup(mod_transformer, c"ferrum_kv_cache_append_bf16")?,
            };
            let fn_causal_gqa_attention = TypedKernelTriple {
                f32_fn: lookup(mod_transformer, c"ferrum_causal_gqa_attention_f32")?,
                f16_fn: lookup(mod_transformer, c"ferrum_causal_gqa_attention_f16")?,
                bf16_fn: lookup(mod_transformer, c"ferrum_causal_gqa_attention_bf16")?,
            };
            let fn_slice_row = TypedKernelTriple {
                f32_fn: lookup(mod_transformer, c"ferrum_slice_row_f32")?,
                f16_fn: lookup(mod_transformer, c"ferrum_slice_row_f16")?,
                bf16_fn: lookup(mod_transformer, c"ferrum_slice_row_bf16")?,
            };
            let fn_paged_kv_write = TypedKernelTriple {
                f32_fn: lookup(mod_paged_attention, c"ferrum_paged_kv_write_f32")?,
                f16_fn: lookup(mod_paged_attention, c"ferrum_paged_kv_write_f16")?,
                bf16_fn: lookup(mod_paged_attention, c"ferrum_paged_kv_write_bf16")?,
            };
            let fn_paged_kv_copy_block = TypedKernelTriple {
                f32_fn: lookup(mod_paged_attention, c"ferrum_paged_kv_copy_block_f32")?,
                f16_fn: lookup(mod_paged_attention, c"ferrum_paged_kv_copy_block_f16")?,
                bf16_fn: lookup(mod_paged_attention, c"ferrum_paged_kv_copy_block_bf16")?,
            };
            let fn_paged_gqa_attention = TypedKernelTriple {
                f32_fn: lookup(mod_paged_attention, c"ferrum_paged_gqa_attention_f32")?,
                f16_fn: lookup(mod_paged_attention, c"ferrum_paged_gqa_attention_f16")?,
                bf16_fn: lookup(mod_paged_attention, c"ferrum_paged_gqa_attention_bf16")?,
            };
            let fn_paged_kv_write_ragged = TypedKernelTriple {
                f32_fn: lookup(mod_paged_attention, c"ferrum_paged_kv_write_ragged_f32")?,
                f16_fn: lookup(mod_paged_attention, c"ferrum_paged_kv_write_ragged_f16")?,
                bf16_fn: lookup(mod_paged_attention, c"ferrum_paged_kv_write_ragged_bf16")?,
            };
            let fn_paged_gqa_attention_ragged = TypedKernelTriple {
                f32_fn: lookup(
                    mod_paged_attention,
                    c"ferrum_paged_gqa_attention_ragged_f32",
                )?,
                f16_fn: lookup(
                    mod_paged_attention,
                    c"ferrum_paged_gqa_attention_ragged_f16",
                )?,
                bf16_fn: lookup(
                    mod_paged_attention,
                    c"ferrum_paged_gqa_attention_ragged_bf16",
                )?,
            };
            let fn_gather_rows = TypedKernelTriple {
                f32_fn: lookup(mod_paged_attention, c"ferrum_gather_rows_f32")?,
                f16_fn: lookup(mod_paged_attention, c"ferrum_gather_rows_f16")?,
                bf16_fn: lookup(mod_paged_attention, c"ferrum_gather_rows_bf16")?,
            };
            let fn_fused_add_rms_norm = TypedKernelTriple {
                f32_fn: lookup(mod_fused_ops, c"ferrum_fused_add_rms_norm_f32")?,
                f16_fn: lookup(mod_fused_ops, c"ferrum_fused_add_rms_norm_f16")?,
                bf16_fn: lookup(mod_fused_ops, c"ferrum_fused_add_rms_norm_bf16")?,
            };
            let fn_fused_q_bias_rope = TypedKernelTriple {
                f32_fn: lookup(mod_fused_ops, c"ferrum_fused_q_bias_rope_f32")?,
                f16_fn: lookup(mod_fused_ops, c"ferrum_fused_q_bias_rope_f16")?,
                bf16_fn: lookup(mod_fused_ops, c"ferrum_fused_q_bias_rope_bf16")?,
            };
            let fn_fused_kv_bias_rope_paged_write_ragged = TypedKernelTriple {
                f32_fn: lookup(
                    mod_fused_ops,
                    c"ferrum_fused_kv_bias_rope_paged_write_ragged_f32",
                )?,
                f16_fn: lookup(
                    mod_fused_ops,
                    c"ferrum_fused_kv_bias_rope_paged_write_ragged_f16",
                )?,
                bf16_fn: lookup(
                    mod_fused_ops,
                    c"ferrum_fused_kv_bias_rope_paged_write_ragged_bf16",
                )?,
            };
            let fn_paged_gqa_attention_ragged_v2 = TypedKernelTriple {
                f32_fn: lookup(
                    mod_paged_attention,
                    c"ferrum_paged_gqa_attention_ragged_v2_f32",
                )?,
                f16_fn: lookup(
                    mod_paged_attention,
                    c"ferrum_paged_gqa_attention_ragged_v2_f16",
                )?,
                bf16_fn: lookup(
                    mod_paged_attention,
                    c"ferrum_paged_gqa_attention_ragged_v2_bf16",
                )?,
            };
            let fn_paged_gqa_attention_splitk = TypedKernelTriple {
                f32_fn: lookup(
                    mod_paged_attention,
                    c"ferrum_paged_gqa_attention_splitk_f32",
                )?,
                f16_fn: lookup(
                    mod_paged_attention,
                    c"ferrum_paged_gqa_attention_splitk_f16",
                )?,
                bf16_fn: lookup(
                    mod_paged_attention,
                    c"ferrum_paged_gqa_attention_splitk_bf16",
                )?,
            };
            let fn_paged_gqa_splitk_reduce = TypedKernelTriple {
                f32_fn: lookup(mod_paged_attention, c"ferrum_paged_gqa_splitk_reduce_f32")?,
                f16_fn: lookup(mod_paged_attention, c"ferrum_paged_gqa_splitk_reduce_f16")?,
                bf16_fn: lookup(mod_paged_attention, c"ferrum_paged_gqa_splitk_reduce_bf16")?,
            };
            let fn_tiled_gemm_nt = TypedKernelTriple {
                f32_fn: lookup(mod_gemm_tiled, c"ferrum_tiled_gemm_nt_f32")?,
                f16_fn: lookup(mod_gemm_tiled, c"ferrum_tiled_gemm_nt_f16")?,
                bf16_fn: lookup(mod_gemm_tiled, c"ferrum_tiled_gemm_nt_bf16")?,
            };
            let fn_dequant_w8 = TypedKernelTriple {
                f32_fn: lookup(mod_quant_gemm, c"ferrum_dequant_w8_to_f32")?,
                f16_fn: lookup(mod_quant_gemm, c"ferrum_dequant_w8_to_f16")?,
                bf16_fn: lookup(mod_quant_gemm, c"ferrum_dequant_w8_to_bf16")?,
            };
            let fn_dequant_w4 = TypedKernelTriple {
                f32_fn: lookup(mod_quant_gemm, c"ferrum_dequant_w4_to_f32")?,
                f16_fn: lookup(mod_quant_gemm, c"ferrum_dequant_w4_to_f16")?,
                bf16_fn: lookup(mod_quant_gemm, c"ferrum_dequant_w4_to_bf16")?,
            };
            let fn_w8a16_linear_nt = TypedKernelTriple {
                f32_fn: lookup(mod_quant_gemm, c"ferrum_w8a16_linear_nt_f32")?,
                f16_fn: lookup(mod_quant_gemm, c"ferrum_w8a16_linear_nt_f16")?,
                bf16_fn: lookup(mod_quant_gemm, c"ferrum_w8a16_linear_nt_bf16")?,
            };
            let fn_w4a16_linear_nt = TypedKernelTriple {
                f32_fn: lookup(mod_quant_gemm, c"ferrum_w4a16_linear_nt_f32")?,
                f16_fn: lookup(mod_quant_gemm, c"ferrum_w4a16_linear_nt_f16")?,
                bf16_fn: lookup(mod_quant_gemm, c"ferrum_w4a16_linear_nt_bf16")?,
            };

            Ok(Self {
                ctx,
                mod_elementwise,
                mod_reductions,
                mod_rope,
                mod_transformer,
                mod_paged_attention,
                mod_fused_ops,
                mod_gemm_tiled,
                mod_quant_gemm,
                fn_vector_add_f32,
                fn_silu_f32,
                fn_silu_mul_f32,
                fn_mem_copy_f32,
                fn_reduce_sum_f32,
                fn_softmax_f32,
                fn_rms_norm_f32,
                fn_rope_f32,
                fn_embedding,
                fn_add_bias_inplace,
                fn_add_inplace,
                fn_silu_mul,
                fn_rms_norm,
                fn_rope,
                fn_transpose_shd_to_hsd,
                fn_kv_cache_append,
                fn_causal_gqa_attention,
                fn_slice_row,
                fn_paged_kv_write,
                fn_paged_kv_copy_block,
                fn_paged_gqa_attention,
                fn_paged_kv_write_ragged,
                fn_paged_gqa_attention_ragged,
                fn_gather_rows,
                fn_fused_add_rms_norm,
                fn_fused_q_bias_rope,
                fn_fused_kv_bias_rope_paged_write_ragged,
                fn_paged_gqa_attention_ragged_v2,
                fn_paged_gqa_attention_splitk,
                fn_paged_gqa_splitk_reduce,
                fn_tiled_gemm_nt,
                fn_dequant_w8,
                fn_dequant_w4,
                fn_w8a16_linear_nt,
                fn_w4a16_linear_nt,
            })
        }
    }

    // -----------------------------------------------------------------------
    // P02 FP32 kernels (preserved untouched for existing tests & benchmarks)
    // -----------------------------------------------------------------------

    /// Launches vectorized 128-bit streaming VRAM copy (`dst[i] = src[i]`) for empirical
    /// DRAM bandwidth measurement (P07-T01 Roofline baseline).
    pub fn mem_copy_f32(
        &self,
        src: &DeviceBuffer<f32>,
        dst: &mut DeviceBuffer<f32>,
        stream: &CudaStream,
    ) -> Result<()> {
        if src.len() != dst.len() {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "mem_copy_f32 requires equal lengths, got src={}, dst={}",
                    src.len(),
                    dst.len()
                ),
            });
        }
        let n = src.len();
        if n == 0 {
            return Ok(());
        }
        let work_items = n.div_ceil(4).max(1);
        let grid_x = checked_grid_1d(work_items, DEFAULT_BLOCK_SIZE, self.ctx.max_grid_dim_x())?
            .min(self.ctx.sm_count().saturating_mul(32).max(1));
        let mut src_ptr = src.device_ptr();
        let mut dst_ptr = dst.device_ptr();
        let mut n_u64 = n as u64;
        let mut params: [*mut c_void; 3] = [
            std::ptr::from_mut(&mut src_ptr).cast(),
            std::ptr::from_mut(&mut dst_ptr).cast(),
            std::ptr::from_mut(&mut n_u64).cast(),
        ];

        self.ctx.make_current()?;
        // SAFETY: Parameter layout matches `ferrum_mem_copy_f32(const float*, float*, unsigned long long)`
        // in `kernels/cuda/elementwise.cu`. `cuMemAlloc` aligns device allocations to >=256 bytes,
        // satisfying `float4` 16-byte alignment; bounds (`n`) and grid dims are validated above.
        unsafe {
            self.ctx.api().launch_kernel(
                self.fn_mem_copy_f32,
                [grid_x, 1, 1],
                [DEFAULT_BLOCK_SIZE, 1, 1],
                0,
                stream.raw(),
                &mut params,
            )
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

    /// Launches row-wise FP32 RMSNorm over `[rows, hidden]` with weight `[hidden]`.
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
        validate_rms_norm_args(rows, hidden, eps, x.len(), weight.len(), out.len())?;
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
        // SAFETY: Parameter layout matches `ferrum_rms_norm_f32` in `kernels/cuda/reductions.cu`.
        // Lengths, eps, and grid bounds are validated above.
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

    /// Launches half-split FP32 RoPE on contiguous `[batch, heads, seq_len, head_dim]`.
    pub fn rope_f32(
        &self,
        x: &DeviceBuffer<f32>,
        positions: &DeviceBuffer<u32>,
        out: &mut DeviceBuffer<f32>,
        dims: [usize; 4],
        rope_theta: f32,
        stream: &CudaStream,
    ) -> Result<()> {
        let expected = validate_rope_args(dims, positions.len(), rope_theta, x.len(), out.len())?;
        if expected == 0 {
            return Ok(());
        }

        let [batch, heads, seq_len, head_dim] = dims;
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

    // -----------------------------------------------------------------------
    // P03 typed FP32 / FP16 / BF16 Transformer kernels (all FP32 accumulation)
    // -----------------------------------------------------------------------

    /// Token embedding lookup (`out[s, h] = table[token_ids[s], h]`).
    #[allow(clippy::too_many_arguments)]
    pub fn embedding(
        &self,
        table: &GpuFloatBuffer,
        token_ids: &DeviceBuffer<u32>,
        out: &mut GpuFloatBuffer,
        vocab_size: usize,
        hidden: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let dtype = require_matching_dtype(table, &[out])?;
        let seq_len = token_ids.len();
        let expected_table = vocab_size
            .checked_mul(hidden)
            .ok_or(FerrumError::Overflow {
                context: "embedding table elements",
            })?;
        let expected_out = seq_len.checked_mul(hidden).ok_or(FerrumError::Overflow {
            context: "embedding output elements",
        })?;
        if table.len() != expected_table || out.len() != expected_out {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "embedding buffer mismatch for vocab={vocab_size}, seq={seq_len}, hidden={hidden}: table={}, out={}",
                    table.len(),
                    out.len()
                ),
            });
        }
        if expected_out == 0 {
            return Ok(());
        }

        let func = self.fn_embedding.select(dtype)?;
        let grid_x = checked_grid_1d(expected_out, DEFAULT_BLOCK_SIZE, self.ctx.max_grid_dim_x())?;
        let mut table_ptr = table.device_ptr();
        let mut ids_ptr = token_ids.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut s_u64 = seq_len as u64;
        let mut h_u64 = hidden as u64;
        let mut v_u64 = vocab_size as u64;
        let mut params: [*mut c_void; 6] = [
            std::ptr::from_mut(&mut table_ptr).cast(),
            std::ptr::from_mut(&mut ids_ptr).cast(),
            std::ptr::from_mut(&mut out_ptr).cast(),
            std::ptr::from_mut(&mut s_u64).cast(),
            std::ptr::from_mut(&mut h_u64).cast(),
            std::ptr::from_mut(&mut v_u64).cast(),
        ];

        self.ctx.make_current()?;
        // SAFETY: Parameter layout matches `ferrum_embedding_{f32,f16,bf16}` in `transformer.cu`.
        unsafe {
            self.ctx.api().launch_kernel(
                func,
                [grid_x, 1, 1],
                [DEFAULT_BLOCK_SIZE, 1, 1],
                0,
                stream.raw(),
                &mut params,
            )
        }
    }

    /// In-place 1-D bias broadcast: `data[row, col] += bias[col]`.
    pub fn add_bias_inplace(
        &self,
        data: &mut GpuFloatBuffer,
        bias: &GpuFloatBuffer,
        rows: usize,
        cols: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let dtype = require_matching_dtype(data, &[bias])?;
        if cols == 0 {
            return Err(FerrumError::InvalidShape {
                message: "add_bias_inplace requires cols > 0".to_string(),
            });
        }
        let total = rows.checked_mul(cols).ok_or(FerrumError::Overflow {
            context: "add_bias_inplace rows * cols",
        })?;
        if data.len() != total || bias.len() != cols {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "add_bias_inplace mismatch for [{rows}, {cols}]: data={}, bias={}",
                    data.len(),
                    bias.len()
                ),
            });
        }
        if total == 0 {
            return Ok(());
        }

        let func = self.fn_add_bias_inplace.select(dtype)?;
        let grid_x = checked_grid_1d(total, DEFAULT_BLOCK_SIZE, self.ctx.max_grid_dim_x())?;
        let mut data_ptr = data.device_ptr();
        let mut bias_ptr = bias.device_ptr();
        let mut rows_u64 = rows as u64;
        let mut cols_u64 = cols as u64;
        let mut params: [*mut c_void; 4] = [
            std::ptr::from_mut(&mut data_ptr).cast(),
            std::ptr::from_mut(&mut bias_ptr).cast(),
            std::ptr::from_mut(&mut rows_u64).cast(),
            std::ptr::from_mut(&mut cols_u64).cast(),
        ];

        self.ctx.make_current()?;
        // SAFETY: Parameter layout matches `ferrum_add_bias_inplace_{f32,f16,bf16}` in `transformer.cu`.
        unsafe {
            self.ctx.api().launch_kernel(
                func,
                [grid_x, 1, 1],
                [DEFAULT_BLOCK_SIZE, 1, 1],
                0,
                stream.raw(),
                &mut params,
            )
        }
    }

    /// In-place residual add: `dst[i] += rhs[i]`.
    pub fn add_inplace(
        &self,
        dst: &mut GpuFloatBuffer,
        rhs: &GpuFloatBuffer,
        stream: &CudaStream,
    ) -> Result<()> {
        let dtype = require_matching_dtype(dst, &[rhs])?;
        if dst.len() != rhs.len() {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "add_inplace requires equal lengths, got dst={}, rhs={}",
                    dst.len(),
                    rhs.len()
                ),
            });
        }
        let n = dst.len();
        if n == 0 {
            return Ok(());
        }

        let func = self.fn_add_inplace.select(dtype)?;
        let grid_x = checked_grid_1d(n, DEFAULT_BLOCK_SIZE, self.ctx.max_grid_dim_x())?;
        let mut dst_ptr = dst.device_ptr();
        let mut rhs_ptr = rhs.device_ptr();
        let mut n_u64 = n as u64;
        let mut params: [*mut c_void; 3] = [
            std::ptr::from_mut(&mut dst_ptr).cast(),
            std::ptr::from_mut(&mut rhs_ptr).cast(),
            std::ptr::from_mut(&mut n_u64).cast(),
        ];

        self.ctx.make_current()?;
        // SAFETY: Parameter layout matches `ferrum_add_inplace_{f32,f16,bf16}` in `transformer.cu`.
        unsafe {
            self.ctx.api().launch_kernel(
                func,
                [grid_x, 1, 1],
                [DEFAULT_BLOCK_SIZE, 1, 1],
                0,
                stream.raw(),
                &mut params,
            )
        }
    }

    /// Typed fused SwiGLU (`out = silu(gate) * up`) in `F32`, `F16`, or `Bf16`.
    pub fn silu_mul(
        &self,
        gate: &GpuFloatBuffer,
        up: &GpuFloatBuffer,
        out: &mut GpuFloatBuffer,
        stream: &CudaStream,
    ) -> Result<()> {
        let dtype = require_matching_dtype(gate, &[up, out])?;
        if gate.len() != up.len() || gate.len() != out.len() {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "silu_mul requires equal lengths, got gate={}, up={}, out={}",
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

        let func = self.fn_silu_mul.select(dtype)?;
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
        // SAFETY: Parameter layout matches `ferrum_silu_mul_{f32,f16,bf16}`.
        unsafe {
            self.ctx.api().launch_kernel(
                func,
                [grid_x, 1, 1],
                [DEFAULT_BLOCK_SIZE, 1, 1],
                0,
                stream.raw(),
                &mut params,
            )
        }
    }

    /// Typed RMSNorm over `[rows, hidden]` with FP32 variance accumulation.
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm(
        &self,
        x: &GpuFloatBuffer,
        weight: &GpuFloatBuffer,
        out: &mut GpuFloatBuffer,
        rows: usize,
        hidden: usize,
        eps: f32,
        stream: &CudaStream,
    ) -> Result<()> {
        let dtype = require_matching_dtype(x, &[weight, out])?;
        validate_rms_norm_args(rows, hidden, eps, x.len(), weight.len(), out.len())?;
        if rows == 0 {
            return Ok(());
        }

        let func = self.fn_rms_norm.select(dtype)?;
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
        // SAFETY: Parameter layout matches `ferrum_rms_norm_{f32,f16,bf16}`.
        unsafe {
            self.ctx.api().launch_kernel(
                func,
                [grid_x, 1, 1],
                [DEFAULT_BLOCK_SIZE, 1, 1],
                0,
                stream.raw(),
                &mut params,
            )
        }
    }

    /// Typed half-split RoPE on contiguous `[batch, heads, seq_len, head_dim]`.
    pub fn rope(
        &self,
        x: &GpuFloatBuffer,
        positions: &DeviceBuffer<u32>,
        out: &mut GpuFloatBuffer,
        dims: [usize; 4],
        rope_theta: f32,
        stream: &CudaStream,
    ) -> Result<()> {
        let dtype = require_matching_dtype(x, &[out])?;
        let expected = validate_rope_args(dims, positions.len(), rope_theta, x.len(), out.len())?;
        if expected == 0 {
            return Ok(());
        }

        let [batch, heads, seq_len, head_dim] = dims;
        let func = self.fn_rope.select(dtype)?;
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
        // SAFETY: Parameter layout matches `ferrum_rope_{f32,f16,bf16}`.
        unsafe {
            self.ctx.api().launch_kernel(
                func,
                [grid_x, 1, 1],
                [DEFAULT_BLOCK_SIZE, 1, 1],
                0,
                stream.raw(),
                &mut params,
            )
        }
    }

    /// Transposes head-split projections `[seq_len, heads, head_dim] -> [heads, seq_len, head_dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn transpose_shd_to_hsd(
        &self,
        src: &GpuFloatBuffer,
        dst: &mut GpuFloatBuffer,
        seq_len: usize,
        heads: usize,
        head_dim: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let dtype = require_matching_dtype(src, &[dst])?;
        let total = seq_len
            .checked_mul(heads)
            .and_then(|v| v.checked_mul(head_dim))
            .ok_or(FerrumError::Overflow {
                context: "transpose_shd_to_hsd elements",
            })?;
        if src.len() != total || dst.len() != total {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "transpose_shd_to_hsd mismatch for [{seq_len}, {heads}, {head_dim}]: src={}, dst={}",
                    src.len(),
                    dst.len()
                ),
            });
        }
        if total == 0 {
            return Ok(());
        }

        let func = self.fn_transpose_shd_to_hsd.select(dtype)?;
        let grid_x = checked_grid_1d(total, DEFAULT_BLOCK_SIZE, self.ctx.max_grid_dim_x())?;
        let mut src_ptr = src.device_ptr();
        let mut dst_ptr = dst.device_ptr();
        let mut s_u64 = seq_len as u64;
        let mut h_u64 = heads as u64;
        let mut d_u64 = head_dim as u64;
        let mut params: [*mut c_void; 5] = [
            std::ptr::from_mut(&mut src_ptr).cast(),
            std::ptr::from_mut(&mut dst_ptr).cast(),
            std::ptr::from_mut(&mut s_u64).cast(),
            std::ptr::from_mut(&mut h_u64).cast(),
            std::ptr::from_mut(&mut d_u64).cast(),
        ];

        self.ctx.make_current()?;
        // SAFETY: Parameter layout matches `ferrum_transpose_shd_to_hsd_{f32,f16,bf16}`.
        unsafe {
            self.ctx.api().launch_kernel(
                func,
                [grid_x, 1, 1],
                [DEFAULT_BLOCK_SIZE, 1, 1],
                0,
                stream.raw(),
                &mut params,
            )
        }
    }

    /// Appends new Keys and Values (`[H_kv, seq_len, D]`) into contiguous cache (`[H_kv, max_seq_len, D]`)
    /// starting at `start_pos`.
    #[allow(clippy::too_many_arguments)]
    pub fn kv_cache_append(
        &self,
        k_src: &GpuFloatBuffer,
        v_src: &GpuFloatBuffer,
        k_cache: &mut GpuFloatBuffer,
        v_cache: &mut GpuFloatBuffer,
        num_kv_heads: usize,
        seq_len: usize,
        head_dim: usize,
        max_seq_len: usize,
        start_pos: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let dtype = require_matching_dtype(k_src, &[v_src, k_cache, v_cache])?;
        let end_pos = start_pos
            .checked_add(seq_len)
            .ok_or(FerrumError::Overflow {
                context: "kv_cache_append end_pos",
            })?;
        if end_pos > max_seq_len {
            return Err(FerrumError::OutOfBounds {
                message: format!(
                    "kv_cache_append range {start_pos}..{end_pos} exceeds max_seq_len {max_seq_len}"
                ),
            });
        }
        let src_total = num_kv_heads
            .checked_mul(seq_len)
            .and_then(|v| v.checked_mul(head_dim))
            .ok_or(FerrumError::Overflow {
                context: "kv_cache_append src elements",
            })?;
        let cache_total = num_kv_heads
            .checked_mul(max_seq_len)
            .and_then(|v| v.checked_mul(head_dim))
            .ok_or(FerrumError::Overflow {
                context: "kv_cache_append cache elements",
            })?;
        if k_src.len() != src_total
            || v_src.len() != src_total
            || k_cache.len() != cache_total
            || v_cache.len() != cache_total
        {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "kv_cache_append buffer mismatch: expected src={src_total}, cache={cache_total}; got k_src={}, v_src={}, k_cache={}, v_cache={}",
                    k_src.len(),
                    v_src.len(),
                    k_cache.len(),
                    v_cache.len()
                ),
            });
        }
        if src_total == 0 {
            return Ok(());
        }

        let func = self.fn_kv_cache_append.select(dtype)?;
        let grid_x = checked_grid_1d(src_total, DEFAULT_BLOCK_SIZE, self.ctx.max_grid_dim_x())?;
        let mut ks_ptr = k_src.device_ptr();
        let mut vs_ptr = v_src.device_ptr();
        let mut kc_ptr = k_cache.device_ptr();
        let mut vc_ptr = v_cache.device_ptr();
        let mut hkv_u64 = num_kv_heads as u64;
        let mut s_u64 = seq_len as u64;
        let mut d_u64 = head_dim as u64;
        let mut max_s_u64 = max_seq_len as u64;
        let mut start_u64 = start_pos as u64;
        let mut params: [*mut c_void; 9] = [
            std::ptr::from_mut(&mut ks_ptr).cast(),
            std::ptr::from_mut(&mut vs_ptr).cast(),
            std::ptr::from_mut(&mut kc_ptr).cast(),
            std::ptr::from_mut(&mut vc_ptr).cast(),
            std::ptr::from_mut(&mut hkv_u64).cast(),
            std::ptr::from_mut(&mut s_u64).cast(),
            std::ptr::from_mut(&mut d_u64).cast(),
            std::ptr::from_mut(&mut max_s_u64).cast(),
            std::ptr::from_mut(&mut start_u64).cast(),
        ];

        self.ctx.make_current()?;
        // SAFETY: Parameter layout matches `ferrum_kv_cache_append_{f32,f16,bf16}`.
        unsafe {
            self.ctx.api().launch_kernel(
                func,
                [grid_x, 1, 1],
                [DEFAULT_BLOCK_SIZE, 1, 1],
                0,
                stream.raw(),
                &mut params,
            )
        }
    }

    /// Tiled online-softmax causal GQA attention reading contiguous KV cache and writing `[s_q, h_q * head_dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn causal_gqa_attention(
        &self,
        q: &GpuFloatBuffer,
        k_cache: &GpuFloatBuffer,
        v_cache: &GpuFloatBuffer,
        out: &mut GpuFloatBuffer,
        h_q: usize,
        h_kv: usize,
        s_q: usize,
        head_dim: usize,
        max_seq_len: usize,
        start_pos: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let dtype = require_matching_dtype(q, &[k_cache, v_cache, out])?;
        if h_q == 0 || h_kv == 0 || !h_q.is_multiple_of(h_kv) {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "causal_gqa_attention invalid GQA head counts: h_q={h_q}, h_kv={h_kv}"
                ),
            });
        }
        if head_dim == 0 {
            return Err(FerrumError::InvalidShape {
                message: "causal_gqa_attention requires head_dim > 0".to_string(),
            });
        }
        let end_pos = start_pos.checked_add(s_q).ok_or(FerrumError::Overflow {
            context: "causal_gqa_attention end_pos",
        })?;
        if end_pos > max_seq_len {
            return Err(FerrumError::OutOfBounds {
                message: format!(
                    "causal_gqa_attention end_pos ({end_pos}) exceeds max_seq_len ({max_seq_len})"
                ),
            });
        }
        let q_expected = h_q
            .checked_mul(s_q)
            .and_then(|v| v.checked_mul(head_dim))
            .ok_or(FerrumError::Overflow {
                context: "causal_gqa_attention Q elements",
            })?;
        let kv_expected = h_kv
            .checked_mul(max_seq_len)
            .and_then(|v| v.checked_mul(head_dim))
            .ok_or(FerrumError::Overflow {
                context: "causal_gqa_attention KV cache elements",
            })?;
        if q.len() != q_expected
            || out.len() != q_expected
            || k_cache.len() != kv_expected
            || v_cache.len() != kv_expected
        {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "causal_gqa_attention buffer mismatch: expected q/out={q_expected}, kv={kv_expected}; got q={}, out={}, k={}, v={}",
                    q.len(),
                    out.len(),
                    k_cache.len(),
                    v_cache.len()
                ),
            });
        }
        if s_q == 0 {
            return Ok(());
        }

        let dyn_smem_usize = head_dim
            .checked_mul(2)
            .and_then(|v| v.checked_mul(std::mem::size_of::<f32>()))
            .ok_or(FerrumError::Overflow {
                context: "causal_gqa_attention dynamic shared memory",
            })?;
        let dyn_smem = u32::try_from(dyn_smem_usize).map_err(|_| FerrumError::Overflow {
            context: "causal_gqa_attention dynamic shared memory u32",
        })?;
        let total_smem =
            dyn_smem
                .checked_add(ATTENTION_STATIC_SMEM_BYTES)
                .ok_or(FerrumError::Overflow {
                    context: "causal_gqa_attention total shared memory",
                })?;
        if total_smem > self.ctx.max_shared_memory_per_block() {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "causal_gqa_attention requires {total_smem} B shared memory, exceeding device limit {} B",
                    self.ctx.max_shared_memory_per_block()
                ),
            });
        }

        let grid_x = checked_rows_grid(s_q, self.ctx.max_grid_dim_x())?;
        let grid_y = u32::try_from(h_q).map_err(|_| FerrumError::Overflow {
            context: "causal_gqa_attention grid_y",
        })?;
        if grid_y > self.ctx.max_grid_dim_y() {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "h_q ({grid_y}) exceeds device MAX_GRID_DIM_Y ({})",
                    self.ctx.max_grid_dim_y()
                ),
            });
        }

        let func = self.fn_causal_gqa_attention.select(dtype)?;
        let mut q_ptr = q.device_ptr();
        let mut k_ptr = k_cache.device_ptr();
        let mut v_ptr = v_cache.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut hq_u64 = h_q as u64;
        let mut hkv_u64 = h_kv as u64;
        let mut sq_u64 = s_q as u64;
        let mut d_u64 = head_dim as u64;
        let mut max_s_u64 = max_seq_len as u64;
        let mut start_u64 = start_pos as u64;
        let mut params: [*mut c_void; 10] = [
            std::ptr::from_mut(&mut q_ptr).cast(),
            std::ptr::from_mut(&mut k_ptr).cast(),
            std::ptr::from_mut(&mut v_ptr).cast(),
            std::ptr::from_mut(&mut out_ptr).cast(),
            std::ptr::from_mut(&mut hq_u64).cast(),
            std::ptr::from_mut(&mut hkv_u64).cast(),
            std::ptr::from_mut(&mut sq_u64).cast(),
            std::ptr::from_mut(&mut d_u64).cast(),
            std::ptr::from_mut(&mut max_s_u64).cast(),
            std::ptr::from_mut(&mut start_u64).cast(),
        ];

        self.ctx.make_current()?;
        // SAFETY: Parameter layout matches `ferrum_causal_gqa_attention_{f32,f16,bf16}` in
        // `transformer.cu`. Dynamic shared memory (`2 * head_dim * 4 B`), grid limits,
        // GQA divisibility, and KV cache bounds are validated above.
        unsafe {
            self.ctx.api().launch_kernel(
                func,
                [grid_x, grid_y, 1],
                [DEFAULT_BLOCK_SIZE, 1, 1],
                dyn_smem,
                stream.raw(),
                &mut params,
            )
        }
    }

    /// Copies row `row_index` out of `[rows, cols]` into `[cols]`.
    #[allow(clippy::too_many_arguments)]
    pub fn slice_row(
        &self,
        src: &GpuFloatBuffer,
        dst: &mut GpuFloatBuffer,
        rows: usize,
        cols: usize,
        row_index: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let dtype = require_matching_dtype(src, &[dst])?;
        if row_index >= rows {
            return Err(FerrumError::OutOfBounds {
                message: format!("slice_row row_index {row_index} out of bounds for rows {rows}"),
            });
        }
        let expected_src = rows.checked_mul(cols).ok_or(FerrumError::Overflow {
            context: "slice_row src elements",
        })?;
        if src.len() != expected_src || dst.len() != cols {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "slice_row mismatch for [{rows}, {cols}]: src={}, dst={}",
                    src.len(),
                    dst.len()
                ),
            });
        }
        if cols == 0 {
            return Ok(());
        }

        let func = self.fn_slice_row.select(dtype)?;
        let grid_x = checked_grid_1d(cols, DEFAULT_BLOCK_SIZE, self.ctx.max_grid_dim_x())?;
        let mut src_ptr = src.device_ptr();
        let mut dst_ptr = dst.device_ptr();
        let mut row_u64 = row_index as u64;
        let mut cols_u64 = cols as u64;
        let mut params: [*mut c_void; 4] = [
            std::ptr::from_mut(&mut src_ptr).cast(),
            std::ptr::from_mut(&mut dst_ptr).cast(),
            std::ptr::from_mut(&mut row_u64).cast(),
            std::ptr::from_mut(&mut cols_u64).cast(),
        ];

        self.ctx.make_current()?;
        // SAFETY: Parameter layout matches `ferrum_slice_row_{f32,f16,bf16}` in `transformer.cu`.
        unsafe {
            self.ctx.api().launch_kernel(
                func,
                [grid_x, 1, 1],
                [DEFAULT_BLOCK_SIZE, 1, 1],
                0,
                stream.raw(),
                &mut params,
            )
        }
    }

    // -----------------------------------------------------------------------
    // P05 typed FP32 / FP16 / BF16 Paged KV & Paged GQA Attention kernels
    // -----------------------------------------------------------------------

    /// Scatters new K & V tensors (`[H_kv, seq_len, head_dim]`) into a paged physical pool
    /// (`[num_pool_blocks, H_kv, block_size, head_dim]`) via `block_table` at `start_pos`.
    #[allow(clippy::too_many_arguments)]
    pub fn paged_kv_write(
        &self,
        k_src: &GpuFloatBuffer,
        v_src: &GpuFloatBuffer,
        k_pool: &mut GpuFloatBuffer,
        v_pool: &mut GpuFloatBuffer,
        block_table: &DeviceBuffer<u32>,
        num_kv_heads: usize,
        seq_len: usize,
        head_dim: usize,
        block_size: usize,
        num_pool_blocks: usize,
        start_pos: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let dtype = require_matching_dtype(k_src, &[v_src, k_pool, v_pool])?;
        if num_kv_heads == 0 || head_dim == 0 || block_size == 0 || num_pool_blocks == 0 {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "paged_kv_write requires positive dimensions: h_kv={num_kv_heads}, head_dim={head_dim}, block_size={block_size}, num_pool_blocks={num_pool_blocks}"
                ),
            });
        }
        let end_pos = start_pos
            .checked_add(seq_len)
            .ok_or(FerrumError::Overflow {
                context: "paged_kv_write end_pos",
            })?;
        let table_capacity =
            block_table
                .len()
                .checked_mul(block_size)
                .ok_or(FerrumError::Overflow {
                    context: "paged_kv_write block_table token capacity",
                })?;
        if end_pos > table_capacity {
            return Err(FerrumError::OutOfBounds {
                message: format!(
                    "paged_kv_write range {start_pos}..{end_pos} exceeds block_table token capacity {table_capacity}"
                ),
            });
        }

        let src_total = num_kv_heads
            .checked_mul(seq_len)
            .and_then(|v| v.checked_mul(head_dim))
            .ok_or(FerrumError::Overflow {
                context: "paged_kv_write src elements",
            })?;
        let pool_total = num_pool_blocks
            .checked_mul(num_kv_heads)
            .and_then(|v| v.checked_mul(block_size))
            .and_then(|v| v.checked_mul(head_dim))
            .ok_or(FerrumError::Overflow {
                context: "paged_kv_write pool elements",
            })?;
        if k_src.len() != src_total
            || v_src.len() != src_total
            || k_pool.len() != pool_total
            || v_pool.len() != pool_total
        {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "paged_kv_write buffer mismatch: expected src={src_total}, pool={pool_total}; got k_src={}, v_src={}, k_pool={}, v_pool={}",
                    k_src.len(),
                    v_src.len(),
                    k_pool.len(),
                    v_pool.len()
                ),
            });
        }
        if src_total == 0 {
            return Ok(());
        }

        let func = self.fn_paged_kv_write.select(dtype)?;
        let grid_x = checked_grid_1d(src_total, DEFAULT_BLOCK_SIZE, self.ctx.max_grid_dim_x())?;
        let mut ks_ptr = k_src.device_ptr();
        let mut vs_ptr = v_src.device_ptr();
        let mut kp_ptr = k_pool.device_ptr();
        let mut vp_ptr = v_pool.device_ptr();
        let mut bt_ptr = block_table.device_ptr();
        let mut hkv_u64 = num_kv_heads as u64;
        let mut s_u64 = seq_len as u64;
        let mut d_u64 = head_dim as u64;
        let mut bs_u64 = block_size as u64;
        let mut nb_u64 = num_pool_blocks as u64;
        let mut nlb_u64 = block_table.len() as u64;
        let mut start_u64 = start_pos as u64;
        let mut params: [*mut c_void; 12] = [
            std::ptr::from_mut(&mut ks_ptr).cast(),
            std::ptr::from_mut(&mut vs_ptr).cast(),
            std::ptr::from_mut(&mut kp_ptr).cast(),
            std::ptr::from_mut(&mut vp_ptr).cast(),
            std::ptr::from_mut(&mut bt_ptr).cast(),
            std::ptr::from_mut(&mut hkv_u64).cast(),
            std::ptr::from_mut(&mut s_u64).cast(),
            std::ptr::from_mut(&mut d_u64).cast(),
            std::ptr::from_mut(&mut bs_u64).cast(),
            std::ptr::from_mut(&mut nb_u64).cast(),
            std::ptr::from_mut(&mut nlb_u64).cast(),
            std::ptr::from_mut(&mut start_u64).cast(),
        ];

        self.ctx.make_current()?;
        // SAFETY: Parameter layout matches `ferrum_paged_kv_write_{f32,f16,bf16}` in
        // `kernels/cuda/paged_attention.cu`. Buffer sizes, block_table bounds, and grid
        // dimensions are validated above.
        unsafe {
            self.ctx.api().launch_kernel(
                func,
                [grid_x, 1, 1],
                [DEFAULT_BLOCK_SIZE, 1, 1],
                0,
                stream.raw(),
                &mut params,
            )
        }
    }

    /// Copy-on-Write block copy on GPU: copies `valid_tokens` of K and V from `src_block`
    /// to `dst_block` inside one layer's `[num_pool_blocks, H_kv, block_size, head_dim]` pool.
    #[allow(clippy::too_many_arguments)]
    pub fn paged_kv_copy_block(
        &self,
        k_pool: &mut GpuFloatBuffer,
        v_pool: &mut GpuFloatBuffer,
        src_block: usize,
        dst_block: usize,
        num_kv_heads: usize,
        block_size: usize,
        valid_tokens: usize,
        head_dim: usize,
        num_pool_blocks: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let dtype = require_matching_dtype(k_pool, &[v_pool])?;
        if num_kv_heads == 0 || block_size == 0 || head_dim == 0 || num_pool_blocks == 0 {
            return Err(FerrumError::InvalidShape {
                message: "paged_kv_copy_block requires positive pool dimensions".to_string(),
            });
        }
        if src_block >= num_pool_blocks || dst_block >= num_pool_blocks {
            return Err(FerrumError::OutOfBounds {
                message: format!(
                    "paged_kv_copy_block block IDs src={src_block}, dst={dst_block} out of range for num_pool_blocks={num_pool_blocks}"
                ),
            });
        }
        if src_block == dst_block {
            return Err(FerrumError::invalid_input(format!(
                "paged_kv_copy_block requires distinct src_block and dst_block, both were {src_block}"
            )));
        }
        if valid_tokens > block_size {
            return Err(FerrumError::OutOfBounds {
                message: format!(
                    "paged_kv_copy_block valid_tokens ({valid_tokens}) exceeds block_size ({block_size})"
                ),
            });
        }
        let pool_total = num_pool_blocks
            .checked_mul(num_kv_heads)
            .and_then(|v| v.checked_mul(block_size))
            .and_then(|v| v.checked_mul(head_dim))
            .ok_or(FerrumError::Overflow {
                context: "paged_kv_copy_block pool elements",
            })?;
        if k_pool.len() != pool_total || v_pool.len() != pool_total {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "paged_kv_copy_block pool mismatch: expected {pool_total}, got k={}, v={}",
                    k_pool.len(),
                    v_pool.len()
                ),
            });
        }
        if valid_tokens == 0 {
            return Ok(());
        }

        let work_items = num_kv_heads
            .checked_mul(valid_tokens)
            .and_then(|v| v.checked_mul(head_dim))
            .ok_or(FerrumError::Overflow {
                context: "paged_kv_copy_block work items",
            })?;
        let func = self.fn_paged_kv_copy_block.select(dtype)?;
        let grid_x = checked_grid_1d(work_items, DEFAULT_BLOCK_SIZE, self.ctx.max_grid_dim_x())?;

        let mut kp_ptr = k_pool.device_ptr();
        let mut vp_ptr = v_pool.device_ptr();
        let mut src_u64 = src_block as u64;
        let mut dst_u64 = dst_block as u64;
        let mut hkv_u64 = num_kv_heads as u64;
        let mut bs_u64 = block_size as u64;
        let mut vt_u64 = valid_tokens as u64;
        let mut d_u64 = head_dim as u64;
        let mut params: [*mut c_void; 8] = [
            std::ptr::from_mut(&mut kp_ptr).cast(),
            std::ptr::from_mut(&mut vp_ptr).cast(),
            std::ptr::from_mut(&mut src_u64).cast(),
            std::ptr::from_mut(&mut dst_u64).cast(),
            std::ptr::from_mut(&mut hkv_u64).cast(),
            std::ptr::from_mut(&mut bs_u64).cast(),
            std::ptr::from_mut(&mut vt_u64).cast(),
            std::ptr::from_mut(&mut d_u64).cast(),
        ];

        self.ctx.make_current()?;
        // SAFETY: Parameter layout matches `ferrum_paged_kv_copy_block_{f32,f16,bf16}` in
        // `kernels/cuda/paged_attention.cu`. Disjoint block IDs (`src_block != dst_block`),
        // pool bounds, and `valid_tokens <= block_size` are validated above.
        unsafe {
            self.ctx.api().launch_kernel(
                func,
                [grid_x, 1, 1],
                [DEFAULT_BLOCK_SIZE, 1, 1],
                0,
                stream.raw(),
                &mut params,
            )
        }
    }

    /// Tiled online-softmax paged causal GQA attention reading non-contiguous physical
    /// blocks via `block_table` and writing `[s_q, h_q * head_dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn paged_gqa_attention(
        &self,
        q: &GpuFloatBuffer,
        k_pool: &GpuFloatBuffer,
        v_pool: &GpuFloatBuffer,
        block_table: &DeviceBuffer<u32>,
        out: &mut GpuFloatBuffer,
        h_q: usize,
        h_kv: usize,
        s_q: usize,
        head_dim: usize,
        block_size: usize,
        num_pool_blocks: usize,
        start_pos: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let dtype = require_matching_dtype(q, &[k_pool, v_pool, out])?;
        if h_q == 0 || h_kv == 0 || !h_q.is_multiple_of(h_kv) {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "paged_gqa_attention invalid GQA head counts: h_q={h_q}, h_kv={h_kv}"
                ),
            });
        }
        if head_dim == 0 || block_size == 0 || num_pool_blocks == 0 {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "paged_gqa_attention requires positive head_dim={head_dim}, block_size={block_size}, num_pool_blocks={num_pool_blocks}"
                ),
            });
        }
        let end_pos = start_pos.checked_add(s_q).ok_or(FerrumError::Overflow {
            context: "paged_gqa_attention end_pos",
        })?;
        let table_capacity =
            block_table
                .len()
                .checked_mul(block_size)
                .ok_or(FerrumError::Overflow {
                    context: "paged_gqa_attention block_table capacity",
                })?;
        if end_pos > table_capacity {
            return Err(FerrumError::OutOfBounds {
                message: format!(
                    "paged_gqa_attention end_pos ({end_pos}) exceeds block_table token capacity ({table_capacity})"
                ),
            });
        }

        let q_expected = h_q
            .checked_mul(s_q)
            .and_then(|v| v.checked_mul(head_dim))
            .ok_or(FerrumError::Overflow {
                context: "paged_gqa_attention Q elements",
            })?;
        let pool_expected = num_pool_blocks
            .checked_mul(h_kv)
            .and_then(|v| v.checked_mul(block_size))
            .and_then(|v| v.checked_mul(head_dim))
            .ok_or(FerrumError::Overflow {
                context: "paged_gqa_attention KV pool elements",
            })?;
        if q.len() != q_expected
            || out.len() != q_expected
            || k_pool.len() != pool_expected
            || v_pool.len() != pool_expected
        {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "paged_gqa_attention buffer mismatch: expected q/out={q_expected}, pool={pool_expected}; got q={}, out={}, k_pool={}, v_pool={}",
                    q.len(),
                    out.len(),
                    k_pool.len(),
                    v_pool.len()
                ),
            });
        }
        if s_q == 0 {
            return Ok(());
        }

        let dyn_smem_usize = head_dim
            .checked_mul(2)
            .and_then(|v| v.checked_mul(std::mem::size_of::<f32>()))
            .ok_or(FerrumError::Overflow {
                context: "paged_gqa_attention dynamic shared memory",
            })?;
        let dyn_smem = u32::try_from(dyn_smem_usize).map_err(|_| FerrumError::Overflow {
            context: "paged_gqa_attention dynamic shared memory u32",
        })?;
        let total_smem = dyn_smem
            .checked_add(PAGED_ATTENTION_STATIC_SMEM_BYTES)
            .ok_or(FerrumError::Overflow {
                context: "paged_gqa_attention total shared memory",
            })?;
        if total_smem > self.ctx.max_shared_memory_per_block() {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "paged_gqa_attention requires {total_smem} B shared memory, exceeding device limit {} B",
                    self.ctx.max_shared_memory_per_block()
                ),
            });
        }

        let grid_x = checked_rows_grid(s_q, self.ctx.max_grid_dim_x())?;
        let grid_y = u32::try_from(h_q).map_err(|_| FerrumError::Overflow {
            context: "paged_gqa_attention grid_y",
        })?;
        if grid_y > self.ctx.max_grid_dim_y() {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "h_q ({grid_y}) exceeds device MAX_GRID_DIM_Y ({})",
                    self.ctx.max_grid_dim_y()
                ),
            });
        }

        let func = self.fn_paged_gqa_attention.select(dtype)?;
        let mut q_ptr = q.device_ptr();
        let mut kp_ptr = k_pool.device_ptr();
        let mut vp_ptr = v_pool.device_ptr();
        let mut bt_ptr = block_table.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut hq_u64 = h_q as u64;
        let mut hkv_u64 = h_kv as u64;
        let mut sq_u64 = s_q as u64;
        let mut d_u64 = head_dim as u64;
        let mut bs_u64 = block_size as u64;
        let mut nb_u64 = num_pool_blocks as u64;
        let mut nlb_u64 = block_table.len() as u64;
        let mut start_u64 = start_pos as u64;
        let mut params: [*mut c_void; 13] = [
            std::ptr::from_mut(&mut q_ptr).cast(),
            std::ptr::from_mut(&mut kp_ptr).cast(),
            std::ptr::from_mut(&mut vp_ptr).cast(),
            std::ptr::from_mut(&mut bt_ptr).cast(),
            std::ptr::from_mut(&mut out_ptr).cast(),
            std::ptr::from_mut(&mut hq_u64).cast(),
            std::ptr::from_mut(&mut hkv_u64).cast(),
            std::ptr::from_mut(&mut sq_u64).cast(),
            std::ptr::from_mut(&mut d_u64).cast(),
            std::ptr::from_mut(&mut bs_u64).cast(),
            std::ptr::from_mut(&mut nb_u64).cast(),
            std::ptr::from_mut(&mut nlb_u64).cast(),
            std::ptr::from_mut(&mut start_u64).cast(),
        ];

        self.ctx.make_current()?;
        // SAFETY: Parameter layout matches `ferrum_paged_gqa_attention_{f32,f16,bf16}` in
        // `kernels/cuda/paged_attention.cu`. Shared memory, grid limits, GQA divisibility,
        // and block_table capacity are validated above.
        unsafe {
            self.ctx.api().launch_kernel(
                func,
                [grid_x, grid_y, 1],
                [DEFAULT_BLOCK_SIZE, 1, 1],
                dyn_smem,
                stream.raw(),
                &mut params,
            )
        }
    }

    // -----------------------------------------------------------------------
    // P06 typed FP32 / FP16 / BF16 Ragged Batched Paged KV & Gather kernels
    // -----------------------------------------------------------------------

    /// Scatters packed `k_src, v_src` (`[H_kv, total_tokens, head_dim]`) across `num_seqs`
    /// variable-length active sequences into physical paged pools via CSR [`RaggedPagedKvMeta`].
    #[allow(clippy::too_many_arguments)]
    pub fn paged_kv_write_ragged(
        &self,
        k_src: &GpuFloatBuffer,
        v_src: &GpuFloatBuffer,
        k_pool: &mut GpuFloatBuffer,
        v_pool: &mut GpuFloatBuffer,
        meta: RaggedPagedKvMeta<'_>,
        num_kv_heads: usize,
        total_tokens: usize,
        head_dim: usize,
        block_size: usize,
        num_pool_blocks: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let dtype = require_matching_dtype(k_src, &[v_src, k_pool, v_pool])?;
        if num_kv_heads == 0 || head_dim == 0 || block_size == 0 || num_pool_blocks == 0 {
            return Err(FerrumError::InvalidShape {
                message: "paged_kv_write_ragged requires positive pool and head dimensions"
                    .to_string(),
            });
        }
        let num_seqs = validate_ragged_meta(&meta, total_tokens)?;
        let src_total = num_kv_heads
            .checked_mul(total_tokens)
            .and_then(|v| v.checked_mul(head_dim))
            .ok_or(FerrumError::Overflow {
                context: "paged_kv_write_ragged src elements",
            })?;
        let pool_total = num_pool_blocks
            .checked_mul(num_kv_heads)
            .and_then(|v| v.checked_mul(block_size))
            .and_then(|v| v.checked_mul(head_dim))
            .ok_or(FerrumError::Overflow {
                context: "paged_kv_write_ragged pool elements",
            })?;
        if k_src.len() != src_total
            || v_src.len() != src_total
            || k_pool.len() != pool_total
            || v_pool.len() != pool_total
        {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "paged_kv_write_ragged buffer mismatch: expected src={src_total}, pool={pool_total}; got k_src={}, v_src={}, k_pool={}, v_pool={}",
                    k_src.len(),
                    v_src.len(),
                    k_pool.len(),
                    v_pool.len()
                ),
            });
        }
        if src_total == 0 {
            return Ok(());
        }

        let func = self.fn_paged_kv_write_ragged.select(dtype)?;
        let grid_x = checked_grid_1d(src_total, DEFAULT_BLOCK_SIZE, self.ctx.max_grid_dim_x())?;

        let mut ks_ptr = k_src.device_ptr();
        let mut vs_ptr = v_src.device_ptr();
        let mut kp_ptr = k_pool.device_ptr();
        let mut vp_ptr = v_pool.device_ptr();
        let mut seq_ptr = meta.token_seq_ids.device_ptr();
        let mut pos_ptr = meta.token_positions.device_ptr();
        let mut bt_ptr = meta.flat_block_tables.device_ptr();
        let mut off_ptr = meta.bt_offsets.device_ptr();
        let mut len_ptr = meta.bt_lens.device_ptr();
        let mut hkv_u64 = num_kv_heads as u64;
        let mut tt_u64 = total_tokens as u64;
        let mut d_u64 = head_dim as u64;
        let mut bs_u64 = block_size as u64;
        let mut nb_u64 = num_pool_blocks as u64;
        let mut ns_u64 = num_seqs as u64;
        let mut total_bt_u64 = meta.flat_block_tables.len() as u64;
        let mut params: [*mut c_void; 16] = [
            std::ptr::from_mut(&mut ks_ptr).cast(),
            std::ptr::from_mut(&mut vs_ptr).cast(),
            std::ptr::from_mut(&mut kp_ptr).cast(),
            std::ptr::from_mut(&mut vp_ptr).cast(),
            std::ptr::from_mut(&mut seq_ptr).cast(),
            std::ptr::from_mut(&mut pos_ptr).cast(),
            std::ptr::from_mut(&mut bt_ptr).cast(),
            std::ptr::from_mut(&mut off_ptr).cast(),
            std::ptr::from_mut(&mut len_ptr).cast(),
            std::ptr::from_mut(&mut hkv_u64).cast(),
            std::ptr::from_mut(&mut tt_u64).cast(),
            std::ptr::from_mut(&mut d_u64).cast(),
            std::ptr::from_mut(&mut bs_u64).cast(),
            std::ptr::from_mut(&mut nb_u64).cast(),
            std::ptr::from_mut(&mut ns_u64).cast(),
            std::ptr::from_mut(&mut total_bt_u64).cast(),
        ];

        self.ctx.make_current()?;
        // SAFETY: Parameter layout matches `ferrum_paged_kv_write_ragged_{f32,f16,bf16}` in
        // `kernels/cuda/paged_attention.cu`. Buffer sizes, CSR array lengths, and grid limits
        // are validated above; per-index bounds are also guarded inside the kernel.
        unsafe {
            self.ctx.api().launch_kernel(
                func,
                [grid_x, 1, 1],
                [DEFAULT_BLOCK_SIZE, 1, 1],
                0,
                stream.raw(),
                &mut params,
            )
        }
    }

    /// Tiled online-softmax ragged batched paged causal GQA attention across `num_seqs`
    /// variable-length active sequences (mixed chunked prefill & decode) in one launch.
    #[allow(clippy::too_many_arguments)]
    pub fn paged_gqa_attention_ragged(
        &self,
        q: &GpuFloatBuffer,
        k_pool: &GpuFloatBuffer,
        v_pool: &GpuFloatBuffer,
        meta: RaggedPagedKvMeta<'_>,
        out: &mut GpuFloatBuffer,
        h_q: usize,
        h_kv: usize,
        total_tokens: usize,
        head_dim: usize,
        block_size: usize,
        num_pool_blocks: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let dtype = require_matching_dtype(q, &[k_pool, v_pool, out])?;
        if h_q == 0 || h_kv == 0 || !h_q.is_multiple_of(h_kv) {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "paged_gqa_attention_ragged invalid GQA head counts: h_q={h_q}, h_kv={h_kv}"
                ),
            });
        }
        if head_dim == 0 || block_size == 0 || num_pool_blocks == 0 {
            return Err(FerrumError::InvalidShape {
                message: "paged_gqa_attention_ragged requires positive head_dim, block_size, num_pool_blocks".to_string(),
            });
        }
        let num_seqs = validate_ragged_meta(&meta, total_tokens)?;
        let q_expected = h_q
            .checked_mul(total_tokens)
            .and_then(|v| v.checked_mul(head_dim))
            .ok_or(FerrumError::Overflow {
                context: "paged_gqa_attention_ragged Q elements",
            })?;
        let pool_expected = num_pool_blocks
            .checked_mul(h_kv)
            .and_then(|v| v.checked_mul(block_size))
            .and_then(|v| v.checked_mul(head_dim))
            .ok_or(FerrumError::Overflow {
                context: "paged_gqa_attention_ragged pool elements",
            })?;
        if q.len() != q_expected
            || out.len() != q_expected
            || k_pool.len() != pool_expected
            || v_pool.len() != pool_expected
        {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "paged_gqa_attention_ragged buffer mismatch: expected q/out={q_expected}, pool={pool_expected}; got q={}, out={}, k_pool={}, v_pool={}",
                    q.len(),
                    out.len(),
                    k_pool.len(),
                    v_pool.len()
                ),
            });
        }
        if total_tokens == 0 {
            return Ok(());
        }

        let dyn_smem_usize = head_dim
            .checked_mul(2)
            .and_then(|v| v.checked_mul(std::mem::size_of::<f32>()))
            .ok_or(FerrumError::Overflow {
                context: "paged_gqa_attention_ragged dynamic shared memory",
            })?;
        let dyn_smem = u32::try_from(dyn_smem_usize).map_err(|_| FerrumError::Overflow {
            context: "paged_gqa_attention_ragged dynamic shared memory u32",
        })?;
        let total_smem = dyn_smem
            .checked_add(PAGED_ATTENTION_STATIC_SMEM_BYTES)
            .ok_or(FerrumError::Overflow {
                context: "paged_gqa_attention_ragged total shared memory",
            })?;
        if total_smem > self.ctx.max_shared_memory_per_block() {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "paged_gqa_attention_ragged requires {total_smem} B shared memory, exceeding device limit {} B",
                    self.ctx.max_shared_memory_per_block()
                ),
            });
        }

        let grid_x = checked_rows_grid(total_tokens, self.ctx.max_grid_dim_x())?;
        let grid_y = u32::try_from(h_q).map_err(|_| FerrumError::Overflow {
            context: "paged_gqa_attention_ragged grid_y",
        })?;
        if grid_y > self.ctx.max_grid_dim_y() {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "h_q ({grid_y}) exceeds device MAX_GRID_DIM_Y ({})",
                    self.ctx.max_grid_dim_y()
                ),
            });
        }

        let func = self.fn_paged_gqa_attention_ragged.select(dtype)?;
        let mut q_ptr = q.device_ptr();
        let mut kp_ptr = k_pool.device_ptr();
        let mut vp_ptr = v_pool.device_ptr();
        let mut seq_ptr = meta.token_seq_ids.device_ptr();
        let mut pos_ptr = meta.token_positions.device_ptr();
        let mut bt_ptr = meta.flat_block_tables.device_ptr();
        let mut off_ptr = meta.bt_offsets.device_ptr();
        let mut len_ptr = meta.bt_lens.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut hq_u64 = h_q as u64;
        let mut hkv_u64 = h_kv as u64;
        let mut tt_u64 = total_tokens as u64;
        let mut d_u64 = head_dim as u64;
        let mut bs_u64 = block_size as u64;
        let mut nb_u64 = num_pool_blocks as u64;
        let mut ns_u64 = num_seqs as u64;
        let mut total_bt_u64 = meta.flat_block_tables.len() as u64;
        let mut params: [*mut c_void; 17] = [
            std::ptr::from_mut(&mut q_ptr).cast(),
            std::ptr::from_mut(&mut kp_ptr).cast(),
            std::ptr::from_mut(&mut vp_ptr).cast(),
            std::ptr::from_mut(&mut seq_ptr).cast(),
            std::ptr::from_mut(&mut pos_ptr).cast(),
            std::ptr::from_mut(&mut bt_ptr).cast(),
            std::ptr::from_mut(&mut off_ptr).cast(),
            std::ptr::from_mut(&mut len_ptr).cast(),
            std::ptr::from_mut(&mut out_ptr).cast(),
            std::ptr::from_mut(&mut hq_u64).cast(),
            std::ptr::from_mut(&mut hkv_u64).cast(),
            std::ptr::from_mut(&mut tt_u64).cast(),
            std::ptr::from_mut(&mut d_u64).cast(),
            std::ptr::from_mut(&mut bs_u64).cast(),
            std::ptr::from_mut(&mut nb_u64).cast(),
            std::ptr::from_mut(&mut ns_u64).cast(),
            std::ptr::from_mut(&mut total_bt_u64).cast(),
        ];

        self.ctx.make_current()?;
        // SAFETY: Parameter layout matches `ferrum_paged_gqa_attention_ragged_{f32,f16,bf16}` in
        // `kernels/cuda/paged_attention.cu`. Shared memory, grid limits, GQA divisibility,
        // and CSR array lengths are validated above.
        unsafe {
            self.ctx.api().launch_kernel(
                func,
                [grid_x, grid_y, 1],
                [DEFAULT_BLOCK_SIZE, 1, 1],
                dyn_smem,
                stream.raw(),
                &mut params,
            )
        }
    }

    /// Gathers `row_indices.len()` rows out of `src[total_rows, cols]` into `dst[num_indices, cols]`.
    #[allow(clippy::too_many_arguments)]
    pub fn gather_rows(
        &self,
        src: &GpuFloatBuffer,
        row_indices: &DeviceBuffer<u32>,
        dst: &mut GpuFloatBuffer,
        total_rows: usize,
        cols: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let dtype = require_matching_dtype(src, &[dst])?;
        let num_indices = row_indices.len();
        let expected_src = total_rows.checked_mul(cols).ok_or(FerrumError::Overflow {
            context: "gather_rows src elements",
        })?;
        let expected_dst = num_indices.checked_mul(cols).ok_or(FerrumError::Overflow {
            context: "gather_rows dst elements",
        })?;
        if src.len() != expected_src || dst.len() != expected_dst {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "gather_rows buffer mismatch: expected src={expected_src}, dst={expected_dst}; got src={}, dst={}",
                    src.len(),
                    dst.len()
                ),
            });
        }
        if expected_dst == 0 {
            return Ok(());
        }

        let func = self.fn_gather_rows.select(dtype)?;
        let grid_x = checked_grid_1d(expected_dst, DEFAULT_BLOCK_SIZE, self.ctx.max_grid_dim_x())?;
        let mut src_ptr = src.device_ptr();
        let mut idx_ptr = row_indices.device_ptr();
        let mut dst_ptr = dst.device_ptr();
        let mut total_rows_u64 = total_rows as u64;
        let mut num_indices_u64 = num_indices as u64;
        let mut cols_u64 = cols as u64;
        let mut params: [*mut c_void; 6] = [
            std::ptr::from_mut(&mut src_ptr).cast(),
            std::ptr::from_mut(&mut idx_ptr).cast(),
            std::ptr::from_mut(&mut dst_ptr).cast(),
            std::ptr::from_mut(&mut total_rows_u64).cast(),
            std::ptr::from_mut(&mut num_indices_u64).cast(),
            std::ptr::from_mut(&mut cols_u64).cast(),
        ];

        self.ctx.make_current()?;
        // SAFETY: Parameter layout matches `ferrum_gather_rows_{f32,f16,bf16}` in
        // `kernels/cuda/paged_attention.cu`. Buffer lengths and grid dimensions are validated above.
        unsafe {
            self.ctx.api().launch_kernel(
                func,
                [grid_x, 1, 1],
                [DEFAULT_BLOCK_SIZE, 1, 1],
                0,
                stream.raw(),
                &mut params,
            )
        }
    }

    // -----------------------------------------------------------------------
    // P07-T02 Fused Transformer Ops, Warp-Coop/Split-K Attention & Tiled GEMM
    // -----------------------------------------------------------------------

    /// Fused in-place residual add + RMSNorm:
    /// `h[r, c] += residual[r, c]; norm_out[r, c] = rms_norm(h[r, :]) * weight[c]`.
    #[allow(clippy::too_many_arguments)]
    pub fn fused_add_rms_norm(
        &self,
        h: &mut GpuFloatBuffer,
        residual: &GpuFloatBuffer,
        weight: &GpuFloatBuffer,
        norm_out: &mut GpuFloatBuffer,
        rows: usize,
        hidden: usize,
        eps: f32,
        stream: &CudaStream,
    ) -> Result<()> {
        let dtype = require_matching_dtype(h, &[residual, weight, norm_out])?;
        validate_rms_norm_args(rows, hidden, eps, h.len(), weight.len(), norm_out.len())?;
        if residual.len() != h.len() {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "fused_add_rms_norm residual length ({}) != h length ({})",
                    residual.len(),
                    h.len()
                ),
            });
        }
        if rows == 0 {
            return Ok(());
        }

        let func = self.fn_fused_add_rms_norm.select(dtype)?;
        let grid_x = checked_rows_grid(rows, self.ctx.max_grid_dim_x())?;
        let mut h_ptr = h.device_ptr();
        let mut res_ptr = residual.device_ptr();
        let mut w_ptr = weight.device_ptr();
        let mut out_ptr = norm_out.device_ptr();
        let mut rows_u64 = rows as u64;
        let mut hidden_u64 = hidden as u64;
        let mut eps_val = eps;
        let mut params: [*mut c_void; 7] = [
            std::ptr::from_mut(&mut h_ptr).cast(),
            std::ptr::from_mut(&mut res_ptr).cast(),
            std::ptr::from_mut(&mut w_ptr).cast(),
            std::ptr::from_mut(&mut out_ptr).cast(),
            std::ptr::from_mut(&mut rows_u64).cast(),
            std::ptr::from_mut(&mut hidden_u64).cast(),
            std::ptr::from_mut(&mut eps_val).cast(),
        ];

        self.ctx.make_current()?;
        // SAFETY: Parameter layout matches `ferrum_fused_add_rms_norm_{f32,f16,bf16}` in `fused_ops.cu`.
        // Matching dtypes, lengths, `eps`, and grid bounds are validated above.
        unsafe {
            self.ctx.api().launch_kernel(
                func,
                [grid_x, 1, 1],
                [DEFAULT_BLOCK_SIZE, 1, 1],
                0,
                stream.raw(),
                &mut params,
            )
        }
    }

    /// Fused Q bias + `[T, H_q, D] -> [H_q, T, D]` transpose + fast FP32 half-split RoPE.
    #[allow(clippy::too_many_arguments)]
    pub fn fused_q_bias_rope(
        &self,
        q_shd: &GpuFloatBuffer,
        q_bias: Option<&GpuFloatBuffer>,
        positions: &DeviceBuffer<u32>,
        q_rot: &mut GpuFloatBuffer,
        total_tokens: usize,
        h_q: usize,
        head_dim: usize,
        rope_theta: f32,
        stream: &CudaStream,
    ) -> Result<()> {
        let dtype = match q_bias {
            Some(b) => require_matching_dtype(q_shd, &[b, q_rot])?,
            None => require_matching_dtype(q_shd, &[q_rot])?,
        };
        if h_q == 0 || head_dim == 0 || !head_dim.is_multiple_of(2) {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "fused_q_bias_rope requires h_q > 0 and even head_dim > 0, got h_q={h_q}, head_dim={head_dim}"
                ),
            });
        }
        if !rope_theta.is_finite() || rope_theta <= 0.0 {
            return Err(FerrumError::invalid_input(format!(
                "fused_q_bias_rope requires finite rope_theta > 0, got {rope_theta}"
            )));
        }
        if positions.len() != total_tokens {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "fused_q_bias_rope positions len ({}) != total_tokens ({total_tokens})",
                    positions.len()
                ),
            });
        }
        let q_dim = h_q.checked_mul(head_dim).ok_or(FerrumError::Overflow {
            context: "fused_q_bias_rope q_dim",
        })?;
        let total_elems = total_tokens
            .checked_mul(q_dim)
            .ok_or(FerrumError::Overflow {
                context: "fused_q_bias_rope total_elems",
            })?;
        if q_shd.len() != total_elems || q_rot.len() != total_elems {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "fused_q_bias_rope buffer mismatch: expected {total_elems}, q_shd={}, q_rot={}",
                    q_shd.len(),
                    q_rot.len()
                ),
            });
        }
        if let Some(b) = q_bias
            && b.len() != q_dim
        {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "fused_q_bias_rope q_bias len ({}) != q_dim ({q_dim})",
                    b.len()
                ),
            });
        }
        if total_elems == 0 {
            return Ok(());
        }

        let func = self.fn_fused_q_bias_rope.select(dtype)?;
        let total_pairs = total_elems / 2;
        let grid_x = checked_grid_1d(total_pairs, DEFAULT_BLOCK_SIZE, self.ctx.max_grid_dim_x())?;
        let mut q_ptr = q_shd.device_ptr();
        let mut bias_ptr: u64 = q_bias.map_or(0, GpuFloatBuffer::device_ptr);
        let mut pos_ptr = positions.device_ptr();
        let mut out_ptr = q_rot.device_ptr();
        let mut t_u64 = total_tokens as u64;
        let mut hq_u64 = h_q as u64;
        let mut d_u64 = head_dim as u64;
        let mut log_theta = rope_theta.ln();
        let mut params: [*mut c_void; 8] = [
            std::ptr::from_mut(&mut q_ptr).cast(),
            std::ptr::from_mut(&mut bias_ptr).cast(),
            std::ptr::from_mut(&mut pos_ptr).cast(),
            std::ptr::from_mut(&mut out_ptr).cast(),
            std::ptr::from_mut(&mut t_u64).cast(),
            std::ptr::from_mut(&mut hq_u64).cast(),
            std::ptr::from_mut(&mut d_u64).cast(),
            std::ptr::from_mut(&mut log_theta).cast(),
        ];

        self.ctx.make_current()?;
        // SAFETY: Parameter layout matches `ferrum_fused_q_bias_rope_{f32,f16,bf16}` in `fused_ops.cu`.
        unsafe {
            self.ctx.api().launch_kernel(
                func,
                [grid_x, 1, 1],
                [DEFAULT_BLOCK_SIZE, 1, 1],
                0,
                stream.raw(),
                &mut params,
            )
        }
    }

    /// Fused K/V bias + fast FP32 K-RoPE + ragged CSR paged KV pool scatter.
    #[allow(clippy::too_many_arguments)]
    pub fn fused_kv_bias_rope_paged_write_ragged(
        &self,
        k_shd: &GpuFloatBuffer,
        k_bias: Option<&GpuFloatBuffer>,
        v_shd: &GpuFloatBuffer,
        v_bias: Option<&GpuFloatBuffer>,
        k_pool: &mut GpuFloatBuffer,
        v_pool: &mut GpuFloatBuffer,
        meta: RaggedPagedKvMeta<'_>,
        num_kv_heads: usize,
        total_tokens: usize,
        head_dim: usize,
        block_size: usize,
        num_pool_blocks: usize,
        rope_theta: f32,
        stream: &CudaStream,
    ) -> Result<()> {
        let mut refs: Vec<&GpuFloatBuffer> = vec![v_shd, k_pool, v_pool];
        if let Some(kb) = k_bias {
            refs.push(kb);
        }
        if let Some(vb) = v_bias {
            refs.push(vb);
        }
        let dtype = require_matching_dtype(k_shd, &refs)?;
        if num_kv_heads == 0 || head_dim == 0 || !head_dim.is_multiple_of(2) || block_size == 0 {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "fused_kv_bias_rope_paged_write_ragged invalid dims: h_kv={num_kv_heads}, head_dim={head_dim}, block_size={block_size}"
                ),
            });
        }
        if !rope_theta.is_finite() || rope_theta <= 0.0 {
            return Err(FerrumError::invalid_input(format!(
                "fused_kv_bias_rope_paged_write_ragged requires finite rope_theta > 0, got {rope_theta}"
            )));
        }
        let num_seqs = validate_ragged_meta(&meta, total_tokens)?;
        let kv_dim = num_kv_heads
            .checked_mul(head_dim)
            .ok_or(FerrumError::Overflow {
                context: "fused_kv_bias_rope kv_dim",
            })?;
        let src_elems = total_tokens
            .checked_mul(kv_dim)
            .ok_or(FerrumError::Overflow {
                context: "fused_kv_bias_rope src_elems",
            })?;
        let pool_elems = num_pool_blocks
            .checked_mul(num_kv_heads)
            .and_then(|v| v.checked_mul(block_size))
            .and_then(|v| v.checked_mul(head_dim))
            .ok_or(FerrumError::Overflow {
                context: "fused_kv_bias_rope pool_elems",
            })?;
        if k_shd.len() != src_elems || v_shd.len() != src_elems {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "fused_kv_bias_rope src mismatch: expected {src_elems}, k={}, v={}",
                    k_shd.len(),
                    v_shd.len()
                ),
            });
        }
        if k_pool.len() != pool_elems || v_pool.len() != pool_elems {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "fused_kv_bias_rope pool mismatch: expected {pool_elems}, k_pool={}, v_pool={}",
                    k_pool.len(),
                    v_pool.len()
                ),
            });
        }
        if let Some(kb) = k_bias
            && kb.len() != kv_dim
        {
            return Err(FerrumError::InvalidShape {
                message: format!("k_bias len ({}) != kv_dim ({kv_dim})", kb.len()),
            });
        }
        if let Some(vb) = v_bias
            && vb.len() != kv_dim
        {
            return Err(FerrumError::InvalidShape {
                message: format!("v_bias len ({}) != kv_dim ({kv_dim})", vb.len()),
            });
        }
        if src_elems == 0 {
            return Ok(());
        }

        let func = self
            .fn_fused_kv_bias_rope_paged_write_ragged
            .select(dtype)?;
        let total_pairs = src_elems / 2;
        let grid_x = checked_grid_1d(total_pairs, DEFAULT_BLOCK_SIZE, self.ctx.max_grid_dim_x())?;
        let mut k_ptr = k_shd.device_ptr();
        let mut kb_ptr: u64 = k_bias.map_or(0, GpuFloatBuffer::device_ptr);
        let mut v_ptr = v_shd.device_ptr();
        let mut vb_ptr: u64 = v_bias.map_or(0, GpuFloatBuffer::device_ptr);
        let mut kp_ptr = k_pool.device_ptr();
        let mut vp_ptr = v_pool.device_ptr();
        let mut seq_ptr = meta.token_seq_ids.device_ptr();
        let mut pos_ptr = meta.token_positions.device_ptr();
        let mut bt_ptr = meta.flat_block_tables.device_ptr();
        let mut off_ptr = meta.bt_offsets.device_ptr();
        let mut len_ptr = meta.bt_lens.device_ptr();
        let mut hkv_u64 = num_kv_heads as u64;
        let mut tok_u64 = total_tokens as u64;
        let mut d_u64 = head_dim as u64;
        let mut bs_u64 = block_size as u64;
        let mut npb_u64 = num_pool_blocks as u64;
        let mut nseq_u64 = num_seqs as u64;
        let mut nbt_u64 = meta.flat_block_tables.len() as u64;
        let mut log_theta = rope_theta.ln();
        let mut params: [*mut c_void; 19] = [
            std::ptr::from_mut(&mut k_ptr).cast(),
            std::ptr::from_mut(&mut kb_ptr).cast(),
            std::ptr::from_mut(&mut v_ptr).cast(),
            std::ptr::from_mut(&mut vb_ptr).cast(),
            std::ptr::from_mut(&mut kp_ptr).cast(),
            std::ptr::from_mut(&mut vp_ptr).cast(),
            std::ptr::from_mut(&mut seq_ptr).cast(),
            std::ptr::from_mut(&mut pos_ptr).cast(),
            std::ptr::from_mut(&mut bt_ptr).cast(),
            std::ptr::from_mut(&mut off_ptr).cast(),
            std::ptr::from_mut(&mut len_ptr).cast(),
            std::ptr::from_mut(&mut hkv_u64).cast(),
            std::ptr::from_mut(&mut tok_u64).cast(),
            std::ptr::from_mut(&mut d_u64).cast(),
            std::ptr::from_mut(&mut bs_u64).cast(),
            std::ptr::from_mut(&mut npb_u64).cast(),
            std::ptr::from_mut(&mut nseq_u64).cast(),
            std::ptr::from_mut(&mut nbt_u64).cast(),
            std::ptr::from_mut(&mut log_theta).cast(),
        ];

        self.ctx.make_current()?;
        // SAFETY: Parameter layout matches `ferrum_fused_kv_bias_rope_paged_write_ragged_{f32,f16,bf16}` in `fused_ops.cu`.
        unsafe {
            self.ctx.api().launch_kernel(
                func,
                [grid_x, 1, 1],
                [DEFAULT_BLOCK_SIZE, 1, 1],
                0,
                stream.raw(),
                &mut params,
            )
        }
    }

    /// Warp-cooperative coalesced ragged paged causal GQA attention (single-split v2).
    ///
    /// Requires `0 < head_dim <= 256` (fits completely in 8 FP32 registers/lane with
    /// zero `__syncthreads()` inside the KV loop).
    #[allow(clippy::too_many_arguments)]
    pub fn paged_gqa_attention_ragged_v2(
        &self,
        q: &GpuFloatBuffer,
        k_pool: &GpuFloatBuffer,
        v_pool: &GpuFloatBuffer,
        meta: RaggedPagedKvMeta<'_>,
        out: &mut GpuFloatBuffer,
        h_q: usize,
        h_kv: usize,
        total_tokens: usize,
        head_dim: usize,
        block_size: usize,
        num_pool_blocks: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let (dtype, num_seqs, dyn_smem_bytes, grid_x, grid_y) = validate_warp_coop_paged_attn(
            &self.ctx,
            q,
            k_pool,
            v_pool,
            &meta,
            out,
            h_q,
            h_kv,
            total_tokens,
            head_dim,
            block_size,
            num_pool_blocks,
        )?;
        if total_tokens == 0 {
            return Ok(());
        }

        let func = self.fn_paged_gqa_attention_ragged_v2.select(dtype)?;
        let mut q_ptr = q.device_ptr();
        let mut kp_ptr = k_pool.device_ptr();
        let mut vp_ptr = v_pool.device_ptr();
        let mut seq_ptr = meta.token_seq_ids.device_ptr();
        let mut pos_ptr = meta.token_positions.device_ptr();
        let mut bt_ptr = meta.flat_block_tables.device_ptr();
        let mut off_ptr = meta.bt_offsets.device_ptr();
        let mut len_ptr = meta.bt_lens.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut hq_u64 = h_q as u64;
        let mut hkv_u64 = h_kv as u64;
        let mut tok_u64 = total_tokens as u64;
        let mut d_u64 = head_dim as u64;
        let mut bs_u64 = block_size as u64;
        let mut npb_u64 = num_pool_blocks as u64;
        let mut nseq_u64 = num_seqs as u64;
        let mut nbt_u64 = meta.flat_block_tables.len() as u64;
        let mut params: [*mut c_void; 17] = [
            std::ptr::from_mut(&mut q_ptr).cast(),
            std::ptr::from_mut(&mut kp_ptr).cast(),
            std::ptr::from_mut(&mut vp_ptr).cast(),
            std::ptr::from_mut(&mut seq_ptr).cast(),
            std::ptr::from_mut(&mut pos_ptr).cast(),
            std::ptr::from_mut(&mut bt_ptr).cast(),
            std::ptr::from_mut(&mut off_ptr).cast(),
            std::ptr::from_mut(&mut len_ptr).cast(),
            std::ptr::from_mut(&mut out_ptr).cast(),
            std::ptr::from_mut(&mut hq_u64).cast(),
            std::ptr::from_mut(&mut hkv_u64).cast(),
            std::ptr::from_mut(&mut tok_u64).cast(),
            std::ptr::from_mut(&mut d_u64).cast(),
            std::ptr::from_mut(&mut bs_u64).cast(),
            std::ptr::from_mut(&mut npb_u64).cast(),
            std::ptr::from_mut(&mut nseq_u64).cast(),
            std::ptr::from_mut(&mut nbt_u64).cast(),
        ];

        self.ctx.make_current()?;
        // SAFETY: Parameter layout matches `ferrum_paged_gqa_attention_ragged_v2_{f32,f16,bf16}` in `paged_attention.cu`.
        unsafe {
            self.ctx.api().launch_kernel(
                func,
                [grid_x, grid_y, 1],
                [DEFAULT_BLOCK_SIZE, 1, 1],
                dyn_smem_bytes,
                stream.raw(),
                &mut params,
            )
        }
    }

    /// Split-K FlashDecoding warp-cooperative ragged paged GQA attention (2-pass:
    /// split partial online-softmax + exact log-sum-exp combine).
    ///
    /// Uses caller-owned scratch buffers (`partial_m`, `partial_l`, `partial_acc`)
    /// so it executes with zero dynamic allocations and is 100% CUDA Graph capturable!
    #[allow(clippy::too_many_arguments)]
    pub fn paged_gqa_attention_ragged_splitk(
        &self,
        q: &GpuFloatBuffer,
        k_pool: &GpuFloatBuffer,
        v_pool: &GpuFloatBuffer,
        meta: RaggedPagedKvMeta<'_>,
        partial_m: &mut DeviceBuffer<f32>,
        partial_l: &mut DeviceBuffer<f32>,
        partial_acc: &mut DeviceBuffer<f32>,
        out: &mut GpuFloatBuffer,
        h_q: usize,
        h_kv: usize,
        total_tokens: usize,
        head_dim: usize,
        block_size: usize,
        num_pool_blocks: usize,
        num_splits: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        if num_splits == 0 {
            return Err(FerrumError::InvalidShape {
                message: "paged_gqa_attention_ragged_splitk requires num_splits >= 1".to_string(),
            });
        }
        if num_splits == 1 {
            return self.paged_gqa_attention_ragged_v2(
                q,
                k_pool,
                v_pool,
                meta,
                out,
                h_q,
                h_kv,
                total_tokens,
                head_dim,
                block_size,
                num_pool_blocks,
                stream,
            );
        }

        let (dtype, num_seqs, dyn_smem_bytes, grid_x, grid_y) = validate_warp_coop_paged_attn(
            &self.ctx,
            q,
            k_pool,
            v_pool,
            &meta,
            out,
            h_q,
            h_kv,
            total_tokens,
            head_dim,
            block_size,
            num_pool_blocks,
        )?;
        if total_tokens == 0 {
            return Ok(());
        }

        let grid_z = u32::try_from(num_splits).map_err(|_| FerrumError::Overflow {
            context: "split-K num_splits u32",
        })?;
        let partial_slots = total_tokens
            .checked_mul(h_q)
            .and_then(|v| v.checked_mul(num_splits))
            .ok_or(FerrumError::Overflow {
                context: "split-K partial_slots",
            })?;
        let partial_acc_elems =
            partial_slots
                .checked_mul(head_dim)
                .ok_or(FerrumError::Overflow {
                    context: "split-K partial_acc_elems",
                })?;
        if partial_m.len() < partial_slots
            || partial_l.len() < partial_slots
            || partial_acc.len() < partial_acc_elems
        {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "split-K scratch too small: need m/l>={partial_slots}, acc>={partial_acc_elems}; got m={}, l={}, acc={}",
                    partial_m.len(),
                    partial_l.len(),
                    partial_acc.len()
                ),
            });
        }

        let func_split = self.fn_paged_gqa_attention_splitk.select(dtype)?;
        let func_reduce = self.fn_paged_gqa_splitk_reduce.select(dtype)?;

        // Pass 1: parallel Split-K partial online-softmax
        let mut q_ptr = q.device_ptr();
        let mut kp_ptr = k_pool.device_ptr();
        let mut vp_ptr = v_pool.device_ptr();
        let mut seq_ptr = meta.token_seq_ids.device_ptr();
        let mut pos_ptr = meta.token_positions.device_ptr();
        let mut bt_ptr = meta.flat_block_tables.device_ptr();
        let mut off_ptr = meta.bt_offsets.device_ptr();
        let mut len_ptr = meta.bt_lens.device_ptr();
        let mut pm_ptr = partial_m.device_ptr();
        let mut pl_ptr = partial_l.device_ptr();
        let mut pacc_ptr = partial_acc.device_ptr();
        let mut hq_u64 = h_q as u64;
        let mut hkv_u64 = h_kv as u64;
        let mut tok_u64 = total_tokens as u64;
        let mut d_u64 = head_dim as u64;
        let mut bs_u64 = block_size as u64;
        let mut npb_u64 = num_pool_blocks as u64;
        let mut nseq_u64 = num_seqs as u64;
        let mut nbt_u64 = meta.flat_block_tables.len() as u64;
        let mut nsplits_u64 = num_splits as u64;
        let mut params_split: [*mut c_void; 20] = [
            std::ptr::from_mut(&mut q_ptr).cast(),
            std::ptr::from_mut(&mut kp_ptr).cast(),
            std::ptr::from_mut(&mut vp_ptr).cast(),
            std::ptr::from_mut(&mut seq_ptr).cast(),
            std::ptr::from_mut(&mut pos_ptr).cast(),
            std::ptr::from_mut(&mut bt_ptr).cast(),
            std::ptr::from_mut(&mut off_ptr).cast(),
            std::ptr::from_mut(&mut len_ptr).cast(),
            std::ptr::from_mut(&mut pm_ptr).cast(),
            std::ptr::from_mut(&mut pl_ptr).cast(),
            std::ptr::from_mut(&mut pacc_ptr).cast(),
            std::ptr::from_mut(&mut hq_u64).cast(),
            std::ptr::from_mut(&mut hkv_u64).cast(),
            std::ptr::from_mut(&mut tok_u64).cast(),
            std::ptr::from_mut(&mut d_u64).cast(),
            std::ptr::from_mut(&mut bs_u64).cast(),
            std::ptr::from_mut(&mut npb_u64).cast(),
            std::ptr::from_mut(&mut nseq_u64).cast(),
            std::ptr::from_mut(&mut nbt_u64).cast(),
            std::ptr::from_mut(&mut nsplits_u64).cast(),
        ];

        self.ctx.make_current()?;
        // SAFETY: Parameter layout matches `ferrum_paged_gqa_attention_splitk_{f32,f16,bf16}` in `paged_attention.cu`.
        unsafe {
            self.ctx.api().launch_kernel(
                func_split,
                [grid_x, grid_y, grid_z],
                [DEFAULT_BLOCK_SIZE, 1, 1],
                dyn_smem_bytes,
                stream.raw(),
                &mut params_split,
            )?;
        }

        // Pass 2: exact log-sum-exp combine over `num_splits` -> `out[total_tokens, h_q * head_dim]`
        let reduce_block_x = ((head_dim as u32).div_ceil(32) * 32).clamp(32, 256);
        let mut out_ptr = out.device_ptr();
        let mut params_reduce: [*mut c_void; 10] = [
            std::ptr::from_mut(&mut pm_ptr).cast(),
            std::ptr::from_mut(&mut pl_ptr).cast(),
            std::ptr::from_mut(&mut pacc_ptr).cast(),
            std::ptr::from_mut(&mut seq_ptr).cast(),
            std::ptr::from_mut(&mut out_ptr).cast(),
            std::ptr::from_mut(&mut hq_u64).cast(),
            std::ptr::from_mut(&mut tok_u64).cast(),
            std::ptr::from_mut(&mut d_u64).cast(),
            std::ptr::from_mut(&mut nseq_u64).cast(),
            std::ptr::from_mut(&mut nsplits_u64).cast(),
        ];

        // SAFETY: Parameter layout matches `ferrum_paged_gqa_splitk_reduce_{f32,f16,bf16}` in `paged_attention.cu`.
        unsafe {
            self.ctx.api().launch_kernel(
                func_reduce,
                [grid_x, grid_y, 1],
                [reduce_block_x, 1, 1],
                0,
                stream.raw(),
                &mut params_reduce,
            )
        }
    }

    /// Launches custom 64x64x16 shared-memory + 4x4 register-blocked tiled GEMM:
    /// `Y[M, N] = X[M, K] @ W[N, K]^T (+ optional bias[N])` with FP32 accumulation.
    #[allow(clippy::too_many_arguments)]
    pub fn tiled_gemm_nt(
        &self,
        x: &GpuFloatBuffer,
        w: &GpuFloatBuffer,
        bias: Option<&GpuFloatBuffer>,
        y: &mut GpuFloatBuffer,
        m: usize,
        k: usize,
        n: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let dtype = match bias {
            Some(b) => require_matching_dtype(x, &[w, b, y])?,
            None => require_matching_dtype(x, &[w, y])?,
        };
        let exp_x = m.checked_mul(k).ok_or(FerrumError::Overflow {
            context: "tiled_gemm_nt M*K",
        })?;
        let exp_w = n.checked_mul(k).ok_or(FerrumError::Overflow {
            context: "tiled_gemm_nt N*K",
        })?;
        let exp_y = m.checked_mul(n).ok_or(FerrumError::Overflow {
            context: "tiled_gemm_nt M*N",
        })?;
        if x.len() != exp_x || w.len() != exp_w || y.len() != exp_y {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "tiled_gemm_nt mismatch for M={m}, K={k}, N={n}: expected (X={exp_x}, W={exp_w}, Y={exp_y}), got ({}, {}, {})",
                    x.len(),
                    w.len(),
                    y.len()
                ),
            });
        }
        if let Some(b) = bias
            && b.len() != n
        {
            return Err(FerrumError::InvalidShape {
                message: format!("tiled_gemm_nt bias len ({}) != N ({n})", b.len()),
            });
        }
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }

        let grid_x = u32::try_from(n.div_ceil(64)).map_err(|_| FerrumError::Overflow {
            context: "tiled_gemm_nt grid_x",
        })?;
        let grid_y = u32::try_from(m.div_ceil(64)).map_err(|_| FerrumError::Overflow {
            context: "tiled_gemm_nt grid_y",
        })?;
        if grid_x > self.ctx.max_grid_dim_x() || grid_y > self.ctx.max_grid_dim_y() {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "tiled_gemm_nt grid ({grid_x}, {grid_y}) exceeds device limits ({}, {})",
                    self.ctx.max_grid_dim_x(),
                    self.ctx.max_grid_dim_y()
                ),
            });
        }

        let func = self.fn_tiled_gemm_nt.select(dtype)?;
        let mut x_ptr = x.device_ptr();
        let mut w_ptr = w.device_ptr();
        let mut b_ptr: u64 = bias.map_or(0, GpuFloatBuffer::device_ptr);
        let mut y_ptr = y.device_ptr();
        let mut m_u64 = m as u64;
        let mut k_u64 = k as u64;
        let mut n_u64 = n as u64;
        let mut params: [*mut c_void; 7] = [
            std::ptr::from_mut(&mut x_ptr).cast(),
            std::ptr::from_mut(&mut w_ptr).cast(),
            std::ptr::from_mut(&mut b_ptr).cast(),
            std::ptr::from_mut(&mut y_ptr).cast(),
            std::ptr::from_mut(&mut m_u64).cast(),
            std::ptr::from_mut(&mut k_u64).cast(),
            std::ptr::from_mut(&mut n_u64).cast(),
        ];

        self.ctx.make_current()?;
        // SAFETY: Parameter layout matches `ferrum_tiled_gemm_nt_{f32,f16,bf16}` in `gemm_tiled.cu`.
        unsafe {
            self.ctx.api().launch_kernel(
                func,
                [grid_x, grid_y, 1],
                [16, 16, 1],
                0,
                stream.raw(),
                &mut params,
            )
        }
    }

    /// Coalesced GPU dequantization of per-row symmetric `INT8` weights (`[n, k]`) into `out`.
    pub fn dequant_w8(
        &self,
        qweights: &DeviceBuffer<i8>,
        scales: &DeviceBuffer<f32>,
        out: &mut GpuFloatBuffer,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let total = n.checked_mul(k).ok_or(FerrumError::Overflow {
            context: "dequant_w8 n * k",
        })?;
        if qweights.len() != total || scales.len() != n || out.len() != total {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "dequant_w8 mismatch for [{n}, {k}]: qw={}, scales={}, out={}",
                    qweights.len(),
                    scales.len(),
                    out.len()
                ),
            });
        }
        if total == 0 {
            return Ok(());
        }
        let func = self.fn_dequant_w8.select(out.dtype())?;
        let grid_x = checked_grid_1d(total, DEFAULT_BLOCK_SIZE, self.ctx.max_grid_dim_x())?;
        let mut qw_ptr = qweights.device_ptr();
        let mut s_ptr = scales.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut n_u64 = n as u64;
        let mut k_u64 = k as u64;
        let mut params: [*mut c_void; 5] = [
            std::ptr::from_mut(&mut qw_ptr).cast(),
            std::ptr::from_mut(&mut s_ptr).cast(),
            std::ptr::from_mut(&mut out_ptr).cast(),
            std::ptr::from_mut(&mut n_u64).cast(),
            std::ptr::from_mut(&mut k_u64).cast(),
        ];
        self.ctx.make_current()?;
        // SAFETY: Parameter layout matches `ferrum_dequant_w8_to_{f32,f16,bf16}` in `quant_gemm.cu`.
        unsafe {
            self.ctx.api().launch_kernel(
                func,
                [grid_x, 1, 1],
                [DEFAULT_BLOCK_SIZE, 1, 1],
                0,
                stream.raw(),
                &mut params,
            )
        }
    }

    /// Coalesced GPU dequantization of groupwise nibble-packed `INT4` weights (`[n, k]`) with
    /// FP16 (`u16` bits) scales into `out`.
    #[allow(clippy::too_many_arguments)]
    pub fn dequant_w4(
        &self,
        packed: &DeviceBuffer<u8>,
        scales_f16: &DeviceBuffer<u16>,
        out: &mut GpuFloatBuffer,
        n: usize,
        k: usize,
        group_size: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        if group_size == 0 || !group_size.is_multiple_of(2) || !k.is_multiple_of(group_size) {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "dequant_w4 requires positive even group_size ({group_size}) dividing k ({k})"
                ),
            });
        }
        let total = n.checked_mul(k).ok_or(FerrumError::Overflow {
            context: "dequant_w4 n * k",
        })?;
        let packed_len = n.checked_mul(k / 2).ok_or(FerrumError::Overflow {
            context: "dequant_w4 packed len",
        })?;
        let scales_len = n.checked_mul(k / group_size).ok_or(FerrumError::Overflow {
            context: "dequant_w4 scales len",
        })?;
        if packed.len() != packed_len || scales_f16.len() != scales_len || out.len() != total {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "dequant_w4 mismatch for [{n}, {k}] G={group_size}: packed={} (exp {packed_len}), scales={} (exp {scales_len}), out={} (exp {total})",
                    packed.len(),
                    scales_f16.len(),
                    out.len()
                ),
            });
        }
        if total == 0 {
            return Ok(());
        }
        let func = self.fn_dequant_w4.select(out.dtype())?;
        let grid_x = checked_grid_1d(packed_len, DEFAULT_BLOCK_SIZE, self.ctx.max_grid_dim_x())?;
        let mut p_ptr = packed.device_ptr();
        let mut s_ptr = scales_f16.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut n_u64 = n as u64;
        let mut k_u64 = k as u64;
        let mut g_u64 = group_size as u64;
        let mut params: [*mut c_void; 6] = [
            std::ptr::from_mut(&mut p_ptr).cast(),
            std::ptr::from_mut(&mut s_ptr).cast(),
            std::ptr::from_mut(&mut out_ptr).cast(),
            std::ptr::from_mut(&mut n_u64).cast(),
            std::ptr::from_mut(&mut k_u64).cast(),
            std::ptr::from_mut(&mut g_u64).cast(),
        ];
        self.ctx.make_current()?;
        // SAFETY: Parameter layout matches `ferrum_dequant_w4_to_{f32,f16,bf16}` in `quant_gemm.cu`.
        unsafe {
            self.ctx.api().launch_kernel(
                func,
                [grid_x, 1, 1],
                [DEFAULT_BLOCK_SIZE, 1, 1],
                0,
                stream.raw(),
                &mut params,
            )
        }
    }

    /// Fused warp-cooperative weight-only `INT8` linear: `Y[M, N] = X[M, K] @ W_q8[N, K]^T (+ bias)`.
    #[allow(clippy::too_many_arguments)]
    pub fn w8a16_linear_nt(
        &self,
        x: &GpuFloatBuffer,
        qweights: &DeviceBuffer<i8>,
        scales: &DeviceBuffer<f32>,
        bias: Option<&GpuFloatBuffer>,
        y: &mut GpuFloatBuffer,
        m: usize,
        k: usize,
        n: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let dtype = require_matching_dtype(x, &[y])?;
        if let Some(b) = bias {
            if b.dtype() != dtype {
                return Err(FerrumError::DTypeMismatch {
                    expected: dtype,
                    actual: b.dtype(),
                });
            }
            if b.len() != n {
                return Err(FerrumError::InvalidShape {
                    message: format!("w8a16 bias len ({}) != n ({n})", b.len()),
                });
            }
        }
        let x_len = m.checked_mul(k).ok_or(FerrumError::Overflow {
            context: "w8a16 m*k",
        })?;
        let w_len = n.checked_mul(k).ok_or(FerrumError::Overflow {
            context: "w8a16 n*k",
        })?;
        let y_len = m.checked_mul(n).ok_or(FerrumError::Overflow {
            context: "w8a16 m*n",
        })?;
        if x.len() != x_len || qweights.len() != w_len || scales.len() != n || y.len() != y_len {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "w8a16_linear_nt mismatch for M={m}, K={k}, N={n}: x={}, qw={}, scales={}, y={}",
                    x.len(),
                    qweights.len(),
                    scales.len(),
                    y.len()
                ),
            });
        }
        if m == 0 || k == 0 || n == 0 {
            return Ok(());
        }
        let func = self.fn_w8a16_linear_nt.select(dtype)?;
        let grid_x = u32::try_from(n.div_ceil(4)).map_err(|_| FerrumError::Overflow {
            context: "w8a16 grid_x",
        })?;
        let grid_y = u32::try_from(m.div_ceil(4)).map_err(|_| FerrumError::Overflow {
            context: "w8a16 grid_y",
        })?;
        if grid_x > self.ctx.max_grid_dim_x() || grid_y > self.ctx.max_grid_dim_y() {
            return Err(FerrumError::InvalidShape {
                message: format!("w8a16 grid ({grid_x}, {grid_y}) exceeds device limits"),
            });
        }
        let mut x_ptr = x.device_ptr();
        let mut qw_ptr = qweights.device_ptr();
        let mut s_ptr = scales.device_ptr();
        let mut b_ptr: u64 = bias.map_or(0, GpuFloatBuffer::device_ptr);
        let mut y_ptr = y.device_ptr();
        let mut m_u64 = m as u64;
        let mut k_u64 = k as u64;
        let mut n_u64 = n as u64;
        let mut params: [*mut c_void; 8] = [
            std::ptr::from_mut(&mut x_ptr).cast(),
            std::ptr::from_mut(&mut qw_ptr).cast(),
            std::ptr::from_mut(&mut s_ptr).cast(),
            std::ptr::from_mut(&mut b_ptr).cast(),
            std::ptr::from_mut(&mut y_ptr).cast(),
            std::ptr::from_mut(&mut m_u64).cast(),
            std::ptr::from_mut(&mut k_u64).cast(),
            std::ptr::from_mut(&mut n_u64).cast(),
        ];
        self.ctx.make_current()?;
        // SAFETY: Parameter layout matches `ferrum_w8a16_linear_nt_{f32,f16,bf16}` in `quant_gemm.cu`.
        unsafe {
            self.ctx.api().launch_kernel(
                func,
                [grid_x, grid_y, 1],
                [128, 1, 1],
                0,
                stream.raw(),
                &mut params,
            )
        }
    }

    /// Fused warp-cooperative groupwise `INT4` linear: `Y[M, N] = X[M, K] @ W_q4[N, K]^T (+ bias)`.
    #[allow(clippy::too_many_arguments)]
    pub fn w4a16_linear_nt(
        &self,
        x: &GpuFloatBuffer,
        packed: &DeviceBuffer<u8>,
        scales_f16: &DeviceBuffer<u16>,
        bias: Option<&GpuFloatBuffer>,
        y: &mut GpuFloatBuffer,
        m: usize,
        k: usize,
        n: usize,
        group_size: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let dtype = require_matching_dtype(x, &[y])?;
        if group_size == 0 || !group_size.is_multiple_of(2) || !k.is_multiple_of(group_size) {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "w4a16_linear_nt requires positive even group_size ({group_size}) dividing k ({k})"
                ),
            });
        }
        if let Some(b) = bias {
            if b.dtype() != dtype {
                return Err(FerrumError::DTypeMismatch {
                    expected: dtype,
                    actual: b.dtype(),
                });
            }
            if b.len() != n {
                return Err(FerrumError::InvalidShape {
                    message: format!("w4a16 bias len ({}) != n ({n})", b.len()),
                });
            }
        }
        let x_len = m.checked_mul(k).ok_or(FerrumError::Overflow {
            context: "w4a16 m*k",
        })?;
        let p_len = n.checked_mul(k / 2).ok_or(FerrumError::Overflow {
            context: "w4a16 n*(k/2)",
        })?;
        let s_len = n.checked_mul(k / group_size).ok_or(FerrumError::Overflow {
            context: "w4a16 scales",
        })?;
        let y_len = m.checked_mul(n).ok_or(FerrumError::Overflow {
            context: "w4a16 m*n",
        })?;
        if x.len() != x_len
            || packed.len() != p_len
            || scales_f16.len() != s_len
            || y.len() != y_len
        {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "w4a16_linear_nt mismatch for M={m}, K={k}, N={n}, G={group_size}: x={}, packed={}, scales={}, y={}",
                    x.len(),
                    packed.len(),
                    scales_f16.len(),
                    y.len()
                ),
            });
        }
        if m == 0 || k == 0 || n == 0 {
            return Ok(());
        }
        let func = self.fn_w4a16_linear_nt.select(dtype)?;
        let grid_x = u32::try_from(n.div_ceil(4)).map_err(|_| FerrumError::Overflow {
            context: "w4a16 grid_x",
        })?;
        let grid_y = u32::try_from(m.div_ceil(4)).map_err(|_| FerrumError::Overflow {
            context: "w4a16 grid_y",
        })?;
        if grid_x > self.ctx.max_grid_dim_x() || grid_y > self.ctx.max_grid_dim_y() {
            return Err(FerrumError::InvalidShape {
                message: format!("w4a16 grid ({grid_x}, {grid_y}) exceeds device limits"),
            });
        }
        let mut x_ptr = x.device_ptr();
        let mut p_ptr = packed.device_ptr();
        let mut s_ptr = scales_f16.device_ptr();
        let mut b_ptr: u64 = bias.map_or(0, GpuFloatBuffer::device_ptr);
        let mut y_ptr = y.device_ptr();
        let mut m_u64 = m as u64;
        let mut k_u64 = k as u64;
        let mut n_u64 = n as u64;
        let mut g_u64 = group_size as u64;
        let mut params: [*mut c_void; 9] = [
            std::ptr::from_mut(&mut x_ptr).cast(),
            std::ptr::from_mut(&mut p_ptr).cast(),
            std::ptr::from_mut(&mut s_ptr).cast(),
            std::ptr::from_mut(&mut b_ptr).cast(),
            std::ptr::from_mut(&mut y_ptr).cast(),
            std::ptr::from_mut(&mut m_u64).cast(),
            std::ptr::from_mut(&mut k_u64).cast(),
            std::ptr::from_mut(&mut n_u64).cast(),
            std::ptr::from_mut(&mut g_u64).cast(),
        ];
        self.ctx.make_current()?;
        // SAFETY: Parameter layout matches `ferrum_w4a16_linear_nt_{f32,f16,bf16}` in `quant_gemm.cu`.
        unsafe {
            self.ctx.api().launch_kernel(
                func,
                [grid_x, grid_y, 1],
                [128, 1, 1],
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
        // SAFETY: All eight modules were loaded by `CudaKernels::load` and context is synchronized.
        let _ = unsafe { self.ctx.api().module_unload(self.mod_quant_gemm) };
        // SAFETY: Module owned by `self` and context is synchronized.
        let _ = unsafe { self.ctx.api().module_unload(self.mod_gemm_tiled) };
        // SAFETY: Module owned by `self` and context is synchronized.
        let _ = unsafe { self.ctx.api().module_unload(self.mod_fused_ops) };
        // SAFETY: Module owned by `self` and context is synchronized.
        let _ = unsafe { self.ctx.api().module_unload(self.mod_paged_attention) };
        // SAFETY: Module owned by `self` and context is synchronized.
        let _ = unsafe { self.ctx.api().module_unload(self.mod_transformer) };
        // SAFETY: Module owned by `self` and context is synchronized.
        let _ = unsafe { self.ctx.api().module_unload(self.mod_rope) };
        // SAFETY: Module owned by `self` and context is synchronized.
        let _ = unsafe { self.ctx.api().module_unload(self.mod_reductions) };
        // SAFETY: Module owned by `self` and context is synchronized.
        let _ = unsafe { self.ctx.api().module_unload(self.mod_elementwise) };
    }
}

#[allow(clippy::too_many_arguments)]
fn validate_warp_coop_paged_attn(
    ctx: &CudaContext,
    q: &GpuFloatBuffer,
    k_pool: &GpuFloatBuffer,
    v_pool: &GpuFloatBuffer,
    meta: &RaggedPagedKvMeta<'_>,
    out: &GpuFloatBuffer,
    h_q: usize,
    h_kv: usize,
    total_tokens: usize,
    head_dim: usize,
    block_size: usize,
    num_pool_blocks: usize,
) -> Result<(DType, usize, u32, u32, u32)> {
    let dtype = require_matching_dtype(q, &[k_pool, v_pool, out])?;
    if h_q == 0 || h_kv == 0 || !h_q.is_multiple_of(h_kv) {
        return Err(FerrumError::InvalidShape {
            message: format!(
                "warp-coop paged GQA attention requires h_q > 0, h_kv > 0, h_q % h_kv == 0; got h_q={h_q}, h_kv={h_kv}"
            ),
        });
    }
    if head_dim == 0 || head_dim > 256 || block_size == 0 || num_pool_blocks == 0 {
        return Err(FerrumError::InvalidShape {
            message: format!(
                "warp-coop paged GQA attention requires 0 < head_dim <= 256, block_size > 0, num_pool_blocks > 0; got head_dim={head_dim}, block_size={block_size}, num_pool_blocks={num_pool_blocks}"
            ),
        });
    }
    let num_seqs = validate_ragged_meta(meta, total_tokens)?;
    let q_elems = h_q
        .checked_mul(total_tokens)
        .and_then(|v| v.checked_mul(head_dim))
        .ok_or(FerrumError::Overflow {
            context: "warp-coop paged attn Q elements",
        })?;
    let pool_elems = num_pool_blocks
        .checked_mul(h_kv)
        .and_then(|v| v.checked_mul(block_size))
        .and_then(|v| v.checked_mul(head_dim))
        .ok_or(FerrumError::Overflow {
            context: "warp-coop paged attn pool elements",
        })?;
    if q.len() != q_elems || out.len() != q_elems {
        return Err(FerrumError::InvalidShape {
            message: format!(
                "warp-coop paged attn Q/out mismatch: expected {q_elems}, q={}, out={}",
                q.len(),
                out.len()
            ),
        });
    }
    if k_pool.len() != pool_elems || v_pool.len() != pool_elems {
        return Err(FerrumError::InvalidShape {
            message: format!(
                "warp-coop paged attn pool mismatch: expected {pool_elems}, k_pool={}, v_pool={}",
                k_pool.len(),
                v_pool.len()
            ),
        });
    }
    // Dynamic SMEM: 8 warps * head_dim * sizeof(float); static SMEM: 16 * 4 = 64 bytes.
    let dyn_smem_bytes =
        u32::try_from(head_dim * 8 * std::mem::size_of::<f32>()).map_err(|_| {
            FerrumError::Overflow {
                context: "warp-coop paged attn dynamic SMEM bytes",
            }
        })?;
    let total_smem = dyn_smem_bytes
        .checked_add(64)
        .ok_or(FerrumError::Overflow {
            context: "warp-coop paged attn total SMEM",
        })?;
    if total_smem > ctx.max_shared_memory_per_block() {
        return Err(FerrumError::InvalidShape {
            message: format!(
                "warp-coop paged attn SMEM ({total_smem} B) exceeds device limit ({} B)",
                ctx.max_shared_memory_per_block()
            ),
        });
    }
    let grid_x = u32::try_from(total_tokens).map_err(|_| FerrumError::Overflow {
        context: "warp-coop paged attn grid_x",
    })?;
    let grid_y = u32::try_from(h_q).map_err(|_| FerrumError::Overflow {
        context: "warp-coop paged attn grid_y",
    })?;
    if grid_x > ctx.max_grid_dim_x() || grid_y > ctx.max_grid_dim_y() {
        return Err(FerrumError::InvalidShape {
            message: format!(
                "warp-coop paged attn grid ({grid_x}, {grid_y}) exceeds device limits"
            ),
        });
    }
    Ok((dtype, num_seqs, dyn_smem_bytes, grid_x, grid_y))
}

fn validate_ragged_meta(meta: &RaggedPagedKvMeta<'_>, total_tokens: usize) -> Result<usize> {
    if meta.token_seq_ids.len() != total_tokens || meta.token_positions.len() != total_tokens {
        return Err(FerrumError::InvalidShape {
            message: format!(
                "ragged metadata token array mismatch: total_tokens={total_tokens}, token_seq_ids={}, token_positions={}",
                meta.token_seq_ids.len(),
                meta.token_positions.len()
            ),
        });
    }
    let num_seqs = meta.bt_offsets.len();
    if meta.bt_lens.len() != num_seqs {
        return Err(FerrumError::InvalidShape {
            message: format!(
                "ragged metadata CSR length mismatch: bt_offsets={num_seqs}, bt_lens={}",
                meta.bt_lens.len()
            ),
        });
    }
    if total_tokens > 0 && (num_seqs == 0 || meta.flat_block_tables.is_empty()) {
        return Err(FerrumError::InvalidShape {
            message: "ragged batch with tokens requires non-empty bt_offsets and flat_block_tables"
                .to_string(),
        });
    }
    Ok(num_seqs)
}

fn require_matching_dtype(first: &GpuFloatBuffer, rest: &[&GpuFloatBuffer]) -> Result<DType> {
    let expected = first.dtype();
    for buf in rest {
        if buf.dtype() != expected {
            return Err(FerrumError::DTypeMismatch {
                expected,
                actual: buf.dtype(),
            });
        }
    }
    Ok(expected)
}

fn validate_rms_norm_args(
    rows: usize,
    hidden: usize,
    eps: f32,
    x_len: usize,
    weight_len: usize,
    out_len: usize,
) -> Result<()> {
    if hidden == 0 {
        return Err(FerrumError::InvalidShape {
            message: "rms_norm requires non-zero hidden size".to_string(),
        });
    }
    if !eps.is_finite() || eps < 0.0 {
        return Err(FerrumError::invalid_input(format!(
            "rms_norm eps must be finite and >= 0.0, got {eps}"
        )));
    }
    let expected = rows.checked_mul(hidden).ok_or(FerrumError::Overflow {
        context: "rms_norm rows * hidden",
    })?;
    if x_len != expected || out_len != expected || weight_len != hidden {
        return Err(FerrumError::InvalidShape {
            message: format!(
                "rms_norm buffer length mismatch for [{rows}, {hidden}]: x={x_len}, weight={weight_len}, out={out_len}"
            ),
        });
    }
    Ok(())
}

fn validate_rope_args(
    dims: [usize; 4],
    pos_len: usize,
    rope_theta: f32,
    x_len: usize,
    out_len: usize,
) -> Result<usize> {
    let [batch, heads, seq_len, head_dim] = dims;
    if head_dim == 0 || !head_dim.is_multiple_of(2) {
        return Err(FerrumError::InvalidShape {
            message: format!("rope requires positive even head_dim, got {head_dim}"),
        });
    }
    if !rope_theta.is_finite() || rope_theta <= 0.0 {
        return Err(FerrumError::invalid_input(format!(
            "rope_theta must be finite and > 0.0, got {rope_theta}"
        )));
    }
    if pos_len != seq_len {
        return Err(FerrumError::InvalidShape {
            message: format!("rope positions length ({pos_len}) must match seq_len ({seq_len})"),
        });
    }
    let expected = batch
        .checked_mul(heads)
        .and_then(|v| v.checked_mul(seq_len))
        .and_then(|v| v.checked_mul(head_dim))
        .ok_or(FerrumError::Overflow {
            context: "rope element count",
        })?;
    if x_len != expected || out_len != expected {
        return Err(FerrumError::InvalidShape {
            message: format!("rope buffer length mismatch for {dims:?}: x={x_len}, out={out_len}"),
        });
    }
    Ok(expected)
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
