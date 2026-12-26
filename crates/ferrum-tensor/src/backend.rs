//! Object-safe `Backend` trait and typed `CpuBackend` device/dtype dispatch.
//!
//! Higher layers (`ferrum-engine` in P03) depend only on `&dyn Backend` (or
//! `<B: Backend>`). Every backend obeys strict no-hidden-transfer, no-hidden-cast,
//! and contiguous-layout contracts.

use ferrum_core::{DType, Device, FerrumError, Result, Shape};

use crate::ops;
use crate::tensor::Tensor;

/// Hardware-independent execution contract implemented by CPU and (Phase P02+) CUDA backends.
///
/// Design invariants (from `IMPLEMENTATION.md` Section 4):
/// - Every method returns a typed `Result<Tensor>`.
/// - No hidden host-to-device or device-to-host transfers inside compute methods.
/// - No silent dtype casts across mismatched inputs.
/// - Non-contiguous views are rejected explicitly rather than copied silently.
pub trait Backend: Send + Sync {
    /// Human-readable backend identifier (for example, `"cpu-reference"`).
    fn name(&self) -> &'static str;

    /// Logical [`Device`] owned by this backend instance.
    fn device(&self) -> Device;

    /// Returns `true` if floating-point compute ops support `dtype` on this backend.
    fn supports_compute_dtype(&self, dtype: DType) -> bool;

    /// Allocates a zero-initialized contiguous tensor on `self.device()`.
    fn allocate(&self, shape: Shape, dtype: DType) -> Result<Tensor>;

    /// Explicitly copies a host CPU tensor onto `self.device()`.
    fn upload(&self, host_tensor: &Tensor) -> Result<Tensor>;

    /// Explicitly copies a tensor from `self.device()` back to host CPU memory.
    fn download(&self, device_tensor: &Tensor) -> Result<Tensor>;

    /// Elementwise addition (`a + b`).
    fn add(&self, a: &Tensor, b: &Tensor) -> Result<Tensor>;

    /// 2-D or batched matrix multiplication (`[..., M, K] x [..., K, N]`).
    fn matmul(&self, a: &Tensor, b: &Tensor) -> Result<Tensor>;

    /// RMSNorm over the last dimension (`x: [..., D]`, `weight: [D]`).
    fn rms_norm(&self, x: &Tensor, weight: &Tensor, eps: f32) -> Result<Tensor>;

    /// Half-split RoPE on `[B, H, S, D]` using `positions` and `rope_theta`.
    fn rope(&self, x: &Tensor, positions: &[u32], rope_theta: f32) -> Result<Tensor>;

    /// Numerically stable softmax over the last dimension.
    fn softmax(&self, x: &Tensor) -> Result<Tensor>;

    /// Elementwise SiLU (`x / (1 + exp(-x))`).
    fn silu(&self, x: &Tensor) -> Result<Tensor>;

    /// Fused SwiGLU (`SiLU(gate) * up`).
    fn silu_mul(&self, gate: &Tensor, up: &Tensor) -> Result<Tensor>;

    /// Scaled dot-product attention with GQA (`H_q % H_kv == 0`) and optional causal mask.
    fn attention(&self, q: &Tensor, k: &Tensor, v: &Tensor, causal: bool) -> Result<Tensor>;
}

/// Pure-Rust CPU reference backend supporting `F32`, `F16`, and `Bf16` compute dispatch.
///
/// `F32` executes natively in 32-bit floating point. `F16` and `Bf16` explicitly
/// upcast to `F32` for accumulation (matching PyTorch / Tensor Core FP32-accum
/// numerical stability) and convert outputs back to the input 16-bit dtype.
#[derive(Debug, Default, Clone, Copy)]
pub struct CpuBackend;

impl CpuBackend {
    /// Creates a new zero-sized CPU reference backend handle.
    pub const fn new() -> Self {
        Self
    }

    fn validate_input(&self, tensor: &Tensor) -> Result<()> {
        if tensor.device() != Device::Cpu {
            return Err(FerrumError::DeviceMismatch {
                expected: Device::Cpu,
                actual: tensor.device(),
            });
        }
        tensor.layout().require_contiguous()
    }

    fn validate_float_dtype(&self, dtype: DType, op: &str) -> Result<()> {
        if self.supports_compute_dtype(dtype) {
            Ok(())
        } else {
            Err(FerrumError::Unsupported {
                feature: format!(
                    "{op} on {} does not support dtype {dtype} (supported: f32, f16, bf16)",
                    self.name()
                ),
            })
        }
    }

    fn validate_matching_float_inputs(&self, tensors: &[&Tensor], op: &str) -> Result<DType> {
        let first = tensors.first().ok_or_else(|| FerrumError::Internal {
            message: format!("{op} called with zero input tensors"),
        })?;
        self.validate_input(first)?;
        let expected_dtype = first.dtype();
        self.validate_float_dtype(expected_dtype, op)?;

        for &t in &tensors[1..] {
            self.validate_input(t)?;
            if t.dtype() != expected_dtype {
                return Err(FerrumError::DTypeMismatch {
                    expected: expected_dtype,
                    actual: t.dtype(),
                });
            }
        }
        Ok(expected_dtype)
    }

    fn convert_to_f32(tensor: &Tensor) -> Result<Vec<f32>> {
        tensor.to_vec_f32()
    }

    fn build_float_result(data: Vec<f32>, dims: Vec<usize>, dtype: DType) -> Result<Tensor> {
        match dtype {
            DType::F32 => Tensor::from_f32(data, dims),
            DType::F16 | DType::Bf16 => Tensor::from_f32_with_dtype(&data, dims, dtype),
            other => Err(FerrumError::Unsupported {
                feature: format!("cannot construct float result tensor with dtype {other}"),
            }),
        }
    }
}

impl Backend for CpuBackend {
    fn name(&self) -> &'static str {
        "cpu-reference"
    }

    fn device(&self) -> Device {
        Device::Cpu
    }

    fn supports_compute_dtype(&self, dtype: DType) -> bool {
        matches!(dtype, DType::F32 | DType::F16 | DType::Bf16)
    }

    fn allocate(&self, shape: Shape, dtype: DType) -> Result<Tensor> {
        Tensor::zeros(shape, dtype, Device::Cpu)
    }

    fn upload(&self, host_tensor: &Tensor) -> Result<Tensor> {
        if host_tensor.device() != Device::Cpu {
            return Err(FerrumError::DeviceMismatch {
                expected: Device::Cpu,
                actual: host_tensor.device(),
            });
        }
        host_tensor.contiguous()
    }

    fn download(&self, device_tensor: &Tensor) -> Result<Tensor> {
        if device_tensor.device() != Device::Cpu {
            return Err(FerrumError::DeviceMismatch {
                expected: Device::Cpu,
                actual: device_tensor.device(),
            });
        }
        device_tensor.contiguous()
    }

    fn add(&self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        let dtype = self.validate_matching_float_inputs(&[a, b], "add")?;
        ops::require_same_shape(a.shape(), b.shape(), "add")?;
        let out = match dtype {
            DType::F32 => ops::add_f32(a.as_f32_slice()?, b.as_f32_slice()?),
            DType::F16 | DType::Bf16 => {
                ops::add_f32(&Self::convert_to_f32(a)?, &Self::convert_to_f32(b)?)
            }
            _ => unreachable!("validated float dtype"),
        };
        Self::build_float_result(out, a.dims().to_vec(), dtype)
    }

    fn matmul(&self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        let dtype = self.validate_matching_float_inputs(&[a, b], "matmul")?;
        let (out, shape) = match dtype {
            DType::F32 => {
                ops::matmul_f32(a.as_f32_slice()?, a.dims(), b.as_f32_slice()?, b.dims())?
            }
            DType::F16 | DType::Bf16 => {
                let a_f32 = Self::convert_to_f32(a)?;
                let b_f32 = Self::convert_to_f32(b)?;
                ops::matmul_f32(&a_f32, a.dims(), &b_f32, b.dims())?
            }
            _ => unreachable!("validated float dtype"),
        };
        Self::build_float_result(out, shape.dims().to_vec(), dtype)
    }

    fn rms_norm(&self, x: &Tensor, weight: &Tensor, eps: f32) -> Result<Tensor> {
        let dtype = self.validate_matching_float_inputs(&[x, weight], "rms_norm")?;
        let out = match dtype {
            DType::F32 => ops::rms_norm_f32(
                x.as_f32_slice()?,
                x.dims(),
                weight.as_f32_slice()?,
                weight.dims(),
                eps,
            )?,
            DType::F16 | DType::Bf16 => {
                let x_f32 = Self::convert_to_f32(x)?;
                let w_f32 = Self::convert_to_f32(weight)?;
                ops::rms_norm_f32(&x_f32, x.dims(), &w_f32, weight.dims(), eps)?
            }
            _ => unreachable!("validated float dtype"),
        };
        Self::build_float_result(out, x.dims().to_vec(), dtype)
    }

    fn rope(&self, x: &Tensor, positions: &[u32], rope_theta: f32) -> Result<Tensor> {
        let dtype = self.validate_matching_float_inputs(&[x], "rope")?;
        let out = match dtype {
            DType::F32 => ops::rope_f32(x.as_f32_slice()?, x.dims(), positions, rope_theta)?,
            DType::F16 | DType::Bf16 => {
                let x_f32 = Self::convert_to_f32(x)?;
                ops::rope_f32(&x_f32, x.dims(), positions, rope_theta)?
            }
            _ => unreachable!("validated float dtype"),
        };
        Self::build_float_result(out, x.dims().to_vec(), dtype)
    }

    fn softmax(&self, x: &Tensor) -> Result<Tensor> {
        let dtype = self.validate_matching_float_inputs(&[x], "softmax")?;
        let out = match dtype {
            DType::F32 => ops::softmax_f32(x.as_f32_slice()?, x.dims())?,
            DType::F16 | DType::Bf16 => {
                let x_f32 = Self::convert_to_f32(x)?;
                ops::softmax_f32(&x_f32, x.dims())?
            }
            _ => unreachable!("validated float dtype"),
        };
        Self::build_float_result(out, x.dims().to_vec(), dtype)
    }

    fn silu(&self, x: &Tensor) -> Result<Tensor> {
        let dtype = self.validate_matching_float_inputs(&[x], "silu")?;
        let out = match dtype {
            DType::F32 => ops::silu_f32(x.as_f32_slice()?),
            DType::F16 | DType::Bf16 => ops::silu_f32(&Self::convert_to_f32(x)?),
            _ => unreachable!("validated float dtype"),
        };
        Self::build_float_result(out, x.dims().to_vec(), dtype)
    }

    fn silu_mul(&self, gate: &Tensor, up: &Tensor) -> Result<Tensor> {
        let dtype = self.validate_matching_float_inputs(&[gate, up], "silu_mul")?;
        ops::require_same_shape(gate.shape(), up.shape(), "silu_mul")?;
        let out = match dtype {
            DType::F32 => ops::silu_mul_f32(gate.as_f32_slice()?, up.as_f32_slice()?),
            DType::F16 | DType::Bf16 => {
                ops::silu_mul_f32(&Self::convert_to_f32(gate)?, &Self::convert_to_f32(up)?)
            }
            _ => unreachable!("validated float dtype"),
        };
        Self::build_float_result(out, gate.dims().to_vec(), dtype)
    }

    fn attention(&self, q: &Tensor, k: &Tensor, v: &Tensor, causal: bool) -> Result<Tensor> {
        let dtype = self.validate_matching_float_inputs(&[q, k, v], "attention")?;
        let (out, shape) = match dtype {
            DType::F32 => ops::attention_f32(
                q.as_f32_slice()?,
                q.dims(),
                k.as_f32_slice()?,
                k.dims(),
                v.as_f32_slice()?,
                v.dims(),
                causal,
            )?,
            DType::F16 | DType::Bf16 => {
                let q_f32 = Self::convert_to_f32(q)?;
                let k_f32 = Self::convert_to_f32(k)?;
                let v_f32 = Self::convert_to_f32(v)?;
                ops::attention_f32(&q_f32, q.dims(), &k_f32, k.dims(), &v_f32, v.dims(), causal)?
            }
            _ => unreachable!("validated float dtype"),
        };
        Self::build_float_result(out, shape.dims().to_vec(), dtype)
    }
}

/// Selects a concrete boxed [`Backend`] for `device` without silent fallbacks.
///
/// In Phase P01, `Device::Cpu` returns [`CpuBackend`] while `Device::Cuda(_)`
/// returns `FerrumError::Unsupported` until Phase P02 implements CUDA execution.
pub fn select_backend(device: Device) -> Result<Box<dyn Backend>> {
    match device {
        Device::Cpu => Ok(Box::new(CpuBackend::new())),
        Device::Cuda(ordinal) => Err(FerrumError::Unsupported {
            feature: format!(
                "CUDA execution backend for cuda:{ordinal} is scheduled for Phase P02 (no hidden CPU fallback)"
            ),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_block_via_dyn_backend(
        backend: &dyn Backend,
        x: &Tensor,
        w: &Tensor,
        up: &Tensor,
    ) -> Result<Tensor> {
        let normed = backend.rms_norm(x, w, 1e-5)?;
        let gated = backend.silu_mul(&normed, up)?;
        backend.add(&gated, x)
    }

    #[test]
    fn dispatches_f32_f16_and_bf16_through_dyn_backend() {
        let backend = select_backend(Device::Cpu).expect("CPU backend");
        assert_eq!(backend.name(), "cpu-reference");
        assert_eq!(backend.device(), Device::Cpu);
        assert!(backend.supports_compute_dtype(DType::F32));
        assert!(backend.supports_compute_dtype(DType::F16));
        assert!(backend.supports_compute_dtype(DType::Bf16));
        assert!(!backend.supports_compute_dtype(DType::U32));

        let x_raw = [0.5_f32, -1.25, 2.0, 0.75];
        let w_raw = [1.0_f32, 0.5, 1.5, 2.0];
        let u_raw = [0.25_f32, 0.5, -0.75, 1.25];

        let out_f32 = run_block_via_dyn_backend(
            backend.as_ref(),
            &Tensor::from_f32_with_dtype(&x_raw, [1, 4], DType::F32).expect("x"),
            &Tensor::from_f32_with_dtype(&w_raw, [4], DType::F32).expect("w"),
            &Tensor::from_f32_with_dtype(&u_raw, [1, 4], DType::F32).expect("u"),
        )
        .expect("f32 block");
        assert_eq!(out_f32.dtype(), DType::F32);

        let out_f16 = run_block_via_dyn_backend(
            backend.as_ref(),
            &Tensor::from_f32_with_dtype(&x_raw, [1, 4], DType::F16).expect("x"),
            &Tensor::from_f32_with_dtype(&w_raw, [4], DType::F16).expect("w"),
            &Tensor::from_f32_with_dtype(&u_raw, [1, 4], DType::F16).expect("u"),
        )
        .expect("f16 block");
        assert_eq!(out_f16.dtype(), DType::F16);

        let out_bf16 = run_block_via_dyn_backend(
            backend.as_ref(),
            &Tensor::from_f32_with_dtype(&x_raw, [1, 4], DType::Bf16).expect("x"),
            &Tensor::from_f32_with_dtype(&w_raw, [4], DType::Bf16).expect("w"),
            &Tensor::from_f32_with_dtype(&u_raw, [1, 4], DType::Bf16).expect("u"),
        )
        .expect("bf16 block");
        assert_eq!(out_bf16.dtype(), DType::Bf16);

        let ref_vals = out_f32.to_vec_f32().expect("f32 vals");
        let f16_vals = out_f16.to_vec_f32().expect("f16 vals");
        let bf16_vals = out_bf16.to_vec_f32().expect("bf16 vals");

        for i in 0..4 {
            assert!((ref_vals[i] - f16_vals[i]).abs() <= 5e-3);
            assert!((ref_vals[i] - bf16_vals[i]).abs() <= 2.5e-2);
        }
    }

    #[test]
    fn rejects_mixed_dtypes_integer_compute_non_contiguous_and_cuda_backend() {
        let cpu = CpuBackend::new();

        let f32_t = Tensor::from_f32(vec![1.0, 2.0, 3.0, 4.0], [2, 2]).expect("f32");
        let f16_t =
            Tensor::from_f32_with_dtype(&[1.0, 2.0, 3.0, 4.0], [2, 2], DType::F16).expect("f16");
        assert!(matches!(
            cpu.add(&f32_t, &f16_t),
            Err(FerrumError::DTypeMismatch {
                expected: DType::F32,
                actual: DType::F16,
            })
        ));

        let ints = cpu
            .allocate(Shape::new([4]).expect("4"), DType::U32)
            .expect("u32 alloc allowed for token IDs");
        assert_eq!(ints.dtype(), DType::U32);
        assert!(matches!(
            cpu.softmax(&ints),
            Err(FerrumError::Unsupported { .. })
        ));

        let transposed = f32_t.transpose(0, 1).expect("transpose");
        assert!(matches!(
            cpu.matmul(&transposed, &f32_t),
            Err(FerrumError::Unsupported { .. })
        ));

        assert!(matches!(
            select_backend(Device::Cuda(0)),
            Err(FerrumError::Unsupported { .. })
        ));
    }
}
