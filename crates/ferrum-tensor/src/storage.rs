//! Owned, RAII-managed CPU backing buffers and shared storage abstraction.
//!
//! Using a typed enum (`CpuBuffer`) instead of raw byte casts guarantees element
//! alignment at compile time under `#![forbid(unsafe_code)]`.

use ferrum_core::{DType, Device, FerrumError, Result};
use half::{bf16, f16};

/// Typed heap-allocated CPU buffer owned via RAII (`Vec<T>` frees automatically on drop).
#[derive(Debug, Clone, PartialEq)]
pub enum CpuBuffer {
    /// 32-bit IEEE 754 floating-point elements.
    F32(Vec<f32>),
    /// 16-bit IEEE 754 floating-point elements.
    F16(Vec<f16>),
    /// 16-bit Brain floating-point elements.
    Bf16(Vec<bf16>),
    /// Signed 32-bit integer elements.
    I32(Vec<i32>),
    /// Unsigned 32-bit integer elements (token IDs, positions).
    U32(Vec<u32>),
    /// Unsigned 8-bit integer elements.
    U8(Vec<u8>),
}

impl CpuBuffer {
    /// Allocates a zero-initialized CPU buffer for `numel` elements of `dtype`.
    ///
    /// Validates checked byte length before allocating.
    pub fn zeros(dtype: DType, numel: usize) -> Result<Self> {
        let _ = dtype.checked_byte_len(numel)?;
        let buf = match dtype {
            DType::F32 => Self::F32(vec![0.0_f32; numel]),
            DType::F16 => Self::F16(vec![f16::from_f32(0.0); numel]),
            DType::Bf16 => Self::Bf16(vec![bf16::from_f32(0.0); numel]),
            DType::I32 => Self::I32(vec![0_i32; numel]),
            DType::U32 => Self::U32(vec![0_u32; numel]),
            DType::U8 => Self::U8(vec![0_u8; numel]),
        };
        Ok(buf)
    }

    /// Creates a floating-point [`CpuBuffer`] (`F32`, `F16`, or `Bf16`) from `f32` values.
    ///
    /// Rejects integer dtypes explicitly so float-to-integer truncation never happens silently.
    pub fn from_f32_slice(dtype: DType, data: &[f32]) -> Result<Self> {
        let _ = dtype.checked_byte_len(data.len())?;
        match dtype {
            DType::F32 => Ok(Self::F32(data.to_vec())),
            DType::F16 => Ok(Self::F16(data.iter().copied().map(f16::from_f32).collect())),
            DType::Bf16 => Ok(Self::Bf16(
                data.iter().copied().map(bf16::from_f32).collect(),
            )),
            DType::I32 | DType::U32 | DType::U8 => Err(FerrumError::Unsupported {
                feature: format!(
                    "converting f32 slice into integer dtype {dtype} is not allowed implicitly"
                ),
            }),
        }
    }

    /// Returns the element [`DType`] stored in this buffer.
    pub fn dtype(&self) -> DType {
        match self {
            Self::F32(_) => DType::F32,
            Self::F16(_) => DType::F16,
            Self::Bf16(_) => DType::Bf16,
            Self::I32(_) => DType::I32,
            Self::U32(_) => DType::U32,
            Self::U8(_) => DType::U8,
        }
    }

    /// Returns the number of elements in the backing buffer.
    pub fn len(&self) -> usize {
        match self {
            Self::F32(v) => v.len(),
            Self::F16(v) => v.len(),
            Self::Bf16(v) => v.len(),
            Self::I32(v) => v.len(),
            Self::U32(v) => v.len(),
            Self::U8(v) => v.len(),
        }
    }

    /// Returns `true` if the buffer contains zero elements.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the exact size of the backing allocation in bytes.
    pub fn byte_len(&self) -> usize {
        self.len() * self.dtype().size_bytes()
    }

    /// Borrows the backing `f32` slice or returns `DTypeMismatch`.
    pub fn as_f32_slice(&self) -> Result<&[f32]> {
        match self {
            Self::F32(v) => Ok(v.as_slice()),
            _ => Err(FerrumError::DTypeMismatch {
                expected: DType::F32,
                actual: self.dtype(),
            }),
        }
    }

    /// Borrows the backing `f16` slice or returns `DTypeMismatch`.
    pub fn as_f16_slice(&self) -> Result<&[f16]> {
        match self {
            Self::F16(v) => Ok(v.as_slice()),
            _ => Err(FerrumError::DTypeMismatch {
                expected: DType::F16,
                actual: self.dtype(),
            }),
        }
    }

    /// Borrows the backing `bf16` slice or returns `DTypeMismatch`.
    pub fn as_bf16_slice(&self) -> Result<&[bf16]> {
        match self {
            Self::Bf16(v) => Ok(v.as_slice()),
            _ => Err(FerrumError::DTypeMismatch {
                expected: DType::Bf16,
                actual: self.dtype(),
            }),
        }
    }

    /// Borrows the backing `i32` slice or returns `DTypeMismatch`.
    pub fn as_i32_slice(&self) -> Result<&[i32]> {
        match self {
            Self::I32(v) => Ok(v.as_slice()),
            _ => Err(FerrumError::DTypeMismatch {
                expected: DType::I32,
                actual: self.dtype(),
            }),
        }
    }

    /// Borrows the backing `u32` slice or returns `DTypeMismatch`.
    pub fn as_u32_slice(&self) -> Result<&[u32]> {
        match self {
            Self::U32(v) => Ok(v.as_slice()),
            _ => Err(FerrumError::DTypeMismatch {
                expected: DType::U32,
                actual: self.dtype(),
            }),
        }
    }

    /// Borrows the backing `u8` slice or returns `DTypeMismatch`.
    pub fn as_u8_slice(&self) -> Result<&[u8]> {
        match self {
            Self::U8(v) => Ok(v.as_slice()),
            _ => Err(FerrumError::DTypeMismatch {
                expected: DType::U8,
                actual: self.dtype(),
            }),
        }
    }
}

/// Device-tagged backing storage shared immutably across tensor views via `Arc<Storage>`.
///
/// Phase P01 implements host CPU storage (`Storage::Cpu`). Phase P02 will add
/// `Storage::Cuda(...)` behind `--features cuda` with explicit event-safe RAII lifetimes.
#[derive(Debug, Clone, PartialEq)]
pub enum Storage {
    /// Host CPU buffer.
    Cpu(CpuBuffer),
}

impl Storage {
    /// Returns the logical [`Device`] owning this storage allocation.
    pub fn device(&self) -> Device {
        match self {
            Self::Cpu(_) => Device::Cpu,
        }
    }

    /// Returns the element [`DType`] of this storage allocation.
    pub fn dtype(&self) -> DType {
        match self {
            Self::Cpu(buf) => buf.dtype(),
        }
    }

    /// Returns the total element capacity of this storage allocation.
    pub fn len(&self) -> usize {
        match self {
            Self::Cpu(buf) => buf.len(),
        }
    }

    /// Returns `true` if storage holds zero elements.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the total byte capacity of this storage allocation.
    pub fn byte_len(&self) -> usize {
        match self {
            Self::Cpu(buf) => buf.byte_len(),
        }
    }

    /// Borrows the underlying [`CpuBuffer`] or returns `DeviceMismatch`.
    pub fn as_cpu(&self) -> Result<&CpuBuffer> {
        match self {
            Self::Cpu(buf) => Ok(buf),
        }
    }
}
