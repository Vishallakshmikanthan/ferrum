//! Shared-storage `Tensor` handle with checked shapes, strides, offsets, and zero-copy views.

use std::sync::Arc;

use ferrum_core::{DType, Device, FerrumError, Result, Shape, Strides, TensorLayout};
use half::{bf16, f16};

use crate::storage::{CpuBuffer, Storage};

/// A multi-dimensional array view backed by reference-counted [`Storage`].
///
/// Cloning a `Tensor` or calling `reshape`, `transpose`, or `narrow` increments
/// the `Arc<Storage>` reference count in O(1) without copying element data.
#[derive(Debug, Clone)]
pub struct Tensor {
    dtype: DType,
    layout: TensorLayout,
    device: Device,
    storage: Arc<Storage>,
}

impl Tensor {
    /// Allocates a new zero-initialized contiguous tensor on `device`.
    ///
    /// In Phase P01, only `Device::Cpu` is implemented; requesting `Device::Cuda(_)`
    /// returns an explicit `Unsupported` error rather than silently falling back to CPU.
    pub fn zeros(shape: Shape, dtype: DType, device: Device) -> Result<Self> {
        match device {
            Device::Cpu => {
                let layout = TensorLayout::contiguous(shape)?;
                let buf = CpuBuffer::zeros(dtype, layout.shape().numel())?;
                Self::from_storage(Arc::new(Storage::Cpu(buf)), layout)
            }
            Device::Cuda(ordinal) => Err(FerrumError::Unsupported {
                feature: format!(
                    "CUDA tensor allocation on cuda:{ordinal} is scheduled for Phase P02 (no hidden CPU fallback)"
                ),
            }),
        }
    }

    /// Constructs a contiguous CPU `F32` tensor from owned host data.
    pub fn from_f32(data: Vec<f32>, dims: impl Into<Vec<usize>>) -> Result<Self> {
        let shape = Shape::new(dims)?;
        validate_data_len(data.len(), &shape)?;
        let layout = TensorLayout::contiguous(shape)?;
        Self::from_storage(Arc::new(Storage::Cpu(CpuBuffer::F32(data))), layout)
    }

    /// Constructs a contiguous CPU `F16` tensor from owned host data.
    pub fn from_f16(data: Vec<f16>, dims: impl Into<Vec<usize>>) -> Result<Self> {
        let shape = Shape::new(dims)?;
        validate_data_len(data.len(), &shape)?;
        let layout = TensorLayout::contiguous(shape)?;
        Self::from_storage(Arc::new(Storage::Cpu(CpuBuffer::F16(data))), layout)
    }

    /// Constructs a contiguous CPU `Bf16` tensor from owned host data.
    pub fn from_bf16(data: Vec<bf16>, dims: impl Into<Vec<usize>>) -> Result<Self> {
        let shape = Shape::new(dims)?;
        validate_data_len(data.len(), &shape)?;
        let layout = TensorLayout::contiguous(shape)?;
        Self::from_storage(Arc::new(Storage::Cpu(CpuBuffer::Bf16(data))), layout)
    }

    /// Constructs a contiguous CPU `I32` tensor from owned host data.
    pub fn from_i32(data: Vec<i32>, dims: impl Into<Vec<usize>>) -> Result<Self> {
        let shape = Shape::new(dims)?;
        validate_data_len(data.len(), &shape)?;
        let layout = TensorLayout::contiguous(shape)?;
        Self::from_storage(Arc::new(Storage::Cpu(CpuBuffer::I32(data))), layout)
    }

    /// Constructs a contiguous CPU `U32` tensor from owned host data.
    pub fn from_u32(data: Vec<u32>, dims: impl Into<Vec<usize>>) -> Result<Self> {
        let shape = Shape::new(dims)?;
        validate_data_len(data.len(), &shape)?;
        let layout = TensorLayout::contiguous(shape)?;
        Self::from_storage(Arc::new(Storage::Cpu(CpuBuffer::U32(data))), layout)
    }

    /// Constructs a contiguous CPU `U8` tensor from owned host data.
    pub fn from_u8(data: Vec<u8>, dims: impl Into<Vec<usize>>) -> Result<Self> {
        let shape = Shape::new(dims)?;
        validate_data_len(data.len(), &shape)?;
        let layout = TensorLayout::contiguous(shape)?;
        Self::from_storage(Arc::new(Storage::Cpu(CpuBuffer::U8(data))), layout)
    }

    /// Constructs a contiguous floating-point CPU tensor (`F32`, `F16`, or `Bf16`)
    /// from an `f32` slice.
    pub fn from_f32_with_dtype(
        data: &[f32],
        dims: impl Into<Vec<usize>>,
        dtype: DType,
    ) -> Result<Self> {
        let shape = Shape::new(dims)?;
        validate_data_len(data.len(), &shape)?;
        let layout = TensorLayout::contiguous(shape)?;
        let buf = CpuBuffer::from_f32_slice(dtype, data)?;
        Self::from_storage(Arc::new(Storage::Cpu(buf)), layout)
    }

    /// Creates a [`Tensor`] view over existing [`Storage`] after verifying that
    /// every valid coordinate in `layout` stays within `storage.len()`.
    pub fn from_storage(storage: Arc<Storage>, layout: TensorLayout) -> Result<Self> {
        layout.validate_bounds(storage.len())?;
        Ok(Self {
            dtype: storage.dtype(),
            device: storage.device(),
            layout,
            storage,
        })
    }

    /// Returns the element data type.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Returns the logical tensor shape.
    pub fn shape(&self) -> &Shape {
        self.layout.shape()
    }

    /// Returns the dimension lengths slice.
    pub fn dims(&self) -> &[usize] {
        self.layout.shape().dims()
    }

    /// Returns the number of axes (rank).
    pub fn rank(&self) -> usize {
        self.layout.shape().rank()
    }

    /// Returns the logical element count.
    pub fn numel(&self) -> usize {
        self.layout.shape().numel()
    }

    /// Returns the per-axis element strides.
    pub fn strides(&self) -> &Strides {
        self.layout.strides()
    }

    /// Returns the starting element offset in backing storage.
    pub fn storage_offset(&self) -> usize {
        self.layout.storage_offset()
    }

    /// Returns the full [`TensorLayout`].
    pub fn layout(&self) -> &TensorLayout {
        &self.layout
    }

    /// Returns the device holding this tensor's storage.
    pub fn device(&self) -> Device {
        self.device
    }

    /// Returns `true` if this view is row-major contiguous.
    pub fn is_contiguous(&self) -> bool {
        self.layout.is_contiguous()
    }

    /// Returns the logical byte length (`numel * dtype.size_bytes()`).
    pub fn byte_len(&self) -> Result<usize> {
        self.shape().checked_byte_len(self.dtype)
    }

    /// Returns the current strong reference count on the underlying `Arc<Storage>`.
    pub fn storage_ref_count(&self) -> usize {
        Arc::strong_count(&self.storage)
    }

    /// Borrows the underlying `Storage`.
    pub fn storage(&self) -> &Storage {
        &self.storage
    }

    /// Borrows a contiguous CPU `F32` view slice (`[offset .. offset + numel]`).
    pub fn as_f32_slice(&self) -> Result<&[f32]> {
        let (buf, start, end) = self.contiguous_cpu_range()?;
        let slice = buf.as_f32_slice()?;
        Ok(&slice[start..end])
    }

    /// Borrows a contiguous CPU `F16` view slice (`[offset .. offset + numel]`).
    pub fn as_f16_slice(&self) -> Result<&[f16]> {
        let (buf, start, end) = self.contiguous_cpu_range()?;
        let slice = buf.as_f16_slice()?;
        Ok(&slice[start..end])
    }

    /// Borrows a contiguous CPU `Bf16` view slice (`[offset .. offset + numel]`).
    pub fn as_bf16_slice(&self) -> Result<&[bf16]> {
        let (buf, start, end) = self.contiguous_cpu_range()?;
        let slice = buf.as_bf16_slice()?;
        Ok(&slice[start..end])
    }

    /// Borrows a contiguous CPU `I32` view slice (`[offset .. offset + numel]`).
    pub fn as_i32_slice(&self) -> Result<&[i32]> {
        let (buf, start, end) = self.contiguous_cpu_range()?;
        let slice = buf.as_i32_slice()?;
        Ok(&slice[start..end])
    }

    /// Borrows a contiguous CPU `U32` view slice (`[offset .. offset + numel]`).
    pub fn as_u32_slice(&self) -> Result<&[u32]> {
        let (buf, start, end) = self.contiguous_cpu_range()?;
        let slice = buf.as_u32_slice()?;
        Ok(&slice[start..end])
    }

    /// Borrows a contiguous CPU `U8` view slice (`[offset .. offset + numel]`).
    pub fn as_u8_slice(&self) -> Result<&[u8]> {
        let (buf, start, end) = self.contiguous_cpu_range()?;
        let slice = buf.as_u8_slice()?;
        Ok(&slice[start..end])
    }

    /// Converts a contiguous CPU floating-point tensor (`F32`, `F16`, or `Bf16`)
    /// into an owned `Vec<f32>` for reference comparison or inspection.
    pub fn to_vec_f32(&self) -> Result<Vec<f32>> {
        let (buf, start, end) = self.contiguous_cpu_range()?;
        match buf {
            CpuBuffer::F32(v) => Ok(v[start..end].to_vec()),
            CpuBuffer::F16(v) => Ok(v[start..end].iter().copied().map(f16::to_f32).collect()),
            CpuBuffer::Bf16(v) => Ok(v[start..end].iter().copied().map(bf16::to_f32).collect()),
            other => Err(FerrumError::Unsupported {
                feature: format!(
                    "to_vec_f32 is only supported for floating-point dtypes, got {}",
                    other.dtype()
                ),
            }),
        }
    }

    /// Returns a zero-copy reshaped view when the tensor is contiguous and
    /// `new_shape.numel() == self.numel()`.
    pub fn reshape(&self, new_dims: impl Into<Vec<usize>>) -> Result<Self> {
        self.layout.require_contiguous()?;
        let new_shape = Shape::new(new_dims)?;
        if new_shape.numel() != self.numel() {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "cannot reshape tensor of shape {} ({} elements) to {} ({} elements)",
                    self.shape(),
                    self.numel(),
                    new_shape,
                    new_shape.numel()
                ),
            });
        }
        let strides = new_shape.contiguous_strides()?;
        let new_layout = TensorLayout::with_strides(new_shape, strides, self.storage_offset())?;
        Self::from_storage(Arc::clone(&self.storage), new_layout)
    }

    /// Returns a zero-copy transposed view swapping axes `dim0` and `dim1`.
    pub fn transpose(&self, dim0: usize, dim1: usize) -> Result<Self> {
        let new_layout = self.layout.transpose(dim0, dim1)?;
        Self::from_storage(Arc::clone(&self.storage), new_layout)
    }

    /// Returns a zero-copy sliced view along `dim` covering `start .. start + len`.
    pub fn narrow(&self, dim: usize, start: usize, len: usize) -> Result<Self> {
        let new_layout = self.layout.narrow(dim, start, len)?;
        Self::from_storage(Arc::clone(&self.storage), new_layout)
    }

    /// Materializes a contiguous offset-0 CPU copy of any strided or offset view.
    ///
    /// If the tensor is already contiguous with `storage_offset == 0`, returns a
    /// zero-copy `Tensor::clone()`.
    pub fn contiguous(&self) -> Result<Self> {
        if self.device != Device::Cpu {
            return Err(FerrumError::DeviceMismatch {
                expected: Device::Cpu,
                actual: self.device,
            });
        }
        if self.is_contiguous() && self.storage_offset() == 0 {
            return Ok(self.clone());
        }

        let src_buf = self.storage.as_cpu()?;
        let numel = self.numel();
        let target_layout = TensorLayout::contiguous(self.shape().clone())?;

        if numel == 0 {
            let empty_buf = CpuBuffer::zeros(self.dtype, 0)?;
            return Self::from_storage(Arc::new(Storage::Cpu(empty_buf)), target_layout);
        }

        let linear_indices = collect_row_major_indices(&self.layout)?;
        let out_buf = match src_buf {
            CpuBuffer::F32(src) => CpuBuffer::F32(linear_indices.iter().map(|&i| src[i]).collect()),
            CpuBuffer::F16(src) => CpuBuffer::F16(linear_indices.iter().map(|&i| src[i]).collect()),
            CpuBuffer::Bf16(src) => {
                CpuBuffer::Bf16(linear_indices.iter().map(|&i| src[i]).collect())
            }
            CpuBuffer::I32(src) => CpuBuffer::I32(linear_indices.iter().map(|&i| src[i]).collect()),
            CpuBuffer::U32(src) => CpuBuffer::U32(linear_indices.iter().map(|&i| src[i]).collect()),
            CpuBuffer::U8(src) => CpuBuffer::U8(linear_indices.iter().map(|&i| src[i]).collect()),
        };

        Self::from_storage(Arc::new(Storage::Cpu(out_buf)), target_layout)
    }

    fn contiguous_cpu_range(&self) -> Result<(&CpuBuffer, usize, usize)> {
        if self.device != Device::Cpu {
            return Err(FerrumError::DeviceMismatch {
                expected: Device::Cpu,
                actual: self.device,
            });
        }
        self.layout.require_contiguous()?;
        let buf = self.storage.as_cpu()?;
        let start = self.storage_offset();
        let end = start
            .checked_add(self.numel())
            .ok_or(FerrumError::Overflow {
                context: "contiguous slice end offset",
            })?;
        if end > buf.len() {
            return Err(FerrumError::OutOfBounds {
                message: format!(
                    "contiguous range {start}..{end} exceeds storage length {}",
                    buf.len()
                ),
            });
        }
        Ok((buf, start, end))
    }
}

fn validate_data_len(actual: usize, shape: &Shape) -> Result<()> {
    if actual != shape.numel() {
        return Err(FerrumError::InvalidShape {
            message: format!(
                "data length ({actual}) does not match shape {} ({} elements)",
                shape,
                shape.numel()
            ),
        });
    }
    Ok(())
}

fn collect_row_major_indices(layout: &TensorLayout) -> Result<Vec<usize>> {
    let dims = layout.shape().dims();
    let numel = layout.shape().numel();
    let mut indices = Vec::with_capacity(numel);

    if dims.is_empty() {
        indices.push(layout.checked_linear_index(&[])?);
        return Ok(indices);
    }

    let mut coord = vec![0usize; dims.len()];
    for _ in 0..numel {
        indices.push(layout.checked_linear_index(&coord)?);
        for axis in (0..dims.len()).rev() {
            coord[axis] += 1;
            if coord[axis] < dims[axis] {
                break;
            }
            coord[axis] = 0;
        }
    }
    Ok(indices)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constructs_cpu_tensors_and_tracks_shared_storage_refcounts() {
        let t = Tensor::from_f32(vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0], [2, 3])
            .expect("valid 2x3 tensor");
        assert_eq!(t.dtype(), DType::F32);
        assert_eq!(t.device(), Device::Cpu);
        assert_eq!(t.dims(), &[2, 3]);
        assert_eq!(t.strides().as_slice(), &[3, 1]);
        assert_eq!(t.byte_len().expect("bytes"), 24);
        assert_eq!(t.storage_ref_count(), 1);
        assert_eq!(
            t.as_f32_slice().expect("slice"),
            &[10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
        );

        let reshaped = t.reshape([3, 2]).expect("zero-copy reshape");
        assert_eq!(t.storage_ref_count(), 2);
        assert_eq!(reshaped.dims(), &[3, 2]);
        assert_eq!(reshaped.strides().as_slice(), &[2, 1]);
        assert_eq!(
            reshaped.as_f32_slice().expect("slice"),
            &[10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
        );

        drop(reshaped);
        assert_eq!(t.storage_ref_count(), 1);
    }

    #[test]
    fn transpose_and_narrow_views_materialize_accurately_via_contiguous() {
        let a = Tensor::from_f32(vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0], [2, 3]).expect("2x3");

        let t = a.transpose(0, 1).expect("transpose");
        assert!(!t.is_contiguous());
        assert_eq!(a.storage_ref_count(), 2);
        assert!(matches!(
            t.as_f32_slice(),
            Err(FerrumError::Unsupported { .. })
        ));
        assert!(matches!(
            t.reshape([6]),
            Err(FerrumError::Unsupported { .. })
        ));

        let t_contig = t.contiguous().expect("materialize transposed view");
        assert!(t_contig.is_contiguous());
        assert_eq!(t_contig.dims(), &[3, 2]);
        assert_eq!(
            t_contig.as_f32_slice().expect("slice"),
            &[10.0, 40.0, 20.0, 50.0, 30.0, 60.0]
        );

        // Narrowing outer axis stays contiguous with non-zero storage_offset!
        let row1 = a.narrow(0, 1, 1).expect("narrow row 1");
        assert!(row1.is_contiguous());
        assert_eq!(row1.storage_offset(), 3);
        assert_eq!(
            row1.as_f32_slice().expect("row 1 slice"),
            &[40.0, 50.0, 60.0]
        );

        // Narrowing inner axis creates a non-contiguous view.
        let cols = a.narrow(1, 1, 2).expect("narrow cols 1..3");
        assert!(!cols.is_contiguous());
        let cols_contig = cols.contiguous().expect("contiguous cols");
        assert_eq!(
            cols_contig.as_f32_slice().expect("cols slice"),
            &[20.0, 30.0, 50.0, 60.0]
        );
    }

    #[test]
    fn rejects_invalid_lengths_dtypes_and_cuda_without_hidden_fallback() {
        assert!(matches!(
            Tensor::from_f32(vec![1.0, 2.0], [2, 2]),
            Err(FerrumError::InvalidShape { .. })
        ));

        let shape = Shape::new([2, 2]).expect("2x2");
        assert!(matches!(
            Tensor::zeros(shape, DType::F32, Device::Cuda(0)),
            Err(FerrumError::Unsupported { .. })
        ));

        let f16_tensor =
            Tensor::from_f32_with_dtype(&[1.5, -2.25], [2], DType::F16).expect("f16 tensor");
        assert!(matches!(
            f16_tensor.as_f32_slice(),
            Err(FerrumError::DTypeMismatch {
                expected: DType::F32,
                actual: DType::F16,
            })
        ));
        assert_eq!(f16_tensor.to_vec_f32().expect("to f32"), vec![1.5, -2.25]);
    }
}
