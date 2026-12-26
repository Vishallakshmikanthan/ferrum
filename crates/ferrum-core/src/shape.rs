//! Checked tensor shapes, strides, and memory layout validation.
//!
//! All dimension products, stride multiplications, and offset additions use
//! checked arithmetic so malformed or adversarial shapes produce typed errors
//! instead of overflowing silently.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::dtype::DType;
use crate::error::{FerrumError, Result};

/// Validated tensor dimensions (`[d_0, d_1, ..., d_{r-1}]`).
///
/// Construction via [`Shape::new`] guarantees that both the total element count
/// (`numel`) and row-major contiguous strides fit in `usize` without overflow.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Shape {
    dims: Vec<usize>,
    numel: usize,
}

impl Shape {
    /// Creates a validated [`Shape`], rejecting dimensions whose product or
    /// contiguous strides would overflow `usize`.
    pub fn new(dims: impl Into<Vec<usize>>) -> Result<Self> {
        let dims = dims.into();

        let numel = dims.iter().try_fold(1usize, |acc, &dim| {
            acc.checked_mul(dim).ok_or(FerrumError::Overflow {
                context: "shape element count",
            })
        })?;

        // Also validate right-to-left contiguous strides using `dim.max(1)` so
        // shapes like `[0, usize::MAX, 2]` cannot hide an overflowing suffix.
        let mut stride = 1usize;
        for &dim in dims.iter().rev() {
            stride = stride
                .checked_mul(dim.max(1))
                .ok_or(FerrumError::Overflow {
                    context: "contiguous stride calculation",
                })?;
        }

        Ok(Self { dims, numel })
    }

    /// Creates a 0-D scalar shape (`[]`, `numel == 1`).
    pub fn scalar() -> Self {
        Self {
            dims: Vec::new(),
            numel: 1,
        }
    }

    /// Returns the dimension lengths as a slice.
    pub fn dims(&self) -> &[usize] {
        &self.dims
    }

    /// Returns the number of axes (0 for scalar, 1 for vector, 2 for matrix, etc.).
    pub fn rank(&self) -> usize {
        self.dims.len()
    }

    /// Returns the length of a single axis or a typed `InvalidShape` error if out of range.
    pub fn dim(&self, axis: usize) -> Result<usize> {
        self.dims
            .get(axis)
            .copied()
            .ok_or_else(|| FerrumError::InvalidShape {
                message: format!(
                    "axis {axis} out of bounds for shape {} (rank {})",
                    self,
                    self.rank()
                ),
            })
    }

    /// Total number of logical elements (`product(dims)`).
    pub fn numel(&self) -> usize {
        self.numel
    }

    /// Returns `true` if the shape has rank 0 (`[]`).
    pub fn is_scalar(&self) -> bool {
        self.dims.is_empty()
    }

    /// Returns `true` if any dimension is `0` (`numel == 0`).
    pub fn is_empty(&self) -> bool {
        self.numel == 0
    }

    /// Computes row-major C-contiguous strides for this shape.
    ///
    /// Example: `[2, 3, 4]` -> `[12, 4, 1]`.
    pub fn contiguous_strides(&self) -> Result<Strides> {
        let mut strides = vec![0usize; self.dims.len()];
        let mut running = 1usize;
        for (i, &dim) in self.dims.iter().enumerate().rev() {
            strides[i] = running;
            running = running
                .checked_mul(dim.max(1))
                .ok_or(FerrumError::Overflow {
                    context: "contiguous stride calculation",
                })?;
        }
        Ok(Strides::new(strides))
    }

    /// Computes total logical byte length (`numel * dtype.size_bytes()`) safely.
    pub fn checked_byte_len(&self, dtype: DType) -> Result<usize> {
        dtype.checked_byte_len(self.numel)
    }
}

impl fmt::Display for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self.dims)
    }
}

/// Element step sizes per tensor axis.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Strides(Vec<usize>);

impl Strides {
    /// Wraps a vector of per-axis element strides.
    pub fn new(strides: impl Into<Vec<usize>>) -> Self {
        Self(strides.into())
    }

    /// Returns the strides as a slice.
    pub fn as_slice(&self) -> &[usize] {
        &self.0
    }

    /// Returns the number of stride axes.
    pub fn rank(&self) -> usize {
        self.0.len()
    }
}

impl fmt::Display for Strides {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self.0)
    }
}

/// Complete view geometry mapping multi-dimensional indices to flat storage offsets.
///
/// Linear element index for coordinates `[i_0, ..., i_{r-1}]`:
/// `storage_offset + sum(i_k * strides[k])`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TensorLayout {
    shape: Shape,
    strides: Strides,
    storage_offset: usize,
}

impl TensorLayout {
    /// Creates a row-major contiguous layout starting at element offset `0`.
    pub fn contiguous(shape: Shape) -> Result<Self> {
        let strides = shape.contiguous_strides()?;
        Ok(Self {
            shape,
            strides,
            storage_offset: 0,
        })
    }

    /// Creates a validated strided layout, verifying rank match and checking that
    /// the highest reachable element index cannot overflow `usize`.
    pub fn with_strides(shape: Shape, strides: Strides, storage_offset: usize) -> Result<Self> {
        if shape.rank() != strides.rank() {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "shape rank ({}) does not match strides rank ({})",
                    shape.rank(),
                    strides.rank()
                ),
            });
        }

        let layout = Self {
            shape,
            strides,
            storage_offset,
        };
        // Validate right away that max reachable element index + 1 does not overflow `usize`.
        let _ = layout.required_storage_elements()?;
        Ok(layout)
    }

    /// Returns the logical tensor shape.
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// Returns the element strides per axis.
    pub fn strides(&self) -> &Strides {
        &self.strides
    }

    /// Returns the starting element offset in backing storage.
    pub fn storage_offset(&self) -> usize {
        self.storage_offset
    }

    /// Returns `true` if elements sit contiguously in row-major order starting
    /// at `storage_offset`.
    ///
    /// Axes of length `1` may carry any stride (matching PyTorch semantics),
    /// and empty tensors (`numel == 0`) are trivially contiguous.
    pub fn is_contiguous(&self) -> bool {
        if self.shape.is_empty() {
            return true;
        }
        let mut expected_stride = 1usize;
        for (&dim, &stride) in self
            .shape
            .dims()
            .iter()
            .zip(self.strides.as_slice().iter())
            .rev()
        {
            if dim > 1 {
                if stride != expected_stride {
                    return false;
                }
                expected_stride = match expected_stride.checked_mul(dim) {
                    Some(v) => v,
                    None => return false,
                };
            }
        }
        true
    }

    /// Fails with `FerrumError::Unsupported` if this layout is not contiguous.
    pub fn require_contiguous(&self) -> Result<()> {
        if self.is_contiguous() {
            Ok(())
        } else {
            Err(FerrumError::Unsupported {
                feature: format!(
                    "non-contiguous tensor layout (shape={}, strides={}); call .contiguous() explicitly",
                    self.shape, self.strides
                ),
            })
        }
    }

    /// Minimum backing storage capacity (in elements) required so every valid
    /// coordinate in this view stays in bounds.
    pub fn required_storage_elements(&self) -> Result<usize> {
        if self.shape.is_empty() {
            return Ok(self.storage_offset);
        }

        let mut max_index = self.storage_offset;
        for (&dim, &stride) in self.shape.dims().iter().zip(self.strides.as_slice().iter()) {
            let max_coord = dim - 1;
            let span = max_coord.checked_mul(stride).ok_or(FerrumError::Overflow {
                context: "tensor layout span calculation",
            })?;
            max_index = max_index.checked_add(span).ok_or(FerrumError::Overflow {
                context: "tensor layout max index calculation",
            })?;
        }

        max_index.checked_add(1).ok_or(FerrumError::Overflow {
            context: "tensor required storage elements",
        })
    }

    /// Validates that a backing buffer of `storage_elements` elements can safely
    /// hold every coordinate addressed by this layout.
    pub fn validate_bounds(&self, storage_elements: usize) -> Result<()> {
        let required = self.required_storage_elements()?;
        if required > storage_elements {
            return Err(FerrumError::OutOfBounds {
                message: format!(
                    "layout (shape={}, strides={}, offset={}) requires at least {} storage elements, but storage has {}",
                    self.shape, self.strides, self.storage_offset, required, storage_elements
                ),
            });
        }
        Ok(())
    }

    /// Converts a multi-dimensional coordinate into a checked flat storage index.
    pub fn checked_linear_index(&self, indices: &[usize]) -> Result<usize> {
        if indices.len() != self.shape.rank() {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "expected {} coordinate indices for shape {}, got {}",
                    self.shape.rank(),
                    self.shape,
                    indices.len()
                ),
            });
        }

        let mut linear = self.storage_offset;
        for (axis, ((&idx, &dim), &stride)) in indices
            .iter()
            .zip(self.shape.dims().iter())
            .zip(self.strides.as_slice().iter())
            .enumerate()
        {
            if idx >= dim {
                return Err(FerrumError::OutOfBounds {
                    message: format!(
                        "index {idx} out of bounds for axis {axis} with dimension {dim} (shape {})",
                        self.shape
                    ),
                });
            }
            let delta = idx.checked_mul(stride).ok_or(FerrumError::Overflow {
                context: "linear index stride multiply",
            })?;
            linear = linear.checked_add(delta).ok_or(FerrumError::Overflow {
                context: "linear index offset add",
            })?;
        }

        Ok(linear)
    }

    /// Returns a zero-copy transposed layout swapping `dim0` and `dim1`.
    pub fn transpose(&self, dim0: usize, dim1: usize) -> Result<Self> {
        let rank = self.shape.rank();
        if dim0 >= rank || dim1 >= rank {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "transpose axes ({dim0}, {dim1}) out of bounds for rank {rank} (shape {})",
                    self.shape
                ),
            });
        }

        let mut new_dims = self.shape.dims().to_vec();
        let mut new_strides = self.strides.as_slice().to_vec();
        new_dims.swap(dim0, dim1);
        new_strides.swap(dim0, dim1);

        Self::with_strides(
            Shape::new(new_dims)?,
            Strides::new(new_strides),
            self.storage_offset,
        )
    }

    /// Returns a zero-copy narrowed layout slicing `start .. start + len` along `dim`.
    pub fn narrow(&self, dim: usize, start: usize, len: usize) -> Result<Self> {
        let axis_len = self.shape.dim(dim)?;
        let end = start.checked_add(len).ok_or(FerrumError::Overflow {
            context: "narrow end index",
        })?;
        if end > axis_len {
            return Err(FerrumError::OutOfBounds {
                message: format!(
                    "narrow(dim={dim}, start={start}, len={len}) exceeds axis length {axis_len} for shape {}",
                    self.shape
                ),
            });
        }

        let stride = self.strides.as_slice()[dim];
        let offset_delta = start.checked_mul(stride).ok_or(FerrumError::Overflow {
            context: "narrow storage offset multiply",
        })?;
        let new_offset =
            self.storage_offset
                .checked_add(offset_delta)
                .ok_or(FerrumError::Overflow {
                    context: "narrow storage offset add",
                })?;

        let mut new_dims = self.shape.dims().to_vec();
        new_dims[dim] = len;

        Self::with_strides(Shape::new(new_dims)?, self.strides.clone(), new_offset)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn computes_contiguous_strides_and_linear_indices() {
        let shape = Shape::new([2, 3, 4]).expect("valid 3D shape");
        assert_eq!(shape.rank(), 3);
        assert_eq!(shape.numel(), 24);
        assert_eq!(shape.checked_byte_len(DType::F32).expect("bytes"), 96);

        let layout = TensorLayout::contiguous(shape).expect("contiguous layout");
        assert_eq!(layout.strides().as_slice(), &[12, 4, 1]);
        assert!(layout.is_contiguous());
        assert_eq!(layout.required_storage_elements().expect("req"), 24);
        assert_eq!(layout.checked_linear_index(&[1, 2, 3]).expect("idx"), 23);
        assert_eq!(layout.checked_linear_index(&[0, 1, 2]).expect("idx"), 6);
    }

    #[test]
    fn handles_scalar_and_empty_shapes() {
        let scalar = TensorLayout::contiguous(Shape::scalar()).expect("scalar layout");
        assert!(scalar.shape().is_scalar());
        assert_eq!(scalar.shape().numel(), 1);
        assert!(scalar.is_contiguous());
        assert_eq!(scalar.required_storage_elements().expect("req"), 1);
        assert_eq!(scalar.checked_linear_index(&[]).expect("idx"), 0);

        let empty = TensorLayout::contiguous(Shape::new([2, 0, 4]).expect("empty")).expect("ok");
        assert!(empty.shape().is_empty());
        assert_eq!(empty.shape().numel(), 0);
        assert!(empty.is_contiguous());
        assert_eq!(empty.strides().as_slice(), &[4, 4, 1]);
        assert_eq!(empty.required_storage_elements().expect("req"), 0);
    }

    #[test]
    fn detects_overflow_in_shapes_and_strides() {
        assert!(matches!(
            Shape::new([usize::MAX, 2]),
            Err(FerrumError::Overflow { .. })
        ));
        assert!(matches!(
            Shape::new([0, usize::MAX, 2]),
            Err(FerrumError::Overflow { .. })
        ));

        let shape = Shape::new([2, 2]).expect("2x2");
        let bad = TensorLayout::with_strides(shape, Strides::new([usize::MAX, 1]), 1);
        assert!(matches!(bad, Err(FerrumError::Overflow { .. })));
    }

    #[test]
    fn transpose_and_narrow_preserve_indexing_and_detect_contiguity() {
        let base = TensorLayout::contiguous(Shape::new([2, 3]).expect("2x3")).expect("layout");

        let transposed = base.transpose(0, 1).expect("transpose");
        assert_eq!(transposed.shape().dims(), &[3, 2]);
        assert_eq!(transposed.strides().as_slice(), &[1, 3]);
        assert!(!transposed.is_contiguous());
        assert!(transposed.require_contiguous().is_err());
        assert_eq!(
            transposed.checked_linear_index(&[2, 1]).expect("t[2,1]"),
            base.checked_linear_index(&[1, 2]).expect("b[1,2]")
        );

        let row1 = base.narrow(0, 1, 1).expect("narrow row 1");
        assert_eq!(row1.shape().dims(), &[1, 3]);
        assert_eq!(row1.storage_offset(), 3);
        assert!(row1.is_contiguous());
        assert!(row1.validate_bounds(6).is_ok());
        assert!(matches!(
            row1.validate_bounds(5),
            Err(FerrumError::OutOfBounds { .. })
        ));

        let cols = base.narrow(1, 1, 2).expect("narrow cols 1..3");
        assert_eq!(cols.shape().dims(), &[2, 2]);
        assert_eq!(cols.storage_offset(), 1);
        assert!(!cols.is_contiguous());
    }

    #[test]
    fn rejects_invalid_rank_and_out_of_bounds_coordinates() {
        let shape = Shape::new([2, 3]).expect("2x3");
        assert!(matches!(
            TensorLayout::with_strides(shape.clone(), Strides::new([1]), 0),
            Err(FerrumError::InvalidShape { .. })
        ));

        let layout = TensorLayout::contiguous(shape).expect("layout");
        assert!(matches!(
            layout.checked_linear_index(&[2, 0]),
            Err(FerrumError::OutOfBounds { .. })
        ));
        assert!(matches!(
            layout.checked_linear_index(&[0]),
            Err(FerrumError::InvalidShape { .. })
        ));
    }
}
