//! Tensor element data types and checked byte-size calculations.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::error::{FerrumError, Result};

/// Numeric representation of every element inside a tensor buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DType {
    /// IEEE 754 single-precision float (32-bit, 4 bytes).
    F32,
    /// IEEE 754 half-precision float (16-bit, 2 bytes).
    F16,
    /// Brain floating-point format (16-bit, 2 bytes; same exponent range as F32).
    Bf16,
    /// Signed 32-bit integer (4 bytes).
    I32,
    /// Unsigned 32-bit integer (4 bytes; used for token IDs and positions).
    U32,
    /// Unsigned 8-bit integer (1 byte; used for raw masks or packed bytes).
    U8,
}

impl DType {
    /// Size of a single element in bytes.
    pub const fn size_bytes(self) -> usize {
        match self {
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::F16 | Self::Bf16 => 2,
            Self::U8 => 1,
        }
    }

    /// Required memory alignment for a single element in bytes.
    pub const fn alignment_bytes(self) -> usize {
        self.size_bytes()
    }

    /// Returns `true` for floating-point formats (`F32`, `F16`, `Bf16`).
    pub const fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F16 | Self::Bf16)
    }

    /// Canonical lowercase identifier for logs, manifests, and error messages.
    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
            Self::I32 => "i32",
            Self::U32 => "u32",
            Self::U8 => "u8",
        }
    }

    /// Computes `numel * self.size_bytes()` using checked arithmetic.
    pub fn checked_byte_len(self, numel: usize) -> Result<usize> {
        numel
            .checked_mul(self.size_bytes())
            .ok_or(FerrumError::Overflow {
                context: "tensor byte size calculation",
            })
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reports_exact_sizes_and_float_flags() {
        assert_eq!(DType::F32.size_bytes(), 4);
        assert_eq!(DType::F16.size_bytes(), 2);
        assert_eq!(DType::Bf16.size_bytes(), 2);
        assert_eq!(DType::I32.size_bytes(), 4);
        assert_eq!(DType::U32.size_bytes(), 4);
        assert_eq!(DType::U8.size_bytes(), 1);

        assert!(DType::F32.is_float());
        assert!(DType::F16.is_float());
        assert!(DType::Bf16.is_float());
        assert!(!DType::I32.is_float());
        assert!(!DType::U32.is_float());
        assert!(!DType::U8.is_float());
    }

    #[test]
    fn checked_byte_len_catches_overflow() {
        assert_eq!(DType::F32.checked_byte_len(6).expect("6 * 4"), 24);
        assert_eq!(DType::F16.checked_byte_len(0).expect("0 * 2"), 0);
        let err = DType::F32
            .checked_byte_len(usize::MAX)
            .expect_err("usize::MAX * 4 must overflow");
        assert!(matches!(err, FerrumError::Overflow { .. }));
    }
}
