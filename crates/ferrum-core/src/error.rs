//! Typed error hierarchy for FERRUM.
//!
//! Every fallible operation in FERRUM returns `Result<T>` with an explicit
//! `FerrumError` variant rather than suppressing failures or using untyped strings.

use thiserror::Error;

use crate::device::Device;
use crate::dtype::DType;

/// Shared result alias used across all FERRUM crates.
pub type Result<T> = std::result::Result<T, FerrumError>;

/// Top-level error enum for FERRUM runtime, probe, and validation failures.
#[derive(Debug, Error)]
pub enum FerrumError {
    /// Caller supplied an invalid argument, value, or configuration.
    #[error("invalid input: {message}")]
    InvalidInput {
        /// Human-readable reason explaining what was invalid.
        message: String,
    },

    /// Tensor shape, stride, or dimension contract was violated.
    #[error("invalid shape: {message}")]
    InvalidShape {
        /// Human-readable description of the shape mismatch or invalid layout.
        message: String,
    },

    /// Coordinate, slice, or storage view exceeded backing buffer bounds.
    #[error("out of bounds: {message}")]
    OutOfBounds {
        /// Human-readable description of the bounds violation.
        message: String,
    },

    /// Operation received a tensor on a different device than required (no hidden transfers).
    #[error(
        "device mismatch: expected {expected}, got {actual} (explicit upload/download required)"
    )]
    DeviceMismatch {
        /// Device required by the backend or operation.
        expected: Device,
        /// Actual device of the supplied tensor.
        actual: Device,
    },

    /// Operation received tensors with incompatible element data types (no hidden casts).
    #[error("dtype mismatch: expected {expected}, got {actual}")]
    DTypeMismatch {
        /// Expected element dtype.
        expected: DType,
        /// Actual element dtype.
        actual: DType,
    },

    /// Checked integer arithmetic overflowed while computing sizes or offsets.
    #[error("integer overflow during {context}")]
    Overflow {
        /// Operation that overflowed (for example, `"tensor byte size calculation"`).
        context: &'static str,
    },

    /// Filesystem or operating-system I/O operation failed.
    #[error("I/O error{}: {source}", path.as_deref().map(|p| format!(" ({p})")).unwrap_or_default())]
    Io {
        /// Optional path associated with the failed I/O operation.
        path: Option<String>,
        /// Underlying OS I/O error.
        #[source]
        source: std::io::Error,
    },

    /// CUDA is disabled at compile time, missing a driver, or has no usable device.
    #[error("CUDA unavailable: {reason} (remediation: {remediation})")]
    CudaUnavailable {
        /// Why CUDA could not be used.
        reason: String,
        /// Actionable step for the owner to resolve or inspect the block.
        remediation: String,
    },

    /// A CUDA Driver API C call returned a non-zero `CUresult` status code.
    #[error("CUDA Driver API error in {operation}: {name} (code {code}) — {description}")]
    CudaDriver {
        /// Driver API symbol name (for example, `"cuInit"`).
        operation: &'static str,
        /// Raw `CUresult` numeric code.
        code: i32,
        /// Symbolic name returned by `cuGetErrorName` (or fallback).
        name: String,
        /// Human-readable message returned by `cuGetErrorString` (or fallback).
        description: String,
    },

    /// Requested feature or backend path is explicitly not supported yet.
    #[error("unsupported feature: {feature}")]
    Unsupported {
        /// Description of the unsupported feature or configuration.
        feature: String,
    },

    /// Unexpected invariant violation inside FERRUM.
    #[error("internal error: {message}")]
    Internal {
        /// Diagnostic message describing the broken invariant.
        message: String,
    },
}

impl FerrumError {
    /// Constructs an `InvalidInput` error from any string-like message.
    pub fn invalid_input(message: impl Into<String>) -> Self {
        Self::InvalidInput {
            message: message.into(),
        }
    }

    /// Constructs an `Io` error tagged with the failing file path.
    pub fn io_with_path(path: impl Into<String>, source: std::io::Error) -> Self {
        Self::Io {
            path: Some(path.into()),
            source,
        }
    }

    /// Constructs a `CudaUnavailable` error with both a reason and a remediation hint.
    pub fn cuda_unavailable(reason: impl Into<String>, remediation: impl Into<String>) -> Self {
        Self::CudaUnavailable {
            reason: reason.into(),
            remediation: remediation.into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::error::Error;

    #[test]
    fn invalid_input_formats_cleanly() {
        let err = FerrumError::invalid_input("raw CUDA version must be positive");
        assert_eq!(
            err.to_string(),
            "invalid input: raw CUDA version must be positive"
        );
    }

    #[test]
    fn io_error_preserves_source_and_path() {
        let io_err = std::io::Error::new(std::io::ErrorKind::NotFound, "missing manifest");
        let err = FerrumError::io_with_path("configs/environment-manifest.json", io_err);
        assert!(
            err.to_string()
                .contains("configs/environment-manifest.json")
        );
        assert!(err.source().is_some());
    }

    #[test]
    fn cuda_driver_error_displays_operation_and_code() {
        let err = FerrumError::CudaDriver {
            operation: "cuInit",
            code: 100,
            name: "CUDA_ERROR_NO_DEVICE".to_string(),
            description: "no CUDA-capable device is detected".to_string(),
        };
        let rendered = err.to_string();
        assert!(rendered.contains("cuInit"));
        assert!(rendered.contains("CUDA_ERROR_NO_DEVICE"));
        assert!(rendered.contains("100"));
    }
}
