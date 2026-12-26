#![forbid(unsafe_code)]
//! Core domain types, typed errors, tensor layout metadata, and manifest schemas for FERRUM.
//!
//! This crate sits at the bottom of the workspace dependency graph:
//! it has no CUDA dependency and contains zero `unsafe` code.

pub mod device;
pub mod dtype;
pub mod error;
pub mod manifest;
pub mod shape;

pub use device::Device;
pub use dtype::DType;
pub use error::{FerrumError, Result};
pub use manifest::{
    BuildInfo, CudaDeviceInfo, CudaDriverVersion, CudaProbeReport, CudaProbeStatus,
    CudaToolkitVersion, EnvironmentManifest, HostInfo, MANIFEST_SCHEMA_VERSION, ToolCheck,
    ToolStatus, bytes_to_gib, bytes_to_mib, detect_driver_toolkit_warnings,
};
pub use shape::{Shape, Strides, TensorLayout};
