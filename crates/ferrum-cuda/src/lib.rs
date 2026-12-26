#![cfg_attr(not(feature = "cuda"), forbid(unsafe_code))]
//! CUDA Driver API boundary and live GPU hardware probe for FERRUM.
//!
//! When compiled without `--features cuda` (the default CPU build), this crate
//! compiles zero `unsafe` code and reports an actionable `Blocked` probe status.
//! When compiled with `--features cuda`, it dynamically loads the OS NVIDIA
//! driver (`nvcuda.dll` on Windows, `libcuda.so.1` on Linux) and queries every
//! device property dynamically without hardcoding GPU capabilities.

#[cfg(feature = "cuda")]
pub mod ffi;
pub mod probe;

pub use probe::{is_cuda_feature_enabled, parse_c_string_buffer, probe_cuda};
