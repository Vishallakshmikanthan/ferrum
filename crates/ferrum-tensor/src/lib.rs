#![forbid(unsafe_code)]
//! Tensor views, RAII CPU storage buffers, CPU reference operators, and backend dispatch.
//!
//! This crate contains zero `unsafe` code. Every tensor operation validates device,
//! dtype, contiguous layout, and shape invariants before executing math.

pub mod backend;
pub mod ops;
pub mod quant;
pub mod storage;
pub mod tensor;

pub use backend::{Backend, CpuBackend, select_backend};
pub use half::{bf16, f16};
pub use quant::{
    QuantErrorStats, QuantScheme, QuantizedInt4Matrix, QuantizedInt8Matrix,
    compute_quant_error_stats, pack_int4_pair, unpack_int4_pair,
};
pub use storage::{CpuBuffer, Storage};
pub use tensor::Tensor;
