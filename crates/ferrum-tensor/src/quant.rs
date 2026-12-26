//! Weight-only quantization formats (`INT8` per-row symmetric and `INT4` groupwise
//! symmetric nibble-packed), dequantization, error analysis, and CPU reference matmul
//! (Phase P08-T01).
//!
//! This module contains **zero `unsafe` code** (`#![forbid(unsafe_code)]`) and defines
//! exact bit-level layouts shared with FERRUM's fused CUDA kernels in P08-T02:
//!
//! - **`INT8` per-row symmetric (`QuantizedInt8Matrix`)**:
//!   For weight matrix `W[N, K]`, each row `n` stores scale
//!   `s_n = max_k(|W[n, k]|) / 127.0` (`1.0` if row is all zero) and `i8` weights
//!   `q[n, k] = clamp(round(W[n, k] / s_n), -127, 127)`.
//!   Dequantization: `W_hat[n, k] = (q[n, k] as f32) * s_n`.
//!
//! - **`INT4` groupwise symmetric nibble-packed (`QuantizedInt4Matrix`)**:
//!   For weight matrix `W[N, K]` with even `group_size = G` dividing `K`, each group
//!   `(n, g)` covering `k in [g*G, (g+1)*G)` stores scale
//!   `s_{n,g} = max_{k in group}(|W[n, k]|) / 7.0` (`1.0` if group is all zero) and
//!   signed 4-bit integers `q in [-7, +7]`. Two adjacent weights `(q0, q1)` are packed
//!   into one `u8` byte using offset-binary `+8` encoding:
//!   `byte = ((q0 + 8) as u8 & 0x0F) | (((q1 + 8) as u8 & 0x0F) << 4)`.
//!   Unpacking is branchless: `q0 = (byte & 0x0F) as i8 - 8`, `q1 = (byte >> 4) as i8 - 8`.
// The group index `g` addresses several parallel arrays with different strides, so range loops are clearer than iterators here.
#![allow(clippy::needless_range_loop)]

use ferrum_core::{FerrumError, Result};

/// Supported weight-only quantization formats in Phase P08.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantScheme {
    /// Per-output-row symmetric `INT8` (`q in [-127, +127]`, one scale per row).
    Int8PerRow,
    /// Groupwise symmetric `INT4` (`q in [-7, +7]`, nibble-packed offset `+8`, one scale per `group_size`).
    Int4Groupwise {
        /// Number of consecutive `K` weights sharing one scale factor (must be even and divide `K`).
        group_size: usize,
    },
}

impl QuantScheme {
    /// Human-readable short identifier for reports and benchmark JSON.
    pub fn label(&self) -> String {
        match self {
            Self::Int8PerRow => "w8_per_row".to_string(),
            Self::Int4Groupwise { group_size } => format!("w4_g{group_size}"),
        }
    }
}

/// Quantitative reconstruction accuracy of a quantized weight matrix vs its FP32 reference.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuantErrorStats {
    /// Total scalar weight elements compared.
    pub numel: usize,
    /// Root-mean-square error `sqrt(mean((w - w_hat)^2))`.
    pub rmse: f64,
    /// Maximum absolute elementwise reconstruction error `max(|w - w_hat|)`.
    pub max_abs_err: f32,
    /// Cosine similarity between flattened original and dequantized weight vectors.
    pub cosine_similarity: f64,
}

/// Computes reconstruction error metrics between `reference` and `approx` FP32 slices.
pub fn compute_quant_error_stats(reference: &[f32], approx: &[f32]) -> Result<QuantErrorStats> {
    if reference.len() != approx.len() {
        return Err(FerrumError::InvalidShape {
            message: format!(
                "quantization error comparison length mismatch: {} vs {}",
                reference.len(),
                approx.len()
            ),
        });
    }
    if reference.is_empty() {
        return Ok(QuantErrorStats {
            numel: 0,
            rmse: 0.0,
            max_abs_err: 0.0,
            cosine_similarity: 1.0,
        });
    }

    let mut sq_err = 0.0_f64;
    let mut dot = 0.0_f64;
    let mut norm_a = 0.0_f64;
    let mut norm_b = 0.0_f64;
    let mut max_abs = 0.0_f32;

    for (&a, &b) in reference.iter().zip(approx.iter()) {
        let diff = (a - b).abs();
        if diff > max_abs {
            max_abs = diff;
        }
        let af = f64::from(a);
        let bf = f64::from(b);
        let d = af - bf;
        sq_err += d * d;
        dot += af * bf;
        norm_a += af * af;
        norm_b += bf * bf;
    }

    let rmse = (sq_err / (reference.len() as f64)).sqrt();
    let denom = norm_a.sqrt() * norm_b.sqrt();
    let cosine_similarity = if denom > 0.0 { dot / denom } else { 1.0 };

    Ok(QuantErrorStats {
        numel: reference.len(),
        rmse,
        max_abs_err: max_abs,
        cosine_similarity,
    })
}

/// Weight-only per-row symmetric `INT8` matrix (`[rows, cols]`).
#[derive(Debug, Clone, PartialEq)]
pub struct QuantizedInt8Matrix {
    rows: usize,
    cols: usize,
    data: Vec<i8>,
    scales: Vec<f32>,
}

impl QuantizedInt8Matrix {
    /// Quantizes a contiguous row-major FP32 weight matrix `weights[rows, cols]` to per-row symmetric `INT8`.
    pub fn quantize_f32(weights: &[f32], rows: usize, cols: usize) -> Result<Self> {
        let expected = rows.checked_mul(cols).ok_or(FerrumError::Overflow {
            context: "QuantizedInt8Matrix rows * cols",
        })?;
        if weights.len() != expected {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "INT8 quantize_f32 expected {expected} elements for [{rows}, {cols}], got {}",
                    weights.len()
                ),
            });
        }

        let mut data = vec![0i8; expected];
        let mut scales = vec![1.0_f32; rows];

        for r in 0..rows {
            let row_slice = &weights[r * cols..(r + 1) * cols];
            let mut max_abs = 0.0_f32;
            for &v in row_slice {
                if !v.is_finite() {
                    return Err(FerrumError::invalid_input(format!(
                        "INT8 quantization rejected non-finite weight in row {r}: {v}"
                    )));
                }
                let a = v.abs();
                if a > max_abs {
                    max_abs = a;
                }
            }

            let scale = if max_abs > 0.0 {
                max_abs / 127.0_f32
            } else {
                1.0_f32
            };
            scales[r] = scale;
            let inv_scale = 1.0_f32 / scale;
            let dst_row = &mut data[r * cols..(r + 1) * cols];
            for (dst, &v) in dst_row.iter_mut().zip(row_slice.iter()) {
                let q = (v * inv_scale).round().clamp(-127.0_f32, 127.0_f32) as i8;
                *dst = q;
            }
        }

        Ok(Self {
            rows,
            cols,
            data,
            scales,
        })
    }

    /// Output dimension (`N`, number of rows).
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Input dimension (`K`, number of columns).
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Raw signed `INT8` weights (`[rows, cols]`).
    pub fn data(&self) -> &[i8] {
        &self.data
    }

    /// Per-row positive scale factors (`[rows]`).
    pub fn scales(&self) -> &[f32] {
        &self.scales
    }

    /// Exact CPU storage bytes (`data` `i8` + `scales` `f32`).
    pub fn storage_bytes(&self) -> usize {
        self.data.len() + self.scales.len() * std::mem::size_of::<f32>()
    }

    /// Exact GPU storage bytes when scales are stored in `FP16`/`BF16` (`data` `i8` + `scales` 2 B).
    pub fn storage_bytes_fp16_scales(&self) -> usize {
        self.data.len() + self.scales.len() * 2
    }

    /// Effective bits per weight assuming `FP16`/`BF16` scales.
    pub fn bits_per_weight_fp16_scales(&self) -> f64 {
        if self.data.is_empty() {
            return 0.0;
        }
        (self.storage_bytes_fp16_scales() as f64 * 8.0) / (self.data.len() as f64)
    }

    /// Dequantizes the full matrix back to row-major FP32 (`[rows, cols]`).
    pub fn dequantize_f32(&self) -> Vec<f32> {
        let mut out = vec![0.0_f32; self.data.len()];
        for r in 0..self.rows {
            let scale = self.scales[r];
            let src = &self.data[r * self.cols..(r + 1) * self.cols];
            let dst = &mut out[r * self.cols..(r + 1) * self.cols];
            for (d, &q) in dst.iter_mut().zip(src.iter()) {
                *d = f32::from(q) * scale;
            }
        }
        out
    }

    /// Computes reconstruction accuracy against the original FP32 `reference` weights.
    pub fn error_stats_against(&self, reference: &[f32]) -> Result<QuantErrorStats> {
        let deq = self.dequantize_f32();
        compute_quant_error_stats(reference, &deq)
    }

    /// Reference weight-only `INT8` linear projection: `Y[M, N] = X[M, K] @ W_hat[N, K]^T (+ bias)`.
    pub fn linear_nt_f32(&self, x: &[f32], bias: Option<&[f32]>, m: usize) -> Result<Vec<f32>> {
        let out_len = m.checked_mul(self.rows).ok_or(FerrumError::Overflow {
            context: "INT8 linear_nt output len",
        })?;
        let mut out = vec![0.0_f32; out_len];
        self.linear_nt_into(x, bias, &mut out, m)?;
        Ok(out)
    }

    /// Zero-allocation variant writing `Y[M, N] = X[M, K] @ W_hat[N, K]^T (+ bias)` into `out`.
    pub fn linear_nt_into(
        &self,
        x: &[f32],
        bias: Option<&[f32]>,
        out: &mut [f32],
        m: usize,
    ) -> Result<()> {
        let k = self.cols;
        let n = self.rows;
        let expected_x = m.checked_mul(k).ok_or(FerrumError::Overflow {
            context: "INT8 linear_nt input len",
        })?;
        let expected_out = m.checked_mul(n).ok_or(FerrumError::Overflow {
            context: "INT8 linear_nt output len",
        })?;
        if x.len() != expected_x {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "INT8 linear_nt input mismatch: expected {expected_x} for [{m}, {k}], got {}",
                    x.len()
                ),
            });
        }
        if out.len() != expected_out {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "INT8 linear_nt output mismatch: expected {expected_out} for [{m}, {n}], got {}",
                    out.len()
                ),
            });
        }
        if let Some(b) = bias
            && b.len() != n
        {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "INT8 linear_nt bias mismatch: expected {n}, got {}",
                    b.len()
                ),
            });
        }

        for row in 0..m {
            let x_row = &x[row * k..(row + 1) * k];
            let out_row = &mut out[row * n..(row + 1) * n];
            for col in 0..n {
                let q_row = &self.data[col * k..(col + 1) * k];
                let scale = self.scales[col];
                let mut dot = 0.0_f32;
                for i in 0..k {
                    dot += x_row[i] * f32::from(q_row[i]);
                }
                let base = bias.map_or(0.0_f32, |b| b[col]);
                out_row[col] = base + dot * scale;
            }
        }
        Ok(())
    }
}

/// Packs two signed 4-bit integers `q0, q1 in [-8, +7]` into one byte using offset `+8`.
#[inline]
pub fn pack_int4_pair(q0: i8, q1: i8) -> Result<u8> {
    if !(-8..=7).contains(&q0) || !(-8..=7).contains(&q1) {
        return Err(FerrumError::OutOfBounds {
            message: format!("INT4 values must be in [-8, 7], got ({q0}, {q1})"),
        });
    }
    let lo = (q0 + 8) as u8;
    let hi = (q1 + 8) as u8;
    Ok((lo & 0x0F) | ((hi & 0x0F) << 4))
}

/// Unpacks one offset-binary `+8` packed byte into `(q0, q1)` in `[-8, +7]`.
#[inline]
pub fn unpack_int4_pair(byte: u8) -> (i8, i8) {
    let q0 = ((byte & 0x0F) as i8) - 8;
    let q1 = ((byte >> 4) as i8) - 8;
    (q0, q1)
}

/// Weight-only groupwise symmetric nibble-packed `INT4` matrix (`[rows, cols]`).
///
/// Layout:
/// - `packed`: `[rows, cols / 2]` `u8`, low nibble = even column `2i`, high nibble = odd column `2i + 1`.
/// - `scales`: `[rows, cols / group_size]` `f32`, one positive scale per contiguous group of `group_size` weights.
#[derive(Debug, Clone, PartialEq)]
pub struct QuantizedInt4Matrix {
    rows: usize,
    cols: usize,
    group_size: usize,
    packed: Vec<u8>,
    scales: Vec<f32>,
}

impl QuantizedInt4Matrix {
    /// Quantizes a contiguous row-major FP32 matrix `weights[rows, cols]` to groupwise symmetric `INT4`.
    ///
    /// Enforces `group_size > 0`, `group_size % 2 == 0`, and `cols % group_size == 0`.
    pub fn quantize_f32(
        weights: &[f32],
        rows: usize,
        cols: usize,
        group_size: usize,
    ) -> Result<Self> {
        if group_size == 0 || !group_size.is_multiple_of(2) {
            return Err(FerrumError::invalid_input(format!(
                "INT4 group_size must be a positive even integer, got {group_size}"
            )));
        }
        if !cols.is_multiple_of(group_size) {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "INT4 cols ({cols}) must be an exact multiple of group_size ({group_size})"
                ),
            });
        }
        let expected = rows.checked_mul(cols).ok_or(FerrumError::Overflow {
            context: "QuantizedInt4Matrix rows * cols",
        })?;
        if weights.len() != expected {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "INT4 quantize_f32 expected {expected} elements for [{rows}, {cols}], got {}",
                    weights.len()
                ),
            });
        }

        let groups_per_row = cols / group_size;
        let packed_cols = cols / 2;
        let packed_len = rows.checked_mul(packed_cols).ok_or(FerrumError::Overflow {
            context: "QuantizedInt4Matrix packed len",
        })?;
        let scales_len = rows
            .checked_mul(groups_per_row)
            .ok_or(FerrumError::Overflow {
                context: "QuantizedInt4Matrix scales len",
            })?;

        let mut packed = vec![0u8; packed_len];
        let mut scales = vec![1.0_f32; scales_len];

        for r in 0..rows {
            let row_slice = &weights[r * cols..(r + 1) * cols];
            let dst_packed = &mut packed[r * packed_cols..(r + 1) * packed_cols];
            let dst_scales = &mut scales[r * groups_per_row..(r + 1) * groups_per_row];

            for g in 0..groups_per_row {
                let g_start = g * group_size;
                let group = &row_slice[g_start..g_start + group_size];

                let mut max_abs = 0.0_f32;
                for &v in group {
                    if !v.is_finite() {
                        return Err(FerrumError::invalid_input(format!(
                            "INT4 quantization rejected non-finite weight at row {r}, group {g}: {v}"
                        )));
                    }
                    let a = v.abs();
                    if a > max_abs {
                        max_abs = a;
                    }
                }

                let scale = if max_abs > 0.0 {
                    max_abs / 7.0_f32
                } else {
                    1.0_f32
                };
                dst_scales[g] = scale;
                let inv_scale = 1.0_f32 / scale;

                let pair_base = g_start / 2;
                for pair in 0..(group_size / 2) {
                    let v0 = group[2 * pair];
                    let v1 = group[2 * pair + 1];
                    let q0 = (v0 * inv_scale).round().clamp(-7.0_f32, 7.0_f32) as i8;
                    let q1 = (v1 * inv_scale).round().clamp(-7.0_f32, 7.0_f32) as i8;
                    dst_packed[pair_base + pair] = pack_int4_pair(q0, q1)?;
                }
            }
        }

        Ok(Self {
            rows,
            cols,
            group_size,
            packed,
            scales,
        })
    }

    /// Output dimension (`N`, number of rows).
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Input dimension (`K`, number of columns).
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Number of consecutive `K` weights per scale group (`G`).
    pub fn group_size(&self) -> usize {
        self.group_size
    }

    /// Number of scale groups per row (`cols / group_size`).
    pub fn groups_per_row(&self) -> usize {
        self.cols / self.group_size
    }

    /// Raw nibble-packed bytes (`[rows, cols / 2]`).
    pub fn packed(&self) -> &[u8] {
        &self.packed
    }

    /// Per-group scale factors (`[rows, cols / group_size]`).
    pub fn scales(&self) -> &[f32] {
        &self.scales
    }

    /// Exact CPU storage bytes (`packed` `u8` + `scales` `f32`).
    pub fn storage_bytes(&self) -> usize {
        self.packed.len() + self.scales.len() * std::mem::size_of::<f32>()
    }

    /// Exact GPU storage bytes when scales are stored in `FP16`/`BF16` (`packed` `u8` + `scales` 2 B).
    pub fn storage_bytes_fp16_scales(&self) -> usize {
        self.packed.len() + self.scales.len() * 2
    }

    /// Effective bits per weight assuming `FP16`/`BF16` scales (`4.0 + 16.0 / G`).
    pub fn bits_per_weight_fp16_scales(&self) -> f64 {
        let numel = self.rows * self.cols;
        if numel == 0 {
            return 0.0;
        }
        (self.storage_bytes_fp16_scales() as f64 * 8.0) / (numel as f64)
    }

    /// Dequantizes the entire packed matrix back to row-major FP32 (`[rows, cols]`).
    pub fn dequantize_f32(&self) -> Vec<f32> {
        let mut out = vec![0.0_f32; self.rows * self.cols];
        let groups_per_row = self.groups_per_row();
        let packed_cols = self.cols / 2;
        let pairs_per_group = self.group_size / 2;

        for r in 0..self.rows {
            let src_packed = &self.packed[r * packed_cols..(r + 1) * packed_cols];
            let src_scales = &self.scales[r * groups_per_row..(r + 1) * groups_per_row];
            let dst_row = &mut out[r * self.cols..(r + 1) * self.cols];

            for g in 0..groups_per_row {
                let scale = src_scales[g];
                let p_base = g * pairs_per_group;
                let k_base = g * self.group_size;
                for p in 0..pairs_per_group {
                    let (q0, q1) = unpack_int4_pair(src_packed[p_base + p]);
                    dst_row[k_base + 2 * p] = f32::from(q0) * scale;
                    dst_row[k_base + 2 * p + 1] = f32::from(q1) * scale;
                }
            }
        }
        out
    }

    /// Computes reconstruction accuracy against the original FP32 `reference` weights.
    pub fn error_stats_against(&self, reference: &[f32]) -> Result<QuantErrorStats> {
        let deq = self.dequantize_f32();
        compute_quant_error_stats(reference, &deq)
    }

    /// Reference weight-only `INT4` linear projection: `Y[M, N] = X[M, K] @ W_hat[N, K]^T (+ bias)`.
    pub fn linear_nt_f32(&self, x: &[f32], bias: Option<&[f32]>, m: usize) -> Result<Vec<f32>> {
        let out_len = m.checked_mul(self.rows).ok_or(FerrumError::Overflow {
            context: "INT4 linear_nt output len",
        })?;
        let mut out = vec![0.0_f32; out_len];
        self.linear_nt_into(x, bias, &mut out, m)?;
        Ok(out)
    }

    /// Zero-allocation variant writing `Y[M, N] = X[M, K] @ W_hat[N, K]^T (+ bias)` into `out`.
    pub fn linear_nt_into(
        &self,
        x: &[f32],
        bias: Option<&[f32]>,
        out: &mut [f32],
        m: usize,
    ) -> Result<()> {
        let k = self.cols;
        let n = self.rows;
        let expected_x = m.checked_mul(k).ok_or(FerrumError::Overflow {
            context: "INT4 linear_nt input len",
        })?;
        let expected_out = m.checked_mul(n).ok_or(FerrumError::Overflow {
            context: "INT4 linear_nt output len",
        })?;
        if x.len() != expected_x {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "INT4 linear_nt input mismatch: expected {expected_x} for [{m}, {k}], got {}",
                    x.len()
                ),
            });
        }
        if out.len() != expected_out {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "INT4 linear_nt output mismatch: expected {expected_out} for [{m}, {n}], got {}",
                    out.len()
                ),
            });
        }
        if let Some(b) = bias
            && b.len() != n
        {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "INT4 linear_nt bias mismatch: expected {n}, got {}",
                    b.len()
                ),
            });
        }

        let groups_per_row = self.groups_per_row();
        let packed_cols = k / 2;
        let pairs_per_group = self.group_size / 2;

        for row in 0..m {
            let x_row = &x[row * k..(row + 1) * k];
            let out_row = &mut out[row * n..(row + 1) * n];
            for col in 0..n {
                let p_row = &self.packed[col * packed_cols..(col + 1) * packed_cols];
                let s_row = &self.scales[col * groups_per_row..(col + 1) * groups_per_row];
                let mut acc = bias.map_or(0.0_f32, |b| b[col]);
                for g in 0..groups_per_row {
                    let scale = s_row[g];
                    let p_base = g * pairs_per_group;
                    let k_base = g * self.group_size;
                    let mut group_dot = 0.0_f32;
                    for p in 0..pairs_per_group {
                        let (q0, q1) = unpack_int4_pair(p_row[p_base + p]);
                        group_dot += x_row[k_base + 2 * p] * f32::from(q0)
                            + x_row[k_base + 2 * p + 1] * f32::from(q1);
                    }
                    acc += group_dot * scale;
                }
                out_row[col] = acc;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hand_computed_worked_example_matches_p08_t01_lesson() {
        let w = [-0.75_f32, 0.25, 1.40, -0.10];
        let x = [2.0_f32, -1.0, 0.5, 4.0];

        // INT8 per-row
        let q8 = QuantizedInt8Matrix::quantize_f32(&w, 1, 4).expect("q8");
        assert_eq!(q8.data(), &[-68i8, 23, 127, -9]);
        assert!((q8.scales()[0] - (1.40 / 127.0)).abs() < 1e-7);
        let y8 = q8.linear_nt_f32(&x, None, 1).expect("y8");
        assert!((y8[0] - (-1.4496063)).abs() < 1e-4, "y8={}", y8[0]);

        // INT4 groupwise (G = 4)
        let q4 = QuantizedInt4Matrix::quantize_f32(&w, 1, 4, 4).expect("q4");
        assert_eq!(q4.packed(), &[0x94u8, 0x7Fu8]);
        assert!((q4.scales()[0] - 0.20_f32).abs() < 1e-7);
        let deq4 = q4.dequantize_f32();
        for (a, b) in deq4.iter().zip([-0.80_f32, 0.20, 1.40, -0.20].iter()) {
            assert!((a - b).abs() < 1e-6);
        }
        let y4 = q4.linear_nt_f32(&x, None, 1).expect("y4");
        assert!((y4[0] - (-1.90_f32)).abs() < 1e-5, "y4={}", y4[0]);
    }

    #[test]
    fn int4_pack_unpack_round_trips_every_valid_pair() {
        for q0 in -8i8..=7 {
            for q1 in -8i8..=7 {
                let byte = pack_int4_pair(q0, q1).expect("pack");
                assert_eq!(unpack_int4_pair(byte), (q0, q1));
            }
        }
        assert!(pack_int4_pair(-9, 0).is_err());
        assert!(pack_int4_pair(0, 8).is_err());
    }

    #[test]
    fn quantized_linear_matches_explicit_dequant_matmul_for_int8_and_int4() {
        let m = 3usize;
        let k = 64usize;
        let n = 12usize;
        let mut x = vec![0.0_f32; m * k];
        let mut w = vec![0.0_f32; n * k];
        let mut bias = vec![0.0_f32; n];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i as f32) * 0.137).sin() * 0.8;
        }
        for (i, v) in w.iter_mut().enumerate() {
            *v = ((i as f32) * 0.293).cos() * 0.4;
        }
        for (i, v) in bias.iter_mut().enumerate() {
            *v = (i as f32) * 0.05 - 0.2;
        }

        // Include an all-zero row to prove zero-scale stability (no NaN!).
        w[3 * k..4 * k].fill(0.0);

        let ref_matmul = |deq_w: &[f32]| -> Vec<f32> {
            let mut out = vec![0.0_f32; m * n];
            for r in 0..m {
                for c in 0..n {
                    let mut acc = bias[c];
                    for i in 0..k {
                        acc += x[r * k + i] * deq_w[c * k + i];
                    }
                    out[r * n + c] = acc;
                }
            }
            out
        };

        let q8 = QuantizedInt8Matrix::quantize_f32(&w, n, k).expect("q8");
        let y8 = q8.linear_nt_f32(&x, Some(&bias), m).expect("y8");
        let y8_ref = ref_matmul(&q8.dequantize_f32());
        for (a, b) in y8.iter().zip(y8_ref.iter()) {
            assert!((a - b).abs() < 1e-5, "INT8 diff: {a} vs {b}");
        }
        let s8 = q8.error_stats_against(&w).expect("s8");
        assert!(s8.cosine_similarity > 0.9999);

        let q4 = QuantizedInt4Matrix::quantize_f32(&w, n, k, 32).expect("q4");
        let y4 = q4.linear_nt_f32(&x, Some(&bias), m).expect("y4");
        let y4_ref = ref_matmul(&q4.dequantize_f32());
        for (a, b) in y4.iter().zip(y4_ref.iter()) {
            assert!((a - b).abs() < 1e-5, "INT4 diff: {a} vs {b}");
        }
        let s4 = q4.error_stats_against(&w).expect("s4");
        assert!(s4.cosine_similarity > 0.99);
        assert!((q4.bits_per_weight_fp16_scales() - 4.5).abs() < 1e-9);
    }

    #[test]
    fn rejects_malformed_group_sizes_non_divisible_cols_and_nans() {
        let w = vec![0.1_f32; 4 * 10];
        assert!(QuantizedInt4Matrix::quantize_f32(&w, 4, 10, 0).is_err());
        assert!(QuantizedInt4Matrix::quantize_f32(&w, 4, 10, 5).is_err());
        assert!(QuantizedInt4Matrix::quantize_f32(&w, 4, 10, 4).is_err());

        let mut bad = vec![0.1_f32; 8];
        bad[3] = f32::NAN;
        assert!(QuantizedInt8Matrix::quantize_f32(&bad, 2, 4).is_err());
        assert!(QuantizedInt4Matrix::quantize_f32(&bad, 2, 4, 4).is_err());
    }
}
