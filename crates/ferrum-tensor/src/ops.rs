//! CPU reference implementations of core Transformer operators in FP32.
//!
//! Clarity and numerical correctness are prioritized over CPU speed so every
//! future CUDA kernel (Phase P02+) has a simple, verified ground-truth oracle.

use ferrum_core::{DType, Device, FerrumError, Result, Shape};

use crate::tensor::Tensor;

/// Elementwise addition (`out = a + b`) on contiguous CPU FP32 tensors with identical shapes.
pub fn add(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    require_cpu_f32_contiguous(a)?;
    require_cpu_f32_contiguous(b)?;
    require_same_shape(a.shape(), b.shape(), "add")?;
    let out = add_f32(a.as_f32_slice()?, b.as_f32_slice()?);
    Tensor::from_f32(out, a.dims().to_vec())
}

/// Matrix multiplication (`2-D` or batched `N-D`) on contiguous CPU FP32 tensors.
///
/// Supports `[..., M, K] x [..., K, N] -> [..., M, N]` where leading batch
/// dimensions match exactly.
pub fn matmul(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    require_cpu_f32_contiguous(a)?;
    require_cpu_f32_contiguous(b)?;
    let (out, out_shape) = matmul_f32(a.as_f32_slice()?, a.dims(), b.as_f32_slice()?, b.dims())?;
    Tensor::from_f32(out, out_shape.dims().to_vec())
}

/// Numerically stable softmax over the last axis of a contiguous CPU FP32 tensor.
pub fn softmax(x: &Tensor) -> Result<Tensor> {
    require_cpu_f32_contiguous(x)?;
    let out = softmax_f32(x.as_f32_slice()?, x.dims())?;
    Tensor::from_f32(out, x.dims().to_vec())
}

/// Root Mean Square Layer Normalization over the last axis (`x: [..., D]`, `weight: [D]`).
pub fn rms_norm(x: &Tensor, weight: &Tensor, eps: f32) -> Result<Tensor> {
    require_cpu_f32_contiguous(x)?;
    require_cpu_f32_contiguous(weight)?;
    let out = rms_norm_f32(
        x.as_f32_slice()?,
        x.dims(),
        weight.as_f32_slice()?,
        weight.dims(),
        eps,
    )?;
    Tensor::from_f32(out, x.dims().to_vec())
}

/// Elementwise SiLU (`x / (1 + exp(-x))`) on a contiguous CPU FP32 tensor.
pub fn silu(x: &Tensor) -> Result<Tensor> {
    require_cpu_f32_contiguous(x)?;
    let out = silu_f32(x.as_f32_slice()?);
    Tensor::from_f32(out, x.dims().to_vec())
}

/// Fused SwiGLU activation (`SiLU(gate) * up`) on contiguous CPU FP32 tensors.
pub fn silu_mul(gate: &Tensor, up: &Tensor) -> Result<Tensor> {
    require_cpu_f32_contiguous(gate)?;
    require_cpu_f32_contiguous(up)?;
    require_same_shape(gate.shape(), up.shape(), "silu_mul")?;
    let out = silu_mul_f32(gate.as_f32_slice()?, up.as_f32_slice()?);
    Tensor::from_f32(out, gate.dims().to_vec())
}

/// Half-split Rotary Positional Embedding (NeoX / Qwen2 / Llama convention).
///
/// Expects `x` with shape `[batch, heads, seq_len, head_dim]` where `head_dim`
/// is positive and even, `positions.len() == seq_len`, and finite `rope_theta > 0`.
pub fn rope(x: &Tensor, positions: &[u32], rope_theta: f32) -> Result<Tensor> {
    require_cpu_f32_contiguous(x)?;
    let out = rope_f32(x.as_f32_slice()?, x.dims(), positions, rope_theta)?;
    Tensor::from_f32(out, x.dims().to_vec())
}

/// Scaled dot-product attention with Grouped Query Attention (GQA) and optional causal masking.
///
/// Expects `q: [B, H_q, S_q, D]`, `k: [B, H_kv, S_kv, D]`, `v: [B, H_kv, S_kv, D]`
/// with `H_q % H_kv == 0`. When `causal == true`, query `qi` attends to key `ki`
/// iff `ki <= (S_kv - S_q) + qi` (supporting both prefill `S_q == S_kv` and decode `S_q == 1`).
pub fn attention(q: &Tensor, k: &Tensor, v: &Tensor, causal: bool) -> Result<Tensor> {
    require_cpu_f32_contiguous(q)?;
    require_cpu_f32_contiguous(k)?;
    require_cpu_f32_contiguous(v)?;
    let (out, out_shape) = attention_f32(
        q.as_f32_slice()?,
        q.dims(),
        k.as_f32_slice()?,
        k.dims(),
        v.as_f32_slice()?,
        v.dims(),
        causal,
    )?;
    Tensor::from_f32(out, out_shape.dims().to_vec())
}

// ---------------------------------------------------------------------------
// Core slice-level FP32 reference implementations (reused by CpuBackend for
// F32 native execution and F16/Bf16 FP32-accumulation dispatch).
// ---------------------------------------------------------------------------

pub(crate) fn add_f32(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b.iter()).map(|(&x, &y)| x + y).collect()
}

pub(crate) fn matmul_f32(
    a: &[f32],
    a_dims: &[usize],
    b: &[f32],
    b_dims: &[usize],
) -> Result<(Vec<f32>, Shape)> {
    let rank = a_dims.len();
    if rank < 2 || b_dims.len() != rank {
        return Err(FerrumError::InvalidShape {
            message: format!(
                "matmul requires matching ranks >= 2, got a={a_dims:?} and b={b_dims:?}"
            ),
        });
    }

    let batch_dims = &a_dims[..rank - 2];
    if batch_dims != &b_dims[..rank - 2] {
        return Err(FerrumError::InvalidShape {
            message: format!(
                "matmul batch dimensions must match exactly, got a={a_dims:?} and b={b_dims:?}"
            ),
        });
    }

    let m = a_dims[rank - 2];
    let k = a_dims[rank - 1];
    let k_b = b_dims[rank - 2];
    let n = b_dims[rank - 1];
    if k != k_b {
        return Err(FerrumError::InvalidShape {
            message: format!(
                "matmul inner dimensions mismatch: a={a_dims:?} (K={k}) vs b={b_dims:?} (K={k_b})"
            ),
        });
    }

    let mut out_dims = batch_dims.to_vec();
    out_dims.push(m);
    out_dims.push(n);
    let out_shape = Shape::new(out_dims)?;

    let batch_count = batch_dims
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or(FerrumError::Overflow {
            context: "matmul batch element count",
        })?;

    let mut out = vec![0.0_f32; out_shape.numel()];
    if out.is_empty() || k == 0 {
        return Ok((out, out_shape));
    }

    let a_stride = m * k;
    let b_stride = k * n;
    let out_stride = m * n;

    for batch in 0..batch_count {
        let a_mat = &a[batch * a_stride..(batch + 1) * a_stride];
        let b_mat = &b[batch * b_stride..(batch + 1) * b_stride];
        let c_mat = &mut out[batch * out_stride..(batch + 1) * out_stride];

        for row in 0..m {
            let a_row = &a_mat[row * k..(row + 1) * k];
            let c_row = &mut c_mat[row * n..(row + 1) * n];
            for col in 0..n {
                let mut acc = 0.0_f32;
                for inner in 0..k {
                    acc += a_row[inner] * b_mat[inner * n + col];
                }
                c_row[col] = acc;
            }
        }
    }

    Ok((out, out_shape))
}

pub(crate) fn softmax_f32(x: &[f32], dims: &[usize]) -> Result<Vec<f32>> {
    if dims.is_empty() {
        return Err(FerrumError::InvalidShape {
            message: "softmax requires rank >= 1 (cannot apply over 0-D scalar)".to_string(),
        });
    }
    let cols = *dims.last().unwrap_or(&0);
    if cols == 0 {
        return Err(FerrumError::InvalidShape {
            message: format!("softmax requires non-zero last dimension, got shape {dims:?}"),
        });
    }

    let mut out = vec![0.0_f32; x.len()];
    if x.is_empty() {
        return Ok(out);
    }

    for (src_row, dst_row) in x.chunks_exact(cols).zip(out.chunks_exact_mut(cols)) {
        let max_val = src_row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0_f32;
        for (dst, &val) in dst_row.iter_mut().zip(src_row.iter()) {
            let exp_val = (val - max_val).exp();
            *dst = exp_val;
            sum += exp_val;
        }
        let inv_sum = 1.0_f32 / sum;
        for dst in dst_row.iter_mut() {
            *dst *= inv_sum;
        }
    }

    Ok(out)
}

pub(crate) fn rms_norm_f32(
    x: &[f32],
    x_dims: &[usize],
    weight: &[f32],
    w_dims: &[usize],
    eps: f32,
) -> Result<Vec<f32>> {
    if x_dims.is_empty() {
        return Err(FerrumError::InvalidShape {
            message: "rms_norm requires input rank >= 1".to_string(),
        });
    }
    if w_dims.len() != 1 {
        return Err(FerrumError::InvalidShape {
            message: format!("rms_norm weight must be 1-D [D], got shape {w_dims:?}"),
        });
    }
    let hidden = *x_dims.last().unwrap_or(&0);
    if hidden == 0 {
        return Err(FerrumError::InvalidShape {
            message: format!("rms_norm requires non-zero last dimension, got shape {x_dims:?}"),
        });
    }
    if w_dims[0] != hidden {
        return Err(FerrumError::InvalidShape {
            message: format!(
                "rms_norm weight length ({}) must match input last dimension ({hidden})",
                w_dims[0]
            ),
        });
    }
    if !eps.is_finite() || eps < 0.0 {
        return Err(FerrumError::invalid_input(format!(
            "rms_norm eps must be finite and >= 0.0, got {eps}"
        )));
    }

    let mut out = vec![0.0_f32; x.len()];
    if x.is_empty() {
        return Ok(out);
    }

    let inv_hidden = 1.0_f32 / (hidden as f32);
    for (src_row, dst_row) in x.chunks_exact(hidden).zip(out.chunks_exact_mut(hidden)) {
        let sum_sq: f32 = src_row.iter().map(|&v| v * v).sum();
        let inv_rms = 1.0_f32 / (sum_sq * inv_hidden + eps).sqrt();
        for ((dst, &val), &w) in dst_row.iter_mut().zip(src_row.iter()).zip(weight.iter()) {
            *dst = val * inv_rms * w;
        }
    }

    Ok(out)
}

pub(crate) fn silu_f32(x: &[f32]) -> Vec<f32> {
    x.iter().map(|&v| v / (1.0_f32 + (-v).exp())).collect()
}

pub(crate) fn silu_mul_f32(gate: &[f32], up: &[f32]) -> Vec<f32> {
    gate.iter()
        .zip(up.iter())
        .map(|(&g, &u)| (g / (1.0_f32 + (-g).exp())) * u)
        .collect()
}

pub(crate) fn rope_f32(
    x: &[f32],
    x_dims: &[usize],
    positions: &[u32],
    rope_theta: f32,
) -> Result<Vec<f32>> {
    if x_dims.len() != 4 {
        return Err(FerrumError::InvalidShape {
            message: format!(
                "rope requires 4-D input [batch, heads, seq_len, head_dim], got {x_dims:?}"
            ),
        });
    }
    let [batch, heads, seq_len, head_dim] = [x_dims[0], x_dims[1], x_dims[2], x_dims[3]];
    if head_dim == 0 || !head_dim.is_multiple_of(2) {
        return Err(FerrumError::InvalidShape {
            message: format!("rope requires positive even head_dim, got {head_dim}"),
        });
    }
    if positions.len() != seq_len {
        return Err(FerrumError::InvalidShape {
            message: format!(
                "rope positions length ({}) must match seq_len ({seq_len})",
                positions.len()
            ),
        });
    }
    if !rope_theta.is_finite() || rope_theta <= 0.0 {
        return Err(FerrumError::invalid_input(format!(
            "rope_theta must be finite and > 0.0, got {rope_theta}"
        )));
    }

    let mut out = vec![0.0_f32; x.len()];
    if x.is_empty() {
        return Ok(out);
    }

    let half = head_dim / 2;
    let theta_f64 = f64::from(rope_theta);
    let inv_freq: Vec<f64> = (0..half)
        .map(|i| theta_f64.powf(-2.0 * (i as f64) / (head_dim as f64)))
        .collect();

    // Precompute cos/sin table for each sequence position once (reused across all batches and heads).
    let mut cos_table = Vec::with_capacity(seq_len * half);
    let mut sin_table = Vec::with_capacity(seq_len * half);
    for &pos in positions {
        let pos_f64 = f64::from(pos);
        for &freq in &inv_freq {
            let angle = pos_f64 * freq;
            cos_table.push(angle.cos() as f32);
            sin_table.push(angle.sin() as f32);
        }
    }

    for b in 0..batch {
        for h in 0..heads {
            for s in 0..seq_len {
                let base = ((b * heads + h) * seq_len + s) * head_dim;
                let trig_base = s * half;
                for i in 0..half {
                    let x0 = x[base + i];
                    let x1 = x[base + half + i];
                    let c = cos_table[trig_base + i];
                    let sn = sin_table[trig_base + i];
                    out[base + i] = x0 * c - x1 * sn;
                    out[base + half + i] = x1 * c + x0 * sn;
                }
            }
        }
    }

    Ok(out)
}

pub(crate) fn attention_f32(
    q: &[f32],
    q_dims: &[usize],
    k: &[f32],
    k_dims: &[usize],
    v: &[f32],
    v_dims: &[usize],
    causal: bool,
) -> Result<(Vec<f32>, Shape)> {
    if q_dims.len() != 4 || k_dims.len() != 4 || v_dims.len() != 4 {
        return Err(FerrumError::InvalidShape {
            message: format!(
                "attention requires 4-D [B, H, S, D] tensors, got q={q_dims:?}, k={k_dims:?}, v={v_dims:?}"
            ),
        });
    }

    let [batch, h_q, s_q, head_dim] = [q_dims[0], q_dims[1], q_dims[2], q_dims[3]];
    let [b_k, h_kv, s_kv, d_k] = [k_dims[0], k_dims[1], k_dims[2], k_dims[3]];
    let [b_v, h_v, s_v, d_v] = [v_dims[0], v_dims[1], v_dims[2], v_dims[3]];

    if batch != b_k || batch != b_v {
        return Err(FerrumError::InvalidShape {
            message: format!("attention batch mismatch: q={batch}, k={b_k}, v={b_v}"),
        });
    }
    if h_q == 0 || h_kv == 0 || h_v != h_kv || !h_q.is_multiple_of(h_kv) {
        return Err(FerrumError::InvalidShape {
            message: format!(
                "attention invalid GQA head counts: h_q={h_q}, h_k={h_kv}, h_v={h_v} (require h_k == h_v > 0 and h_q % h_k == 0)"
            ),
        });
    }
    if s_kv == 0 || s_kv != s_v {
        return Err(FerrumError::InvalidShape {
            message: format!(
                "attention key/value sequence length mismatch or zero: s_k={s_kv}, s_v={s_v}"
            ),
        });
    }
    if head_dim == 0 || head_dim != d_k || head_dim != d_v {
        return Err(FerrumError::InvalidShape {
            message: format!("attention head_dim mismatch or zero: q={head_dim}, k={d_k}, v={d_v}"),
        });
    }
    if causal && s_q > s_kv {
        return Err(FerrumError::InvalidShape {
            message: format!(
                "causal attention requires s_q ({s_q}) <= s_kv ({s_kv}) so every query attends to at least one key"
            ),
        });
    }

    let out_shape = Shape::new([batch, h_q, s_q, head_dim])?;
    let mut out = vec![0.0_f32; out_shape.numel()];
    if out.is_empty() {
        return Ok((out, out_shape));
    }

    let scale = 1.0_f32 / (head_dim as f32).sqrt();
    let group_size = h_q / h_kv;
    let causal_offset = if causal { s_kv - s_q } else { 0 };
    let mut scores = vec![0.0_f32; s_kv];

    for b in 0..batch {
        for hq in 0..h_q {
            let hkv = hq / group_size;
            for qi in 0..s_q {
                let q_base = ((b * h_q + hq) * s_q + qi) * head_dim;
                let q_vec = &q[q_base..q_base + head_dim];

                let attended_len = if causal { causal_offset + qi + 1 } else { s_kv };
                let mut max_score = f32::NEG_INFINITY;

                for (ki, score_slot) in scores[..attended_len].iter_mut().enumerate() {
                    let k_base = ((b * h_kv + hkv) * s_kv + ki) * head_dim;
                    let k_vec = &k[k_base..k_base + head_dim];
                    let dot: f32 = q_vec
                        .iter()
                        .zip(k_vec.iter())
                        .map(|(&qv, &kv)| qv * kv)
                        .sum();
                    let scaled = dot * scale;
                    *score_slot = scaled;
                    if scaled > max_score {
                        max_score = scaled;
                    }
                }

                // Stable softmax across `scores[..attended_len]`.
                let mut exp_sum = 0.0_f32;
                for score_slot in &mut scores[..attended_len] {
                    let e = (*score_slot - max_score).exp();
                    *score_slot = e;
                    exp_sum += e;
                }
                let inv_sum = 1.0_f32 / exp_sum;

                let out_vec = &mut out[q_base..q_base + head_dim];
                for (ki, &unnorm_weight) in scores[..attended_len].iter().enumerate() {
                    let prob = unnorm_weight * inv_sum;
                    let v_base = ((b * h_kv + hkv) * s_kv + ki) * head_dim;
                    let v_vec = &v[v_base..v_base + head_dim];
                    for (o, &vv) in out_vec.iter_mut().zip(v_vec.iter()) {
                        *o += prob * vv;
                    }
                }
            }
        }
    }

    Ok((out, out_shape))
}

fn require_cpu_f32_contiguous(t: &Tensor) -> Result<()> {
    if t.device() != Device::Cpu {
        return Err(FerrumError::DeviceMismatch {
            expected: Device::Cpu,
            actual: t.device(),
        });
    }
    if t.dtype() != DType::F32 {
        return Err(FerrumError::DTypeMismatch {
            expected: DType::F32,
            actual: t.dtype(),
        });
    }
    t.layout().require_contiguous()
}

pub(crate) fn require_same_shape(a: &Shape, b: &Shape, op: &str) -> Result<()> {
    if a != b {
        return Err(FerrumError::InvalidShape {
            message: format!("{op} requires identical shapes, got {a} and {b}"),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: &[f32], expected: &[f32], atol: f32) {
        assert_eq!(actual.len(), expected.len(), "slice length mismatch");
        for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                (a - e).abs() <= atol,
                "index {i}: actual={a}, expected={e}, diff={}, atol={atol}",
                (a - e).abs()
            );
        }
    }

    #[test]
    fn hand_computed_matmul_matches_worked_example() {
        let a = Tensor::from_f32(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3]).expect("a");
        let b = Tensor::from_f32(vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0], [3, 2]).expect("b");
        let c = matmul(&a, &b).expect("matmul");
        assert_eq!(c.dims(), &[2, 2]);
        assert_close(
            c.as_f32_slice().expect("slice"),
            &[58.0, 64.0, 139.0, 154.0],
            1e-6,
        );
    }

    #[test]
    fn stable_softmax_handles_extreme_logits_without_nan() {
        let x = Tensor::from_f32(
            vec![1000.0, 1001.0, 1000.0, -1000.0, -999.0, -1000.0],
            [2, 3],
        )
        .expect("x");
        let y = softmax(&x).expect("softmax");
        let vals = y.as_f32_slice().expect("slice");
        assert!(vals.iter().all(|v| v.is_finite()));
        let expected_row = [0.211_941_56_f32, 0.576_116_9, 0.211_941_56];
        assert_close(&vals[0..3], &expected_row, 1e-6);
        assert_close(&vals[3..6], &expected_row, 1e-6);
        assert!((vals[0..3].iter().sum::<f32>() - 1.0).abs() <= 1e-6);
    }

    #[test]
    fn hand_computed_rms_norm_matches_worked_example() {
        let x = Tensor::from_f32(vec![3.0, 4.0], [1, 2]).expect("x");
        let w = Tensor::from_f32(vec![2.0, 0.5], [2]).expect("w");
        let y = rms_norm(&x, &w, 1e-5).expect("rms_norm");
        assert_close(
            y.as_f32_slice().expect("slice"),
            &[1.697_055_6, 0.565_685_2],
            1e-5,
        );
    }

    #[test]
    fn hand_computed_silu_and_silu_mul_match_worked_example() {
        let gate = Tensor::from_f32(vec![0.0, 1.0], [2]).expect("gate");
        let up = Tensor::from_f32(vec![5.0, 2.0], [2]).expect("up");
        let s = silu(&gate).expect("silu");
        assert_close(s.as_f32_slice().expect("slice"), &[0.0, 0.731_058_6], 1e-6);

        let sm = silu_mul(&gate, &up).expect("silu_mul");
        assert_close(sm.as_f32_slice().expect("slice"), &[0.0, 1.462_117_2], 1e-6);
    }

    #[test]
    fn hand_computed_rope_matches_worked_example() {
        let x = Tensor::from_f32(vec![1.0, 0.0, 0.0, 1.0], [1, 1, 1, 4]).expect("x");
        let y = rope(&x, &[1], 10_000.0).expect("rope");
        assert_close(
            y.as_f32_slice().expect("slice"),
            &[0.540_302_3, -0.009_999_833, 0.841_470_96, 0.999_95],
            1e-6,
        );
    }

    #[test]
    fn causal_gqa_attention_masks_future_tokens() {
        // B=1, H_q=2, H_kv=1 (GQA group size 2), S=2, D=2
        let q = Tensor::from_f32(
            vec![
                1.0, 0.0, 0.0, 1.0, // head 0: q0=[1,0], q1=[0,1]
                0.0, 1.0, 1.0, 0.0, // head 1: q0=[0,1], q1=[1,0]
            ],
            [1, 2, 2, 2],
        )
        .expect("q");
        let k = Tensor::from_f32(vec![1.0, 0.0, 0.0, 1.0], [1, 1, 2, 2]).expect("k");
        let v = Tensor::from_f32(vec![10.0, 20.0, 30.0, 40.0], [1, 1, 2, 2]).expect("v");

        let out = attention(&q, &k, &v, true).expect("causal GQA attention");
        let vals = out.as_f32_slice().expect("slice");
        // Under causal masking, position 0 can ONLY see v0 = [10, 20] for both query heads!
        assert_close(&vals[0..2], &[10.0, 20.0], 1e-6);
        assert_close(&vals[4..6], &[10.0, 20.0], 1e-6);
    }

    #[test]
    fn rejects_malformed_shapes_and_non_contiguous_inputs() {
        let a = Tensor::from_f32(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3]).expect("a");
        let b_bad = Tensor::from_f32(vec![1.0, 2.0, 3.0, 4.0], [2, 2]).expect("b_bad");
        assert!(matches!(
            matmul(&a, &b_bad),
            Err(FerrumError::InvalidShape { .. })
        ));

        let a_t = a.transpose(0, 1).expect("transpose");
        assert!(matches!(
            softmax(&a_t),
            Err(FerrumError::Unsupported { .. })
        ));

        let odd_rope = Tensor::from_f32(vec![1.0, 2.0, 3.0], [1, 1, 1, 3]).expect("odd");
        assert!(matches!(
            rope(&odd_rope, &[0], 10_000.0),
            Err(FerrumError::InvalidShape { .. })
        ));

        let x = Tensor::from_f32(vec![1.0, 2.0], [1, 2]).expect("x");
        let w = Tensor::from_f32(vec![1.0, 1.0], [2]).expect("w");
        assert!(matches!(
            rms_norm(&x, &w, -1e-5),
            Err(FerrumError::InvalidInput { .. })
        ));
    }
}
