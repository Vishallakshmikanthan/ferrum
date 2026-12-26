#![forbid(unsafe_code)]
//! Lightweight JSON stdin/stdout operator runner for live PyTorch differential tests.
//!
//! Reads `{ "cases": [ ... ] }` from stdin, evaluates each case through FERRUM's
//! `CpuBackend`, and prints `{ "results": [ { "shape": [...], "data": [...] } ] }`.

use std::io::{self, Read};

use ferrum_tensor::{Backend, CpuBackend, Tensor};
use serde::{Deserialize, Serialize};

#[derive(Debug, Deserialize)]
struct InputBatch {
    cases: Vec<OpCase>,
}

#[derive(Debug, Deserialize)]
struct TensorPayload {
    shape: Vec<usize>,
    data: Vec<f32>,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum OpCase {
    Add {
        a: TensorPayload,
        b: TensorPayload,
    },
    Matmul {
        a: TensorPayload,
        b: TensorPayload,
    },
    Softmax {
        x: TensorPayload,
    },
    RmsNorm {
        x: TensorPayload,
        weight: TensorPayload,
        eps: f32,
    },
    Silu {
        x: TensorPayload,
    },
    SiluMul {
        gate: TensorPayload,
        up: TensorPayload,
    },
    Rope {
        x: TensorPayload,
        positions: Vec<u32>,
        rope_theta: f32,
    },
    Attention {
        q: TensorPayload,
        k: TensorPayload,
        v: TensorPayload,
        causal: bool,
    },
}

#[derive(Debug, Serialize)]
struct OutputBatch {
    results: Vec<TensorResult>,
}

#[derive(Debug, Serialize)]
struct TensorResult {
    shape: Vec<usize>,
    data: Vec<f32>,
}

fn to_tensor(payload: TensorPayload) -> Tensor {
    Tensor::from_f32(payload.data, payload.shape).expect("valid input tensor payload")
}

fn main() {
    let mut input = String::new();
    io::stdin()
        .read_to_string(&mut input)
        .expect("read JSON cases from stdin");

    let batch: InputBatch = serde_json::from_str(&input).expect("parse input batch JSON");
    let backend = CpuBackend::new();

    let mut results = Vec::with_capacity(batch.cases.len());
    for case in batch.cases {
        let out = match case {
            OpCase::Add { a, b } => backend.add(&to_tensor(a), &to_tensor(b)),
            OpCase::Matmul { a, b } => backend.matmul(&to_tensor(a), &to_tensor(b)),
            OpCase::Softmax { x } => backend.softmax(&to_tensor(x)),
            OpCase::RmsNorm { x, weight, eps } => {
                backend.rms_norm(&to_tensor(x), &to_tensor(weight), eps)
            }
            OpCase::Silu { x } => backend.silu(&to_tensor(x)),
            OpCase::SiluMul { gate, up } => backend.silu_mul(&to_tensor(gate), &to_tensor(up)),
            OpCase::Rope {
                x,
                positions,
                rope_theta,
            } => backend.rope(&to_tensor(x), &positions, rope_theta),
            OpCase::Attention { q, k, v, causal } => {
                backend.attention(&to_tensor(q), &to_tensor(k), &to_tensor(v), causal)
            }
        }
        .expect("FERRUM CpuBackend op should succeed on valid differential case");

        results.push(TensorResult {
            shape: out.dims().to_vec(),
            data: out.to_vec_f32().expect("contiguous F32 output"),
        });
    }

    let rendered = serde_json::to_string(&OutputBatch { results }).expect("serialize results");
    println!("{rendered}");
}
