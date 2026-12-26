//! Shape-, dtype-, and device-keyed GEMM autotuning cache (`AutotuneCache`).
//!
//! Benchmarks custom tiled shared-memory GEMM, `cuBLAS GemmEx`, and `cuBLASLt`
//! heuristic candidates using synchronized CUDA events, verifies numerical parity
//! against `cuBLAS`, selects the fastest valid backend, and persists choices as JSON.
//!
//! Contains **zero `unsafe` code**; cache types and JSON serialization compile and
//! unit-test identically on CPU-only builds.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use ferrum_core::{DType, FerrumError, Result};
use serde::{Deserialize, Serialize};

#[cfg(feature = "cuda")]
use crate::context::CudaStream;
#[cfg(feature = "cuda")]
use crate::cublas::CuBlasHandle;
#[cfg(feature = "cuda")]
use crate::cublaslt::{CuBlasLtHandle, CublasLtAlgo};
#[cfg(feature = "cuda")]
use crate::kernels::CudaKernels;
#[cfg(feature = "cuda")]
use crate::memory::GpuFloatBuffer;
#[cfg(feature = "cuda")]
use crate::roofline::linear_flops_and_bytes;
#[cfg(feature = "cuda")]
use crate::timing::GpuTimer;

/// Cache lookup key uniquely identifying GPU hardware, precision, matrix shape, and epilogue.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AutotuneKey {
    /// Queried GPU device name (e.g., `"NVIDIA GeForce RTX 5070 Laptop GPU"`).
    pub device_name: String,
    /// Compute capability `(major, minor)`.
    pub compute_capability: (i32, i32),
    /// Matrix storage dtype (`F32`, `F16`, or `Bf16`).
    pub dtype: DType,
    /// Row count `M` (`total_tokens`).
    pub m: usize,
    /// Inner contraction dimension `K` (`in_features`).
    pub k: usize,
    /// Output feature dimension `N` (`out_features`).
    pub n: usize,
    /// Whether bias epilogue fusion (`+ bias[N]`) is requested.
    pub has_bias: bool,
}

impl AutotuneKey {
    /// Canonical stable string representation used as JSON map key.
    pub fn canonical_id(&self) -> String {
        format!(
            "{}|sm_{}{}|{}|{}x{}x{}|bias={}",
            self.device_name,
            self.compute_capability.0,
            self.compute_capability.1,
            self.dtype.name(),
            self.m,
            self.k,
            self.n,
            self.has_bias
        )
    }
}

/// Selected GEMM execution backend stored in [`AutotuneEntry`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "backend", rename_all = "snake_case")]
pub enum GemmBackendChoice {
    /// Standard `cuBLAS GemmEx` (`CUBLAS_GEMM_DEFAULT`) + optional `add_bias_inplace`.
    CuBlasDefault,
    /// Specific `cuBLASLt` heuristic algorithm (`cublasLtMatmulAlgo_t` raw payload).
    CuBlasLt {
        /// Zero-based rank returned by `cublasLtMatmulAlgoGetHeuristic`.
        heuristic_rank: usize,
        /// Serializable `uint64_t data[8]` algorithm descriptor.
        algo_data: [u64; 8],
        /// Workspace bytes required by this algorithm.
        workspace_bytes: usize,
    },
    /// FERRUM's custom 64x64x16 shared-memory + 4x4 register-blocked SIMT GEMM kernel.
    CustomTiledGemm,
}

/// Measured performance and parity record for one benchmarked candidate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AutotuneCandidateMetric {
    /// Human-readable backend name (e.g., `"cublas_gemm_ex"`, `"cublaslt_rank0"`, `"custom_tiled_64x64x16"`).
    pub label: String,
    /// Candidate backend choice.
    pub choice: GemmBackendChoice,
    /// Median CUDA-event GPU execution time in milliseconds.
    pub p50_ms: f64,
    /// Achieved compute throughput in TFLOPS.
    pub achieved_tflops: f64,
    /// Achieved effective memory bandwidth in GB/s.
    pub achieved_bw_gbps: f64,
    /// Max absolute output difference vs `cuBLAS GemmEx` reference (`0.0` for reference itself).
    pub max_abs_diff_vs_cublas: f32,
}

/// Cached autotuning decision for a single [`AutotuneKey`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AutotuneEntry {
    /// Lookup key for this tuned shape.
    pub key: AutotuneKey,
    /// Fastest numerically valid backend choice.
    pub winner: GemmBackendChoice,
    /// Winner median latency in milliseconds.
    pub winner_p50_ms: f64,
    /// Full measured leaderboard across every tested candidate (preserves negative results).
    pub candidates: Vec<AutotuneCandidateMetric>,
}

/// Persistent in-memory and JSON-serializable GEMM autotuning cache.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AutotuneCache {
    /// Schema version for forward compatibility.
    pub schema_version: u32,
    /// Cached tuning entries keyed by [`AutotuneKey::canonical_id`].
    pub entries: BTreeMap<String, AutotuneEntry>,
}

impl AutotuneCache {
    /// Creates an empty versioned autotuning cache.
    pub fn new() -> Self {
        Self {
            schema_version: 1,
            entries: BTreeMap::new(),
        }
    }

    /// Looks up a previously cached entry for `key`.
    pub fn get(&self, key: &AutotuneKey) -> Option<&AutotuneEntry> {
        self.entries.get(&key.canonical_id())
    }

    /// Inserts or replaces an entry in the cache.
    pub fn insert(&mut self, entry: AutotuneEntry) {
        self.entries.insert(entry.key.canonical_id(), entry);
    }

    /// Number of tuned shapes stored in this cache.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no entries are cached.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Persists the cache cleanly as pretty JSON.
    pub fn save_to_file(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| FerrumError::Io {
                path: Some(parent.display().to_string()),
                source: e,
            })?;
        }
        let json = serde_json::to_string_pretty(self).map_err(|e| FerrumError::Internal {
            message: format!("serialize AutotuneCache failed: {e}"),
        })?;
        fs::write(path, json).map_err(|e| FerrumError::Io {
            path: Some(path.display().to_string()),
            source: e,
        })
    }

    /// Loads an existing JSON autotuning cache from disk.
    pub fn load_from_file(path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(path).map_err(|e| FerrumError::Io {
            path: Some(path.display().to_string()),
            source: e,
        })?;
        serde_json::from_str(&raw).map_err(|e| {
            FerrumError::invalid_input(format!(
                "failed to parse AutotuneCache JSON {}: {e}",
                path.display()
            ))
        })
    }

    /// Benchmarks `cuBLAS GemmEx`, custom tiled shared-memory GEMM, and up to
    /// `max_lt_candidates` `cuBLASLt` heuristics on the live GPU, verifies parity
    /// against `cuBLAS`, caches the fastest valid choice, and returns it.
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    pub fn benchmark_and_select(
        &mut self,
        cublas: &CuBlasHandle,
        cublaslt: &CuBlasLtHandle,
        kernels: &CudaKernels,
        x: &GpuFloatBuffer,
        w: &GpuFloatBuffer,
        bias: Option<&GpuFloatBuffer>,
        y: &mut GpuFloatBuffer,
        m: usize,
        k: usize,
        n: usize,
        max_lt_candidates: usize,
        warmup_iters: usize,
        measured_iters: usize,
        stream: &CudaStream,
    ) -> Result<AutotuneEntry> {
        let ctx = stream.context();
        let dtype = x.dtype();
        let key = AutotuneKey {
            device_name: ctx.device_name().to_string(),
            compute_capability: ctx.compute_capability(),
            dtype,
            m,
            k,
            n,
            has_bias: bias.is_some(),
        };
        if let Some(existing) = self.get(&key) {
            return Ok(existing.clone());
        }

        let timer = GpuTimer::new(ctx)?;
        let iters = measured_iters.max(1);
        let (flops, bytes_moved) = linear_flops_and_bytes(m, k, n, dtype.size_bytes());
        let parity_tol: f32 = match dtype {
            DType::F32 => 5e-3,
            DType::F16 => 5e-2,
            DType::Bf16 => 0.25,
            _ => 1e-2,
        };

        let mut candidates: Vec<AutotuneCandidateMetric> = Vec::new();

        // 1. Reference candidate: cuBLAS GemmEx (+ add_bias_inplace if bias present).
        let run_cublas = |out: &mut GpuFloatBuffer, s: &CudaStream| -> Result<()> {
            cublas.linear_nt(x, w, out, m, k, n, s)?;
            if let Some(b) = bias {
                kernels.add_bias_inplace(out, b, m, n, s)?;
            }
            Ok(())
        };
        for _ in 0..warmup_iters {
            run_cublas(y, stream)?;
        }
        stream.synchronize()?;
        let ref_out = y.copy_to_host_f32(stream)?;

        let cublas_p50 = measure_p50_ms(&timer, stream, iters, |s| run_cublas(y, s))?;
        candidates.push(make_candidate_metric(
            "cublas_gemm_ex",
            GemmBackendChoice::CuBlasDefault,
            cublas_p50,
            flops,
            bytes_moved,
            0.0,
        ));

        // 2. Custom 64x64x16 shared-memory + 4x4 register-blocked tiled GEMM.
        for _ in 0..warmup_iters {
            kernels.tiled_gemm_nt(x, w, bias, y, m, k, n, stream)?;
        }
        stream.synchronize()?;
        let tiled_out = y.copy_to_host_f32(stream)?;
        let tiled_diff = max_abs_diff(&ref_out, &tiled_out);
        let tiled_p50 = measure_p50_ms(&timer, stream, iters, |s| {
            kernels.tiled_gemm_nt(x, w, bias, y, m, k, n, s)
        })?;
        candidates.push(make_candidate_metric(
            "custom_tiled_64x64x16",
            GemmBackendChoice::CustomTiledGemm,
            tiled_p50,
            flops,
            bytes_moved,
            tiled_diff,
        ));

        // 3. Top-K cuBLASLt heuristic algorithms (with CUBLASLT_EPILOGUE_BIAS when bias is Some).
        if let Ok(heuristics) =
            cublaslt.find_heuristic_algos(dtype, m, k, n, bias.is_some(), max_lt_candidates)
        {
            for (rank, cand) in heuristics.iter().enumerate() {
                let run_lt = |out: &mut GpuFloatBuffer, s: &CudaStream| -> Result<()> {
                    cublaslt.linear_nt_with_algo(x, w, bias, out, m, k, n, Some(&cand.algo), s)
                };
                if run_lt(y, stream).is_err() {
                    continue;
                }
                for _ in 1..warmup_iters {
                    let _ = run_lt(y, stream);
                }
                if stream.synchronize().is_err() {
                    continue;
                }
                let lt_out = y.copy_to_host_f32(stream)?;
                let diff = max_abs_diff(&ref_out, &lt_out);
                if let Ok(lt_p50) = measure_p50_ms(&timer, stream, iters, |s| run_lt(y, s)) {
                    candidates.push(make_candidate_metric(
                        format!("cublaslt_rank{rank}"),
                        GemmBackendChoice::CuBlasLt {
                            heuristic_rank: rank,
                            algo_data: cand.algo.data,
                            workspace_bytes: cand.workspace_bytes,
                        },
                        lt_p50,
                        flops,
                        bytes_moved,
                        diff,
                    ));
                }
            }
        }

        // Pick fastest candidate that satisfies numerical parity tolerance.
        let best = candidates
            .iter()
            .filter(|c| c.max_abs_diff_vs_cublas <= parity_tol)
            .min_by(|a, b| a.p50_ms.total_cmp(&b.p50_ms))
            .unwrap_or(&candidates[0]);

        let entry = AutotuneEntry {
            key,
            winner: best.choice,
            winner_p50_ms: best.p50_ms,
            candidates,
        };
        self.insert(entry.clone());
        Ok(entry)
    }

    /// Helper converting a [`GemmBackendChoice::CuBlasLt`] payload back to [`CublasLtAlgo`].
    #[cfg(feature = "cuda")]
    pub fn algo_from_choice(choice: GemmBackendChoice) -> Option<CublasLtAlgo> {
        match choice {
            GemmBackendChoice::CuBlasLt { algo_data, .. } => Some(CublasLtAlgo { data: algo_data }),
            _ => None,
        }
    }
}

#[cfg(feature = "cuda")]
fn measure_p50_ms<F>(
    timer: &GpuTimer,
    stream: &CudaStream,
    iters: usize,
    mut work: F,
) -> Result<f64>
where
    F: FnMut(&CudaStream) -> Result<()>,
{
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let rep = timer.measure(stream, |s| work(s))?;
        samples.push(rep.device_elapsed_ms as f64);
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    Ok(samples[samples.len() / 2])
}

#[cfg(feature = "cuda")]
fn make_candidate_metric(
    label: impl Into<String>,
    choice: GemmBackendChoice,
    p50_ms: f64,
    flops: f64,
    bytes_moved: f64,
    max_abs_diff_vs_cublas: f32,
) -> AutotuneCandidateMetric {
    let secs = (p50_ms / 1_000.0).max(1e-12);
    AutotuneCandidateMetric {
        label: label.into(),
        choice,
        p50_ms,
        achieved_tflops: (flops / secs) / 1e12,
        achieved_bw_gbps: (bytes_moved / secs) / 1e9,
        max_abs_diff_vs_cublas,
    }
}

#[cfg(feature = "cuda")]
fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn autotune_cache_keys_and_json_roundtrip() {
        let mut cache = AutotuneCache::new();
        let key = AutotuneKey {
            device_name: "RTX 5070 Laptop".to_string(),
            compute_capability: (12, 0),
            dtype: DType::Bf16,
            m: 8,
            k: 896,
            n: 4864,
            has_bias: false,
        };
        assert_eq!(
            key.canonical_id(),
            "RTX 5070 Laptop|sm_120|bf16|8x896x4864|bias=false"
        );
        let entry = AutotuneEntry {
            key: key.clone(),
            winner: GemmBackendChoice::CuBlasLt {
                heuristic_rank: 0,
                algo_data: [1, 2, 3, 4, 5, 6, 7, 8],
                workspace_bytes: 0,
            },
            winner_p50_ms: 0.031,
            candidates: Vec::new(),
        };
        cache.insert(entry.clone());
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.get(&key), Some(&entry));

        let tmp = std::env::temp_dir().join("ferrum_p07_autotune_test.json");
        cache.save_to_file(&tmp).expect("save autotune cache");
        let loaded = AutotuneCache::load_from_file(&tmp).expect("load autotune cache");
        let _ = fs::remove_file(&tmp);
        assert_eq!(loaded, cache);
    }
}
