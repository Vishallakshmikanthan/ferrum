//! Hardware-aware Roofline modeling, arithmetic intensity, and achieved memory
//! bandwidth calculations (Phase P07-T01).
//!
//! Contains **zero `unsafe` code** so CPU unit tests verify every formula and
//! boundary case deterministically.

use serde::{Deserialize, Serialize};

/// Queried GPU hardware specification used as explicit Roofline assumptions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GpuHardwareSpec {
    /// Queried CUDA device name.
    pub device_name: String,
    /// Compute capability `(major, minor)`.
    pub compute_capability: (i32, i32),
    /// Streaming Multiprocessor count (`MULTIPROCESSOR_COUNT`).
    pub sm_count: u32,
    /// L2 cache capacity in bytes (`L2_CACHE_SIZE`).
    pub l2_cache_bytes: u64,
    /// Nominal GPU boost/core clock in kHz (`CLOCK_RATE`).
    pub clock_rate_khz: u64,
    /// Memory clock reported by CUDA Driver API in kHz (`MEMORY_CLOCK_RATE`).
    pub memory_clock_rate_khz: u64,
    /// Global DRAM bus width in bits (`GLOBAL_MEMORY_BUS_WIDTH`).
    pub memory_bus_width_bits: u32,
    /// Theoretical peak DRAM bandwidth in GB/s assuming DDR transfer rate
    /// (`2 * memory_clock_hz * (bus_width_bits / 8) / 1e9`).
    pub theoretical_dram_bw_gbps: f64,
    /// Empirical sustained VRAM copy bandwidth measured above L2 cache (`> 2x L2`), if probed.
    pub empirical_dram_bw_gbps: Option<f64>,
}

impl GpuHardwareSpec {
    /// Computes theoretical peak DRAM bandwidth in GB/s from queried Driver API clocks
    /// using the standard `2x` double-data-rate transfer multiplier.
    pub fn compute_theoretical_bw_gbps(
        memory_clock_rate_khz: u64,
        memory_bus_width_bits: u32,
    ) -> f64 {
        let clock_hz = (memory_clock_rate_khz as f64) * 1_000.0;
        let bus_bytes = (memory_bus_width_bits as f64) / 8.0;
        (2.0 * clock_hz * bus_bytes) / 1e9
    }

    /// Returns the empirical DRAM ceiling when available, falling back to theoretical peak.
    pub fn effective_dram_bw_gbps(&self) -> f64 {
        self.empirical_dram_bw_gbps
            .unwrap_or(self.theoretical_dram_bw_gbps)
    }
}

/// Dominant physical execution bottleneck classified on the Roofline model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BottleneckRegime {
    /// Host dispatch / WDDM submission latency dominates (`wall_ms` far exceeds `device_ms`).
    LaunchOverheadBound,
    /// Arithmetic intensity sits below the Roofline ridge point; DRAM/L2 traffic dominates.
    MemoryBound,
    /// Arithmetic intensity meets or exceeds the Roofline ridge point; SM/Tensor math dominates.
    ComputeBound,
}

/// Measured Roofline observation for a single kernel, stage, or forward pass.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RooflineSample {
    /// Human-readable workload/operator label.
    pub label: String,
    /// Declared total floating-point operations (e.g., `2 * M * N * K` for GEMM).
    pub flops: f64,
    /// Declared minimum global memory traffic in bytes (reads + writes).
    pub bytes_moved: f64,
    /// Arithmetic intensity (`flops / bytes_moved`) in FLOP/byte.
    pub arithmetic_intensity: f64,
    /// Synchronized GPU kernel duration in milliseconds (CUDA events).
    pub device_ms: f64,
    /// End-to-end host wall-clock duration in milliseconds (includes launch & sync).
    pub wall_ms: f64,
    /// Host launch / WDDM synchronization gap (`max(0, wall_ms - device_ms)`).
    pub host_overhead_ms: f64,
    /// Achieved global memory bandwidth (`bytes_moved / (device_s * 1e9)`).
    pub achieved_bw_gbps: f64,
    /// Achieved throughput (`flops / (device_s * 1e12)`).
    pub achieved_tflops: f64,
    /// Fraction of theoretical peak DRAM bandwidth (`%`).
    pub pct_of_theoretical_bw: f64,
    /// Fraction of empirical sustained DRAM bandwidth (`%`), if measured.
    pub pct_of_empirical_bw: Option<f64>,
    /// Roofline ridge point (`assumed_peak_tflops * 1000 / effective_bw_gbps`) used for regime label.
    pub assumed_ridge_ai: f64,
    /// Dominant bottleneck classification.
    pub regime: BottleneckRegime,
}

impl RooflineSample {
    /// Builds a [`RooflineSample`] from explicit FLOP/byte counts, measured CUDA-event
    /// and wall-clock durations, queried GPU hardware spec, and an explicit peak-compute
    /// assumption (`assumed_peak_tflops`, e.g., BF16 Tensor Core or FP32 SIMT ceiling).
    #[allow(clippy::too_many_arguments)]
    pub fn compute(
        label: impl Into<String>,
        flops: f64,
        bytes_moved: f64,
        device_ms: f64,
        wall_ms: f64,
        spec: &GpuHardwareSpec,
        assumed_peak_tflops: f64,
    ) -> Self {
        let device_s = (device_ms / 1_000.0).max(1e-12);
        let arithmetic_intensity = if bytes_moved > 0.0 {
            flops / bytes_moved
        } else {
            0.0
        };
        let achieved_bw_gbps = (bytes_moved / device_s) / 1e9;
        let achieved_tflops = (flops / device_s) / 1e12;
        let pct_of_theoretical_bw = if spec.theoretical_dram_bw_gbps > 0.0 {
            (achieved_bw_gbps / spec.theoretical_dram_bw_gbps) * 100.0
        } else {
            0.0
        };
        let pct_of_empirical_bw = spec
            .empirical_dram_bw_gbps
            .filter(|&bw| bw > 0.0)
            .map(|bw| (achieved_bw_gbps / bw) * 100.0);

        let effective_bw = spec.effective_dram_bw_gbps().max(1e-9);
        let assumed_ridge_ai = (assumed_peak_tflops * 1_000.0) / effective_bw;
        let host_overhead_ms = (wall_ms - device_ms).max(0.0);

        let regime = if wall_ms > 0.0 && host_overhead_ms > device_ms {
            BottleneckRegime::LaunchOverheadBound
        } else if arithmetic_intensity >= assumed_ridge_ai && assumed_ridge_ai > 0.0 {
            BottleneckRegime::ComputeBound
        } else {
            BottleneckRegime::MemoryBound
        };

        Self {
            label: label.into(),
            flops,
            bytes_moved,
            arithmetic_intensity,
            device_ms,
            wall_ms,
            host_overhead_ms,
            achieved_bw_gbps,
            achieved_tflops,
            pct_of_theoretical_bw,
            pct_of_empirical_bw,
            assumed_ridge_ai,
            regime,
        }
    }
}

/// Exact FLOPs and minimum memory traffic for a 2-D linear projection `Y[M, N] = X[M, K] @ W[N, K]^T`.
pub fn linear_flops_and_bytes(m: usize, k: usize, n: usize, elem_bytes: usize) -> (f64, f64) {
    let mf = m as f64;
    let kf = k as f64;
    let nf = n as f64;
    let bf = elem_bytes as f64;
    let flops = 2.0 * mf * nf * kf;
    let bytes = (mf * kf + nf * kf + mf * nf) * bf;
    (flops, bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn theoretical_bw_matches_rtx_5070_laptop_gddr7_bus() {
        let bw = GpuHardwareSpec::compute_theoretical_bw_gbps(12_001_000, 128);
        assert!((bw - 384.032).abs() < 1e-3, "got {bw}");
    }

    #[test]
    fn roofline_classifies_decode_prefill_and_launch_overhead_regimes() {
        let spec = GpuHardwareSpec {
            device_name: "Test GPU".to_string(),
            compute_capability: (12, 0),
            sm_count: 36,
            l2_cache_bytes: 33_554_432,
            clock_rate_khz: 1_425_000,
            memory_clock_rate_khz: 12_001_000,
            memory_bus_width_bits: 128,
            theoretical_dram_bw_gbps: 384.032,
            empirical_dram_bw_gbps: Some(320.0),
        };

        // Decode B=1 MLP gate_proj [1, 896] @ [4864, 896]^T in BF16 -> AI ~ 1.0 FLOP/B -> MemoryBound.
        let (f1, b1) = linear_flops_and_bytes(1, 896, 4864, 2);
        let s_dec = RooflineSample::compute("mlp_b1", f1, b1, 0.030, 0.035, &spec, 40.0);
        assert!((s_dec.arithmetic_intensity - 0.9986).abs() < 0.01);
        assert_eq!(s_dec.regime, BottleneckRegime::MemoryBound);

        // Prefill T=256 -> AI ~ 183 FLOP/B > ridge (40000/320 = 125) -> ComputeBound.
        let (f2, b2) = linear_flops_and_bytes(256, 896, 4864, 2);
        let s_pre = RooflineSample::compute("mlp_t256", f2, b2, 0.060, 0.070, &spec, 40.0);
        assert_eq!(s_pre.regime, BottleneckRegime::ComputeBound);

        // Tiny kernel with 0.002 ms GPU time vs 0.025 ms wall time -> LaunchOverheadBound.
        let s_tiny = RooflineSample::compute("tiny_bias", 896.0, 3584.0, 0.002, 0.025, &spec, 10.0);
        assert_eq!(s_tiny.regime, BottleneckRegime::LaunchOverheadBound);
    }
}
