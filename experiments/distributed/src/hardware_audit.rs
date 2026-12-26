//! Automated P10-T03 hardware & transport readiness audit for real two-GPU deployment,
//! NVIDIA NIXL integration, and NCCL Tensor Parallelism, plus first-principles analytical
//! communication equations (never presented as measured multi-GPU benchmarks).

use std::path::Path;
use std::process::Command;

use ferrum_core::DType;
use ferrum_kv::KvCacheGeometry;
use serde::{Deserialize, Serialize};

/// Mandatory honesty disclaimer attached to all analytical communication estimates.
pub const ANALYTICAL_DISCLAIMER: &str = "ANALYTICAL FIRST-PRINCIPLES EQUATIONS ONLY — NOT MEASURED MULTI-GPU, NCCL, NIXL, OR RDMA HARDWARE BENCHMARKS";

/// Readiness gate outcome for a single P10-T03 hardware-dependent experiment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CapabilityStatus {
    /// Hardware, OS, and native libraries satisfy prerequisites.
    Ready,
    /// Prerequisites missing on this host; experiment MUST stay blocked, never faked.
    Blocked,
}

/// One detected NVIDIA GPU from `nvidia-smi`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DetectedGpu {
    /// Zero-based GPU index.
    pub index: usize,
    /// Product name (e.g., `NVIDIA GeForce RTX 5070 Laptop GPU`).
    pub name: String,
    /// Reported total VRAM string from `nvidia-smi`.
    pub memory_total: String,
    /// Compute capability (e.g., `12.0`).
    pub compute_cap: String,
    /// Driver version string (e.g., `616.56`).
    pub driver_version: String,
}

/// Raw host facts collected by live probes (separated from gate logic for deterministic testing).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostProbeFacts {
    /// Operating system (`"windows"`, `"linux"`, etc.).
    pub os: String,
    /// CPU architecture (`"x86_64"`, `"aarch64"`, etc.).
    pub arch: String,
    /// Detected NVIDIA GPUs via `nvidia-smi`.
    pub gpus: Vec<DetectedGpu>,
    /// Whether native NCCL library or `torch.distributed.is_nccl_available()` is true.
    pub nccl_available: bool,
    /// Diagnostic note from NCCL probe.
    pub nccl_probe_detail: String,
    /// Whether NVIDIA NIXL shared library (`libnixl.so` / `nixl.dll`) was detected.
    pub nixl_available: bool,
    /// Diagnostic note from NIXL probe.
    pub nixl_probe_detail: String,
    /// Number of RDMA-capable network adapters (InfiniBand / RoCE v2 HCAs) detected.
    pub rdma_adapter_count: usize,
    /// Diagnostic note from RDMA adapter probe.
    pub rdma_probe_detail: String,
    /// Whether multi-GPU NVLink/P2P interconnect is available (`gpus.len() >= 2` + P2P).
    pub nvlink_or_p2p_available: bool,
}

/// Evaluated status and actionable reason for one P10-T03 capability.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapabilityGate {
    /// Capability identifier (`two_gpu_deployment`, `nixl_integration`, `nccl_tensor_parallel`).
    pub capability: String,
    /// `Ready` or `Blocked`.
    pub status: CapabilityStatus,
    /// Exact engineering reason explaining readiness or missing prerequisites.
    pub reason: String,
}

/// Analytical first-principles KV transfer latency estimate (NOT a hardware measurement).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnalyticalKvTransferEstimate {
    /// Model architecture name.
    pub model_name: String,
    /// Sequence prompt length in tokens.
    pub prompt_tokens: usize,
    /// Exact KV bytes across all layers (`2 * L * H_kv * D * P * b`).
    pub kv_bytes: usize,
    /// Interconnect label (analytical assumption).
    pub link_label: String,
    /// Assumed effective unidirectional bandwidth in GB/s.
    pub assumed_effective_gb_per_sec: f64,
    /// Assumed fixed RTT / handshake latency in ms.
    pub assumed_rtt_ms: f64,
    /// Analytical transfer duration `rtt + kv_bytes / (bw * 1e9)` in ms.
    pub analytical_transfer_ms: f64,
}

/// Analytical first-principles `TP = 2` AllReduce communication overhead estimate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnalyticalTpAllReduceEstimate {
    /// Model architecture name.
    pub model_name: String,
    /// Number of decoder layers (`L`).
    pub num_layers: usize,
    /// Hidden dimension (`H`).
    pub hidden_size: usize,
    /// Total `AllReduce` collectives per single-token decode step (`2 * L`).
    pub all_reduces_per_token: usize,
    /// Bytes per activation vector (`B * H * 2` for BF16, `B = 1`).
    pub bytes_per_all_reduce_b1: usize,
    /// Interconnect label (analytical assumption).
    pub interconnect_label: String,
    /// Assumed per-collective synchronization latency in microseconds.
    pub assumed_latency_per_collective_us: f64,
    /// Total analytical AllReduce tax per decode step in milliseconds.
    pub analytical_tax_per_token_ms: f64,
}

/// Complete machine-readable P10-T03 hardware audit and analytical reference report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareAuditReport {
    /// Report title.
    pub experiment: &'static str,
    /// Explicit honesty banner for analytical equations.
    pub analytical_disclaimer: &'static str,
    /// Live probed facts from this host.
    pub host: HostProbeFacts,
    /// Evaluated gates for two-GPU deployment, NIXL, and NCCL TP.
    pub gates: Vec<CapabilityGate>,
    /// Analytical KV transfer bounds (first-principles math, not hardware measurements).
    pub analytical_kv_transfer_estimates: Vec<AnalyticalKvTransferEstimate>,
    /// Analytical `TP = 2` AllReduce overhead estimates (first-principles math).
    pub analytical_tp2_estimates: Vec<AnalyticalTpAllReduceEstimate>,
}

/// Evaluates the three P10-T03 hardware readiness gates purely from `facts`.
pub fn evaluate_p10_t03_gates(facts: &HostProbeFacts) -> Vec<CapabilityGate> {
    let gpu_count = facts.gpus.len();

    let two_gpu = if gpu_count >= 2 {
        CapabilityGate {
            capability: "two_gpu_deployment".to_string(),
            status: CapabilityStatus::Ready,
            reason: format!(
                "Detected {gpu_count} NVIDIA GPUs; real two-GPU P/D deployment eligible"
            ),
        }
    } else {
        CapabilityGate {
            capability: "two_gpu_deployment".to_string(),
            status: CapabilityStatus::Blocked,
            reason: format!(
                "Detected {gpu_count} NVIDIA GPU(s) on {}; real disaggregated multi-GPU deployment requires >= 2 physical GPUs. Do not fake multi-GPU scaling on 1 GPU.",
                facts.os
            ),
        }
    };

    let nixl = if facts.os == "linux"
        && gpu_count >= 2
        && facts.nixl_available
        && (facts.rdma_adapter_count > 0 || facts.nvlink_or_p2p_available)
    {
        CapabilityGate {
            capability: "nixl_integration".to_string(),
            status: CapabilityStatus::Ready,
            reason: "Linux + >=2 GPUs + NIXL library + RDMA/NVLink transport detected".to_string(),
        }
    } else {
        let mut missing = Vec::new();
        if facts.os != "linux" {
            missing.push(format!("OS is `{}` (NVIDIA NIXL requires Linux)", facts.os));
        }
        if gpu_count < 2 {
            missing.push(format!("only {gpu_count} GPU detected (need >= 2)"));
        }
        if !facts.nixl_available {
            missing.push(format!("NIXL unavailable ({})", facts.nixl_probe_detail));
        }
        if facts.rdma_adapter_count == 0 && !facts.nvlink_or_p2p_available {
            missing.push(format!(
                "no RDMA HCA or multi-GPU NVLink/P2P ({})",
                facts.rdma_probe_detail
            ));
        }
        CapabilityGate {
            capability: "nixl_integration".to_string(),
            status: CapabilityStatus::Blocked,
            reason: format!("BLOCKED: {}", missing.join("; ")),
        }
    };

    let nccl = if facts.os == "linux" && gpu_count >= 2 && facts.nccl_available {
        CapabilityGate {
            capability: "nccl_tensor_parallel".to_string(),
            status: CapabilityStatus::Ready,
            reason: "Linux + >=2 GPUs + NCCL collective library detected".to_string(),
        }
    } else {
        let mut missing = Vec::new();
        if facts.os != "linux" {
            missing.push(format!("OS is `{}` (NVIDIA NCCL is Linux-only)", facts.os));
        }
        if gpu_count < 2 {
            missing.push(format!(
                "only {gpu_count} GPU detected (need >= 2 for TP>=2)"
            ));
        }
        if !facts.nccl_available {
            missing.push(format!("NCCL unavailable ({})", facts.nccl_probe_detail));
        }
        CapabilityGate {
            capability: "nccl_tensor_parallel".to_string(),
            status: CapabilityStatus::Blocked,
            reason: format!("BLOCKED: {}", missing.join("; ")),
        }
    };

    vec![two_gpu, nixl, nccl]
}

/// Computes exact checked analytical KV transfer time for `geom` and `prompt_tokens`.
pub fn estimate_kv_transfer(
    model_name: &str,
    geom: &KvCacheGeometry,
    prompt_tokens: usize,
    link_label: &str,
    assumed_effective_gb_per_sec: f64,
    assumed_rtt_ms: f64,
) -> AnalyticalKvTransferEstimate {
    let kv_bytes = geom
        .bytes_for_tokens(prompt_tokens)
        .expect("valid analytical KV geometry");
    let wire_ms = (kv_bytes as f64) / (assumed_effective_gb_per_sec * 1_000_000.0);
    let total_ms = assumed_rtt_ms + wire_ms;
    AnalyticalKvTransferEstimate {
        model_name: model_name.to_string(),
        prompt_tokens,
        kv_bytes,
        link_label: link_label.to_string(),
        assumed_effective_gb_per_sec,
        assumed_rtt_ms,
        analytical_transfer_ms: (total_ms * 1000.0).round() / 1000.0,
    }
}

/// Computes exact analytical `TP = 2` AllReduce synchronization overhead per decode token (`B = 1`, BF16).
pub fn estimate_tp2_all_reduce(
    model_name: &str,
    num_layers: usize,
    hidden_size: usize,
    interconnect_label: &str,
    assumed_latency_per_collective_us: f64,
) -> AnalyticalTpAllReduceEstimate {
    let all_reduces_per_token = num_layers * 2;
    let bytes_per_all_reduce_b1 = hidden_size * 2; // BF16 = 2 bytes/elem, B = 1
    let tax_ms = (all_reduces_per_token as f64 * assumed_latency_per_collective_us) / 1_000.0;
    AnalyticalTpAllReduceEstimate {
        model_name: model_name.to_string(),
        num_layers,
        hidden_size,
        all_reduces_per_token,
        bytes_per_all_reduce_b1,
        interconnect_label: interconnect_label.to_string(),
        assumed_latency_per_collective_us,
        analytical_tax_per_token_ms: (tax_ms * 1000.0).round() / 1000.0,
    }
}

/// Builds the standard P10-T03 analytical tables comparing Qwen2.5-0.5B and Llama-3-8B / 70B.
pub fn build_analytical_tables() -> (
    Vec<AnalyticalKvTransferEstimate>,
    Vec<AnalyticalTpAllReduceEstimate>,
) {
    let qwen_05b = KvCacheGeometry::new(24, 2, 64, DType::Bf16, 16).expect("qwen geom");
    let llama_8b = KvCacheGeometry::new(32, 8, 128, DType::Bf16, 16).expect("llama8b geom");

    let links = [
        ("10 Gbps Ethernet TCP (eff ~1.0 GB/s)", 1.0, 0.25),
        ("100 Gbps RoCE v2 RDMA (eff ~11.0 GB/s)", 11.0, 0.05),
        ("400 Gbps InfiniBand NDR (eff ~45.0 GB/s)", 45.0, 0.02),
        ("NVLink 4/5 unidirectional (eff ~400.0 GB/s)", 400.0, 0.01),
    ];

    let mut kv_estimates = Vec::new();
    for &(label, bw, rtt) in &links {
        kv_estimates.push(estimate_kv_transfer(
            "Qwen2.5-0.5B-Instruct (BF16, 12 KiB/tok)",
            &qwen_05b,
            1024,
            label,
            bw,
            rtt,
        ));
        kv_estimates.push(estimate_kv_transfer(
            "Llama-3-8B (BF16, 128 KiB/tok)",
            &llama_8b,
            1024,
            label,
            bw,
            rtt,
        ));
    }

    let tp_estimates = vec![
        estimate_tp2_all_reduce(
            "Qwen2.5-0.5B-Instruct (L=24, H=896)",
            24,
            896,
            "NVLink (~15 us/collective)",
            15.0,
        ),
        estimate_tp2_all_reduce(
            "Qwen2.5-0.5B-Instruct (L=24, H=896)",
            24,
            896,
            "PCIe / host-staged (~150 us/collective)",
            150.0,
        ),
        estimate_tp2_all_reduce(
            "Llama-3-70B (L=80, H=8192)",
            80,
            8192,
            "NVLink (~18 us/collective)",
            18.0,
        ),
    ];

    (kv_estimates, tp_estimates)
}

/// Runs live local OS/GPU/NCCL/NIXL/RDMA probes and produces a complete [`HardwareAuditReport`].
pub fn run_live_hardware_audit() -> HardwareAuditReport {
    let gpus = probe_nvidia_smi_gpus();
    let (nccl_available, nccl_probe_detail) = probe_nccl();
    let (nixl_available, nixl_probe_detail) = probe_nixl();
    let (rdma_adapter_count, rdma_probe_detail) = probe_rdma_adapters();
    let nvlink_or_p2p_available = gpus.len() >= 2 && probe_nvlink_p2p();

    let host = HostProbeFacts {
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        gpus,
        nccl_available,
        nccl_probe_detail,
        nixl_available,
        nixl_probe_detail,
        rdma_adapter_count,
        rdma_probe_detail,
        nvlink_or_p2p_available,
    };

    let gates = evaluate_p10_t03_gates(&host);
    let (analytical_kv_transfer_estimates, analytical_tp2_estimates) = build_analytical_tables();

    HardwareAuditReport {
        experiment: "P10-T03 Multi-GPU, NIXL, and NCCL Readiness Audit",
        analytical_disclaimer: ANALYTICAL_DISCLAIMER,
        host,
        gates,
        analytical_kv_transfer_estimates,
        analytical_tp2_estimates,
    }
}

fn probe_nvidia_smi_gpus() -> Vec<DetectedGpu> {
    let output = Command::new("nvidia-smi")
        .args([
            "--query-gpu=index,name,memory.total,compute_cap,driver_version",
            "--format=csv,noheader",
        ])
        .output();
    let Ok(out) = output else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut gpus = Vec::new();
    for line in stdout.lines() {
        let parts: Vec<&str> = line.split(',').map(str::trim).collect();
        if parts.len() >= 5 {
            let index = parts[0].parse::<usize>().unwrap_or(gpus.len());
            gpus.push(DetectedGpu {
                index,
                name: parts[1].to_string(),
                memory_total: parts[2].to_string(),
                compute_cap: parts[3].to_string(),
                driver_version: parts[4].to_string(),
            });
        }
    }
    gpus
}

fn probe_nccl() -> (bool, String) {
    if cfg!(target_os = "windows") {
        // Also cross-check Python PyTorch if installed on Windows so the audit carries live evidence.
        if let Ok(out) = Command::new("py")
            .args([
                "-3.13",
                "-c",
                "import torch; print(f'torch={torch.__version__}, cuda_devices={torch.cuda.device_count()}, nccl={torch.distributed.is_nccl_available()}')",
            ])
            .output()
            && out.status.success()
        {
            let msg = String::from_utf8_lossy(&out.stdout).trim().to_string();
            return (false, format!("Windows host (NCCL is Linux-only); {msg}"));
        }
        return (
            false,
            "Windows host: NVIDIA NCCL does not provide native Windows builds".to_string(),
        );
    }

    let linux_paths = [
        "/usr/lib/x86_64-linux-gnu/libnccl.so.2",
        "/usr/local/cuda/lib64/libnccl.so",
        "/usr/lib64/libnccl.so.2",
    ];
    for p in linux_paths {
        if Path::new(p).exists() {
            return (true, format!("found {p}"));
        }
    }
    (
        false,
        "libnccl.so not found in standard Linux library paths".to_string(),
    )
}

fn probe_nixl() -> (bool, String) {
    if cfg!(target_os = "windows") {
        return (
            false,
            "Windows host: NVIDIA NIXL / UCX GPUDirect RDMA requires Linux".to_string(),
        );
    }
    let linux_paths = [
        "/usr/local/lib/libnixl.so",
        "/usr/lib/x86_64-linux-gnu/libnixl.so",
        "/opt/nvidia/nvda_nixl/lib/x86_64-linux-gnu/libnixl.so",
    ];
    for p in linux_paths {
        if Path::new(p).exists() {
            return (true, format!("found {p}"));
        }
    }
    (false, "libnixl.so not found".to_string())
}

fn probe_rdma_adapters() -> (usize, String) {
    if cfg!(target_os = "windows") {
        // Non-invasive check for RDMA-enabled NICs via PowerShell Get-NetAdapterRdma (if supported).
        if let Ok(out) = Command::new("powershell")
            .args([
                "-NoProfile",
                "-Command",
                "(Get-NetAdapterRdma -ErrorAction SilentlyContinue | Where-Object { $_.Enabled -eq $true } | Measure-Object).Count",
            ])
            .output()
            && out.status.success()
        {
            let raw = String::from_utf8_lossy(&out.stdout).trim().to_string();
            let count = raw.parse::<usize>().unwrap_or(0);
            return (
                count,
                format!("Windows Get-NetAdapterRdma enabled adapters = {count} (no GPUDirect RDMA on WDDM laptop)"),
            );
        }
        return (0, "No RDMA adapters detected on Windows host".to_string());
    }

    if let Ok(out) = Command::new("ibv_devinfo").arg("-l").output()
        && out.status.success()
    {
        let stdout = String::from_utf8_lossy(&out.stdout);
        let count = stdout
            .lines()
            .filter(|l| !l.trim().is_empty() && !l.contains("HCA"))
            .count();
        return (count, format!("ibv_devinfo detected {count} RDMA HCA(s)"));
    }
    (0, "ibv_devinfo unavailable or 0 RDMA HCAs".to_string())
}

fn probe_nvlink_p2p() -> bool {
    if let Ok(out) = Command::new("nvidia-smi").args(["topo", "-m"]).output()
        && out.status.success()
    {
        let text = String::from_utf8_lossy(&out.stdout);
        return text.contains("NV") || text.contains("PIX") || text.contains("PHB");
    }
    false
}
