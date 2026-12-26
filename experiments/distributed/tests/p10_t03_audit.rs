//! P10-T03 tests verifying honest hardware-gate classification (`BLOCKED` vs `READY`)
//! and exact first-principles KV transfer & TP=2 AllReduce communication formulas.

use ferrum_core::DType;
use ferrum_distributed::{
    ANALYTICAL_DISCLAIMER, CapabilityStatus, DetectedGpu, HostProbeFacts, build_analytical_tables,
    estimate_kv_transfer, estimate_tp2_all_reduce, evaluate_p10_t03_gates, run_live_hardware_audit,
};
use ferrum_kv::KvCacheGeometry;

#[test]
fn single_gpu_windows_host_marks_all_p10_t03_experiments_blocked() {
    let facts = HostProbeFacts {
        os: "windows".to_string(),
        arch: "x86_64".to_string(),
        gpus: vec![DetectedGpu {
            index: 0,
            name: "NVIDIA GeForce RTX 5070 Laptop GPU".to_string(),
            memory_total: "8151 MiB".to_string(),
            compute_cap: "12.0".to_string(),
            driver_version: "616.56".to_string(),
        }],
        nccl_available: false,
        nccl_probe_detail: "Windows host".to_string(),
        nixl_available: false,
        nixl_probe_detail: "Windows host".to_string(),
        rdma_adapter_count: 0,
        rdma_probe_detail: "0 adapters".to_string(),
        nvlink_or_p2p_available: false,
    };

    let gates = evaluate_p10_t03_gates(&facts);
    assert_eq!(gates.len(), 3);
    for gate in &gates {
        assert_eq!(
            gate.status,
            CapabilityStatus::Blocked,
            "single-GPU Windows host MUST mark {} as Blocked, got {:?}",
            gate.capability,
            gate.status
        );
    }
}

#[test]
fn dual_gpu_linux_host_with_nccl_and_nixl_unlocks_all_gates() {
    let gpu = |idx| DetectedGpu {
        index: idx,
        name: "NVIDIA H100 80GB HBM3".to_string(),
        memory_total: "81559 MiB".to_string(),
        compute_cap: "9.0".to_string(),
        driver_version: "570.00".to_string(),
    };
    let facts = HostProbeFacts {
        os: "linux".to_string(),
        arch: "x86_64".to_string(),
        gpus: vec![gpu(0), gpu(1)],
        nccl_available: true,
        nccl_probe_detail: "found libnccl.so.2".to_string(),
        nixl_available: true,
        nixl_probe_detail: "found libnixl.so".to_string(),
        rdma_adapter_count: 1,
        rdma_probe_detail: "1 HCA".to_string(),
        nvlink_or_p2p_available: true,
    };

    let gates = evaluate_p10_t03_gates(&facts);
    assert_eq!(gates.len(), 3);
    for gate in &gates {
        assert_eq!(
            gate.status,
            CapabilityStatus::Ready,
            "dual-GPU Linux host with NCCL+NIXL should unlock {}",
            gate.capability
        );
    }
}

#[test]
fn analytical_communication_formulas_are_exact() {
    let qwen_05b = KvCacheGeometry::new(24, 2, 64, DType::Bf16, 16).expect("qwen");
    // 1024 tokens * 12 KiB/tok = 12,582,912 bytes. At 1.0 GB/s + 0.25 ms RTT -> 12.833 ms.
    let est = estimate_kv_transfer("Qwen2.5-0.5B", &qwen_05b, 1024, "10G", 1.0, 0.25);
    assert_eq!(est.kv_bytes, 12 * 1024 * 1024);
    assert!((est.analytical_transfer_ms - 12.833).abs() < 0.002);

    // TP=2 on Qwen2.5-0.5B (L=24, H=896, BF16): 48 collectives/token, 1,792 bytes each.
    let tp_nvlink = estimate_tp2_all_reduce("Qwen2.5-0.5B", 24, 896, "NVLink", 15.0);
    assert_eq!(tp_nvlink.all_reduces_per_token, 48);
    assert_eq!(tp_nvlink.bytes_per_all_reduce_b1, 1792);
    assert!((tp_nvlink.analytical_tax_per_token_ms - 0.72).abs() < 1e-6);

    let tp_pcie = estimate_tp2_all_reduce("Qwen2.5-0.5B", 24, 896, "PCIe", 150.0);
    assert!((tp_pcie.analytical_tax_per_token_ms - 7.2).abs() < 1e-6);

    let (kv_tbl, tp_tbl) = build_analytical_tables();
    assert_eq!(kv_tbl.len(), 8);
    assert_eq!(tp_tbl.len(), 3);
}

#[test]
fn live_hardware_audit_runs_honestly_on_current_host() {
    let report = run_live_hardware_audit();
    assert_eq!(report.analytical_disclaimer, ANALYTICAL_DISCLAIMER);
    assert_eq!(report.gates.len(), 3);
    if report.host.gpus.len() < 2 {
        for g in &report.gates {
            assert_eq!(g.status, CapabilityStatus::Blocked);
        }
    }
}
