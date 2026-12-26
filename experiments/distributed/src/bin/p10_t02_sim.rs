//! P10-T02 Labeled Multi-Worker Disaggregated Routing & Fault-Recovery Simulator CLI.
//!
//! Runs `RoundRobin`, `LeastLoaded`, and `CacheAware` across a fixed 64-request (+4 duplicate
//! idempotent retry) multi-tenant shared-prefix trace under both `10 Gbps` (TCP-scale) and
//! `200 Gbps` (modeled high-speed interconnect) link assumptions, with injected prefill and
//! decode worker crashes.
//!
//! HONESTY LABEL: Every output field is explicitly labeled as synthetic single-host
//! discrete-event simulation — NEVER real multi-GPU or RDMA hardware measurements.

use std::path::PathBuf;

use ferrum_distributed::{
    HealthConfig, InjectedFault, PolicySimulationSummary, RetryPolicy, RoutingPolicy,
    SIMULATION_DISCLAIMER, SimulationConfig, SimulationModelParams,
    build_default_multi_tenant_trace, run_disaggregated_simulation,
};
use serde::Serialize;

#[derive(Debug, Serialize)]
struct SimulationSuiteReport {
    experiment: &'static str,
    simulation_disclaimer: &'static str,
    cluster_topology: &'static str,
    trace_unique_requests: usize,
    trace_duplicate_idempotent_retries: usize,
    trace_seed: u64,
    injected_faults: Vec<InjectedFault>,
    calibration_source: String,
    scenarios: Vec<PolicySimulationSummary>,
}

fn main() {
    let mut output_path: Option<PathBuf> = None;
    let args: Vec<String> = std::env::args().collect();
    for i in 1..args.len() {
        if args[i] == "--output" && i + 1 < args.len() {
            output_path = Some(PathBuf::from(&args[i + 1]));
        }
    }

    let seed = 2026u64;
    let trace = build_default_multi_tenant_trace(64, seed);
    let faults = vec![
        InjectedFault {
            worker_id: "decode-0".to_string(),
            start_ms: 300,
            end_ms: 900,
        },
        InjectedFault {
            worker_id: "prefill-0".to_string(),
            start_ms: 1000,
            end_ms: 1500,
        },
    ];

    let health_config = HealthConfig {
        failure_threshold: 2,
        cooldown_ms: 150,
        heartbeat_timeout_ms: 10_000,
        max_kv_utilization: 0.90,
        ewma_alpha: 0.25,
    };
    let retry_policy = RetryPolicy {
        max_attempts: 3,
        base_backoff_ms: 5,
        max_backoff_ms: 50,
    };

    let policies = [
        RoutingPolicy::RoundRobin,
        RoutingPolicy::LeastLoaded,
        RoutingPolicy::default_cache_aware(),
    ];
    let links_gbps = [10.0_f64, 200.0_f64];
    let mut scenarios = Vec::new();

    for &link in &links_gbps {
        let model = SimulationModelParams::qwen25_05b_p07_calibrated(link);
        for &policy in &policies {
            let cfg = SimulationConfig {
                num_prefill_workers: 3,
                num_decode_workers: 3,
                routing_policy: policy,
                health_config,
                retry_policy,
                model: model.clone(),
                slo_max_ttft_ms: 35.0,
                slo_max_tpot_ms: 15.0,
                faults: faults.clone(),
            };
            scenarios.push(run_disaggregated_simulation(&cfg, &trace));
        }
    }

    let cal = SimulationModelParams::qwen25_05b_p07_calibrated(10.0).calibration_source;
    let report = SimulationSuiteReport {
        experiment: "P10-T02 Labeled Multi-Worker Disaggregated Routing & Fault-Recovery Simulation",
        simulation_disclaimer: SIMULATION_DISCLAIMER,
        cluster_topology: "3 Prefill + 3 Decode workers (simulated, N+1 failover headroom)",
        trace_unique_requests: 64,
        trace_duplicate_idempotent_retries: 4,
        trace_seed: seed,
        injected_faults: faults,
        calibration_source: cal,
        scenarios,
    };

    let json = serde_json::to_string_pretty(&report).expect("serialize simulation report");
    if let Some(path) = output_path {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).expect("create output dir");
        }
        std::fs::write(&path, &json).expect("write simulation report");
        eprintln!(
            "Wrote P10-T02 labeled simulation report to {}",
            path.display()
        );
    }
    println!("{json}");
}
