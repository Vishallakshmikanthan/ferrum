//! P10-T03 Automated Multi-GPU, NIXL, and NCCL Readiness Audit CLI.
//!
//! Probes local GPU count, OS support, NCCL, NIXL, and RDMA adapters and writes a
//! machine-readable JSON audit report marking unsupported experiments `BLOCKED`.

use std::path::PathBuf;

use ferrum_distributed::run_live_hardware_audit;

fn main() {
    let mut output_path: Option<PathBuf> = None;
    let args: Vec<String> = std::env::args().collect();
    for i in 1..args.len() {
        if args[i] == "--output" && i + 1 < args.len() {
            output_path = Some(PathBuf::from(&args[i + 1]));
        }
    }

    let report = run_live_hardware_audit();
    let json = serde_json::to_string_pretty(&report).expect("serialize hardware audit report");
    if let Some(path) = output_path {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).expect("create output dir");
        }
        std::fs::write(&path, &json).expect("write hardware audit json");
        eprintln!("Wrote P10-T03 hardware audit report to {}", path.display());
    }
    println!("{json}");
}
