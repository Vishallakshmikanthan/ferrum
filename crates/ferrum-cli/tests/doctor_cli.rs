use std::fs;
use std::process::Command;

use ferrum_core::{CudaProbeStatus, EnvironmentManifest, MANIFEST_SCHEMA_VERSION};

fn ferrum_bin() -> &'static str {
    env!("CARGO_BIN_EXE_ferrum")
}

#[test]
fn doctor_json_emits_valid_manifest() {
    let output = Command::new(ferrum_bin())
        .args(["doctor", "--json"])
        .output()
        .expect("ferrum doctor --json should execute");

    assert!(
        output.status.success(),
        "expected success, stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let stdout = String::from_utf8(output.stdout).expect("valid UTF-8 stdout");
    let manifest: EnvironmentManifest =
        serde_json::from_str(&stdout).expect("stdout must parse as EnvironmentManifest JSON");

    assert_eq!(manifest.schema_version, MANIFEST_SCHEMA_VERSION);
    assert!(manifest.host.logical_cores > 0);
    assert!(manifest.host.total_memory_bytes > 0);
    assert!(manifest.tools.iter().any(|t| t.name == "rustc"));
    assert!(manifest.tools.iter().any(|t| t.name == "cargo"));

    if cfg!(feature = "cuda") {
        assert!(manifest.cuda.feature_enabled);
    } else {
        assert!(!manifest.cuda.feature_enabled);
        assert!(matches!(
            manifest.cuda.status,
            CudaProbeStatus::Blocked { .. }
        ));
    }
}

#[test]
fn doctor_writes_manifest_file() {
    let temp_path = std::env::temp_dir().join(format!(
        "ferrum-p00-manifest-test-{}.json",
        std::process::id()
    ));
    let _ = fs::remove_file(&temp_path);

    let output = Command::new(ferrum_bin())
        .args([
            "doctor",
            "--write-manifest",
            temp_path.to_str().expect("valid temp path"),
        ])
        .output()
        .expect("ferrum doctor --write-manifest should execute");

    assert!(
        output.status.success(),
        "expected success, stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let content = fs::read_to_string(&temp_path).expect("manifest file should exist");
    let manifest: EnvironmentManifest =
        serde_json::from_str(&content).expect("written file must be valid manifest JSON");
    assert_eq!(manifest.schema_version, MANIFEST_SCHEMA_VERSION);

    let _ = fs::remove_file(&temp_path);
}

#[cfg(not(feature = "cuda"))]
#[test]
fn doctor_require_gpu_fails_in_cpu_build() {
    let output = Command::new(ferrum_bin())
        .args(["doctor", "--require-gpu"])
        .output()
        .expect("ferrum doctor --require-gpu should execute");

    assert!(
        !output.status.success(),
        "expected non-zero exit when --require-gpu is set on CPU-only build"
    );
}
