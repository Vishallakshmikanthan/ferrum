//! Offline CLI integration tests for `ferrum model`, `ferrum run`, `ferrum serve`, and `ferrum bench`.

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use ferrum_core::DType;
use ferrum_model::fixture::{tiny_test_qwen2_config, write_synthetic_qwen2_checkpoint};

fn ferrum_bin() -> &'static str {
    env!("CARGO_BIN_EXE_ferrum")
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "ferrum_cli_p04_{tag}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos()
    ));
    fs::create_dir_all(&dir).expect("mkdir");
    dir
}

#[test]
fn offline_model_inspect_and_run_json_work_end_to_end() {
    let dir = temp_dir("inspect_run");
    let cfg = tiny_test_qwen2_config();
    write_synthetic_qwen2_checkpoint(&dir, &cfg, DType::Bf16, 2026).expect("fixture");

    // 1. `ferrum model inspect <dir> --json`
    let inspect = Command::new(ferrum_bin())
        .args(["model", "inspect", dir.to_str().expect("utf8"), "--json"])
        .output()
        .expect("run model inspect");
    assert!(
        inspect.status.success(),
        "inspect stderr: {}",
        String::from_utf8_lossy(&inspect.stderr)
    );
    let inspect_json: serde_json::Value =
        serde_json::from_slice(&inspect.stdout).expect("valid inspect JSON");
    assert_eq!(inspect_json["model_type"], "qwen2");
    assert_eq!(inspect_json["tensor_count"], 26);
    assert_eq!(inspect_json["native_dtype"], "bf16");
    assert_eq!(inspect_json["license_file_present"], true);

    // 2. `ferrum run --model <dir> --backend cpu --prompt "hello" --max-tokens 4 --json`
    let run = Command::new(ferrum_bin())
        .args([
            "run",
            "--model",
            dir.to_str().expect("utf8"),
            "--backend",
            "cpu",
            "--prompt",
            "hello world",
            "--max-tokens",
            "4",
            "--temperature",
            "0.0",
            "--json",
        ])
        .output()
        .expect("run ferrum run");
    assert!(
        run.status.success(),
        "run stderr: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    let run_json: serde_json::Value = serde_json::from_slice(&run.stdout).expect("valid run JSON");
    assert_eq!(run_json["backend"], "cpu-f32");
    assert!(
        run_json["generated_tokens"]
            .as_array()
            .is_some_and(|a| !a.is_empty() && a.len() <= 4)
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn rejects_unpinned_fetch_and_remote_serve_without_auth_and_rate_limit() {
    // 1. `ferrum model fetch` rejects floating `main` revision unless `--allow-unpinned`.
    let fetch = Command::new(ferrum_bin())
        .args([
            "model",
            "fetch",
            "Qwen/Qwen2.5-0.5B-Instruct",
            "--revision",
            "main",
        ])
        .output()
        .expect("run fetch");
    assert!(!fetch.status.success());
    let stderr = String::from_utf8_lossy(&fetch.stderr);
    assert!(
        stderr.contains("pinned commit SHA"),
        "expected actionable pinned-SHA message, got: {stderr}"
    );

    // 2. `ferrum serve --host 0.0.0.0` fails closed when --api-key / --rate-limit-rpm are absent.
    let dir = temp_dir("serve_guard");
    let cfg = tiny_test_qwen2_config();
    write_synthetic_qwen2_checkpoint(&dir, &cfg, DType::F32, 1).expect("fixture");

    let serve = Command::new(ferrum_bin())
        .args([
            "serve",
            "--model",
            dir.to_str().expect("utf8"),
            "--backend",
            "cpu",
            "--host",
            "0.0.0.0",
        ])
        .output()
        .expect("run serve");
    assert!(!serve.status.success());
    let serve_err = String::from_utf8_lossy(&serve.stderr);
    assert!(
        serve_err.contains("non-loopback"),
        "expected fail-closed non-loopback error, got: {serve_err}"
    );

    // 3. In CPU-only builds, explicit `--backend cuda` fails loudly instead of falling back.
    if !cfg!(feature = "cuda") {
        let cuda_run = Command::new(ferrum_bin())
            .args([
                "run",
                "--model",
                dir.to_str().expect("utf8"),
                "--backend",
                "cuda",
                "--prompt",
                "hello",
                "--max-tokens",
                "2",
            ])
            .output()
            .expect("run cuda in cpu build");
        assert!(!cuda_run.status.success());
        let cuda_err = String::from_utf8_lossy(&cuda_run.stderr);
        assert!(
            cuda_err.contains("CUDA"),
            "expected actionable CUDA blocked error, got: {cuda_err}"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}
