//! Build script for `ferrum-cuda`.
//!
//! Does ZERO work in CPU builds (`default = []`). When built with `--features cuda`,
//! dynamically discovers the target GPU architecture (via `FERRUM_CUDA_ARCH` or
//! `nvidia-smi`, never hardcoded), locates `nvcc` (and MSVC `cl.exe` on Windows),
//! and compiles `kernels/cuda/*.cu` into native SASS `.cubin` binaries embedded
//! into the crate.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const KERNEL_SOURCES: &[(&str, &str)] = &[
    ("ELEMENTWISE_CUBIN", "elementwise.cu"),
    ("REDUCTIONS_CUBIN", "reductions.cu"),
    ("ROPE_CUBIN", "rope.cu"),
    ("TRANSFORMER_CUBIN", "transformer.cu"),
    ("PAGED_ATTENTION_CUBIN", "paged_attention.cu"),
];

fn main() {
    println!("cargo:rustc-check-cfg=cfg(ferrum_cuda_kernels)");
    println!("cargo:rerun-if-env-changed=FERRUM_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-changed=build.rs");

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let kernel_dir = manifest_dir
        .join("..")
        .join("..")
        .join("kernels")
        .join("cuda");
    for (_, file) in KERNEL_SOURCES {
        println!("cargo:rerun-if-changed={}", kernel_dir.join(file).display());
    }

    // In default CPU builds, do not invoke nvcc or require a CUDA Toolkit.
    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let Some(nvcc) = find_nvcc() else {
        println!(
            "cargo:warning=ferrum-cuda built with --features cuda, but `nvcc` was not found; GPU probe remains available while custom CUDA kernels are disabled."
        );
        return;
    };

    let Some(sm_arch) = detect_target_sm_arch() else {
        println!(
            "cargo:warning=ferrum-cuda could not determine GPU compute capability via FERRUM_CUDA_ARCH or nvidia-smi; custom CUDA kernels are disabled."
        );
        return;
    };

    let ccbin = if cfg!(target_os = "windows") {
        find_windows_msvc_bin_dir()
    } else {
        None
    };

    let mut manifest_rs = String::new();
    manifest_rs.push_str(&format!(
        "pub const COMPILED_CUDA_ARCH: &str = {:?};\n",
        sm_arch
    ));

    for &(const_name, filename) in KERNEL_SOURCES {
        let src = kernel_dir.join(filename);
        let cubin_name = filename.replace(".cu", ".cubin");
        let dst = out_dir.join(&cubin_name);

        let mut cmd = Command::new(&nvcc);
        if let Some(ref ccbin_dir) = ccbin {
            cmd.arg("-ccbin").arg(ccbin_dir);
        }
        cmd.arg(format!("-arch={sm_arch}"))
            .arg("-cubin")
            .arg("-O3")
            .arg(&src)
            .arg("-o")
            .arg(&dst);

        let output = cmd.output().unwrap_or_else(|err| {
            panic!("failed to spawn nvcc ({}): {err}", nvcc.display());
        });

        if !output.status.success() {
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            panic!(
                "nvcc failed compiling {} for {sm_arch} (exit {}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
                src.display(),
                output.status
            );
        }

        manifest_rs.push_str(&format!(
            "pub const {const_name}: &[u8] = include_bytes!(concat!(env!(\"OUT_DIR\"), \"/{cubin_name}\"));\n"
        ));
    }

    fs::write(out_dir.join("kernels_manifest.rs"), manifest_rs).expect("write kernels_manifest.rs");
    println!("cargo:rustc-cfg=ferrum_cuda_kernels");
}

fn find_nvcc() -> Option<PathBuf> {
    if let Ok(output) = Command::new("nvcc").arg("--version").output()
        && output.status.success()
    {
        return Some(PathBuf::from("nvcc"));
    }

    if let Ok(cuda_path) = env::var("CUDA_PATH") {
        let exe = if cfg!(target_os = "windows") {
            "nvcc.exe"
        } else {
            "nvcc"
        };
        let candidate = PathBuf::from(cuda_path).join("bin").join(exe);
        if candidate.is_file() {
            return Some(candidate);
        }
    }

    None
}

fn detect_target_sm_arch() -> Option<String> {
    if let Ok(explicit) = env::var("FERRUM_CUDA_ARCH") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }

    let output = Command::new("nvidia-smi")
        .args(["--query-gpu=compute_cap", "--format=csv,noheader"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let first_line = stdout
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())?;
    let (major, minor) = first_line.split_once('.')?;
    let major_num: u32 = major.trim().parse().ok()?;
    let minor_num: u32 = minor.trim().parse().ok()?;
    Some(format!("sm_{major_num}{minor_num}"))
}

fn find_windows_msvc_bin_dir() -> Option<PathBuf> {
    if let Ok(output) = Command::new("cl.exe").output()
        && (!output.stderr.is_empty() || output.status.success())
    {
        return None; // Already on PATH.
    }

    let vswhere =
        Path::new(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe");
    if !vswhere.is_file() {
        return None;
    }

    let output = Command::new(vswhere)
        .args(["-latest", "-products", "*", "-property", "installationPath"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }

    let install_root = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if install_root.is_empty() {
        return None;
    }

    let msvc_dir = PathBuf::from(install_root).join(r"VC\Tools\MSVC");
    let mut versions: Vec<PathBuf> = fs::read_dir(msvc_dir)
        .ok()?
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|path| path.is_dir())
        .collect();
    versions.sort();
    let latest = versions.pop()?;
    let bin_dir = latest.join(r"bin\Hostx64\x64");
    bin_dir.join("cl.exe").is_file().then_some(bin_dir)
}
