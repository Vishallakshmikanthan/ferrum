//! Implementation of `ferrum doctor` hardware and toolchain probing.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use ferrum_core::{
    BuildInfo, CudaProbeStatus, CudaToolkitVersion, EnvironmentManifest, FerrumError, HostInfo,
    MANIFEST_SCHEMA_VERSION, Result, ToolCheck, ToolStatus, bytes_to_gib,
    detect_driver_toolkit_warnings,
};
use sysinfo::{CpuRefreshKind, MemoryRefreshKind, RefreshKind, System};

/// Runs all host, toolchain, and CUDA Driver API checks and assembles an [`EnvironmentManifest`].
pub fn collect_manifest() -> EnvironmentManifest {
    let generated_at_unix_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    let build_profile = BuildInfo {
        target_os: std::env::consts::OS.to_string(),
        target_arch: std::env::consts::ARCH.to_string(),
        target_family: std::env::consts::FAMILY.to_string(),
        cuda_feature_enabled: ferrum_cuda::is_cuda_feature_enabled(),
        debug_assertions: cfg!(debug_assertions),
    };

    let host = probe_host();
    let (tools, toolkit_version) = probe_tools();
    let cuda = ferrum_cuda::probe_cuda();

    let driver_version = match &cuda.status {
        CudaProbeStatus::Available { driver_version, .. } => Some(driver_version),
        CudaProbeStatus::Blocked { .. } => None,
    };

    let warnings = detect_driver_toolkit_warnings(driver_version, toolkit_version.as_ref());

    EnvironmentManifest {
        schema_version: MANIFEST_SCHEMA_VERSION,
        ferrum_version: env!("CARGO_PKG_VERSION").to_string(),
        generated_at_unix_secs,
        build_profile,
        host,
        tools,
        cuda,
        warnings,
    }
}

/// Writes an [`EnvironmentManifest`] as formatted JSON with a trailing newline.
pub fn write_manifest_file(path: &Path, manifest: &EnvironmentManifest) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|err| FerrumError::io_with_path(parent.display().to_string(), err))?;
    }

    let mut json = serde_json::to_string_pretty(manifest).map_err(|err| FerrumError::Internal {
        message: format!("failed to serialize environment manifest: {err}"),
    })?;
    json.push('\n');

    fs::write(path, json)
        .map_err(|err| FerrumError::io_with_path(path.display().to_string(), err))?;
    Ok(())
}

/// Renders a concise, readable summary table for terminal inspection.
pub fn format_human_report(manifest: &EnvironmentManifest) -> String {
    let mut out = String::new();
    out.push_str("=== FERRUM Doctor Report ===\n");
    out.push_str(&format!(
        "FERRUM v{} (schema v{}, build: {}/{}, cuda_feature={})\n",
        manifest.ferrum_version,
        manifest.schema_version,
        manifest.build_profile.target_os,
        manifest.build_profile.target_arch,
        manifest.build_profile.cuda_feature_enabled
    ));

    out.push_str("\n[Host]\n");
    out.push_str(&format!(
        "  OS        : {} {} (kernel {}, {})\n",
        manifest.host.os_name,
        manifest.host.os_version,
        manifest.host.kernel_version,
        manifest.host.arch
    ));
    out.push_str(&format!(
        "  CPU       : {} (physical: {}, logical: {})\n",
        manifest.host.cpu_brand,
        manifest
            .host
            .physical_cores
            .map(|c| c.to_string())
            .unwrap_or_else(|| "unknown".to_string()),
        manifest.host.logical_cores
    ));
    out.push_str(&format!(
        "  Host RAM  : {:.2} GiB total ({} bytes)\n",
        manifest.host.total_memory_gib, manifest.host.total_memory_bytes
    ));

    out.push_str("\n[Toolchains]\n");
    for tool in &manifest.tools {
        let status = match tool.status {
            ToolStatus::Available => "OK     ",
            ToolStatus::Missing => "MISSING",
            ToolStatus::Failed => "FAILED ",
        };
        let detail = tool
            .version
            .as_deref()
            .or(tool.notes.as_deref())
            .unwrap_or("not detected");
        out.push_str(&format!("  {:<18} [{}] {}\n", tool.name, status, detail));
    }

    out.push_str("\n[CUDA Driver API]\n");
    match &manifest.cuda.status {
        CudaProbeStatus::Available {
            driver_version,
            device_count,
            devices,
        } => {
            out.push_str(&format!(
                "  Status    : AVAILABLE (Driver API {}, {} device(s))\n",
                driver_version, device_count
            ));
            for dev in devices {
                out.push_str(&format!(
                    "  GPU {}     : {} | CC {}.{} ({}) | VRAM {:.2} GiB ({:.2} MiB) | {} SMs | warp {} | L2 {} MiB | {}\n",
                    dev.ordinal,
                    dev.name,
                    dev.compute_capability_major,
                    dev.compute_capability_minor,
                    dev.sm_arch,
                    dev.total_memory_gib,
                    dev.total_memory_mib,
                    dev.multiprocessor_count,
                    dev.warp_size,
                    dev.l2_cache_size_bytes / (1024 * 1024),
                    dev.driver_model
                ));
            }
        }
        CudaProbeStatus::Blocked {
            reason,
            remediation,
        } => {
            out.push_str("  Status    : BLOCKED\n");
            out.push_str(&format!("  Reason    : {reason}\n"));
            out.push_str(&format!("  Action    : {remediation}\n"));
        }
    }

    if !manifest.warnings.is_empty() {
        out.push_str("\n[Warnings]\n");
        for warning in &manifest.warnings {
            out.push_str(&format!("  ! {warning}\n"));
        }
    }

    out
}

fn probe_host() -> HostInfo {
    let sys_result = System::new_with_specifics(
        RefreshKind::nothing()
            .with_cpu(CpuRefreshKind::nothing().with_usage())
            .with_memory(MemoryRefreshKind::everything()),
    );

    let (cpu_brand, logical_cores, total_memory_bytes, available_memory_bytes) = match sys_result {
        Ok(mut sys) => {
            sys.refresh_cpu_list(CpuRefreshKind::nothing());
            let brand = sys
                .cpus()
                .first()
                .map(|cpu| cpu.brand().trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "unknown".to_string());
            (
                brand,
                sys.cpus().len(),
                sys.total_memory(),
                sys.available_memory(),
            )
        }
        Err(_) => (
            "unknown".to_string(),
            std::thread::available_parallelism()
                .map(usize::from)
                .unwrap_or(1),
            0,
            0,
        ),
    };

    HostInfo {
        os_name: System::name().unwrap_or_else(|_| std::env::consts::OS.to_string()),
        os_version: System::os_version().unwrap_or_else(|_| "unknown".to_string()),
        kernel_version: System::kernel_version().unwrap_or_else(|_| "unknown".to_string()),
        arch: System::cpu_arch(),
        cpu_brand,
        physical_cores: System::physical_core_count().ok(),
        logical_cores,
        total_memory_bytes,
        total_memory_gib: bytes_to_gib(total_memory_bytes),
        available_memory_bytes,
    }
}

fn probe_tools() -> (Vec<ToolCheck>, Option<CudaToolkitVersion>) {
    let (nvcc_check, toolkit_version) = probe_nvcc();

    let tools = vec![
        run_tool_check("rustc", "rustc", &["-Vv"], None),
        run_tool_check("cargo", "cargo", &["-V"], None),
        run_tool_check("rustfmt", "rustfmt", &["--version"], None),
        run_tool_check("clippy", "cargo", &["clippy", "--version"], None),
        nvcc_check,
        run_tool_check(
            "nvidia-smi",
            "nvidia-smi",
            &[
                "--query-gpu=name,driver_version,memory.total,compute_cap",
                "--format=csv,noheader",
            ],
            None,
        ),
        run_tool_check("cmake", "cmake", &["--version"], None),
        probe_host_cpp_compiler(),
        probe_compute_sanitizer(),
        probe_ncu(),
        probe_nsys(),
    ];

    (tools, toolkit_version)
}

fn probe_nvcc() -> (ToolCheck, Option<CudaToolkitVersion>) {
    match Command::new("nvcc").arg("--version").output() {
        Ok(output) if output.status.success() => {
            let stdout = String::from_utf8_lossy(&output.stdout);
            let parsed = parse_nvcc_release(&stdout);
            let version_line = stdout
                .lines()
                .find(|line| line.contains("release"))
                .map(|line| line.trim().to_string())
                .or_else(|| parse_first_non_empty_line(&stdout));
            (
                ToolCheck {
                    name: "nvcc".to_string(),
                    status: ToolStatus::Available,
                    path: Some("nvcc".to_string()),
                    version: version_line,
                    notes: parsed.map(|v| format!("parsed CUDA Toolkit {v}")),
                },
                parsed,
            )
        }
        Ok(output) => (
            ToolCheck {
                name: "nvcc".to_string(),
                status: ToolStatus::Failed,
                path: Some("nvcc".to_string()),
                version: None,
                notes: Some(format!("exited with status {}", output.status)),
            },
            None,
        ),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => (
            ToolCheck {
                name: "nvcc".to_string(),
                status: ToolStatus::Missing,
                path: None,
                version: None,
                notes: Some("not found on PATH".to_string()),
            },
            None,
        ),
        Err(err) => (
            ToolCheck {
                name: "nvcc".to_string(),
                status: ToolStatus::Failed,
                path: None,
                version: None,
                notes: Some(err.to_string()),
            },
            None,
        ),
    }
}

fn probe_host_cpp_compiler() -> ToolCheck {
    if cfg!(target_os = "windows") {
        let direct = run_tool_check("msvc-cl", "cl.exe", &[], Some("stderr_first"));
        if direct.status == ToolStatus::Available {
            return direct;
        }
        if let Some(cl_path) = find_windows_msvc_cl() {
            let mut check = run_tool_check_path("msvc-cl", &cl_path, &[], Some("stderr_first"));
            check.notes = Some("found via vswhere (outside default PATH)".to_string());
            return check;
        }
        ToolCheck {
            name: "msvc-cl".to_string(),
            status: ToolStatus::Missing,
            path: None,
            version: None,
            notes: Some("cl.exe not found on PATH or via Visual Studio Installer".to_string()),
        }
    } else {
        let cc = run_tool_check("c++-compiler", "c++", &["--version"], None);
        if cc.status == ToolStatus::Available {
            return cc;
        }
        run_tool_check("c++-compiler", "g++", &["--version"], None)
    }
}

fn probe_compute_sanitizer() -> ToolCheck {
    let direct = run_tool_check(
        "compute-sanitizer",
        "compute-sanitizer",
        &["--version"],
        Some("last_line"),
    );
    if direct.status == ToolStatus::Available {
        return direct;
    }

    if cfg!(target_os = "windows")
        && let Some(exe_path) = find_windows_compute_sanitizer()
    {
        let mut check = run_tool_check_path(
            "compute-sanitizer",
            &exe_path,
            &["--version"],
            Some("last_line"),
        );
        check.notes = Some("resolved native .exe behind compute-sanitizer.bat".to_string());
        return check;
    }

    direct
}

fn probe_ncu() -> ToolCheck {
    let direct = run_tool_check("ncu", "ncu", &["--version"], Some("last_line"));
    if direct.status == ToolStatus::Available {
        return direct;
    }

    if cfg!(target_os = "windows")
        && let Some(exe_path) = find_windows_ncu()
    {
        let mut check = run_tool_check_path("ncu", &exe_path, &["--version"], Some("last_line"));
        check.notes = Some("resolved native .exe behind ncu.bat".to_string());
        return check;
    }

    direct
}

fn probe_nsys() -> ToolCheck {
    let direct = run_tool_check("nsys", "nsys", &["--version"], Some("last_line"));
    if direct.status == ToolStatus::Available {
        return direct;
    }

    if cfg!(target_os = "windows")
        && let Some(nsys_path) = find_windows_nsys()
    {
        let mut check = run_tool_check_path("nsys", &nsys_path, &["--version"], Some("last_line"));
        check.notes = Some("found outside default PATH".to_string());
        return check;
    }

    direct
}

fn find_windows_compute_sanitizer() -> Option<PathBuf> {
    if let Ok(cuda_path) = std::env::var("CUDA_PATH") {
        let candidate = PathBuf::from(cuda_path).join(r"compute-sanitizer\compute-sanitizer.exe");
        if candidate.is_file() {
            return Some(candidate);
        }
    }

    let cuda_root = Path::new(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA");
    let mut candidates: Vec<PathBuf> = fs::read_dir(cuda_root)
        .ok()?
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .map(|dir| dir.join(r"compute-sanitizer\compute-sanitizer.exe"))
        .filter(|exe| exe.is_file())
        .collect();
    candidates.sort();
    candidates.pop()
}

fn find_windows_ncu() -> Option<PathBuf> {
    let nvidia_dir = Path::new(r"C:\Program Files\NVIDIA Corporation");
    let mut candidates: Vec<PathBuf> = fs::read_dir(nvidia_dir)
        .ok()?
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|path| {
            path.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("Nsight Compute"))
        })
        .map(|dir| dir.join(r"target\windows-desktop-win7-x64\ncu.exe"))
        .filter(|exe| exe.is_file())
        .collect();
    candidates.sort();
    candidates.pop()
}

fn find_windows_msvc_cl() -> Option<PathBuf> {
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
    let cl_path = latest.join(r"bin\Hostx64\x64\cl.exe");
    cl_path.is_file().then_some(cl_path)
}

fn find_windows_nsys() -> Option<PathBuf> {
    let nvidia_dir = Path::new(r"C:\Program Files\NVIDIA Corporation");
    let mut candidates: Vec<PathBuf> = fs::read_dir(nvidia_dir)
        .ok()?
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|path| {
            path.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("Nsight Systems"))
        })
        .map(|dir| dir.join(r"target-windows-x64\nsys.exe"))
        .filter(|exe| exe.is_file())
        .collect();
    candidates.sort();
    candidates.pop()
}

fn run_tool_check(name: &str, program: &str, args: &[&str], line_mode: Option<&str>) -> ToolCheck {
    run_tool_check_path(name, Path::new(program), args, line_mode)
}

fn run_tool_check_path(
    name: &str,
    program: &Path,
    args: &[&str],
    line_mode: Option<&str>,
) -> ToolCheck {
    match Command::new(program).args(args).output() {
        Ok(output) => {
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            let combined = match line_mode {
                Some("stderr_first") if !stderr.trim().is_empty() => stderr.as_ref(),
                _ if !stdout.trim().is_empty() => stdout.as_ref(),
                _ => stderr.as_ref(),
            };
            let version = match line_mode {
                Some("last_line") => parse_last_non_empty_line(combined),
                _ => parse_first_non_empty_line(combined),
            };

            if output.status.success() || (name == "msvc-cl" && version.is_some()) {
                ToolCheck {
                    name: name.to_string(),
                    status: ToolStatus::Available,
                    path: Some(program.display().to_string()),
                    version,
                    notes: None,
                }
            } else {
                ToolCheck {
                    name: name.to_string(),
                    status: ToolStatus::Failed,
                    path: Some(program.display().to_string()),
                    version,
                    notes: Some(format!("exited with status {}", output.status)),
                }
            }
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => ToolCheck {
            name: name.to_string(),
            status: ToolStatus::Missing,
            path: None,
            version: None,
            notes: Some("not found on PATH".to_string()),
        },
        Err(err) => ToolCheck {
            name: name.to_string(),
            status: ToolStatus::Failed,
            path: Some(program.display().to_string()),
            version: None,
            notes: Some(err.to_string()),
        },
    }
}

/// Parses `nvcc --version` output (for example, `release 13.5, V13.5.79`).
pub fn parse_nvcc_release(output: &str) -> Option<CudaToolkitVersion> {
    for line in output.lines() {
        if let Some((_, after_v)) = line.split_once(", V") {
            let token = after_v.split_whitespace().next()?;
            let mut parts = token.split('.');
            let major = parts.next()?.parse::<i32>().ok()?;
            let minor = parts.next()?.parse::<i32>().ok()?;
            let patch = parts.next().and_then(|p| p.parse::<i32>().ok());
            return Some(CudaToolkitVersion {
                major,
                minor,
                patch,
            });
        }
        if let Some((_, after_release)) = line.split_once("release ") {
            let token = after_release.split([',', ' ', '\r', '\n']).next()?.trim();
            let mut parts = token.split('.');
            let major = parts.next()?.parse::<i32>().ok()?;
            let minor = parts.next()?.parse::<i32>().ok()?;
            return Some(CudaToolkitVersion {
                major,
                minor,
                patch: None,
            });
        }
    }
    None
}

fn parse_first_non_empty_line(text: &str) -> Option<String> {
    text.lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .map(ToOwned::to_owned)
}

fn parse_last_non_empty_line(text: &str) -> Option<String> {
    text.lines()
        .rev()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .map(ToOwned::to_owned)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_nvcc_version_with_patch() {
        let sample = "\
nvcc: NVIDIA (R) Cuda compiler driver
Copyright (c) 2005-2026 NVIDIA Corporation
Built on Sun_Nov_26_02:20:24_Pacific_Standard_Time_2026
Cuda compilation tools, release 13.5, V13.5.79
Build cuda_13.5.r13.5/compiler.39514324_0";
        let parsed = parse_nvcc_release(sample).expect("should parse nvcc 13.5.79");
        assert_eq!(
            parsed,
            CudaToolkitVersion {
                major: 13,
                minor: 5,
                patch: Some(79),
            }
        );
    }

    #[test]
    fn parses_nvcc_version_without_patch() {
        let sample = "Cuda compilation tools, release 12.8";
        let parsed = parse_nvcc_release(sample).expect("should parse nvcc 12.8");
        assert_eq!(
            parsed,
            CudaToolkitVersion {
                major: 12,
                minor: 8,
                patch: None,
            }
        );
    }

    #[test]
    fn returns_none_for_unrelated_nvcc_text() {
        assert_eq!(parse_nvcc_release("not a compiler banner"), None);
    }
}
