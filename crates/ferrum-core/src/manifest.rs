//! Machine-readable environment manifest types and hardware-validation helpers.
//!
//! `ferrum doctor --json` emits an [`EnvironmentManifest`] so hardware capabilities,
//! toolchain versions, and compatibility warnings are recorded reproducibly.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::error::{FerrumError, Result};

/// Current JSON schema version for [`EnvironmentManifest`].
pub const MANIFEST_SCHEMA_VERSION: u32 = 1;

const BYTES_PER_MIB: f64 = 1024.0 * 1024.0;
const BYTES_PER_GIB: f64 = 1024.0 * 1024.0 * 1024.0;

/// Complete machine-readable snapshot of the host, toolchains, and CUDA driver probe.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EnvironmentManifest {
    /// Monotonic schema version for forward/backward compatibility checks.
    pub schema_version: u32,
    /// FERRUM package version that generated this manifest.
    pub ferrum_version: String,
    /// UTC generation timestamp in Unix seconds.
    pub generated_at_unix_secs: u64,
    /// Compile-time build configuration of the `ferrum` binary.
    pub build_profile: BuildInfo,
    /// Probed host operating system, CPU, and RAM details.
    pub host: HostInfo,
    /// Probed external compilers, toolchains, and NVIDIA developer utilities.
    pub tools: Vec<ToolCheck>,
    /// Result of querying the CUDA Driver API (or actionable blocked status).
    pub cuda: CudaProbeReport,
    /// Actionable warnings detected during cross-checking (such as driver/toolkit skew).
    pub warnings: Vec<String>,
}

/// Compile-time metadata describing how this binary was built.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BuildInfo {
    /// Target OS (for example, `"windows"` or `"linux"`).
    pub target_os: String,
    /// Target CPU architecture (for example, `"x86_64"`).
    pub target_arch: String,
    /// Target OS family (for example, `"windows"` or `"unix"`).
    pub target_family: String,
    /// Whether this binary was compiled with `--features cuda`.
    pub cuda_feature_enabled: bool,
    /// Whether `debug_assertions` were enabled (debug vs release build).
    pub debug_assertions: bool,
}

/// Host operating system, CPU, and main-memory measurements.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HostInfo {
    /// Human-readable OS name (for example, `"Windows"` or `"Ubuntu"`).
    pub os_name: String,
    /// OS version or build string.
    pub os_version: String,
    /// OS kernel version string.
    pub kernel_version: String,
    /// CPU architecture string.
    pub arch: String,
    /// CPU marketing brand string if reported by the OS.
    pub cpu_brand: String,
    /// Physical CPU core count if reported by the OS.
    pub physical_cores: Option<usize>,
    /// Logical CPU thread count visible to the OS.
    pub logical_cores: usize,
    /// Total physical host RAM in bytes.
    pub total_memory_bytes: u64,
    /// Total physical host RAM in GiB (rounded to 2 decimals).
    pub total_memory_gib: f64,
    /// Available host RAM in bytes at probe time.
    pub available_memory_bytes: u64,
}

/// Availability state of a probed external CLI tool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolStatus {
    /// Tool executed successfully and reported its version.
    Available,
    /// Tool was not found on `PATH` or known system paths.
    Missing,
    /// Tool binary was found, but running it failed with a non-zero exit or I/O error.
    Failed,
}

/// Diagnostic record for a single external command or compiler.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCheck {
    /// Canonical tool identifier (for example, `"rustc"`, `"nvcc"`, `"cl"`).
    pub name: String,
    /// Whether the tool is available, missing, or failed.
    pub status: ToolStatus,
    /// Resolved executable path when detected outside or inside `PATH`.
    pub path: Option<String>,
    /// Concise parsed version summary line.
    pub version: Option<String>,
    /// Additional context (for example, "found outside PATH" or stderr summary).
    pub notes: Option<String>,
}

/// Decoded CUDA Driver API version returned by `cuDriverGetVersion`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaDriverVersion {
    /// Raw integer returned by `cuDriverGetVersion` (for example, `13040`).
    pub raw: i32,
    /// Major CUDA version (`raw / 1000`, for example, `13`).
    pub major: i32,
    /// Minor CUDA version (`(raw % 1000) / 10`, for example, `4`).
    pub minor: i32,
}

impl CudaDriverVersion {
    /// Decodes the integer format `1000 * major + 10 * minor` defined by NVIDIA CUDA.
    pub fn from_raw(raw: i32) -> Result<Self> {
        if raw < 1000 {
            return Err(FerrumError::invalid_input(format!(
                "invalid raw CUDA driver version {raw}: expected >= 1000"
            )));
        }
        let major = raw / 1000;
        let minor = (raw % 1000) / 10;
        Ok(Self { raw, major, minor })
    }
}

impl fmt::Display for CudaDriverVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}", self.major, self.minor)
    }
}

/// Parsed CUDA Toolkit (`nvcc`) version.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaToolkitVersion {
    /// Toolkit major version (for example, `13`).
    pub major: i32,
    /// Toolkit minor version (for example, `5`).
    pub minor: i32,
    /// Optional patch version (for example, `Some(79)` for `V13.5.79`).
    pub patch: Option<i32>,
}

impl fmt::Display for CudaToolkitVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.patch {
            Some(patch) => write!(f, "{}.{}.{}", self.major, self.minor, patch),
            None => write!(f, "{}.{}", self.major, self.minor),
        }
    }
}

/// Top-level CUDA probe report embedded in [`EnvironmentManifest`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CudaProbeReport {
    /// Whether `ferrum-cuda` was compiled with the `cuda` Cargo feature.
    pub feature_enabled: bool,
    /// Live device inventory or an actionable blocked diagnostic.
    pub status: CudaProbeStatus,
}

/// Outcome of probing the CUDA Driver API.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum CudaProbeStatus {
    /// Driver loaded and at least one CUDA-capable GPU was queried successfully.
    Available {
        /// CUDA Driver API version reported by `cuDriverGetVersion`.
        driver_version: CudaDriverVersion,
        /// Number of visible CUDA devices (`cuDeviceGetCount`).
        device_count: usize,
        /// Dynamically queried properties for every visible CUDA device.
        devices: Vec<CudaDeviceInfo>,
    },
    /// CUDA probe could not run or found no usable device; never disguised as PASS.
    Blocked {
        /// Exact cause of the block.
        reason: String,
        /// Concrete step the owner can take to resolve or inspect the block.
        remediation: String,
    },
}

/// Dynamically queried CUDA device attributes from the CUDA Driver API.
///
/// Every field is populated at runtime via `cuDeviceGetName`, `cuDeviceTotalMem_v2`,
/// and `cuDeviceGetAttribute`. Nothing is hardcoded to a specific GPU model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CudaDeviceInfo {
    /// Zero-based CUDA device ordinal.
    pub ordinal: i32,
    /// Device name reported by `cuDeviceGetName`.
    pub name: String,
    /// Compute capability major version (`CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR`).
    pub compute_capability_major: i32,
    /// Compute capability minor version (`CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR`).
    pub compute_capability_minor: i32,
    /// Architecture label derived dynamically from compute capability (for example, `"sm_120"`).
    pub sm_arch: String,
    /// Usable CUDA device memory in bytes (`cuDeviceTotalMem_v2`).
    pub total_memory_bytes: u64,
    /// Usable CUDA device memory in MiB (rounded to 2 decimals).
    pub total_memory_mib: f64,
    /// Usable CUDA device memory in GiB (rounded to 2 decimals).
    pub total_memory_gib: f64,
    /// Number of Streaming Multiprocessors (SMs).
    pub multiprocessor_count: i32,
    /// Number of threads per warp (32 on current NVIDIA architectures).
    pub warp_size: i32,
    /// Maximum threads allowed in a single thread block.
    pub max_threads_per_block: i32,
    /// Maximum `[x, y, z]` dimensions of a thread block.
    pub max_block_dim: [i32; 3],
    /// Maximum `[x, y, z]` dimensions of a kernel launch grid.
    pub max_grid_dim: [i32; 3],
    /// Maximum resident threads per SM.
    pub max_threads_per_multiprocessor: i32,
    /// Default maximum static/dynamic shared memory per block in bytes.
    pub max_shared_memory_per_block_bytes: i32,
    /// Opt-in maximum shared memory per block in bytes.
    pub max_shared_memory_per_block_optin_bytes: i32,
    /// Maximum shared memory per SM in bytes.
    pub max_shared_memory_per_multiprocessor_bytes: i32,
    /// Maximum 32-bit registers per block.
    pub max_registers_per_block: i32,
    /// Maximum 32-bit registers per SM.
    pub max_registers_per_multiprocessor: i32,
    /// L2 cache size in bytes.
    pub l2_cache_size_bytes: i32,
    /// Typical GPU clock rate in kHz.
    pub clock_rate_khz: i32,
    /// Peak memory clock rate in kHz.
    pub memory_clock_rate_khz: i32,
    /// Global memory bus width in bits.
    pub global_memory_bus_width_bits: i32,
    /// Number of asynchronous copy engines.
    pub async_engine_count: i32,
    /// Whether the device shares a unified virtual address space with the host.
    pub unified_addressing: bool,
    /// Whether CUDA Managed Memory allocations are supported.
    pub managed_memory: bool,
    /// Whether CPU and GPU can coherently access managed memory concurrently.
    pub concurrent_managed_access: bool,
    /// Whether the GPU supports compute preemption.
    pub compute_preemption_supported: bool,
    /// Whether `cuLaunchCooperativeKernel` is supported.
    pub cooperative_launch: bool,
    /// Whether stream-ordered memory pools (`cuMemAllocAsync`) are supported.
    pub memory_pools_supported: bool,
    /// Whether CUDA Virtual Memory Management APIs (`cuMemAddressReserve`) are supported.
    pub virtual_memory_management_supported: bool,
    /// Driver model (`"TCC"` or `"WDDM/Standard"`).
    pub driver_model: String,
    /// PCI bus ID of the device.
    pub pci_bus_id: i32,
    /// PCI device ID of the device.
    pub pci_device_id: i32,
}

/// Converts a byte count to MiB rounded to two decimal places.
pub fn bytes_to_mib(bytes: u64) -> f64 {
    round_two_decimals(bytes as f64 / BYTES_PER_MIB)
}

/// Converts a byte count to GiB rounded to two decimal places.
pub fn bytes_to_gib(bytes: u64) -> f64 {
    round_two_decimals(bytes as f64 / BYTES_PER_GIB)
}

fn round_two_decimals(value: f64) -> f64 {
    (value * 100.0).round() / 100.0
}

/// Checks compatibility between the probed CUDA Driver API and CUDA Toolkit (`nvcc`).
///
/// Returns actionable warning strings whenever the toolkit version exceeds the driver
/// version or when one half of the CUDA stack is missing.
pub fn detect_driver_toolkit_warnings(
    driver: Option<&CudaDriverVersion>,
    toolkit: Option<&CudaToolkitVersion>,
) -> Vec<String> {
    let mut warnings = Vec::new();
    match (driver, toolkit) {
        (Some(drv), Some(tk)) => {
            if tk.major > drv.major {
                warnings.push(format!(
                    "CUDA major version mismatch: installed toolkit ({tk}) is newer than NVIDIA driver CUDA API ({drv}). Custom kernels compiled with this toolkit will not load on this driver until the driver is upgraded or an older toolkit is selected."
                ));
            } else if tk.major == drv.major && tk.minor > drv.minor {
                warnings.push(format!(
                    "CUDA minor version skew: installed toolkit ({tk}) is newer than NVIDIA driver CUDA API ({drv}). Driver API {drv} calls work, but P02 custom kernels compiled with nvcc {tk} may fail to load if they emit PTX ISA or runtime calls exclusive to {tk}. Verify PTX/cubin loading or align driver and toolkit before P02."
                ));
            }
        }
        (Some(drv), None) => {
            warnings.push(format!(
                "CUDA Driver API ({drv}) is available, but nvcc (CUDA Toolkit) was not detected. P00 driver probing works, but P02 custom CUDA C++ kernel compilation will be blocked until CUDA Toolkit is installed."
            ));
        }
        (None, Some(tk)) => {
            warnings.push(format!(
                "CUDA Toolkit ({tk}) is installed, but the live CUDA Driver API probe is blocked or unavailable in this build."
            ));
        }
        (None, None) => {}
    }
    warnings
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_cuda_driver_version_correctly() {
        let v = CudaDriverVersion::from_raw(13040).expect("13040 should decode to 13.4");
        assert_eq!(v.major, 13);
        assert_eq!(v.minor, 4);
        assert_eq!(v.to_string(), "13.4");

        let v12 = CudaDriverVersion::from_raw(12080).expect("12080 should decode to 12.8");
        assert_eq!(v12.major, 12);
        assert_eq!(v12.minor, 8);
    }

    #[test]
    fn rejects_invalid_cuda_driver_version() {
        assert!(CudaDriverVersion::from_raw(0).is_err());
        assert!(CudaDriverVersion::from_raw(-100).is_err());
        assert!(CudaDriverVersion::from_raw(999).is_err());
    }

    #[test]
    fn converts_vram_bytes_to_mib_and_gib() {
        let bytes = 8_518_041_600_u64;
        assert_eq!(bytes_to_mib(bytes), 8123.44);
        assert_eq!(bytes_to_gib(bytes), 7.93);
    }

    #[test]
    fn warns_on_minor_version_skew() {
        let drv = CudaDriverVersion::from_raw(13040).expect("valid version");
        let tk = CudaToolkitVersion {
            major: 13,
            minor: 5,
            patch: Some(79),
        };
        let warnings = detect_driver_toolkit_warnings(Some(&drv), Some(&tk));
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].contains("minor version skew"));
        assert!(warnings[0].contains("13.5.79"));
        assert!(warnings[0].contains("13.4"));
    }

    #[test]
    fn warns_on_major_version_mismatch() {
        let drv = CudaDriverVersion::from_raw(12040).expect("valid version");
        let tk = CudaToolkitVersion {
            major: 13,
            minor: 5,
            patch: None,
        };
        let warnings = detect_driver_toolkit_warnings(Some(&drv), Some(&tk));
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].contains("major version mismatch"));
    }

    #[test]
    fn emits_no_warning_when_driver_supports_toolkit() {
        let drv = CudaDriverVersion::from_raw(13050).expect("valid version");
        let tk = CudaToolkitVersion {
            major: 13,
            minor: 4,
            patch: Some(0),
        };
        let warnings = detect_driver_toolkit_warnings(Some(&drv), Some(&tk));
        assert!(warnings.is_empty());
    }

    #[test]
    fn manifest_round_trips_through_json() {
        let manifest = EnvironmentManifest {
            schema_version: MANIFEST_SCHEMA_VERSION,
            ferrum_version: "0.1.0".to_string(),
            generated_at_unix_secs: 1_766_732_400,
            build_profile: BuildInfo {
                target_os: "windows".to_string(),
                target_arch: "x86_64".to_string(),
                target_family: "windows".to_string(),
                cuda_feature_enabled: false,
                debug_assertions: true,
            },
            host: HostInfo {
                os_name: "Windows".to_string(),
                os_version: "11".to_string(),
                kernel_version: "26300".to_string(),
                arch: "x86_64".to_string(),
                cpu_brand: "Test CPU".to_string(),
                physical_cores: Some(8),
                logical_cores: 16,
                total_memory_bytes: 17_179_869_184,
                total_memory_gib: 16.0,
                available_memory_bytes: 8_589_934_592,
            },
            tools: vec![ToolCheck {
                name: "rustc".to_string(),
                status: ToolStatus::Available,
                path: Some("rustc".to_string()),
                version: Some("rustc 1.101.0".to_string()),
                notes: None,
            }],
            cuda: CudaProbeReport {
                feature_enabled: false,
                status: CudaProbeStatus::Blocked {
                    reason: "disabled in CPU build".to_string(),
                    remediation: "rebuild with --features cuda".to_string(),
                },
            },
            warnings: vec![],
        };

        let json = serde_json::to_string_pretty(&manifest).expect("serialize manifest");
        let decoded: EnvironmentManifest =
            serde_json::from_str(&json).expect("deserialize manifest");
        assert_eq!(decoded, manifest);
        assert!(json.contains("\"state\": \"blocked\""));
    }
}
