//! High-level CUDA hardware probe.
//!
//! Never hardcodes GPU architecture, VRAM, or capabilities: either queries the
//! live CUDA Driver API (when compiled with `--features cuda`) or returns a
//! structured `Blocked` report with remediation steps.

use std::ffi::CStr;

use ferrum_core::{CudaProbeReport, CudaProbeStatus};

#[cfg(feature = "cuda")]
use ferrum_core::{CudaDeviceInfo, Result, bytes_to_gib, bytes_to_mib};

#[cfg(feature = "cuda")]
use crate::ffi::{CudaDriverApi, DeviceAttribute};

/// Returns `true` if `ferrum-cuda` was compiled with `--features cuda`.
pub const fn is_cuda_feature_enabled() -> bool {
    cfg!(feature = "cuda")
}

/// Safely extracts a UTF-8 string from a fixed-size C byte buffer up to the
/// first NUL byte (`0x00`), trimming trailing whitespace.
pub fn parse_c_string_buffer(buf: &[u8]) -> String {
    match CStr::from_bytes_until_nul(buf) {
        Ok(cstr) => cstr.to_string_lossy().trim().to_string(),
        Err(_) => String::from_utf8_lossy(buf).trim().to_string(),
    }
}

/// Queries the CUDA Driver API when `--features cuda` is enabled, or reports an
/// actionable `Blocked` status in CPU-only builds or driver-less environments.
pub fn probe_cuda() -> CudaProbeReport {
    #[cfg(not(feature = "cuda"))]
    {
        CudaProbeReport {
            feature_enabled: false,
            status: CudaProbeStatus::Blocked {
                reason: "Binary compiled without the `cuda` Cargo feature (CPU configuration)."
                    .to_string(),
                remediation:
                    "Rebuild with `cargo run -p ferrum-cli --features cuda -- doctor` on a machine with an NVIDIA driver."
                        .to_string(),
            },
        }
    }

    #[cfg(feature = "cuda")]
    {
        match probe_cuda_live() {
            Ok((driver_version, devices)) if !devices.is_empty() => CudaProbeReport {
                feature_enabled: true,
                status: CudaProbeStatus::Available {
                    driver_version,
                    device_count: devices.len(),
                    devices,
                },
            },
            Ok((driver_version, _)) => CudaProbeReport {
                feature_enabled: true,
                status: CudaProbeStatus::Blocked {
                    reason: format!(
                        "CUDA Driver API ({driver_version}) initialized, but cuDeviceGetCount returned 0 CUDA devices."
                    ),
                    remediation: "Verify an NVIDIA GPU is present, enabled, and visible to the NVIDIA driver (`nvidia-smi`)."
                        .to_string(),
                },
            },
            Err(ferrum_core::FerrumError::CudaUnavailable {
                reason,
                remediation,
            }) => CudaProbeReport {
                feature_enabled: true,
                status: CudaProbeStatus::Blocked {
                    reason,
                    remediation,
                },
            },
            Err(err) => CudaProbeReport {
                feature_enabled: true,
                status: CudaProbeStatus::Blocked {
                    reason: err.to_string(),
                    remediation: "Check `nvidia-smi` and verify NVIDIA driver health and device permissions."
                        .to_string(),
                },
            },
        }
    }
}

#[cfg(feature = "cuda")]
fn probe_cuda_live() -> Result<(ferrum_core::CudaDriverVersion, Vec<CudaDeviceInfo>)> {
    let api = CudaDriverApi::load()?;
    api.init()?;
    let driver_version = api.driver_version()?;
    let count = api.device_count()?;

    let mut devices = Vec::with_capacity(usize::try_from(count).unwrap_or(0));
    for ordinal in 0..count {
        let dev = api.device_get(ordinal)?;
        let name = api.device_name(dev)?;
        let total_memory_bytes = api.device_total_mem(dev)?;

        let cc_major = api.device_attribute(dev, DeviceAttribute::ComputeCapabilityMajor)?;
        let cc_minor = api.device_attribute(dev, DeviceAttribute::ComputeCapabilityMinor)?;
        let sm_arch = format!("sm_{cc_major}{cc_minor}");

        let max_block_dim = [
            api.device_attribute(dev, DeviceAttribute::MaxBlockDimX)?,
            api.device_attribute(dev, DeviceAttribute::MaxBlockDimY)?,
            api.device_attribute(dev, DeviceAttribute::MaxBlockDimZ)?,
        ];
        let max_grid_dim = [
            api.device_attribute(dev, DeviceAttribute::MaxGridDimX)?,
            api.device_attribute(dev, DeviceAttribute::MaxGridDimY)?,
            api.device_attribute(dev, DeviceAttribute::MaxGridDimZ)?,
        ];

        let tcc_driver = api.device_attribute(dev, DeviceAttribute::TccDriver)?;
        let driver_model = if tcc_driver != 0 {
            "TCC".to_string()
        } else {
            "WDDM/Standard".to_string()
        };

        devices.push(CudaDeviceInfo {
            ordinal,
            name,
            compute_capability_major: cc_major,
            compute_capability_minor: cc_minor,
            sm_arch,
            total_memory_bytes,
            total_memory_mib: bytes_to_mib(total_memory_bytes),
            total_memory_gib: bytes_to_gib(total_memory_bytes),
            multiprocessor_count: api
                .device_attribute(dev, DeviceAttribute::MultiprocessorCount)?,
            warp_size: api.device_attribute(dev, DeviceAttribute::WarpSize)?,
            max_threads_per_block: api
                .device_attribute(dev, DeviceAttribute::MaxThreadsPerBlock)?,
            max_block_dim,
            max_grid_dim,
            max_threads_per_multiprocessor: api
                .device_attribute(dev, DeviceAttribute::MaxThreadsPerMultiprocessor)?,
            max_shared_memory_per_block_bytes: api
                .device_attribute(dev, DeviceAttribute::MaxSharedMemoryPerBlock)?,
            max_shared_memory_per_block_optin_bytes: api
                .device_attribute(dev, DeviceAttribute::MaxSharedMemoryPerBlockOptin)?,
            max_shared_memory_per_multiprocessor_bytes: api
                .device_attribute(dev, DeviceAttribute::MaxSharedMemoryPerMultiprocessor)?,
            max_registers_per_block: api
                .device_attribute(dev, DeviceAttribute::MaxRegistersPerBlock)?,
            max_registers_per_multiprocessor: api
                .device_attribute(dev, DeviceAttribute::MaxRegistersPerMultiprocessor)?,
            l2_cache_size_bytes: api.device_attribute(dev, DeviceAttribute::L2CacheSizeBytes)?,
            clock_rate_khz: api.device_attribute(dev, DeviceAttribute::ClockRateKhz)?,
            memory_clock_rate_khz: api
                .device_attribute(dev, DeviceAttribute::MemoryClockRateKhz)?,
            global_memory_bus_width_bits: api
                .device_attribute(dev, DeviceAttribute::GlobalMemoryBusWidthBits)?,
            async_engine_count: api.device_attribute(dev, DeviceAttribute::AsyncEngineCount)?,
            unified_addressing: api.device_attribute(dev, DeviceAttribute::UnifiedAddressing)? != 0,
            managed_memory: api.device_attribute(dev, DeviceAttribute::ManagedMemory)? != 0,
            concurrent_managed_access: api
                .device_attribute(dev, DeviceAttribute::ConcurrentManagedAccess)?
                != 0,
            compute_preemption_supported: api
                .device_attribute(dev, DeviceAttribute::ComputePreemptionSupported)?
                != 0,
            cooperative_launch: api.device_attribute(dev, DeviceAttribute::CooperativeLaunch)? != 0,
            memory_pools_supported: api
                .device_attribute(dev, DeviceAttribute::MemoryPoolsSupported)?
                != 0,
            virtual_memory_management_supported: api
                .device_attribute(dev, DeviceAttribute::VirtualMemoryManagementSupported)?
                != 0,
            driver_model,
            pci_bus_id: api.device_attribute(dev, DeviceAttribute::PciBusId)?,
            pci_device_id: api.device_attribute(dev, DeviceAttribute::PciDeviceId)?,
        });
    }

    Ok((driver_version, devices))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_nul_terminated_c_string_buffer() {
        let mut buf = [b'X'; 32];
        let text = b"RTX Test GPU\0trailing garbage";
        buf[..text.len()].copy_from_slice(text);
        assert_eq!(parse_c_string_buffer(&buf), "RTX Test GPU");
    }

    #[test]
    fn parses_buffer_without_nul_safely() {
        let buf = b"NoNulTerminator";
        assert_eq!(parse_c_string_buffer(buf), "NoNulTerminator");
    }

    #[cfg(not(feature = "cuda"))]
    #[test]
    fn cpu_build_reports_actionable_blocked_cuda_status() {
        assert!(!is_cuda_feature_enabled());
        let report = probe_cuda();
        assert!(!report.feature_enabled);
        match report.status {
            CudaProbeStatus::Blocked {
                reason,
                remediation,
            } => {
                assert!(!reason.is_empty());
                assert!(remediation.contains("--features cuda"));
            }
            CudaProbeStatus::Available { .. } => {
                panic!("CPU-only build must never report Available CUDA status");
            }
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_build_queries_driver_or_reports_blocked_cleanly() {
        assert!(is_cuda_feature_enabled());
        let report = probe_cuda();
        assert!(report.feature_enabled);
        match report.status {
            CudaProbeStatus::Available {
                driver_version,
                device_count,
                devices,
            } => {
                assert!(driver_version.major >= 11);
                assert_eq!(device_count, devices.len());
                assert!(!devices.is_empty());
                for dev in devices {
                    assert!(!dev.name.is_empty());
                    assert!(dev.compute_capability_major > 0);
                    assert!(dev.total_memory_bytes > 0);
                    assert!(dev.multiprocessor_count > 0);
                    assert_eq!(dev.warp_size, 32);
                }
            }
            CudaProbeStatus::Blocked {
                reason,
                remediation,
            } => {
                assert!(!reason.is_empty());
                assert!(!remediation.is_empty());
            }
        }
    }
}
