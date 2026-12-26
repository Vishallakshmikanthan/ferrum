//! Execution device identifiers for tensors and backends.

use std::fmt;

use serde::{Deserialize, Serialize};

/// Logical device where a tensor's backing storage resides.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", content = "ordinal", rename_all = "lowercase")]
pub enum Device {
    /// Host CPU memory.
    Cpu,
    /// NVIDIA CUDA GPU identified by zero-based device ordinal (for example, `cuda:0`).
    Cuda(usize),
}

impl Device {
    /// Returns `true` if this device is the host CPU.
    pub const fn is_cpu(self) -> bool {
        matches!(self, Self::Cpu)
    }

    /// Returns `true` if this device is a CUDA GPU.
    pub const fn is_cuda(self) -> bool {
        matches!(self, Self::Cuda(_))
    }

    /// Returns the zero-based CUDA ordinal if this device is `Device::Cuda(_)`.
    pub const fn cuda_ordinal(self) -> Option<usize> {
        match self {
            Self::Cpu => None,
            Self::Cuda(ordinal) => Some(ordinal),
        }
    }
}

impl fmt::Display for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cpu => f.write_str("cpu"),
            Self::Cuda(ordinal) => write!(f, "cuda:{ordinal}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_and_inspects_devices() {
        assert_eq!(Device::Cpu.to_string(), "cpu");
        assert!(Device::Cpu.is_cpu());
        assert!(!Device::Cpu.is_cuda());
        assert_eq!(Device::Cpu.cuda_ordinal(), None);

        let gpu = Device::Cuda(0);
        assert_eq!(gpu.to_string(), "cuda:0");
        assert!(gpu.is_cuda());
        assert!(!gpu.is_cpu());
        assert_eq!(gpu.cuda_ordinal(), Some(0));
    }
}
