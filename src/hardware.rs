// SPDX-License-Identifier: MIT
//! Server and desktop hardware detection and automatic AI backend selection.
//!
//! Covers CPU ISA tiers (AMX, AVX-512, AVX2, baseline), NVIDIA GPUs (CUDA,
//! compute capability, VRAM, multi-GPU), AMD GPUs (ROCm/HIP via KFD vs Vulkan),
//! Intel Arc discrete and integrated GPUs (SYCL, Vulkan, OpenVINO), and
//! Intel/AMD NPUs (`/sys/class/accel`). All parsing runs on pure data structs
//! so synthetic fixtures can exercise every topology in unit tests.

use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use crate::scheduler::memory_policy::parse_meminfo;

/// Highest x86-64 vector/matrix ISA tier available on the host CPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CpuIsaTier {
    /// Baseline x86-64 without AVX2.
    Baseline,
    /// AVX2 + FMA.
    Avx2,
    /// AVX-512 Foundation (and optionally VNNI/BF16).
    Avx512,
    /// Intel AMX matrix extensions (`amx_tile` + `amx_int8` or `amx_bf16`).
    Amx,
}

impl CpuIsaTier {
    /// Human-readable label for UI and logs.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Baseline => "x86-64",
            Self::Avx2 => "AVX2",
            Self::Avx512 => "AVX-512",
            Self::Amx => "AMX",
        }
    }
}

/// Detected CPU and system memory summary.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CpuInfo {
    /// Processor brand string from `/proc/cpuinfo`.
    pub model: String,
    /// Distinct physical cores.
    pub physical_cores: u32,
    /// Logical hardware threads.
    pub logical_threads: u32,
    /// Highest supported AI-relevant ISA tier.
    pub isa_tier: CpuIsaTier,
    /// AI-relevant CPU flags detected (`avx2`, `fma`, `f16c`, `avx512f`, ...).
    pub flags: Vec<String>,
    /// Total system RAM in MiB.
    pub ram_total_mib: u64,
    /// Currently available system RAM in MiB.
    pub ram_available_mib: u64,
}

/// GPU silicon vendor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GpuVendor {
    /// NVIDIA (`0x10de`).
    Nvidia,
    /// AMD (`0x1002`).
    Amd,
    /// Intel (`0x8086`).
    Intel,
    /// Any other PCI display/compute vendor.
    Other,
}

/// One detected graphics or compute GPU.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuDevice {
    /// Zero-based index within detected GPUs.
    pub index: u32,
    /// Silicon vendor.
    pub vendor: GpuVendor,
    /// Human-readable device name.
    pub name: String,
    /// Normalized PCI slot (`0000:00:1e.0`).
    pub pci_slot: String,
    /// Kernel driver name (`nvidia`, `amdgpu`, `xe`, `i915`, `nouveau`, ...).
    pub driver: String,
    /// True for discrete cards with dedicated VRAM; false for iGPUs/APUs.
    pub discrete: bool,
    /// Dedicated VRAM in MiB (0 for shared-memory iGPUs without carve-out).
    pub vram_total_mib: u64,
    /// Currently used VRAM in MiB.
    pub vram_used_mib: u64,
    /// NVIDIA CUDA compute capability (for example `"7.5"`, `"8.9"`).
    pub compute_capability: Option<String>,
    /// AMD KFD GFX architecture target (for example `"gfx1100"`).
    pub gfx_target: Option<String>,
    /// Driver version string when reported (for example NVIDIA driver version).
    pub driver_version: Option<String>,
    /// Inference backends supported by this device's hardware/driver.
    pub supported_backends: Vec<String>,
}

/// One detected Neural Processing Unit (`/sys/class/accel`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NpuDevice {
    /// Vendor identifier (`"intel"`, `"amd"`, `"other"`).
    pub vendor: String,
    /// Human-readable accelerator name.
    pub name: String,
    /// Kernel driver (`"intel_vpu"`, `"amdxdna"`, ...).
    pub driver: String,
    /// Device node path (for example `"/dev/accel/accel0"`).
    pub device_node: String,
    /// Whether the OpenVINO NPU runtime plugin is installed.
    pub openvino_available: bool,
}

/// Installation and usability status of one inference backend runtime.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeStatus {
    /// Backend identifier (`"cuda"`, `"rocm"`, `"vulkan"`, `"sycl"`, `"openvino"`, `"cpu"`).
    pub id: String,
    /// Whether the runtime binary/plugin is installed on disk.
    pub installed: bool,
    /// Whether the runtime is both installed and backed by compatible hardware/drivers.
    pub available: bool,
    /// Human-readable device summaries usable by this runtime.
    pub devices: Vec<String>,
}

/// Complete detected AI hardware and runtime inventory.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardwareInventory {
    /// CPU and system RAM.
    pub cpu: CpuInfo,
    /// Detected GPUs, ordered discrete-first by VRAM.
    pub gpus: Vec<GpuDevice>,
    /// Detected NPUs.
    pub npus: Vec<NpuDevice>,
    /// Status of each inference runtime backend.
    pub runtimes: Vec<RuntimeStatus>,
    /// True when two or more discrete GPUs from the same accelerator family are present.
    pub multi_gpu: bool,
    /// Combined VRAM in MiB across all discrete GPUs.
    pub total_discrete_vram_mib: u64,
}

/// Automatic or overridden backend selection for a specific model.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackendDecision {
    /// Chosen backend (`"cuda"`, `"rocm"`, `"sycl"`, `"vulkan"`, `"cpu"`).
    pub backend: String,
    /// Human-readable hardware unit label (for example `"NVIDIA Tesla T4 (CUDA)"`).
    pub unit_label: String,
    /// True when the model should be split across multiple GPUs (`--split-mode layer`).
    pub multi_gpu_split: bool,
    /// Zero-based GPU indices targeted by this decision (empty for CPU).
    pub gpu_indices: Vec<u32>,
    /// Whether the model fits comfortably in the selected backend's memory.
    pub fits: bool,
    /// Memory fit category: `"vram"`, `"multi_gpu_vram"`, `"shared_memory"`, `"ram"`, or `"insufficient"`.
    pub fit_status: String,
    /// Estimated total memory required by the model + KV cache in MiB.
    pub estimated_memory_mib: u64,
    /// Plain-language explanation of why this backend was chosen.
    pub reason: String,
    /// True when the user explicitly overrode automatic selection.
    pub overridden: bool,
}

/// Raw DRM sysfs card entry used to construct [`HardwareInventory`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DrmCardInfo {
    /// PCI vendor hex string (`"0x10de"`, `"0x1002"`, `"0x8086"`).
    pub vendor_hex: String,
    /// PCI device hex string (`"0x1eb8"`).
    pub device_hex: String,
    /// Kernel driver name (`"nvidia"`, `"amdgpu"`, `"xe"`, `"i915"`, `"nouveau"`).
    pub driver: String,
    /// PCI slot (`"0000:00:1e.0"`).
    pub pci_slot: String,
    /// Optional product name from sysfs or PCI database.
    pub product_name: Option<String>,
    /// Dedicated VRAM total in MiB if exposed by sysfs.
    pub vram_total_mib: Option<u64>,
    /// Dedicated VRAM used in MiB if exposed by sysfs.
    pub vram_used_mib: Option<u64>,
}

/// Raw `/sys/class/accel` NPU entry.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AccelDeviceInfo {
    /// Node name (`"accel0"`).
    pub node: String,
    /// PCI vendor hex string.
    pub vendor_hex: String,
    /// Kernel driver name (`"intel_vpu"`, `"amdxdna"`).
    pub driver: String,
    /// Optional descriptive name.
    pub name: Option<String>,
}

/// Raw AMD KFD topology node matched by PCI slot.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct KfdNodeInfo {
    /// Normalized PCI slot (`0000:03:00.0`).
    pub pci_slot: String,
    /// Decoded GFX target (`gfx1100`, `gfx90a`, ...).
    pub gfx_target: String,
}

/// Pure input snapshot for deterministic hardware detection and unit testing.
#[derive(Clone, Debug, Default)]
pub struct ProbeSources {
    /// Contents of `/proc/cpuinfo`.
    pub cpuinfo: String,
    /// Contents of `/proc/meminfo`.
    pub meminfo: String,
    /// Output of `nvidia-smi --query-gpu=index,pci.bus_id,name,compute_cap,memory.total,memory.used,driver_version --format=csv,noheader,nounits`.
    pub nvidia_smi: Option<String>,
    /// DRM cards from `/sys/class/drm/card*/device`.
    pub drm_cards: Vec<DrmCardInfo>,
    /// AMD KFD nodes with PCI slot and GFX target from `/sys/class/kfd/kfd/topology/nodes/*/properties`.
    pub kfd_nodes: Vec<KfdNodeInfo>,
    /// Linux accel NPU devices from `/sys/class/accel/accel*`.
    pub accel_devices: Vec<AccelDeviceInfo>,
    /// Installed backend runtime names (`"cpu"`, `"vulkan"`, `"cuda"`, `"rocm"`, `"sycl"`, `"openvino"`).
    pub installed_runtimes: Vec<String>,
    /// Present driver library sonames (`"libcuda.so.1"`, `"libamdhip64.so"`, `"libvulkan.so.1"`, `"libze_intel_gpu.so.1"`, `"libopenvino_intel_npu_plugin.so"`).
    pub present_libs: Vec<String>,
}

/// AI-relevant x86-64 CPU flags we surface.
const AI_CPU_FLAGS: [&str; 9] = [
    "avx2",
    "fma",
    "f16c",
    "avx512f",
    "avx512_vnni",
    "avx512_bf16",
    "amx_tile",
    "amx_int8",
    "amx_bf16",
];

/// Integrated GPU carve-out threshold in MiB (matching `memory_policy.rs`).
const UNIFIED_CARVEOUT_MAX_MIB: u64 = 2048;

/// Minimum CUDA compute capability supported by modern llama.cpp CUDA builds.
const MIN_CUDA_CC: (u32, u32) = (6, 0);

/// Parses `/proc/cpuinfo` and `/proc/meminfo` into [`CpuInfo`].
#[must_use]
pub fn parse_cpu_info(cpuinfo: &str, meminfo: &str) -> CpuInfo {
    let mut model = String::new();
    let mut logical_threads: u32 = 0;
    let mut physical_ids: BTreeSet<(String, String)> = BTreeSet::new();
    let mut cpu_cores_field: Option<u32> = None;
    let mut cur_phys = String::new();
    let mut cur_core = String::new();
    let mut flags_set: BTreeSet<&'static str> = BTreeSet::new();

    for line in cpuinfo.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            if !cur_phys.is_empty() || !cur_core.is_empty() {
                physical_ids.insert((cur_phys.clone(), cur_core.clone()));
                cur_phys.clear();
                cur_core.clear();
            }
            continue;
        }
        let Some((key, val)) = trimmed.split_once(':') else {
            continue;
        };
        let key = key.trim();
        let val = val.trim();
        match key {
            "processor" => logical_threads = logical_threads.saturating_add(1),
            "model name" if model.is_empty() => model = val.to_owned(),
            "physical id" => cur_phys = val.to_owned(),
            "core id" => cur_core = val.to_owned(),
            "cpu cores" if cpu_cores_field.is_none() => {
                cpu_cores_field = val.parse::<u32>().ok();
            }
            "flags" | "Features" if flags_set.is_empty() => {
                for token in val.split_whitespace() {
                    for &wanted in &AI_CPU_FLAGS {
                        if token == wanted {
                            flags_set.insert(wanted);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    if !cur_phys.is_empty() || !cur_core.is_empty() {
        physical_ids.insert((cur_phys, cur_core));
    }

    let logical_threads = logical_threads.max(1);
    let physical_cores = if !physical_ids.is_empty() {
        physical_ids.len() as u32
    } else {
        cpu_cores_field.unwrap_or(logical_threads)
    }
    .max(1);

    let isa_tier = if flags_set.contains("amx_tile")
        && (flags_set.contains("amx_int8") || flags_set.contains("amx_bf16"))
    {
        CpuIsaTier::Amx
    } else if flags_set.contains("avx512f") {
        CpuIsaTier::Avx512
    } else if flags_set.contains("avx2") && flags_set.contains("fma") {
        CpuIsaTier::Avx2
    } else {
        CpuIsaTier::Baseline
    };

    let (ram_total_mib, ram_available_mib) = parse_meminfo(meminfo).unwrap_or((0, 0));

    CpuInfo {
        model: if model.is_empty() {
            "Unknown CPU".to_owned()
        } else {
            model
        },
        physical_cores,
        logical_threads,
        isa_tier,
        flags: flags_set.into_iter().map(str::to_owned).collect(),
        ram_total_mib,
        ram_available_mib,
    }
}

/// Normalizes a PCI bus ID such as `00000000:00:1E.0` to `0000:00:1e.0`.
#[must_use]
pub fn normalize_pci_slot(id: &str) -> Option<String> {
    let (domain, rest) = id.trim().split_once(':')?;
    let domain = u32::from_str_radix(domain, 16).ok()?;
    Some(format!("{domain:04x}:{}", rest.to_ascii_lowercase()))
}

/// Parses a CUDA compute capability string like `"7.5"` into `(7, 5)`.
#[must_use]
pub fn parse_compute_cap(cc: &str) -> Option<(u32, u32)> {
    let (major, minor) = cc.trim().split_once('.')?;
    Some((major.parse().ok()?, minor.parse().ok()?))
}

/// Whether an AMD KFD GFX target string (for example `"gfx1100"`) is supported
/// by modern ROCm/HIP llama.cpp builds.
#[must_use]
pub fn rocm_gfx_supported(gfx: &str) -> bool {
    let g = gfx.trim().to_ascii_lowercase();
    matches!(
        g.as_str(),
        "gfx906"
            | "gfx908"
            | "gfx90a"
            | "gfx942"
            | "gfx1030"
            | "gfx1031"
            | "gfx1032"
            | "gfx1100"
            | "gfx1101"
            | "gfx1102"
            | "gfx1200"
            | "gfx1201"
    )
}

/// Converts a numeric KFD `gfx_target_version` (for example `110000` -> `gfx1100`,
/// `90010` -> `gfx90a`) into its canonical `gfx*` name.
#[must_use]
pub fn decode_kfd_gfx_version(raw: u32) -> Option<String> {
    if raw == 0 {
        return None;
    }
    let major = raw / 10_000;
    let minor = (raw / 100) % 100;
    let stepping = raw % 100;
    Some(format!("gfx{major}{minor:x}{stepping:x}"))
}

#[derive(Clone, Debug)]
struct NvidiaSmiRow {
    pci_slot: String,
    name: String,
    compute_cap: Option<String>,
    vram_total_mib: u64,
    vram_used_mib: u64,
    driver_version: Option<String>,
}

fn parse_nvidia_smi_rows(text: &str) -> Vec<NvidiaSmiRow> {
    text.lines()
        .filter_map(|line| {
            let parts: Vec<&str> = line.split(',').map(str::trim).collect();
            if parts.len() < 6 {
                return None;
            }
            // index, pci.bus_id, name, compute_cap, memory.total, memory.used [, driver_version]
            let pci_slot = normalize_pci_slot(parts[1])?;
            let name = parts[2].to_owned();
            let compute_cap = (!parts[3].is_empty() && parts[3] != "[N/A]")
                .then(|| parts[3].to_owned());
            let vram_total_mib = parts[4].parse::<u64>().ok()?;
            let vram_used_mib = parts[5].parse::<u64>().unwrap_or(0).min(vram_total_mib);
            let driver_version = parts
                .get(6)
                .filter(|v| !v.is_empty() && **v != "[N/A]")
                .map(|v| (*v).to_owned());
            Some(NvidiaSmiRow {
                pci_slot,
                name,
                compute_cap,
                vram_total_mib,
                vram_used_mib,
                driver_version,
            })
        })
        .collect()
}

fn vendor_from_hex(hex: &str) -> GpuVendor {
    match hex.trim().to_ascii_lowercase().as_str() {
        "0x10de" => GpuVendor::Nvidia,
        "0x1002" => GpuVendor::Amd,
        "0x8086" => GpuVendor::Intel,
        _ => GpuVendor::Other,
    }
}

fn format_gib(mib: u64) -> String {
    let tenths = (mib * 10 + 512) / 1024;
    format!("{}.{} GiB", tenths / 10, tenths % 10)
}

impl HardwareInventory {
    /// Builds a complete [`HardwareInventory`] from pure [`ProbeSources`].
    #[must_use]
    pub fn from_sources(src: &ProbeSources) -> Self {
        let cpu = parse_cpu_info(&src.cpuinfo, &src.meminfo);
        let has_lib = |name: &str| src.present_libs.iter().any(|l| l == name);
        let has_runtime = |id: &str| src.installed_runtimes.iter().any(|r| r == id);

        let has_cuda_lib = has_lib("libcuda.so.1");
        let has_rocm_lib = has_lib("libamdhip64.so") || has_lib("libamdhip64.so.6");
        let has_vulkan_lib = has_lib("libvulkan.so.1");
        let has_sycl_lib = has_lib("libze_intel_gpu.so.1");
        let has_ov_npu_lib = has_lib("libopenvino_intel_npu_plugin.so");

        let mut gpus: Vec<GpuDevice> = Vec::new();
        let mut seen_slots: BTreeSet<String> = BTreeSet::new();

        // 1. NVIDIA GPUs from nvidia-smi (authoritative for CUDA CC, VRAM, multi-GPU).
        if let Some(smi) = &src.nvidia_smi {
            for row in parse_nvidia_smi_rows(smi) {
                let cuda_capable = row
                    .compute_cap
                    .as_deref()
                    .and_then(parse_compute_cap)
                    .is_some_and(|cc| cc >= MIN_CUDA_CC);
                let mut supported = Vec::new();
                if cuda_capable {
                    supported.push("cuda".to_owned());
                }
                supported.push("vulkan".to_owned());
                seen_slots.insert(row.pci_slot.clone());
                gpus.push(GpuDevice {
                    index: 0,
                    vendor: GpuVendor::Nvidia,
                    name: row.name,
                    pci_slot: row.pci_slot,
                    driver: "nvidia".to_owned(),
                    discrete: true,
                    vram_total_mib: row.vram_total_mib,
                    vram_used_mib: row.vram_used_mib,
                    compute_capability: row.compute_cap,
                    gfx_target: None,
                    driver_version: row.driver_version,
                    supported_backends: supported,
                });
            }
        }

        // 2. DRM cards from sysfs (AMD, Intel, and any NVIDIA card without nvidia-smi).
        for card in &src.drm_cards {
            let slot = normalize_pci_slot(&card.pci_slot)
                .unwrap_or_else(|| card.pci_slot.to_ascii_lowercase());
            if !slot.is_empty() && seen_slots.contains(&slot) {
                continue;
            }
            let vendor = vendor_from_hex(&card.vendor_hex);
            if matches!(vendor, GpuVendor::Other) && !matches!(card.driver.as_str(), "amdgpu" | "radeon") {
                continue;
            }
            let (discrete, vram_total, vram_used) = match (vendor, card.vram_total_mib) {
                (GpuVendor::Nvidia, v) => (true, v.unwrap_or(0), card.vram_used_mib.unwrap_or(0)),
                (_, Some(total)) if total > UNIFIED_CARVEOUT_MAX_MIB => {
                    (true, total, card.vram_used_mib.unwrap_or(0))
                }
                (_, Some(total)) => (false, total, card.vram_used_mib.unwrap_or(0)),
                (_, None) => (false, 0, 0),
            };
            // Match KFD node by PCI slot rather than list position.
            let gfx_target = if vendor == GpuVendor::Amd && !slot.is_empty() {
                src.kfd_nodes
                    .iter()
                    .find(|n| normalize_pci_slot(&n.pci_slot).as_deref() == Some(slot.as_str()))
                    .map(|n| n.gfx_target.clone())
            } else {
                None
            };
            // Require a bound, compatible kernel driver before offering GPU backends.
            let mut supported = Vec::new();
            match vendor {
                GpuVendor::Nvidia => {
                    if card.driver == "nvidia" {
                        supported.push("cuda".to_owned());
                        supported.push("vulkan".to_owned());
                    } else if card.driver == "nouveau" {
                        supported.push("vulkan".to_owned());
                    }
                }
                GpuVendor::Amd => {
                    if card.driver == "amdgpu" {
                        if gfx_target.as_deref().is_some_and(rocm_gfx_supported) {
                            supported.push("rocm".to_owned());
                        }
                        supported.push("vulkan".to_owned());
                    } else if card.driver == "radeon" {
                        supported.push("vulkan".to_owned());
                    }
                }
                GpuVendor::Intel => {
                    if matches!(card.driver.as_str(), "xe" | "i915") {
                        supported.push("sycl".to_owned());
                        supported.push("vulkan".to_owned());
                        supported.push("openvino".to_owned());
                    }
                }
                GpuVendor::Other => {}
            }
            let name = card.product_name.clone().unwrap_or_else(|| match vendor {
                GpuVendor::Nvidia => format!("NVIDIA GPU ({})", card.device_hex),
                GpuVendor::Amd => {
                    if discrete {
                        format!("AMD Radeon GPU ({})", card.device_hex)
                    } else {
                        format!("AMD Radeon Integrated ({})", card.device_hex)
                    }
                }
                GpuVendor::Intel => {
                    if discrete {
                        format!("Intel Arc GPU ({})", card.device_hex)
                    } else {
                        format!("Intel Integrated Graphics ({})", card.device_hex)
                    }
                }
                GpuVendor::Other => format!("{} ({})", card.driver, card.device_hex),
            });
            if !slot.is_empty() {
                seen_slots.insert(slot.clone());
            }
            gpus.push(GpuDevice {
                index: 0,
                vendor,
                name,
                pci_slot: slot,
                driver: card.driver.clone(),
                discrete,
                vram_total_mib: vram_total,
                vram_used_mib: vram_used,
                compute_capability: None,
                gfx_target,
                driver_version: None,
                supported_backends: supported,
            });
        }

        // Order discrete GPUs first, largest VRAM first, then integrated GPUs.
        gpus.sort_by(|a, b| {
            b.discrete
                .cmp(&a.discrete)
                .then_with(|| b.vram_total_mib.cmp(&a.vram_total_mib))
                .then_with(|| a.pci_slot.cmp(&b.pci_slot))
        });
        for (i, gpu) in gpus.iter_mut().enumerate() {
            gpu.index = i as u32;
        }

        // 3. NPUs from /sys/class/accel.
        let npus: Vec<NpuDevice> = src
            .accel_devices
            .iter()
            .map(|dev| {
                let vendor = match (
                    dev.vendor_hex.trim().to_ascii_lowercase().as_str(),
                    dev.driver.as_str(),
                ) {
                    ("0x8086", _) | (_, "intel_vpu" | "ivpu") => "intel",
                    ("0x1022" | "0x1002", _) | (_, "amdxdna") => "amd",
                    _ => "other",
                };
                let name = dev.name.clone().unwrap_or_else(|| match vendor {
                    "intel" => "Intel AI Boost NPU".to_owned(),
                    "amd" => "AMD Ryzen AI NPU".to_owned(),
                    _ => format!("NPU ({})", dev.driver),
                });
                NpuDevice {
                    vendor: vendor.to_owned(),
                    name,
                    driver: dev.driver.clone(),
                    device_node: format!("/dev/accel/{}", dev.node),
                    openvino_available: vendor == "intel"
                        && (has_runtime("openvino") || has_ov_npu_lib),
                }
            })
            .collect();

        // 4. Runtime availability summary.
        let cuda_devs: Vec<String> = gpus
            .iter()
            .filter(|g| g.supported_backends.iter().any(|b| b == "cuda"))
            .map(|g| format!("CUDA{}: {}", g.index, g.name))
            .collect();
        let rocm_devs: Vec<String> = gpus
            .iter()
            .filter(|g| g.supported_backends.iter().any(|b| b == "rocm"))
            .map(|g| format!("ROCm{}: {}", g.index, g.name))
            .collect();
        let sycl_devs: Vec<String> = gpus
            .iter()
            .filter(|g| g.supported_backends.iter().any(|b| b == "sycl"))
            .map(|g| format!("SYCL{}: {}", g.index, g.name))
            .collect();
        let vulkan_devs: Vec<String> = gpus
            .iter()
            .filter(|g| g.supported_backends.iter().any(|b| b == "vulkan"))
            .map(|g| format!("Vulkan{}: {}", g.index, g.name))
            .collect();
        let ov_devs: Vec<String> = npus
            .iter()
            .filter(|n| n.vendor == "intel")
            .map(|n| format!("NPU: {}", n.name))
            .chain(
                gpus.iter()
                    .filter(|g| g.vendor == GpuVendor::Intel)
                    .map(|g| format!("GPU: {}", g.name)),
            )
            .collect();

        let runtimes = vec![
            RuntimeStatus {
                id: "cuda".to_owned(),
                installed: has_runtime("cuda"),
                available: has_runtime("cuda") && !cuda_devs.is_empty() && has_cuda_lib,
                devices: cuda_devs,
            },
            RuntimeStatus {
                id: "rocm".to_owned(),
                installed: has_runtime("rocm"),
                available: has_runtime("rocm") && !rocm_devs.is_empty() && has_rocm_lib,
                devices: rocm_devs,
            },
            RuntimeStatus {
                id: "sycl".to_owned(),
                installed: has_runtime("sycl"),
                available: has_runtime("sycl") && !sycl_devs.is_empty() && has_sycl_lib,
                devices: sycl_devs,
            },
            RuntimeStatus {
                id: "vulkan".to_owned(),
                installed: has_runtime("vulkan"),
                available: has_runtime("vulkan") && !vulkan_devs.is_empty() && has_vulkan_lib,
                devices: vulkan_devs,
            },
            RuntimeStatus {
                id: "openvino".to_owned(),
                installed: has_runtime("openvino") || has_ov_npu_lib,
                available: (has_runtime("openvino") || has_ov_npu_lib) && !ov_devs.is_empty(),
                devices: ov_devs,
            },
            RuntimeStatus {
                id: "cpu".to_owned(),
                installed: has_runtime("cpu"),
                available: has_runtime("cpu"),
                devices: vec![format!(
                    "{} ({}, {} cores)",
                    cpu.model,
                    cpu.isa_tier.label(),
                    cpu.physical_cores
                )],
            },
        ];

        let discrete_count = gpus.iter().filter(|g| g.discrete).count();
        let total_discrete_vram_mib = gpus
            .iter()
            .filter(|g| g.discrete)
            .map(|g| g.vram_total_mib)
            .sum();

        Self {
            cpu,
            gpus,
            npus,
            runtimes,
            multi_gpu: discrete_count > 1,
            total_discrete_vram_mib,
        }
    }

    /// Probes the running Linux host for CPUs, GPUs, NPUs, and installed runtimes.
    #[must_use]
    pub fn detect(runtimes_dir: &Path) -> Self {
        let cpuinfo = fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
        let meminfo = fs::read_to_string("/proc/meminfo").unwrap_or_default();
        let nvidia_smi = query_nvidia_smi_full();
        let drm_cards = read_drm_cards(Path::new("/sys"));
        let kfd_nodes = read_kfd_nodes(Path::new("/sys"));
        let accel_devices = read_accel_devices(Path::new("/sys"));

        let mut installed_runtimes = Vec::new();
        for backend in crate::policy::BACKENDS {
            if runtimes_dir.join(backend).join("llama-server").is_file() {
                installed_runtimes.push(backend.to_owned());
            }
        }
        if runtimes_dir.join("openvino").is_dir()
            || ["/usr/lib", "/usr/lib/x86_64-linux-gnu"]
                .iter()
                .any(|dir| Path::new(dir).join("libopenvino_c.so").exists())
        {
            installed_runtimes.push("openvino".to_owned());
        }

        let lib_dirs = [
            "/usr/lib",
            "/usr/lib/x86_64-linux-gnu",
            "/usr/local/lib",
            "/opt/rocm/lib",
            "/opt/rocm/lib64",
            "/opt/cuda/lib64",
            "/usr/local/cuda/lib64",
        ];
        let mut present_libs = Vec::new();
        for lib in [
            "libcuda.so.1",
            "libamdhip64.so",
            "libamdhip64.so.6",
            "libvulkan.so.1",
            "libze_intel_gpu.so.1",
            "libopenvino_intel_npu_plugin.so",
        ] {
            if lib_dirs.iter().any(|dir| Path::new(dir).join(lib).exists()) {
                present_libs.push(lib.to_owned());
            }
        }

        Self::from_sources(&ProbeSources {
            cpuinfo,
            meminfo,
            nvidia_smi,
            drm_cards,
            kfd_nodes,
            accel_devices,
            installed_runtimes,
            present_libs,
        })
    }

    fn runtime_available(&self, id: &str) -> bool {
        self.runtimes
            .iter()
            .any(|r| r.id == id && r.available)
    }

    /// Selects the fastest fitting backend for a model requiring
    /// `model_memory_mib`, honoring an optional user override and explaining
    /// the decision in plain language.
    #[must_use]
    pub fn recommend_backend(
        &self,
        model_memory_mib: u64,
        override_backend: Option<&str>,
    ) -> BackendDecision {
        let req = model_memory_mib.max(512);
        let override_backend = override_backend.filter(|b| !b.is_empty() && *b != "auto");

        if let Some(chosen) = override_backend {
            return self.decide_override(chosen, req);
        }

        // Priority order for discrete GPUs: CUDA (NVIDIA) -> ROCm (AMD) -> SYCL (Intel Arc) -> Vulkan (any discrete).
        for (backend, label) in [
            ("cuda", "CUDA"),
            ("rocm", "ROCm"),
            ("sycl", "SYCL"),
            ("vulkan", "Vulkan"),
        ] {
            if !self.runtime_available(backend) {
                continue;
            }
            let matching: Vec<&GpuDevice> = self
                .gpus
                .iter()
                .filter(|g| g.discrete && g.supported_backends.iter().any(|b| b == backend))
                .collect();
            if matching.is_empty() {
                continue;
            }
            // Leave ~10% VRAM headroom for driver/runtime allocations.
            if let Some(best) = matching
                .iter()
                .find(|g| g.vram_total_mib * 90 / 100 >= req)
            {
                let mut detail = format!("{} ({} VRAM", best.name, format_gib(best.vram_total_mib));
                if let Some(cc) = &best.compute_capability {
                    detail.push_str(&format!(", CC {cc}"));
                } else if let Some(gfx) = &best.gfx_target {
                    detail.push_str(&format!(", {gfx}"));
                }
                detail.push(')');
                let note = if backend == "vulkan" && best.vendor == GpuVendor::Nvidia {
                    " — using Vulkan because the CUDA runtime is not installed"
                } else if backend == "vulkan" && best.vendor == GpuVendor::Amd {
                    " — using Vulkan (ROCm runtime not installed or GFX target unsupported)"
                } else {
                    " — fastest native backend for this GPU"
                };
                return BackendDecision {
                    backend: backend.to_owned(),
                    unit_label: format!("{} ({label})", best.name),
                    multi_gpu_split: false,
                    gpu_indices: vec![best.index],
                    fits: true,
                    fit_status: "vram".to_owned(),
                    estimated_memory_mib: req,
                    reason: format!(
                        "{detail} has enough dedicated VRAM for this {} model{note}.",
                        format_gib(req)
                    ),
                    overridden: false,
                };
            }
            // Multi-GPU layer split across compatible discrete GPUs.
            if matching.len() > 1 {
                let combined: u64 = matching.iter().map(|g| g.vram_total_mib).sum();
                if combined * 88 / 100 >= req {
                    let indices: Vec<u32> = matching.iter().map(|g| g.index).collect();
                    let count = matching.len();
                    return BackendDecision {
                        backend: backend.to_owned(),
                        unit_label: format!("{count}× {} ({label} · Multi-GPU)", matching[0].name),
                        multi_gpu_split: true,
                        gpu_indices: indices,
                        fits: true,
                        fit_status: "multi_gpu_vram".to_owned(),
                        estimated_memory_mib: req,
                        reason: format!(
                            "Model needs {}, exceeding a single GPU; splitting layers across {count} GPUs ({} combined VRAM) with {label}.",
                            format_gib(req),
                            format_gib(combined)
                        ),
                        overridden: false,
                    };
                }
            }
        }

        // Integrated GPU (Intel iGPU or AMD APU) via SYCL or Vulkan when shared RAM allows.
        let shared_budget = self.cpu.ram_total_mib * 55 / 100;
        if req <= shared_budget {
            for (backend, label) in [("sycl", "SYCL"), ("vulkan", "Vulkan")] {
                if !self.runtime_available(backend) {
                    continue;
                }
                if let Some(igpu) = self
                    .gpus
                    .iter()
                    .find(|g| !g.discrete && g.supported_backends.iter().any(|b| b == backend))
                {
                    return BackendDecision {
                        backend: backend.to_owned(),
                        unit_label: format!("{} ({label})", igpu.name),
                        multi_gpu_split: false,
                        gpu_indices: vec![igpu.index],
                        fits: true,
                        fit_status: "shared_memory".to_owned(),
                        estimated_memory_mib: req,
                        reason: format!(
                            "Using integrated {} with {label} in shared system memory ({} RAM total).",
                            igpu.name,
                            format_gib(self.cpu.ram_total_mib)
                        ),
                        overridden: false,
                    };
                }
            }
        }

        // CPU fallback.
        self.cpu_decision(req, false)
    }

    fn decide_override(&self, backend: &str, req: u64) -> BackendDecision {
        if backend == "cpu" {
            return self.cpu_decision(req, true);
        }
        let matching: Vec<&GpuDevice> = self
            .gpus
            .iter()
            .filter(|g| g.supported_backends.iter().any(|b| b == backend))
            .collect();
        let label = backend_display_name(backend);
        if !self.runtime_available(backend) || matching.is_empty() {
            return BackendDecision {
                backend: backend.to_owned(),
                unit_label: format!("{label} (unavailable)"),
                multi_gpu_split: false,
                gpu_indices: Vec::new(),
                fits: false,
                fit_status: "insufficient".to_owned(),
                estimated_memory_mib: req,
                reason: format!(
                    "Manual override selected {label}, but no compatible GPU or runtime is available on this server."
                ),
                overridden: true,
            };
        }
        let discrete: Vec<&GpuDevice> = matching.iter().copied().filter(|g| g.discrete).collect();
        if !discrete.is_empty() {
            let best = discrete[0];
            if best.vram_total_mib * 90 / 100 >= req {
                return BackendDecision {
                    backend: backend.to_owned(),
                    unit_label: format!("{} ({label})", best.name),
                    multi_gpu_split: false,
                    gpu_indices: vec![best.index],
                    fits: true,
                    fit_status: "vram".to_owned(),
                    estimated_memory_mib: req,
                    reason: format!(
                        "Manual override: running on {} with {label} ({} VRAM).",
                        best.name,
                        format_gib(best.vram_total_mib)
                    ),
                    overridden: true,
                };
            }
            let combined: u64 = discrete.iter().map(|g| g.vram_total_mib).sum();
            let multi = discrete.len() > 1 && combined * 88 / 100 >= req;
            return BackendDecision {
                backend: backend.to_owned(),
                unit_label: if multi {
                    format!("{}× {} ({label} · Multi-GPU)", discrete.len(), best.name)
                } else {
                    format!("{} ({label})", best.name)
                },
                multi_gpu_split: multi,
                gpu_indices: if multi {
                    discrete.iter().map(|g| g.index).collect()
                } else {
                    vec![best.index]
                },
                fits: multi,
                fit_status: if multi {
                    "multi_gpu_vram"
                } else {
                    "insufficient"
                }
                .to_owned(),
                estimated_memory_mib: req,
                reason: if multi {
                    format!(
                        "Manual override: splitting across {} GPUs ({} combined VRAM) with {label}.",
                        discrete.len(),
                        format_gib(combined)
                    )
                } else {
                    format!(
                        "Manual override: model needs {}, which exceeds {} VRAM on {}.",
                        format_gib(req),
                        format_gib(best.vram_total_mib),
                        best.name
                    )
                },
                overridden: true,
            };
        }
        let igpu = matching[0];
        let fits = req <= self.cpu.ram_total_mib * 60 / 100;
        BackendDecision {
            backend: backend.to_owned(),
            unit_label: format!("{} ({label})", igpu.name),
            multi_gpu_split: false,
            gpu_indices: vec![igpu.index],
            fits,
            fit_status: if fits { "shared_memory" } else { "insufficient" }.to_owned(),
            estimated_memory_mib: req,
            reason: format!(
                "Manual override: running on integrated {} with {label}.",
                igpu.name
            ),
            overridden: true,
        }
    }

    fn cpu_decision(&self, req: u64, overridden: bool) -> BackendDecision {
        let ram_budget = self.cpu.ram_total_mib * 75 / 100;
        let fits = self.cpu.ram_total_mib == 0 || req <= ram_budget;
        let isa = self.cpu.isa_tier.label();
        let reason = if overridden {
            format!(
                "Manual override: running on CPU ({} physical cores, {isa}).",
                self.cpu.physical_cores
            )
        } else if !fits {
            format!(
                "Model needs {}, which exceeds safe RAM headroom ({} total RAM).",
                format_gib(req),
                format_gib(self.cpu.ram_total_mib)
            )
        } else if self.gpus.iter().any(|g| g.discrete) {
            format!(
                "Model needs {} or no GPU runtime is installed; running on CPU ({} cores, {isa}).",
                format_gib(req),
                self.cpu.physical_cores
            )
        } else {
            format!(
                "No discrete GPU detected; running on CPU ({} cores, {isa} acceleration).",
                self.cpu.physical_cores
            )
        };
        BackendDecision {
            backend: "cpu".to_owned(),
            unit_label: format!("CPU ({isa} · {} cores)", self.cpu.physical_cores),
            multi_gpu_split: false,
            gpu_indices: Vec::new(),
            fits,
            fit_status: if fits { "ram" } else { "insufficient" }.to_owned(),
            estimated_memory_mib: req,
            reason,
            overridden,
        }
    }
}

fn backend_display_name(backend: &str) -> &'static str {
    match backend {
        "cuda" => "CUDA",
        "rocm" => "ROCm",
        "sycl" => "SYCL",
        "vulkan" => "Vulkan",
        "openvino" => "OpenVINO",
        _ => "CPU",
    }
}

fn query_nvidia_smi_full() -> Option<String> {
    let output = std::process::Command::new("/usr/bin/nvidia-smi")
        .args([
            "--query-gpu=index,pci.bus_id,name,compute_cap,memory.total,memory.used,driver_version",
            "--format=csv,noheader,nounits",
        ])
        .stdin(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .output()
        .ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).into_owned())
}

fn read_drm_cards(sysfs: &Path) -> Vec<DrmCardInfo> {
    let Ok(entries) = fs::read_dir(sysfs.join("class/drm")) else {
        return Vec::new();
    };
    let mut names: Vec<String> = entries
        .flatten()
        .filter_map(|e| e.file_name().into_string().ok())
        .filter(|n| {
            n.strip_prefix("card")
                .is_some_and(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()))
        })
        .collect();
    names.sort();

    let mut out = Vec::new();
    for name in names {
        let device = sysfs.join("class/drm").join(&name).join("device");
        let read_str = |f: &str| {
            fs::read_to_string(device.join(f))
                .ok()
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
        };
        let read_mib = |f: &str| {
            read_str(f)
                .and_then(|s| s.parse::<u64>().ok())
                .map(|b| b / (1024 * 1024))
        };
        let uevent = fs::read_to_string(device.join("uevent")).unwrap_or_default();
        let field = |key: &str| {
            uevent
                .lines()
                .find_map(|l| l.strip_prefix(key))
                .unwrap_or_default()
                .to_owned()
        };
        let vendor_hex = read_str("vendor").unwrap_or_default();
        let device_hex = read_str("device").unwrap_or_default();
        if vendor_hex.is_empty() {
            continue;
        }
        out.push(DrmCardInfo {
            vendor_hex,
            device_hex,
            driver: field("DRIVER="),
            pci_slot: field("PCI_SLOT_NAME="),
            product_name: read_str("product_name"),
            vram_total_mib: read_mib("mem_info_vram_total")
                .or_else(|| read_mib("lmem_total_bytes")),
            vram_used_mib: read_mib("mem_info_vram_used"),
        });
    }
    out
}

fn read_kfd_nodes(sysfs: &Path) -> Vec<KfdNodeInfo> {
    let Ok(entries) = fs::read_dir(sysfs.join("class/kfd/kfd/topology/nodes")) else {
        return Vec::new();
    };
    let mut nodes: Vec<_> = entries.flatten().map(|e| e.path()).collect();
    nodes.sort();
    let mut out = Vec::new();
    for node in nodes {
        let Ok(props) = fs::read_to_string(node.join("properties")) else {
            continue;
        };
        let prop_u32 = |key: &str| {
            props
                .lines()
                .find_map(|l| l.strip_prefix(key))
                .and_then(|v| v.trim().parse::<u32>().ok())
        };
        let Some(raw) = prop_u32("gfx_target_version ") else {
            continue;
        };
        let Some(gfx_target) = decode_kfd_gfx_version(raw) else {
            continue;
        };
        let Some(loc) = prop_u32("location_id ") else {
            continue;
        };
        let domain = prop_u32("domain ").unwrap_or(0);
        let bus = (loc >> 8) & 0xff;
        let dev = (loc >> 3) & 0x1f;
        let func = loc & 0x7;
        let pci_slot = format!("{domain:04x}:{bus:02x}:{dev:02x}.{func}");
        out.push(KfdNodeInfo {
            pci_slot,
            gfx_target,
        });
    }
    out
}

fn read_accel_devices(sysfs: &Path) -> Vec<AccelDeviceInfo> {
    let Ok(entries) = fs::read_dir(sysfs.join("class/accel")) else {
        return Vec::new();
    };
    let mut nodes: Vec<String> = entries
        .flatten()
        .filter_map(|e| e.file_name().into_string().ok())
        .filter(|n| n.starts_with("accel"))
        .collect();
    nodes.sort();
    let mut out = Vec::new();
    for node in nodes {
        let device = sysfs.join("class/accel").join(&node).join("device");
        let vendor_hex = fs::read_to_string(device.join("vendor"))
            .map(|s| s.trim().to_owned())
            .unwrap_or_default();
        let uevent = fs::read_to_string(device.join("uevent")).unwrap_or_default();
        let driver = uevent
            .lines()
            .find_map(|l| l.strip_prefix("DRIVER="))
            .unwrap_or_default()
            .to_owned();
        if driver.is_empty() && vendor_hex.is_empty() {
            continue;
        }
        out.push(AccelDeviceInfo {
            node,
            vendor_hex,
            driver,
            name: None,
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cpuinfo(model: &str, cores: u32, flags: &str) -> String {
        let mut s = String::new();
        for i in 0..cores {
            s.push_str(&format!(
                "processor\t: {i}\nmodel name\t: {model}\nphysical id\t: 0\ncore id\t\t: {i}\ncpu cores\t: {cores}\nflags\t\t: {flags}\n\n"
            ));
        }
        s
    }

    fn meminfo(total_gib: u64, avail_gib: u64) -> String {
        format!(
            "MemTotal:       {} kB\nMemAvailable:   {} kB\n",
            total_gib * 1024 * 1024,
            avail_gib * 1024 * 1024
        )
    }

    #[test]
    fn detects_nvidia_single_t4_and_prefers_cuda() {
        let inv = HardwareInventory::from_sources(&ProbeSources {
            cpuinfo: cpuinfo("Intel(R) Xeon(R) Platinum 8259CL", 8, "avx2 fma f16c avx512f"),
            meminfo: meminfo(32, 28),
            nvidia_smi: Some(
                "0, 00000000:00:1E.0, Tesla T4, 7.5, 15360, 34, 595.112.07\n".to_owned(),
            ),
            installed_runtimes: vec!["cpu".into(), "vulkan".into(), "cuda".into()],
            present_libs: vec!["libcuda.so.1".into(), "libvulkan.so.1".into()],
            ..ProbeSources::default()
        });
        assert_eq!(inv.cpu.isa_tier, CpuIsaTier::Avx512, "AVX-512 detected");
        assert_eq!(inv.gpus.len(), 1, "one GPU");
        assert_eq!(inv.gpus[0].vendor, GpuVendor::Nvidia, "NVIDIA vendor");
        assert_eq!(inv.gpus[0].compute_capability.as_deref(), Some("7.5"), "CC 7.5");
        assert!(!inv.multi_gpu, "single GPU");

        let dec = inv.recommend_backend(6000, None);
        assert_eq!(dec.backend, "cuda", "CUDA selected automatically");
        assert!(!dec.multi_gpu_split, "fits on single T4");
        assert!(dec.fits, "fits in VRAM");
        assert_eq!(dec.fit_status, "vram", "dedicated VRAM");
    }

    #[test]
    fn detects_nvidia_multi_gpu_and_splits_large_model() {
        let inv = HardwareInventory::from_sources(&ProbeSources {
            cpuinfo: cpuinfo("AMD EPYC 9354", 32, "avx2 fma f16c avx512f avx512_vnni avx512_bf16"),
            meminfo: meminfo(128, 120),
            nvidia_smi: Some(
                "0, 00000000:01:00.0, NVIDIA GeForce RTX 4090, 8.9, 24576, 100, 570.00\n\
                 1, 00000000:02:00.0, NVIDIA GeForce RTX 4090, 8.9, 24576, 100, 570.00\n"
                    .to_owned(),
            ),
            installed_runtimes: vec!["cpu".into(), "cuda".into()],
            present_libs: vec!["libcuda.so.1".into()],
            ..ProbeSources::default()
        });
        assert!(inv.multi_gpu, "two discrete GPUs");
        assert_eq!(inv.total_discrete_vram_mib, 49152, "48 GiB total VRAM");

        let dec = inv.recommend_backend(34_000, None);
        assert_eq!(dec.backend, "cuda", "CUDA multi-GPU");
        assert!(dec.multi_gpu_split, "layer split enabled");
        assert_eq!(dec.gpu_indices, vec![0, 1], "both GPUs targeted");
        assert_eq!(dec.fit_status, "multi_gpu_vram", "multi-GPU VRAM fit");
    }

    #[test]
    fn detects_amd_rocm_and_falls_back_to_vulkan_when_rocm_missing() {
        let base = ProbeSources {
            cpuinfo: cpuinfo("AMD Ryzen 9 7950X", 16, "avx2 fma f16c avx512f"),
            meminfo: meminfo(64, 58),
            drm_cards: vec![DrmCardInfo {
                vendor_hex: "0x1002".into(),
                device_hex: "0x744c".into(),
                driver: "amdgpu".into(),
                pci_slot: "0000:03:00.0".into(),
                product_name: Some("AMD Radeon RX 7900 XTX".into()),
                vram_total_mib: Some(24576),
                vram_used_mib: Some(256),
            }],
            kfd_nodes: vec![KfdNodeInfo {
                pci_slot: "0000:03:00.0".into(),
                gfx_target: "gfx1100".into(),
            }],
            installed_runtimes: vec!["cpu".into(), "vulkan".into(), "rocm".into()],
            present_libs: vec!["libamdhip64.so".into(), "libvulkan.so.1".into()],
            ..ProbeSources::default()
        };
        let inv = HardwareInventory::from_sources(&base);
        let dec = inv.recommend_backend(8192, None);
        assert_eq!(dec.backend, "rocm", "ROCm preferred on gfx1100 when installed");

        let mut no_rocm = base;
        no_rocm.installed_runtimes = vec!["cpu".into(), "vulkan".into()];
        let inv_vk = HardwareInventory::from_sources(&no_rocm);
        let dec_vk = inv_vk.recommend_backend(8192, None);
        assert_eq!(dec_vk.backend, "vulkan", "Vulkan fallback when ROCm absent");
    }

    #[test]
    fn detects_intel_arc_sycl_and_intel_amd_npus() {
        let inv = HardwareInventory::from_sources(&ProbeSources {
            cpuinfo: cpuinfo("Intel(R) Xeon(R) 6", 16, "avx2 fma avx512f amx_tile amx_int8 amx_bf16"),
            meminfo: meminfo(64, 60),
            drm_cards: vec![DrmCardInfo {
                vendor_hex: "0x8086".into(),
                device_hex: "0x56a0".into(),
                driver: "xe".into(),
                pci_slot: "0000:04:00.0".into(),
                product_name: Some("Intel Arc A770".into()),
                vram_total_mib: Some(16384),
                vram_used_mib: Some(128),
            }],
            accel_devices: vec![
                AccelDeviceInfo {
                    node: "accel0".into(),
                    vendor_hex: "0x8086".into(),
                    driver: "intel_vpu".into(),
                    name: None,
                },
                AccelDeviceInfo {
                    node: "accel1".into(),
                    vendor_hex: "0x1022".into(),
                    driver: "amdxdna".into(),
                    name: None,
                },
            ],
            installed_runtimes: vec!["cpu".into(), "vulkan".into(), "sycl".into(), "openvino".into()],
            present_libs: vec![
                "libze_intel_gpu.so.1".into(),
                "libvulkan.so.1".into(),
                "libopenvino_intel_npu_plugin.so".into(),
            ],
            ..ProbeSources::default()
        });
        assert_eq!(inv.cpu.isa_tier, CpuIsaTier::Amx, "AMX tier detected");
        assert_eq!(inv.npus.len(), 2, "Intel and AMD NPUs detected");
        assert!(inv.npus[0].openvino_available, "Intel NPU OpenVINO available");
        assert_eq!(inv.npus[1].vendor, "amd", "AMD XDNA NPU detected");

        let dec = inv.recommend_backend(6000, None);
        assert_eq!(dec.backend, "sycl", "SYCL preferred on Intel Arc when installed");
    }

    #[test]
    fn cpu_only_and_user_override_behaviour() {
        let inv = HardwareInventory::from_sources(&ProbeSources {
            cpuinfo: cpuinfo("QEMU Virtual CPU", 4, "avx2 fma"),
            meminfo: meminfo(8, 6),
            installed_runtimes: vec!["cpu".into()],
            ..ProbeSources::default()
        });
        assert_eq!(inv.cpu.isa_tier, CpuIsaTier::Avx2, "AVX2 detected");
        let fits = inv.recommend_backend(3072, None);
        assert_eq!(fits.backend, "cpu", "CPU fallback");
        assert!(fits.fits, "3 GiB fits in 8 GiB RAM");
        assert_eq!(fits.fit_status, "ram", "RAM fit");

        let too_big = inv.recommend_backend(9216, None);
        assert!(!too_big.fits, "9 GiB exceeds 8 GiB RAM");
        assert_eq!(too_big.fit_status, "insufficient", "marked insufficient");

        let manual = inv.recommend_backend(2048, Some("cuda"));
        assert!(manual.overridden, "marked overridden");
        assert!(!manual.fits, "unavailable CUDA override flagged");
    }

    #[test]
    fn old_nvidia_cc_falls_back_to_vulkan_and_apu_is_unified() {
        let inv = HardwareInventory::from_sources(&ProbeSources {
            cpuinfo: cpuinfo("AMD Ryzen 5 5600G", 6, "avx2 fma f16c"),
            meminfo: meminfo(16, 12),
            nvidia_smi: Some(
                "0, 00000000:01:00.0, NVIDIA GeForce GTX 960, 5.2, 4096, 50, 550.00\n".to_owned(),
            ),
            drm_cards: vec![DrmCardInfo {
                vendor_hex: "0x1002".into(),
                device_hex: "0x1638".into(),
                driver: "amdgpu".into(),
                pci_slot: "0000:08:00.0".into(),
                product_name: Some("AMD Radeon Graphics".into()),
                vram_total_mib: Some(512),
                vram_used_mib: Some(64),
            }],
            installed_runtimes: vec!["cpu".into(), "vulkan".into(), "cuda".into()],
            present_libs: vec!["libcuda.so.1".into(), "libvulkan.so.1".into()],
            ..ProbeSources::default()
        });
        assert_eq!(inv.gpus.len(), 2, "discrete GTX 960 + integrated APU");
        assert!(inv.gpus[0].discrete, "GTX 960 is discrete");
        assert!(!inv.gpus[1].discrete, "512 MiB APU is unified");
        assert!(
            !inv.gpus[0].supported_backends.iter().any(|b| b == "cuda"),
            "CC 5.2 excluded from CUDA"
        );
        let dec = inv.recommend_backend(2048, None);
        assert_eq!(dec.backend, "vulkan", "falls back to Vulkan on CC 5.2");
        assert_eq!(decode_kfd_gfx_version(110_000).as_deref(), Some("gfx1100"), "KFD gfx1100 decode");
    }

    #[test]
    fn kfd_matches_by_pci_slot_and_unbound_driver_offers_no_gpu_backend() {
        let inv = HardwareInventory::from_sources(&ProbeSources {
            cpuinfo: cpuinfo("AMD EPYC 9354", 16, "avx2 fma avx512f"),
            meminfo: meminfo(64, 60),
            drm_cards: vec![
                DrmCardInfo {
                    vendor_hex: "0x1002".into(),
                    device_hex: "0x164e".into(),
                    driver: String::new(), // unbound driver!
                    pci_slot: "0000:01:00.0".into(),
                    product_name: Some("Unbound AMD GPU".into()),
                    vram_total_mib: Some(16384),
                    vram_used_mib: Some(0),
                },
                DrmCardInfo {
                    vendor_hex: "0x1002".into(),
                    device_hex: "0x744c".into(),
                    driver: "amdgpu".into(),
                    pci_slot: "0000:09:00.0".into(),
                    product_name: Some("AMD Radeon RX 7900 XTX".into()),
                    vram_total_mib: Some(24576),
                    vram_used_mib: Some(0),
                },
            ],
            // KFD node is for 0000:09:00.0 even though card0 is at 0000:01:00.0
            kfd_nodes: vec![KfdNodeInfo {
                pci_slot: "0000:09:00.0".into(),
                gfx_target: "gfx1100".into(),
            }],
            installed_runtimes: vec!["cpu".into(), "rocm".into(), "vulkan".into()],
            present_libs: vec!["libamdhip64.so".into(), "libvulkan.so.1".into()],
            ..ProbeSources::default()
        });
        let unbound = inv.gpus.iter().find(|g| g.pci_slot == "0000:01:00.0").unwrap();
        assert!(unbound.supported_backends.is_empty(), "unbound driver offers no GPU backends");
        let bound = inv.gpus.iter().find(|g| g.pci_slot == "0000:09:00.0").unwrap();
        assert_eq!(bound.gfx_target.as_deref(), Some("gfx1100"), "KFD matched by PCI slot");
        assert!(bound.supported_backends.iter().any(|b| b == "rocm"), "ROCm enabled on bound card");
    }
}
