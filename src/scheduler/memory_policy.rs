// SPDX-License-Identifier: MIT
//! The user-adjustable AI memory policy: cap, GPU budget and idle grace.
//!
//! Only the user's overrides are stored (`ai-memory.json` in the state
//! directory, mode 0600, replaced atomically), so the defaults follow the
//! machine when its RAM changes. Every successful change bumps `revision`;
//! a writer that names an older revision fails with `stale-revision`.
use enzimos_ai_ipc::{ErrorName, Failure};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::path::{Path, PathBuf};

/// Lowest cap Settings may choose.
pub const MIN_CAP_MIB: u64 = 1024;
/// Default cap on machines with up to 8 GiB of RAM.
pub const BASE_CAP_MIB: u64 = 2400;
/// Largest default cap, whatever the RAM.
pub const MAX_DEFAULT_CAP_MIB: u64 = 6144;
/// Default idle unload grace.
pub const IDLE_DEFAULT_SECONDS: u64 = 15;
/// Idle unload range.
pub const IDLE_RANGE: std::ops::RangeInclusive<u64> = 2..=600;

/// A GPU and its memory, as Settings shows it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Gpu {
    /// Driver and PCI slot, for example `amdgpu 0000:03:00.0`.
    pub name: String,
    /// Dedicated VRAM; for unified GPUs the firmware carve-out.
    pub vram_total_mib: u64,
    /// VRAM in use now.
    pub vram_used_mib: u64,
    /// Shares system RAM, so its allocations count against the cap.
    pub unified: bool,
}

/// What the policy depends on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Machine {
    /// `MemTotal`.
    pub ram_total_mib: u64,
    /// `MemAvailable`.
    pub ram_available_mib: u64,
    /// GPUs found in DRM sysfs.
    pub gpus: Vec<Gpu>,
}

/// Default cap: 2,400 MiB up to 8 GiB, +256 MiB per extra GiB, at most 6,144.
///
/// RAM is rounded up to whole GiB first, because `MemTotal` is always a
/// few hundred MiB short of the installed size (firmware, kernel, iGPU).
pub fn default_cap_mib(ram_total_mib: u64) -> u64 {
    let gib = ram_total_mib.div_ceil(1024);
    (BASE_CAP_MIB + gib.saturating_sub(8) * 256).min(MAX_DEFAULT_CAP_MIB)
}

/// Safe maximum: min(60% of RAM, RAM − 3,072 MiB), never below the default.
pub fn safe_max_cap_mib(ram_total_mib: u64) -> u64 {
    (ram_total_mib * 6 / 10)
        .min(ram_total_mib.saturating_sub(3072))
        .max(default_cap_mib(ram_total_mib))
}

/// VRAM of the discrete GPUs (the largest one: runtimes use one device).
fn discrete_vram_mib(gpus: &[Gpu]) -> u64 {
    gpus.iter()
        .filter(|g| !g.unified)
        .map(|g| g.vram_total_mib)
        .max()
        .unwrap_or(0)
}

/// Default GPU budget: half the discrete VRAM; 0 without a discrete GPU.
pub fn default_gpu_cap_mib(gpus: &[Gpu]) -> u64 {
    discrete_vram_mib(gpus) / 2
}

/// Largest GPU budget: 85% of the discrete VRAM.
pub fn gpu_safe_max_mib(gpus: &[Gpu]) -> u64 {
    discrete_vram_mib(gpus) * 85 / 100
}

/// Integrated GPUs report at most this much "VRAM" (a firmware carve-out).
const UNIFIED_CARVEOUT_MAX_MIB: u64 = 2048;

/// NVIDIA's management tool, shipped with its proprietary driver.
const NVIDIA_SMI: &str = "/usr/bin/nvidia-smi";
/// How long an NVIDIA memory reading is reused.
const NVIDIA_CACHE: std::time::Duration = std::time::Duration::from_secs(5);
/// Longest wait for the NVIDIA query.
const NVIDIA_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(3);

/// Total and used VRAM in MiB by normalized PCI slot.
pub type NvidiaMemory = std::collections::HashMap<String, (u64, u64)>;

/// `0000:00:1e.0` from `00000000:00:1E.0`.
fn normalize_pci_slot(id: &str) -> Option<String> {
    let (domain, rest) = id.trim().split_once(':')?;
    let domain = u32::from_str_radix(domain, 16).ok()?;
    Some(format!("{domain:04x}:{}", rest.to_ascii_lowercase()))
}

/// Parses `nvidia-smi --query-gpu=pci.bus_id,memory.total,memory.used
/// --format=csv,noheader,nounits`. Devices without a memory reading
/// (`[N/A]`, as on GPUs that share system memory) are left out.
pub fn parse_nvidia_smi(text: &str) -> NvidiaMemory {
    text.lines()
        .filter_map(|line| {
            let mut fields = line.split(',').map(str::trim);
            let slot = normalize_pci_slot(fields.next()?)?;
            let total = fields.next()?.parse::<u64>().ok()?;
            let used = fields.next()?.parse::<u64>().ok()?;
            (total > 0).then_some((slot, (total, used.min(total))))
        })
        .collect()
}

/// Runs `nvidia-smi` with `args` and returns its output, or `None` when the
/// tool is missing, fails or does not answer in time.
fn run_nvidia_smi(args: &[&str]) -> Option<String> {
    use std::io::Read as _;
    let mut child = std::process::Command::new(NVIDIA_SMI)
        .args(args)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .ok()?;
    let start = std::time::Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) if status.success() => break,
            Ok(None) if start.elapsed() < NVIDIA_TIMEOUT => {
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    }
    let mut text = String::new();
    child
        .stdout
        .take()?
        .take(64 * 1024)
        .read_to_string(&mut text)
        .ok()?;
    Some(text)
}

fn query_nvidia_smi() -> Option<NvidiaMemory> {
    run_nvidia_smi(&[
        "--query-gpu=pci.bus_id,memory.total,memory.used",
        "--format=csv,noheader,nounits",
    ])
    .map(|text| parse_nvidia_smi(&text))
}

/// The VRAM in MiB that `nvidia-smi --query-compute-apps=pid,used_memory
/// --format=csv,noheader,nounits` attributes to `pid`, summed over GPUs.
/// `None` when the process holds no reported VRAM.
pub fn parse_nvidia_process_vram(text: &str, pid: u32) -> Option<u64> {
    text.lines()
        .filter_map(|line| {
            let mut fields = line.split(',').map(str::trim);
            (fields.next()?.parse::<u32>().ok()? == pid)
                .then(|| fields.next()?.parse::<u64>().ok())
                .flatten()
        })
        .reduce(u64::saturating_add)
        .filter(|mib| *mib > 0)
}

/// Dedicated VRAM the NVIDIA driver attributes to `pid`. The proprietary
/// driver reports none of it through DRM fdinfo. Blocks for at most a few
/// seconds.
pub fn nvidia_process_vram_mib(pid: u32) -> Option<u64> {
    let text = run_nvidia_smi(&[
        "--query-compute-apps=pid,used_memory",
        "--format=csv,noheader,nounits",
    ])?;
    parse_nvidia_process_vram(&text, pid)
}

/// VRAM of the NVIDIA GPUs, from the driver's management tool.
///
/// Readings are reused for a few seconds, and indefinitely while every
/// NVIDIA GPU is runtime-suspended, so that reading the policy neither
/// spawns a query per call nor wakes a sleeping GPU.
fn nvidia_memory(suspended: bool) -> NvidiaMemory {
    static CACHE: std::sync::Mutex<Option<(std::time::Instant, NvidiaMemory)>> =
        std::sync::Mutex::new(None);
    let mut cache = CACHE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some((at, memory)) = cache.as_ref()
        && (suspended || at.elapsed() < NVIDIA_CACHE)
    {
        return memory.clone();
    }
    let memory = query_nvidia_smi().unwrap_or_default();
    *cache = Some((std::time::Instant::now(), memory.clone()));
    memory
}

/// Reads GPUs from `<sysfs>/class/drm/card*/device`.
///
/// amdgpu exposes `mem_info_vram_total` / `mem_info_vram_used`; a device
/// with at most a 2 GiB carve-out is treated as an APU sharing system RAM.
/// i915 and xe without VRAM files are integrated. The proprietary NVIDIA
/// driver exposes no memory here; its VRAM comes from `nvidia-smi`. Other
/// drivers are not listed.
pub fn detect_gpus(sysfs: &Path) -> Vec<Gpu> {
    detect_gpus_with(sysfs, nvidia_memory)
}

/// [`detect_gpus`] with the NVIDIA memory query supplied. It is called at
/// most once, only when an NVIDIA device is present, with whether every
/// NVIDIA device is runtime-suspended.
pub fn detect_gpus_with(sysfs: &Path, nvidia: impl FnOnce(bool) -> NvidiaMemory) -> Vec<Gpu> {
    let mut gpus = Vec::new();
    let mut nvidia = Some(nvidia);
    let mut nvidia_vram: Option<NvidiaMemory> = None;
    let Ok(entries) = std::fs::read_dir(sysfs.join("class/drm")) else {
        return gpus;
    };
    let mut names = entries
        .flatten()
        .filter_map(|e| e.file_name().into_string().ok())
        .filter(|n| {
            n.strip_prefix("card")
                .is_some_and(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()))
        })
        .collect::<Vec<_>>();
    names.sort();
    for name in names {
        let device = sysfs.join("class/drm").join(&name).join("device");
        let read_mib = |file: &str| {
            std::fs::read_to_string(device.join(file))
                .ok()
                .and_then(|t| t.trim().parse::<u64>().ok())
                .map(|b| b / (1024 * 1024))
        };
        let uevent = std::fs::read_to_string(device.join("uevent")).unwrap_or_default();
        let field = |key: &str| {
            uevent
                .lines()
                .find_map(|l| l.strip_prefix(key))
                .unwrap_or_default()
                .to_owned()
        };
        let driver = field("DRIVER=");
        let slot = field("PCI_SLOT_NAME=");
        let gpu = match (driver.as_str(), read_mib("mem_info_vram_total")) {
            (_, Some(total)) => Gpu {
                name: format!("{driver} {slot}"),
                vram_total_mib: total,
                vram_used_mib: read_mib("mem_info_vram_used").unwrap_or(0),
                unified: total <= UNIFIED_CARVEOUT_MAX_MIB,
            },
            ("i915" | "xe", None) => Gpu {
                name: format!("{driver} {slot}"),
                vram_total_mib: 0,
                vram_used_mib: 0,
                unified: true,
            },
            ("nvidia", None) => {
                if nvidia_vram.is_none() {
                    let suspended = nvidia_all_suspended(sysfs);
                    nvidia_vram = Some(nvidia.take().map(|q| q(suspended)).unwrap_or_default());
                }
                let Some(&(total, used)) = normalize_pci_slot(&slot)
                    .and_then(|s| nvidia_vram.as_ref().and_then(|m| m.get(&s)))
                else {
                    continue;
                };
                // Discrete whatever its size: a small dedicated VRAM is
                // not a carve-out from system RAM.
                Gpu {
                    name: format!("{driver} {slot}"),
                    vram_total_mib: total,
                    vram_used_mib: used,
                    unified: false,
                }
            }
            _ => continue,
        };
        // One DRM device may have multiple card entries.
        if !gpus.iter().any(|g: &Gpu| g.name == gpu.name) {
            gpus.push(gpu);
        }
    }
    gpus
}

/// Every NVIDIA DRM device reports runtime PM status `suspended`.
fn nvidia_all_suspended(sysfs: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(sysfs.join("class/drm")) else {
        return false;
    };
    let mut any = false;
    for entry in entries.flatten() {
        let device = entry.path().join("device");
        let uevent = std::fs::read_to_string(device.join("uevent")).unwrap_or_default();
        if !uevent.lines().any(|l| l == "DRIVER=nvidia") {
            continue;
        }
        any = true;
        let status = std::fs::read_to_string(device.join("power/runtime_status"));
        if !status.is_ok_and(|s| s.trim() == "suspended") {
            return false;
        }
    }
    any
}

/// `MemTotal` and `MemAvailable` in MiB from `/proc/meminfo` text.
pub fn parse_meminfo(text: &str) -> Option<(u64, u64)> {
    let field = |name: &str| {
        text.lines()
            .find_map(|l| l.strip_prefix(name))?
            .split_whitespace()
            .next()?
            .parse::<u64>()
            .ok()
            .map(|kib| kib / 1024)
    };
    Some((field("MemTotal:")?, field("MemAvailable:")?))
}

impl Machine {
    /// The running machine.
    pub fn detect() -> Self {
        let (ram_total_mib, ram_available_mib) = std::fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|t| parse_meminfo(&t))
            .unwrap_or((0, 0));
        Self {
            ram_total_mib,
            ram_available_mib,
            gpus: detect_gpus(Path::new("/sys")),
        }
    }
}

/// The stored overrides.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Stored {
    /// Always 1.
    pub schema: u32,
    /// Bumped on every change.
    pub revision: u64,
    /// User cap, if changed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cap_mib: Option<u64>,
    /// User GPU budget, if changed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_cap_mib: Option<u64>,
    /// User idle grace, if changed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idle_unload_seconds: Option<u64>,
}

/// The effective values for a machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Effective {
    /// AI memory cap.
    pub cap_mib: u64,
    /// GPU budget.
    pub gpu_cap_mib: u64,
    /// Idle grace.
    pub idle_unload_seconds: u64,
}

impl Stored {
    /// Effective values, clamping a stored value that no longer fits the
    /// machine (for example after RAM was removed).
    pub fn effective(&self, machine: &Machine) -> Effective {
        let ram = machine.ram_total_mib;
        Effective {
            cap_mib: self
                .cap_mib
                .unwrap_or_else(|| default_cap_mib(ram))
                .clamp(MIN_CAP_MIB, safe_max_cap_mib(ram)),
            gpu_cap_mib: self
                .gpu_cap_mib
                .unwrap_or_else(|| default_gpu_cap_mib(&machine.gpus))
                .min(gpu_safe_max_mib(&machine.gpus)),
            idle_unload_seconds: self
                .idle_unload_seconds
                .unwrap_or(IDLE_DEFAULT_SECONDS)
                .clamp(*IDLE_RANGE.start(), *IDLE_RANGE.end()),
        }
    }

    /// The `GetMemoryPolicy` dictionary.
    pub fn describe(&self, machine: &Machine, used_mib: u64) -> Value {
        let e = self.effective(machine);
        let gpus = machine
            .gpus
            .iter()
            .map(|g| {
                json!({"name": g.name, "vram_total_mib": g.vram_total_mib,
                       "vram_free_mib": g.vram_total_mib.saturating_sub(g.vram_used_mib),
                       "unified": g.unified})
            })
            .collect::<Vec<_>>();
        json!({
            "revision": self.revision.to_string(),
            "cap_mib": e.cap_mib,
            "default_cap_mib": default_cap_mib(machine.ram_total_mib),
            "min_cap_mib": MIN_CAP_MIB,
            "safe_max_cap_mib": safe_max_cap_mib(machine.ram_total_mib),
            "ram_total_mib": machine.ram_total_mib,
            "ram_available_mib": machine.ram_available_mib,
            "gpus": gpus,
            "gpu_cap_mib": e.gpu_cap_mib,
            "gpu_safe_max_mib": gpu_safe_max_mib(&machine.gpus),
            "used_mib": used_mib,
            "idle_unload_seconds": e.idle_unload_seconds,
            "idle_unload_min": IDLE_RANGE.start(),
            "idle_unload_max": IDLE_RANGE.end(),
        })
    }

    /// Applies `SetMemoryPolicy(changes, revision)` and returns the new value.
    ///
    /// # Errors
    /// `Busy("stale-revision")`, or `InvalidInput` for an unknown key, a
    /// wrong type or a value out of range. Nothing changes on error.
    pub fn change(
        &self,
        changes: &Map<String, Value>,
        revision: &str,
        machine: &Machine,
    ) -> Result<Self, Failure> {
        if revision != self.revision.to_string() {
            return Err(Failure::new(ErrorName::Busy, "stale-revision"));
        }
        let invalid = |m: &str| Failure::new(ErrorName::InvalidInput, m);
        let mut next = self.clone();
        for (key, value) in changes {
            let v = value
                .as_u64()
                .ok_or_else(|| invalid("memory policy values are unsigned integers"))?;
            match key.as_str() {
                "cap_mib" => {
                    if !(MIN_CAP_MIB..=safe_max_cap_mib(machine.ram_total_mib)).contains(&v) {
                        return Err(invalid("cap_mib outside min_cap_mib..safe_max_cap_mib"));
                    }
                    next.cap_mib = Some(v);
                }
                "gpu_cap_mib" => {
                    if v > gpu_safe_max_mib(&machine.gpus) {
                        return Err(invalid("gpu_cap_mib above gpu_safe_max_mib"));
                    }
                    next.gpu_cap_mib = Some(v);
                }
                "idle_unload_seconds" => {
                    if !IDLE_RANGE.contains(&v) {
                        return Err(invalid("idle_unload_seconds outside 2..600"));
                    }
                    next.idle_unload_seconds = Some(v);
                }
                _ => return Err(invalid("unknown memory policy key")),
            }
        }
        next.schema = 1;
        next.revision = self.revision + 1;
        Ok(next)
    }
}

/// The policy file.
#[derive(Debug)]
pub struct Store {
    path: Option<PathBuf>,
    /// Current stored overrides.
    pub stored: Stored,
}

impl Store {
    /// Loads `path`, or starts from the defaults when it is missing. A
    /// corrupt or non-private file is ignored (logged) rather than trusted.
    pub fn open(path: Option<PathBuf>) -> Self {
        let stored = path
            .as_deref()
            .and_then(|p| match read_private(p) {
                Ok(Some(bytes)) => match serde_json::from_slice::<Stored>(&bytes) {
                    Ok(s) if s.schema == 1 => Some(s),
                    _ => {
                        eprintln!("inference: ignoring invalid AI memory policy");
                        None
                    }
                },
                Ok(None) => None,
                Err(e) => {
                    eprintln!("inference: ignoring AI memory policy: {e}");
                    None
                }
            })
            .unwrap_or_else(|| Stored {
                schema: 1,
                ..Stored::default()
            });
        Self { path, stored }
    }

    /// Replaces the stored value, writing it first.
    ///
    /// # Errors
    /// The file could not be written; the old value stays.
    pub fn replace(&mut self, next: Stored) -> std::io::Result<()> {
        if let Some(path) = &self.path {
            let body = serde_json::to_vec_pretty(&next).map_err(std::io::Error::other)?;
            write_private_atomic(path, &body)?;
        }
        self.stored = next;
        Ok(())
    }
}

/// Reads a private (0600, owned by us, single link) regular file.
#[allow(unsafe_code, reason = "Linux syscall ABI (getuid).")]
pub(crate) fn read_private(path: &Path) -> std::io::Result<Option<Vec<u8>>> {
    use std::{io::Read, os::unix::fs::MetadataExt, os::unix::fs::OpenOptionsExt};
    let file = match std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(path)
    {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    };
    let m = file.metadata()?;
    // SAFETY: getuid has no preconditions.
    let uid = unsafe { libc::getuid() };
    if !m.is_file() || m.uid() != uid || m.mode() & 0o077 != 0 || m.nlink() != 1 || m.len() > 65536
    {
        return Err(std::io::Error::other("not a private regular file"));
    }
    let mut body = Vec::new();
    file.take(65537).read_to_end(&mut body)?;
    Ok(Some(body))
}

/// Writes `body` to a 0600 temporary file beside `path`, syncs it and renames it over `path`.
pub(crate) fn write_private_atomic(path: &Path, body: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    let dir = path.parent().unwrap_or_else(|| Path::new("."));
    let mut tmp = tempfile::Builder::new()
        .prefix(".ai-tmp-")
        .tempfile_in(dir)?;
    tmp.write_all(body)?;
    tmp.as_file().sync_all()?;
    tmp.persist(path).map_err(|e| e.error)?;
    if let Ok(d) = std::fs::File::open(dir) {
        let _ = d.sync_all();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn machine(ram: u64) -> Machine {
        Machine {
            ram_total_mib: ram,
            ram_available_mib: ram / 2,
            gpus: Vec::new(),
        }
    }

    #[test]
    fn caps_follow_ram() {
        // Firmware reservations can leave MemTotal just below installed RAM.
        assert_eq!(default_cap_mib(7850), 2400);
        assert_eq!(safe_max_cap_mib(7850), 4710);
        assert_eq!(default_cap_mib(4096), 2400);
        // 4 GiB: 60% and RAM-3072 are both below the default; the default wins.
        assert_eq!(safe_max_cap_mib(3900), 2400);
        assert_eq!(default_cap_mib(15_800), 2400 + 8 * 256);
        assert_eq!(default_cap_mib(32_000), 6144);
        assert_eq!(default_cap_mib(64_000), 6144);
        assert_eq!(safe_max_cap_mib(15_800), 9480);
        assert_eq!(safe_max_cap_mib(64_000), 38_400);
    }

    #[test]
    fn gpu_budget_ignores_unified_gpus() {
        let mut gpus = vec![Gpu {
            name: "i915".into(),
            vram_total_mib: 0,
            vram_used_mib: 0,
            unified: true,
        }];
        assert_eq!(default_gpu_cap_mib(&gpus), 0);
        assert_eq!(gpu_safe_max_mib(&gpus), 0);
        gpus.push(Gpu {
            name: "amdgpu".into(),
            vram_total_mib: 8192,
            vram_used_mib: 1000,
            unified: false,
        });
        assert_eq!(default_gpu_cap_mib(&gpus), 4096);
        assert_eq!(gpu_safe_max_mib(&gpus), 6963);
    }

    #[test]
    fn changes_are_revisioned_and_bounded() {
        let m = machine(7850);
        let s = Stored {
            schema: 1,
            ..Stored::default()
        };
        assert_eq!(s.effective(&m).cap_mib, 2400);
        assert_eq!(s.effective(&m).idle_unload_seconds, 15);
        let change = |k: &str, v: Value| {
            let mut map = Map::new();
            map.insert(k.into(), v);
            map
        };
        let next = s
            .change(&change("cap_mib", json!(3000)), "0", &m)
            .expect("in range");
        assert_eq!(next.revision, 1);
        assert_eq!(next.effective(&m).cap_mib, 3000);
        let stale = next
            .change(&change("cap_mib", json!(2000)), "0", &m)
            .unwrap_err();
        assert_eq!(stale.error, ErrorName::Busy);
        assert_eq!(stale.message, "stale-revision");
        for (k, v) in [
            ("cap_mib", json!(1023)),
            ("cap_mib", json!(4711)),
            ("cap_mib", json!("2000")),
            ("gpu_cap_mib", json!(1)),
            ("idle_unload_seconds", json!(1)),
            ("idle_unload_seconds", json!(601)),
            ("other", json!(1)),
        ] {
            let e = next.change(&change(k, v), "1", &m).unwrap_err();
            assert_eq!(e.error, ErrorName::InvalidInput, "{k}");
        }
        let idle = next
            .change(&change("idle_unload_seconds", json!(2)), "1", &m)
            .expect("in range");
        assert_eq!(idle.effective(&m).idle_unload_seconds, 2);
        assert_eq!(next.effective(&machine(3900)).cap_mib, 2400);
    }

    #[test]
    fn store_round_trips_privately() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("ai-memory.json");
        let mut store = Store::open(Some(path.clone()));
        assert_eq!(store.stored.revision, 0);
        let m = machine(16_000);
        let mut changes = Map::new();
        changes.insert("cap_mib".into(), json!(5000));
        let next = store.stored.change(&changes, "0", &m).unwrap();
        store.replace(next).unwrap();
        let mode = std::fs::metadata(&path).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600);
        let again = Store::open(Some(path.clone()));
        assert_eq!(again.stored.cap_mib, Some(5000));
        assert_eq!(again.stored.revision, 1);
        let policy = again.stored.describe(&m, 12);
        assert_eq!(policy["revision"], "1");
        assert_eq!(policy["used_mib"], 12);
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        assert_eq!(Store::open(Some(path)).stored.cap_mib, None);
    }

    #[test]
    fn gpus_from_fake_sysfs() {
        let dir = tempfile::tempdir().unwrap();
        let card = |n: &str, uevent: &str, vram: Option<(u64, u64)>| {
            let d = dir.path().join("class/drm").join(n).join("device");
            std::fs::create_dir_all(&d).unwrap();
            std::fs::write(d.join("uevent"), uevent).unwrap();
            if let Some((t, u)) = vram {
                std::fs::write(d.join("mem_info_vram_total"), format!("{}\n", t << 20)).unwrap();
                std::fs::write(d.join("mem_info_vram_used"), format!("{}\n", u << 20)).unwrap();
            }
        };
        card("card0", "DRIVER=i915\nPCI_SLOT_NAME=0000:00:02.0\n", None);
        card(
            "card1",
            "DRIVER=amdgpu\nPCI_SLOT_NAME=0000:03:00.0\n",
            Some((8176, 300)),
        );
        card(
            "card2",
            "DRIVER=amdgpu\nPCI_SLOT_NAME=0000:07:00.0\n",
            Some((512, 100)),
        );
        card(
            "card3",
            "DRIVER=nouveau\nPCI_SLOT_NAME=0000:09:00.0\n",
            None,
        );
        std::fs::create_dir_all(dir.path().join("class/drm/card1-DP-1")).unwrap();
        let mut queried = false;
        let gpus = detect_gpus_with(dir.path(), |_| {
            queried = true;
            NvidiaMemory::new()
        });
        assert!(!queried, "no NVIDIA query without an NVIDIA device");
        assert_eq!(gpus.len(), 3, "{gpus:?}");
        assert!(gpus[0].unified && gpus[0].name.starts_with("i915"));
        assert!(!gpus[1].unified);
        assert_eq!(gpus[1].vram_total_mib, 8176);
        assert_eq!(gpus[1].vram_used_mib, 300);
        assert!(gpus[2].unified, "a 512 MiB carve-out is an APU");
    }

    fn nvidia_fixture(runtime_status: &str) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        let card = |n: &str, uevent: &str| {
            let d = dir.path().join("class/drm").join(n).join("device");
            std::fs::create_dir_all(d.join("power")).unwrap();
            std::fs::write(d.join("uevent"), uevent).unwrap();
            std::fs::write(d.join("power/runtime_status"), runtime_status).unwrap();
        };
        card("card0", "DRIVER=simple-framebuffer\n");
        card(
            "card1",
            "DRIVER=nvidia\nPCI_ID=10DE:1EB8\nPCI_SLOT_NAME=0000:00:1e.0\n",
        );
        dir
    }

    #[test]
    fn nvidia_smi_rows() {
        let text = "00000000:00:1E.0, 15360, 1\n00000000:65:00.0, [N/A], [N/A]\n\
                    00000001:02:00.0, 2048, 100\ngarbage\n";
        let memory = parse_nvidia_smi(text);
        assert_eq!(memory.len(), 2, "{memory:?}");
        assert_eq!(memory.get("0000:00:1e.0"), Some(&(15360, 1)));
        assert_eq!(memory.get("0001:02:00.0"), Some(&(2048, 100)));
    }

    #[test]
    fn nvidia_gpus_are_discrete_with_driver_reported_vram() {
        let dir = nvidia_fixture("active\n");
        let mut asked = Vec::new();
        let gpus = detect_gpus_with(dir.path(), |suspended| {
            asked.push(suspended);
            parse_nvidia_smi("00000000:00:1E.0, 15360, 1\n")
        });
        assert_eq!(asked, [false], "queried once, awake");
        assert_eq!(
            gpus,
            [Gpu {
                name: "nvidia 0000:00:1e.0".into(),
                vram_total_mib: 15360,
                vram_used_mib: 1,
                unified: false,
            }]
        );
        // Same margins as other dedicated GPUs: half by default, at most 85%.
        assert_eq!(default_gpu_cap_mib(&gpus), 7680);
        assert_eq!(gpu_safe_max_mib(&gpus), 13056);
        let m = Machine {
            ram_total_mib: 15_600,
            ram_available_mib: 12_000,
            gpus,
        };
        let s = Stored {
            schema: 1,
            ..Stored::default()
        };
        assert_eq!(s.effective(&m).gpu_cap_mib, 7680);
        let mut changes = Map::new();
        changes.insert("gpu_cap_mib".into(), json!(1024));
        let next = s.change(&changes, "0", &m).expect("in range");
        assert_eq!(next.effective(&m).gpu_cap_mib, 1024);
        changes.insert("gpu_cap_mib".into(), json!(13057));
        let e = next.change(&changes, "1", &m).unwrap_err();
        assert_eq!(e.error, ErrorName::InvalidInput);
        let policy = next.describe(&m, 0);
        assert_eq!(policy["gpus"][0]["vram_free_mib"], 15359);
        assert_eq!(policy["gpus"][0]["unified"], false);
    }

    #[test]
    fn nvidia_process_rows() {
        let text = "4242, 1162\n17, 300\n4242, 10\n42, 99\n[N/A], 5\n";
        assert_eq!(parse_nvidia_process_vram(text, 4242), Some(1172));
        assert_eq!(parse_nvidia_process_vram(text, 17), Some(300));
        assert_eq!(parse_nvidia_process_vram(text, 9), None);
        assert_eq!(parse_nvidia_process_vram("9, [N/A]\n9, 0\n", 9), None);
        assert_eq!(parse_nvidia_process_vram("", 9), None);
    }

    #[test]
    fn small_nvidia_vram_is_not_a_carve_out() {
        let dir = nvidia_fixture("active\n");
        let gpus = detect_gpus_with(dir.path(), |_| {
            parse_nvidia_smi("00000000:00:1E.0, 2048, 0\n")
        });
        assert!(!gpus[0].unified, "{gpus:?}");
        assert_eq!(default_gpu_cap_mib(&gpus), 1024);
    }

    #[test]
    fn nvidia_without_a_reading_is_not_listed() {
        let dir = nvidia_fixture("suspended\n");
        let mut asked = Vec::new();
        let gpus = detect_gpus_with(dir.path(), |suspended| {
            asked.push(suspended);
            NvidiaMemory::new()
        });
        assert_eq!(asked, [true], "a suspended GPU is reported as such");
        assert!(gpus.is_empty(), "{gpus:?}");
        assert_eq!(gpu_safe_max_mib(&gpus), 0);
    }

    #[test]
    fn meminfo() {
        let text = "MemTotal:        8038400 kB\nMemFree: 1 kB\nMemAvailable:    4000000 kB\n";
        assert_eq!(parse_meminfo(text), Some((7850, 3906)));
    }
}
