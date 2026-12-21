// SPDX-License-Identifier: MIT
//! Resource and model policy independent of the runtime implementation.
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::{collections::BTreeSet, fs, io::Read, os::unix::fs::MetadataExt, path::Path};

pub const BACKENDS: [&str; 5] = ["cpu", "vulkan", "sycl", "cuda", "rocm"];

pub fn get_u64(config: &Value, key: &str, default: u64) -> u64 {
    config.get(key).and_then(Value::as_u64).unwrap_or(default)
}
pub fn context(config: &Value) -> u64 {
    context_for_model(config, config["default_model"].as_str().unwrap_or_default())
}

/// The shortest and longest context a preference may ask for. A model's own
/// trained context can be shorter and then wins.
pub const MIN_CONTEXT: u64 = 4096;
pub const MAX_CONTEXT: u64 = 131_072;

pub(crate) const LARGE_WORKER_MIB: u64 = 9216;

pub(crate) fn is_optional(config: &Value, model: &str) -> bool {
    optional_profile(config, model).is_some()
}

pub(crate) fn optional_profile(
    config: &Value,
    model: &str,
) -> Option<crate::models::catalog::Variant> {
    crate::models::catalog::optional_variant(model, config["models"][model]["sha256"].as_str()?)
}

fn gpu_context_ceiling(variant: crate::models::catalog::Variant, machine: &crate::scheduler::memory_policy::Machine) -> u64 {
    let has_discrete = machine
        .gpus
        .iter()
        .any(|g| !g.unified && g.vram_total_mib >= variant.gpu_mib);
    if !has_discrete && machine.ram_total_mib > 0 && machine.ram_total_mib < 12 * 1024 {
        let unified_cap = if variant.bytes > 2_000_000_000 {
            16_384
        } else {
            32_768
        };
        return variant.gpu_context.min(unified_cap);
    }
    variant.gpu_context
}

pub(crate) fn context_for_model_on_backend(config: &Value, model: &str, backend: &str) -> u64 {
    if let Some(variant) = optional_profile(config, model) {
        if backend == "cpu" {
            return get_u64(config, "context", 8192).min(8192);
        }
        let machine = crate::scheduler::memory_policy::Machine::detect();
        let ceiling = gpu_context_ceiling(variant, &machine);
        return get_u64(config, "context", ceiling).min(ceiling);
    }
    let chosen = config["context"].as_u64().unwrap_or_else(|| {
        let budget = memory_mib(config);
        match (config["models"][model]["architecture"].as_str(), model) {
            (Some("lfm3"), _) | (_, "lfm3-vl-2b") if budget >= 1900.0 => 8192,
            (Some("minicpm"), _) | (_, "minicpm5-1b") if budget >= 1900.0 => 8192,
            _ if budget >= 1900.0 => 6144,
            _ => 4608,
        }
    });
    model_limits(config, model).map_or(chosen, |limits| chosen.min(limits.max_context))
}

pub(crate) fn context_for_model(config: &Value, model: &str) -> u64 {
    let backend = match config["backend"].as_str() {
        Some("cpu") => "cpu",
        Some(other) if other != "auto" => other,
        _ if config["processing_unit"].as_str() == Some("cpu") => "cpu",
        _ if BACKENDS
            .into_iter()
            .skip(1)
            .any(|gpu| config["runtimes"].get(gpu).is_some()) =>
        {
            "vulkan"
        }
        _ => "cpu",
    };
    context_for_model_on_backend(config, model, backend)
}

/// Capabilities detected from a registered text model's GGUF header, cached per file identity.
pub(crate) fn model_capabilities(
    config: &Value,
    model: &str,
) -> Option<crate::models::GgufCapabilities> {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    type Key = (std::path::PathBuf, u64, i64, i64);
    static CACHE: OnceLock<Mutex<HashMap<Key, Option<crate::models::GgufCapabilities>>>> =
        OnceLock::new();
    let path = Path::new(config["models"][model]["path"].as_str()?);
    let meta = fs::metadata(path).ok()?;
    let key = (
        path.to_path_buf(),
        meta.len(),
        meta.mtime(),
        meta.mtime_nsec(),
    );
    let cache = CACHE.get_or_init(Mutex::default);
    if let Some(caps) = cache.lock().ok()?.get(&key) {
        return caps.clone();
    }
    let caps = crate::models::gguf_capabilities(path);
    cache.lock().ok()?.insert(key, caps.clone());
    caps
}

/// Whether `model` can serve `/v1/embeddings` via `llama-server --embeddings`.
pub fn supports_embeddings(config: &Value, model: &str) -> bool {
    if kind(config, model) != "llm" {
        return false;
    }
    let item = &config["models"][model];
    if item["embeddings"] == json!(false) {
        return false;
    }
    item["embeddings"] == json!(true)
        || model_capabilities(config, model).is_some_and(|caps| caps.supports_embeddings)
}

/// Supported thinking-effort levels and default level for `model`, or `None`
/// when the model does not support toggleable reasoning (e.g. LFM3).
pub const REASONING_LEVELS: [&str; 4] = ["instant", "low", "medium", "high"];
pub const DEFAULT_REASONING_LEVEL: &str = "instant";

pub(crate) fn reasoning_levels(
    config: &Value,
    model: &str,
) -> Option<(&'static [&'static str], &'static str)> {
    let item = &config["models"][model];
    let arch = item["architecture"].as_str();
    if model == "lfm3-vl-2b" || arch == Some("lfm3") {
        return None;
    }
    let supported = optional_profile(config, model).is_some_and(|v| v.supports_reasoning)
        || item["supports_reasoning"] == json!(true)
        || model_capabilities(config, model).is_some_and(|c| c.supports_reasoning);
    supported.then_some((&REASONING_LEVELS, DEFAULT_REASONING_LEVEL))
}

/// A registered text model's trained context and cache cost, read once per file.
pub(crate) fn model_limits(config: &Value, model: &str) -> Option<crate::models::TextLimits> {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    type Key = (std::path::PathBuf, u64, i64, i64);
    static CACHE: OnceLock<Mutex<HashMap<Key, Option<crate::models::TextLimits>>>> =
        OnceLock::new();
    let path = Path::new(config["models"][model]["path"].as_str()?);
    let meta = fs::metadata(path).ok()?;
    let key = (
        path.to_path_buf(),
        meta.len(),
        meta.mtime(),
        meta.mtime_nsec(),
    );
    let cache = CACHE.get_or_init(Mutex::default);
    if let Some(limits) = cache.lock().ok()?.get(&key) {
        return *limits;
    }
    let limits = crate::models::text_limits(path);
    cache.lock().ok()?.insert(key, limits);
    limits
}

/// Whether a context preference is in the supported range.
pub fn valid_context(value: &Value) -> bool {
    value.is_null()
        || value
            .as_u64()
            .is_some_and(|context| (MIN_CONTEXT..=MAX_CONTEXT).contains(&context))
}
pub const MIN_MEMORY_MIB: u64 = 256;
pub const MAX_MEMORY_MIB: u64 = 4096;

fn total_memory_mib() -> Option<u64> {
    let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kib = meminfo
        .lines()
        .find_map(|line| line.strip_prefix("MemTotal:"))?;
    let kib: u64 = kib.split_whitespace().next()?.parse().ok()?;
    Some(kib / 1024)
}

pub fn default_memory_mib_for(total_mib: Option<u64>) -> u64 {
    if total_mib.is_some_and(|total| total >= 12 * 1024) {
        3072
    } else {
        1900
    }
}

pub fn default_memory_mib() -> u64 {
    default_memory_mib_for(total_memory_mib())
}

pub fn memory_mib(config: &Value) -> f64 {
    config
        .get("memory_mib")
        .and_then(Value::as_f64)
        .unwrap_or_else(|| default_memory_mib() as f64)
}

/// Python's `json.dumps(value, sort_keys=True)`: ", " and ": " separators and
/// ASCII escapes. Calibration receipts bind hardware with this exact encoding.
pub fn python_json(value: &Value) -> String {
    match value {
        Value::Object(map) => {
            let mut keys = map.keys().collect::<Vec<_>>();
            keys.sort();
            let items = keys
                .iter()
                .map(|k| {
                    format!(
                        "{}: {}",
                        python_json(&json!(k)),
                        python_json(&map[k.as_str()])
                    )
                })
                .collect::<Vec<_>>();
            format!("{{{}}}", items.join(", "))
        }
        Value::Array(items) => format!(
            "[{}]",
            items.iter().map(python_json).collect::<Vec<_>>().join(", ")
        ),
        other => String::from_utf8(enzimos_platform::json::canonical(other).unwrap_or_default())
            .unwrap_or_default(),
    }
}

pub fn fingerprint(hw: &Value) -> String {
    format!("{:x}", Sha256::digest(python_json(hw).as_bytes()))
}

pub fn file_sha256(path: &Path) -> std::io::Result<String> {
    let mut file = fs::File::open(path)?;
    let mut digest = Sha256::new();
    let mut chunk = vec![0u8; 1 << 20];
    loop {
        let n = file.read(&mut chunk)?;
        if n == 0 {
            return Ok(format!("{:x}", digest.finalize()));
        }
        digest.update(&chunk[..n]);
    }
}

/// File identity that changes with any write or metadata change; `ctime`
/// cannot be set back by the owner.
fn identity(path: &Path) -> std::io::Result<[i64; 7]> {
    let m = fs::symlink_metadata(path)?;
    Ok([
        m.dev() as i64,
        m.ino() as i64,
        m.len() as i64,
        m.mtime(),
        m.mtime_nsec(),
        m.ctime(),
        m.ctime_nsec(),
    ])
}

/// Whether `path` still has digest `sha`. A file whose identity matches an
/// earlier full check is not read again, so a service start does not hash
/// several gigabytes of models. Verified identities persist in the service
/// state directory when systemd provides one.
pub fn digest_matches(path: &Path, sha: &str) -> std::io::Result<bool> {
    use std::sync::Mutex;
    static CACHE: Mutex<Option<Map<String, Value>>> = Mutex::new(None);
    let store =
        std::env::var_os("STATE_DIRECTORY").map(|d| Path::new(&d).join("model-digests.json"));
    let key = path.to_string_lossy().into_owned();
    let before = identity(path)?;
    let entry = json!({"identity": before, "sha256": sha});
    {
        let mut cache = CACHE.lock().unwrap();
        let cache = cache.get_or_insert_with(|| {
            store
                .as_ref()
                .and_then(|p| fs::read(p).ok())
                .and_then(|d| serde_json::from_slice::<Map<String, Value>>(&d).ok())
                .unwrap_or_default()
        });
        if cache.get(&key) == Some(&entry) {
            return Ok(true);
        }
    }
    let matches = file_sha256(path)? == sha;
    if matches && identity(path)? == before {
        let mut cache = CACHE.lock().unwrap();
        let cache = cache.get_or_insert_with(Map::new);
        cache.insert(key, entry);
        if cache.len() > 64 {
            let first = cache.keys().next().cloned().unwrap_or_default();
            cache.remove(&first);
        }
        if let Some(store) = store {
            let temporary = store.with_extension(format!("{}.tmp", std::process::id()));
            if fs::write(&temporary, Value::Object(cache.clone()).to_string())
                .and_then(|()| fs::rename(&temporary, &store))
                .is_err()
            {
                let _ = fs::remove_file(&temporary);
            }
        }
    }
    Ok(matches)
}

#[allow(
    unsafe_code,
    reason = "Linux syscall ABI (CPU_ISSET, sched_getaffinity)."
)]
pub fn allowed_cpus() -> Vec<u32> {
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    if unsafe { libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) } != 0
    {
        return vec![0];
    }
    (0..libc::CPU_SETSIZE as u32)
        .filter(|c| unsafe { libc::CPU_ISSET(*c as usize, &set) })
        .collect()
}

fn siblings(cpu: u32) -> String {
    fs::read_to_string(format!(
        "/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
    ))
    .map_or_else(|_| cpu.to_string(), |s| s.trim().to_owned())
}

/// Use up to four distinct cores for automatic text inference, leaving one
/// physical core free. Explicit preferences retain their lower limits.
pub fn cpu_budget_with(
    available: &[u32],
    requested: Option<u64>,
    core_of: &dyn Fn(u32) -> String,
) -> Vec<u32> {
    ranked_cpus(available, requested, core_of, &|_| 0)
}

fn ranked_cpus(
    available: &[u32],
    requested: Option<u64>,
    core_of: &dyn Fn(u32) -> String,
    capacity: &dyn Fn(u32) -> u32,
) -> Vec<u32> {
    let mut available = available.to_vec();
    available.sort_by_cached_key(|&cpu| (capacity(cpu), cpu));
    // Automatic inference leaves one physical core for the desktop.
    let cores = available
        .iter()
        .map(|cpu| core_of(*cpu))
        .collect::<BTreeSet<_>>()
        .len();
    let count = requested.map_or(cores.saturating_sub(1).clamp(2, 4), |n| {
        n.clamp(1, 2) as usize
    });
    let mut chosen = Vec::new();
    let mut seen = BTreeSet::new();
    for cpu in available.iter().rev() {
        if seen.insert(core_of(*cpu)) {
            chosen.push(*cpu);
        }
        if chosen.len() == count {
            break;
        }
    }
    chosen.sort();
    chosen
}

pub fn cpu_budget(requested: Option<u64>) -> Vec<u32> {
    let allowed = allowed_cpus();
    if requested.is_some() {
        return cpu_budget_with(&allowed, requested, &siblings);
    }
    // CPU numbering alone can put every worker on efficiency cores.
    ranked_cpus(&allowed, requested, &siblings, &|cpu| {
        fs::read_to_string(format!("/sys/devices/system/cpu/cpu{cpu}/cpu_capacity"))
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or_default()
    })
}

#[allow(unsafe_code, reason = "Linux syscall ABI (uname).")]
pub fn hardware() -> Value {
    let mut devices = Vec::new();
    let mut nodes = fs::read_dir("/sys/class/drm")
        .map(|d| {
            d.flatten()
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .filter(|n| n.starts_with("renderD"))
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    nodes.sort();
    for node in nodes {
        let device = Path::new("/sys/class/drm").join(&node).join("device");
        let read = |f: &str| fs::read_to_string(device.join(f)).map(|s| s.trim().to_owned());
        if let (Ok(vendor), Ok(id), Ok(driver)) = (
            read("vendor"),
            read("device"),
            fs::canonicalize(device.join("driver")),
        ) {
            devices.push(json!({"render_node": format!("/dev/dri/{node}"), "vendor": vendor, "device": id, "driver": driver.file_name().map(|n| n.to_string_lossy().into_owned())}));
        }
    }
    let mut drivers = Map::new();
    for directory in ["/usr/lib", "/usr/lib/x86_64-linux-gnu"] {
        for name in [
            "libvulkan_intel.so",
            "libze_intel_gpu.so.1",
            "libigdrcl.so",
            "libcuda.so.1",
        ] {
            let path = Path::new(directory).join(name);
            if let (Ok(m), Ok(resolved)) = (fs::metadata(&path), fs::canonicalize(&path)) {
                drivers.insert(resolved.to_string_lossy().into_owned(), json!({"size": m.len(), "mtime_ns": m.mtime() * 1_000_000_000 + m.mtime_nsec()}));
            }
        }
    }
    let cpu_model = fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|t| {
            t.lines()
                .find(|l| l.starts_with("model name"))
                .and_then(|l| l.split_once(':'))
                .map(|(_, v)| v.trim().to_owned())
        })
        .unwrap_or_else(|| "unknown".into());
    let mut uname: libc::utsname = unsafe { std::mem::zeroed() };
    unsafe { libc::uname(&mut uname) };
    let release = unsafe { std::ffi::CStr::from_ptr(uname.release.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    json!({"cpu_model": cpu_model, "kernel_release": release, "driver_files": drivers, "allowed_cpus": allowed_cpus(), "worker_cpus": cpu_budget(None), "devices": devices})
}

pub(crate) fn file_identity(path: &Path) -> Option<Value> {
    let m = fs::metadata(path).ok()?;
    Some(json!([
        m.len(),
        m.mtime(),
        m.mtime_nsec(),
        m.ctime(),
        m.ctime_nsec()
    ]))
}

pub(crate) fn vulkan_driver_identity() -> Value {
    let mut files = Map::new();
    for dir in ["/usr/lib", "/usr/lib/x86_64-linux-gnu"] {
        for name in [
            "libvulkan_intel.so",
            "libvulkan_intel_hasvk.so",
            "libvulkan_radeon.so",
            "libvulkan_nouveau.so",
            "libGLX_nvidia.so.0",
            "libvulkan.so.1",
        ] {
            let path = Path::new(dir).join(name);
            if let Some(id) = file_identity(&path) {
                files.insert(path.to_string_lossy().into_owned(), id);
            }
        }
    }
    Value::Object(files)
}

fn alias(name: &str) -> bool {
    (1..=64).contains(&name.len())
        && name
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"_.-".contains(&c))
}

pub fn hex64(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}

pub fn validate(config: &Value, verify: bool) -> Result<(), String> {
    if config.get("schema") != Some(&json!(1)) {
        return Err("unsupported configuration schema".into());
    }
    if !valid_context(&config["context"]) {
        return Err("context outside supported policy".into());
    }
    if !(1..=3600).contains(&get_u64(config, "idle_seconds", 60)) {
        return Err("invalid idle interval".into());
    }
    if !(MIN_MEMORY_MIB as f64..=MAX_MEMORY_MIB as f64).contains(&memory_mib(config)) {
        return Err("memory budget outside supported policy".into());
    }
    if !matches!(config.get("cpu_threads"), None | Some(Value::Null))
        && !matches!(config["cpu_threads"].as_u64(), Some(1 | 2))
    {
        return Err("CPU thread override must be1 or2".into());
    }
    let runtimes = config["runtimes"].as_object().cloned().unwrap_or_default();
    for (name, item) in &runtimes {
        if !BACKENDS.contains(&name.as_str())
            || !item["server"]
                .as_str()
                .is_some_and(|s| Path::new(s).is_file())
        {
            return Err("invalid runtime".into());
        }
    }
    // An empty registry serves the catalog workers before any chat or speech
    // model is added; models need the CPU engine as their fallback.
    let models = config["models"]
        .as_object()
        .ok_or("explicit model registry required")?;
    if !models.is_empty() && !runtimes.contains_key("cpu") {
        return Err("CPU fallback required".into());
    }
    for (name, item) in models {
        if !alias(name) {
            return Err("invalid model alias".into());
        }
        let kind = item.get("kind").and_then(Value::as_str).unwrap_or("llm");
        if !["llm", "speech"].contains(&kind) {
            return Err("unsupported model kind".into());
        }
        // A sherpa-onnx speech model is a folder of files, each with a digest.
        if kind == "speech" && item.get("files").is_some() {
            crate::models::folder::validate(item, verify)?;
            continue;
        }
        if !matches!(
            item.get("architecture").and_then(Value::as_str),
            None | Some("whisper")
        ) && kind == "speech"
        {
            return Err("unsupported speech model architecture".into());
        }
        let path = Path::new(item["path"].as_str().unwrap_or_default());
        let regular = fs::symlink_metadata(path).is_ok_and(|m| m.is_file());
        if !path.is_absolute() || !regular {
            return Err("invalid model path".into());
        }
        let sha = item["sha256"].as_str().unwrap_or_default();
        if !hex64(sha) {
            return Err("model digest required".into());
        }
        if verify && !digest_matches(path, sha).map_err(|_| "invalid model path")? {
            return Err("model digest mismatch".into());
        }
    }
    if !valid_text_default(config, &config["default_model"]) {
        return Err("default text model invalid".into());
    }
    if let Some(speech) = config.get("default_speech_model")
        && !speech
            .as_str()
            .is_some_and(|m| models.contains_key(m) && kind(config, m) == "speech")
    {
        return Err("default speech model absent".into());
    }
    Ok(())
}

pub(crate) fn valid_text_default(config: &Value, default: &Value) -> bool {
    let Some(models) = config["models"].as_object() else {
        return false;
    };
    match default {
        Value::Null => !models
            .keys()
            .any(|id| kind(config, id) == "llm" && !is_optional(config, id)),
        Value::String(id) => models.contains_key(id) && kind(config, id) == "llm",
        _ => false,
    }
}

pub fn kind(config: &Value, model: &str) -> String {
    config["models"][model]
        .get("kind")
        .and_then(Value::as_str)
        .unwrap_or("llm")
        .to_owned()
}

/// Calibration rows that exactly match this model, runtime build, hardware and limits.
pub fn calibrated(
    config: &Value,
    model: &str,
    hw: &Value,
    allow_profiles: bool,
) -> Vec<(f64, String, Value)> {
    let item = &config["models"][model];
    let mut scores = Vec::new();
    for row in config["calibration"].as_array().into_iter().flatten() {
        let backend = row["backend"].as_str().unwrap_or_default();
        let Some(runtime) = config["runtimes"].get(backend) else {
            continue;
        };
        if row["hardware_sha256"] != fingerprint(hw).as_str()
            || row["model_sha256"] != item["sha256"]
        {
            continue;
        }
        if row.get("runtime_revision").unwrap_or(&Value::Null)
            != runtime.get("revision").unwrap_or(&Value::Null)
            || row.get("runtime_artifact_sha256").unwrap_or(&Value::Null)
                != runtime.get("artifact_sha256").unwrap_or(&Value::Null)
        {
            continue;
        }
        if let Some(expected) = row
            .get("runtime_server_sha256")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            && file_sha256(Path::new(runtime["server"].as_str().unwrap_or_default()))
                .ok()
                .as_deref()
                != Some(expected)
        {
            continue;
        }
        if row["context"] != context_for_model(config, model)
            || row["threads"] != hw["worker_cpus"].as_array().map_or(0, Vec::len)
        {
            continue;
        }
        let options = &item["backend_options"][backend];
        let profile = json!({"cache_type": row.get("cache_type").cloned().unwrap_or(json!("q8_0")), "repack": row.get("repack").cloned().unwrap_or(json!(true))});
        if !["q8_0", "f16"].contains(&profile["cache_type"].as_str().unwrap_or_default())
            || !profile["repack"].is_boolean()
        {
            continue;
        }
        let configured = (
            options.get("cache_type").cloned().unwrap_or(json!("q8_0")),
            options.get("repack").cloned().unwrap_or(json!(true)),
        );
        if !allow_profiles
            && (profile["cache_type"] != configured.0 || profile["repack"] != configured.1)
        {
            continue;
        }
        if row["correctness_pass"] != true
            || row
                .get("peak_total_mib")
                .and_then(Value::as_f64)
                .unwrap_or(99999.0)
                > memory_mib(config)
        {
            continue;
        }
        let Some(score) = row["estimated_request_seconds"]
            .as_f64()
            .filter(|s| *s > 0.0 && *s < 3600.0)
        else {
            continue;
        };
        scores.push((score, backend.to_owned(), profile));
    }
    scores
}

fn best(mut scores: Vec<(f64, String, Value)>) -> Option<(f64, String, Value)> {
    scores.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    scores.into_iter().next()
}

fn has_gpu_device(hw: &Value) -> bool {
    hw["devices"]
        .as_array()
        .is_some_and(|devices| {
            devices.iter().any(|dev| {
                dev["render_node"].as_str().is_some_and(|n| !n.is_empty())
                    && dev["driver"].as_str().is_some_and(|d| !d.is_empty())
            })
        })
}

/// Priority order for automatic GPU backend selection.
const GPU_PRIORITY: [&str; 4] = ["cuda", "rocm", "sycl", "vulkan"];

fn driver_supports_backend(hw: &Value, backend: &str) -> bool {
    hw["devices"].as_array().is_some_and(|devices| {
        devices.iter().any(|dev| {
            let driver = dev["driver"].as_str().unwrap_or_default();
            match backend {
                "cuda" => driver == "nvidia",
                "rocm" => driver == "amdgpu",
                "sycl" => matches!(driver, "xe" | "i915"),
                "vulkan" => matches!(driver, "nvidia" | "nouveau" | "amdgpu" | "radeon" | "xe" | "i915"),
                _ => false,
            }
        })
    })
}

fn uncalibrated_default(config: &Value, hw: &Value) -> String {
    if !has_gpu_device(hw) {
        return "cpu".into();
    }
    for backend in GPU_PRIORITY {
        if config["runtimes"].get(backend).is_some() && driver_supports_backend(hw, backend) {
            return backend.into();
        }
    }
    "cpu".into()
}

pub fn execution_plan(config: &Value, model: &str, hw: &Value) -> Result<Value, String> {
    let mut backend = config
        .get("backend")
        .and_then(Value::as_str)
        .unwrap_or("auto")
        .to_owned();
    match config["processing_unit"].as_str() {
        Some("cpu") if backend == "auto" => backend = "cpu".into(),
        Some("gpu") if matches!(backend.as_str(), "auto" | "cpu") => {
            if let Some(gpu) = GPU_PRIORITY
                .into_iter()
                .find(|gpu| config["runtimes"].get(gpu).is_some() && driver_supports_backend(hw, gpu))
                .or_else(|| {
                    GPU_PRIORITY
                        .into_iter()
                        .find(|gpu| config["runtimes"].get(gpu).is_some())
                })
            {
                backend = gpu.into();
            }
        }
        _ => {}
    }
    if backend == "auto"
        && let Some(device) = config["gpu_device"].as_str()
        && let Some(explicit) = BACKENDS
            .into_iter()
            .skip(1)
            .find(|b| runtime_device(b, device))
    {
        if config["runtimes"].get(explicit).is_some() {
            backend = explicit.into();
        } else {
            backend = "cpu".into();
        }
    }
    if backend == "auto" {
        if let Some((_, backend, profile)) = best(calibrated(config, model, hw, true)) {
            return Ok(
                json!({"backend": backend, "cache_type": profile["cache_type"], "repack": profile["repack"], "calibrated": true}),
            );
        }
        backend = uncalibrated_default(config, hw);
    }
    if config["runtimes"].get(&backend).is_none() {
        return Err("requested runtime not installed".into());
    }
    let options = &config["models"][model]["backend_options"][&backend];
    let default_repack = backend == "cpu";
    Ok(
        json!({"backend": backend, "cache_type": options.get("cache_type").cloned().unwrap_or(json!("q8_0")), "repack": options.get("repack").cloned().unwrap_or(json!(default_repack)), "calibrated": false}),
    )
}

pub fn server_command(
    config: &Value,
    model: &str,
    backend: &str,
    socket: &Path,
    profile: Option<&Value>,
    cpus: usize,
) -> Result<Vec<String>, String> {
    let runtime = &config["runtimes"][backend];
    let item = &config["models"][model];
    let options = profile.cloned().unwrap_or_else(|| {
        item["backend_options"]
            .get(backend)
            .cloned()
            .unwrap_or(json!({}))
    });
    let opt = optional_profile(config, model);
    let large_gpu = opt.is_some() && backend != "cpu";
    let gemma4_gpu = backend != "cpu"
        && (opt.is_some_and(|v| v.cpu_per_layer_embeddings)
            || item["architecture"].as_str() == Some("gemma4")
            || model_capabilities(config, model)
                .is_some_and(|caps| caps.architecture.as_deref() == Some("gemma4")));
    let cache = if large_gpu || opt.is_some() {
        "q8_0"
    } else {
        options
            .get("cache_type")
            .and_then(Value::as_str)
            .unwrap_or("q8_0")
    };
    if !["f16", "q8_0"].contains(&cache) {
        return Err("unqualified KV cache type".into());
    }
    let s = |v: &str| v.to_owned();
    let mut args = vec![
        s(runtime["server"].as_str().unwrap_or_default()),
        s("--model"),
        s(item["path"].as_str().unwrap_or_default()),
        s("--alias"),
        s(model),
        s("--host"),
        socket.to_string_lossy().into_owned(),
        s("--ctx-size"),
        context_for_model_on_backend(config, model, backend).to_string(),
        s("--parallel"),
        config
            .get("max_concurrent")
            .and_then(Value::as_u64)
            .map_or(1, |n| n.clamp(1, 8))
            .to_string(),
        s("--threads"),
        cpus.to_string(),
        s("--threads-batch"),
        cpus.to_string(),
        s("--threads-http"),
        s("2"),
        s("--poll"),
        s("0"),
        s("--poll-batch"),
        s("0"),
        s("--batch-size"),
        s(if large_gpu { "512" } else { "256" }),
        s("--ubatch-size"),
        if large_gpu {
            s("256")
        } else if options["ubatch_size"] == 32 {
            s("32")
        } else {
            s("128")
        },
        s("--cache-type-k"),
        s(cache),
        s("--cache-type-v"),
        s(cache),
        s("--flash-attn"),
        s("on"),
        s("--cache-ram"),
        s("0"),
        s("--no-webui"),
        s("--no-ui-mcp-proxy"),
        s("--jinja"),
        s("--min-p"),
        s("0"),
        s("--temp"),
        s("0.7"),
        s("--top-p"),
        s("0.95"),
        s("--fit"),
        s("off"),
        s("--n-gpu-layers"),
        if backend == "cpu" {
            s("0")
        } else if large_gpu {
            s("99")
        } else {
            runtime
                .get("gpu_layers")
                .and_then(Value::as_u64)
                .unwrap_or(99)
                .to_string()
        },
    ];
    if large_gpu && opt.is_some_and(|v| v.disable_ctx_checkpoints) {
        args.extend([s("--ctx-checkpoints"), s("0")]);
    }
    if gemma4_gpu {
        args.extend([s("--override-tensor"), s(r"per_layer_token_embd\.weight=CPU")]);
    }
    if large_gpu || options["load_mode"] == "none" {
        args.extend([s("--load-mode"), s("none")]);
    }
    if options.get("repack") == Some(&json!(false)) {
        args.push(s("--no-repack"));
    }
    // Without a chosen device the runtime picks its best GPU: a discrete card
    // ahead of an integrated one.
    let device = if backend == "cpu" {
        Some("none")
    } else {
        let chosen = config["gpu_device"].as_str();
        if chosen.is_some_and(|device| !valid_device_name(device)) {
            return Err("invalid GPU device".into());
        }
        // Each runtime names only its own devices, and an unknown name stops it.
        chosen
            .filter(|device| runtime_device(backend, device))
            .or_else(|| runtime.get("device").and_then(Value::as_str))
            .filter(|device| !device.is_empty())
    };
    let multi_gpu_split = backend != "cpu"
        && (config["multi_gpu_split"] == json!(true) || options["multi_gpu_split"] == json!(true));
    if multi_gpu_split {
        args.extend([s("--split-mode"), s("layer")]);
    }
    if item["embeddings"] == json!(true) || options["embeddings"] == json!(true) {
        args.extend([s("--embeddings"), s("--pooling"), s("mean")]);
    }
    // Never pass a single --device together with --split-mode layer.
    if !multi_gpu_split
        && let Some(device) = device
    {
        if !valid_device_name(device) {
            return Err("invalid GPU device".into());
        }
        args.extend([s("--device"), s(device)]);
    }
    Ok(args)
}

/// A runtime's device name, such as `Vulkan1`.
pub fn valid_device_name(name: &str) -> bool {
    (1..=32).contains(&name.len()) && name.bytes().all(|b| b.is_ascii_alphanumeric())
}

/// Whether `device` is one of `backend`'s own devices: llama.cpp names them
/// after the backend and an index, as in `Vulkan1` or `CUDA0`.
fn runtime_device(backend: &str, device: &str) -> bool {
    let prefix = if backend == "rocm" && device.len() > 3 && device[..3].eq_ignore_ascii_case("hip")
    {
        "hip"
    } else {
        backend
    };
    device.len() > prefix.len()
        && device.is_char_boundary(prefix.len())
        && device[..prefix.len()].eq_ignore_ascii_case(prefix)
        && device[prefix.len()..].bytes().all(|b| b.is_ascii_digit())
}

/// One graphics device a GPU runtime can use.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Gpu {
    pub runtime: String,
    pub id: String,
    pub name: String,
    pub memory_mib: u64,
}

/// Parses `llama-server --list-devices` output.
pub fn parse_devices(runtime: &str, output: &str) -> Vec<Gpu> {
    output
        .lines()
        .filter_map(|line| {
            let (id, rest) = line.trim().split_once(": ")?;
            if !valid_device_name(id) {
                return None;
            }
            let open = rest.rfind(" (")?;
            let memory = rest[open + 2..].split_once(" MiB")?.0.trim().parse().ok()?;
            Some(Gpu {
                runtime: runtime.to_owned(),
                id: id.to_owned(),
                name: rest[..open].trim().to_owned(),
                memory_mib: memory,
            })
        })
        .collect()
}

/// The graphics devices each installed GPU runtime reports.
pub fn list_gpus(config: &Value) -> Vec<Gpu> {
    let Some(runtimes) = config["runtimes"].as_object() else {
        return Vec::new();
    };
    runtimes
        .iter()
        .filter(|(name, _)| name.as_str() != "cpu")
        .filter_map(|(name, runtime)| {
            let server = runtime["server"].as_str()?;
            let output = std::process::Command::new(server)
                .arg("--list-devices")
                .stdin(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .output()
                .ok()?;
            Some(parse_devices(
                name,
                &String::from_utf8_lossy(&output.stdout),
            ))
        })
        .flatten()
        .collect()
}

const RESERVED: [&str; 14] = [
    "id_slot",
    "slot_id",
    "save_prompt",
    "prompt_cache",
    "n_keep",
    "n_ctx",
    "timings_per_token",
    "lora",
    "max_completion_tokens",
    "n",
    "best_of",
    "n_probs",
    "logprobs",
    "response_fields",
];

/// Bound a text request: known endpoint and model, 1–512 output tokens, no
/// prompt-cache writes or slot overrides, thinking off by default.
pub fn check_request(
    path: &str,
    body: &mut Map<String, Value>,
    config: &Value,
) -> Result<String, String> {
    if ![
        "/v1/chat/completions",
        "/v1/embeddings",
        "/completion",
        "/tokenize",
        "/v1/models/warmup",
    ]
    .contains(&path)
    {
        return Err("unsupported endpoint".into());
    }
    let model = body
        .get("model")
        .cloned()
        .unwrap_or_else(|| config["default_model"].clone());
    let model = model
        .as_str()
        .filter(|m| config["models"].get(*m).is_some() && kind(config, m) == "llm")
        .ok_or("unknown text model")?
        .to_owned();
    if path == "/v1/embeddings" {
        if !supports_embeddings(config, &model) {
            return Err(format!("model {model} does not support embeddings"));
        }
        let valid_input = match body.get("input") {
            Some(Value::String(s)) => !s.is_empty(),
            Some(Value::Array(arr)) => !arr.is_empty(),
            _ => false,
        };
        if !valid_input {
            return Err("input required".into());
        }
        if RESERVED.iter().any(|k| body.contains_key(*k)) {
            return Err("request contains a reserved runtime option".into());
        }
        return Ok(model);
    }
    if !matches!(path, "/tokenize" | "/v1/models/warmup") {
        if path == "/v1/chat/completions" && body.contains_key("n_predict") {
            return Err("native output override is reserved".into());
        }
        let effort = match body.remove("reasoning_effort") {
            None | Some(Value::Null) => None,
            Some(Value::String(level))
                if REASONING_LEVELS.contains(&level.as_str()) =>
            {
                Some(level)
            }
            Some(_) => return Err("unsupported reasoning effort".into()),
        };
        if effort.is_some() && reasoning_levels(config, &model).is_none() {
            return Err(format!("model {model} does not support reasoning effort"));
        }
        let thinking = matches!(effort.as_deref(), Some("low" | "medium" | "high"));
        let max_output = if thinking { 4096 } else { 512 };
        let default_output = match effort.as_deref() {
            Some("high") => 3072,
            Some("low" | "medium") => 2048,
            _ => 256,
        };
        let key = if path == "/completion" {
            "n_predict"
        } else {
            "max_tokens"
        };
        let count = body.get(key).cloned().unwrap_or(json!(default_output));
        if !count
            .as_u64()
            .is_some_and(|c| count.is_u64() && (1..=max_output).contains(&c))
        {
            return Err(format!("output limit is 1–{max_output} tokens"));
        }
        body.insert(key.into(), count);
        if path == "/v1/chat/completions" && !body.get("messages").is_some_and(Value::is_array) {
            return Err("messages required".into());
        }
        if path == "/completion"
            && !body
                .get("prompt")
                .is_some_and(|p| p.is_string() || p.is_array())
        {
            return Err("prompt required".into());
        }
        body.insert("cache_prompt".into(), json!(false));
        if RESERVED.iter().any(|k| body.contains_key(*k)) {
            return Err("request contains a reserved runtime option".into());
        }
        match effort.as_deref() {
            Some("instant") => {
                body.insert(
                    "chat_template_kwargs".into(),
                    json!({"enable_thinking": false}),
                );
                body.insert("reasoning_budget_tokens".into(), json!(0));
            }
            Some("low") => {
                body.insert(
                    "chat_template_kwargs".into(),
                    json!({"enable_thinking": true}),
                );
                body.insert("reasoning_budget_tokens".into(), json!(256));
            }
            Some("medium") => {
                body.insert(
                    "chat_template_kwargs".into(),
                    json!({"enable_thinking": true}),
                );
                body.insert("reasoning_budget_tokens".into(), json!(1024));
            }
            Some("high") => {
                body.insert(
                    "chat_template_kwargs".into(),
                    json!({"enable_thinking": true}),
                );
                body.insert("reasoning_budget_tokens".into(), json!(2048));
            }
            _ => {
                body.entry("chat_template_kwargs")
                    .or_insert(json!({"enable_thinking": false}));
            }
        }
    }
    body.insert("model".into(), json!(model));
    Ok(model)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    pub(crate) fn fixture(dir: &Path) -> Value {
        let model = dir.join("model.gguf");
        fs::write(&model, b"weights").unwrap();
        let server = dir.join("llama-server");
        fs::write(&server, "#!/bin/sh\n").unwrap();
        fs::set_permissions(&server, fs::Permissions::from_mode(0o755)).unwrap();
        json!({"schema": 1, "default_model": "m", "runtimes": {"cpu": {"server": server, "revision": "r1", "artifact_sha256": "a".repeat(64)}},
               "models": {"m": {"path": model, "sha256": file_sha256(&model).unwrap()}}})
    }

    #[test]
    fn large_profile_is_bound_to_the_catalog_digest() {
        use crate::models::catalog::{QWEN_ID, QWEN_SHA};
        let mut config = json!({"models": {}, "runtimes": {"vulkan": {"server": "server"}}});
        config["models"][QWEN_ID] = json!({"sha256": QWEN_SHA, "path":"weights.gguf"});
        assert!(valid_text_default(&config, &Value::Null));
        let args = server_command(
            &config,
            QWEN_ID,
            "vulkan",
            Path::new("engine.sock"),
            None,
            2,
        )
        .unwrap();
        for pair in [
            ["--ctx-size", "65536"],
            ["--parallel", "1"],
            ["--batch-size", "512"],
            ["--ubatch-size", "256"],
            ["--flash-attn", "on"],
            ["--n-gpu-layers", "99"],
            ["--cache-type-k", "q8_0"],
            ["--cache-type-v", "q8_0"],
        ] {
            assert!(args.windows(2).any(|a| a == pair));
        }
        assert!(args.iter().any(|a| a == "--jinja"));
        assert!(args.windows(2).any(|a| a == ["--ctx-checkpoints", "0"]));
        use crate::models::catalog::{GEMMA_4_E4B_ID, GEMMA_4_E4B_SHA, IQ_ID, IQ_SHA};
        config["models"][IQ_ID] = json!({"sha256": IQ_SHA, "path":"small.gguf"});
        let iq = server_command(&config, IQ_ID, "cuda", Path::new("engine.sock"), None, 2).unwrap();
        assert!(iq.windows(2).any(|a| a == ["--ctx-size", "65536"]));
        assert!(!iq.iter().any(|a| a == "--ctx-checkpoints"));
        config["models"][GEMMA_4_E4B_ID] = json!({"sha256": GEMMA_4_E4B_SHA, "path":"gemma.gguf"});
        let gemma_gpu = server_command(&config, GEMMA_4_E4B_ID, "vulkan", Path::new("engine.sock"), None, 2).unwrap();
        assert!(gemma_gpu.windows(2).any(|a| a == ["--override-tensor", r"per_layer_token_embd\.weight=CPU"]));
        let gemma_cpu = server_command(&config, GEMMA_4_E4B_ID, "cpu", Path::new("engine.sock"), None, 2).unwrap();
        assert!(!gemma_cpu.iter().any(|a| a == "--override-tensor"));
        config["models"][QWEN_ID]["sha256"] = json!("0".repeat(64));
        assert_ne!(context_for_model(&config, QWEN_ID), 65536);
    }

    #[test]
    fn reasoning_effort_maps_per_request_without_reloading() {
        let dir = tempfile::tempdir().unwrap();
        let mut config = fixture(dir.path());
        // Non-reasoning model must reject reasoning_effort
        assert!(reasoning_levels(&config, "m").is_none());
        let mut rejected = json!({"messages": [], "reasoning_effort": "low"})
            .as_object()
            .unwrap()
            .clone();
        let err = check_request("/v1/chat/completions", &mut rejected, &config).unwrap_err();
        assert!(err.contains("does not support reasoning effort"), "{err}");

        // LFM3 never supports reasoning effort even if flagged
        config["models"]["lfm3-vl-2b"] = json!({
            "path": config["models"]["m"]["path"],
            "sha256": config["models"]["m"]["sha256"],
            "architecture": "lfm3",
            "supports_reasoning": true,
        });
        assert!(reasoning_levels(&config, "lfm3-vl-2b").is_none());
        let mut lfm_req = json!({"model": "lfm3-vl-2b", "messages": [], "reasoning_effort": "medium"})
            .as_object()
            .unwrap()
            .clone();
        assert!(check_request("/v1/chat/completions", &mut lfm_req, &config).is_err());

        // Reasoning-capable model maps effort per request and enforces max_tokens bounds
        config["models"]["m"]["supports_reasoning"] = json!(true);
        assert_eq!(
            reasoning_levels(&config, "m"),
            Some((REASONING_LEVELS.as_slice(), DEFAULT_REASONING_LEVEL))
        );
        for (level, thinking, budget, default_max, ceiling) in [
            ("instant", false, 0, 256, 512),
            ("low", true, 256, 2048, 4096),
            ("medium", true, 1024, 2048, 4096),
            ("high", true, 2048, 3072, 4096),
        ] {
            let mut body = json!({"messages": [], "reasoning_effort": level})
                .as_object()
                .unwrap()
                .clone();
            check_request("/v1/chat/completions", &mut body, &config).unwrap();
            assert!(body.get("reasoning_effort").is_none());
            assert_eq!(body["chat_template_kwargs"]["enable_thinking"], thinking);
            assert_eq!(body["reasoning_budget_tokens"], budget);
            assert_eq!(body["max_tokens"], default_max);

            let mut at_max = json!({"messages": [], "reasoning_effort": level, "max_tokens": ceiling})
                .as_object()
                .unwrap()
                .clone();
            check_request("/v1/chat/completions", &mut at_max, &config).unwrap();

            let mut over_max = json!({"messages": [], "reasoning_effort": level, "max_tokens": ceiling + 1})
                .as_object()
                .unwrap()
                .clone();
            assert!(check_request("/v1/chat/completions", &mut over_max, &config).is_err());
        }
        let mut bad = json!({"messages": [], "reasoning_effort": "turbo"})
            .as_object()
            .unwrap()
            .clone();
        assert!(check_request("/v1/chat/completions", &mut bad, &config).is_err());
    }

    #[test]
    fn context_for_model_reflects_backend_and_unified_ram() {
        use crate::models::catalog::{QWEN_2B_ID, QWEN_2B_SHA, QWEN_4B_ID, QWEN_4B_SHA};
        use crate::scheduler::memory_policy::{Gpu as MemGpu, Machine};
        let mut config = json!({
            "models": {},
            "runtimes": {"cpu": {"server": "cpu-srv"}}
        });
        config["models"][QWEN_4B_ID] = json!({"sha256": QWEN_4B_SHA, "path": "q4.gguf"});
        config["models"][QWEN_2B_ID] = json!({"sha256": QWEN_2B_SHA, "path": "q2.gguf"});
        // CPU-only config reports 8192, not 65536
        assert_eq!(context_for_model(&config, QWEN_4B_ID), 8192);
        assert_eq!(context_for_model_on_backend(&config, QWEN_4B_ID, "cpu"), 8192);
        // Unified 8 GB machine caps GPU context to 16K for 4B and 32K for 2B
        let m8 = Machine {
            ram_total_mib: 8 * 1024,
            ram_available_mib: 5 * 1024,
            gpus: vec![MemGpu { name: "i915".into(), unified: true, vram_total_mib: 0, vram_used_mib: 0 }],
        };
        let v4 = optional_profile(&config, QWEN_4B_ID).unwrap();
        let v2 = optional_profile(&config, QWEN_2B_ID).unwrap();
        assert_eq!(gpu_context_ceiling(v4, &m8), 16_384);
        assert_eq!(gpu_context_ceiling(v2, &m8), 32_768);
        // 16 GB machine keeps full 65536
        let m16 = Machine {
            ram_total_mib: 15 * 1024,
            ram_available_mib: 11 * 1024,
            gpus: vec![MemGpu { name: "xe".into(), unified: true, vram_total_mib: 0, vram_used_mib: 0 }],
        };
        assert_eq!(gpu_context_ceiling(v4, &m16), 65_536);
    }

    #[test]
    fn digest_tampering_and_bad_paths_refused() {
        let dir = tempfile::tempdir().unwrap();
        let config = fixture(dir.path());
        validate(&config, true).unwrap();
        fs::write(dir.path().join("model.gguf"), b"other").unwrap();
        assert_eq!(
            validate(&config, true).unwrap_err(),
            "model digest mismatch"
        );
        let mut relative = config.clone();
        relative["models"]["m"]["path"] = json!("model.gguf");
        assert_eq!(
            validate(&relative, false).unwrap_err(),
            "invalid model path"
        );
        let mut no_cpu = config.clone();
        no_cpu["runtimes"] = json!({});
        assert_eq!(
            validate(&no_cpu, false).unwrap_err(),
            "CPU fallback required"
        );
        let mut big = config;
        big["memory_mib"] = json!(MAX_MEMORY_MIB + 1);
        assert_eq!(
            validate(&big, false).unwrap_err(),
            "memory budget outside supported policy"
        );
    }

    #[test]
    fn automatic_threads_prefer_capacity_without_duplicating_cores() {
        let cpus = [0, 1, 2, 3, 4, 5, 6, 7];
        let cores = |c: u32| (if c == 1 { 0 } else { c }).to_string();
        let capacity = |c| if c < 5 { 1024 } else { 696 };
        assert_eq!(ranked_cpus(&cpus, None, &cores, &capacity), [1, 2, 3, 4]);
    }

    #[test]
    fn cpu_caps_avoid_smt_siblings() {
        let core = |c: u32| (c / 2).to_string();
        assert_eq!(
            cpu_budget_with(&(0..16).collect::<Vec<_>>(), None, &core),
            [9, 11, 13, 15]
        );
        assert_eq!(
            cpu_budget_with(&(0..8).collect::<Vec<_>>(), Some(2), &core),
            [5, 7]
        );
        assert_eq!(
            cpu_budget_with(&(0..8).collect::<Vec<_>>(), None, &core),
            [3, 5, 7]
        );
        assert_eq!(cpu_budget_with(&[0, 1], None, &core), [1]);
        assert_eq!(cpu_budget_with(&[0, 2], None, &core), [0, 2]);
        assert_eq!(
            cpu_budget_with(&(0..16).collect::<Vec<_>>(), Some(1), &core),
            [15]
        );
    }

    #[test]
    fn output_limits_and_reserved_options() {
        let dir = tempfile::tempdir().unwrap();
        let config = fixture(dir.path());
        let mut body = json!({"messages": []}).as_object().unwrap().clone();
        assert_eq!(
            check_request("/v1/chat/completions", &mut body, &config).unwrap(),
            "m"
        );
        assert_eq!(
            (body["max_tokens"].as_u64(), body["cache_prompt"].as_bool()),
            (Some(256), Some(false))
        );
        assert_eq!(
            body["chat_template_kwargs"],
            json!({"enable_thinking": false})
        );
        for bad in [
            json!({"messages": [], "max_tokens": 513}),
            json!({"messages": [], "n_predict": 5}),
            json!({"messages": [], "slot_id": 0}),
            json!({"model": "x", "messages": []}),
        ] {
            assert!(
                check_request(
                    "/v1/chat/completions",
                    &mut bad.as_object().unwrap().clone(),
                    &config
                )
                .is_err(),
                "{bad}"
            );
        }
        assert!(
            check_request(
                "/completion",
                &mut json!({"prompt": [1, 2]}).as_object().unwrap().clone(),
                &config
            )
            .is_ok()
        );
        assert!(check_request("/props", &mut Map::new(), &config).is_err());
    }

    #[test]
    fn calibration_is_bound_to_exact_inputs_and_memory() {
        let dir = tempfile::tempdir().unwrap();
        let mut config = fixture(dir.path());
        config["memory_mib"] = json!(1900);
        config["runtimes"]["vulkan"] = json!({"server": config["runtimes"]["cpu"]["server"], "revision": "v1", "device": "Vulkan0"});
        let hw = json!({"cpu_model": "x", "worker_cpus": [2, 3]});
        let row = json!({"backend": "vulkan", "hardware_sha256": fingerprint(&hw), "model_sha256": config["models"]["m"]["sha256"], "runtime_revision": "v1",
            "context": context(&config), "threads": 2, "correctness_pass": true, "peak_total_mib": 1500, "estimated_request_seconds": 4.0});
        config["calibration"] = json!([row]);
        assert_eq!(
            execution_plan(&config, "m", &hw).unwrap()["backend"],
            "vulkan"
        );
        config["calibration"][0]["peak_total_mib"] = json!(1950);
        assert_eq!(execution_plan(&config, "m", &hw).unwrap()["backend"], "cpu");
        config["calibration"][0]["peak_total_mib"] = json!(1500);
        config["calibration"][0]["runtime_revision"] = json!("v0");
        assert_eq!(execution_plan(&config, "m", &hw).unwrap()["backend"], "cpu");
        assert_eq!(
            execution_plan(&json!({"backend": "cuda", "runtimes": {}}), "m", &hw).unwrap_err(),
            "requested runtime not installed"
        );
    }

    #[test]
    fn uncalibrated_auto_prefers_gpu_when_hardware_and_runtime_exist() {
        let dir = tempfile::tempdir().unwrap();
        let mut config = fixture(dir.path());
        config["memory_mib"] = json!(1900);
        config["runtimes"]["vulkan"] = json!({"server": config["runtimes"]["cpu"]["server"], "revision": "v1", "device": "Vulkan0"});

        // No GPU devices probed -> CPU.
        let cpu_only = json!({"cpu_model": "x", "worker_cpus": [0, 1], "devices": []});
        assert_eq!(execution_plan(&config, "m", &cpu_only).unwrap()["backend"], "cpu");

        // Intel iGPU probed with no calibration rows -> GPU (vulkan fallback before OpenVINO).
        let intel_gpu = json!({"cpu_model": "x", "worker_cpus": [0, 1], "devices": [
            {"render_node": "/dev/dri/renderD128", "vendor": "0x8086", "device": "0xb080", "driver": "xe"}
        ]});
        let plan = execution_plan(&config, "m", &intel_gpu).unwrap();
        assert_eq!(plan["backend"], "vulkan");
        assert_eq!(plan["calibrated"], false);

        // Calibration rows choose the fastest measured backend.
        let fast_cpu = json!({"backend": "cpu", "hardware_sha256": fingerprint(&intel_gpu), "model_sha256": config["models"]["m"]["sha256"],
            "runtime_revision": config["runtimes"]["cpu"]["revision"], "runtime_artifact_sha256": config["runtimes"]["cpu"]["artifact_sha256"],
            "context": context(&config), "threads": 2, "correctness_pass": true, "peak_total_mib": 1200, "estimated_request_seconds": 2.0});
        let slow_vk = json!({"backend": "vulkan", "hardware_sha256": fingerprint(&intel_gpu), "model_sha256": config["models"]["m"]["sha256"], "runtime_revision": "v1",
            "context": context(&config), "threads": 2, "correctness_pass": true, "peak_total_mib": 1400, "estimated_request_seconds": 5.0});
        config["calibration"] = json!([slow_vk, fast_cpu]);
        let calibrated_plan = execution_plan(&config, "m", &intel_gpu).unwrap();
        assert_eq!(calibrated_plan["backend"], "cpu");
        assert_eq!(calibrated_plan["calibrated"], true);

        // Stale calibration (runtime bumped) falls back to the GPU prior instead of CPU.
        config["calibration"][0]["runtime_revision"] = json!("old");
        config["calibration"][1]["runtime_revision"] = json!("old");
        let stale_plan = execution_plan(&config, "m", &intel_gpu).unwrap();
        assert_eq!(stale_plan["backend"], "vulkan");
        assert_eq!(stale_plan["calibrated"], false);

        // Non-Intel GPU (AMD) with Vulkan runtime gets Vulkan prior only (never SYCL/CUDA),
        // and without Vulkan stays CPU.
        let amd_gpu = json!({"cpu_model": "y", "worker_cpus": [0, 1], "devices": [
            {"render_node": "/dev/dri/renderD128", "vendor": "0x1002", "device": "0x150e", "driver": "amdgpu"}
        ]});
        assert_eq!(execution_plan(&config, "m", &amd_gpu).unwrap()["backend"], "vulkan");
        config["runtimes"].as_object_mut().unwrap().remove("vulkan");
        config["runtimes"]["cuda"] = json!({"server": config["runtimes"]["cpu"]["server"], "revision": "c1"});
        config["runtimes"]["sycl"] = json!({"server": config["runtimes"]["cpu"]["server"], "revision": "s1"});
        assert_eq!(execution_plan(&config, "m", &amd_gpu).unwrap()["backend"], "cpu");
        assert_eq!(execution_plan(&config, "m", &intel_gpu).unwrap()["backend"], "sycl");

        // NVIDIA prefers CUDA and AMD prefers ROCm over Vulkan when installed.
        let nvidia_gpu = json!({"cpu_model": "z", "worker_cpus": [0, 1], "devices": [
            {"render_node": "/dev/dri/renderD128", "vendor": "0x10de", "device": "0x1eb8", "driver": "nvidia"}
        ]});
        config["runtimes"]["vulkan"] = json!({"server": config["runtimes"]["cpu"]["server"], "revision": "v1"});
        config["runtimes"]["rocm"] = json!({"server": config["runtimes"]["cpu"]["server"], "revision": "r1"});
        assert_eq!(execution_plan(&config, "m", &nvidia_gpu).unwrap()["backend"], "cuda");
        assert_eq!(execution_plan(&config, "m", &amd_gpu).unwrap()["backend"], "rocm");

        // Shared memory budget policy: 8 GiB hosts keep 1900 MiB, >= 12 GiB hosts get 3072 MiB,
        // and validation accepts up to MAX_MEMORY_MIB (4096 MiB).
        assert_eq!(default_memory_mib_for(Some(8192)), 1900);
        assert_eq!(default_memory_mib_for(Some(16384)), 3072);
        config["memory_mib"] = json!(3072);
        assert!(validate(&config, false).is_ok());
        config["memory_mib"] = json!(5120);
        assert!(validate(&config, false).is_err());
    }

    #[test]
    fn server_command_parallel_split_mode_rocm_and_embeddings() {
        let dir = tempfile::tempdir().unwrap();
        let mut config = fixture(dir.path());
        config["runtimes"]["cuda"] = json!({"server": config["runtimes"]["cpu"]["server"], "device": "CUDA0"});
        config["runtimes"]["rocm"] = json!({"server": config["runtimes"]["cpu"]["server"]});
        config["max_concurrent"] = json!(4);
        config["multi_gpu_split"] = json!(true);
        config["models"]["m"]["embeddings"] = json!(true);

        let args = server_command(&config, "m", "cuda", &dir.path().join("s.sock"), None, 4).unwrap();
        let p_idx = args.iter().position(|a| a == "--parallel").unwrap();
        assert_eq!(args[p_idx + 1], "4", "--parallel honors max_concurrent");
        assert!(args.windows(2).any(|w| w == ["--split-mode", "layer"]), "split mode set");
        assert!(!args.iter().any(|a| a == "--device"), "--device omitted when --split-mode layer is active");
        assert!(args.iter().any(|a| a == "--embeddings"), "--embeddings passed for embedding model");

        assert!(runtime_device("rocm", "ROCm0"), "ROCm0 matches rocm");
        assert!(runtime_device("rocm", "HIP0"), "HIP0 matches rocm");
        assert!(!runtime_device("rocm", "CUDA0"), "CUDA0 does not match rocm");

        let mut emb = json!({"model": "m", "input": "hello"}).as_object().unwrap().clone();
        assert_eq!(check_request("/v1/embeddings", &mut emb, &config).unwrap(), "m");
        let mut empty_emb = json!({"model": "m", "input": ""}).as_object().unwrap().clone();
        assert!(check_request("/v1/embeddings", &mut empty_emb, &config).is_err());

        // A model that does not support embeddings gets a clear rejection.
        config["models"]["m"]["embeddings"] = json!(false);
        let mut non_emb = json!({"model": "m", "input": "hello"}).as_object().unwrap().clone();
        let err = check_request("/v1/embeddings", &mut non_emb, &config).unwrap_err();
        assert!(err.contains("does not support embeddings"), "got: {err}");
    }
}
