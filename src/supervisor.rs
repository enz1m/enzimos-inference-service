// SPDX-License-Identifier: MIT
//! On-demand per-user native inference supervisor, private Unix HTTP only.
use crate::{
    http,
    policy::{self, check_request, cpu_budget, execution_plan, server_command},
    preferences::{self, Preferences},
};
use base64::Engine as _;
use serde_json::{Map, Value, json};
use std::{
    path::{Path, PathBuf},
    process::Stdio,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{UnixListener, UnixStream, unix::OwnedWriteHalf},
    process::{Child, Command},
};

#[derive(Debug)]
pub enum Failure {
    Bad(String),
    Conflict(String),
    Unavailable(String),
    /// A model load failure with a public, machine-readable code.
    ModelLoad(&'static str),
    Closed,
}
const MEMORY_BUDGET_EXCEEDED: &str = "model exceeded the configured RAM budget";

fn inference_failure(failure: Option<String>, fallback: &str) -> Failure {
    match failure.as_deref() {
        Some(MEMORY_BUDGET_EXCEEDED) => Failure::ModelLoad("model-out-of-memory"),
        Some(message) => unavailable(message),
        None => unavailable(fallback),
    }
}

fn control_failure(error: Failure) -> enzimos_ai_ipc::Failure {
    use enzimos_ai_ipc::{ErrorName, Failure as ControlFailure};
    match error {
        Failure::Bad(message) => ControlFailure::new(ErrorName::InvalidInput, message),
        Failure::Conflict(message) => ControlFailure::busy(message, 1000),
        Failure::Unavailable(message) => ControlFailure::new(ErrorName::Internal, message),
        Failure::ModelLoad(reason) => ControlFailure::internal(reason),
        Failure::Closed => ControlFailure::new(ErrorName::Cancelled, "cancelled"),
    }
}

fn bad(m: impl Into<String>) -> Failure {
    Failure::Bad(m.into())
}
fn unavailable(m: impl Into<String>) -> Failure {
    Failure::Unavailable(m.into())
}

/// Shared observations; never held across an await.
pub struct State {
    pub config: Value,
    pub hw: Value,
    pub failure: Option<String>,
    pub jobs: usize,
    pub clients: usize,
    pub last_used: Instant,
    pub peak_rss_mib: f64,
    pub peak_driver_ram_mib: f64,
    pub pid: Option<u32>,
    pub loaded: Option<String>,
    pub backend: Option<String>,
    pub profile: Value,
    pub(crate) large_worker_mib: Option<u64>,
    app_text_memory_mib: Option<u64>,
}

impl State {
    /// RAM ceiling for the worker currently using the engine.
    pub fn worker_memory_mib(&self) -> f64 {
        if let Some(cap) = self.large_worker_mib
            && self.app_text_memory_mib.is_none()
        {
            return cap as f64;
        }
        self.app_text_memory_mib
            .map_or_else(|| policy::memory_mib(&self.config), |mib| mib as f64)
    }
}

/// The native worker; held across a request, so one job runs at a time unless
/// parallel answers share it.
#[derive(Default)]
pub struct Engine {
    child: Option<Child>,
    snapshot: Option<prefix::Snapshot>,
    cache_key: Option<CacheKey>,
    /// Whether the worker keeps earlier prompts, and whose, newest last.
    keeps: bool,
    kept: Vec<CacheKey>,
    preloaded: bool,
    auto_vulkan_key: Option<String>,
    compact_context: Option<u64>,
    context_fallback: bool,
    openvino_key: Option<String>,
    openvino_leaf: Option<openvino::RemoveLeaf>,
    openvino_cache: Option<openvino::CompileCache>,
    embeddings: bool,
    projector: Option<PathBuf>,
}

#[derive(Clone)]
struct CacheKey {
    session: Option<String>,
    prefix: Option<Value>,
}

const MOST_KEPT: usize = 32;

impl Engine {
    /// The earlier request that `key` can go on from: the same chat, or one with
    /// the same system text and tools.
    fn earlier(&mut self, key: &CacheKey) -> Option<CacheKey> {
        let newest = self.cache_key.take();
        let same = |old: &&CacheKey| old.session.is_some() && old.session == key.session;
        let alike = |old: &&CacheKey| old.prefix.is_some() && old.prefix == key.prefix;
        let kept = self.kept.iter();
        kept.clone()
            .rfind(same)
            .or_else(|| kept.clone().rfind(alike))
            .cloned()
            .or(newest)
    }

    fn keep(&mut self, key: &CacheKey) {
        if !self.keeps {
            return;
        }
        self.kept
            .retain(|old| old.session != key.session || old.prefix != key.prefix);
        self.kept.push(key.clone());
        if self.kept.len() > MOST_KEPT {
            self.kept.remove(0);
        }
    }
}

const PREFIX_LIMIT: usize = 32 * 1024;
/// Set by a client when the system text and tools are the same before any user input.
/// A number instead of `true` limits this to the first tools of a chat.
const PUBLIC_PREFIX: &str = "public_prefix";

fn static_prefix(path: &str, body: &Map<String, Value>) -> Option<Value> {
    if path != "/v1/chat/completions" {
        return None;
    }
    let messages = body.get("messages")?.as_array()?;
    let system = messages.first()?;
    if system["role"] != "system"
        || !system["content"].is_string()
        || messages.get(1)?["role"] != "user"
        || !messages[1]["content"].is_string()
    {
        return None;
    }
    let mut prefix = json!({
        "model": body["model"],
        "messages": [
            {"role": "system", "content": system["content"]},
            {"role": "user", "content": ""},
        ],
        "chat_template_kwargs": body.get("chat_template_kwargs"),
        "add_generation_prompt": false,
        "cache_prompt": true,
        "max_tokens": 1,
        "stream": false,
    });
    for key in ["tools", "tool_choice"] {
        if let Some(value) = body.get(key) {
            prefix[key] = value.clone();
        }
    }
    (prefix.to_string().len() <= PREFIX_LIMIT).then_some(prefix)
}

pub struct Supervisor {
    pub state: Mutex<State>,
    pub engine: tokio::sync::RwLock<Engine>,
    pub directory: PathBuf,
    base: Mutex<Value>,
    config_path: Mutex<Option<PathBuf>>,
    models_dir: Mutex<Option<PathBuf>>,
    preferences: Mutex<Preferences>,
    uid: u32,
    /// Wakes the monitor as soon as a worker starts.
    started: tokio::sync::Notify,
    idle_policy: Mutex<std::sync::Weak<crate::scheduler::Scheduler>>,
    app_text_preempt: tokio::sync::Notify,
    /// Graphics devices the GPU runtimes report, listed once in the background.
    gpus: Arc<std::sync::OnceLock<Vec<policy::Gpu>>>,
    auto_vulkan: Mutex<auto_vulkan::Store>,
    openvino_devices: std::sync::RwLock<Option<openvino::DeviceProbe>>,
    openvino_probe: Mutex<openvino::ProbeTracker>,
    calibration: openvino::Calibration,
    calibration_active: Arc<std::sync::atomic::AtomicBool>,
    calibration_pending: std::sync::atomic::AtomicBool,
    calibration_manual: std::sync::atomic::AtomicBool,
    acceleration_hardware: std::sync::OnceLock<Option<Vec<openvino::HardwareUnit>>>,
    openvino_receipts: Mutex<openvino::Receipts>,
    openvino_preempt: Arc<tokio::sync::Notify>,
    preparing: std::sync::atomic::AtomicBool,
    openvino_requested: Arc<tokio::sync::Notify>,
}

const IDLE_MEMORY_RESERVE_MIB: f64 = 768.0;
const PRELOAD_IDLE_SECONDS: u64 = 30;

fn available_memory_mib() -> Option<f64> {
    let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kib = meminfo
        .lines()
        .find_map(|line| line.strip_prefix("MemAvailable:"))?;
    Some(kib.split_whitespace().next()?.parse::<f64>().ok()? / 1024.0)
}

const PREFERENCE_KEYS: [&str; 8] = [
    "cpu_threads",
    "memory_mib",
    "idle_seconds",
    "context",
    "backend",
    "default_model",
    "gpu_device",
    "processing_unit",
];

mod power_boost;
use power_boost::Boost;
mod prefix;
mod prepare;
mod process;
use process::{driver_ram_mib, spawn};
pub(crate) use process::{harden, rss_mib};
pub(crate) mod app_chat;
mod auto_vulkan;
mod benchmark;
pub(crate) mod openvino;
mod speech;
mod writing_tools;

/// Decrements the job count however the request ends, including cancellation.
struct Job<'a> {
    supervisor: &'a Supervisor,
    app_text: bool,
    qualify_after: bool,
    background: bool,
}
impl Drop for Job<'_> {
    fn drop(&mut self) {
        let mut state = self.supervisor.state.lock().unwrap();
        state.jobs -= 1;
        if self.app_text {
            state.app_text_memory_mib = None;
        }
        if self.background {
            // Background calibration jobs must never reset idle accounting or re-trigger themselves.
            return;
        }
        state.last_used = Instant::now();
        // Only wake the monitor immediately when no worker is resident; a resident
        // worker unloads on its own idle timer and wakes the monitor then.
        if state.jobs == 0
            && state.pid.is_none()
            && (self.qualify_after
                || self
                    .supervisor
                    .calibration_pending
                    .load(std::sync::atomic::Ordering::Relaxed))
        {
            self.supervisor.openvino_requested.notify_one();
        }
    }
}

/// Kills the worker if a request is abandoned mid-flight (caller disconnect).
struct Abort<'a> {
    supervisor: &'a Supervisor,
    armed: bool,
}
impl Drop for Abort<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.supervisor.kill_worker();
        }
    }
}

/// Removes a speech job's scratch audio and worker identity, even on cancel.
struct Speech<'a> {
    supervisor: &'a Supervisor,
    scratch: PathBuf,
}
impl Drop for Speech<'_> {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.scratch);
        let mut state = self.supervisor.state.lock().unwrap();
        state.pid = None;
        state.loaded = None;
    }
}

fn build_preferences_validator(checked: Value) -> preferences::Validate {
    Box::new(move |value| {
        if value.len() != PREFERENCE_KEYS.len()
            || !PREFERENCE_KEYS.iter().all(|k| value.contains_key(*k))
        {
            return Err("unknown inference preference".into());
        }
        if !value["cpu_threads"].is_null() && !matches!(value["cpu_threads"].as_u64(), Some(1 | 2))
        {
            return Err("CPU threads must be1 or2 or null".into());
        }
        for (key, low, high) in [
            ("memory_mib", policy::MIN_MEMORY_MIB, policy::MAX_MEMORY_MIB),
            ("idle_seconds", 1, 3600),
        ] {
            if !value[key]
                .as_u64()
                .is_some_and(|v| value[key].is_u64() && (low..=high).contains(&v))
            {
                return Err("resource preference outside supported policy".into());
            }
        }
        if !policy::valid_context(&value["context"]) {
            return Err("context outside supported policy".into());
        }
        if !value["gpu_device"].is_null()
            && !value["gpu_device"]
                .as_str()
                .is_some_and(policy::valid_device_name)
        {
            return Err("invalid GPU device".into());
        }
        if !matches!(
            value["processing_unit"].as_str(),
            Some("auto" | "cpu" | "gpu" | "npu")
        ) {
            return Err("invalid processing unit".into());
        }
        let backend = value["backend"].as_str().unwrap_or_default();
        if backend != "auto" && checked["runtimes"].get(backend).is_none() {
            return Err("requested runtime not installed".into());
        }
        if !policy::valid_text_default(&checked, &value["default_model"]) {
            return Err("registered text model required".into());
        }
        Ok(value)
    })
}

// Server pools are managed by the system service. Neither the dashboard nor
// inference can create a store or publish an arbitrary model on a pool.
fn pool_model(path: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    let Some(store) = path.parent() else {
        return false;
    };
    let Some(private) = store.parent() else {
        return false;
    };
    let Some(pool) = private.parent() else {
        return false;
    };
    std::env::var_os("ENZIMOS_SERVER_MODEL_POOLS").is_some()
        && pool.parent() == Some(Path::new("/srv/pools"))
        && private.file_name().is_some_and(|s| s == ".enzimos-models")
        && path.extension().is_some_and(|s| s == "gguf")
        && [pool, private, store, path].iter().all(|p| {
            p.symlink_metadata()
                .is_ok_and(|m| m.uid() == 0 && m.mode() & 0o022 == 0)
        })
}

impl Supervisor {
    #[allow(unsafe_code, reason = "Linux syscall ABI (getuid).")]
    pub fn new(
        config: Value,
        directory: &Path,
        preferences: Option<&Path>,
    ) -> Result<Arc<Self>, String> {
        let config = policy::usable(&config, true);
        policy::validate(&config, true)?;
        let base = config.clone();
        let defaults = json!({"cpu_threads": config.get("cpu_threads").cloned().unwrap_or(Value::Null), "memory_mib": config.get("memory_mib").cloned().unwrap_or_else(|| json!(policy::default_memory_mib())),
            "idle_seconds": config.get("idle_seconds").cloned().unwrap_or_else(|| json!(60)), "context": config["context"].clone(),
            "backend": config.get("backend").cloned().unwrap_or(json!("auto")), "default_model": config["default_model"], "gpu_device": config["gpu_device"], "processing_unit": config.get("processing_unit").cloned().unwrap_or(json!("auto"))});
        let validate = build_preferences_validator(config.clone());
        let preferences =
            Preferences::new(defaults.as_object().unwrap().clone(), preferences, validate)
                .map_err(|e| format!("{e:?}"))?;
        let mut effective = config;
        for (k, v) in &preferences.value {
            effective[k] = v.clone();
        }
        let mut hw = policy::hardware();
        hw["worker_cpus"] = json!(cpu_budget(effective["cpu_threads"].as_u64()));
        let gpus = Arc::new(std::sync::OnceLock::new());
        {
            let (gpus, config) = (gpus.clone(), effective.clone());
            let _ = std::thread::Builder::new()
                .name("list-gpus".into())
                .spawn(move || {
                    let _ = gpus.set(policy::list_gpus(&config));
                });
        }
        Ok(Arc::new(Self {
            state: Mutex::new(State {
                config: effective,
                hw,
                failure: None,
                jobs: 0,
                clients: 0,
                last_used: Instant::now(),
                peak_rss_mib: 0.0,
                peak_driver_ram_mib: 0.0,
                pid: None,
                loaded: None,
                backend: None,
                profile: Value::Null,
                large_worker_mib: None,
                app_text_memory_mib: None,
            }),
            engine: tokio::sync::RwLock::new(Engine::default()),
            directory: directory.to_path_buf(),
            base: Mutex::new(base),
            config_path: Mutex::new(None),
            models_dir: Mutex::new(None),
            preferences: Mutex::new(preferences),
            uid: unsafe { libc::getuid() },
            started: tokio::sync::Notify::new(),
            idle_policy: Mutex::new(std::sync::Weak::new()),
            app_text_preempt: tokio::sync::Notify::new(),
            gpus,
            auto_vulkan: Mutex::default(),
            openvino_devices: std::sync::RwLock::new(None),
            openvino_probe: Mutex::default(),
            calibration: openvino::Calibration::default(),
            calibration_active: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            calibration_pending: std::sync::atomic::AtomicBool::new(false),
            calibration_manual: std::sync::atomic::AtomicBool::new(false),
            acceleration_hardware: std::sync::OnceLock::new(),
            openvino_receipts: Mutex::default(),
            openvino_preempt: Arc::new(tokio::sync::Notify::new()),
            preparing: std::sync::atomic::AtomicBool::new(false),
            openvino_requested: Arc::new(tokio::sync::Notify::new()),
        }))
    }

    pub fn set_config_path(&self, path: PathBuf) {
        *self.config_path.lock().unwrap() = Some(path);
    }

    pub fn set_models_dir(&self, path: PathBuf) {
        *self.models_dir.lock().unwrap() = Some(path);
    }

    fn effective_models_dir(&self) -> Option<PathBuf> {
        if let Some(dir) = self.models_dir.lock().unwrap().clone() {
            return Some(dir);
        }
        if let Some(xdg) = std::env::var_os("XDG_DATA_HOME") {
            return Some(PathBuf::from(xdg).join("models"));
        }
        self.config_path
            .lock()
            .unwrap()
            .as_deref()
            .and_then(Path::parent)
            .and_then(Path::parent)
            .and_then(Path::parent)
            .map(|root| root.join("data").join("models"))
    }

    pub fn engine_socket(&self) -> PathBuf {
        self.directory.join("engine.sock")
    }

    fn worker_cpus(&self) -> Vec<u32> {
        let state = self.state.lock().unwrap();
        state.hw["worker_cpus"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|c| c.as_u64().map(|c| c as u32))
            .collect()
    }

    fn auxiliary_cpus(&self) -> Vec<u32> {
        let mut cpus = self.worker_cpus();
        cpus.split_off(cpus.len().saturating_sub(2))
    }

    /// SIGKILL the worker without waiting for it; used where nothing can be awaited.
    #[allow(unsafe_code, reason = "Linux syscall ABI (kill).")]
    fn kill_worker(&self) {
        let mut state = self.state.lock().unwrap();
        if let Some(pid) = state.pid.take() {
            unsafe { libc::kill(pid as i32, libc::SIGKILL) };
        }
        state.loaded = None;
    }

    #[allow(unsafe_code, reason = "Linux syscall ABI (kill).")]
    pub async fn stop(&self, engine: &mut Engine) {
        let child = engine.child.take();
        engine.snapshot = None;
        engine.cache_key = None;
        engine.keeps = false;
        engine.kept.clear();
        engine.preloaded = false;
        engine.auto_vulkan_key = None;
        engine.compact_context = None;
        engine.context_fallback = false;
        engine.openvino_key = None;
        {
            let mut state = self.state.lock().unwrap();
            state.pid = None;
            state.loaded = None;
        }
        if let Some(mut child) = child
            && child.try_wait().ok().flatten().is_none()
        {
            if let Some(pid) = child.id() {
                unsafe { libc::kill(pid as i32, libc::SIGTERM) };
            }
            if tokio::time::timeout(Duration::from_secs(5), child.wait())
                .await
                .is_err()
            {
                let _ = child.kill().await;
            }
        }
        self.set_large_worker(None).await;
        engine.openvino_leaf = None;
        engine.openvino_cache = None;
        engine.embeddings = false;
        engine.projector = None;
        let _ = std::fs::remove_file(self.engine_socket());
    }

    async fn set_large_worker(&self, cap_mib: Option<u64>) {
        if std::mem::replace(&mut self.state.lock().unwrap().large_worker_mib, cap_mib) != cap_mib {
            let scheduler = self.idle_policy.lock().unwrap().upgrade();
            if let Some(scheduler) = scheduler {
                scheduler.apply_cap().await;
            }
        }
    }

    async fn healthy(&self) -> bool {
        let Ok(mut stream) = UnixStream::connect(self.engine_socket()).await else {
            return false;
        };
        if stream
            .write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            .await
            .is_err()
        {
            return false;
        }
        let mut line = [0u8; 64];
        let Ok(Ok(n)) = tokio::time::timeout(Duration::from_secs(2), stream.read(&mut line)).await
        else {
            return false;
        };
        line[..n].windows(5).any(|w| w == b" 200 ")
    }

    /// Load `model`, falling back from a GPU backend to CPU if it cannot start.
    pub async fn start(&self, engine: &mut Engine, model: &str) -> Result<(), Failure> {
        self.start_for_request(engine, model, false).await
    }

    pub async fn start_for_request(
        &self,
        engine: &mut Engine,
        model: &str,
        has_image: bool,
    ) -> Result<(), Failure> {
        self.start_inner(engine, model, None, true, has_image, false)
            .await
    }

    pub async fn start_for_embeddings(
        &self,
        engine: &mut Engine,
        model: &str,
    ) -> Result<(), Failure> {
        self.start_inner(engine, model, None, false, false, true)
            .await
    }

    async fn start_on(
        &self,
        engine: &mut Engine,
        model: &str,
        runtime: Option<&str>,
    ) -> Result<(), Failure> {
        self.start_inner(engine, model, runtime, false, false, false)
            .await
    }

    fn cpu_execution_plan(config: &Value, model: &str, hw: &Value) -> Result<Value, Failure> {
        let mut cpu_only = config.clone();
        cpu_only["backend"] = json!("cpu");
        cpu_only["processing_unit"] = json!("cpu");
        cpu_only["gpu_device"] = Value::Null;
        cpu_only["calibration"] = json!(
            config["calibration"]
                .as_array()
                .into_iter()
                .flatten()
                .filter(|r| r["backend"] == "cpu")
                .cloned()
                .collect::<Vec<_>>()
        );
        execution_plan(&cpu_only, model, hw).map_err(bad)
    }

    async fn start_inner(
        &self,
        engine: &mut Engine,
        model: &str,
        runtime: Option<&str>,
        qualify: bool,
        has_image: bool,
        need_embeddings: bool,
    ) -> Result<(), Failure> {
        if self.state.lock().unwrap().config["models"][model]["path"]
            .as_str()
            .is_some_and(|p| policy::pool_blocked(Path::new(p)))
        {
            return Err(unavailable("Model pool unavailable"));
        }
        let alive = engine
            .child
            .as_mut()
            .is_some_and(|c| c.try_wait().ok().flatten().is_none());
        // Loaded only for pictures: it costs memory that a text answer does not need.
        let projector = if has_image {
            let config = self.state.lock().unwrap().config.clone();
            policy::projector(&config, model)
        } else {
            None
        };
        let saved_winner_mismatch = if qualify && runtime.is_none() && alive {
            let (cfg, loaded_backend, loaded_profile) = {
                let s = self.state.lock().unwrap();
                (s.config.clone(), s.backend.clone(), s.profile.clone())
            };
            let auto_no_device = cfg["backend"].as_str().unwrap_or("auto") == "auto"
                && matches!(cfg["processing_unit"].as_str(), None | Some("auto"))
                && cfg["gpu_device"].is_null();
            auto_no_device
                && self
                    .openvino_baseline_winner(&cfg, model, has_image)
                    .is_some_and(|(winner, saved_profile)| {
                        !live_profile_matches_winner(
                            loaded_backend.as_deref(),
                            &loaded_profile,
                            &winner,
                            saved_profile.as_ref(),
                        )
                    })
        } else {
            false
        };
        if runtime.is_none()
            && alive
            && engine.openvino_leaf.is_none()
            && engine.embeddings == need_embeddings
            && (projector.is_none() || engine.projector == projector)
            && !saved_winner_mismatch
            && !(qualify
                && (engine.context_fallback
                    || (engine.preloaded
                        && engine.cache_key.is_none()
                        && self.auto_vulkan_candidate(model))))
            && self.state.lock().unwrap().loaded.as_deref() == Some(model)
        {
            return Ok(());
        }
        let worker_failed = {
            let state = self.state.lock().unwrap();
            (!alive && state.pid.is_some())
                || state.failure.as_deref() == Some(MEMORY_BUDGET_EXCEEDED)
        };
        if worker_failed {
            self.reject_openvino_text(engine);
            self.reject_automatic_worker(
                engine,
                "qualified Vulkan worker exited or exceeded budget",
            );
        }
        self.stop(engine).await;
        let (mut config, hw, memory_constrained) = {
            let s = self.state.lock().unwrap();
            let mut config = s.config.clone();
            let memory_constrained = s.worker_memory_mib() < policy::memory_mib(&config);
            if let Some(budget) = s.app_text_memory_mib {
                config["memory_mib"] = json!(budget);
            }
            (config, s.hw.clone(), memory_constrained)
        };
        // The runtime opens the model by path; confirm it is still the
        // verified file (cheap while its identity is unchanged).
        let entry = &config["models"][model];
        if !policy::digest_matches(
            Path::new(entry["path"].as_str().unwrap_or_default()),
            entry["sha256"].as_str().unwrap_or_default(),
        )
        .unwrap_or(false)
        {
            return Err(unavailable("model file changed since it was verified"));
        }
        let variant = policy::optional_profile(&config, model);
        let file_mib = std::fs::metadata(entry["path"].as_str().unwrap_or_default())
            .ok()
            .map_or(0, |meta| meta.len().div_ceil(1 << 20));
        let large = variant.is_some_and(|v| v.worker_mib as f64 > policy::memory_mib(&config))
            || (variant.is_none() && file_mib as f64 > policy::memory_mib(&config));
        // A limit someone chose is never exceeded; a model whose file fits it
        // may try, even when it can use more at its best.
        let chosen_limit = policy::memory_mib(&config) != policy::default_memory_mib() as f64
            || self.base.lock().unwrap()["memory_mib"].is_number();
        if large
            && (memory_constrained
                || (chosen_limit && file_mib as f64 > policy::memory_mib(&config)))
        {
            self.state.lock().unwrap().failure = Some(MEMORY_BUDGET_EXCEEDED.into());
            return Err(Failure::ModelLoad("model-out-of-memory"));
        }
        let large_cap = (large && !chosen_limit).then(|| {
            let ram_total = crate::scheduler::memory_policy::Machine::detect().ram_total_mib;
            large_worker_cap(
                variant.map(|v| v.worker_mib),
                ram_total,
                policy::memory_mib(&config) as u64,
            )
        });
        if let Some(variant) = variant
            && runtime.is_none()
            && config["backend"].as_str().unwrap_or("auto") == "auto"
            && config["processing_unit"] != "cpu"
        {
            let devices = self
                .gpus
                .get()
                .cloned()
                .unwrap_or_else(|| policy::list_gpus(&config));
            let backend_rank = |rt: &str| match rt {
                "cuda" => 4_u8,
                "rocm" => 3,
                "sycl" => 2,
                "vulkan" => 1,
                _ => 0,
            };
            if let Some(device) = devices
                .iter()
                .filter(|gpu| backend_rank(&gpu.runtime) > 0)
                .filter(|gpu| config["gpu_device"].as_str().is_none_or(|id| id == gpu.id))
                .max_by_key(|gpu| {
                    (
                        gpu.memory_mib >= variant.gpu_mib,
                        backend_rank(&gpu.runtime),
                        gpu.memory_mib,
                    )
                })
            {
                config["backend"] = json!(device.runtime);
                config["gpu_device"] = json!(device.id);
                if device.memory_mib < variant.gpu_mib {
                    config["context"] = json!(policy::context_for_model(&config, model).min(8192));
                }
            }
        }
        let saved = if variant.is_none() && !large && runtime.is_none() && qualify {
            self.openvino_baseline_winner(&config, model, has_image)
        } else {
            None
        };
        let (mut plan, auto_uncalibrated) =
            resolve_launch_plan(&mut config, model, &hw, runtime, qualify, saved)?;
        if memory_constrained && plan["backend"] == "cpu" && plan["repack"] != false {
            plan["repack"] = json!(false);
            plan["calibrated"] = json!(false);
        }
        if auto_uncalibrated && variant.is_none() && !large {
            let mut cpu_plan = Self::cpu_execution_plan(&config, model, &hw)?;
            if memory_constrained && cpu_plan["repack"] != false {
                cpu_plan["repack"] = json!(false);
                cpu_plan["calibrated"] = json!(false);
            }
            if self
                .try_auto_vulkan(engine, model, &config, &hw, &cpu_plan)
                .await
            {
                if projector.is_none() {
                    return Ok(());
                }
                let profile = self.state.lock().unwrap().profile.clone();
                let compact = engine.compact_context;
                let mut config = config.clone();
                config["context"] = profile["context"].clone();
                self.stop(engine).await;
                engine.projector.clone_from(&projector);
                if self
                    .launch_text(engine, model, &config, &profile, None)
                    .await
                    .is_ok()
                {
                    engine.compact_context = compact;
                    return Ok(());
                }
            }
            // If Vulkan qualification ran and found Vulkan slower or failed, do not
            // force uncalibrated Vulkan; fall back to a proper CPU plan.
            if plan["backend"] == "vulkan" {
                plan = cpu_plan;
            }
        }
        let selected = plan["backend"].as_str().unwrap_or("cpu").to_owned();
        let mut candidates = vec![selected.clone()];
        if selected != "cpu" && runtime.is_none() {
            candidates.push("cpu".into());
        }
        let mut load_error = None;
        for backend in candidates {
            let mut profile = if backend == selected {
                plan.clone()
            } else {
                Self::cpu_execution_plan(&config, model, &hw)?
            };
            if memory_constrained && backend == "cpu" && profile["repack"] != false {
                // Repacking can keep an extra copy of weights resident.
                profile["repack"] = json!(false);
                profile["calibrated"] = json!(false);
            }
            let contexts = if variant.is_some() {
                qwen_contexts(
                    policy::context_for_model_on_backend(&config, model, &backend),
                    &backend,
                )
                .into_iter()
                .map(Some)
                .collect()
            } else {
                vec![None]
            };
            for size in contexts {
                if let Some(size) = size {
                    config["context"] = json!(size);
                    profile["context"] = json!(size);
                    profile["repack"] = json!(false);
                }
                if let Some(cap) = large_cap {
                    self.set_large_worker(Some(cap)).await;
                }
                if need_embeddings {
                    profile["embeddings"] = json!(true);
                }
                engine.projector.clone_from(&projector);
                match self
                    .launch_text(engine, model, &config, &profile, None)
                    .await
                {
                    Ok(()) => {
                        engine.embeddings = need_embeddings;
                        return Ok(());
                    }
                    Err(error) => {
                        self.set_large_worker(None).await;
                        load_error = Some(error);
                    }
                }
            }
        }
        Err(load_error.unwrap_or_else(|| unavailable("runtime unavailable")))
    }

    async fn launch_text(
        &self,
        engine: &mut Engine,
        model: &str,
        config: &Value,
        profile: &Value,
        leaf: Option<&crate::scheduler::cgroup::Leaf>,
    ) -> Result<(), Failure> {
        let backend = profile["backend"]
            .as_str()
            .ok_or_else(|| bad("runtime unavailable"))?;
        {
            let mut s = self.state.lock().unwrap();
            s.failure = None;
            s.backend = Some(backend.to_owned());
            s.profile = profile.clone();
        }
        let cpus = self.worker_cpus();
        let mut args = server_command(
            config,
            model,
            backend,
            &self.engine_socket(),
            Some(profile),
            cpus.len(),
        )
        .map_err(bad)?;
        engine.keeps = args
            .windows(2)
            .any(|pair| pair[0] == "--cache-ram" && pair[1] != "0");
        engine.snapshot = prefix::Snapshot::configure(config, model, &mut args, self.uid);
        if let Some(projector) = &engine.projector {
            // A prepared prompt fits both kinds of worker, so these stay out of its key.
            // A repacked copy of the weights would not fit the default limit beside the projector.
            args.extend(["--mmproj".into(), projector.to_string_lossy().into_owned()]);
            args.extend(["--no-warmup", "--no-repack"].map(String::from));
        }
        let mut env = [
            "PATH",
            "LANG",
            "LC_ALL",
            "LD_LIBRARY_PATH",
            "HOME",
            "XDG_RUNTIME_DIR",
        ]
        .iter()
        .filter_map(|k| std::env::var(k).ok().map(|v| (k.to_string(), v)))
        .collect::<Vec<_>>();
        for (k, v) in config["runtimes"][backend]["environment"]
            .as_object()
            .into_iter()
            .flatten()
        {
            env.push((k.clone(), v.as_str().unwrap_or_default().to_owned()));
        }
        let threads = cpus.len().to_string();
        env.extend([
            ("OMP_NUM_THREADS".into(), threads.clone()),
            ("GGML_VK_DISABLE_F16".into(), "0".into()),
            ("OMP_WAIT_POLICY".into(), "PASSIVE".into()),
            ("MKL_NUM_THREADS".into(), threads),
            ("MESA_SHADER_CACHE_MAX_SIZE".into(), "256M".into()),
        ]);
        // The runtime directory is RAM charged to this service and wiped at
        // every stop; keep the GPU shader cache on disk or not at all.
        match std::env::var_os("STATE_DIRECTORY") {
            Some(state) => env.push((
                "XDG_CACHE_HOME".into(),
                Path::new(&state)
                    .join("shader-cache")
                    .to_string_lossy()
                    .into_owned(),
            )),
            None => env.push(("MESA_SHADER_CACHE_DISABLE".into(), "true".into())),
        }
        let mut child = spawn(&args, &env, cpus, Stdio::null(), None, true, leaf)
            .map_err(|_| unavailable("runtime could not start"))?;
        let diagnostic = child
            .stderr
            .take()
            .map(|stderr| tokio::spawn(process::model_load_error(stderr)));
        self.state.lock().unwrap().pid = child.id();
        engine.child = Some(child);
        self.started.notify_one();
        let deadline = Instant::now()
            + if leaf.is_some() {
                Duration::from_secs(8)
            } else {
                Duration::from_secs(120)
            };
        let mut exited_oom = false;
        while Instant::now() < deadline && self.state.lock().unwrap().pid.is_some() {
            if let Some(status) = engine
                .child
                .as_mut()
                .and_then(|c| c.try_wait().ok().flatten())
            {
                use std::os::unix::process::ExitStatusExt;
                if status.signal() == Some(libc::SIGKILL) || status.code() == Some(137) {
                    exited_oom = true;
                }
                break;
            }
            if self.engine_socket().exists() && self.healthy().await {
                self.state.lock().unwrap().loaded = Some(model.into());
                return Ok(());
            }
            tokio::time::sleep(Duration::from_millis(30)).await;
        }
        self.stop(engine).await;
        let load_error = if let Some(diagnostic) = diagnostic {
            tokio::time::timeout(Duration::from_millis(250), diagnostic)
                .await
                .ok()
                .and_then(Result::ok)
                .flatten()
        } else {
            None
        };
        if load_error == Some("model-out-of-memory") || exited_oom {
            self.state.lock().unwrap().failure = Some(MEMORY_BUDGET_EXCEEDED.into());
        }
        let failure = self.state.lock().unwrap().failure.clone();
        Err(load_error.map_or_else(
            || inference_failure(failure, "runtime could not load model within budget"),
            Failure::ModelLoad,
        ))
    }

    fn admit(&self) -> Result<Job<'_>, ()> {
        // Calibration rechecks the job count after re-arming its waiter, so
        // count the job before signalling. A refused request never preempts.
        let mut job = self.admit_with_budget(None)?;
        self.openvino_preempt.notify_waiters();
        job.qualify_after = true;
        Ok(job)
    }

    fn admit_background(&self) -> Result<Job<'_>, ()> {
        let mut job = self.admit_with_budget(None)?;
        job.background = true;
        Ok(job)
    }

    /// The configured parallel answers and one waiting job.
    fn job_limit(config: &Value) -> usize {
        policy::max_concurrent(config) as usize + 1
    }

    fn admit_with_budget(&self, app_text_memory_mib: Option<u64>) -> Result<Job<'_>, ()> {
        let mut state = self.state.lock().unwrap();
        if state.jobs >= Self::job_limit(&state.config)
            || (app_text_memory_mib.is_some() && state.jobs != 0)
        {
            return Err(());
        }
        if let Some(budget) = app_text_memory_mib {
            state.app_text_memory_mib = Some(budget);
        }
        state.jobs += 1;
        Ok(Job {
            supervisor: self,
            app_text: app_text_memory_mib.is_some(),
            qualify_after: false,
            background: false,
        })
    }

    async fn warmup(&self, mut body: Map<String, Value>) -> Result<Option<(u16, Value)>, Failure> {
        if body
            .keys()
            .any(|key| !matches!(key.as_str(), "model" | "prefix" | "background"))
        {
            return Err(bad("invalid warm-up request"));
        }
        let background = body.remove("background") == Some(json!(true));
        let seed = body.remove("prefix");
        let skipped = Ok(Some((200, json!({"warmed": false}))));
        let engine = match self.engine.try_write() {
            Ok(engine) => Some(engine),
            Err(_) if background => None,
            Err(_) => self.take_over_preparation().await,
        };
        let Some(mut engine) = engine else {
            return skipped;
        };
        let config = {
            let state = self.state.lock().unwrap();
            // Speculative work must not evict an active model or its conversation cache.
            if state.jobs != 0 {
                return skipped;
            }
            state.config.clone()
        };
        let model = check_request("/v1/models/warmup", &mut body, &config).map_err(bad)?;
        let loaded = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .loaded
            .clone();
        let same_model = loaded.as_deref() == Some(model.as_str());
        let public = seed
            .as_ref()
            .is_some_and(|seed| seed[PUBLIC_PREFIX] == true);
        let prefix = if let Some(Value::Object(mut seed)) = seed {
            seed.insert("model".into(), json!(model));
            static_prefix("/v1/chat/completions", &seed).filter(|_| {
                seed["messages"]
                    .as_array()
                    .is_some_and(|messages| messages.len() == 2 && messages[1]["content"] == "")
            })
        } else {
            None
        };
        if background {
            drop(engine);
            let prepared = match &prefix {
                Some(prefix) if public => self.prepare(&model, prefix, &config).await,
                _ => false,
            };
            return Ok(Some((200, json!({"warmed": false, "prepared": prepared}))));
        }
        // A fresh worker whose prompt was cut short still has its snapshot handle.
        let unfinished = same_model && engine.snapshot.is_some();
        if same_model
            && !(unfinished && prefix.is_some())
            && (prefix.is_none()
                || engine
                    .cache_key
                    .as_ref()
                    .is_some_and(|key| key.prefix == prefix))
        {
            return skipped;
        }
        if !same_model
            && !available_memory_mib().is_some_and(|available| {
                available >= policy::memory_mib(&config) + IDLE_MEMORY_RESERVE_MIB
            })
        {
            return skipped;
        }
        let Ok(_job) = self.admit() else {
            return skipped;
        };
        let mut abort = Abort {
            supervisor: self,
            armed: true,
        };
        let prefix_requested = prefix.is_some();
        // Both prefix and model-only preloads go through qualification so an
        // unqualified GPU prior never bypasses device qualification.
        self.start(&mut engine, &model).await?;
        abort.armed = false;
        let mut prefetched = false;
        if let Some(prefix) = prefix {
            let key = CacheKey {
                session: None,
                prefix: Some(prefix.clone()),
            };
            // The slot of a fresh worker holds only this prompt, even when warm-up is cut short.
            engine.cache_key = None;
            if same_model && !unfinished {
                engine.snapshot = None;
            } else {
                engine.cache_key = Some(key.clone());
            }
            prefetched = tokio::time::timeout(
                Duration::from_secs(40),
                engine.seed(&self.engine_socket(), &prefix, public),
            )
            .await
            .unwrap_or(false);
            if prefetched {
                engine.cache_key = Some(key);
            }
        }
        engine.preloaded = !same_model || engine.preloaded;
        let mut result = json!({"warmed": true, "model": model});
        if prefix_requested {
            result["prefix_cached"] = json!(prefetched);
        }
        Ok(Some((200, result)))
    }

    /// Whether the resident worker can take this request beside others.
    fn can_share(&self, engine: &Engine, model: &str, embeddings: bool) -> bool {
        let state = self.state.lock().unwrap();
        state.pid.is_some()
            && state.loaded.as_deref() == Some(model)
            && engine.embeddings == embeddings
            && !engine.preloaded
            && engine.openvino_leaf.is_none()
            && engine.compact_context.is_none()
            && !engine.context_fallback
    }

    /// Relays one of several parallel answers; the worker queues any beyond its slots.
    async fn relay_shared(
        &self,
        engine: tokio::sync::RwLockReadGuard<'_, Engine>,
        path: &str,
        mut body: Value,
        writer: &mut OwnedWriteHalf,
        started: &mut bool,
    ) -> Result<Option<(u16, Value)>, Failure> {
        let _boost = (path != "/tokenize").then(Boost::while_processing);
        if path != "/tokenize" {
            body["cache_prompt"] = json!(false);
        }
        let relay = async {
            let mut native = UnixStream::connect(self.engine_socket())
                .await
                .map_err(|_| unavailable("runtime unavailable"))?;
            native
                .write_all(&http::post(path, "localhost", &[], &body))
                .await
                .map_err(|_| unavailable("runtime unavailable"))?;
            let mut total = 0usize;
            let mut chunk = vec![0u8; 65536];
            loop {
                let n = tokio::time::timeout(Duration::from_secs(600), native.read(&mut chunk))
                    .await
                    .map_err(|_| unavailable("runtime timed out"))?
                    .map_err(|_| unavailable("runtime unavailable"))?;
                if n == 0 {
                    break;
                }
                total += n;
                if total > 4 * 1024 * 1024 {
                    return Err(unavailable("runtime response exceeds limit"));
                }
                *started = true;
                writer
                    .write_all(&chunk[..n])
                    .await
                    .map_err(|_| Failure::Closed)?;
            }
            if total == 0 {
                let failure = self.state.lock().unwrap().failure.clone();
                return Err(inference_failure(failure, "runtime exited before response"));
            }
            Ok(None)
        }
        .await;
        drop(engine);
        if matches!(&relay, Err(failure) if !matches!(failure, Failure::Closed)) {
            // Clear a dead worker so the next request starts a new one.
            let mut engine = self.engine.write().await;
            let exited = engine
                .child
                .as_mut()
                .is_none_or(|child| !matches!(child.try_wait(), Ok(None)));
            if exited {
                self.reject_automatic_worker(
                    &mut engine,
                    "qualified Vulkan worker failed a request",
                );
                self.stop(&mut engine).await;
            }
        }
        relay
    }

    pub async fn proxy(
        &self,
        path: &str,
        mut body: Map<String, Value>,
        writer: &mut OwnedWriteHalf,
        started: &mut bool,
    ) -> Result<Option<(u16, Value)>, Failure> {
        let Ok(_job) = self.admit() else {
            return Ok(Some((429, json!({"error": "local inference busy"}))));
        };
        let public = body.remove(PUBLIC_PREFIX).unwrap_or_default();
        let session = body.remove("conversation_id");
        let session = match session {
            None => None,
            Some(Value::String(s)) if (1..=128).contains(&s.chars().count()) => Some(s),
            Some(_) => return Err(bad("invalid conversation ID")),
        };
        let config = self.state.lock().unwrap().config.clone();
        let model = check_request(path, &mut body, &config).map_err(bad)?;
        if config["models"][&model]["path"]
            .as_str()
            .is_some_and(|p| policy::pool_blocked(Path::new(p)))
        {
            return Err(unavailable("Model pool unavailable"));
        }
        let need_embeddings = path == "/v1/embeddings";
        let parallel = policy::max_concurrent(&config) > 1;
        if parallel {
            let engine = self.engine.read().await;
            if self.can_share(&engine, &model, need_embeddings) {
                return self
                    .relay_shared(engine, path, Value::Object(body), writer, started)
                    .await;
            }
        }
        let mut engine = self.engine.write().await;
        // Cancel a live request by closing its connection so the loaded model remains resident.
        let abort = Abort {
            supervisor: self,
            armed: true,
        };
        let has_image = openvino::body_has_image(&body);
        // A worker that read pictures cannot go back to the shared prompt. A new one
        // restores it from disk and does without the picture weights.
        if engine.projector.is_some()
            && !has_image
            && (public == true || public.is_u64())
            && engine
                .cache_key
                .as_ref()
                .is_none_or(|key| key.session != session)
        {
            self.stop(&mut engine).await;
        }
        let mut native_openvino = if need_embeddings {
            false
        } else {
            self.try_openvino_text(&mut engine, &config, &model, path, &body)
                .await
        };
        if !native_openvino {
            if need_embeddings {
                self.start_for_embeddings(&mut engine, &model).await?;
            } else {
                self.start_for_request(&mut engine, &model, has_image)
                    .await?;
            }
        }
        let mut abort = abort;
        let mut body = Value::Object(body);
        self.ensure_request_context(&mut engine, &model, path, &body)
            .await?;
        abort.armed = false;
        engine.preloaded = false;
        if parallel && self.can_share(&engine, &model, need_embeddings) {
            engine.cache_key = None;
            engine.snapshot = None;
            return self
                .relay_shared(engine.downgrade(), path, body, writer, started)
                .await;
        }
        let key = match path {
            "/tokenize" => None,
            _ => session.map(|session| CacheKey {
                session: Some(session),
                prefix: static_prefix(path, body.as_object().unwrap()).map(|mut prefix| {
                    // The tools after this count belong to one request only.
                    if let (Some(count), Some(tools)) =
                        (public.as_u64(), prefix["tools"].as_array_mut())
                    {
                        tools.truncate(count as usize);
                    }
                    prefix
                }),
            }),
        };
        let public = public == true || public.is_u64();
        let _boost = (path != "/tokenize").then(Boost::while_processing);
        if path != "/tokenize" {
            let mut reuse = engine
                .seed_first_chat(
                    &self.engine_socket(),
                    key.as_ref()
                        .and_then(|k| k.prefix.as_ref())
                        .filter(|_| public),
                )
                .await;
            let previous = match &key {
                Some(key) => engine.earlier(key),
                None => engine.cache_key.take(),
            };
            if let (Some(current), Some(previous)) = (&key, previous) {
                // An idle seed has never seen a user turn. The worker compares
                // tokens, so a catalog truncated for warmup can still help.
                if previous.session == current.session
                    || previous.session.is_none() && current.prefix.is_some()
                {
                    reuse = true;
                } else if let Some(prefix) = &current.prefix
                    && previous.prefix.as_ref() == Some(prefix)
                {
                    // Replace the old slot's private tail before comparing it to a different chat.
                    // Reading the whole prompt again would take far longer than this limit.
                    reuse = tokio::time::timeout(
                        Duration::from_secs(10),
                        crate::calibrate::native_request(&self.engine_socket(), path, prefix),
                    )
                    .await
                    .is_ok_and(|result| result.is_ok());
                }
            }
            body["cache_prompt"] = json!(reuse);
        }
        let mut allow_retry = true;
        let mut openvino_input_rejected = false;
        loop {
            // The engine reads a picture to its end, even for a caller that has left.
            let mut reading = Abort {
                supervisor: self,
                armed: has_image,
            };
            let relay = async {
                let mut native = UnixStream::connect(self.engine_socket())
                    .await
                    .map_err(|_| unavailable("runtime unavailable"))?;
                native
                    .write_all(&http::post(path, "localhost", &[], &body))
                    .await
                    .map_err(|_| unavailable("runtime unavailable"))?;
                const OK: &[u8] = b"HTTP/1.1 200 ";
                let mut status = Vec::with_capacity(OK.len());
                let mut total = 0usize;
                let mut chunk = vec![0u8; 65536];
                loop {
                    let n = tokio::time::timeout(Duration::from_secs(600), native.read(&mut chunk))
                        .await
                        .map_err(|_| unavailable("runtime timed out"))?
                        .map_err(|_| unavailable("runtime unavailable"))?;
                    if n == 0 {
                        break;
                    }
                    let prefix = n.min(OK.len() - status.len());
                    status.extend_from_slice(&chunk[..prefix]);
                    if engine
                        .openvino_cache
                        .as_ref()
                        .is_some_and(|cache| !cache.within_limit())
                    {
                        return Err(unavailable("OpenVINO compiler cache exceeds its limit"));
                    }
                    total += n;
                    let data = if native_openvino && !*started {
                        if status.len() < OK.len() {
                            continue;
                        }
                        if status != OK {
                            openvino_input_rejected = status.get(9) == Some(&b'4');
                            return Err(unavailable("OpenVINO rejected the request"));
                        }
                        // A split status line must still be forwarded in full.
                        let previous = status.len() - prefix;
                        if previous > 0 {
                            writer
                                .write_all(&status[..previous])
                                .await
                                .map_err(|_| Failure::Closed)?;
                        }
                        &chunk[..n]
                    } else {
                        &chunk[..n]
                    };
                    if total > 4 * 1024 * 1024 {
                        return Err(unavailable("runtime response exceeds limit"));
                    }
                    *started = true;
                    reading.armed = false;
                    writer.write_all(data).await.map_err(|_| Failure::Closed)?;
                }
                if total == 0 {
                    let failure = self.state.lock().unwrap().failure.clone();
                    return Err(inference_failure(failure, "runtime exited before response"));
                }
                Ok(status == OK)
            }
            .await;
            reading.armed = false;
            match relay {
                Ok(accepted) => {
                    if accepted && path != "/tokenize" {
                        if let Some(key) = &key {
                            engine.keep(key);
                        }
                        engine.cache_key = key;
                    }
                    return Ok(None);
                }
                Err(Failure::Closed) => return Err(Failure::Closed),
                Err(failure) => {
                    let retry = !*started
                        && (native_openvino || engine.auto_vulkan_key.is_some())
                        && allow_retry;
                    if native_openvino && !openvino_input_rejected {
                        self.reject_openvino_text(&mut engine);
                    }
                    self.reject_automatic_worker(
                        &mut engine,
                        "qualified Vulkan worker failed a request",
                    );
                    self.stop(&mut engine).await;
                    if !retry {
                        return Err(failure);
                    }
                    allow_retry = false;
                    native_openvino = false;
                    abort.armed = true;
                    self.start_for_request(&mut engine, &model, has_image)
                        .await?;
                    self.ensure_request_context(&mut engine, &model, path, &body)
                        .await?;
                    abort.armed = false;
                    body["cache_prompt"] = json!(false);
                }
            }
        }
    }

    pub async fn transcribe(
        &self,
        body: Map<String, Value>,
        benchmark: bool,
    ) -> Result<Option<(u16, Value)>, Failure> {
        self.transcribe_on(body, benchmark, None).await
    }

    /// Transcribes audio using an optional per-request runtime override (`cpu`, `vulkan`, `openvino-gpu`, `openvino-npu`, or `auto`).
    pub async fn transcribe_on(
        &self,
        body: Map<String, Value>,
        benchmark: bool,
        runtime_override: Option<&str>,
    ) -> Result<Option<(u16, Value)>, Failure> {
        let full = {
            let state = self.state.lock().unwrap();
            state.jobs >= Self::job_limit(&state.config)
        };
        if full {
            return Ok(Some((429, json!({"error": "local inference busy"}))));
        }
        let config = self.state.lock().unwrap().config.clone();
        let model = body
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        if config["models"].get(&model).and_then(|m| m.get("kind")) != Some(&json!("speech")) {
            return Err(bad("unknown speech model"));
        }
        let language = body.get("language").cloned().unwrap_or(json!("auto"));
        let language = language
            .as_str()
            .filter(|l| {
                *l == "auto"
                    || ((2..=3).contains(&l.len()) && l.bytes().all(|c| c.is_ascii_lowercase()))
            })
            .ok_or_else(|| bad("invalid speech language code"))?
            .to_owned();
        let effective_runtime = runtime_override
            .map(str::to_owned)
            .unwrap_or_else(|| self.speech_runtime_preference());
        let prefer_vulkan = effective_runtime == "vulkan"
            || (effective_runtime == "auto"
                && matches!(
                    config["processing_unit"].as_str(),
                    None | Some("auto" | "gpu")
                )
                && self.gpus.get().is_some_and(|g| !g.is_empty()));
        let plan = speech::Plan::new_with_gpu(&config, &model, &language, prefer_vulkan)?;
        let audio = base64::engine::general_purpose::STANDARD
            .decode(
                body.get("wav_base64")
                    .and_then(Value::as_str)
                    .unwrap_or_default(),
            )
            .map_err(|_| bad("invalid audio encoding"))?;
        if audio.len() > 2 * 1024 * 1024 {
            return Err(bad("audio too large"));
        }
        wav_shape(&audio)?;
        let Ok(_job) = self.admit() else {
            return Ok(Some((429, json!({"error": "local inference busy"}))));
        };
        self.app_text_preempt.notify_waiters();
        let mut engine = self.engine.write().await;
        self.stop(&mut engine).await;
        if let Some((text, elapsed, memory, backend)) = self
            .try_openvino_speech(&config, &model, &language, &audio, Some(&effective_runtime))
            .await
        {
            if benchmark {
                return Ok(Some((
                    200,
                    json!({
                        "audio_seconds": (audio.len() - 44) as f64 / 32_000.0,
                        "elapsed_seconds": elapsed.as_secs_f64(),
                        "memory_mib": memory,
                        "backend": backend,
                    }),
                )));
            }
            return Ok(Some((
                200,
                json!({"text": text.trim(), "model": model, "backend": backend}),
            )));
        }
        let mut backend = if plan.uses_gpu() { "vulkan" } else { "cpu" };
        let (text, elapsed, memory) = match self
            .run_speech(
                &plan,
                &config["models"][&model],
                &model,
                &audio,
                benchmark,
                None,
            )
            .await
        {
            Ok(result) => result,
            Err(_) if plan.uses_gpu() => {
                backend = "cpu";
                let cpu_plan = speech::Plan::new(&config, &model, &language)?;
                self.run_speech(
                    &cpu_plan,
                    &config["models"][&model],
                    &model,
                    &audio,
                    benchmark,
                    None,
                )
                .await?
            }
            Err(error) => return Err(error),
        };
        if benchmark {
            return Ok(Some((
                200,
                json!({
                    "audio_seconds": (audio.len() - 44) as f64 / 32_000.0,
                    "elapsed_seconds": elapsed.as_secs_f64(),
                    "memory_mib": memory,
                    "backend": backend,
                }),
            )));
        }
        Ok(Some((
            200,
            json!({"text": text.trim(), "model": model, "backend": backend}),
        )))
    }

    async fn run_speech(
        &self,
        plan: &speech::Plan,
        item: &Value,
        model: &str,
        audio: &[u8],
        benchmark: bool,
        leaf: Option<&crate::scheduler::cgroup::Leaf>,
    ) -> Result<(String, Duration, f64), Failure> {
        let scratch = tempfile_dir(&self.directory)
            .map_err(|_| unavailable("speech workspace unavailable"))?;
        let _cleanup = Speech {
            supervisor: self,
            scratch: scratch.clone(),
        };
        let (wav, input) = plan
            .input(audio, &scratch)
            .map_err(|_| unavailable("speech workspace unavailable"))?;
        let cpus = self.auxiliary_cpus();
        let args = plan.args(item, &wav, &scratch, cpus.len());
        let env = [
            (
                "LD_LIBRARY_PATH".to_owned(),
                Path::new(plan.cli())
                    .parent()
                    .unwrap()
                    .to_string_lossy()
                    .into_owned(),
            ),
            (
                "PATH".to_owned(),
                std::env::var("PATH").unwrap_or_else(|_| "/usr/bin".into()),
            ),
            ("OMP_NUM_THREADS".to_owned(), cpus.len().to_string()),
        ];
        let started = Instant::now();
        let mut child = spawn(
            &args,
            &env,
            cpus,
            input,
            plan.output(&scratch).as_deref(),
            false,
            leaf,
        )
        .map_err(|_| unavailable("speech runtime could not start"))?;
        {
            let mut s = self.state.lock().unwrap();
            s.pid = child.id();
            s.loaded = Some(model.to_owned());
            s.backend = Some("cpu".into());
            s.failure = None;
        }
        self.started.notify_one();
        let wait = tokio::time::timeout(Duration::from_secs(120), child.wait());
        let (status, memory) = if benchmark {
            benchmark::measure_memory(self, wait).await
        } else {
            (wait.await, 0.0)
        };
        let status = match status {
            Ok(Ok(status)) => status,
            _ => {
                let _ = child.kill().await;
                return Err(unavailable("speech inference timed out"));
            }
        };
        // Clear the PID immediately after reaping so the monitor cannot
        // signal an unrelated process that reuses it.
        self.state.lock().unwrap().pid = None;
        let failure = self.state.lock().unwrap().failure.clone();
        let text = status
            .success()
            .then(|| plan.transcript(&scratch))
            .flatten()
            .ok_or_else(|| {
                unavailable(failure.unwrap_or_else(|| "speech inference failed".into()))
            })?;
        Ok((text, started.elapsed(), memory))
    }

    /// Enforce the RAM budget and unload an idle worker.
    pub async fn monitor(self: Arc<Self>) {
        loop {
            let pid = self.state.lock().unwrap().pid;
            if pid.is_some() {
                tokio::time::sleep(Duration::from_secs(1)).await;
            } else {
                tokio::select! {
                    () = tokio::time::sleep(Duration::from_secs(5)) => {}
                    () = self.started.notified() => continue,
                }
            }
            let Some(pid) = self.state.lock().unwrap().pid else {
                // A worker killed by an aborted request is reaped once the engine is free.
                if let Ok(mut engine) = self.engine.try_write()
                    && engine.child.is_some()
                {
                    self.stop(&mut engine).await;
                }
                continue;
            };
            let (rss, driver) = (rss_mib(pid), driver_ram_mib(pid));
            let (over, idle_seconds) = {
                let mut s = self.state.lock().unwrap();
                s.peak_rss_mib = s.peak_rss_mib.max(rss);
                s.peak_driver_ram_mib = s.peak_driver_ram_mib.max(driver);
                // Summed conservatively: some driver buffers may also appear in RSS.
                let over = rss + driver > s.worker_memory_mib();
                if over {
                    if s.jobs > 0 && s.failure.as_deref() != Some(MEMORY_BUDGET_EXCEEDED) {
                        eprintln!("inference-memory: stopped");
                    }
                    s.failure = Some(MEMORY_BUDGET_EXCEEDED.into());
                }
                (over, policy::get_u64(&s.config, "idle_seconds", 60))
            };
            let idle_seconds = self
                .idle_policy
                .lock()
                .unwrap()
                .upgrade()
                .map(|scheduler| scheduler.idle_grace_seconds())
                .unwrap_or(idle_seconds);
            if over {
                self.kill_worker();
                if let Ok(mut engine) = self.engine.try_write() {
                    self.reject_openvino_text(&mut engine);
                    self.reject_automatic_worker(
                        &mut engine,
                        "qualified Vulkan worker exceeded budget",
                    );
                    self.stop(&mut engine).await;
                }
            } else if let Ok(mut engine) = self.engine.try_write() {
                let idle_limit = if engine.preloaded {
                    idle_seconds.min(PRELOAD_IDLE_SECONDS)
                } else {
                    idle_seconds
                };
                let should_stop = {
                    let state = self.state.lock().unwrap();
                    state.jobs == 0
                        && (state.last_used.elapsed() > Duration::from_secs(idle_limit)
                            || available_memory_mib()
                                .is_some_and(|mib| mib < IDLE_MEMORY_RESERVE_MIB))
                };
                if should_stop {
                    self.stop(&mut engine).await;
                    self.openvino_requested.notify_one();
                }
            }
        }
    }

    /// Shares the scheduler's idle grace with the legacy Chat runtime.
    pub fn set_idle_policy(&self, scheduler: std::sync::Weak<crate::scheduler::Scheduler>) {
        *self.idle_policy.lock().unwrap() = scheduler;
    }

    pub(crate) async fn control_preference(
        &self,
        key: &str,
        value: &str,
    ) -> Result<Value, enzimos_ai_ipc::Failure> {
        let revision = self.preferences.lock().unwrap().revision.clone();
        let body = Map::from_iter([
            ("schema_version".into(), json!(1)),
            ("revision".into(), json!(revision)),
            ("preferences".into(), json!({key: value})),
        ]);
        match self.configure(&body).await {
            Ok(Some((200, _))) => Ok(json!({})),
            Ok(Some((409, message))) => Err(enzimos_ai_ipc::Failure::busy(
                message["error"].as_str().unwrap_or("inference busy"),
                1000,
            )),
            Err(error) => Err(control_failure(error)),
            _ => Err(enzimos_ai_ipc::Failure::internal("internal")),
        }
    }

    pub(crate) fn control_models(&self, service: Option<&str>) -> Vec<Value> {
        let state = self.state.lock().unwrap();
        let config = &state.config;
        config["models"].as_object().into_iter().flatten().filter_map(|(id, model)| {
            let speech = policy::kind(config, id) == "speech";
            let services: &[&str] = if speech { &["transcription", "dictation"] } else { &["chat"] };
            if service.is_some_and(|s| !services.contains(&s)) {
                return None;
            }
            let default = if speech { "default_speech_model" } else { "default_model" };
            let runtimes = if speech {
                vec!["cpu".to_owned()]
            } else {
                config["runtimes"].as_object().into_iter().flatten().map(|(key, _)| key.clone()).collect()
            };
            let source = if model["path"].as_str().is_some_and(|path| path.starts_with("/usr/")) { "system" } else { "user" };
            Some(json!({
                "id": id, "title": model["title"].as_str().unwrap_or(id),
                "services": services, "installed": true, "downloadable": false, "source": source,
                "selected_for": if config[default] == *id { services } else { &[] },
                "runtimes": runtimes, "removable": false,
            }))
        }).collect()
    }

    async fn configure(&self, body: &Map<String, Value>) -> Result<Option<(u16, Value)>, Failure> {
        let current = self.state.lock().unwrap().config.clone();
        if let Some(unit) = body
            .get("preferences")
            .and_then(|p| p["processing_unit"].as_str())
            && !self.processing_units(&current).contains(&unit)
        {
            return Err(bad("processing unit unavailable"));
        }
        let busy = || {
            Ok(Some((
                409,
                json!({"error": "inference jobs active; retry after completion"}),
            )))
        };
        if self.state.lock().unwrap().jobs > 0 {
            return busy();
        }
        let mut engine = self.engine.write().await;
        if self.state.lock().unwrap().jobs > 0 {
            return busy();
        }
        let (snapshot, value) = {
            let mut preferences = self.preferences.lock().unwrap();
            let snapshot = preferences.commit(body).map_err(|e| match e {
                preferences::Error::Conflict(m) => Failure::Conflict(m),
                preferences::Error::Invalid(m) => Failure::Bad(m),
            })?;
            (snapshot, preferences.value.clone())
        };
        {
            let mut s = self.state.lock().unwrap();
            let mut config = self.base.lock().unwrap().clone();
            for (k, v) in &value {
                config[k] = v.clone();
            }
            s.hw["worker_cpus"] = json!(cpu_budget(config["cpu_threads"].as_u64()));
            s.config = config;
        }
        self.stop(&mut engine).await;
        let mut s = self.state.lock().unwrap();
        s.backend = None;
        s.profile = Value::Null;
        s.failure = None;
        Ok(Some((200, snapshot)))
    }

    fn install_reloaded_base(&self, config: Value, overwrite_prefs: bool) {
        *self.base.lock().unwrap() = config.clone();
        let merged = {
            let mut prefs = self.preferences.lock().unwrap();
            prefs.set_validator(build_preferences_validator(config.clone()));
            if overwrite_prefs {
                for key in [
                    "backend",
                    "default_model",
                    "memory_mib",
                    "idle_seconds",
                    "gpu_device",
                ] {
                    if let Some(v) = config.get(key) {
                        prefs.value.insert(key.to_owned(), v.clone());
                    }
                }
            } else {
                // Keep user preferences merged, dropping any that are no longer valid under the new base.
                if let Some(b) = prefs.value.get("backend").and_then(Value::as_str)
                    && b != "auto"
                    && config["runtimes"].get(b).is_none()
                {
                    prefs.value.insert("backend".into(), json!("auto"));
                }
                if !policy::valid_text_default(&config, &prefs.value["default_model"]) {
                    prefs
                        .value
                        .insert("default_model".into(), config["default_model"].clone());
                }
            }
            let mut effective = config;
            for (k, v) in &prefs.value {
                effective[k] = v.clone();
            }
            effective
        };
        let mut s = self.state.lock().unwrap();
        s.hw["worker_cpus"] = json!(cpu_budget(merged["cpu_threads"].as_u64()));
        s.config = merged;
    }

    async fn reload_config(&self) -> Result<Option<(u16, Value)>, Failure> {
        let busy = || {
            Ok(Some((
                409,
                json!({"error": "inference jobs active; retry after completion"}),
            )))
        };
        if self.state.lock().unwrap().jobs > 0 {
            return busy();
        }
        let mut engine = self.engine.write().await;
        if self.state.lock().unwrap().jobs > 0 {
            return busy();
        }
        let Some(path) = self.config_path.lock().unwrap().clone() else {
            return Err(bad("no configuration path to reload"));
        };
        let raw =
            std::fs::read(&path).map_err(|e| unavailable(format!("cannot read config: {e}")))?;
        let mut config: Value =
            serde_json::from_slice(&raw).map_err(|e| bad(format!("invalid config JSON: {e}")))?;
        crate::models::adopt_vulkan(&mut config, Path::new(crate::models::RUNTIMES));
        let config = policy::usable(&config, true);
        policy::validate(&config, true).map_err(bad)?;
        self.install_reloaded_base(config, false);
        self.stop(&mut engine).await;
        {
            let mut s = self.state.lock().unwrap();
            s.backend = None;
            s.profile = Value::Null;
            s.failure = None;
        }
        let scheduler = self.idle_policy.lock().unwrap().upgrade();
        if let Some(scheduler) = scheduler {
            let _ = scheduler.reload_memory_policy().await;
        }
        Ok(Some((200, json!({"reloaded": true}))))
    }

    async fn apply_config(
        &self,
        body: &Map<String, Value>,
    ) -> Result<Option<(u16, Value)>, Failure> {
        let busy = || {
            Ok(Some((
                409,
                json!({"error": "inference jobs active; retry after completion"}),
            )))
        };
        if self.state.lock().unwrap().jobs > 0 {
            return busy();
        }
        let mut engine = self.engine.write().await;
        if self.state.lock().unwrap().jobs > 0 {
            return busy();
        }

        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Apply {
            backend: Option<String>,
            gpu_device: Option<String>,
            default_model: Option<String>,
            memory_mib: Option<u64>,
            idle_seconds: Option<u64>,
            max_concurrent: Option<u64>,
            multi_gpu_split: Option<bool>,
            models: Option<std::collections::BTreeMap<String, Model>>,
            memory_policy: Option<Limits>,
        }
        #[derive(serde::Deserialize, serde::Serialize)]
        #[serde(deny_unknown_fields)]
        struct Model {
            path: PathBuf,
            sha256: String,
            #[serde(default, skip_serializing_if = "Option::is_none")]
            kind: Option<String>,
            #[serde(default, skip_serializing_if = "Option::is_none")]
            title: Option<String>,
            #[serde(default, skip_serializing_if = "Option::is_none")]
            architecture: Option<String>,
            #[serde(default, skip_serializing_if = "Option::is_none")]
            supports_reasoning: Option<bool>,
            #[serde(default, skip_serializing_if = "Option::is_none")]
            embeddings: Option<bool>,
            #[serde(default, skip_serializing_if = "Option::is_none")]
            context: Option<u64>,
        }
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Limits {
            cap_mib: Option<u64>,
            gpu_cap_mib: Option<u64>,
            idle_unload_seconds: Option<u64>,
        }
        let req: Apply =
            serde_json::from_value(Value::Object(body.clone())).map_err(|e| bad(e.to_string()))?;
        if body.contains_key("backend") && req.backend.is_none() {
            return Err(bad("invalid backend"));
        }
        let prev = self.base.lock().unwrap().clone();
        let mut runtimes = prev
            .get("runtimes")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        for rt in policy::BACKENDS {
            if !runtimes.contains_key(rt) {
                let bin = Path::new(crate::models::RUNTIMES)
                    .join(rt)
                    .join("llama-server");
                if bin.is_file() {
                    runtimes.insert(rt.to_owned(), json!({"server": bin.to_string_lossy()}));
                }
            }
        }

        let mut config = prev.as_object().cloned().unwrap_or_default();
        config.insert("runtimes".into(), Value::Object(runtimes));
        // Adopt installed Vulkan runtime if available before validating `backend`.
        let mut config_val = Value::Object(config);
        crate::models::adopt_vulkan(&mut config_val, Path::new(crate::models::RUNTIMES));

        // Validate `backend` before writing anything.
        let backend = req
            .backend
            .as_deref()
            .unwrap_or_else(|| prev["backend"].as_str().unwrap_or("auto"));
        if backend != "auto" && config_val["runtimes"].get(backend).is_none() {
            return Err(bad(format!(
                "requested runtime '{backend}' is not installed"
            )));
        }
        config_val["backend"] = json!(backend);
        if body.contains_key("gpu_device") {
            config_val["gpu_device"] = json!(req.gpu_device);
        }
        if !config_val["gpu_device"].is_null()
            && !config_val["gpu_device"]
                .as_str()
                .is_some_and(policy::valid_device_name)
        {
            return Err(bad("invalid GPU device"));
        }
        let mut skipped_default = false;
        if let Some(models) = req.models {
            let store = self
                .effective_models_dir()
                .and_then(|d| d.canonicalize().ok());
            let mut registry = prev["models"].as_object().cloned().unwrap_or_default();
            registry.retain(|_, entry| entry["kind"] == "speech");
            for (id, model) in models {
                if policy::pool_blocked(&model.path) {
                    skipped_default |= req.default_model.as_ref() == Some(&id);
                    continue;
                }
                if registry.contains_key(&id) || model.kind.as_deref().is_some_and(|k| k != "llm") {
                    return Err(bad("only text models can be managed"));
                }
                let root = store
                    .as_deref()
                    .ok_or_else(|| bad("model store unavailable"))?;
                if (model.path.parent() != Some(root) && !pool_model(&model.path))
                    || model.path.canonicalize().ok().as_ref() != Some(&model.path)
                    || !model.path.is_file()
                {
                    return Err(bad("expected a regular file in the model store"));
                }
                registry.insert(id, json!(model));
            }
            config_val["models"] = Value::Object(registry);
        }
        if body.contains_key("default_model")
            || config_val["default_model"]
                .as_str()
                .is_some_and(|id| config_val["models"].get(id).is_none())
        {
            config_val["default_model"] = if skipped_default {
                json!(
                    config_val["models"]
                        .as_object()
                        .and_then(|m| m.keys().find(|k| policy::kind(&config_val, k) == "llm"))
                )
            } else {
                json!(req.default_model)
            };
        }
        if let Some(v) = req.memory_mib {
            config_val["memory_mib"] = json!(v);
        }
        if let Some(v) = req.idle_seconds {
            config_val["idle_seconds"] = json!(v);
        }
        if let Some(v) = req.max_concurrent {
            if !(1..=8).contains(&v) {
                return Err(bad("invalid concurrency"));
            }
            config_val["max_concurrent"] = json!(v);
        }
        if let Some(v) = req.multi_gpu_split {
            config_val["multi_gpu_split"] = json!(v);
        }
        policy::validate(&config_val, true).map_err(bad)?;
        let path = self
            .config_path
            .lock()
            .unwrap()
            .clone()
            .ok_or_else(|| unavailable("no configuration path"))?;
        let bytes = serde_json::to_vec_pretty(&config_val).map_err(|e| bad(e.to_string()))?;
        let scheduler = self.idle_policy.lock().unwrap().upgrade();
        let applied_mem_policy = if let Some(mp) = req.memory_policy {
            let sched = scheduler
                .as_ref()
                .ok_or_else(|| unavailable("no memory scheduler"))?;
            Some(
                sched
                    .commit_config(
                        &path,
                        &bytes,
                        mp.cap_mib,
                        mp.gpu_cap_mib,
                        mp.idle_unload_seconds,
                    )
                    .map_err(unavailable)?,
            )
        } else {
            crate::scheduler::memory_policy::write_private_atomic(&path, &bytes)
                .map_err(|e| unavailable(format!("cannot persist config: {e}")))?;
            None
        };
        // Both persisted cleanly: now commit in-memory state and stop the old worker.
        self.install_reloaded_base(config_val, true);
        self.stop(&mut engine).await;
        {
            let mut s = self.state.lock().unwrap();
            s.backend = None;
            s.profile = Value::Null;
            s.failure = None;
        }

        let mut reply = json!({"applied": true});
        if let Some(stored) = applied_mem_policy {
            if let Some(sched) = scheduler {
                sched.apply_cap().await;
            }
            reply["memory_policy"] = json!({
                "schema": stored.schema,
                "revision": stored.revision,
                "cap_mib": stored.cap_mib,
                "gpu_cap_mib": stored.gpu_cap_mib,
                "idle_unload_seconds": stored.idle_unload_seconds,
            });
        }
        Ok(Some((200, reply)))
    }

    fn status(&self) -> Value {
        let config = self.state.lock().unwrap().config.clone();
        let devices = self.openvino_devices(&config);
        let units = self.processing_units(&config);
        let hardware = self.acceleration_status(devices.as_ref());
        let (calibration, calibration_last) = self.calibration.snapshot();
        let calibration_available = self.calibration_available(&config);
        let calibration_queued = self
            .calibration_pending
            .load(std::sync::atomic::Ordering::Relaxed)
            && calibration.is_none();
        let calibration_stale = self.calibration_stale(&config);
        let s = self.state.lock().unwrap();
        json!({"ready": true, "loaded_model": s.loaded, "backend": s.backend, "installed_runtimes": s.config["runtimes"].as_object().map(|r| r.keys().cloned().collect::<Vec<_>>()).unwrap_or_default(),
               "gpus": self.gpus.get().map(|gpus| gpus.iter().map(|gpu| json!({"runtime": gpu.runtime, "id": gpu.id, "name": gpu.name, "memory_mib": gpu.memory_mib})).collect::<Vec<_>>()).unwrap_or_default(),
               "profile": s.profile, "processing_units": units, "acceleration_hardware": hardware, "acceleration_discovery": self.acceleration_discovery(), "calibration": calibration, "calibration_last": calibration_last, "calibration_available": calibration_available, "calibration_queued": calibration_queued, "calibration_stale": calibration_stale, "jobs": s.jobs, "worker_cpus": s.hw["worker_cpus"], "peak_worker_rss_mib": s.peak_rss_mib, "peak_driver_ram_mib": s.peak_driver_ram_mib, "failure": s.failure})
    }

    pub async fn serve(self: Arc<Self>, listener: UnixListener) {
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                // Back off on descriptor exhaustion instead of spinning.
                tokio::time::sleep(std::time::Duration::from_millis(100)).await;
                continue;
            };
            let supervisor = self.clone();
            tokio::spawn(async move { supervisor.client(stream).await });
        }
    }

    async fn client(&self, stream: UnixStream) {
        let clients = {
            let mut s = self.state.lock().unwrap();
            s.clients += 1;
            s.clients
        };
        let uid = stream.peer_cred().map(|c| c.uid()).ok();
        let (mut reader, mut writer) = stream.into_split();
        let mut started = false;
        let result = if clients > 16 {
            Ok(Some((429, json!({"error": "too many connections"}))))
        } else if uid != Some(self.uid) {
            Ok(Some((403, json!({"error": "peer UID refused"}))))
        } else {
            self.handle(&mut reader, &mut writer, &mut started).await
        };
        let response = match result {
            Ok(response) => response,
            Err(Failure::Closed) => None,
            Err(Failure::Conflict(m)) => Some((409, json!({"error": m}))),
            Err(Failure::Bad(m)) => Some((400, json!({"error": m}))),
            Err(Failure::Unavailable(m)) => Some((503, json!({"error": m}))),
            Err(Failure::ModelLoad(code)) => Some((503, json!({"error": {"code":code}}))),
        };
        if let Some((status, body)) = response.filter(|_| !started) {
            let _ = http::reply(&mut writer, status, &body).await;
        }
        let _ = writer.shutdown().await;
        self.state.lock().unwrap().clients -= 1;
    }

    async fn handle(
        &self,
        reader: &mut tokio::net::unix::OwnedReadHalf,
        writer: &mut OwnedWriteHalf,
        started: &mut bool,
    ) -> Result<Option<(u16, Value)>, Failure> {
        let request = http::read_head(reader).await.map_err(|e| {
            if e == "connection closed" {
                Failure::Closed
            } else {
                bad(e)
            }
        })?;
        if request.headers.contains_key("transfer-encoding") {
            return Err(bad("chunked input unsupported"));
        }
        let path = request.path.as_str();
        if request.method == "GET" {
            return match path {
                "/v1/preferences" => Ok(Some((200, self.preferences.lock().unwrap().snapshot()))),
                "/health" | "/status" => Ok(Some((200, self.status()))),
                "/v1/models" => {
                    let (config, hw, loaded, loaded_backend) = {
                        let s = self
                            .state
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        (
                            s.config.clone(),
                            s.hw.clone(),
                            s.loaded.clone(),
                            s.backend.clone(),
                        )
                    };
                    let data = config["models"].as_object().into_iter().flatten().filter(|(_,m)| !m["path"].as_str().is_some_and(|p|policy::pool_blocked(Path::new(p)))).map(|(id, m)| {
                        let mut entry = json!({"id": id, "object": "model", "kind": m.get("kind").cloned().unwrap_or_else(|| json!("llm"))});
                        if entry["kind"] == "llm" {
                            let effective_backend = if loaded.as_deref() == Some(id.as_str()) {
                                loaded_backend.clone()
                            } else {
                                None
                            }
                            .or_else(|| {
                                policy::execution_plan(&config, id, &hw)
                                    .ok()
                                    .and_then(|plan| plan["backend"].as_str().map(str::to_owned))
                            })
                            .unwrap_or_else(|| "cpu".to_owned());
                            let context = policy::context_for_model_on_backend(
                                &config,
                                id,
                                &effective_backend,
                            );
                            entry["context"] = json!(context);
                            entry["parallel"] = json!(policy::parallel_slots(&config, context));
                            if let Some(limits) = policy::model_limits(&config, id) {
                                entry["max_context"] = json!(limits.max_context);
                                entry["kv_bytes_per_token"] = json!(limits.kv_bytes_per_token);
                            }
                            if let Some(bytes) = m["path"].as_str().and_then(|path| std::fs::metadata(path).ok()).map(|meta| meta.len()) {
                                entry["file_mib"] = json!(bytes.div_ceil(1_048_576));
                            }
                            let caps = policy::model_capabilities(&config, id);
                            if let Some(arch) = m.get("architecture").and_then(Value::as_str).or_else(|| caps.as_ref().and_then(|c| c.architecture.as_deref())) {
                                entry["architecture"] = json!(arch);
                            }
                            if let Some(has_tpl) = m.get("has_chat_template").and_then(Value::as_bool).or_else(|| caps.as_ref().map(|c| c.has_chat_template)) {
                                entry["has_chat_template"] = json!(has_tpl);
                            }
                            if let Some(tools) = m.get("supports_tools").and_then(Value::as_bool).or_else(|| caps.as_ref().map(|c| c.supports_tools)) {
                                entry["supports_tools"] = json!(tools);
                            }
                            if let Some((levels, default_level)) = policy::reasoning_levels(&config, id) {
                                entry["supports_reasoning"] = json!(true);
                                entry["supported_reasoning_levels"] = json!(levels);
                                entry["default_reasoning_level"] = json!(default_level);
                            } else {
                                entry["supports_reasoning"] = json!(false);
                            }
                            if policy::projector(&config, id).is_some() {
                                entry["vision"] = json!(true);
                                entry["image_side"] = json!(image_side(&effective_backend, context));
                            }
                            entry["supports_embeddings"] =
                                json!(policy::supports_embeddings(&config, id));
                        }
                        let title = match m.get("title").and_then(Value::as_str) {
                            // Existing registries store the artifact stem for the bundled Whisper model.
                            Some("ggml-base-q5_1")
                                if id == "whisper-base"
                                    && entry["kind"] == "speech"
                                    && m["architecture"] == "whisper" =>
                            {
                                Some("Whisper base")
                            }
                            title => title,
                        };
                        if let Some(title) = title {
                            entry["title"] = json!(title);
                        }
                        if let Some(architecture) = m.get("architecture") {
                            entry["architecture"] = architecture.clone();
                        }
                        if config["default_model"] == *id || config["default_speech_model"] == *id {
                            entry["default"] = json!(true);
                        }
                        entry
                    }).collect::<Vec<_>>();
                    let mut response = json!({"object": "list", "data": data});
                    if std::env::var_os("ENZIMOS_SERVER_MODEL_POOLS").is_some() {
                        response["pool_models"] = json!(true);
                    }
                    Ok(Some((200, response)))
                }
                _ => Err(bad("unsupported request")),
            };
        }
        if request.method != "POST" {
            return Err(bad("unsupported request"));
        }
        let limit = if matches!(
            path,
            "/v1/preferences"
                | "/v1/models/benchmark"
                | "/v1/calibration/run"
                | "/v1/config/reload"
        ) {
            4096
        } else if path == "/v1/config/apply" {
            256 * 1024
        } else if path == "/v1/models/warmup" {
            PREFIX_LIMIT
        } else {
            3 * 1024 * 1024
        };
        let body = http::read_body(reader, &request, limit)
            .await
            .map_err(|e| {
                if e == "connection closed" {
                    Failure::Closed
                } else {
                    bad(e)
                }
            })?;
        let body = body.as_object().cloned().unwrap_or_default();
        if path == "/v1/preferences" {
            return self.configure(&body).await;
        }
        if path == "/v1/config/reload" {
            return self.reload_config().await;
        }
        if path == "/v1/config/apply" {
            return self.apply_config(&body).await;
        }
        if path == "/v1/calibration/run" {
            return self.request_manual_calibration().await;
        }
        // A slow computer needs a while for a long answer. The gateway waits as long.
        let limit = Duration::from_secs(match path {
            "/v1/chat/completions" | "/completion" => 1800,
            _ => 600,
        });
        let operation = async {
            match path {
                "/v1/audio/transcriptions" => self.transcribe(body, false).await,
                "/v1/models/benchmark" => self.benchmark(body).await,
                "/v1/models/warmup" => self.warmup(body).await,
                _ => self.proxy(path, body, writer, started).await,
            }
        };
        tokio::select! {
            result = tokio::time::timeout(limit, operation) => result.map_err(|_| unavailable("request timed out"))?,
            () = client_gone(reader) => Err(Failure::Closed),
        }
    }
}

/// Resolves when the caller has really gone. A half-close (`SHUT_WR`) or
/// trailing bytes after the body are not cancellation; after end of input
/// the socket is polled for a full hangup instead.
#[allow(unsafe_code, reason = "Linux syscall ABI (poll).")]
async fn client_gone(reader: &mut tokio::net::unix::OwnedReadHalf) {
    use std::os::fd::AsRawFd;
    let mut discard = [0u8; 4096];
    let mut extra = 0usize;
    loop {
        match reader.read(&mut discard).await {
            Ok(0) => break,
            Ok(n) if extra + n <= 65536 => extra += n,
            _ => return,
        }
    }
    let fd = reader.as_ref().as_raw_fd();
    loop {
        tokio::time::sleep(Duration::from_secs(1)).await;
        let mut poll = libc::pollfd {
            fd,
            events: 0,
            revents: 0,
        };
        if unsafe { libc::poll(&mut poll, 1, 0) } != 0
            && poll.revents & (libc::POLLHUP | libc::POLLERR) != 0
        {
            return;
        }
    }
}

/// 16 kHz mono 16-bit PCM WAV, at most 60 seconds.
pub fn wav_shape(audio: &[u8]) -> Result<(), Failure> {
    let refuse = || bad("16kHz mono PCM WAV, at most 60s required");
    if audio.len() < 12 || &audio[..4] != b"RIFF" || &audio[8..12] != b"WAVE" {
        return Err(refuse());
    }
    let container = u32::from_le_bytes(audio[4..8].try_into().unwrap()) as usize;
    if container.checked_add(8) != Some(audio.len()) {
        return Err(refuse());
    }
    let (mut offset, mut format, mut frames) = (12usize, None, None);
    while offset < audio.len() {
        let header = audio
            .get(offset..offset.checked_add(8).ok_or_else(refuse)?)
            .ok_or_else(refuse)?;
        let id = &header[..4];
        let size = u32::from_le_bytes(header[4..8].try_into().unwrap()) as usize;
        let start = offset + 8;
        let end = start.checked_add(size).ok_or_else(refuse)?;
        let data = audio.get(start..end).ok_or_else(refuse)?;
        if id == b"fmt " {
            if format.is_some() || data.len() < 16 {
                return Err(refuse());
            }
            let u16_at = |i: usize| u16::from_le_bytes([data[i], data[i + 1]]);
            let u32_at = |i: usize| u32::from_le_bytes(data[i..i + 4].try_into().unwrap());
            format = Some((u16_at(0), u16_at(2), u32_at(4), u16_at(14)));
            if u32_at(8) != 32_000 || u16_at(12) != 2 {
                return Err(refuse());
            }
        } else if id == b"data" {
            if frames.is_some() || size == 0 || size % 2 != 0 {
                return Err(refuse());
            }
            frames = Some(size / 2);
        }
        offset = end.checked_add(size & 1).ok_or_else(refuse)?;
        if offset > audio.len() {
            return Err(refuse());
        }
    }
    match (format, frames) {
        (Some((1, 1, 16000, 16)), Some(frames)) if frames <= 16000 * 60 => Ok(()),
        _ => Err(refuse()),
    }
}

fn tempfile_dir(parent: &Path) -> std::io::Result<PathBuf> {
    let path = parent.join(format!(
        "speech-{}",
        enzimos_platform::files::random_hex(8).map_err(|_| std::io::Error::other("random"))?
    ));
    std::fs::DirBuilder::new().mode_private().create(&path)?;
    Ok(path)
}

trait Private {
    fn mode_private(&mut self) -> &mut Self;
}
impl Private for std::fs::DirBuilder {
    fn mode_private(&mut self) -> &mut Self {
        std::os::unix::fs::DirBuilderExt::mode(self, 0o700)
    }
}

/// Bind a new socket inside a private owned directory.
#[allow(unsafe_code, reason = "Linux syscall ABI (getuid, umask).")]
pub fn bind(path: &Path) -> Result<UnixListener, String> {
    let parent = path.parent().ok_or("socket directory required")?;
    let _ = std::fs::DirBuilder::new()
        .recursive(true)
        .mode_private()
        .create(parent);
    let m =
        std::fs::symlink_metadata(parent).map_err(|_| "private owned socket directory required")?;
    use std::os::unix::fs::MetadataExt;
    if !m.is_dir() || m.uid() != unsafe { libc::getuid() } || m.mode() & 0o077 != 0 {
        return Err("private owned socket directory required".into());
    }
    if path.exists() {
        return Err("socket already exists; refusing replacement".into());
    }
    unsafe { libc::umask(0o077) };
    let listener = UnixListener::bind(path).map_err(|_| "socket unavailable")?;
    std::fs::set_permissions(path, std::os::unix::fs::PermissionsExt::from_mode(0o600))
        .map_err(|_| "socket unavailable")?;
    Ok(listener)
}

fn live_profile_matches_winner(
    loaded_backend: Option<&str>,
    loaded_profile: &Value,
    winner: &str,
    saved_profile: Option<&Value>,
) -> bool {
    if loaded_backend != Some(winner) {
        return false;
    }
    let Some(saved) = saved_profile else {
        return true;
    };
    for key in ["ubatch_size", "load_mode", "repack", "context"] {
        if let Some(expected) = saved.get(key)
            && !expected.is_null()
            && loaded_profile.get(key) != Some(expected)
        {
            return false;
        }
    }
    true
}

/// The longer side a picture is best reduced to. Shared-memory GPUs read larger ones too slowly,
/// and a smaller context has no room for them.
fn image_side(backend: &str, context: u64) -> u32 {
    let own_memory = || {
        let machine = crate::scheduler::memory_policy::Machine::detect();
        machine
            .gpus
            .iter()
            .any(|gpu| !gpu.unified && gpu.vram_total_mib >= 4096)
    };
    if backend != "cpu" && context >= 8192 && own_memory() {
        1536
    } else {
        1024
    }
}

fn large_worker_cap(
    variant_worker_mib: Option<u64>,
    ram_total_mib: u64,
    base_memory_mib: u64,
) -> u64 {
    let safe_max = if ram_total_mib > 0 {
        crate::scheduler::memory_policy::safe_max_cap_mib(ram_total_mib)
    } else {
        policy::LARGE_WORKER_MIB
    };
    let wanted = variant_worker_mib.unwrap_or(policy::LARGE_WORKER_MIB);
    wanted.min(safe_max).max(base_memory_mib)
}

fn qwen_contexts(context: u64, backend: &str) -> Vec<u64> {
    match (backend, context) {
        ("cpu", _) | (_, ..=8192) => vec![context.min(8192)],
        _ => vec![context, 8192],
    }
}

fn resolve_launch_plan(
    config: &mut Value,
    model: &str,
    hw: &Value,
    runtime: Option<&str>,
    qualify: bool,
    saved: Option<(String, Option<Value>)>,
) -> Result<(Value, bool), Failure> {
    let auto_no_device = config["backend"].as_str().unwrap_or("auto") == "auto"
        && matches!(config["processing_unit"].as_str(), None | Some("auto"))
        && config["gpu_device"].is_null();
    let mut saved_profile: Option<Value> = None;
    if let Some(runtime) = runtime {
        config["backend"] = json!(runtime);
        config["processing_unit"] = json!("auto");
    } else if qualify
        && auto_no_device
        && let Some((winner, profile)) = saved
    {
        config["backend"] = json!(winner);
        saved_profile = profile;
    }
    let plan = if let Some(mut profile) = saved_profile {
        let winner = config["backend"].as_str().unwrap_or("cpu").to_owned();
        profile["backend"] = json!(winner);
        profile["calibrated"] = json!(true);
        if config["context"].is_null() && profile["context"].as_u64().is_some() {
            config["context"] = profile["context"].clone();
        }
        profile
    } else {
        execution_plan(config, model, hw).map_err(bad)?
    };
    let auto_uncalibrated = qualify
        && runtime.is_none()
        && auto_no_device
        && config["backend"].as_str().unwrap_or("auto") == "auto"
        && !plan["calibrated"].as_bool().unwrap_or(false);
    Ok((plan, auto_uncalibrated))
}

#[cfg(test)]
mod launch_plan_tests {
    use super::*;

    #[tokio::test]
    async fn deferred_busy_run_preserves_idle_timer_and_runs_once_after_unload() {
        let dir = tempfile::tempdir().unwrap();
        let model_file = dir.path().join("m.gguf");
        std::fs::write(&model_file, b"gguf").unwrap();
        let digest = policy::file_sha256(&model_file).unwrap();
        let server_file = dir.path().join("llama-cpu");
        std::fs::write(&server_file, b"bin").unwrap();
        let config = json!({
            "schema": 1,
            "backend": "auto",
            "processing_unit": "auto",
            "gpu_device": null,
            "context": null,
            "memory_mib": 1900,
            "idle_seconds": 300,
            "default_model": "lfm3-vl-2b",
            "models": {
                "lfm3-vl-2b": {
                    "path": model_file.to_string_lossy(),
                    "sha256": digest,
                }
            },
            "runtimes": {
                "cpu": {"server": server_file.to_string_lossy()},
            },
            "calibration": [],
        });
        let sup = Supervisor::new(config, dir.path(), None).unwrap();
        // Simulate a resident worker whose last_used is already past idle_limit.
        let old = Instant::now() - Duration::from_secs(600);
        {
            let mut s = sup.state.lock().unwrap();
            s.pid = Some(99999);
            s.last_used = old;
        }
        // Pending flag set while engine is busy.
        sup.calibration_pending
            .store(true, std::sync::atomic::Ordering::Relaxed);
        // Dropping a background job must NOT reset last_used or wake openvino_requested.
        {
            let _bg = sup.admit_background().unwrap();
        }
        assert_eq!(sup.state.lock().unwrap().last_used, old);
        assert!(
            tokio::time::timeout(Duration::from_millis(20), sup.openvino_requested.notified(),)
                .await
                .is_err(),
            "background job drop must not self-notify openvino_requested"
        );
        // Worker stays past idle timeout so idle_loop can unload it.
        assert!(sup.state.lock().unwrap().last_used.elapsed() >= Duration::from_secs(600));
        // Once unloaded (pid = None) and idle_loop notifies, calibration consumes pending once.
        sup.state.lock().unwrap().pid = None;
        sup.openvino_requested.notify_one();
        tokio::time::timeout(Duration::from_millis(50), sup.openvino_requested.notified())
            .await
            .expect("idle unload wakes monitor");
        assert!(
            sup.calibration_pending
                .swap(false, std::sync::atomic::Ordering::Relaxed)
        );
        assert!(
            !sup.calibration_pending
                .load(std::sync::atomic::Ordering::Relaxed)
        );
    }

    #[tokio::test]
    async fn oom_stderr_and_sigkill_propagate_to_state_failure() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let model_file = dir.path().join("model.gguf");
        std::fs::write(&model_file, b"weights").unwrap();
        let digest = policy::file_sha256(&model_file).unwrap();

        // 1. Worker logs OOM to stderr and exits 1
        let oom_server = dir.path().join("oom-server");
        std::fs::write(&oom_server, "#!/bin/sh\necho 'ggml_backend_cuda_buffer_type_alloc_buffer: failed to allocate buffer (out of memory)' >&2\nexit 1\n").unwrap();
        std::fs::set_permissions(&oom_server, std::fs::Permissions::from_mode(0o755)).unwrap();
        let config = json!({
            "schema": 1,
            "backend": "cpu",
            "gpu_device": null,
            "context": 4096,
            "memory_mib": 1900,
            "idle_seconds": 300,
            "default_model": "m",
            "models": {"m": {"path": model_file.to_string_lossy(), "sha256": digest}},
            "runtimes": {"cpu": {"server": oom_server.to_string_lossy()}},
            "calibration": [],
        });
        let sup = Supervisor::new(config.clone(), dir.path(), None).unwrap();
        let mut engine = sup.engine.write().await;
        let err = sup
            .launch_text(&mut engine, "m", &config, &json!({"backend": "cpu"}), None)
            .await
            .unwrap_err();
        assert!(matches!(err, Failure::ModelLoad("model-out-of-memory")));
        assert_eq!(
            sup.state.lock().unwrap().failure.as_deref(),
            Some(MEMORY_BUDGET_EXCEEDED)
        );
        drop(engine);

        // 2. Worker killed by SIGKILL (OOM killer / earlyoom) with empty stderr
        let kill_server = dir.path().join("kill-server");
        std::fs::write(&kill_server, "#!/bin/sh\nkill -9 $$\n").unwrap();
        std::fs::set_permissions(&kill_server, std::fs::Permissions::from_mode(0o755)).unwrap();
        let mut kill_cfg = config;
        kill_cfg["runtimes"]["cpu"]["server"] = json!(kill_server.to_string_lossy());
        let sup2 = Supervisor::new(kill_cfg.clone(), dir.path(), None).unwrap();
        let mut engine2 = sup2.engine.write().await;
        let err2 = sup2
            .launch_text(
                &mut engine2,
                "m",
                &kill_cfg,
                &json!({"backend": "cpu"}),
                None,
            )
            .await
            .unwrap_err();
        assert!(matches!(err2, Failure::ModelLoad("model-out-of-memory")));
        assert_eq!(
            sup2.state.lock().unwrap().failure.as_deref(),
            Some(MEMORY_BUDGET_EXCEEDED)
        );
    }

    #[tokio::test]
    async fn apply_and_reload_config_persists_ai_memory_rebuilds_validator_and_preserves_prefs() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let state_dir = dir.path().join("state");
        let models_dir = dir.path().join("data/models");
        std::fs::create_dir_all(&state_dir).unwrap();
        std::fs::create_dir_all(&models_dir).unwrap();
        let config_path = dir.path().join("inference.json");
        let model_a = models_dir.join("a.gguf");
        let model_b = models_dir.join("b.gguf");
        std::fs::write(&model_a, b"model-a-bytes").unwrap();
        std::fs::write(&model_b, b"model-b-bytes").unwrap();
        let sha_a = policy::file_sha256(&model_a).unwrap();
        let sha_b = policy::file_sha256(&model_b).unwrap();
        let dummy_srv = dir.path().join("llama-server");
        std::fs::write(&dummy_srv, "#!/bin/sh\nexit 0\n").unwrap();
        std::fs::set_permissions(&dummy_srv, std::fs::Permissions::from_mode(0o755)).unwrap();

        let base_cfg = json!({
            "schema": 1,
            "backend": "cpu",
            "gpu_device": null,
            "context": 4096,
            "memory_mib": 1900,
            "idle_seconds": 300,
            "default_model": "a",
            "models": {"a": {"path": model_a.to_string_lossy(), "sha256": sha_a, "kind": "llm"}},
            "runtimes": {"cpu": {"server": dummy_srv.to_string_lossy()}},
        });
        std::fs::write(&config_path, serde_json::to_vec_pretty(&base_cfg).unwrap()).unwrap();

        let prefs_path = state_dir.join("preferences.json");
        std::fs::set_permissions(&state_dir, std::fs::Permissions::from_mode(0o700)).unwrap();
        let scheduler = crate::scheduler::Scheduler::new(crate::scheduler::Config::installed(
            Some(state_dir.clone()),
        ));
        let sup = Supervisor::new(base_cfg, dir.path(), Some(&prefs_path)).unwrap();
        sup.set_config_path(config_path.clone());
        sup.set_models_dir(models_dir.clone());
        sup.set_idle_policy(std::sync::Arc::downgrade(&scheduler));

        // 1. Apply config with new model "b" inside models_dir and memory_policy cap_mib=2048.
        let apply_body = json!({
            "backend": "cpu",
            "memory_mib": 2048,
            "idle_seconds": 120,
            "default_model": "b",
            "models": {
                "a": {"path": model_a.to_string_lossy(), "sha256": sha_a, "kind": "llm"},
                "b": {"path": model_b.to_string_lossy(), "sha256": sha_b, "kind": "llm", "embeddings": true}
            },
            "memory_policy": {
                "cap_mib": 2048,
                "idle_unload_seconds": 0
            }
        });
        let (status, reply) = sup
            .apply_config(apply_body.as_object().unwrap())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(status, 200);
        assert_eq!(reply["applied"], true);
        assert_eq!(reply["memory_policy"]["schema"], 1);
        assert_eq!(reply["memory_policy"]["revision"], 1);
        assert_eq!(reply["memory_policy"]["cap_mib"], 2048);

        // ai-memory.json must be mode 0600, schema 1, revision 1, and readable by Store::open.
        let mem_path = state_dir.join("ai-memory.json");
        let mode = std::fs::metadata(&mem_path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
        let reopened = crate::scheduler::memory_policy::Store::open(Some(mem_path.clone()));
        assert_eq!(reopened.stored.schema, 1);
        assert_eq!(reopened.stored.revision, 1);
        assert_eq!(reopened.stored.cap_mib, Some(2048));
        assert_eq!(scheduler.memory_policy_stored().cap_mib, Some(2048));
        assert!(scheduler.idle_grace_seconds() > 24 * 3600);

        // 2. Rebuilt preferences validator must accept the newly added model "b" and preserve cpu_threads.
        let rev = sup.preferences.lock().unwrap().revision.clone();
        let pref_body = json!({
            "schema_version": 1,
            "revision": rev,
            "preferences": {
                "cpu_threads": 2,
                "default_model": "b"
            }
        });
        let (pref_status, _) = sup
            .configure(pref_body.as_object().unwrap())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(pref_status, 200);
        assert_eq!(sup.state.lock().unwrap().config["cpu_threads"], 2);

        // 3. reload_config keeps user preference cpu_threads=2 merged and re-reads ai-memory.json.
        let mut updated_mem = reopened.stored;
        updated_mem.revision += 1;
        updated_mem.cap_mib = Some(1536);
        let mut mem_store = crate::scheduler::memory_policy::Store::open(Some(mem_path));
        mem_store.replace(updated_mem).unwrap();
        let (reload_status, _) = sup.reload_config().await.unwrap().unwrap();
        assert_eq!(reload_status, 200);
        assert_eq!(sup.state.lock().unwrap().config["cpu_threads"], 2);
        assert_eq!(scheduler.memory_policy_stored().cap_mib, Some(1536));
    }

    #[tokio::test]
    async fn apply_config_rejects_runtimes_external_paths_bad_backend_and_rolls_back_atomically() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let state_dir = dir.path().join("state");
        let models_dir = dir.path().join("data/models");
        let outside_dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(&state_dir).unwrap();
        std::fs::create_dir_all(&models_dir).unwrap();
        std::fs::set_permissions(&state_dir, std::fs::Permissions::from_mode(0o700)).unwrap();

        let config_path = dir.path().join("inference.json");
        let model_a = models_dir.join("a.gguf");
        let model_ext = outside_dir.path().join("evil.gguf");
        std::fs::write(&model_a, b"model-a").unwrap();
        std::fs::write(&model_ext, b"model-ext").unwrap();
        let sha_a = policy::file_sha256(&model_a).unwrap();
        let sha_ext = policy::file_sha256(&model_ext).unwrap();
        let dummy_srv = dir.path().join("llama-server");
        std::fs::write(&dummy_srv, "#!/bin/sh\nexit 0\n").unwrap();
        std::fs::set_permissions(&dummy_srv, std::fs::Permissions::from_mode(0o755)).unwrap();

        let base_cfg = json!({
            "schema": 1,
            "backend": "cpu",
            "gpu_device": null,
            "memory_mib": 1900,
            "idle_seconds": 300,
            "default_model": "a",
            "models": {"a": {"path": model_a.to_string_lossy(), "sha256": sha_a, "kind": "llm"}},
            "runtimes": {"cpu": {"server": dummy_srv.to_string_lossy()}},
        });
        std::fs::write(&config_path, serde_json::to_vec_pretty(&base_cfg).unwrap()).unwrap();

        let scheduler = crate::scheduler::Scheduler::new(crate::scheduler::Config::installed(
            Some(state_dir.clone()),
        ));
        let sup = Supervisor::new(base_cfg, dir.path(), None).unwrap();
        sup.set_config_path(config_path.clone());
        sup.set_models_dir(models_dir.clone());
        sup.set_idle_policy(std::sync::Arc::downgrade(&scheduler));

        // 1. Rejects caller-supplied runtimes (no arbitrary executable injection).
        let with_runtimes = json!({
            "runtimes": {"cpu": {"server": "/bin/sh"}},
            "backend": "cpu"
        });
        assert!(matches!(
            sup.apply_config(with_runtimes.as_object().unwrap()).await,
            Err(Failure::Bad(_))
        ));

        // 2. Rejects model paths outside models_dir.
        let ext_model = json!({
            "models": {
                "evil": {"path": model_ext.to_string_lossy(), "sha256": sha_ext, "kind": "llm"}
            }
        });
        assert!(matches!(
            sup.apply_config(ext_model.as_object().unwrap()).await,
            Err(Failure::Bad(_))
        ));

        let link = models_dir.join("linked.gguf");
        std::os::unix::fs::symlink(&model_ext, &link).unwrap();
        for entry in [
            json!({"path": link, "sha256": sha_ext}),
            json!({"path": model_a, "sha256": sha_a, "server": dummy_srv}),
        ] {
            let req = json!({"models":{"a":entry}});
            assert!(matches!(
                sup.apply_config(req.as_object().unwrap()).await,
                Err(Failure::Bad(_))
            ));
        }

        // 3. Rejects uninstalled backend before writing anything.
        let bad_backend = json!({
            "backend": "missing-runtime",
            "memory_policy": {"cap_mib": 2048}
        });
        assert!(matches!(
            sup.apply_config(bad_backend.as_object().unwrap()).await,
            Err(Failure::Bad(_))
        ));
        assert_eq!(scheduler.memory_policy_stored().revision, 0);

        // 4. Rejects invalid gpu_device before writing anything.
        let bad_gpu = json!({
            "gpu_device": "../bad;cmd",
            "memory_policy": {"cap_mib": 2048}
        });
        assert!(matches!(
            sup.apply_config(bad_gpu.as_object().unwrap()).await,
            Err(Failure::Bad(_))
        ));
        assert_eq!(scheduler.memory_policy_stored().revision, 0);

        // 5. Atomic rollback when persisting inference.json fails: memory_policy & in-memory state stay unchanged.
        let unwritable_path = dir.path().join("as-a-directory");
        std::fs::create_dir_all(&unwritable_path).unwrap();
        sup.set_config_path(unwritable_path);
        let rollback_req = json!({
            "memory_mib": 2560,
            "memory_policy": {"cap_mib": 2560}
        });
        assert!(
            sup.apply_config(rollback_req.as_object().unwrap())
                .await
                .is_err()
        );
        assert_eq!(sup.state.lock().unwrap().config["memory_mib"], 1900);
        assert_eq!(scheduler.memory_policy_stored().cap_mib, None);
        let mem_path = state_dir.join("ai-memory.json");
        assert!(!mem_path.exists());
        let original = std::fs::read(&config_path).unwrap();
        sup.set_config_path(config_path.clone());
        std::fs::create_dir(&mem_path).unwrap();
        assert!(
            sup.apply_config(rollback_req.as_object().unwrap())
                .await
                .is_err()
        );
        assert_eq!(std::fs::read(&config_path).unwrap(), original);
        assert_eq!(scheduler.memory_policy_stored().revision, 0);
        assert_eq!(sup.state.lock().unwrap().config["memory_mib"], 1900);
    }
}
