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
    app_text_memory_mib: Option<u64>,
}

impl State {
    /// RAM ceiling for the worker currently using the engine.
    pub fn worker_memory_mib(&self) -> f64 {
        self.app_text_memory_mib
            .map_or_else(|| policy::memory_mib(&self.config), |mib| mib as f64)
    }
}

/// The native worker; held across a request, so one job runs at a time.
#[derive(Default)]
pub struct Engine {
    child: Option<Child>,
    snapshot: Option<prefix::Snapshot>,
    cache_key: Option<CacheKey>,
    preloaded: bool,
    auto_vulkan_key: Option<String>,
    compact_context: Option<u64>,
    context_fallback: bool,
    openvino_key: Option<String>,
    openvino_leaf: Option<openvino::RemoveLeaf>,
    openvino_cache: Option<openvino::CompileCache>,
}

struct CacheKey {
    session: Option<String>,
    prefix: Option<Value>,
}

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
        "chat_template_kwargs": body["chat_template_kwargs"],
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
    (prefix.to_string().len() <= 16 * 1024).then_some(prefix)
}

pub struct Supervisor {
    pub state: Mutex<State>,
    pub engine: tokio::sync::Mutex<Engine>,
    pub directory: PathBuf,
    base: Value,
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
    acceleration_hardware: std::sync::OnceLock<Option<Vec<openvino::HardwareUnit>>>,
    openvino_receipts: Mutex<openvino::Receipts>,
    openvino_preempt: tokio::sync::Notify,
    openvino_requested: tokio::sync::Notify,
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
}
impl Drop for Job<'_> {
    fn drop(&mut self) {
        let mut state = self.supervisor.state.lock().unwrap();
        state.jobs -= 1;
        if self.app_text {
            state.app_text_memory_mib = None;
        }
        state.last_used = Instant::now();
        if self.qualify_after {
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

impl Supervisor {
    #[allow(unsafe_code, reason = "Linux syscall ABI (getuid).")]
    pub fn new(
        config: Value,
        directory: &Path,
        preferences: Option<&Path>,
    ) -> Result<Arc<Self>, String> {
        policy::validate(&config, true)?;
        let base = config.clone();
        let defaults = json!({"cpu_threads": config.get("cpu_threads").cloned().unwrap_or(Value::Null), "memory_mib": config.get("memory_mib").cloned().unwrap_or(json!(1900)),
            "idle_seconds": config.get("idle_seconds").cloned().unwrap_or_else(|| json!(60)), "context": config["context"].clone(),
            "backend": config.get("backend").cloned().unwrap_or(json!("auto")), "default_model": config["default_model"], "gpu_device": config["gpu_device"], "processing_unit": config.get("processing_unit").cloned().unwrap_or(json!("auto"))});
        let checked = config.clone();
        let validate: preferences::Validate = Box::new(move |value| {
            if value.len() != PREFERENCE_KEYS.len()
                || !PREFERENCE_KEYS.iter().all(|k| value.contains_key(*k))
            {
                return Err("unknown inference preference".into());
            }
            if !value["cpu_threads"].is_null()
                && !matches!(value["cpu_threads"].as_u64(), Some(1 | 2))
            {
                return Err("CPU threads must be1 or2 or null".into());
            }
            for (key, low, high) in [("memory_mib", 256, 2048), ("idle_seconds", 1, 3600)] {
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
        });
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
                app_text_memory_mib: None,
            }),
            engine: tokio::sync::Mutex::new(Engine::default()),
            directory: directory.to_path_buf(),
            base,
            preferences: Mutex::new(preferences),
            uid: unsafe { libc::getuid() },
            started: tokio::sync::Notify::new(),
            idle_policy: Mutex::new(std::sync::Weak::new()),
            app_text_preempt: tokio::sync::Notify::new(),
            gpus,
            auto_vulkan: Mutex::default(),
            openvino_devices: std::sync::RwLock::new(None),
            acceleration_hardware: std::sync::OnceLock::new(),
            openvino_receipts: Mutex::default(),
            openvino_preempt: tokio::sync::Notify::new(),
            openvino_requested: tokio::sync::Notify::new(),
        }))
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
        engine.openvino_leaf = None;
        engine.openvino_cache = None;
        let _ = std::fs::remove_file(self.engine_socket());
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
        self.start_inner(engine, model, None, true).await
    }

    async fn start_on(
        &self,
        engine: &mut Engine,
        model: &str,
        runtime: Option<&str>,
    ) -> Result<(), Failure> {
        self.start_inner(engine, model, runtime, false).await
    }

    async fn start_inner(
        &self,
        engine: &mut Engine,
        model: &str,
        runtime: Option<&str>,
        qualify: bool,
    ) -> Result<(), Failure> {
        let alive = engine
            .child
            .as_mut()
            .is_some_and(|c| c.try_wait().ok().flatten().is_none());
        if runtime.is_none()
            && alive
            && engine.openvino_leaf.is_none()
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
        if let Some(runtime) = runtime {
            config["backend"] = json!(runtime);
            config["processing_unit"] = json!("auto");
        }
        let mut plan = execution_plan(&config, model, &hw).map_err(bad)?;
        if memory_constrained && plan["backend"] == "cpu" && plan["repack"] != false {
            plan["repack"] = json!(false);
            plan["calibrated"] = json!(false);
        }
        if qualify
            && plan["backend"] == "cpu"
            && self
                .try_auto_vulkan(engine, model, &config, &hw, &plan)
                .await
        {
            return Ok(());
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
                execution_plan(&cpu_only, model, &hw).map_err(bad)?
            };
            if memory_constrained && backend == "cpu" && profile["repack"] != false {
                // Repacking can keep an extra copy of weights resident.
                profile["repack"] = json!(false);
                profile["calibrated"] = json!(false);
            }
            match self
                .launch_text(engine, model, &config, &profile, None)
                .await
            {
                Ok(()) => return Ok(()),
                Err(error) => load_error = Some(error),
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
        engine.snapshot = prefix::Snapshot::configure(config, model, &mut args, self.uid);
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
        while Instant::now() < deadline
            && engine
                .child
                .as_mut()
                .is_some_and(|c| c.try_wait().ok().flatten().is_none())
            && self.state.lock().unwrap().pid.is_some()
        {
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
        let failure = self.state.lock().unwrap().failure.clone();
        Err(load_error.map_or_else(
            || inference_failure(failure, "runtime could not load model within budget"),
            Failure::ModelLoad,
        ))
    }

    fn admit(&self) -> Result<Job<'_>, ()> {
        self.openvino_preempt.notify_waiters();
        let mut job = self.admit_with_budget(None)?;
        job.qualify_after = true;
        Ok(job)
    }

    fn admit_with_budget(&self, app_text_memory_mib: Option<u64>) -> Result<Job<'_>, ()> {
        let mut state = self.state.lock().unwrap();
        if state.jobs >= 2 || (app_text_memory_mib.is_some() && state.jobs != 0) {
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
        })
    }

    async fn warmup(&self, mut body: Map<String, Value>) -> Result<Option<(u16, Value)>, Failure> {
        if body
            .keys()
            .any(|key| !matches!(key.as_str(), "model" | "prefix"))
        {
            return Err(bad("invalid warm-up request"));
        }
        let seed = body.remove("prefix");
        let skipped = Ok(Some((200, json!({"warmed": false}))));
        let Ok(mut engine) = self.engine.try_lock() else {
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
        if same_model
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
        if prefix_requested {
            // Select the real chat backend before filling its cache. A model-only
            // preload still defers device qualification until the first turn.
            self.start(&mut engine, &model).await?;
        } else {
            self.start_on(&mut engine, &model, None).await?;
        }
        abort.armed = false;
        let mut prefetched = false;
        if let Some(prefix) = prefix {
            engine.cache_key = None;
            if same_model {
                engine.snapshot = None;
            }
            prefetched = engine.seed(&self.engine_socket(), &prefix).await;
            if prefetched {
                engine.cache_key = Some(CacheKey {
                    session: None,
                    prefix: Some(prefix),
                });
            }
        }
        engine.preloaded = !same_model || engine.preloaded;
        let mut result = json!({"warmed": true, "model": model});
        if prefix_requested {
            result["prefix_cached"] = json!(prefetched);
        }
        Ok(Some((200, result)))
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
        let session = body.remove("conversation_id");
        let session = match session {
            None => None,
            Some(Value::String(s)) if (1..=128).contains(&s.chars().count()) => Some(s),
            Some(_) => return Err(bad("invalid conversation ID")),
        };
        let config = self.state.lock().unwrap().config.clone();
        let model = check_request(path, &mut body, &config).map_err(bad)?;
        let mut engine = self.engine.lock().await;
        // Cancel a live request by closing its connection so the loaded model remains resident.
        let abort = Abort {
            supervisor: self,
            armed: true,
        };
        let mut native_openvino = self
            .try_openvino_text(&mut engine, &config, &model, path, &body)
            .await;
        if !native_openvino {
            self.start(&mut engine, &model).await?;
        }
        let mut abort = abort;
        let mut body = Value::Object(body);
        self.ensure_request_context(&mut engine, &model, path, &body)
            .await?;
        abort.armed = false;
        engine.preloaded = false;
        let key = match path {
            "/tokenize" => None,
            _ => session.map(|session| CacheKey {
                session: Some(session),
                prefix: static_prefix(path, body.as_object().unwrap()),
            }),
        };
        let _boost = (path != "/tokenize").then(Boost::while_processing);
        if path != "/tokenize" {
            let mut reuse = false;
            if let Some(snapshot) = engine.snapshot.take()
                && let Some(prefix) = key.as_ref().and_then(|k| k.prefix.as_ref())
                && prefix::stock(prefix)
            {
                reuse = snapshot.restore(&self.engine_socket()).await.is_some();
            }
            if let (Some(current), Some(previous)) = (&key, engine.cache_key.take()) {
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
                    reuse = tokio::time::timeout(
                        Duration::from_secs(2),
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
                    writer.write_all(data).await.map_err(|_| Failure::Closed)?;
                }
                if total == 0 {
                    let failure = self.state.lock().unwrap().failure.clone();
                    return Err(inference_failure(failure, "runtime exited before response"));
                }
                Ok(status == OK)
            }
            .await;
            match relay {
                Ok(accepted) => {
                    if accepted && path != "/tokenize" {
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
                    self.start(&mut engine, &model).await?;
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
        if self.state.lock().unwrap().jobs >= 2 {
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
        let plan = speech::Plan::new(&config, &model, &language)?;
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
        let mut engine = self.engine.lock().await;
        self.stop(&mut engine).await;
        if !benchmark
            && let Some(text) = self
                .try_openvino_speech(&config, &model, &language, &audio)
                .await
        {
            return Ok(Some((200, json!({"text": text.trim(), "model": model}))));
        }
        let (text, elapsed, memory) = self
            .run_speech(
                &plan,
                &config["models"][&model],
                &model,
                &audio,
                benchmark,
                None,
            )
            .await?;
        if benchmark {
            return Ok(Some((
                200,
                json!({
                    "audio_seconds": (audio.len() - 44) as f64 / 32_000.0,
                    "elapsed_seconds": elapsed.as_secs_f64(),
                    "memory_mib": memory,
                }),
            )));
        }
        Ok(Some((200, json!({"text": text.trim(), "model": model}))))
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
                if let Ok(mut engine) = self.engine.try_lock()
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
                if let Ok(mut engine) = self.engine.try_lock() {
                    self.reject_openvino_text(&mut engine);
                    self.reject_automatic_worker(
                        &mut engine,
                        "qualified Vulkan worker exceeded budget",
                    );
                    self.stop(&mut engine).await;
                }
            } else if let Ok(mut engine) = self.engine.try_lock() {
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
        let mut engine = self.engine.lock().await;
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
            let mut config = self.base.clone();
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

    fn status(&self) -> Value {
        let config = self.state.lock().unwrap().config.clone();
        let devices = self.openvino_devices(&config);
        let units = self.processing_units(&config);
        let hardware = self.acceleration_status(devices.as_ref());
        let s = self.state.lock().unwrap();
        json!({"ready": true, "loaded_model": s.loaded, "backend": s.backend, "installed_runtimes": s.config["runtimes"].as_object().map(|r| r.keys().cloned().collect::<Vec<_>>()).unwrap_or_default(),
               "gpus": self.gpus.get().map(|gpus| gpus.iter().map(|gpu| json!({"runtime": gpu.runtime, "id": gpu.id, "name": gpu.name, "memory_mib": gpu.memory_mib})).collect::<Vec<_>>()).unwrap_or_default(),
               "profile": s.profile, "processing_units": units, "acceleration_hardware": hardware, "acceleration_discovery": self.acceleration_discovery(), "jobs": s.jobs, "worker_cpus": s.hw["worker_cpus"], "peak_worker_rss_mib": s.peak_rss_mib, "peak_driver_ram_mib": s.peak_driver_ram_mib, "failure": s.failure})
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
                    let config = self
                        .state
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .config
                        .clone();
                    let data = config["models"].as_object().into_iter().flatten().map(|(id, m)| {
                        let mut entry = json!({"id": id, "object": "model", "kind": m.get("kind").cloned().unwrap_or_else(|| json!("llm"))});
                        if entry["kind"] == "llm" {
                            entry["context"] = json!(policy::context_for_model(&config, id));
                            if let Some(limits) = policy::model_limits(&config, id) {
                                entry["max_context"] = json!(limits.max_context);
                                entry["kv_bytes_per_token"] = json!(limits.kv_bytes_per_token);
                            }
                            if let Some(bytes) = m["path"].as_str().and_then(|path| std::fs::metadata(path).ok()).map(|meta| meta.len()) {
                                entry["file_mib"] = json!(bytes.div_ceil(1_048_576));
                            }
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
                    Ok(Some((200, json!({"object": "list", "data": data}))))
                }
                _ => Err(bad("unsupported request")),
            };
        }
        if request.method != "POST" {
            return Err(bad("unsupported request"));
        }
        let limit = if matches!(path, "/v1/preferences" | "/v1/models/benchmark") {
            4096
        } else if path == "/v1/models/warmup" {
            8192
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
        let operation = async {
            match path {
                "/v1/audio/transcriptions" => self.transcribe(body, false).await,
                "/v1/models/benchmark" => self.benchmark(body).await,
                "/v1/models/warmup" => self.warmup(body).await,
                _ => self.proxy(path, body, writer, started).await,
            }
        };
        tokio::select! {
            result = tokio::time::timeout(Duration::from_secs(600), operation) => result.map_err(|_| unavailable("request timed out"))?,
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
