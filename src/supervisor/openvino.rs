// SPDX-License-Identifier: MIT
//! Optional OpenVINO qualification and generative worker dispatch. Device
//! discovery and qualification use delegated cgroups and the legacy engine lease.

use super::*;
use crate::{
    models::catalog_v2::{Installed, Store},
    scheduler::{Scheduler, cgroup::Leaf, memory_policy},
};
use serde::{Deserialize, Serialize};

pub(crate) const WORKER: &str = "/usr/lib/enzimos-inference/openvino/enzimos-openvino";
const SPEECH_BUNDLE: &str = "whisper-base-fp16-openvino";
const TEXT_BUNDLE: &str = "lfm3-vl-2b-openvino";
const TEXT_LEGACY: &str = "lfm3-vl-2b";
const COLD_COMPILE_TIMEOUT: Duration = Duration::from_secs(90);
const WARM_LOAD_TIMEOUT: Duration = Duration::from_secs(25);
const LEGACY: &str = "whisper-base";
const DEVICES: [&str; 3] = ["CPU", "GPU", "NPU"];
const PROBE_MIB: u64 = 384;
const DRIVER_RESERVE_MIB: u64 = 64;
const RESULT_LIMIT: u64 = 1 << 20;
const MAX_RECEIPTS: usize = 16;

#[derive(Clone, Copy)]
enum ChatTask {
    Text,
    Image,
}

impl ChatTask {
    fn receipt(self, fingerprint: &str) -> String {
        match self {
            Self::Text => format!("{fingerprint}-text"),
            Self::Image => format!("{fingerprint}-image"),
        }
    }

    fn from_body(body: &Map<String, Value>) -> Self {
        if body["messages"]
            .as_array()
            .and_then(|messages| messages.last())
            .is_some_and(|last| last["content"].is_array())
        {
            Self::Image
        } else {
            Self::Text
        }
    }
}

#[derive(Clone, Debug, Default, Deserialize)]
pub(super) struct Devices {
    devices: Vec<String>,
    runtime: String,
    #[serde(default)]
    unavailable: std::collections::BTreeMap<String, String>,
}

pub(super) struct DeviceProbe {
    identity: Value,
    devices: Devices,
}

#[derive(Deserialize, Serialize)]
pub(super) struct HardwareUnit {
    package: String,
    unit: String,
}

impl Devices {
    fn supports(&self, unit: &str) -> bool {
        self.devices
            .iter()
            .any(|name| name.split('.').next() == Some(unit))
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct Receipt {
    fingerprint: String,
    /// Qualified devices faster than the legacy runtime, in request order.
    devices: Vec<String>,
}

#[derive(Default)]
pub(super) struct Receipts {
    path: Option<PathBuf>,
    values: Vec<Receipt>,
}

impl Receipts {
    fn open(path: Option<&Path>) -> Self {
        let path = path.map(|dir| dir.join("openvino-qualification.json"));
        let mut values: Vec<Receipt> = path
            .as_ref()
            .and_then(|path| memory_policy::read_private(path).ok().flatten())
            .and_then(|data| serde_json::from_slice(&data).ok())
            .unwrap_or_default();
        values.truncate(MAX_RECEIPTS);
        Self { path, values }
    }

    fn get(&self, fingerprint: &str) -> Option<&[String]> {
        self.values
            .iter()
            .find(|receipt| receipt.fingerprint == fingerprint)
            .map(|receipt| receipt.devices.as_slice())
    }

    fn save(&mut self, fingerprint: String, devices: Vec<String>) {
        self.values.retain(|entry| entry.fingerprint != fingerprint);
        self.values.insert(
            0,
            Receipt {
                fingerprint,
                devices,
            },
        );
        self.values.truncate(MAX_RECEIPTS);
        if let Some(path) = &self.path
            && let Ok(data) = serde_json::to_vec(&self.values)
            && let Err(error) = memory_policy::write_private_atomic(path, &data)
        {
            eprintln!("inference: could not save OpenVINO qualification: {error}");
        }
    }
}

pub(super) struct RemoveLeaf(Leaf);

impl Drop for RemoveLeaf {
    fn drop(&mut self) {
        self.0.remove();
    }
}

const CACHE_MIB: u64 = 512;

pub(super) struct CompileCache(PathBuf, u64);

impl CompileCache {
    fn new(state: &Path, task: &str, fingerprint: &str, max_mib: u64) -> Option<Self> {
        use std::os::unix::fs::{DirBuilderExt, MetadataExt as _};
        let private_directory = |path: &Path| {
            let mut mkdir = std::fs::DirBuilder::new();
            mkdir.mode(0o700);
            if let Err(error) = mkdir.create(path)
                && error.kind() != std::io::ErrorKind::AlreadyExists
            {
                return None;
            }
            let meta = std::fs::symlink_metadata(path).ok()?;
            let parent = std::fs::metadata(path.parent()?).ok()?;
            (meta.is_dir() && meta.uid() == parent.uid() && meta.mode() & 0o777 == 0o700)
                .then_some(())
        };
        let root = state.join(task);
        private_directory(&root)?;
        for entry in std::fs::read_dir(&root).ok()? {
            let entry = entry.ok()?;
            let name = entry.file_name();
            if name != fingerprint
                && name.to_str().is_some_and(policy::hex64)
                && entry.file_type().ok()?.is_dir()
            {
                std::fs::remove_dir_all(entry.path()).ok()?;
            }
        }
        let current = root.join(fingerprint);
        private_directory(&current)?;
        let cache = Self(current, max_mib);
        cache.within_limit().then_some(cache)
    }

    pub(super) fn within_limit(&self) -> bool {
        let Ok(entries) = std::fs::read_dir(&self.0) else {
            return false;
        };
        let mut bytes = 0u64;
        for (index, entry) in entries.enumerate() {
            let Ok(entry) = entry else { return false };
            let Ok(meta) = std::fs::symlink_metadata(entry.path()) else {
                return false;
            };
            bytes = bytes.saturating_add(meta.len());
            if !meta.is_file() || bytes > self.1 << 20 || index >= 512 {
                return false;
            }
        }
        true
    }

    fn warm(&self) -> bool {
        self.0.join(".ready").is_file()
    }

    fn mark_ready(&self) {
        let _ = memory_policy::write_private_atomic(&self.0.join(".ready"), b"1");
    }

    fn environment(&self) -> [(String, String); 1] {
        [(
            "ENZIMOS_OPENVINO_CACHE".into(),
            self.0.to_string_lossy().into_owned(),
        )]
    }
}

impl Drop for CompileCache {
    fn drop(&mut self) {
        if !self.within_limit() {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
}

fn leaf(scheduler: &Scheduler, name: &str, budget: u64) -> Option<RemoveLeaf> {
    let leaf = scheduler.chat_qualification_leaf(name, budget)?;
    leaf.reset_peak();
    Some(RemoveLeaf(leaf))
}

fn worker(config: &Value) -> &Path {
    Path::new(config["openvino_worker"].as_str().unwrap_or(WORKER))
}

fn device_links(class: &Path) -> Vec<(std::ffi::OsString, PathBuf)> {
    let mut devices: Vec<_> = std::fs::read_dir(class)
        .into_iter()
        .flatten()
        .filter_map(|entry| {
            let entry = entry.ok()?;
            Some((entry.file_name(), std::fs::read_link(entry.path()).ok()?))
        })
        .collect();
    devices.sort_unstable();
    devices
}

fn probe_identity(exe: &Path) -> Option<Value> {
    let dir = exe.parent()?;
    Some(json!([
        policy::file_identity(exe)?,
        policy::file_identity(&dir.join("libopenvino_intel_npu_compiler.so")),
        policy::file_identity(Path::new("/usr/lib/intel-opencl/libigdrcl.so")),
        policy::file_identity(Path::new("/usr/lib/libze_loader.so.1")),
        policy::file_identity(Path::new("/usr/lib/libze_intel_npu.so.1")),
        policy::file_identity(Path::new("/usr/lib/libze_intel_vpu.so.1")),
        device_links(Path::new("/sys/class/drm")),
        device_links(Path::new("/sys/class/accel")),
    ]))
}

fn library_fingerprint(exe: &Path) -> Option<serde_json::Map<String, Value>> {
    let mut libraries = super::auto_vulkan::runtime_libraries(exe.parent()?)?;
    for driver in [
        "/etc/OpenCL/vendors/intel.icd",
        "/usr/lib/libOpenCL.so.1",
        "/usr/lib/intel-opencl/libigdrcl.so",
        "/usr/lib/libigc.so.2",
        "/usr/lib/libigdfcl.so.2",
        "/usr/lib/libigdgmm.so.12",
        "/usr/lib/libze_loader.so.1",
        "/usr/lib/libze_intel_npu.so.1",
        "/usr/lib/libze_intel_vpu.so.1",
    ] {
        if let Some(identity) = policy::file_identity(Path::new(driver)) {
            libraries.insert(driver.into(), identity);
        }
    }
    if let Ok(kernel) = std::fs::read_to_string("/proc/sys/kernel/osrelease") {
        libraries.insert("kernel".into(), json!(kernel.trim()));
    }
    Some(libraries)
}

fn fingerprint(
    supervisor: &Supervisor,
    config: &Value,
    weights: &Installed,
    legacy: &str,
    devices: &Devices,
) -> Option<String> {
    let exe = worker(config);
    let libraries = library_fingerprint(exe)?;
    let runtime = |path: &Value| {
        let path = Path::new(path.as_str()?);
        Some(json!([
            policy::file_identity(path)?,
            super::auto_vulkan::runtime_libraries(path.parent()?)?
        ]))
    };
    let legacy_runtimes = if legacy == LEGACY {
        json!(runtime(&config["speech"]["cli"])?)
    } else {
        json!({
            "cpu": runtime(&config["runtimes"]["cpu"]["server"])?,
            "vulkan": runtime(&config["runtimes"]["vulkan"]["server"]),
            "drivers": policy::vulkan_driver_identity(),
            "context": policy::context_for_model(config, legacy),
        })
    };
    Some(policy::fingerprint(&json!({
        "schema": 3,
        "hardware": supervisor.state.lock().unwrap().hw,
        "worker": policy::file_identity(exe)?,
        "libraries": libraries,
        "runtime": devices.runtime,
        "devices": devices.devices,
        "legacy": legacy_runtimes,
        "weights": [config["models"][legacy]["sha256"], json!(weights.digest)],
        "budget": policy::memory_mib(config),
    })))
}

pub(crate) fn companion_offer(id: &str) -> bool {
    matches!(id, TEXT_BUNDLE | SPEECH_BUNDLE)
}

pub(crate) fn installed_companions() -> Vec<Installed> {
    Store::for_user()
        .and_then(|store| store.registry())
        .map(|registry| {
            registry
                .models
                .into_values()
                .filter(|item| item.runtime.engine == "openvino" && companion_offer(&item.id))
                .collect()
        })
        .unwrap_or_default()
}

fn bundle(id: &str, profile: &str) -> Option<Installed> {
    let store = Store::for_user().ok()?;
    let item = store.registry().ok()?.models.remove(id)?;
    if item.runtime.engine != "openvino"
        || item.profile != profile
        || !item.usable()
        || !item.path.is_absolute()
        || item.files.iter().any(|file| {
            Path::new(&file.name)
                .file_name()
                .and_then(|name| name.to_str())
                != Some(file.name.as_str())
        })
        || item.verify().is_err()
    {
        return None;
    }
    // GenAI opens companion files by name. Do not let an unlisted file
    // change the graph, tokenizer or preprocessing configuration.
    let mut count = 0;
    for entry in std::fs::read_dir(&item.path).ok()? {
        let name = entry.ok()?.file_name();
        if !item.files.iter().any(|file| name == file.name.as_str()) {
            return None;
        }
        count += 1;
    }
    (count == item.files.len()).then_some(item)
}

fn result(path: &Path) -> Option<Value> {
    use std::io::Read as _;
    let mut bytes = Vec::new();
    std::fs::File::open(path)
        .ok()?
        .take(RESULT_LIMIT + 1)
        .read_to_end(&mut bytes)
        .ok()?;
    if bytes.len() as u64 > RESULT_LIMIT {
        return None;
    }
    serde_json::from_slice(&bytes).ok()
}

async fn discover_hardware(
    program: &str,
    timeout: std::time::Duration,
) -> Option<Vec<HardwareUnit>> {
    let mut command = tokio::process::Command::new(program);
    command.arg("ai-hardware").kill_on_drop(true);
    match tokio::time::timeout(timeout, command.output()).await {
        Ok(Ok(output)) if output.status.success() => serde_json::from_slice(&output.stdout).ok(),
        _ => None,
    }
}

impl Supervisor {
    pub(super) fn set_openvino_state(&self, directory: Option<&Path>) {
        *self.openvino_receipts.lock().unwrap() = Receipts::open(directory);
    }

    pub(crate) fn openvino_available(&self) -> bool {
        worker(&self.state.lock().unwrap().config).is_file()
    }

    pub(crate) fn openvino_onnx_devices(&self) -> String {
        let config = self.state.lock().unwrap().config.clone();
        let Some(devices) = self.openvino_devices(&config) else {
            return String::new();
        };
        match config["processing_unit"].as_str().unwrap_or("auto") {
            "gpu" if devices.supports("GPU") => "prefer:GPU".into(),
            "npu" if devices.supports("NPU") => "prefer:NPU".into(),
            "auto" => format!(
                "auto:{}",
                DEVICES
                    .into_iter()
                    .filter(|unit| devices.supports(unit))
                    .collect::<Vec<_>>()
                    .join(",")
            ),
            _ => String::new(),
        }
    }

    pub(crate) fn openvino_onnx_cache(
        &self,
        model: &crate::scheduler::profiles::Model,
        units: &str,
        limit: u64,
    ) -> Option<String> {
        if !units.starts_with("auto:") {
            return None;
        }
        let exe = Path::new(WORKER);
        let fingerprint = policy::fingerprint(&json!({
            "schema": 1,
            "hardware": self.state.lock().unwrap().hw,
            "worker": policy::file_identity(exe)?,
            "host": policy::file_identity(Path::new("/usr/lib/enzimos-ai/enzimos-ai-onnx"))?,
            "ort": policy::file_identity(Path::new("/usr/lib/libonnxruntime.so.1"))?,
            "drivers": library_fingerprint(exe)?,
            "units": units,
            "limit": limit,
            "model": model.files.iter().map(|file| &file.sha256).collect::<Vec<_>>(),
        }));
        let state = self.openvino_receipts.lock().unwrap().path.clone()?;
        let cache = CompileCache::new(
            state.parent()?,
            &format!("openvino-onnx-{}", model.id),
            &fingerprint,
            CACHE_MIB,
        )?;
        Some(cache.0.to_string_lossy().into_owned())
    }

    pub(super) fn openvino_devices(&self, config: &Value) -> Option<Devices> {
        let identity = probe_identity(worker(config))?;
        let probe = self.openvino_devices.read().unwrap();
        let probe = probe.as_ref().filter(|probe| probe.identity == identity)?;
        Some(probe.devices.clone())
    }

    pub(super) fn acceleration_discovery(&self) -> &'static str {
        match self.acceleration_hardware.get() {
            None => "pending",
            Some(None) => "unavailable",
            Some(Some(_)) => "complete",
        }
    }

    pub(super) fn acceleration_status(&self, devices: Option<&Devices>) -> Vec<Value> {
        self.acceleration_hardware
            .get()
            .and_then(Option::as_ref)
            .into_iter()
            .flatten()
            .map(|row| {
                let state = match devices {
                    Some(devices) if devices.supports(&row.unit.to_ascii_uppercase()) => "ready",
                    Some(devices) if devices.unavailable.contains_key(&row.unit) => {
                        "compiler-unavailable"
                    }
                    Some(_) => "runtime-unavailable",
                    None => "undetected-by-runtime",
                };
                json!({"unit": row.unit, "package": row.package, "state": state})
            })
            .collect()
    }

    pub(super) fn processing_units(&self, config: &Value) -> Vec<&'static str> {
        let devices = self.openvino_devices(config);
        let mut units = vec!["auto", "cpu"];
        if self.gpus.get().is_some_and(|gpus| !gpus.is_empty())
            || devices.as_ref().is_some_and(|d| d.supports("GPU"))
        {
            units.push("gpu");
        }
        if devices.is_some_and(|d| d.supports("NPU")) {
            units.push("npu");
        }
        units
    }

    /// Qualify at startup and when foreground work releases the runtime.
    pub async fn monitor_acceleration(self: Arc<Self>) {
        self.discover_acceleration().await;
        loop {
            self.qualify_openvino().await;
            self.openvino_requested.notified().await;
        }
    }

    async fn discover_acceleration(&self) {
        let hardware = discover_hardware(
            "/usr/lib/enzimos-native/enzimos-live-gate",
            std::time::Duration::from_secs(3),
        )
        .await;
        let _ = self.acceleration_hardware.set(hardware);
    }

    /// Probe the optional native runtime and qualify the installed speech bundle.
    /// Before qualification, Automatic uses the established speech path.
    async fn qualify_openvino(&self) {
        let config = self.state.lock().unwrap().config.clone();
        let Some(identity) = probe_identity(worker(&config)) else {
            return;
        };
        let Some(scheduler) = self.idle_policy.lock().unwrap().upgrade() else {
            return;
        };
        let Ok(_job) = self.admit_with_budget(None) else {
            return;
        };
        let Ok(mut engine) = self.engine.try_lock() else {
            return;
        };
        if engine.child.is_some() {
            return;
        }
        if self.openvino_devices(&config).is_none() {
            let Some(probe) = leaf(&scheduler, "openvino-probe", PROBE_MIB) else {
                return;
            };
            let Ok(scratch) = tempfile::tempdir_in(&self.directory) else {
                return;
            };
            let output = scratch.path().join("devices.json");
            let args = [
                worker(&config).to_string_lossy().into_owned(),
                "devices".into(),
            ];
            let Ok(mut child) = spawn(
                &args,
                &[],
                self.auxiliary_cpus(),
                Stdio::null(),
                Some(&output),
                false,
                Some(&probe.0),
            ) else {
                return;
            };
            let status = tokio::time::timeout(Duration::from_secs(8), child.wait()).await;
            if !matches!(status, Ok(Ok(status)) if status.success()) {
                let _ = child.kill().await;
                return;
            }
            drop(probe);
            let Some(devices) =
                result(&output).and_then(|value| serde_json::from_value(value).ok())
            else {
                return;
            };
            if probe_identity(worker(&config)).as_ref() != Some(&identity) {
                return;
            }
            *self.openvino_devices.write().unwrap() = Some(DeviceProbe { identity, devices });
        }
        let Some(devices) = self.openvino_devices(&config) else {
            return;
        };
        let preempt = self.openvino_preempt.notified();
        let qualification = async {
            self.qualify_openvino_text(&mut engine, &scheduler, &config, &devices)
                .await;
            self.qualify_openvino_speech(&scheduler, &config, &devices)
                .await;
        };
        tokio::select! {
            biased;
            () = preempt => {},
            () = qualification => {},
        }
        self.stop(&mut engine).await;
    }

    async fn qualify_openvino_speech(
        &self,
        scheduler: &Scheduler,
        config: &Value,
        devices: &Devices,
    ) {
        let Some(item) = bundle(SPEECH_BUNDLE, "openvino-whisper") else {
            return;
        };

        let Some(key) = fingerprint(self, config, &item, LEGACY, devices) else {
            return;
        };
        if self.openvino_receipts.lock().unwrap().get(&key).is_some() {
            return;
        }
        let Ok(legacy) = speech::Plan::new(config, LEGACY, "en") else {
            return;
        };
        let audio = include_bytes!("benchmark.wav");
        let budget = policy::memory_mib(config) as u64;
        let Some(baseline) = leaf(scheduler, "openvino-speech-baseline", budget) else {
            return;
        };
        let Ok((baseline_text, elapsed, _)) = self
            .run_speech(
                &legacy,
                &config["models"][LEGACY],
                LEGACY,
                audio,
                false,
                Some(&baseline.0),
            )
            .await
        else {
            return;
        };
        drop(baseline);
        if baseline_text.trim().is_empty() {
            return;
        }
        let mut scores = Vec::new();
        for unit in DEVICES.into_iter().filter(|unit| devices.supports(unit)) {
            if self
                .openvino_speech(scheduler, config, &item, unit, audio)
                .await
                .is_some()
                && let Some((text, millis)) = self
                    .openvino_speech(scheduler, config, &item, unit, audio)
                    .await
                && speech_errors(&text) <= speech_errors(&baseline_text)
                && millis < elapsed.as_secs_f64() * 1000.0
            {
                scores.push((unit.to_owned(), millis));
            }
        }
        scores.sort_by(|a, b| a.1.total_cmp(&b.1));
        self.openvino_receipts
            .lock()
            .unwrap()
            .save(key, scores.into_iter().map(|(unit, _)| unit).collect());
    }

    async fn qualify_openvino_text(
        &self,
        engine: &mut Engine,
        scheduler: &Scheduler,
        config: &Value,
        devices: &Devices,
    ) {
        if config["default_model"] != TEXT_LEGACY {
            return;
        }
        let Some(item) = bundle(TEXT_BUNDLE, "openvino-lfm3-vl") else {
            return;
        };
        let Some(key) = fingerprint(self, config, &item, TEXT_LEGACY, devices) else {
            return;
        };
        for task in [ChatTask::Text, ChatTask::Image] {
            let receipt = task.receipt(&key);
            let needs_qualification = self
                .openvino_receipts
                .lock()
                .unwrap()
                .get(&receipt)
                .is_none();
            if needs_qualification {
                self.qualify_chat_task(engine, scheduler, config, &item, devices, task, receipt)
                    .await;
            }
        }
    }

    async fn qualify_chat_task(
        &self,
        engine: &mut Engine,
        scheduler: &Scheduler,
        config: &Value,
        item: &Installed,
        devices: &Devices,
        task: ChatTask,
        receipt: String,
    ) {
        let budget = policy::memory_mib(config) as u64;
        let hw = self.state.lock().unwrap().hw.clone();
        let mut baseline = None;
        for backend in ["cpu", "vulkan"] {
            let Some(leaf) = leaf(scheduler, "openvino-text-baseline", budget) else {
                return;
            };
            let mut cfg = config.clone();
            cfg["backend"] = json!(backend);
            cfg["processing_unit"] = json!("auto");
            let Ok(mut profile) = execution_plan(&cfg, TEXT_LEGACY, &hw) else {
                continue;
            };
            if backend == "vulkan" {
                profile["load_mode"] = json!("none");
                profile["repack"] = json!(false);
                profile["ubatch_size"] = json!(32);
                if cfg["context"].is_null() {
                    cfg["context"] = json!(4096);
                }
            }
            if self
                .launch_text(engine, TEXT_LEGACY, &cfg, &profile, Some(&leaf.0))
                .await
                .is_ok()
                && let Some(score) = self.text_score(scheduler, budget, task).await
            {
                baseline = Some(baseline.map_or(score, |old: f64| old.min(score)));
            }
            self.stop(engine).await;
        }
        // The GGUF installation may have no image projection. Compare the
        // working vision backends in that case, with ordinary chat unchanged.
        let baseline = match (baseline, task) {
            (Some(score), _) => score,
            (None, ChatTask::Image) => f64::INFINITY,
            (None, ChatTask::Text) => return,
        };
        let mut scores = Vec::new();
        for unit in DEVICES.into_iter().filter(|unit| devices.supports(unit)) {
            if self
                .launch_openvino_text(engine, scheduler, config, item, TEXT_LEGACY, unit)
                .await
                && self
                    .text_score(scheduler, budget - DRIVER_RESERVE_MIB, task)
                    .await
                    .is_some()
                && let Some(score) = self
                    .text_score(scheduler, budget - DRIVER_RESERVE_MIB, task)
                    .await
                && score < baseline
            {
                scores.push((unit.to_owned(), score));
            }
            self.stop(engine).await;
        }
        scores.sort_by(|a, b| a.1.total_cmp(&b.1));
        self.openvino_receipts
            .lock()
            .unwrap()
            .save(receipt, scores.into_iter().map(|(unit, _)| unit).collect());
    }

    async fn text_score(&self, scheduler: &Scheduler, limit: u64, task: ChatTask) -> Option<f64> {
        let mut body = json!({
            "model": TEXT_LEGACY,
            "messages": [
                {"role":"system","content":"Answer in plain English, with a clear explanation."},
                {"role":"user","content":"Explain the difference between weather and climate to a new student. Use two short paragraphs."}
            ],
            "max_tokens": 64,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": false},
            "stream": false,
        });
        if matches!(task, ChatTask::Image) {
            body["messages"][1]["content"] = json!([
                {"type": "text", "text": "Describe the colors and shapes in this image."},
                {"type": "image_url", "image_url": {
                    "url": concat!("data:image/png;base64,", "iVBORw0KGgoAAAANSUhEUgAAAGAAAABACAIAAABqVuVZAAAAhElEQVR4nO3QoQ3AMAADwYyT/YfqHOWlBX5w0nNbd557U633v539BUCAAAHqtN4HBAgQoFKAAAECBAgQIECAIq33AQECBKgUIECAAAECBAgQoEjrfUCAAAEqBQgQIECAAAECBCjSeh8QIECASgECBAgQIECAAAGKtN4HBAgQoFKAAP3rBdAREbR98u2kAAAAAElFTkSuQmCC")
                }}
            ]);
        }
        let path = self.engine_socket();
        let pid = self.state.lock().unwrap().pid?;
        let started = Instant::now();
        let reply = tokio::time::timeout(Duration::from_secs(15), async {
            tokio::select! {
                reply = crate::calibrate::native_request(&path, "/v1/chat/completions", &body) => reply.ok(),
                () = over_budget(scheduler, pid, limit, None) => None,
            }
        }).await.ok()??;
        let tokens = reply["usage"]["completion_tokens"].as_u64()?;
        let answer = reply["choices"][0]["message"]["content"].as_str()?;
        let grounded = match task {
            ChatTask::Image => {
                let answer = answer.to_ascii_lowercase();
                answer.contains("red") && answer.contains("blue")
            }
            ChatTask::Text => !answer.trim().is_empty(),
        };
        (tokens >= 8 && grounded).then(|| started.elapsed().as_secs_f64() / tokens as f64)
    }

    async fn launch_openvino_text(
        &self,
        engine: &mut Engine,
        scheduler: &Scheduler,
        config: &Value,
        item: &Installed,
        model: &str,
        unit: &str,
    ) -> bool {
        let budget = self.state.lock().unwrap().worker_memory_mib() as u64;
        let limit = budget.saturating_sub(DRIVER_RESERVE_MIB);
        if u64::from(item.memory.peak_mib) > limit {
            return false;
        }
        let Some(leaf) = leaf(scheduler, "openvino-text", limit) else {
            return false;
        };
        let context = policy::context_for_model(config, model);
        let context = if unit == "NPU" {
            context.min(1024)
        } else if config["context"].is_null() && budget <= 1900 {
            context.min(policy::MIN_CONTEXT)
        } else {
            context
        };
        let args = [
            worker(config).to_string_lossy().into_owned(),
            "serve-vlm".into(),
            item.path.to_string_lossy().into_owned(),
            unit.into(),
            self.engine_socket().to_string_lossy().into_owned(),
            context.to_string(),
        ];
        let cache = self.compile_cache("openvino-text-cache", config, item, model, unit);
        let env = cache.as_ref().map(CompileCache::environment);
        let Ok(child) = spawn(
            &args,
            env.as_ref().map(|env| env.as_slice()).unwrap_or_default(),
            self.auxiliary_cpus(),
            Stdio::null(),
            None,
            false,
            Some(&leaf.0),
        ) else {
            return false;
        };
        let Some(pid) = child.id() else { return false };
        engine.child = Some(child);
        engine.openvino_leaf = Some(leaf);
        let backend = format!("openvino-{}", unit.to_ascii_lowercase());
        {
            let mut state = self.state.lock().unwrap();
            state.pid = Some(pid);
            state.failure = None;
            state.backend = Some(backend.clone());
            state.profile = json!({
                "backend": backend, "context": context,
                "phase": if cache.as_ref().is_some_and(CompileCache::warm) { "warm-load" } else { "compile" },
            });
        }
        self.started.notify_one();
        let timeout = if cache.as_ref().is_some_and(CompileCache::warm) {
            WARM_LOAD_TIMEOUT
        } else {
            COLD_COMPILE_TIMEOUT
        };
        let ready = tokio::time::timeout(timeout, async {
            tokio::select! {
                () = over_budget(scheduler, pid, limit, cache.as_ref()) => false,
                ready = async {
                    while engine.child.as_mut().is_some_and(|child| child.try_wait().ok().flatten().is_none()) {
                        if self.engine_socket().exists() && self.healthy().await {
                            return true;
                        }
                        tokio::time::sleep(Duration::from_millis(30)).await;
                    }
                    false
                } => ready,
            }
        }).await.unwrap_or(false);
        if ready && cache.as_ref().is_none_or(CompileCache::within_limit) {
            if let Some(cache) = &cache {
                cache.mark_ready();
            }
            let mut state = self.state.lock().unwrap();
            state.loaded = Some(model.into());
            state.profile["phase"] = json!("ready");
            engine.openvino_cache = cache;
        } else {
            self.stop(engine).await;
            return false;
        }
        true
    }

    pub(super) async fn try_openvino_text(
        &self,
        engine: &mut Engine,
        config: &Value,
        model: &str,
        path: &str,
        body: &Map<String, Value>,
    ) -> bool {
        if model != TEXT_LEGACY || !compatible_chat(path, body) {
            return false;
        }
        let Some(devices) = self.openvino_devices(config) else {
            return false;
        };
        let Some(scheduler) = self.idle_policy.lock().unwrap().upgrade() else {
            return false;
        };
        let Some(item) = bundle(TEXT_BUNDLE, "openvino-lfm3-vl") else {
            return false;
        };
        let Some(key) = fingerprint(self, config, &item, model, &devices) else {
            return false;
        };
        let key = ChatTask::from_body(body).receipt(&key);
        let units = match config["processing_unit"].as_str().unwrap_or("auto") {
            "auto"
                if config["backend"].as_str().unwrap_or("auto") == "auto"
                    && config["gpu_device"].is_null() =>
            {
                self.openvino_receipts
                    .lock()
                    .unwrap()
                    .get(&key)
                    .unwrap_or_default()
                    .to_vec()
            }
            "auto" => Vec::new(),
            unit => vec![unit.to_ascii_uppercase()],
        };
        for unit in units {
            if !devices.supports(&unit) {
                continue;
            }
            let backend = format!("openvino-{}", unit.to_ascii_lowercase());
            if engine.openvino_key.as_ref() == Some(&key)
                && self.state.lock().unwrap().backend.as_ref() == Some(&backend)
                && engine
                    .child
                    .as_mut()
                    .is_some_and(|child| child.try_wait().ok().flatten().is_none())
            {
                return true;
            }
            self.stop(engine).await;
            if self
                .launch_openvino_text(engine, &scheduler, config, &item, model, &unit)
                .await
            {
                engine.openvino_key = Some(key.clone());
                return true;
            }
            self.remove_openvino_unit(&key, &unit);
        }
        false
    }

    fn remove_openvino_unit(&self, key: &str, unit: &str) {
        let mut receipts = self.openvino_receipts.lock().unwrap();
        if let Some(devices) = receipts.get(key) {
            let devices = devices
                .iter()
                .filter(|device| !device.eq_ignore_ascii_case(unit))
                .cloned()
                .collect();
            receipts.save(key.to_owned(), devices);
        }
    }

    pub(super) fn reject_openvino_text(&self, engine: &mut Engine) {
        if let Some(key) = engine.openvino_key.take()
            && let Some(backend) = &self.state.lock().unwrap().backend
            && let Some(unit) = backend.strip_prefix("openvino-")
        {
            self.remove_openvino_unit(&key, unit);
        }
    }

    pub(super) async fn try_openvino_speech(
        &self,
        config: &Value,
        model: &str,
        language: &str,
        audio: &[u8],
    ) -> Option<String> {
        if model != LEGACY || language != "en" {
            return None;
        }
        let devices = self.openvino_devices(config)?;
        let scheduler = self.idle_policy.lock().unwrap().upgrade()?;
        let item = bundle(SPEECH_BUNDLE, "openvino-whisper")?;
        let key = fingerprint(self, config, &item, LEGACY, &devices)?;
        let units = match config["processing_unit"].as_str()? {
            "auto" => self.openvino_receipts.lock().unwrap().get(&key)?.to_vec(),
            explicit => vec![explicit.to_ascii_uppercase()],
        };
        for unit in units {
            if devices.supports(&unit)
                && let Some((text, _)) = self
                    .openvino_speech(&scheduler, config, &item, &unit, audio)
                    .await
            {
                return Some(text);
            }
        }
        None
    }

    fn compile_cache(
        &self,
        task: &str,
        config: &Value,
        item: &Installed,
        model: &str,
        unit: &str,
    ) -> Option<CompileCache> {
        if !matches!(unit, "NPU" | "GPU") {
            return None;
        }
        let state = self.openvino_receipts.lock().unwrap().path.clone()?;
        let key = fingerprint(self, config, item, model, &self.openvino_devices(config)?)?;
        CompileCache::new(
            state.parent()?,
            &format!("{task}-{}", unit.to_ascii_lowercase()),
            &key,
            if model == TEXT_LEGACY {
                3072
            } else {
                CACHE_MIB
            },
        )
    }

    async fn openvino_speech(
        &self,
        scheduler: &Scheduler,
        config: &Value,
        model: &Installed,
        unit: &str,
        audio: &[u8],
    ) -> Option<(String, f64)> {
        let budget = policy::memory_mib(config) as u64;
        let limit = budget.checked_sub(DRIVER_RESERVE_MIB)?;
        if u64::from(model.memory.peak_mib) > limit {
            return None;
        }
        let leaf = leaf(scheduler, "openvino-speech", limit)?;
        let scratch = tempfile::tempdir_in(&self.directory).ok()?;
        let _speech = Speech {
            supervisor: self,
            scratch: scratch.path().to_owned(),
        };
        let (_wav, input) = speech::pcm_input(audio).ok()?;
        let output = scratch.path().join("result.json");
        let args = [
            worker(config).to_string_lossy().into_owned(),
            "transcribe".into(),
            model.path.to_string_lossy().into_owned(),
            unit.to_owned(),
        ];
        let cache = self.compile_cache("openvino-speech-cache", config, model, LEGACY, unit);
        let env = cache.as_ref().map(CompileCache::environment);
        let started = Instant::now();
        let mut child = spawn(
            &args,
            env.as_ref().map(|env| env.as_slice()).unwrap_or_default(),
            self.auxiliary_cpus(),
            input,
            Some(&output),
            false,
            Some(&leaf.0),
        )
        .ok()?;
        let pid = child.id()?;
        {
            let mut state = self.state.lock().unwrap();
            state.pid = Some(pid);
            state.loaded = Some(LEGACY.into());
            let backend = format!("openvino-{}", unit.to_ascii_lowercase());
            state.backend = Some(backend.clone());
            state.profile = json!({
                "backend": backend,
                "phase": if cache.as_ref().is_some_and(CompileCache::warm) { "warm-load" } else { "compile" },
            });
            state.failure = None;
        }
        self.started.notify_one();
        let status = tokio::time::timeout(COLD_COMPILE_TIMEOUT, async {
            loop {
                tokio::select! {
                    status = child.wait() => break status.ok().filter(|status| status.success()),
                    () = tokio::time::sleep(Duration::from_millis(50)) => {
                        if scheduler.chat_qualification_under_pressure()
                            || rss_mib(pid) + driver_ram_mib(pid) > limit as f64
                            || cache.as_ref().is_some_and(|cache| !cache.within_limit())
                        {
                            break None;
                        }
                    }
                }
            }
        })
        .await;
        self.state.lock().unwrap().pid = None;
        if !matches!(status, Ok(Some(_))) {
            let _ = child.kill().await;
            return None;
        }
        if cache.as_ref().is_some_and(|cache| !cache.within_limit()) {
            return None;
        }
        let reply = result(&output)?;
        let text = reply["text"].as_str()?.to_owned();
        if let Some(cache) = &cache {
            cache.mark_ready();
        }
        self.state.lock().unwrap().profile["phase"] = json!("ready");
        Some((text, started.elapsed().as_secs_f64() * 1000.0))
    }
}

fn words(text: &str) -> impl Iterator<Item = String> {
    text.split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(str::to_ascii_lowercase)
}

fn speech_errors(text: &str) -> usize {
    const EXPECTED: &str = "The quick brown fox jumps over the lazy dog";
    let expected: Vec<_> = words(EXPECTED).collect();
    let mut previous: Vec<_> = (0..=expected.len()).collect();
    for word in words(text) {
        let mut row = vec![previous[0] + 1];
        for (index, reference) in expected.iter().enumerate() {
            let cost = usize::from(word != *reference);
            row.push(
                (previous[index] + cost)
                    .min(row[index] + 1)
                    .min(previous[index + 1] + 1),
            );
        }
        previous = row;
    }
    previous[expected.len()]
}

async fn over_budget(scheduler: &Scheduler, pid: u32, limit: u64, cache: Option<&CompileCache>) {
    loop {
        if scheduler.chat_qualification_under_pressure()
            || rss_mib(pid) + driver_ram_mib(pid) > limit as f64
            || cache.is_some_and(|cache| !cache.within_limit())
        {
            return;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

fn compatible_chat(path: &str, body: &Map<String, Value>) -> bool {
    path == "/v1/chat/completions"
        && body.keys().all(|key| {
            matches!(
                key.as_str(),
                "messages"
                    | "model"
                    | "max_tokens"
                    | "stream"
                    | "temperature"
                    | "top_p"
                    | "top_k"
                    | "cache_prompt"
                    | "chat_template_kwargs"
            )
        })
        && body.get("chat_template_kwargs") == Some(&json!({"enable_thinking": false}))
        && body
            .get("messages")
            .and_then(Value::as_array)
            .is_some_and(|messages| {
                let Some((last, previous)) = messages.split_last() else {
                    return false;
                };
                let plain = |message: &Value| {
                    message.as_object().is_some_and(|value| value.len() == 2)
                        && matches!(
                            message["role"].as_str(),
                            Some("system" | "user" | "assistant")
                        )
                        && message["content"].is_string()
                };
                let final_image = last["role"] == "user"
                    && last["content"].as_array().is_some_and(|parts| {
                        let [text, image] = parts.as_slice() else {
                            return false;
                        };
                        text["type"] == "text"
                            && text["text"].is_string()
                            && image["type"] == "image_url"
                            && image["image_url"]["url"].as_str().is_some_and(|url| {
                                url.starts_with("data:image/png;base64,") && url.len() < 224 * 1024
                            })
                    });
                previous.iter().all(plain) && (plain(last) || final_image)
            })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_backend_preserves_unsupported_options_on_the_fallback() {
        let mut body = json!({
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 64,
            "chat_template_kwargs": {"enable_thinking": false}
        })
        .as_object()
        .unwrap()
        .clone();
        assert!(compatible_chat("/v1/chat/completions", &body));
        body.insert("tools".into(), json!([]));
        assert!(!compatible_chat("/v1/chat/completions", &body));
        assert!(!compatible_chat("/v1/chat/completions", &Map::new()));
    }

    #[test]
    fn npu_cache_evicts_old_fingerprints_and_rejects_nonfiles() {
        let state = tempfile::tempdir().unwrap();
        let first = "a".repeat(64);
        let second = "b".repeat(64);
        let cache = CompileCache::new(state.path(), "npu", &first, CACHE_MIB).unwrap();
        std::fs::write(cache.0.join("partial.blob"), b"test").unwrap();
        assert!(!cache.warm());
        cache.mark_ready();
        assert!(cache.warm());
        drop(cache);
        let cache = CompileCache::new(state.path(), "npu", &second, CACHE_MIB).unwrap();
        assert!(!state.path().join("npu").join(first).exists());
        std::fs::create_dir(cache.0.join("unexpected")).unwrap();
        assert!(!cache.within_limit());
        let path = cache.0.clone();
        drop(cache);
        assert!(!path.exists());
    }

    #[test]
    fn only_native_unit_names_are_matched() {
        let devices = Devices {
            devices: vec!["CPU".into(), "GPU.0".into(), "NPUX".into()],
            runtime: "runtime".into(),
            ..Devices::default()
        };
        assert!(devices.supports("CPU"));
        assert!(devices.supports("GPU"));
        assert!(!devices.supports("NPU"));
    }
}

#[cfg(test)]
mod hardware_discovery_tests {
    use super::*;

    #[tokio::test]
    async fn unresponsive_hardware_helper_has_a_deadline() {
        use std::{fs, os::unix::fs::PermissionsExt, time::Duration};

        let directory = tempfile::tempdir().unwrap();
        let executable = directory.path().join("helper");
        fs::write(&executable, "#!/bin/sh\nexec /usr/bin/sleep 120\n").unwrap();
        fs::set_permissions(&executable, fs::Permissions::from_mode(0o700)).unwrap();
        let result = tokio::time::timeout(
            Duration::from_secs(2),
            discover_hardware(executable.to_str().unwrap(), Duration::from_millis(100)),
        )
        .await;
        assert!(result.unwrap().is_none());
    }

    #[tokio::test]
    async fn missing_or_nonreporting_helper_is_unavailable() {
        let deadline = std::time::Duration::from_millis(100);
        assert!(
            discover_hardware("/missing/enzimos-live-gate", deadline)
                .await
                .is_none()
        );
        assert!(
            discover_hardware("/usr/bin/false", deadline)
                .await
                .is_none()
        );
    }
}

#[cfg(test)]
mod device_tests {
    use super::*;
    use std::os::unix::fs::symlink;

    #[test]
    fn device_identity_tracks_new_devices_and_replaced_links() {
        let class = tempfile::tempdir().unwrap();
        let card = class.path().join("card0");
        let empty = device_links(class.path());
        symlink("../../devices/first", &card).unwrap();
        let first = device_links(class.path());
        assert_ne!(first, empty);
        std::fs::remove_file(&card).unwrap();
        symlink("../../devices/second", &card).unwrap();
        assert_ne!(device_links(class.path()), first);
    }
}
