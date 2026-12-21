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
const MAX_PROBE_ATTEMPTS: u32 = 3;

// `run` identifies the run whose outcome later appears in `CalibrationResult`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub(super) struct CalibrationProgress {
    pub(super) run: u64,
    pub(super) step: u64,
    pub(super) total: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum CalibrationOutcome {
    // Results were saved.
    Succeeded,
    Failed,
    // Preempted by foreground work or stopped because local AI was turned off.
    Cancelled,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub(super) struct CalibrationResult {
    pub(super) run: u64,
    pub(super) outcome: CalibrationOutcome,
}

#[derive(Default)]
struct CalibrationState {
    progress: Option<CalibrationProgress>,
    last: Option<CalibrationResult>,
    runs: u64,
}

#[derive(Default)]
pub(super) struct Calibration(Mutex<CalibrationState>);

impl Calibration {
    fn state(&self) -> std::sync::MutexGuard<'_, CalibrationState> {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub(super) fn snapshot(&self) -> (Option<CalibrationProgress>, Option<CalibrationResult>) {
        let state = self.state();
        (state.progress.clone(), state.last.clone())
    }

    pub(super) fn is_running(&self) -> bool {
        self.state().progress.is_some()
    }

    fn begin(&self, total: u64) -> u64 {
        let mut state = self.state();
        state.runs += 1;
        let run = state.runs;
        state.progress = Some(CalibrationProgress {
            run,
            step: 0,
            total,
        });
        run
    }

    fn report_step(&self, step: u64, total: u64) {
        if let Some(progress) = self.state().progress.as_mut() {
            progress.step = step;
            progress.total = total;
        }
    }

    fn finish(&self, run: u64, outcome: CalibrationOutcome) {
        let mut state = self.state();
        state.progress = None;
        state.last = Some(CalibrationResult { run, outcome });
    }
}

fn local_ai_disabled_path() -> Option<PathBuf> {
    let base = std::env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))?;
    Some(base.join("enzimos/local-ai-disabled"))
}

fn local_ai_enabled_at(disabled_marker: Option<&Path>) -> bool {
    disabled_marker.is_none_or(|path| !path.exists())
}

fn local_ai_enabled() -> bool {
    local_ai_enabled_at(local_ai_disabled_path().as_deref())
}

struct CalibrationGuard<'a> {
    calibration: &'a Calibration,
    run: u64,
    outcome: CalibrationOutcome,
}

impl Drop for CalibrationGuard<'_> {
    fn drop(&mut self) {
        self.calibration.finish(self.run, self.outcome);
    }
}

#[derive(Default)]
pub(super) struct ProbeTracker {
    in_flight: bool,
    failed_identity: Option<Value>,
    failures: u32,
    next_retry: Option<Instant>,
}

impl ProbeTracker {
    fn backoff(failures: u32) -> Duration {
        Duration::from_secs(2u64 << failures.saturating_sub(1).min(4))
    }

    pub(super) fn should_probe(&self, identity: &Value, now: Instant) -> bool {
        if self.in_flight {
            return false;
        }
        if self.failed_identity.as_ref() == Some(identity) {
            if self.failures >= MAX_PROBE_ATTEMPTS {
                return false;
            }
            if self.next_retry.is_some_and(|retry| now < retry) {
                return false;
            }
        }
        true
    }

    fn begin(&mut self, identity: &Value, now: Instant) -> bool {
        if !self.should_probe(identity, now) {
            return false;
        }
        if self.failed_identity.as_ref() != Some(identity) {
            self.failed_identity = None;
            self.failures = 0;
            self.next_retry = None;
        }
        self.in_flight = true;
        true
    }

    fn finish_success(&mut self) {
        self.in_flight = false;
        self.failed_identity = None;
        self.failures = 0;
        self.next_retry = None;
    }

    fn finish_failure(&mut self, identity: Value, now: Instant) {
        self.in_flight = false;
        if self.failed_identity.as_ref() == Some(&identity) {
            self.failures = self.failures.saturating_add(1);
        } else {
            self.failed_identity = Some(identity);
            self.failures = 1;
        }
        self.next_retry =
            (self.failures < MAX_PROBE_ATTEMPTS).then(|| now + Self::backoff(self.failures));
    }

    fn take_next_backoff(&mut self, now: Instant) -> Option<Duration> {
        if self.in_flight || self.failures >= MAX_PROBE_ATTEMPTS {
            return None;
        }
        let retry = self.next_retry?;
        if retry <= now {
            // Consume expired deadline so early-return paths (busy engine, disabled AI,
            // missing worker) wait for an eligibility event instead of spinning at zero.
            self.next_retry = None;
            return None;
        }
        Some(retry - now)
    }
}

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
        if body_has_image(body) {
            Self::Image
        } else {
            Self::Text
        }
    }
}

pub(super) fn body_has_image(body: &Map<String, Value>) -> bool {
    body.get("messages")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|msg| msg.get("content").and_then(Value::as_array))
        .flatten()
        .any(|part| {
            matches!(
                part.get("type").and_then(Value::as_str),
                Some("image_url" | "image")
            ) || part.get("image_url").is_some()
        })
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

fn is_false(value: &bool) -> bool {
    !*value
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
struct Receipt {
    fingerprint: String,
    /// Qualified OpenVINO devices faster than the winning legacy runtime, in request order.
    devices: Vec<String>,
    /// Fastest measured legacy runtime ("cpu" or "vulkan"), so Auto keeps the real winner.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    baseline_winner: Option<String>,
    /// Exact tested profile (microbatch, load mode, context, etc.) for `baseline_winner`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    baseline_profile: Option<Value>,
    /// Task had no supported backend for this exact input fingerprint (retried if inputs change).
    #[serde(default, skip_serializing_if = "is_false")]
    unsupported: bool,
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

    fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    fn get(&self, fingerprint: &str) -> Option<&[String]> {
        self.values
            .iter()
            .find(|receipt| receipt.fingerprint == fingerprint)
            .map(|receipt| receipt.devices.as_slice())
    }

    fn baseline(&self, fingerprint: &str) -> Option<(&str, Option<&Value>)> {
        let receipt = self
            .values
            .iter()
            .find(|receipt| receipt.fingerprint == fingerprint)?;
        let winner = receipt.baseline_winner.as_deref()?;
        Some((winner, receipt.baseline_profile.as_ref()))
    }

    fn remove_unit(&mut self, fingerprint: &str, unit: &str) {
        let Some(existing) = self
            .values
            .iter()
            .find(|receipt| receipt.fingerprint == fingerprint)
            .cloned()
        else {
            return;
        };
        let devices = existing
            .devices
            .into_iter()
            .filter(|device| !device.eq_ignore_ascii_case(unit))
            .collect();
        self.save_batch(vec![Receipt {
            fingerprint: existing.fingerprint,
            devices,
            baseline_winner: existing.baseline_winner,
            baseline_profile: existing.baseline_profile,
            unsupported: existing.unsupported,
        }]);
    }

    fn save_batch(&mut self, batch: Vec<Receipt>) {
        if batch.is_empty() {
            return;
        }
        for entry in batch {
            self.values
                .retain(|existing| existing.fingerprint != entry.fingerprint);
            self.values.insert(0, entry);
        }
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

#[allow(unsafe_code, reason = "Linux syscall ABI (access).")]
fn device_access(dir: &Path, prefix: Option<&str>) -> Vec<(String, bool)> {
    let mut rows = Vec::new();
    let Ok(entries) = std::fs::read_dir(dir) else {
        return rows;
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if prefix.is_some_and(|p| !name.starts_with(p)) {
            continue;
        }
        let accessible = std::ffi::CString::new(entry.path().as_os_str().as_encoded_bytes())
            .ok()
            .is_some_and(|path| unsafe {
                libc::access(path.as_ptr(), libc::R_OK | libc::W_OK) == 0
            });
        rows.push((name, accessible));
    }
    rows.sort();
    rows
}

fn probe_identity(exe: &Path) -> Option<Value> {
    let dir = exe.parent()?;
    Some(json!([
        policy::file_identity(exe)?,
        policy::file_identity(&dir.join("libopenvino_intel_npu_compiler.so")),
        policy::file_identity(Path::new("/etc/OpenCL/vendors/intel.icd")),
        policy::file_identity(Path::new("/usr/lib/libOpenCL.so.1")),
        policy::file_identity(Path::new("/usr/lib/intel-opencl/libigdrcl.so")),
        policy::file_identity(Path::new("/usr/lib/libze_loader.so.1")),
        policy::file_identity(Path::new("/usr/lib/libze_intel_npu.so.1")),
        policy::file_identity(Path::new("/usr/lib/libze_intel_vpu.so.1")),
        device_links(Path::new("/sys/class/drm")),
        device_links(Path::new("/sys/class/accel")),
        device_access(Path::new("/dev/accel"), None),
        device_access(Path::new("/dev/dri"), Some("renderD")),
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
            "explicit_context": config.get("context").cloned().unwrap_or(Value::Null),
        })
    };
    Some(policy::fingerprint(&json!({
        "schema": 4,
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

fn companion_text_id(model: &str) -> String {
    if model == TEXT_LEGACY {
        TEXT_BUNDLE.to_owned()
    } else {
        format!("{model}-openvino")
    }
}

fn companion_text_bundle(model: &str) -> Option<Installed> {
    let id = companion_text_id(model);
    let store = Store::for_user().ok()?;
    let item = store.registry().ok()?.models.remove(&id)?;
    if item.runtime.engine != "openvino"
        || !matches!(
            item.profile.as_str(),
            "openvino-vlm" | "openvino-llm" | "openvino-chat"
        )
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
    // GenAI opens companion files by name. Reject any unlisted file in the
    // bundle directory so nothing can alter the graph, tokenizer, or config.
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

fn auto_chat_units(saved: Option<&[String]>, devices: &Devices) -> Vec<String> {
    match saved {
        Some(units) => units.to_vec(),
        // Before qualification completes, prefer OpenVINO GPU when the runtime exposes one.
        None if devices.supports("GPU") => vec!["GPU".to_owned()],
        None => Vec::new(),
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

    pub(super) fn calibration_available(&self, config: &Value) -> bool {
        if !worker(config).is_file() {
            return false;
        }
        let has_text = config["default_model"]
            .as_str()
            .and_then(companion_text_bundle)
            .is_some();
        let has_speech = bundle(SPEECH_BUNDLE, "openvino-whisper").is_some();
        has_text || has_speech
    }

    pub(super) async fn request_manual_calibration(&self) -> Result<Option<(u16, Value)>, Failure> {
        if !local_ai_enabled() {
            return Err(Failure::Conflict("local AI is disabled".into()));
        }
        let config = self.state.lock().unwrap().config.clone();
        if !self.calibration_available(&config) {
            self.calibration_manual
                .store(false, std::sync::atomic::Ordering::Relaxed);
            self.calibration_pending
                .store(false, std::sync::atomic::Ordering::Relaxed);
            return Err(unavailable(
                "processing speed test requires OpenVINO acceleration and a compatible model bundle",
            ));
        }
        let queued = self.prepare_manual_calibration_engine().await;
        self.calibration_manual
            .store(true, std::sync::atomic::Ordering::Relaxed);
        self.calibration_pending
            .store(true, std::sync::atomic::Ordering::Relaxed);
        self.openvino_requested.notify_one();
        Ok(Some((202, json!({"started": true, "queued": queued}))))
    }

    pub(super) async fn prepare_manual_calibration_engine(&self) -> bool {
        // If a worker is resident only because of the idle timer (no active jobs),
        // unload it immediately so the user's manual test starts right away.
        if let Ok(mut engine) = self.engine.try_lock() {
            if engine.child.is_some() {
                if self.state.lock().unwrap().jobs == 0 {
                    self.stop(&mut engine).await;
                    false
                } else {
                    true
                }
            } else {
                false
            }
        } else {
            true
        }
    }

    pub(super) fn calibration_stale(&self, config: &Value) -> bool {
        if !local_ai_enabled() || self.calibration.is_running() {
            return false;
        }
        let receipts = self.openvino_receipts.lock().unwrap();
        if receipts.is_empty() {
            return false;
        }
        let Some(devices) = self.openvino_devices(config) else {
            return false;
        };
        if let Some(model) = config["default_model"].as_str()
            && let Some(item) = companion_text_bundle(model)
            && let Some(key) = fingerprint(self, config, &item, model, &devices)
            && [ChatTask::Text, ChatTask::Image]
                .into_iter()
                .any(|task| receipts.get(&task.receipt(&key)).is_none())
        {
            return true;
        }
        if let Some(item) = bundle(SPEECH_BUNDLE, "openvino-whisper")
            && let Some(key) = fingerprint(self, config, &item, LEGACY, &devices)
            && receipts.get(&key).is_none()
        {
            return true;
        }
        false
    }

    pub(super) fn openvino_baseline_winner(
        &self,
        config: &Value,
        model: &str,
        has_image: bool,
    ) -> Option<(String, Option<Value>)> {
        let devices = self.openvino_devices(config)?;
        let item = companion_text_bundle(model)?;
        let key = fingerprint(self, config, &item, model, &devices)?;
        let task = if has_image {
            ChatTask::Image
        } else {
            ChatTask::Text
        };
        let receipt_key = task.receipt(&key);
        let receipts = self.openvino_receipts.lock().unwrap();
        if receipts.get(&receipt_key).is_some_and(|u| !u.is_empty()) {
            return None;
        }
        receipts
            .baseline(&receipt_key)
            .map(|(winner, profile)| (winner.to_owned(), profile.cloned()))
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

    /// Available speech runtimes detected on this machine for the active default speech model,
    /// with qualification status.
    pub fn speech_runtimes(&self) -> Vec<(&'static str, bool)> {
        let model = {
            let state = self.state.lock().unwrap();
            state.config["default_speech_model"]
                .as_str()
                .unwrap_or_default()
                .to_owned()
        };
        self.speech_runtimes_for_model(&model)
    }

    /// Available speech runtimes detected on this machine that can run `model`,
    /// with qualification status.
    pub fn speech_runtimes_for_model(&self, model: &str) -> Vec<(&'static str, bool)> {
        let config = self.state.lock().unwrap().config.clone();
        let devices = self.openvino_devices(&config);
        let speech_bundle = (model == LEGACY)
            .then(|| bundle(SPEECH_BUNDLE, "openvino-whisper"))
            .flatten();
        let qualified_units: Vec<String> = devices
            .as_ref()
            .zip(speech_bundle.as_ref())
            .and_then(|(devices, item)| {
                let key = fingerprint(self, &config, item, LEGACY, devices)?;
                self.openvino_receipts
                    .lock()
                    .unwrap()
                    .get(&key)
                    .map(ToOwned::to_owned)
            })
            .unwrap_or_default();
        let is_whisper = matches!(
            config["models"][model]
                .get("architecture")
                .and_then(Value::as_str),
            None | Some("whisper")
        );
        let has_vulkan = is_whisper
            && speech::vulkan_cli(&config).is_some()
            && self.gpus.get().is_some_and(|gpus| !gpus.is_empty());
        speech_runtimes_from(
            has_vulkan,
            speech_bundle.is_some(),
            devices.as_ref(),
            &qualified_units,
        )
    }

    pub(super) fn speech_runtime_preference(&self) -> String {
        self.idle_policy
            .lock()
            .unwrap()
            .upgrade()
            .and_then(|scheduler| scheduler.service_runtime("transcription"))
            .unwrap_or_else(|| "auto".into())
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

    /// Qualify at startup, on udev/package changes via inotify, and when foreground work releases the runtime.
    pub async fn monitor_acceleration(self: Arc<Self>) {
        self.discover_acceleration().await;
        let worker_dir = {
            let config = self.state.lock().unwrap().config.clone();
            worker(&config)
                .parent()
                .map(Path::to_path_buf)
                .unwrap_or_else(|| PathBuf::from("/usr/lib/enzimos-inference/openvino"))
        };
        let (watching, watches_ready) = tokio::sync::oneshot::channel();
        let _watcher = tokio::spawn(watch_acceleration_changes(
            self.openvino_requested.clone(),
            self.openvino_preempt.clone(),
            self.calibration_active.clone(),
            worker_dir,
            watching,
        ));
        // Changes before the watches exist would otherwise go unnoticed.
        let _ = watches_ready.await;
        loop {
            self.qualify_openvino().await;
            let delay = self
                .openvino_probe
                .lock()
                .unwrap()
                .take_next_backoff(Instant::now());
            match delay {
                Some(wait) => {
                    tokio::select! {
                        () = self.openvino_requested.notified() => {},
                        () = tokio::time::sleep(wait) => {},
                    }
                }
                None => self.openvino_requested.notified().await,
            }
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
        if !local_ai_enabled() {
            self.calibration_pending
                .store(false, std::sync::atomic::Ordering::Relaxed);
            return;
        }
        let config = self.state.lock().unwrap().config.clone();
        let Some(identity) = probe_identity(worker(&config)) else {
            self.calibration_manual
                .store(false, std::sync::atomic::Ordering::Relaxed);
            self.calibration_pending
                .store(false, std::sync::atomic::Ordering::Relaxed);
            return;
        };
        let Some(scheduler) = self.idle_policy.lock().unwrap().upgrade() else {
            self.calibration_pending
                .store(true, std::sync::atomic::Ordering::Relaxed);
            return;
        };
        let preempt = self.openvino_preempt.notified();
        tokio::pin!(preempt);
        preempt.as_mut().enable();
        // Check engine availability BEFORE admitting any job so a resident worker
        // never gets its idle timer reset or self-notifies in a retry loop.
        let Ok(mut engine) = self.engine.try_lock() else {
            self.calibration_pending
                .store(true, std::sync::atomic::Ordering::Relaxed);
            return;
        };
        if engine.child.is_some() {
            self.calibration_pending
                .store(true, std::sync::atomic::Ordering::Relaxed);
            return;
        }
        let Ok(_job) = self.admit_background() else {
            self.calibration_pending
                .store(true, std::sync::atomic::Ordering::Relaxed);
            return;
        };
        self.calibration_pending
            .store(false, std::sync::atomic::Ordering::Relaxed);
        if self.openvino_devices(&config).is_none() {
            if !self
                .openvino_probe
                .lock()
                .unwrap()
                .begin(&identity, Instant::now())
            {
                return;
            }
            let probed = async {
                let probe = leaf(&scheduler, "openvino-probe", PROBE_MIB)?;
                let scratch = tempfile::tempdir_in(&self.directory).ok()?;
                let output = scratch.path().join("devices.json");
                let args = [
                    worker(&config).to_string_lossy().into_owned(),
                    "devices".into(),
                ];
                let mut child = spawn(
                    &args,
                    &[],
                    self.auxiliary_cpus(),
                    Stdio::null(),
                    Some(&output),
                    false,
                    Some(&probe.0),
                )
                .ok()?;
                let status = tokio::time::timeout(Duration::from_secs(8), child.wait()).await;
                if !matches!(status, Ok(Ok(status)) if status.success()) {
                    let _ = child.kill().await;
                    return None;
                }
                drop(probe);
                result(&output).and_then(|value| serde_json::from_value(value).ok())
            }
            .await;
            let Some(devices) = probed else {
                self.openvino_probe
                    .lock()
                    .unwrap()
                    .finish_failure(identity, Instant::now());
                return;
            };
            if probe_identity(worker(&config)).as_ref() != Some(&identity) {
                self.openvino_probe.lock().unwrap().finish_success();
                return;
            }
            *self.openvino_devices.write().unwrap() = Some(DeviceProbe { identity, devices });
            self.openvino_probe.lock().unwrap().finish_success();
        }
        let Some(devices) = self.openvino_devices(&config) else {
            return;
        };
        if !local_ai_enabled() {
            return;
        }
        // Calibration runs ONLY on first enable (no saved results yet) or when
        // explicitly requested via the manual Settings button. Stale saved
        // results never trigger automatic re-runs; Auto falls back to the
        // uncalibrated default and Settings recommends a manual re-test.
        let manual = self
            .calibration_manual
            .load(std::sync::atomic::Ordering::Relaxed);
        let has_saved = !self.openvino_receipts.lock().unwrap().is_empty();
        if !manual && has_saved {
            return;
        }
        // Refresh hardware snapshot before qualification so manual re-tests
        // reflect current hardware without requiring a daemon restart.
        {
            let refreshed = policy::hardware();
            let mut s = self.state.lock().unwrap();
            let worker_cpus = s.hw["worker_cpus"].clone();
            s.hw = refreshed;
            s.hw["worker_cpus"] = worker_cpus;
        }
        let units: Vec<&str> = DEVICES
            .into_iter()
            .filter(|unit| devices.supports(unit))
            .collect();
        let text_model = config["default_model"].as_str().map(str::to_owned);
        let text_plan = text_model.as_deref().and_then(|model| {
            let item = companion_text_bundle(model)?;
            let key = fingerprint(self, &config, &item, model, &devices)?;
            let receipts = self.openvino_receipts.lock().unwrap();
            let tasks: Vec<ChatTask> = [ChatTask::Text, ChatTask::Image]
                .into_iter()
                .filter(|task| manual || receipts.get(&task.receipt(&key)).is_none())
                .collect();
            (!tasks.is_empty()).then_some((model.to_owned(), item, key, tasks))
        });
        let speech_plan = bundle(SPEECH_BUNDLE, "openvino-whisper").and_then(|item| {
            let key = fingerprint(self, &config, &item, LEGACY, &devices)?;
            let missing = self.openvino_receipts.lock().unwrap().get(&key).is_none();
            (manual || missing).then_some((item, key))
        });
        let text_steps = text_plan.as_ref().map_or(0u64, |(_, _, _, tasks)| {
            tasks.len() as u64 * (2 + units.len() as u64)
        });
        let speech_steps = if speech_plan.is_some() {
            1 + units.len() as u64
        } else {
            0
        };
        let total = text_steps + speech_steps;
        if total == 0 {
            self.calibration_manual
                .store(false, std::sync::atomic::Ordering::Relaxed);
            return;
        }
        if self.yield_to_foreground(preempt.as_mut()) {
            return;
        }
        self.calibration_manual
            .store(false, std::sync::atomic::Ordering::Relaxed);
        run_staged_batch(
            &self.calibration,
            &self.calibration_active,
            preempt,
            &self.openvino_receipts,
            total,
            local_ai_enabled,
            async {
                let mut staged = Vec::new();
                let mut step = 0u64;
                if let Some((model, item, key, tasks)) = text_plan {
                    for task in tasks {
                        if !local_ai_enabled() {
                            return None;
                        }
                        let receipt_key = task.receipt(&key);
                        let entry = self
                            .qualify_chat_task(
                                &mut engine,
                                &scheduler,
                                &config,
                                &model,
                                &item,
                                &units,
                                task,
                                receipt_key,
                                &mut step,
                                total,
                            )
                            .await?;
                        staged.push(entry);
                    }
                }
                if let Some((item, key)) = speech_plan {
                    if !local_ai_enabled() {
                        return None;
                    }
                    let entry = self
                        .qualify_openvino_speech(
                            &scheduler, &config, &item, key, &units, &mut step, total,
                        )
                        .await?;
                    staged.push(entry);
                }
                Some(staged)
            },
        )
        .await;
        self.stop(&mut engine).await;
    }

    // Queues calibration again when foreground work was admitted while
    // qualification held the engine, such as during the device probe.
    fn yield_to_foreground<'a>(
        &'a self,
        mut preempt: std::pin::Pin<&mut tokio::sync::futures::Notified<'a>>,
    ) -> bool {
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        // A spent waiter is replaced so later admissions still cancel the batch.
        if std::future::Future::poll(preempt.as_mut(), &mut cx).is_ready() {
            preempt.set(self.openvino_preempt.notified());
            preempt.as_mut().enable();
        }
        // `admit` counts its job before notifying, so this sees any request
        // whose signal predates the re-armed waiter.
        let jobs = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .jobs;
        if jobs <= 1 {
            return false;
        }
        self.calibration_pending
            .store(true, std::sync::atomic::Ordering::Relaxed);
        true
    }

    #[allow(clippy::too_many_arguments)]
    async fn qualify_openvino_speech(
        &self,
        scheduler: &Scheduler,
        config: &Value,
        item: &Installed,
        key: String,
        units: &[&str],
        step: &mut u64,
        total: u64,
    ) -> Option<Receipt> {
        let Ok(legacy) = speech::Plan::new(config, LEGACY, "en") else {
            *step += 1 + units.len() as u64;
            self.calibration.report_step(*step, total);
            return None;
        };
        let audio = include_bytes!("benchmark.wav");
        let budget = policy::memory_mib(config) as u64;
        let baseline = leaf(scheduler, "openvino-speech-baseline", budget)?;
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
            *step += 1 + units.len() as u64;
            self.calibration.report_step(*step, total);
            return None;
        };
        drop(baseline);
        *step += 1;
        self.calibration.report_step(*step, total);
        if baseline_text.trim().is_empty() {
            *step += units.len() as u64;
            self.calibration.report_step(*step, total);
            return None;
        }
        let mut scores = Vec::new();
        for &unit in units {
            if !local_ai_enabled() {
                return None;
            }
            if self
                .openvino_speech(scheduler, config, item, unit, audio)
                .await
                .is_some()
                && let Some((text, millis)) = self
                    .openvino_speech(scheduler, config, item, unit, audio)
                    .await
                && speech_errors(&text) <= speech_errors(&baseline_text)
                && millis < elapsed.as_secs_f64() * 1000.0
            {
                scores.push((unit.to_owned(), millis));
            }
            *step += 1;
            self.calibration.report_step(*step, total);
        }
        if !local_ai_enabled() {
            return None;
        }
        scores.sort_by(|a, b| a.1.total_cmp(&b.1));
        Some(Receipt {
            fingerprint: key,
            devices: scores.into_iter().map(|(unit, _)| unit).collect(),
            baseline_winner: None,
            baseline_profile: None,
            unsupported: false,
        })
    }

    #[allow(clippy::too_many_arguments)]
    async fn qualify_chat_task(
        &self,
        engine: &mut Engine,
        scheduler: &Scheduler,
        config: &Value,
        model: &str,
        item: &Installed,
        units: &[&str],
        task: ChatTask,
        receipt: String,
        step: &mut u64,
        total: u64,
    ) -> Option<Receipt> {
        let budget = policy::memory_mib(config) as u64;
        let hw = self.state.lock().unwrap().hw.clone();
        let mut baseline: Option<(f64, String, Value)> = None;
        for backend in ["cpu", "vulkan"] {
            if !local_ai_enabled() {
                return None;
            }
            let leaf = leaf(scheduler, "openvino-text-baseline", budget)?;
            let mut cfg = config.clone();
            cfg["backend"] = json!(backend);
            cfg["processing_unit"] = json!("auto");
            // Never clone an explicit GPU device into an Auto calibration receipt.
            cfg["gpu_device"] = Value::Null;
            let Ok(mut profile) = execution_plan(&cfg, model, &hw) else {
                *step += 1;
                self.calibration.report_step(*step, total);
                continue;
            };
            if backend == "vulkan" {
                profile["load_mode"] = json!("none");
                profile["repack"] = json!(false);
                profile["ubatch_size"] = json!(32);
                if cfg["context"].is_null() {
                    cfg["context"] = json!(4096);
                }
                profile["context"] = cfg["context"].clone();
            }
            if self
                .launch_text(engine, model, &cfg, &profile, Some(&leaf.0))
                .await
                .is_ok()
                && let Some(score) = self.text_score(scheduler, budget, model, task).await
                && baseline.as_ref().is_none_or(|(best, _, _)| score < *best)
            {
                baseline = Some((score, backend.to_owned(), profile));
            }
            self.stop(engine).await;
            *step += 1;
            self.calibration.report_step(*step, total);
        }
        // The GGUF installation may have no image projection. Compare the
        // working vision backends in that case, with ordinary chat unchanged.
        let (baseline_score, baseline_winner, baseline_profile) = match (baseline, task) {
            (Some((score, winner, profile)), _) => (score, Some(winner), Some(profile)),
            (None, ChatTask::Image) => (f64::INFINITY, None, None),
            (None, ChatTask::Text) => {
                *step += units.len() as u64;
                self.calibration.report_step(*step, total);
                return None;
            }
        };
        let mut scores = Vec::new();
        for &unit in units {
            if !local_ai_enabled() {
                return None;
            }
            if self
                .launch_openvino_text(engine, scheduler, config, item, model, unit)
                .await
                && self
                    .text_score(scheduler, budget - DRIVER_RESERVE_MIB, model, task)
                    .await
                    .is_some()
                && let Some(score) = self
                    .text_score(scheduler, budget - DRIVER_RESERVE_MIB, model, task)
                    .await
                && score < baseline_score
            {
                scores.push((unit.to_owned(), score));
            }
            self.stop(engine).await;
            *step += 1;
            self.calibration.report_step(*step, total);
        }
        if !local_ai_enabled() {
            return None;
        }
        scores.sort_by(|a, b| a.1.total_cmp(&b.1));
        if matches!(task, ChatTask::Image) && baseline_winner.is_none() && scores.is_empty() {
            // If GGUF has an mmproj, failing every candidate is transient: abort & retry.
            // If GGUF has no mmproj and no OpenVINO unit worked, record unsupported tied to
            // this input fingerprint so it retries automatically if models/drivers change.
            if config["models"][model]["mmproj"].is_string() {
                return None;
            }
            return Some(Receipt {
                fingerprint: receipt,
                devices: Vec::new(),
                baseline_winner: None,
                baseline_profile: None,
                unsupported: true,
            });
        }
        Some(Receipt {
            fingerprint: receipt,
            devices: scores.into_iter().map(|(unit, _)| unit).collect(),
            baseline_winner,
            baseline_profile,
            unsupported: false,
        })
    }

    async fn text_score(
        &self,
        scheduler: &Scheduler,
        limit: u64,
        model: &str,
        task: ChatTask,
    ) -> Option<f64> {
        let mut body = json!({
            "model": model,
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
        if !compatible_chat(path, body) {
            return false;
        }
        let Some(devices) = self.openvino_devices(config) else {
            return false;
        };
        let Some(scheduler) = self.idle_policy.lock().unwrap().upgrade() else {
            return false;
        };
        let Some(item) = companion_text_bundle(model) else {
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
                let receipts = self.openvino_receipts.lock().unwrap();
                auto_chat_units(receipts.get(&key), &devices)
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
        self.openvino_receipts
            .lock()
            .unwrap()
            .remove_unit(key, unit);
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
        runtime_override: Option<&str>,
    ) -> Option<(String, Duration, f64, String)> {
        if model != LEGACY || language != "en" {
            return None;
        }
        let devices = self.openvino_devices(config)?;
        let scheduler = self.idle_policy.lock().unwrap().upgrade()?;
        let item = bundle(SPEECH_BUNDLE, "openvino-whisper")?;
        let key = fingerprint(self, config, &item, LEGACY, &devices)?;
        let effective = runtime_override
            .filter(|runtime| *runtime != "auto")
            .unwrap_or_else(|| config["processing_unit"].as_str().unwrap_or("auto"));
        let qualified = self
            .openvino_receipts
            .lock()
            .unwrap()
            .get(&key)
            .map(ToOwned::to_owned);
        let units = select_openvino_speech_units(effective, qualified.as_deref())?;
        for unit in units {
            if devices.supports(&unit)
                && let Some((text, elapsed, peak_mib)) = self
                    .openvino_speech_measured(&scheduler, config, &item, &unit, audio)
                    .await
            {
                let backend = format!("openvino-{}", unit.to_ascii_lowercase());
                eprintln!(
                    "enzimos-inference: speech using OpenVINO {unit} for {model} ({:.0}ms, {:.0} MiB)",
                    elapsed.as_secs_f64() * 1000.0,
                    peak_mib
                );
                return Some((text, elapsed, peak_mib, backend));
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
        let (text, elapsed, _) = self
            .openvino_speech_measured(scheduler, config, model, unit, audio)
            .await?;
        Some((text, elapsed.as_secs_f64() * 1000.0))
    }

    async fn openvino_speech_measured(
        &self,
        scheduler: &Scheduler,
        config: &Value,
        model: &Installed,
        unit: &str,
        audio: &[u8],
    ) -> Option<(String, Duration, f64)> {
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
        let mut peak_mib = 0.0f64;
        let status = tokio::time::timeout(COLD_COMPILE_TIMEOUT, async {
            loop {
                tokio::select! {
                    status = child.wait() => break status.ok().filter(|status| status.success()),
                    () = tokio::time::sleep(Duration::from_millis(50)) => {
                        let used = rss_mib(pid) + driver_ram_mib(pid);
                        if used > peak_mib {
                            peak_mib = used;
                        }
                        if scheduler.chat_qualification_under_pressure()
                            || used > limit as f64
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
        Some((text, started.elapsed(), peak_mib))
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

    #[test]
    #[allow(unsafe_code, reason = "Linux syscall ABI (geteuid).")]
    fn device_access_tracks_permission_recovery_and_probe_tracker_bounds_retries() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let node = dir.path().join("accel0");
        std::fs::write(&node, b"").unwrap();
        std::fs::set_permissions(&node, std::fs::Permissions::from_mode(0o000)).unwrap();
        let denied = device_access(dir.path(), None);
        std::fs::set_permissions(&node, std::fs::Permissions::from_mode(0o600)).unwrap();
        let allowed = device_access(dir.path(), None);
        assert_eq!(allowed, vec![("accel0".to_owned(), true)]);
        if unsafe { libc::geteuid() } != 0 {
            assert_eq!(denied, vec![("accel0".to_owned(), false)]);
            assert_ne!(denied, allowed);
        }

        let mut tracker = ProbeTracker::default();
        let id_a = json!(["worker-v1", denied]);
        let id_b = json!(["worker-v1", allowed]);
        let t0 = Instant::now();
        assert!(tracker.begin(&id_a, t0));
        // Repeated polls while in-flight are suppressed.
        assert!(!tracker.should_probe(&id_a, t0));
        tracker.finish_failure(id_a.clone(), t0);
        // Immediate retry is suppressed by backoff.
        assert!(!tracker.should_probe(&id_a, t0 + Duration::from_secs(1)));
        let t1 = t0 + Duration::from_secs(3);
        assert!(tracker.begin(&id_a, t1));
        tracker.finish_failure(id_a.clone(), t1);
        let t2 = t1 + Duration::from_secs(5);
        assert!(tracker.begin(&id_a, t2));
        tracker.finish_failure(id_a.clone(), t2);
        // After MAX_PROBE_ATTEMPTS, retries stop completely for the same identity.
        assert!(!tracker.should_probe(&id_a, t2 + Duration::from_secs(3600)));
        assert!(tracker.take_next_backoff(t2).is_none());
        // A busy engine across an expired deadline consumes the deadline once and never
        // returns a zero-duration spin sleep.
        let mut busy_tracker = ProbeTracker::default();
        assert!(busy_tracker.begin(&id_a, t0));
        busy_tracker.finish_failure(id_a.clone(), t0);
        assert!(
            busy_tracker
                .take_next_backoff(t0 + Duration::from_secs(1))
                .is_some()
        );
        assert!(
            busy_tracker
                .take_next_backoff(t0 + Duration::from_secs(5))
                .is_none()
        );
        assert!(
            busy_tracker
                .take_next_backoff(t0 + Duration::from_secs(5))
                .is_none()
        );
        assert!(busy_tracker.begin(&id_a, t0 + Duration::from_secs(5)));
        // A permission or package change alters the identity and allows probing again.
        assert!(tracker.should_probe(&id_b, t2));
    }

    #[tokio::test]
    async fn fake_worker_late_install_failure_and_recovery_probe() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let worker_path = dir.path().join("enzimos-openvino");
        // Before install, no identity exists.
        assert!(probe_identity(&worker_path).is_none());

        // Late install of a failing worker: identity appears, probe fails and is bounded.
        std::fs::write(&worker_path, "#!/bin/sh\nexit 1\n").unwrap();
        std::fs::set_permissions(&worker_path, std::fs::Permissions::from_mode(0o755)).unwrap();
        let fail_id = probe_identity(&worker_path).unwrap();
        let mut tracker = ProbeTracker::default();
        let now = Instant::now();
        assert!(tracker.begin(&fail_id, now));
        let status = tokio::process::Command::new(&worker_path)
            .arg("devices")
            .status()
            .await
            .unwrap();
        assert!(!status.success());
        tracker.finish_failure(fail_id.clone(), now);
        assert!(!tracker.should_probe(&fail_id, now));

        // Replacing worker with a working one changes identity and succeeds.
        std::fs::write(
            &worker_path,
            "#!/bin/sh\nprintf '{\"devices\":[\"CPU\",\"NPU\"],\"runtime\":\"test\",\"unavailable\":{}}'\n",
        )
        .unwrap();
        let ok_id = probe_identity(&worker_path).unwrap();
        assert_ne!(fail_id, ok_id);
        assert!(tracker.begin(&ok_id, now));
        let out = tokio::process::Command::new(&worker_path)
            .arg("devices")
            .output()
            .await
            .unwrap();
        assert!(out.status.success());
        let parsed: Devices = serde_json::from_slice(&out.stdout).unwrap();
        assert!(parsed.supports("NPU"));
        tracker.finish_success();

        // Uncalibrated OpenVINO auto prior picks GPU when present, empty when absent,
        // and honors saved calibration receipts once present.
        let with_gpu = Devices {
            devices: vec!["CPU".into(), "GPU".into(), "NPU".into()],
            runtime: "test".into(),
            unavailable: Default::default(),
        };
        assert_eq!(auto_chat_units(None, &with_gpu), vec!["GPU"]);
        assert_eq!(
            auto_chat_units(Some(&["NPU".into(), "GPU".into()]), &with_gpu),
            vec!["NPU", "GPU"]
        );
        assert!(auto_chat_units(None, &parsed).is_empty());
    }

    #[test]
    fn calibration_does_not_start_when_local_ai_is_disabled() {
        let dir = tempfile::tempdir().unwrap();
        let marker = dir.path().join("local-ai-disabled");
        assert!(local_ai_enabled_at(Some(&marker)));
        std::fs::write(&marker, b"").unwrap();
        assert!(!local_ai_enabled_at(Some(&marker)));
        // With the disabled marker present, calibration must not save any receipt.
        let mut receipts = Receipts::open(Some(dir.path()));
        if local_ai_enabled_at(Some(&marker)) {
            receipts.save_batch(vec![Receipt {
                fingerprint: "k".into(),
                devices: vec!["GPU".into()],
                baseline_winner: None,
                baseline_profile: None,
                unsupported: false,
            }]);
        }
        assert!(receipts.get("k").is_none());
        assert!(!dir.path().join("openvino-qualification.json").exists());
    }

    #[test]
    fn non_chat_and_multipart_image_detection_never_panics() {
        let completion = json!({"prompt": "Hello world"})
            .as_object()
            .unwrap()
            .clone();
        assert!(!body_has_image(&completion));

        let tokenize = json!({"content": "Hello world"})
            .as_object()
            .unwrap()
            .clone();
        assert!(!body_has_image(&tokenize));

        let text_multipart = json!({
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
        })
        .as_object()
        .unwrap()
        .clone();
        assert!(!body_has_image(&text_multipart));

        let image_multipart = json!({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
                ]
            }]
        })
        .as_object()
        .unwrap()
        .clone();
        assert!(body_has_image(&image_multipart));
    }

    #[tokio::test]
    async fn staged_calibration_interrupts_image_scoring_and_handles_failure_and_reenable() {
        let dir = tempfile::tempdir().unwrap();
        let marker = dir.path().join("local-ai-disabled");
        let progress = Calibration::default();
        let active = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let preempt = Arc::new(tokio::sync::Notify::new());
        let receipts = Mutex::new(Receipts::open(Some(dir.path())));

        // 1. Real mid-image scoring interruption: text phase completes, image scoring
        // enters flight, preempt fires (simulating disable mid-image), and the image
        // scoring future is dropped before completing. Nothing is saved on disk.
        let image_started = Arc::new(tokio::sync::Notify::new());
        let image_finished = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let started_c = image_started.clone();
        let finished_c = image_finished.clone();
        let preempt_c = preempt.clone();
        let marker_c = marker.clone();
        let cancel_task = tokio::spawn(async move {
            started_c.notified().await;
            std::fs::write(&marker_c, b"").unwrap();
            preempt_c.notify_one();
        });
        let marker_chk = marker.clone();
        let outcome = run_staged_batch(
            &progress,
            &active,
            std::pin::pin!(preempt.notified()),
            &receipts,
            9,
            || local_ai_enabled_at(Some(&marker_chk)),
            async {
                let mut staged = Vec::new();
                staged.push(Receipt {
                    fingerprint: "fp-text".into(),
                    devices: vec![],
                    baseline_winner: Some("cpu".into()),
                    baseline_profile: Some(json!({"backend": "cpu", "repack": false})),
                    unsupported: false,
                });
                // Enter image scoring and wait until cancelled.
                image_started.notify_one();
                std::future::pending::<()>().await;
                finished_c.store(true, std::sync::atomic::Ordering::Relaxed);
                Some(staged)
            },
        )
        .await;
        cancel_task.await.unwrap();
        assert_eq!(outcome, CalibrationOutcome::Cancelled);
        assert!(!image_finished.load(std::sync::atomic::Ordering::Relaxed));
        assert!(!progress.is_running());
        assert!(!active.load(std::sync::atomic::Ordering::Relaxed));
        assert!(receipts.lock().unwrap().get("fp-text").is_none());
        assert!(!dir.path().join("openvino-qualification.json").exists());

        // 2. Phase failure (speech returns None while still enabled): whole batch is aborted.
        std::fs::remove_file(&marker).unwrap();
        let marker_f = marker.clone();
        let outcome = run_staged_batch(
            &progress,
            &active,
            std::pin::pin!(preempt.notified()),
            &receipts,
            9,
            || local_ai_enabled_at(Some(&marker_f)),
            async {
                let mut staged = Vec::new();
                staged.push(Receipt {
                    fingerprint: "fp-text".into(),
                    devices: vec![],
                    baseline_winner: Some("cpu".into()),
                    baseline_profile: Some(json!({"backend": "cpu", "repack": false})),
                    unsupported: false,
                });
                staged.push(Receipt {
                    fingerprint: "fp-image".into(),
                    devices: vec![],
                    baseline_winner: Some("vulkan".into()),
                    baseline_profile: Some(json!({
                        "backend": "vulkan",
                        "load_mode": "none",
                        "repack": false,
                        "ubatch_size": 32,
                        "context": 4096,
                    })),
                    unsupported: false,
                });
                let _ = staged;
                None
            },
        )
        .await;
        assert_eq!(outcome, CalibrationOutcome::Failed);
        assert!(!dir.path().join("openvino-qualification.json").exists());

        // 3. Re-enable and full success: opposing text (CPU) vs image (Vulkan + tested profile)
        // winners persist across restart and survive OpenVINO unit eviction.
        let marker_ok = marker.clone();
        let vk_profile = json!({
            "backend": "vulkan",
            "load_mode": "none",
            "repack": false,
            "ubatch_size": 32,
            "context": 4096,
        });
        let vk_profile_c = vk_profile.clone();
        let outcome = run_staged_batch(
            &progress,
            &active,
            std::pin::pin!(preempt.notified()),
            &receipts,
            9,
            || local_ai_enabled_at(Some(&marker_ok)),
            async move {
                Some(vec![
                    Receipt {
                        fingerprint: "fp-text".into(),
                        devices: vec![],
                        baseline_winner: Some("cpu".into()),
                        baseline_profile: Some(json!({"backend": "cpu", "repack": false})),
                        unsupported: false,
                    },
                    Receipt {
                        fingerprint: "fp-image".into(),
                        devices: vec!["GPU".into()],
                        baseline_winner: Some("vulkan".into()),
                        baseline_profile: Some(vk_profile_c),
                        unsupported: false,
                    },
                    Receipt {
                        fingerprint: "fp-speech".into(),
                        devices: vec!["NPU".into()],
                        baseline_winner: None,
                        baseline_profile: None,
                        unsupported: false,
                    },
                ])
            },
        )
        .await;
        assert_eq!(outcome, CalibrationOutcome::Succeeded);
        let mut reloaded = Receipts::open(Some(dir.path()));
        assert!(!reloaded.is_empty());
        assert_eq!(reloaded.baseline("fp-text").map(|(w, _)| w), Some("cpu"));
        assert_eq!(
            reloaded.baseline("fp-image"),
            Some(("vulkan", Some(&vk_profile)))
        );
        // Evicting a failed OpenVINO GPU unit preserves the saved image Vulkan winner & profile.
        reloaded.remove_unit("fp-image", "GPU");
        let after_evict = Receipts::open(Some(dir.path()));
        assert_eq!(after_evict.get("fp-image"), Some(&[][..]));
        assert_eq!(
            after_evict.baseline("fp-image"),
            Some(("vulkan", Some(&vk_profile)))
        );
    }

    #[test]
    fn disable_followed_by_reenable_in_one_drain_still_cancels_and_schedules() {
        let mut outcome = DrainOutcome::default();
        classify_watch_event(
            WatchKind::Config,
            libc::IN_CREATE,
            "local-ai-disabled",
            "openvino",
            &mut outcome,
        );
        classify_watch_event(
            WatchKind::Config,
            libc::IN_DELETE,
            "local-ai-disabled",
            "openvino",
            &mut outcome,
        );
        assert!(outcome.saw_disable);
        assert!(outcome.wake_monitor);

        // Unrelated config files are ignored.
        let mut noise = DrainOutcome::default();
        classify_watch_event(
            WatchKind::Config,
            libc::IN_CREATE,
            "other.json",
            "openvino",
            &mut noise,
        );
        assert!(!noise.saw_disable);
        assert!(!noise.wake_monitor);
    }

    #[test]
    fn an_installed_runtime_wakes_the_device_probe() {
        let mut created = DrainOutcome::default();
        classify_watch_event(
            WatchKind::RuntimeParent,
            libc::IN_CREATE | libc::IN_ISDIR,
            "openvino",
            "openvino",
            &mut created,
        );
        assert!(created.rearm_runtime && created.wake_monitor);

        let mut other = DrainOutcome::default();
        classify_watch_event(
            WatchKind::RuntimeParent,
            libc::IN_CREATE,
            "models",
            "openvino",
            &mut other,
        );
        assert!(!other.rearm_runtime && !other.wake_monitor);

        let mut written = DrainOutcome::default();
        classify_watch_event(
            WatchKind::Runtime,
            libc::IN_CLOSE_WRITE,
            "enzimos-openvino-worker",
            "openvino",
            &mut written,
        );
        assert!(written.wake_monitor && !written.rearm_runtime);
    }

    #[test]
    fn a_removed_runtime_wakes_the_monitor_and_retires_its_watch() {
        let classify = |kind, mask, name| {
            let mut outcome = DrainOutcome::default();
            classify_watch_event(kind, mask, name, "openvino", &mut outcome);
            (outcome.wake_monitor, outcome.rearm_runtime)
        };
        assert_eq!(
            classify(WatchKind::Runtime, libc::IN_DELETE, "enzimos-openvino"),
            (true, false)
        );
        assert_eq!(
            classify(WatchKind::Runtime, libc::IN_MOVED_FROM, "enzimos-openvino"),
            (true, false)
        );
        for gone in [libc::IN_DELETE_SELF, libc::IN_MOVE_SELF, libc::IN_IGNORED] {
            assert_eq!(classify(WatchKind::Runtime, gone, ""), (true, true));
        }
        for left in [libc::IN_DELETE, libc::IN_MOVED_FROM] {
            assert_eq!(
                classify(WatchKind::RuntimeParent, left | libc::IN_ISDIR, "openvino"),
                (true, true)
            );
            assert_eq!(
                classify(WatchKind::RuntimeParent, left, "models"),
                (false, false)
            );
        }
    }

    #[test]
    fn a_runtime_whose_folders_do_not_exist_yet_is_watched_from_above() {
        let dir = tempfile::tempdir().unwrap();
        let runtime = dir.path().join("lib/enzimos/openvino");
        assert_eq!(
            nearest_existing_ancestor(&runtime),
            Some((dir.path().to_path_buf(), "lib".to_owned()))
        );
        std::fs::create_dir_all(dir.path().join("lib/enzimos")).unwrap();
        assert_eq!(
            nearest_existing_ancestor(&runtime),
            Some((dir.path().join("lib/enzimos"), "openvino".to_owned()))
        );
        // The next folder down arriving moves the watch closer.
        let mut outcome = DrainOutcome::default();
        classify_watch_event(
            WatchKind::RuntimeParent,
            libc::IN_CREATE | libc::IN_ISDIR,
            "lib",
            "lib",
            &mut outcome,
        );
        assert!(outcome.rearm_runtime && outcome.wake_monitor);
        // So does the watched folder itself going away.
        let mut gone = DrainOutcome::default();
        classify_watch_event(
            WatchKind::RuntimeParent,
            libc::IN_DELETE_SELF,
            "",
            "openvino",
            &mut gone,
        );
        assert!(gone.rearm_runtime);
    }

    #[tokio::test]
    async fn preempt_notify_waiters_after_exit_never_leaks_permit_to_next_run() {
        let dir = tempfile::tempdir().unwrap();
        let progress = Calibration::default();
        let active = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let preempt = Arc::new(tokio::sync::Notify::new());
        let receipts = Mutex::new(Receipts::open(Some(dir.path())));

        // Run 1 finishes naturally (e.g. returning None on disable).
        let first = run_staged_batch(
            &progress,
            &active,
            std::pin::pin!(preempt.notified()),
            &receipts,
            4,
            || true,
            async { None },
        )
        .await;
        assert_eq!(first, CalibrationOutcome::Failed);
        // A late notify_waiters() after Run 1 exited must NOT leave a stored permit.
        preempt.notify_waiters();

        // Run 2 must still execute and commit instead of being cancelled at step 0.
        let second = run_staged_batch(
            &progress,
            &active,
            std::pin::pin!(preempt.notified()),
            &receipts,
            4,
            || true,
            async {
                Some(vec![Receipt {
                    fingerprint: "fp-after-late-preempt".into(),
                    devices: vec!["GPU".into()],
                    baseline_winner: Some("vulkan".into()),
                    baseline_profile: None,
                    unsupported: false,
                }])
            },
        )
        .await;
        assert_eq!(second, CalibrationOutcome::Succeeded);
        assert_eq!(
            receipts.lock().unwrap().get("fp-after-late-preempt"),
            Some(&["GPU".to_owned()][..])
        );
    }

    #[tokio::test]
    async fn calibration_reports_each_run_outcome() {
        let dir = tempfile::tempdir().unwrap();
        let calibration = Calibration::default();
        let active = std::sync::atomic::AtomicBool::new(false);
        let preempt = tokio::sync::Notify::new();
        let receipts = Mutex::new(Receipts::open(Some(dir.path())));

        let saved = run_staged_batch(
            &calibration,
            &active,
            std::pin::pin!(preempt.notified()),
            &receipts,
            2,
            || true,
            async {
                let (progress, _) = calibration.snapshot();
                assert_eq!(
                    serde_json::to_value(progress).unwrap(),
                    json!({"run": 1, "step": 0, "total": 2})
                );
                Some(Vec::new())
            },
        )
        .await;
        assert_eq!(saved, CalibrationOutcome::Succeeded);
        let failed = run_staged_batch(
            &calibration,
            &active,
            std::pin::pin!(preempt.notified()),
            &receipts,
            2,
            || true,
            async { None },
        )
        .await;
        assert_eq!(failed, CalibrationOutcome::Failed);
        let preempted = run_staged_batch(
            &calibration,
            &active,
            std::pin::pin!(preempt.notified()),
            &receipts,
            2,
            || true,
            async {
                preempt.notify_waiters();
                std::future::pending().await
            },
        )
        .await;
        assert_eq!(preempted, CalibrationOutcome::Cancelled);
        let disabled = run_staged_batch(
            &calibration,
            &active,
            std::pin::pin!(preempt.notified()),
            &receipts,
            2,
            || false,
            async { Some(Vec::new()) },
        )
        .await;
        assert_eq!(disabled, CalibrationOutcome::Cancelled);

        let (progress, last) = calibration.snapshot();
        assert!(progress.is_none());
        assert_eq!(
            serde_json::to_value(last).unwrap(),
            json!({"run": 4, "outcome": "cancelled"})
        );
    }

    fn idle_supervisor(dir: &Path) -> Arc<Supervisor> {
        let model_file = dir.join("m.gguf");
        std::fs::write(&model_file, b"gguf").unwrap();
        let server_file = dir.join("llama-cpu");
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
                    "sha256": policy::file_sha256(&model_file).unwrap(),
                }
            },
            "runtimes": {"cpu": {"server": server_file.to_string_lossy()}},
            "calibration": [],
        });
        Supervisor::new(config, dir, None).unwrap()
    }

    #[tokio::test]
    async fn a_request_admitted_during_the_device_probe_defers_calibration() {
        let dir = tempfile::tempdir().unwrap();
        let sup = idle_supervisor(dir.path());
        let _qualification = sup.admit_background().unwrap();
        let preempt = sup.openvino_preempt.notified();
        tokio::pin!(preempt);
        preempt.as_mut().enable();
        let delayed_probe = tokio::time::sleep(Duration::from_millis(50));
        let request = async {
            tokio::time::sleep(Duration::from_millis(10)).await;
            sup.admit().unwrap()
        };
        let ((), request) = tokio::join!(delayed_probe, request);
        assert!(sup.yield_to_foreground(preempt.as_mut()));
        assert!(
            sup.calibration_pending
                .load(std::sync::atomic::Ordering::Relaxed)
        );

        drop(request);
        assert!(!sup.yield_to_foreground(preempt.as_mut()));
        let outcome = run_staged_batch(
            &sup.calibration,
            &sup.calibration_active,
            preempt,
            &sup.openvino_receipts,
            3,
            || true,
            async {
                let _late = sup.admit().unwrap();
                std::future::pending().await
            },
        )
        .await;
        assert_eq!(outcome, CalibrationOutcome::Cancelled);
        assert_eq!(
            sup.calibration.snapshot().1.map(|last| last.outcome),
            Some(CalibrationOutcome::Cancelled)
        );
    }

    #[tokio::test]
    async fn a_refused_request_never_preempts_calibration() {
        let dir = tempfile::tempdir().unwrap();
        let sup = idle_supervisor(dir.path());
        let _calibration = sup.admit_background().unwrap();
        let _foreground = sup.admit().unwrap();
        let preempt = sup.openvino_preempt.notified();
        tokio::pin!(preempt);
        preempt.as_mut().enable();
        assert!(sup.admit().is_err());
        assert!(
            tokio::time::timeout(Duration::from_millis(50), preempt)
                .await
                .is_err()
        );
    }
}

async fn run_staged_batch<E, Fut>(
    calibration: &Calibration,
    calibration_active: &std::sync::atomic::AtomicBool,
    mut preempt: std::pin::Pin<&mut tokio::sync::futures::Notified<'_>>,
    receipts: &Mutex<Receipts>,
    total: u64,
    is_enabled: E,
    run_phases: Fut,
) -> CalibrationOutcome
where
    E: Fn() -> bool,
    Fut: std::future::Future<Output = Option<Vec<Receipt>>>,
{
    // Enable the waiter before advertising calibration_active so a
    // concurrent notify_waiters() can neither be missed nor leak a permit.
    preempt.as_mut().enable();
    calibration_active.store(true, std::sync::atomic::Ordering::Release);
    let mut guard = CalibrationGuard {
        calibration,
        run: calibration.begin(total),
        outcome: CalibrationOutcome::Cancelled,
    };
    let staged = tokio::select! {
        biased;
        () = preempt => None,
        result = run_phases => Some(result),
    };
    calibration_active.store(false, std::sync::atomic::Ordering::Release);
    guard.outcome = match staged {
        None => CalibrationOutcome::Cancelled,
        Some(_) if !is_enabled() => CalibrationOutcome::Cancelled,
        Some(None) => CalibrationOutcome::Failed,
        Some(Some(batch)) => {
            receipts.lock().unwrap().save_batch(batch);
            CalibrationOutcome::Succeeded
        }
    };
    guard.outcome
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum WatchKind {
    Config,
    /// The folder that receives the OpenVINO runtime folder when it is installed.
    RuntimeParent,
    /// The OpenVINO runtime folder, whose files change when it is installed or updated.
    Runtime,
}

#[derive(Default)]
struct DrainOutcome {
    saw_disable: bool,
    wake_monitor: bool,
    // The runtime folder appeared, vanished or moved, so its watch must follow the current folder.
    rearm_runtime: bool,
}

/// The closest existing folder above `path` and the name below it on the way
/// to `path`. Watching it notices `path` arriving even when its parent folders
/// are created later.
fn nearest_existing_ancestor(path: &Path) -> Option<(PathBuf, String)> {
    path.ancestors()
        .skip(1)
        .find(|ancestor| ancestor.is_dir())
        .and_then(|ancestor| {
            let next = path.strip_prefix(ancestor).ok()?.components().next()?;
            Some((
                ancestor.to_path_buf(),
                next.as_os_str().to_string_lossy().into_owned(),
            ))
        })
}

/// Sorts one inotify event; `runtime` is the name, inside the watched
/// ancestor, of the next folder on the way to the runtime.
fn classify_watch_event(
    kind: WatchKind,
    mask: u32,
    name: &str,
    runtime: &str,
    out: &mut DrainOutcome,
) {
    const ARRIVED: u32 = libc::IN_CREATE | libc::IN_MOVED_TO;
    const LEFT: u32 = libc::IN_DELETE | libc::IN_MOVED_FROM;
    const RUNTIME_GONE: u32 = libc::IN_DELETE_SELF | libc::IN_MOVE_SELF | libc::IN_IGNORED;
    match kind {
        // A device probe needs the runtime, which can be installed after the
        // service starts or removed while a calibration request is pending.
        WatchKind::RuntimeParent => {
            if (name == runtime && mask & (ARRIVED | LEFT) != 0) || mask & RUNTIME_GONE != 0 {
                out.rearm_runtime = true;
                out.wake_monitor = true;
            }
        }
        WatchKind::Runtime => {
            if mask & RUNTIME_GONE != 0 {
                out.rearm_runtime = true;
                out.wake_monitor = true;
            }
            if mask & (ARRIVED | LEFT | libc::IN_CLOSE_WRITE | libc::IN_ATTRIB) != 0 {
                out.wake_monitor = true;
            }
        }
        WatchKind::Config => {
            if name == "local-ai-disabled" {
                if mask & (libc::IN_CREATE | libc::IN_MOVED_TO) != 0 {
                    out.saw_disable = true;
                }
                if mask & (libc::IN_DELETE | libc::IN_MOVED_FROM) != 0 {
                    out.wake_monitor = true;
                }
            }
        }
    }
}

#[allow(
    unsafe_code,
    reason = "Linux syscall ABI (inotify_init1, inotify_add_watch, inotify_rm_watch, read)."
)]
async fn watch_acceleration_changes(
    notify: Arc<tokio::sync::Notify>,
    preempt: Arc<tokio::sync::Notify>,
    calibration_active: Arc<std::sync::atomic::AtomicBool>,
    worker_dir: PathBuf,
    ready: tokio::sync::oneshot::Sender<()>,
) {
    use std::collections::HashMap;
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

    let Some(config_dir) = local_ai_disabled_path().and_then(|p| p.parent().map(Path::to_path_buf))
    else {
        return;
    };
    let fd = unsafe { libc::inotify_init1(libc::IN_NONBLOCK | libc::IN_CLOEXEC) };
    if fd < 0 {
        return;
    }
    let Ok(async_fd) = tokio::io::unix::AsyncFd::new(unsafe { OwnedFd::from_raw_fd(fd) }) else {
        return;
    };
    let register = |raw_fd: i32, watches: &mut HashMap<i32, WatchKind>| {
        if let Ok(cpath) = std::ffi::CString::new(config_dir.as_os_str().as_encoded_bytes()) {
            let wd = unsafe {
                libc::inotify_add_watch(
                    raw_fd,
                    cpath.as_ptr(),
                    libc::IN_CREATE | libc::IN_DELETE | libc::IN_MOVED_TO | libc::IN_MOVED_FROM,
                )
            };
            if wd >= 0 {
                watches.insert(wd, WatchKind::Config);
            }
        }
    };
    let watch = |raw_fd: i32,
                 path: &Path,
                 mask: u32,
                 kind: WatchKind,
                 watches: &mut HashMap<i32, WatchKind>| {
        if let Ok(cpath) = std::ffi::CString::new(path.as_os_str().as_encoded_bytes()) {
            let wd = unsafe { libc::inotify_add_watch(raw_fd, cpath.as_ptr(), mask) };
            if wd >= 0 {
                watches.insert(wd, kind);
            }
        }
    };
    let runtime_mask = libc::IN_CREATE
        | libc::IN_MOVED_TO
        | libc::IN_DELETE
        | libc::IN_MOVED_FROM
        | libc::IN_CLOSE_WRITE
        | libc::IN_ATTRIB
        | libc::IN_DELETE_SELF
        | libc::IN_MOVE_SELF;
    let ancestor_mask = libc::IN_CREATE
        | libc::IN_MOVED_TO
        | libc::IN_DELETE
        | libc::IN_MOVED_FROM
        | libc::IN_DELETE_SELF
        | libc::IN_MOVE_SELF;
    // Watches the runtime folder, or the closest folder above it that exists,
    // and returns the name of the next folder on the way down.
    let arm = |raw_fd: i32, watches: &mut HashMap<i32, WatchKind>| -> String {
        let mut next = String::new();
        if let Some((ancestor, name)) = nearest_existing_ancestor(&worker_dir) {
            watch(
                raw_fd,
                &ancestor,
                ancestor_mask,
                WatchKind::RuntimeParent,
                watches,
            );
            next = name;
        }
        watch(
            raw_fd,
            &worker_dir,
            runtime_mask,
            WatchKind::Runtime,
            watches,
        );
        next
    };
    let mut watches = HashMap::new();
    register(async_fd.get_ref().as_raw_fd(), &mut watches);
    let mut runtime_name = arm(async_fd.get_ref().as_raw_fd(), &mut watches);
    let _ = ready.send(());
    let mut buf = [0u8; 4096];
    let header_size = std::mem::size_of::<libc::inotify_event>();
    loop {
        let Ok(mut guard) = async_fd.readable().await else {
            return;
        };
        let mut outcome = DrainOutcome::default();
        loop {
            let n = unsafe {
                libc::read(
                    async_fd.get_ref().as_raw_fd(),
                    buf.as_mut_ptr().cast(),
                    buf.len(),
                )
            };
            if n <= 0 {
                break;
            }
            let total = n as usize;
            let mut offset = 0usize;
            while offset + header_size <= total {
                let ev = unsafe {
                    std::ptr::read_unaligned(buf.as_ptr().add(offset).cast::<libc::inotify_event>())
                };
                let name_len = ev.len as usize;
                let name = if name_len > 0 && offset + header_size + name_len <= total {
                    let raw = &buf[offset + header_size..offset + header_size + name_len];
                    let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
                    std::str::from_utf8(&raw[..end]).unwrap_or("")
                } else {
                    ""
                };
                if let Some(kind) = watches.get(&ev.wd).copied() {
                    classify_watch_event(kind, ev.mask, name, &runtime_name, &mut outcome);
                }
                offset += header_size + name_len;
            }
        }
        guard.clear_ready();
        if outcome.rearm_runtime {
            let raw_fd = async_fd.get_ref().as_raw_fd();
            watches.retain(|&wd, kind| {
                if *kind == WatchKind::Config {
                    return true;
                }
                // SAFETY: `wd` was returned by inotify_add_watch on `raw_fd`.
                unsafe { libc::inotify_rm_watch(raw_fd, wd) };
                false
            });
            runtime_name = arm(raw_fd, &mut watches);
        }
        if outcome.saw_disable && calibration_active.load(std::sync::atomic::Ordering::Acquire) {
            preempt.notify_waiters();
        }
        if outcome.wake_monitor && local_ai_enabled() {
            notify.notify_one();
        }
    }
}

fn speech_runtimes_from(
    has_vulkan: bool,
    has_openvino_bundle: bool,
    devices: Option<&Devices>,
    qualified_units: &[String],
) -> Vec<(&'static str, bool)> {
    let mut runtimes = vec![("cpu", true)];
    if has_vulkan {
        runtimes.push(("vulkan", true));
    }
    if has_openvino_bundle && let Some(devices) = devices {
        if devices.supports("GPU") {
            runtimes.push(("openvino-gpu", qualified_units.iter().any(|u| u == "GPU")));
        }
        if devices.supports("NPU") {
            runtimes.push(("openvino-npu", qualified_units.iter().any(|u| u == "NPU")));
        }
    }
    runtimes
}

fn select_openvino_speech_units(
    effective: &str,
    qualified_receipt: Option<&[String]>,
) -> Option<Vec<String>> {
    match effective {
        "cpu" | "vulkan" => None,
        "openvino-npu" | "npu" => Some(vec!["NPU".to_owned()]),
        "openvino-gpu" | "gpu" => Some(vec!["GPU".to_owned()]),
        "openvino-cpu" => Some(vec!["CPU".to_owned()]),
        "auto" => {
            let units = qualified_receipt?;
            if units.is_empty() {
                None
            } else {
                Some(units.to_vec())
            }
        }
        _ => None,
    }
}

#[cfg(test)]
mod speech_gating_tests {
    use super::{Devices, select_openvino_speech_units, speech_runtimes_from};
    use std::collections::BTreeMap;

    fn mock_devices(list: &[&str]) -> Devices {
        Devices {
            runtime: "2026.5".into(),
            devices: list.iter().map(|s| (*s).to_owned()).collect(),
            unavailable: BTreeMap::new(),
        }
    }

    #[test]
    fn speech_runtimes_gate_openvino_on_bundle_and_vulkan_on_whisper() {
        let devices = mock_devices(&["CPU", "GPU", "NPU"]);
        let qualified = vec!["NPU".to_owned()];

        assert_eq!(
            speech_runtimes_from(true, true, Some(&devices), &qualified),
            vec![
                ("cpu", true),
                ("vulkan", true),
                ("openvino-gpu", false),
                ("openvino-npu", true),
            ]
        );
        // Without the OpenVINO speech bundle (or for non-whisper-base models), OpenVINO is hidden.
        assert_eq!(
            speech_runtimes_from(true, false, Some(&devices), &qualified),
            vec![("cpu", true), ("vulkan", true)]
        );
        // Non-whisper speech models get CPU only.
        assert_eq!(
            speech_runtimes_from(false, false, Some(&devices), &qualified),
            vec![("cpu", true)]
        );
    }

    #[test]
    fn auto_openvino_speech_respects_missing_and_rejected_receipts() {
        // No receipt yet: do not cold-compile mid-dictation.
        assert_eq!(select_openvino_speech_units("auto", None), None);
        // Rejected receipt (empty devices): stay on CPU.
        assert_eq!(select_openvino_speech_units("auto", Some(&[])), None);
        // Qualified receipt: use qualified order.
        let qualified = vec!["NPU".to_owned(), "GPU".to_owned()];
        assert_eq!(
            select_openvino_speech_units("auto", Some(&qualified)),
            Some(qualified)
        );
        // Explicit overrides still select their requested unit.
        assert_eq!(
            select_openvino_speech_units("openvino-npu", None),
            Some(vec!["NPU".to_owned()])
        );
        assert_eq!(
            select_openvino_speech_units("openvino-gpu", Some(&[])),
            Some(vec!["GPU".to_owned()])
        );
        assert_eq!(
            select_openvino_speech_units("cpu", Some(&["NPU".into()])),
            None
        );
    }
}
