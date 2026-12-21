// SPDX-License-Identifier: MIT
//! The single admission authority for the worker-hosted AI capabilities.
//!
//! A *lane* is one worker process for one model. Jobs from the broker are
//! admitted against measured headroom ([`admission`]), run one at a time per
//! lane, and the lane unloads after the idle grace (or a keep-warm hint)
//! expires, or as soon as memory pressure rises. The Assistant's chat engine
//! and Voice Typing keep their own request paths; they are accounted here
//! through [`ExternalUsage`] and the dictation reservation.
pub mod admission;
mod app_chat;
pub(crate) mod benchmark;
pub mod cgroup;
mod control;
pub mod memory_policy;
pub mod model_jobs;
pub mod profiles;
pub mod services;
pub mod transcription;
pub mod worker;
pub(crate) mod writing_tools;

use admission::{Candidate, Decision, Snapshot};
use enzimos_ai_ipc::{Caller, Capability, ErrorName, Failure, Frame, Job, Message, Phase};
use profiles::Model;
use std::{
    collections::{BTreeMap, HashMap},
    os::fd::OwnedFd,
    path::PathBuf,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};
use tokio::sync::{Notify, broadcast, mpsc, watch};
use worker::Worker;

/// Longest job the service accepts, whatever the broker asked.
const MAX_JOB: Duration = Duration::from_secs(600);
/// Keep-warm hints are clamped to this.
pub const MAX_KEEP_WARM_SECONDS: u32 = 300;
/// How long a cancelled worker may take to stop before it is killed.
const CANCEL_GRACE: Duration = Duration::from_secs(2);
/// Measured peaks get this margin before they are used for admission.
const MEASURED_MARGIN_PERCENT: u64 = 10;

/// A worker's `memory.max`: half again its expected peak, and never below
/// the peak its verified manifest declares. A peak measured on small inputs
/// must not cap a later, larger one below what the model is known to need.
/// The AI memory cap bounds it.
fn worker_limit_mib(expected: u64, model: &Model, cap: u64) -> u64 {
    (expected * 3 / 2)
        .max(model.fallback_peak_mib())
        .max(256)
        .min(cap)
}

/// Paths and switches; [`Config::installed`] for the real service.
#[derive(Debug, Clone)]
pub struct Config {
    /// Where `ai-memory.json`, `ai-services.json` and `ai-measured.json` live.
    pub state_dir: Option<PathBuf>,
    /// Model tables, later entries overriding earlier ones.
    pub model_sources: Vec<(PathBuf, String)>,
    /// Worker hosts are `<worker_dir>/enzimos-ai-<host>`.
    pub worker_dir: PathBuf,
    /// Extra worker environment (tests).
    pub worker_env: Vec<(String, String)>,
    /// cgroup, PSI and meminfo files.
    pub paths: cgroup::Paths,
    /// Move into a `supervisor` leaf and give workers their own leaves.
    pub delegate: bool,
    /// Apply the cap to the AI slice through systemd.
    pub apply_cap: bool,
    /// The Voice Typing unit (a sibling of ours in the AI slice).
    pub dictation_unit: String,
    /// Its standing reservation while active (its `MemoryMax`).
    pub dictation_reserve_mib: u64,
    /// CPUs workers may use.
    pub cpus: Vec<u32>,
    /// `/sys`, for GPU detection.
    pub sysfs: PathBuf,
    /// No eviction of a freshly loaded lane for another lane within this.
    pub load_cooldown: Duration,
    /// The model tool (`enzimos-inference-models`) for catalog v2 installs
    /// and removals; it needs the network and a writable home, which this
    /// service lacks, so the installed service runs it in a transient unit.
    pub model_tool: PathBuf,
    /// Run [`Config::model_tool`] through `systemd-run --user`.
    pub model_tool_transient: bool,
}

impl Config {
    /// The installed layout. `ENZIMOS_AI_WORKER_DIR` overrides the worker
    /// directory for development builds. cgroup delegation and the cap are
    /// only touched when we run as `enzimos-inference.service`, so a manual
    /// run from a terminal never moves itself or limits the terminal's unit.
    pub fn installed(state_dir: Option<PathBuf>) -> Self {
        let paths = cgroup::Paths::default();
        let ours = paths.own().is_some_and(|p| {
            p.trim_end_matches("/supervisor")
                .ends_with("/enzimos-inference.service")
        });
        let mut model_sources = vec![(
            PathBuf::from("/usr/share/enzimos-ai/ai-models.json"),
            "system".to_owned(),
        )];
        if let Ok(store) = crate::models::catalog_v2::Store::for_user() {
            model_sources.push((store.registry_path().to_owned(), "catalog".to_owned()));
        }
        if let Some(dir) = &state_dir {
            model_sources.push((dir.join("ai-models.json"), "user".to_owned()));
        }
        Self {
            state_dir,
            model_sources,
            worker_dir: std::env::var_os("ENZIMOS_AI_WORKER_DIR")
                .map_or_else(|| PathBuf::from("/usr/lib/enzimos-ai"), PathBuf::from),
            // Development builds (worker directory overridden) may point
            // workers at an unpackaged ONNX Runtime; installed workers start
            // with an empty environment.
            worker_env: std::env::var_os("ENZIMOS_AI_WORKER_DIR")
                .and(std::env::var("ORT_DYLIB_PATH").ok())
                .map(|p| vec![("ORT_DYLIB_PATH".to_owned(), p)])
                .unwrap_or_default(),
            paths,
            delegate: ours,
            apply_cap: ours,
            dictation_unit: "enzimos-streaming-speech.service".into(),
            dictation_reserve_mib: 512,
            cpus: crate::policy::cpu_budget(Some(2)),
            sysfs: "/sys".into(),
            load_cooldown: admission::LOAD_COOLDOWN,
            model_tool: std::env::var_os("ENZIMOS_AI_MODEL_TOOL").map_or_else(
                || PathBuf::from("/usr/bin/enzimos-inference-models"),
                PathBuf::from,
            ),
            model_tool_transient: std::env::var_os("ENZIMOS_AI_MODEL_TOOL").is_none(),
        }
    }
}

/// Memory the Assistant's chat engine may still grow into.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ExternalUsage {
    /// Expected further growth (loading or answering), in MiB.
    pub reserved_mib: u64,
}

/// Reports the chat engine's usage; set by the service binary.
pub type UsageHook = Arc<dyn Fn() -> ExternalUsage + Send + Sync>;
/// `ListServices` entries for `chat` and `dictation`; set by the service binary.
pub type ServicesHook = Arc<dyn Fn() -> Vec<serde_json::Value> + Send + Sync>;
/// Supervisor-managed operations for the existing Chat and Voice Typing engine.
pub type Legacy = std::sync::Weak<crate::supervisor::Supervisor>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LaneState {
    Loading,
    Idle,
    Busy,
}

struct Lane {
    model: Model,
    state: LaneState,
    /// Present while idle; a running job holds it otherwise.
    worker: Option<Worker>,
    pid: Option<u32>,
    leaf: Option<cgroup::Leaf>,
    expected_peak_mib: u64,
    last_used: Instant,
    loaded_at: Instant,
    keep_warm_until: Option<Instant>,
}

impl Lane {
    fn resident_mib(&self) -> u64 {
        self.leaf
            .as_ref()
            .and_then(cgroup::Leaf::current_mib)
            .or_else(|| {
                self.pid
                    .map(|p| (crate::supervisor::rss_mib(p) as u64).max(1))
            })
            .unwrap_or(0)
    }
}

struct Inner {
    models: BTreeMap<String, Model>,
    /// Identity of each model table file when `models` was read.
    model_stamps: Vec<Option<SourceStamp>>,
    services: services::Store,
    policy: memory_policy::Store,
    lanes: BTreeMap<String, Lane>,
    keep_warm: HashMap<(Caller, Capability), Instant>,
    measured: BTreeMap<String, u64>,
    failed_onnx_devices: HashMap<String, String>,
    running: usize,
}

/// A model table file's identity: device, inode, size and change times. A
/// replaced or rewritten file differs in at least one of them.
type SourceStamp = (u64, u64, u64, i64, i64, i64, i64);

fn source_stamps(sources: &[(PathBuf, String)]) -> Vec<Option<SourceStamp>> {
    use std::os::unix::fs::MetadataExt as _;
    sources
        .iter()
        .map(|(path, _)| {
            let m = std::fs::metadata(path).ok()?;
            Some((
                m.dev(),
                m.ino(),
                m.size(),
                m.mtime(),
                m.mtime_nsec(),
                m.ctime(),
                m.ctime_nsec(),
            ))
        })
        .collect()
}

/// The scheduler.
pub struct Scheduler {
    cfg: Config,
    inner: Mutex<Inner>,
    /// Lane state changed: a queued job may proceed.
    changed: Notify,
    /// A lane was created, so [`Self::monitor`] has something to sweep.
    lane_added: Notify,
    delegated: Option<cgroup::Delegated>,
    chat: Mutex<Option<UsageHook>>,
    external_services: Mutex<Option<ServicesHook>>,
    legacy: Mutex<Option<Legacy>>,
    transcriber: Mutex<Option<transcription::Transcriber>>,
    writing_tools: Mutex<std::sync::Weak<crate::supervisor::Supervisor>>,
    app_text_active: std::sync::atomic::AtomicBool,
    events: broadcast::Sender<Vec<String>>,
}

/// Whether a translation model translates `source` into `target`; the
/// primary subtag decides (`en-GB` is served by an `en` model).
pub(crate) fn pair_matches(model: &Model, source: &str, target: &str) -> bool {
    let primary = |tag: &str| {
        tag.split(['-', '_'])
            .next()
            .unwrap_or("")
            .to_ascii_lowercase()
    };
    matches!(model.languages.as_slice(), [from, to]
        if primary(from) == primary(source) && primary(to) == primary(target))
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn progress(out: &mpsc::UnboundedSender<Frame>, id: u64, phase: Phase) {
    let _ = out.send(Frame::new(Message::Progress {
        id,
        phase,
        fraction: -1.0,
    }));
}

/// Resolves once the job's cancel switch is set (or its sender is gone).
async fn until_cancelled(cancel: &mut watch::Receiver<bool>) {
    let _ = cancel.wait_for(|c| *c).await;
}

/// What one admission step decided, acted on after the lock is released.
enum Step {
    Run(Option<Worker>),
    Evict(Option<Worker>),
    Wait,
    // Short of memory that a running job or a cooling idle lane gives back;
    // the failure is returned if the deadline passes first.
    WaitForMemory(Failure),
    Refuse(Failure),
}

fn log_refusal(model: &str, failure: &Failure) {
    if matches!(
        failure.message.as_str(),
        "memory-headroom" | "memory-pressure" | "host-memory"
    ) {
        eprintln!("inference-memory: refused");
    }
    eprintln!("inference: {model} refused: {}", failure.message);
}

impl Scheduler {
    /// Builds the scheduler; with `cfg.delegate`, moves this process into
    /// its `supervisor` leaf first.
    pub fn new(cfg: Config) -> Arc<Self> {
        let delegated = if cfg.delegate {
            cgroup::Delegated::setup(&cfg.paths)
        } else {
            None
        };
        let state = |name: &str| cfg.state_dir.as_ref().map(|d| d.join(name));
        let measured = state("ai-measured.json")
            .and_then(|p| memory_policy::read_private(&p).ok().flatten())
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_default();
        let model_stamps = source_stamps(&cfg.model_sources);
        let inner = Inner {
            models: profiles::load(&cfg.model_sources),
            model_stamps,
            services: services::Store::open(state("ai-services.json")),
            policy: memory_policy::Store::open(state("ai-memory.json")),
            lanes: BTreeMap::new(),
            keep_warm: HashMap::new(),
            failed_onnx_devices: HashMap::new(),
            measured,
            running: 0,
        };
        Arc::new(Self {
            cfg,
            inner: Mutex::new(inner),
            changed: Notify::new(),
            lane_added: Notify::new(),
            delegated,
            chat: Mutex::new(None),
            external_services: Mutex::new(None),
            legacy: Mutex::new(None),
            transcriber: Mutex::new(None),
            writing_tools: Mutex::default(),
            app_text_active: Default::default(),
            events: broadcast::channel(16).0,
        })
    }

    /// Installs the chat engine accounting hook.
    pub fn set_chat_usage(&self, hook: UsageHook) {
        *lock(&self.chat) = Some(hook);
    }

    /// Installs the `chat` / `dictation` service list hook.
    pub fn set_external_services(&self, hook: ServicesHook) {
        *lock(&self.external_services) = Some(hook);
    }

    /// Includes the existing Chat and Voice Typing engine in Settings control.
    pub fn set_legacy(&self, supervisor: Legacy) {
        *lock(&self.legacy) = Some(supervisor);
    }

    fn legacy(&self) -> Option<Arc<crate::supervisor::Supervisor>> {
        lock(&self.legacy).as_ref()?.upgrade()
    }

    /// Returns the per-service runtime override stored in `ai-services.json`, if any.
    pub(crate) fn service_runtime(&self, service: &str) -> Option<String> {
        lock(&self.inner)
            .services
            .choices
            .runtime
            .get(service)
            .cloned()
    }

    /// The shared idle grace in seconds.
    pub fn idle_grace_seconds(&self) -> u64 {
        lock(&self.inner)
            .policy
            .stored
            .idle_unload_seconds
            .unwrap_or(memory_policy::IDLE_DEFAULT_SECONDS)
            .clamp(
                *memory_policy::IDLE_RANGE.start(),
                *memory_policy::IDLE_RANGE.end(),
            )
    }

    /// Re-reads the model tables after an install or removal.
    pub fn reload_models(&self) {
        // Stamp first: a change during the read is then seen by the next check.
        let stamps = source_stamps(&self.cfg.model_sources);
        let models = profiles::load(&self.cfg.model_sources);
        {
            let mut inner = lock(&self.inner);
            inner.models = models;
            inner.model_stamps = stamps;
        }
        self.emit(&["models", "services", "capabilities"]);
    }

    /// Re-reads the model tables if one changed since they were read: a
    /// system package or the model tool can install a model while we run.
    /// Checked when a request arrives rather than watched, so an idle
    /// service stays asleep.
    pub fn refresh_models(&self) {
        let stamps = source_stamps(&self.cfg.model_sources);
        if lock(&self.inner).model_stamps != stamps {
            self.reload_models();
        }
    }

    /// `Changed` notifications for Settings.
    pub fn subscribe(&self) -> broadcast::Receiver<Vec<String>> {
        self.events.subscribe()
    }

    fn emit(&self, what: &[&str]) {
        let _ = self
            .events
            .send(what.iter().map(|s| (*s).to_owned()).collect());
    }

    /// Our cgroup path, re-read each time (systemd may move us on restart).
    fn own_cgroup(&self) -> Option<String> {
        self.cfg.paths.own()
    }

    /// The service cgroup (without our `supervisor` leaf).
    fn service_cgroup(&self) -> Option<String> {
        match &self.delegated {
            Some(d) => Some(d.base.clone()),
            None => self.own_cgroup().map(|p| {
                p.strip_suffix("/supervisor")
                    .map_or_else(|| p.clone(), str::to_owned)
            }),
        }
    }

    fn dictation_reserve_mib(&self, reserve_inactive: bool) -> u64 {
        let Some(service) = self.service_cgroup() else {
            return if reserve_inactive {
                self.cfg.dictation_reserve_mib
            } else {
                0
            };
        };
        let sibling = format!(
            "{}/{}",
            cgroup::parent(&service).trim_end_matches('/'),
            self.cfg.dictation_unit
        );
        match cgroup::unit_usage(&self.cfg.paths.cgroup_root, &sibling) {
            Some((true, current)) => self.cfg.dictation_reserve_mib.saturating_sub(current),
            _ if reserve_inactive => self.cfg.dictation_reserve_mib,
            _ => 0,
        }
    }

    fn snapshot(&self, inner: &Inner) -> Snapshot {
        self.snapshot_with_dictation(
            inner,
            self.app_text_active
                .load(std::sync::atomic::Ordering::Relaxed),
        )
    }

    fn snapshot_with_dictation(&self, inner: &Inner, reserve_inactive: bool) -> Snapshot {
        let chat = lock(&self.chat).as_ref().map_or(0, |h| h().reserved_mib);
        self.snapshot_with_reservation(inner, reserve_inactive, chat)
    }

    fn snapshot_with_reservation(
        &self,
        inner: &Inner,
        reserve_inactive: bool,
        chat: u64,
    ) -> Snapshot {
        let headroom = self
            .own_cgroup()
            .and_then(|p| cgroup::headroom(&self.cfg.paths.cgroup_root, &p).mib);
        let lanes: u64 = inner
            .lanes
            .values()
            .filter(|l| l.state != LaneState::Idle)
            .map(|l| l.expected_peak_mib.saturating_sub(l.resident_mib()))
            .sum();
        Snapshot {
            cgroup_headroom_mib: headroom,
            host_available_mib: self.cfg.paths.mem_available_mib(),
            psi_some_avg10: self.cfg.paths.psi(),
            reserved_mib: lanes + chat + self.dictation_reserve_mib(reserve_inactive),
        }
    }

    pub(crate) fn chat_qualification_leaf(&self, lane: &str, budget: u64) -> Option<cgroup::Leaf> {
        // The text lock is held and the previous worker has exited. Use the
        // new worker's full budget once and keep other services' reservations.
        let snapshot = self.snapshot_with_reservation(
            &lock(&self.inner),
            self.app_text_active
                .load(std::sync::atomic::Ordering::Relaxed),
            0,
        );
        if snapshot.psi_some_avg10.is_none()
            || snapshot.host_available_mib.is_none()
            || snapshot.cgroup_headroom_mib.is_none()
            || snapshot.under_pressure()
            || snapshot.available_mib() < budget
        {
            return None;
        }
        let leaf = self.delegated.as_ref()?.worker_leaf(lane, budget).ok()?;
        let swap = std::fs::read_to_string(leaf.dir.join("memory.swap.max")).ok()?;
        (swap.trim() == "0").then_some(leaf)
    }

    pub(crate) fn chat_qualification_under_pressure(&self) -> bool {
        !self
            .cfg
            .paths
            .psi()
            .is_some_and(|psi| psi <= admission::PSI_ADMIT_MAX)
            || !self
                .cfg
                .paths
                .mem_available_mib()
                .is_some_and(|mib| mib >= admission::HOST_RESERVE_MIB)
    }

    fn expected_peak(inner: &Inner, model: &Model) -> u64 {
        inner.measured.get(&model.id).map_or_else(
            || model.fallback_peak_mib(),
            |m| m + m * MEASURED_MARGIN_PERCENT / 100,
        )
    }

    fn keep_warm_until(inner: &Inner, lane: &Lane, now: Instant) -> Option<Instant> {
        let hinted = inner
            .keep_warm
            .iter()
            .filter(|((_, c), until)| *c == lane.model.capability && **until > now)
            .map(|(_, until)| *until)
            .max();
        lane.keep_warm_until.filter(|t| *t > now).max(hinted)
    }

    fn candidates(inner: &Inner, except: &str, now: Instant) -> Vec<Candidate> {
        inner
            .lanes
            .iter()
            .filter(|(id, l)| id.as_str() != except && l.state == LaneState::Idle)
            .map(|(id, l)| Candidate {
                lane: id.clone(),
                resident_mib: l.resident_mib(),
                last_used: l.last_used,
                loaded_at: l.loaded_at,
                keep_warm_until: Self::keep_warm_until(inner, l, now),
            })
            .collect()
    }

    /// The model that serves `capability` now.
    fn select(inner: &Inner, capability: Capability) -> Result<Model, Failure> {
        let service = capability.id();
        if inner.services.choices.disabled.contains(service) {
            return Err(Failure::new(ErrorName::Disabled, "service disabled"));
        }
        let chosen = inner
            .services
            .choices
            .selected
            .get(service)
            .and_then(|id| inner.models.get(id))
            .filter(|m| m.capability == capability && m.installed());
        chosen
            .or_else(|| {
                inner
                    .models
                    .values()
                    .find(|m| m.capability == capability && m.installed())
            })
            .cloned()
            .ok_or_else(|| Failure::new(ErrorName::NotInstalled, "no model installed"))
    }

    /// The model that runs `job`: for translation, the installed model for
    /// the requested language pair (catalog `languages` are `[source, target]`).
    fn select_for(inner: &Inner, job: &Job) -> Result<Model, Failure> {
        if job.capability != Capability::Translation {
            return Self::select(inner, job.capability);
        }
        if inner
            .services
            .choices
            .disabled
            .contains(job.capability.id())
        {
            return Err(Failure::new(ErrorName::Disabled, "service disabled"));
        }
        let source = job
            .options
            .get("source")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("en");
        let target = job.target.as_deref().unwrap_or_default();
        let pair = |m: &&Model| pair_matches(m, source, target);
        let selected = inner
            .services
            .choices
            .selected
            .get(job.capability.id())
            .and_then(|id| inner.models.get(id))
            .filter(|m| m.capability == job.capability && m.installed())
            .filter(pair);
        selected
            .or_else(|| {
                inner
                    .models
                    .values()
                    .filter(|m| m.capability == job.capability && m.installed())
                    .find(pair)
            })
            .cloned()
            .ok_or_else(|| {
                Failure::new(
                    ErrorName::NotInstalled,
                    "no model installed for this language pair",
                )
            })
    }

    /// Records an advisory keep-warm hint; `seconds = 0` clears the caller's hint.
    pub fn keep_warm(&self, caller: Caller, capability: &str, seconds: u32) {
        let Some(capability) = Capability::from_id(capability) else {
            return;
        };
        let mut inner = lock(&self.inner);
        let now = Instant::now();
        inner.keep_warm.retain(|_, until| *until > now);
        if seconds == 0 {
            inner.keep_warm.remove(&(caller, capability));
        } else {
            let seconds = seconds.min(MAX_KEEP_WARM_SECONDS);
            inner.keep_warm.insert(
                (caller, capability),
                now + Duration::from_secs(u64::from(seconds)),
            );
        }
    }

    /// Runs one job to its single terminal frame on `out`.
    pub async fn run(
        self: Arc<Self>,
        job: Job,
        fds: Vec<OwnedFd>,
        mut cancel: watch::Receiver<bool>,
        out: mpsc::UnboundedSender<Frame>,
    ) {
        let id = job.id;
        self.refresh_models();
        if let Err(failure) = self.execute(job, fds, &mut cancel, &out, None).await {
            let _ = out.send(Frame::new(Message::Failed { id, failure }));
        }
    }

    async fn execute(
        &self,
        job: Job,
        fds: Vec<OwnedFd>,
        cancel: &mut watch::Receiver<bool>,
        out: &mpsc::UnboundedSender<Frame>,
        benchmark: Option<Model>,
    ) -> Result<(), Failure> {
        if job.capability == Capability::Chat {
            return self.complete_chat(job, fds, cancel, out).await;
        }
        if job.capability == Capability::Text {
            return self.transform(job, fds, cancel, out).await;
        }
        let transcriber = (benchmark.is_none() && job.capability == Capability::Transcription)
            .then(|| lock(&self.transcriber).clone())
            .flatten();
        if let Some(t) = transcriber {
            return self.transcribe(job, fds, cancel, out, t).await;
        }
        let id = job.id;
        let timeout =
            Duration::from_millis(u64::from(job.timeout_ms)).clamp(Duration::from_secs(1), MAX_JOB);
        let deadline = tokio::time::Instant::now() + timeout;
        let measuring = benchmark.is_some();
        let model = match benchmark {
            Some(model) => model,
            None => Self::select_for(&lock(&self.inner), &job)?,
        };
        progress(out, id, Phase::Queued);
        let cancelled = || Failure::new(ErrorName::Cancelled, "cancelled");
        let mut evicting = false;
        let mut waiting_for_memory = false;
        let taken = loop {
            if *cancel.borrow() {
                return Err(cancelled());
            }
            let notified = self.changed.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            let step = self.admit_step(&model, evicting);
            match step {
                Step::Run(worker) => break worker,
                Step::Evict(worker) => {
                    if let Some(w) = worker {
                        w.shutdown().await;
                    }
                    evicting = true;
                }
                Step::Refuse(f) => {
                    log_refusal(&model.id, &f);
                    return Err(f);
                }
                Step::Wait => {
                    tokio::select! {
                        () = &mut notified => {}
                        () = tokio::time::sleep(Duration::from_millis(250)) => {}
                        () = until_cancelled(cancel) => return Err(cancelled()),
                        () = tokio::time::sleep_until(deadline) => {
                            return Err(Failure::busy("lane busy", 1000));
                        }
                    }
                }
                Step::WaitForMemory(f) => {
                    if !waiting_for_memory {
                        waiting_for_memory = true;
                        eprintln!("inference: {} waits for memory: {}", model.id, f.message);
                    }
                    tokio::select! {
                        () = &mut notified => {}
                        () = tokio::time::sleep(Duration::from_millis(250)) => {}
                        () = until_cancelled(cancel) => return Err(cancelled()),
                        () = tokio::time::sleep_until(deadline) => {
                            log_refusal(&model.id, &f);
                            return Err(f);
                        }
                    }
                }
            }
        };
        // From here the lane is ours (Loading or Busy) until `finish`.
        let load_start = Instant::now();
        let was_loaded = taken.is_some();
        let mut worker = match taken {
            Some(w) => w,
            None => {
                progress(out, id, Phase::Loading);
                match self.load(&model, cancel, deadline).await {
                    Ok(w) => w,
                    Err(failure) => {
                        self.finish(&model, None, 0);
                        return Err(failure);
                    }
                }
            }
        };
        let load = if was_loaded {
            Duration::ZERO
        } else {
            load_start.elapsed()
        };
        let started = Instant::now();
        progress(out, id, Phase::Running);
        let keep_warm = job.keep_warm_seconds.min(MAX_KEEP_WARM_SECONDS);
        if worker
            .send(Frame::with_fds(Message::Run(job), fds))
            .await
            .is_err()
        {
            let reason = worker.ended().await;
            self.finish(&model, None, 0);
            return Err(Failure::internal(reason));
        }
        let mut cancelling: Option<tokio::time::Instant> = None;
        let outcome: Result<(), Failure> = loop {
            let grace = cancelling.unwrap_or(deadline);
            tokio::select! {
                frame = worker.frames.recv() => match frame {
                    Some(Ok(Frame { message: Message::Progress { phase, fraction, .. }, .. })) => {
                        if cancelling.is_none() {
                            let _ = out.send(Frame::new(Message::Progress { id, phase, fraction }));
                        }
                    }
                    Some(Ok(Frame { message: Message::Done { result, .. }, fds })) => {
                        if cancelling.is_some() {
                            break Err(cancelled());
                        }
                        if measuring {
                            let elapsed = started.elapsed();
                            let (amount, unit) = benchmark::units(model.capability, &result);
                            let throughput = amount / elapsed.as_secs_f64().max(0.001);
                            let peak = worker.peak_mib();
                            let result = benchmark::result(&model.id, "cpu", load, elapsed, peak, throughput, unit);
                            let _ = out.send(Frame::new(Message::Done { id, result }));
                        } else {
                            let _ = out.send(Frame::with_fds(Message::Done { id, result }, fds));
                        }
                        break Ok(());
                    }
                    Some(Ok(Frame { message: Message::Failed { mut failure, .. }, .. })) => {
                        if cancelling.is_some() {
                            failure = cancelled();
                        }
                        break Err(failure);
                    }
                    Some(Ok(_)) => {
                        // Out-of-protocol frame: the worker is not trustworthy.
                        worker.kill().await;
                        self.finish(&model, None, 0);
                        return Err(Failure::internal(worker::CRASHED));
                    }
                    Some(Err(_)) | None => {
                        let reason = worker.ended().await;
                        if !worker.onnx_devices.is_empty() {
                            lock(&self.inner).failed_onnx_devices.insert(model.id.clone(), worker.onnx_devices.clone());
                        }
                        self.finish(&model, None, 0);
                        return Err(if cancelling.is_some() { cancelled() } else { Failure::internal(reason) });
                    }
                },
                () = until_cancelled(cancel), if cancelling.is_none() => {
                    let _ = worker.send(Frame::new(Message::Cancel { id })).await;
                    cancelling = Some(tokio::time::Instant::now() + CANCEL_GRACE);
                }
                () = tokio::time::sleep_until(grace) => {
                    worker.kill().await;
                    self.finish(&model, None, 0);
                    return Err(if cancelling.is_some() { cancelled() } else { Failure::internal("timeout") });
                }
            }
        };
        self.finish(&model, Some(worker), keep_warm);
        outcome
    }

    fn onnx_devices(&self, model: &Model) -> String {
        if self.delegated.is_none() || !model.openvino_eligible() {
            return String::new();
        }
        let units = self
            .legacy()
            .map_or_else(String::new, |legacy| legacy.openvino_onnx_devices());
        if lock(&self.inner).failed_onnx_devices.get(&model.id) == Some(&units) {
            String::new()
        } else {
            units
        }
    }

    /// One admission step under the lock.
    fn admit_step(&self, model: &Model, evicting: bool) -> Step {
        let onnx_devices = self.onnx_devices(model);
        let mut inner = lock(&self.inner);
        let now = Instant::now();
        let expected = Self::expected_peak(&inner, model);
        let (need, idle) = match inner.lanes.get(&model.id) {
            Some(l) if l.state != LaneState::Idle => return Step::Wait,
            Some(l)
                if l.worker.as_ref().is_some_and(|worker| {
                    worker.leaf.is_some() && worker.onnx_devices != onnx_devices
                }) =>
            {
                return Step::Evict(inner.lanes.remove(&model.id).and_then(|lane| lane.worker));
            }
            Some(l) => (expected.saturating_sub(l.resident_mib()), true),
            None => (expected, false),
        };
        let snapshot = self.snapshot(&inner);
        let candidates = Self::candidates(&inner, &model.id, now);
        match admission::decide(
            &snapshot,
            need,
            &candidates,
            now,
            evicting,
            inner.running,
            self.cfg.load_cooldown,
        ) {
            Decision::Admit => {
                inner.running += 1;
                if idle {
                    let lane = inner.lanes.get_mut(&model.id);
                    let Some(lane) = lane else {
                        return Step::Wait;
                    };
                    lane.state = LaneState::Busy;
                    lane.expected_peak_mib = expected;
                    Step::Run(lane.worker.take())
                } else {
                    inner.lanes.insert(
                        model.id.clone(),
                        Lane {
                            model: model.clone(),
                            state: LaneState::Loading,
                            worker: None,
                            pid: None,
                            leaf: None,
                            expected_peak_mib: expected,
                            last_used: now,
                            loaded_at: now,
                            keep_warm_until: None,
                        },
                    );
                    self.lane_added.notify_one();
                    Step::Run(None)
                }
            }
            Decision::Evict(lane) => {
                let worker = inner.lanes.remove(&lane).and_then(|l| l.worker);
                Step::Evict(worker)
            }
            // Idle lanes that were not evicted are still in their load
            // cooldown; they and running jobs give memory back soon.
            Decision::Busy {
                retry_after_ms,
                reason,
            } if inner.running > 0 || !candidates.is_empty() => {
                Step::WaitForMemory(Failure::busy(reason, retry_after_ms))
            }
            Decision::Busy {
                retry_after_ms,
                reason,
            } => Step::Refuse(Failure::busy(reason, retry_after_ms)),
        }
    }

    /// Spawns and loads the lane's worker.
    async fn load(
        &self,
        model: &Model,
        cancel: &mut watch::Receiver<bool>,
        deadline: tokio::time::Instant,
    ) -> Result<Worker, Failure> {
        let (expected, cap) = {
            let inner = lock(&self.inner);
            let machine = self.ram_machine();
            (
                Self::expected_peak(&inner, model),
                inner.policy.stored.effective(&machine).cap_mib,
            )
        };
        let leaf = self.delegated.as_ref().and_then(|d| {
            d.worker_leaf(&model.id, worker_limit_mib(expected, model, cap))
                .map_err(|e| eprintln!("inference: worker cgroup unavailable: {e}"))
                .ok()
        });
        let exe = self
            .cfg
            .worker_dir
            .join(format!("enzimos-ai-{}", model.host));
        let onnx_devices = if leaf.is_some() {
            self.onnx_devices(model)
        } else {
            String::new()
        };
        let mut env = self.cfg.worker_env.clone();
        if let Some(path) = self.legacy().and_then(|legacy| {
            legacy.openvino_onnx_cache(model, &onnx_devices, worker_limit_mib(expected, model, cap))
        }) {
            env.push(("ENZIMOS_AI_ONNX_RECEIPTS".into(), path));
        }
        let spawn = worker::Spawn {
            exe,
            cpus: self.cfg.cpus.clone(),
            env,
            leaf,
            onnx_devices,
        };
        let mut worker = Worker::start(spawn).await.map_err(|e| {
            eprintln!("inference: {e}");
            Failure::internal("internal")
        })?;
        {
            let mut inner = lock(&self.inner);
            if let Some(lane) = inner.lanes.get_mut(&model.id) {
                lane.pid = Some(worker.pid);
                lane.leaf.clone_from(&worker.leaf);
            }
        }
        let loaded = tokio::select! {
            r = worker.load(model) => r,
            () = until_cancelled(cancel) => Err("cancelled"),
            () = tokio::time::sleep_until(deadline) => Err("timeout"),
        };
        match loaded {
            Ok(_) => {
                let mut inner = lock(&self.inner);
                if let Some(lane) = inner.lanes.get_mut(&model.id) {
                    lane.loaded_at = Instant::now();
                }
                Ok(worker)
            }
            Err(reason) => {
                worker.kill().await;
                if !worker.onnx_devices.is_empty() && reason != "cancelled" {
                    lock(&self.inner)
                        .failed_onnx_devices
                        .insert(model.id.clone(), worker.onnx_devices.clone());
                }
                Err(match reason {
                    "cancelled" => Failure::new(ErrorName::Cancelled, "cancelled"),
                    "not-installed" => Failure::new(ErrorName::NotInstalled, "model files missing"),
                    r => Failure::internal(r),
                })
            }
        }
    }

    /// Ends a job: the lane goes idle with its worker, or away without one.
    fn finish(&self, model: &Model, worker: Option<Worker>, keep_warm_seconds: u32) {
        let mut inner = lock(&self.inner);
        inner.running = inner.running.saturating_sub(1);
        let now = Instant::now();
        let worker = worker.and_then(|mut w| w.alive().then_some(w));
        match worker {
            Some(w) => {
                if let Some(peak) = w.peak_mib() {
                    let entry = inner.measured.entry(model.id.clone()).or_insert(0);
                    if peak > *entry {
                        *entry = peak;
                        self.save_measured(&inner.measured);
                    }
                }
                if let Some(lane) = inner.lanes.get_mut(&model.id) {
                    lane.state = LaneState::Idle;
                    lane.worker = Some(w);
                    lane.last_used = now;
                    if keep_warm_seconds > 0 {
                        let until = now + Duration::from_secs(u64::from(keep_warm_seconds));
                        lane.keep_warm_until = lane.keep_warm_until.max(Some(until));
                    }
                }
            }
            None => {
                inner.lanes.remove(&model.id);
            }
        }
        drop(inner);
        self.changed.notify_waiters();
    }

    fn save_measured(&self, measured: &BTreeMap<String, u64>) {
        if let Some(dir) = &self.cfg.state_dir
            && let Ok(body) = serde_json::to_vec(measured)
        {
            let _ = memory_policy::write_private_atomic(&dir.join("ai-measured.json"), &body);
        }
    }

    /// The effective dedicated GPU memory budget. Detecting GPUs may query
    /// a driver tool, so this can block briefly.
    pub(crate) fn gpu_cap_mib(&self) -> u64 {
        let machine = self.machine();
        lock(&self.inner)
            .policy
            .stored
            .effective(&machine)
            .gpu_cap_mib
    }

    /// The machine with its GPUs, for the GPU budget.
    fn machine(&self) -> memory_policy::Machine {
        memory_policy::Machine {
            gpus: memory_policy::detect_gpus(&self.cfg.sysfs),
            ..self.ram_machine()
        }
    }

    /// The machine without GPU detection, which may query a driver tool;
    /// the RAM cap and idle grace do not depend on GPUs.
    fn ram_machine(&self) -> memory_policy::Machine {
        let (ram_total_mib, ram_available_mib) = std::fs::read_to_string(&self.cfg.paths.meminfo)
            .ok()
            .and_then(|t| memory_policy::parse_meminfo(&t))
            .unwrap_or((0, 0));
        memory_policy::Machine {
            ram_total_mib,
            ram_available_mib,
            gpus: Vec::new(),
        }
    }

    /// Unloads idle lanes whose grace and keep-warm have expired, lanes
    /// whose worker died, and every idle lane under memory pressure.
    pub async fn sweep(&self) {
        let victims = {
            let mut inner = lock(&self.inner);
            let now = Instant::now();
            inner.keep_warm.retain(|_, until| *until > now);
            let grace = Duration::from_secs(
                inner
                    .policy
                    .stored
                    .effective(&self.ram_machine())
                    .idle_unload_seconds,
            );
            let shed = admission::should_shed(&self.snapshot(&inner));
            let mut expired = Vec::new();
            for (id, lane) in &mut inner.lanes {
                if lane.state != LaneState::Idle {
                    continue;
                }
                let dead = lane.worker.as_mut().is_none_or(|w| !w.alive());
                let idle = now.saturating_duration_since(lane.last_used) >= grace;
                expired.push((id.clone(), dead, idle, lane.last_used));
            }
            let mut victims = Vec::new();
            for (id, dead, idle, _) in expired {
                let warm = inner
                    .lanes
                    .get(&id)
                    .and_then(|l| Self::keep_warm_until(&inner, l, now))
                    .is_some();
                if (dead || shed || (idle && !warm))
                    && let Some(lane) = inner.lanes.remove(&id)
                {
                    victims.push(lane.worker);
                }
            }
            victims
        };
        if victims.is_empty() {
            return;
        }
        for w in victims.into_iter().flatten() {
            w.shutdown().await;
        }
        self.changed.notify_waiters();
    }

    /// Runs [`Self::sweep`] every second while any lane is resident.
    pub async fn monitor(self: Arc<Self>) {
        loop {
            if lock(&self.inner).lanes.is_empty() {
                self.lane_added.notified().await;
            }
            tokio::time::sleep(Duration::from_secs(1)).await;
            self.sweep().await;
        }
    }

    /// Number of resident lanes (tests and status).
    pub fn resident(&self) -> Vec<String> {
        let inner = lock(&self.inner);
        let mut v = inner.lanes.keys().cloned().collect::<Vec<_>>();
        v.sort();
        v
    }

    fn active_policy(&self) -> memory_policy::Stored {
        let mut policy = lock(&self.inner).policy.stored.clone();
        if policy.cap_mib.is_none()
            && let Some(cap) = self.legacy().and_then(|s| lock(&s.state).large_worker_mib)
        {
            policy.cap_mib = Some(cap);
        }
        policy
    }

    /// Applies the effective cap to the AI slice (or our unit when it is not
    /// in one) as runtime properties: `MemoryHigh = cap`,
    /// `MemoryMax = cap + 12.5%`. Re-applied at every start, so the stored
    /// policy survives reboots without writing unit files.
    pub async fn apply_cap(&self) {
        if !self.cfg.apply_cap {
            return;
        }
        let cap = self.active_policy().effective(&self.ram_machine()).cap_mib;
        let Some(unit) = self.service_cgroup().and_then(|p| cap_unit(&p)) else {
            eprintln!("inference: no unit to apply the AI memory cap to");
            return;
        };
        if let Err(e) = set_memory_properties(&unit, cap).await {
            eprintln!("inference: applying the AI memory cap failed: {e}");
        }
    }

    /// Returns the currently loaded AI memory policy overrides.
    pub fn memory_policy_stored(&self) -> memory_policy::Stored {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .policy
            .stored
            .clone()
    }

    /// Re-reads `ai-memory.json` from the state directory and re-applies the cap.
    pub async fn reload_memory_policy(&self) -> memory_policy::Stored {
        let path = self
            .cfg
            .state_dir
            .as_ref()
            .map(|d| d.join("ai-memory.json"));
        let store = memory_policy::Store::open(path);
        let stored = store.stored.clone();
        {
            let mut inner = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            inner.policy = store;
        }
        self.apply_cap().await;
        stored
    }

    pub(crate) fn commit_config(
        &self,
        config: &std::path::Path,
        bytes: &[u8],
        cap_mib: Option<u64>,
        gpu_cap_mib: Option<u64>,
        idle_unload_seconds: Option<u64>,
    ) -> Result<memory_policy::Stored, String> {
        let machine = self.machine();
        let ram_max = memory_policy::safe_max_cap_mib(machine.ram_total_mib);
        let gpu_max = memory_policy::gpu_safe_max_mib(&machine.gpus);
        let next = {
            let mut inner = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let current = &inner.policy.stored;
            let next = memory_policy::Stored {
                schema: 1,
                revision: current.revision.saturating_add(1),
                cap_mib: cap_mib
                    .map(|v| v.clamp(memory_policy::MIN_CAP_MIB, ram_max))
                    .or(current.cap_mib),
                gpu_cap_mib: gpu_cap_mib
                    .map(|v| if gpu_max == 0 { 0 } else { v.min(gpu_max) })
                    .or(current.gpu_cap_mib),
                idle_unload_seconds: idle_unload_seconds
                    .map(|v| {
                        v.clamp(
                            *memory_policy::IDLE_RANGE.start(),
                            *memory_policy::IDLE_RANGE.end(),
                        )
                    })
                    .or(current.idle_unload_seconds),
            };
            inner
                .policy
                .commit_config(next.clone(), config, bytes)
                .map_err(|e| format!("failed to persist AI configuration: {e}"))?;
            next
        };
        Ok(next)
    }
}

/// The unit that carries the cap: `enzimos-ai.slice` when the service runs
/// in it, otherwise `enzimos-inference.service` itself; never another unit.
pub fn cap_unit(service_cgroup: &str) -> Option<String> {
    let parts = service_cgroup.split('/').collect::<Vec<_>>();
    ["enzimos-ai.slice", "enzimos-inference.service"]
        .into_iter()
        .find(|unit| parts.contains(unit))
        .map(str::to_owned)
}

/// The `MemoryHigh` / `MemoryMax` pair for a cap, in bytes.
pub fn cap_bytes(cap_mib: u64) -> (u64, u64) {
    let high = cap_mib * 1024 * 1024;
    (high, high + high / 8)
}

async fn set_memory_properties(unit: &str, cap_mib: u64) -> Result<(), String> {
    use zbus::zvariant::Value;
    let (high, max) = cap_bytes(cap_mib);
    let connection = zbus::Connection::session()
        .await
        .map_err(|e| e.to_string())?;
    let properties: Vec<(&str, Value<'_>)> = vec![
        ("MemoryHigh", Value::U64(high)),
        ("MemoryMax", Value::U64(max)),
    ];
    connection
        .call_method(
            Some("org.freedesktop.systemd1"),
            "/org/freedesktop/systemd1",
            Some("org.freedesktop.systemd1.Manager"),
            "SetUnitProperties",
            &(unit, true, properties),
        )
        .await
        .map(|_| ())
        .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn worker_limit_follows_the_declared_peak() {
        let body = serde_json::json!({"schema": 1, "models": {"pp-ocrv5-mobile-en": {
            "capability": "ocr", "host": "onnx", "profile": "ocr-ppocr-v5", "memory_mib": 800,
            "files": [{"role": "det", "path": "/x/det.onnx", "sha256": "a".repeat(64)}]}}});
        let model = &profiles::parse(body.to_string().as_bytes(), "catalog").unwrap()[0];
        // A tiny measured input cannot lower the cap below the verified manifest peak.
        assert_eq!(worker_limit_mib(110, model, 2400), 1000);
        assert_eq!(worker_limit_mib(900, model, 2400), 1350);
        assert_eq!(worker_limit_mib(900, model, 1024), 1024);
    }
}
