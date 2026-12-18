// SPDX-License-Identifier: MIT
//! Shared state, the public interfaces, Control and the request lifecycle.
#![allow(
    missing_docs,
    reason = "zbus::interface generates undocumented signal emitters"
)]
use crate::consent::{Answer, Ask, Consent};
use crate::error::{AiError, denied, failure_results, invalid, unsupported};
use crate::identity::{Identity, Origin, ProcFs, Role, exited, resolve_bus_peer};
use crate::inference::{Inference, JobEvent};
use crate::options::{self, Class};
use crate::quota::{Quotas, Ticket};
use crate::values::{self, FdPool, Fields};
use crate::{Config, OBJECT_PATH, log};
use enzimos_ai_ipc::{Capability, ErrorName, Failure, Job, Phase, Priority};
use serde_json::{Map, Value as J, json};
use std::collections::{BTreeMap, HashMap};
use std::os::fd::OwnedFd;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::watch;
use zbus::message::Header;
use zbus::object_server::SignalEmitter;
use zbus::zvariant::{OwnedObjectPath, OwnedValue};
use zbus::{Connection, fdo};

const REQUEST_PREFIX: &str = "/dev/enzim/AI1/request";
const JOB_PREFIX: &str = "/dev/enzim/AI1/job";
/// Grace on top of a request's own timeout before the broker gives up.
const TIMEOUT_GRACE: Duration = Duration::from_secs(2);
const MAX_ID: usize = 256;

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// A trusted peer-to-peer channel.
#[derive(Debug)]
pub struct Peer {
    /// Verified role.
    pub role: Role,
    /// Its identity (with the peer pidfd when known).
    pub identity: Identity,
    /// Registry key for its requests.
    pub owner: String,
    /// Cancels Control jobs when this channel closes.
    pub closed: watch::Sender<bool>,
}

/// Where a call arrived.
#[derive(Debug, Clone)]
pub enum Channel {
    /// The public session bus.
    Bus,
    /// A trusted channel.
    Trusted(Arc<Peer>),
}

impl Channel {
    fn role(&self) -> Option<Role> {
        match self {
            Self::Bus => None,
            Self::Trusted(p) => Some(p.role),
        }
    }
}

/// One request's shared state.
pub struct RequestShared {
    owner: Option<String>,
    key: String,
    token: String,
    path: OwnedObjectPath,
    capability: Capability,
    app_id: Option<String>,
    state: Mutex<Option<(u32, HashMap<String, OwnedValue>)>>,
    cancel: watch::Sender<bool>,
}

impl RequestShared {
    fn check(&self, header: &Header<'_>) -> Result<(), AiError> {
        match &self.owner {
            None => Ok(()),
            Some(owner) if header.sender().map(|s| s.as_str()) == Some(owner.as_str()) => Ok(()),
            Some(_) => Err(AiError::Denied("not your request".into())),
        }
    }
    fn cancel(&self) {
        self.cancel.send_replace(true);
    }
}

/// `dev.enzim.AI1.Request` objects.
pub struct RequestObject(Arc<RequestShared>);

#[zbus::interface(name = "dev.enzim.AI1.Request")]
impl RequestObject {
    async fn cancel(&self, #[zbus(header)] header: Header<'_>) -> Result<(), AiError> {
        self.0.check(&header)?;
        self.0.cancel();
        Ok(())
    }

    async fn get_result(
        &self,
        #[zbus(header)] header: Header<'_>,
    ) -> Result<(u32, HashMap<String, OwnedValue>), AiError> {
        self.0.check(&header)?;
        match &*lock(&self.0.state) {
            Some((code, results)) => Ok((*code, values::clone_results(results))),
            None => Err(AiError::Busy("retry_after_ms=500".into())),
        }
    }

    /// A D-Bus signal of this interface.
    #[zbus(signal)]
    async fn partial_text(emitter: &SignalEmitter<'_>, text: &str) -> zbus::Result<()>;

    #[zbus(signal)]
    async fn progress(emitter: &SignalEmitter<'_>, phase: &str, fraction: f64) -> zbus::Result<()>;

    /// A D-Bus signal of this interface.
    #[zbus(signal)]
    async fn response(
        emitter: &SignalEmitter<'_>,
        code: u32,
        results: &HashMap<String, OwnedValue>,
    ) -> zbus::Result<()>;
}

/// In-memory usage for `Control.GetActivity`.
#[derive(Debug, Clone, Default)]
struct Activity {
    requests: u32,
    failures: u32,
    last_unix: u64,
}

/// Broker state shared by every connection.
pub struct Core {
    /// Configuration.
    pub config: Config,
    /// `/proc` access.
    pub procfs: ProcFs,
    /// The inference connection.
    pub inference: Arc<Inference>,
    /// Quotas.
    pub quotas: Quotas,
    consent: Arc<dyn Consent>,
    identities: Mutex<HashMap<String, Identity>>,
    requests: Mutex<HashMap<String, HashMap<String, Arc<RequestShared>>>>,
    activity: Mutex<BTreeMap<(String, String, String), Activity>>,
    trusted: Mutex<Vec<(Arc<Peer>, Connection)>>,
    pub(crate) channel_activity: tokio::sync::Notify,
    /// Remembered consent.
    pub grants: crate::consent::Grants,
    /// Lets one consent question finish before the next is decided, so
    /// concurrent requests from an app that was just allowed are not asked again.
    consent_turn: tokio::sync::Mutex<()>,
    next: AtomicU64,
}

impl Core {
    /// New state.
    pub fn new(config: Config, consent: Arc<dyn Consent>) -> Arc<Self> {
        let grants =
            crate::consent::Grants::new(config.grants_file.clone(), config.consent_follow_up);
        Arc::new(Self {
            procfs: ProcFs::new(config.proc_root.clone()),
            inference: Inference::new(config.inference_socket.clone()),
            config,
            quotas: Quotas::default(),
            consent,
            identities: Mutex::new(HashMap::new()),
            requests: Mutex::new(HashMap::new()),
            activity: Mutex::new(BTreeMap::new()),
            trusted: Mutex::new(Vec::new()),
            channel_activity: tokio::sync::Notify::new(),
            grants,
            consent_turn: tokio::sync::Mutex::new(()),
            next: AtomicU64::new(1),
        })
    }

    pub(crate) fn idle(&self) -> bool {
        // GetActivity promises session-wide counters held only in memory.
        lock(&self.activity).is_empty()
            && lock(&self.trusted).is_empty()
            && lock(&self.requests).values().all(HashMap::is_empty)
    }

    fn disabled(&self) -> bool {
        self.config.disabled_flag.exists()
    }

    async fn identity(
        &self,
        conn: &Connection,
        channel: &Channel,
        header: &Header<'_>,
    ) -> Result<Identity, Failure> {
        match channel {
            Channel::Trusted(p) => Ok(p.identity.clone()),
            Channel::Bus => {
                let sender = header
                    .sender()
                    .ok_or_else(|| denied("no sender"))?
                    .as_str()
                    .to_owned();
                if let Some(id) = lock(&self.identities).get(&sender) {
                    return Ok(id.clone());
                }
                let id = resolve_bus_peer(conn, &sender, &self.procfs).await?;
                lock(&self.identities).insert(sender, id.clone());
                Ok(id)
            }
        }
    }

    /// Cancels and removes everything of a caller that left.
    pub async fn owner_left(&self, conn: &Connection, owner: &str) {
        lock(&self.identities).remove(owner);
        let gone = lock(&self.requests).remove(owner).unwrap_or_default();
        for (_, r) in gone {
            r.cancel();
            let _ = conn
                .object_server()
                .remove::<RequestObject, _>(&r.path)
                .await;
        }
        lock(&self.trusted).retain(|(p, _)| p.owner != owner);
    }

    /// Registers a trusted connection for `Changed` signals.
    pub fn add_trusted(&self, peer: Arc<Peer>, conn: Connection) {
        lock(&self.trusted).push((peer, conn));
    }

    /// Emits `Control.Changed` on every Settings and Shell channel.
    pub async fn notify_trusted(&self, what: &[String]) {
        let peers: Vec<Connection> = lock(&self.trusted)
            .iter()
            .filter(|(p, _)| matches!(p.role, Role::Settings | Role::Shell))
            .map(|(_, c)| c.clone())
            .collect();
        for c in peers {
            if let Ok(e) = SignalEmitter::new(&c, OBJECT_PATH) {
                let _ = Control::changed(&e, what).await;
            }
        }
    }

    /// A fresh id for trusted channel owners and tokens.
    pub fn next_id(&self) -> u64 {
        self.next.fetch_add(1, Ordering::Relaxed)
    }

    fn record(&self, identity: &Identity, capability: Capability, failed: bool) {
        let (app, title) = identity.activity_id();
        let mut a = lock(&self.activity);
        let e = a
            .entry((app, title, capability.id().to_owned()))
            .or_default();
        e.requests = e.requests.saturating_add(1);
        if failed {
            e.failures = e.failures.saturating_add(1);
        }
        e.last_unix = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
    }

    /// Cancels the queued and running work of a Flatpak app.
    pub fn cancel_app(&self, app_id: &str, capability: Option<Capability>) -> usize {
        let mut n = 0;
        for map in lock(&self.requests).values() {
            for r in map.values() {
                if r.app_id.as_deref() == Some(app_id)
                    && capability.is_none_or(|c| c == r.capability)
                {
                    r.cancel();
                    n += 1;
                }
            }
        }
        n
    }
}

/// Inputs of one work method.
pub struct Work {
    /// Capability.
    pub capability: Capability,
    /// Input descriptor.
    pub fd: Option<OwnedFd>,
    /// Text inputs.
    pub texts: Vec<String>,
    /// Translation target.
    pub target: Option<String>,
    /// Options.
    pub options: HashMap<String, OwnedValue>,
}

fn schema(c: Capability) -> &'static Fields {
    match c {
        Capability::Ocr => values::OCR,
        Capability::Embeddings => values::EMBEDDINGS,
        Capability::Text => values::TEXT,
        Capability::Chat => &[("model", values::Ty::S)],
        Capability::Speech => values::SPEECH,
        Capability::Transcription => values::TRANSCRIPTION,
        Capability::Translation => values::TRANSLATION,
        Capability::VisionDetect => values::DETECT,
        Capability::VisionLabels => values::LABELS,
        Capability::RemoveBackground => values::CUTOUT,
        Capability::Segment => values::SEGMENTATION,
    }
}

fn allowed(role: Option<Role>, c: Capability) -> bool {
    !matches!(role, Some(Role::Dictation)) || c == Capability::Transcription
}

fn escape(owner: &str) -> String {
    owner.trim_start_matches(':').replace(['.', '-'], "_")
}

/// Per-call context of an interface.
#[derive(Clone)]
pub struct Ctx {
    core: Arc<Core>,
    channel: Channel,
}

impl Ctx {
    async fn start(
        &self,
        conn: &Connection,
        header: &Header<'_>,
        work: Work,
        output_pipe: bool,
    ) -> Result<(OwnedObjectPath, Option<OwnedFd>), AiError> {
        let core = &self.core;
        let cap = work.capability;
        if !allowed(self.channel.role(), cap) {
            return Err(denied("this channel may not use this capability").into());
        }
        let identity = core.identity(conn, &self.channel, header).await?;
        if core.disabled() {
            return Err(AiError::Disabled("local AI is turned off".into()));
        }
        let class = identity.class();
        let mut parsed = options::parse(cap, &work.options, class)?;
        let target = if cap == Capability::Text {
            let kind = work
                .target
                .as_deref()
                .filter(|k| enzimos_ai_ipc::TRANSFORM_KINDS.contains(k))
                .ok_or_else(|| crate::error::unsupported("unknown text transform kind"))?;
            parsed
                .options
                .insert("kind".into(), serde_json::Value::from(kind));
            None
        } else {
            work.target
        };
        options::texts(cap, &work.texts, target.as_deref(), &parsed)?;
        let quota_key = identity
            .quota_key()
            .unwrap_or_else(|| format!("role:{}", identity.caller().id));
        let mut ticket = core
            .quotas
            .admit(&quota_key, identity.quota_key().is_none())?;
        if cap == Capability::Chat {
            core.quotas.admit_chat(&quota_key)?;
        }
        if matches!(cap, Capability::Text | Capability::Chat) {
            ticket.hold(work.texts[0].len() as u64, 0)?;
        }
        let mut fds = Vec::new();
        let mut input = None;
        match (&parsed.input, work.fd) {
            (Some(spec), Some(fd)) => {
                let sealed =
                    crate::intake::take(fd, options::max_input_bytes(spec), |n| ticket.hold(n, 1))
                        .await?;
                input = Some(options::input(spec, sealed.bytes, class)?);
                fds.push(sealed.fd);
            }
            (None, None) => {}
            _ => return Err(invalid("unexpected descriptor").into()),
        }
        let mut reply_fd = None;
        if output_pipe {
            let (r, w) = rustix::pipe::pipe_with(rustix::pipe::PipeFlags::CLOEXEC)
                .map_err(|_| Failure::internal("internal"))?;
            fds.push(w);
            reply_fd = Some(r);
        }

        let (owner_key, owner, prefix) = match &self.channel {
            Channel::Bus => {
                let s = header
                    .sender()
                    .ok_or_else(|| denied("no sender"))?
                    .as_str()
                    .to_owned();
                let prefix = format!("{REQUEST_PREFIX}/{}", escape(&s));
                (s.clone(), Some(s), prefix)
            }
            Channel::Trusted(p) => (p.owner.clone(), None, format!("{REQUEST_PREFIX}/p2p")),
        };
        let token = parsed
            .token
            .clone()
            .unwrap_or_else(|| format!("r{}", core.next_id()));
        let path = OwnedObjectPath::try_from(format!("{prefix}/{token}"))
            .map_err(|_| invalid("bad handle_token"))?;
        let app_id = match &identity.origin {
            Origin::Flatpak { app_id } => Some(app_id.clone()),
            _ => None,
        };
        let shared = Arc::new(RequestShared {
            owner,
            key: owner_key.clone(),
            token: token.clone(),
            path: path.clone(),
            capability: cap,
            app_id: app_id.clone(),
            state: Mutex::new(None),
            cancel: watch::channel(false).0,
        });
        {
            let mut reqs = lock(&core.requests);
            let mine = reqs.entry(owner_key.clone()).or_default();
            if mine.contains_key(&token) {
                return Err(invalid("handle_token is in use").into());
            }
            mine.insert(token.clone(), Arc::clone(&shared));
        }
        let registered = conn
            .object_server()
            .at(&path, RequestObject(Arc::clone(&shared)))
            .await;
        if !matches!(registered, Ok(true)) {
            if let Some(m) = lock(&core.requests).get_mut(&owner_key) {
                m.remove(&token);
            }
            return Err(Failure::internal("internal").into());
        }

        let job = Job {
            id: core.inference.next_id(),
            capability: cap,
            caller: identity.caller(),
            priority: Priority::Interactive,
            options: parsed.options,
            texts: work.texts,
            target,
            input,
            timeout_ms: parsed.timeout_ms,
            keep_warm_seconds: parsed.keep_warm_seconds,
        };
        let ask = app_id.map(|app_id| Ask {
            app_id,
            capability: cap,
            parent_window: parsed.parent_window.clone(),
        });
        let mut emitter = SignalEmitter::new(conn, path.clone())
            .map_err(|_| Failure::internal("internal"))?
            .into_owned();
        if let Some(o) = &shared.owner
            && let Ok(name) = zbus::names::BusName::try_from(o.clone())
        {
            emitter = emitter.set_destination(name);
        }
        tokio::spawn(drive(Drive {
            core: Arc::clone(core),
            conn: conn.clone(),
            shared,
            emitter,
            job,
            fds,
            ask,
            ticket,
            identity,
        }));
        Ok((path, reply_fd))
    }
}

struct Drive {
    core: Arc<Core>,
    conn: Connection,
    shared: Arc<RequestShared>,
    emitter: SignalEmitter<'static>,
    job: Job,
    fds: Vec<OwnedFd>,
    ask: Option<Ask>,
    ticket: Ticket,
    identity: Identity,
}

enum Outcome {
    Done(HashMap<String, OwnedValue>),
    Failed(Failure),
    Cancelled,
}

async fn work(
    core: &Core,
    emitter: &SignalEmitter<'static>,
    job: Job,
    fds: Vec<OwnedFd>,
    ask: Option<Ask>,
    ticket: &Mutex<Ticket>,
    admitted: tokio::sync::oneshot::Sender<()>,
) -> Outcome {
    let cap = job.capability;
    let _ = RequestObject::progress(emitter, "queued", -1.0).await;
    if matches!(cap, Capability::Text | Capability::Chat) {
        let args = Map::from_iter([("capabilities".into(), serde_json::json!([cap.id()]))]);
        match core
            .inference
            .control("GetCapabilities", args, Vec::new())
            .await
        {
            Ok((caps, _)) if cap == Capability::Text
                && caps.get(cap.id()).is_some() => {}
            Ok((caps, _)) if caps[cap.id()]["state"] == "ready" => {}
            Ok((caps, _)) if caps[cap.id()]["state"] == "disabled" => {
                return Outcome::Failed(Failure::new(ErrorName::Disabled, "chat is disabled"));
            }
            Ok(_) => {
                return Outcome::Failed(Failure::new(
                    ErrorName::NotInstalled,
                    "the requested local text service is unavailable",
                ));
            }
            Err(failure) => return Outcome::Failed(failure),
        }
    }
    if let Some(ask) = ask {
        let _turn = core.consent_turn.lock().await;
        match core.grants.lookup(&ask.app_id, cap) {
            Some(true) => {}
            Some(false) => return Outcome::Failed(denied("access was denied in Settings")),
            None => {
                let _ = RequestObject::progress(emitter, "consent", -1.0).await;
                let app_id = ask.app_id.clone();
                let answer = core.consent.ask(ask).await;
                if answer == Answer::Deny {
                    return Outcome::Failed(denied("the user declined"));
                }
                core.grants
                    .allow(&app_id, cap, answer == Answer::AllowAlways);
                if answer == Answer::AllowAlways {
                    core.notify_trusted(&["grants".to_owned()]).await;
                }
                let _ = RequestObject::progress(emitter, "queued", -1.0).await;
            }
        }
    }
    // The request's own time limit starts once it may run, not while the
    // person is still deciding.
    let _ = admitted.send(());
    if core.disabled() {
        return Outcome::Failed(Failure::new(ErrorName::Disabled, "local AI is turned off"));
    }
    let mut events = match core.inference.submit(job, fds).await {
        Ok(rx) => rx,
        Err(f) => return Outcome::Failed(f),
    };
    while let Some(event) = events.recv().await {
        match event {
            JobEvent::Progress(phase, fraction) => {
                let name = match phase {
                    Phase::Queued => "queued",
                    Phase::Consent => "consent",
                    Phase::Loading => "loading",
                    Phase::Running => "running",
                };
                if matches!(phase, Phase::Loading | Phase::Running) {
                    lock(ticket).release_input();
                }
                let fraction = if fraction.is_finite() && (0.0..=1.0).contains(&fraction) {
                    fraction
                } else {
                    -1.0
                };
                let _ = RequestObject::progress(emitter, name, fraction).await;
            }
            JobEvent::PartialText(text) => {
                if cap == Capability::Text {
                    let _ = RequestObject::partial_text(emitter, &text).await;
                }
            }
            JobEvent::Done(result, fds) => {
                let mut pool = FdPool::new(fds);
                return Outcome::Done(values::dict(&result, schema(cap), &mut pool));
            }
            JobEvent::Failed(f) if f.error == ErrorName::Cancelled => return Outcome::Cancelled,
            JobEvent::Failed(f) => return Outcome::Failed(f),
        }
    }
    Outcome::Failed(Failure::internal("internal"))
}

async fn drive(d: Drive) {
    let Drive {
        core,
        conn,
        shared,
        emitter,
        job,
        fds,
        ask,
        ticket,
        identity,
    } = d;
    let id = job.id;
    let cap = job.capability;
    let deadline = Duration::from_millis(u64::from(job.timeout_ms)) + TIMEOUT_GRACE;
    let ticket = Mutex::new(ticket);
    let mut cancel = shared.cancel.subscribe();
    let anchor = identity.pidfd.clone();
    let caller_exit = async move {
        match anchor {
            Some(fd) => exited(fd).await,
            None => std::future::pending().await,
        }
    };
    let disabled = async {
        if cap != Capability::Chat {
            std::future::pending::<()>().await;
        }
        while !core.disabled() {
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
    };
    let (admitted, admission) = tokio::sync::oneshot::channel();
    let expired = async move {
        if admission.await.is_err() {
            std::future::pending::<()>().await;
        }
        tokio::time::sleep(deadline).await;
    };
    let outcome = tokio::select! {
        o = work(&core, &emitter, job, fds, ask, &ticket, admitted) => o,
        _ = cancel.wait_for(|c| *c) => Outcome::Cancelled,
        () = caller_exit => Outcome::Cancelled,
        () = disabled => Outcome::Failed(Failure::new(ErrorName::Disabled, "local AI is turned off")),
        () = expired => Outcome::Failed(Failure {
            message: "On-device AI took too long to answer. Try again.".into(),
            ..Failure::internal("timeout")
        }),
    };
    if !matches!(outcome, Outcome::Done(_)) {
        core.inference.cancel(id).await;
    }
    drop(ticket);
    let (code, results) = match outcome {
        Outcome::Done(r) => (0, r),
        Outcome::Cancelled => (1, HashMap::new()),
        Outcome::Failed(f) => (2, failure_results(&f)),
    };
    core.record(&identity, cap, code == 2);
    *lock(&shared.state) = Some((code, values::clone_results(&results)));
    let _ = RequestObject::response(&emitter, code, &results).await;
    drop(results);
    let linger = core.config.linger;
    tokio::time::sleep(linger).await;
    let mine = {
        let mut reqs = lock(&core.requests);
        let mine = reqs
            .get(&shared.key)
            .and_then(|m| m.get(&shared.token))
            .is_some_and(|r| Arc::ptr_eq(r, &shared));
        if mine && let Some(m) = reqs.get_mut(&shared.key) {
            m.remove(&shared.token);
            if m.is_empty() {
                reqs.remove(&shared.key);
            }
        }
        mine
    };
    if mine {
        let _ = conn
            .object_server()
            .remove::<RequestObject, _>(&shared.path)
            .await;
    }
}

/// `dev.enzim.AI1.Capabilities`.
pub struct Capabilities(Ctx);

fn capability_entry(
    cap: Capability,
    from_inference: Option<&J>,
    class: Class,
    state_override: Option<&str>,
) -> HashMap<String, OwnedValue> {
    let mut m = from_inference
        .and_then(J::as_object)
        .cloned()
        .unwrap_or_else(|| {
            let mut m = Map::new();
            m.insert("state".into(), json!("unavailable"));
            m.insert("languages".into(), json!([]));
            m
        });
    m.insert("version".into(), json!(1));
    m.insert("limits".into(), J::Object(options::limits(cap, class)));
    if let Some(s) = state_override {
        m.insert("state".into(), json!(s));
    }
    values::dict(&m, values::CAPABILITY, &mut FdPool::default())
}

#[zbus::interface(name = "dev.enzim.AI1.Capabilities")]
impl Capabilities {
    #[zbus(property)]
    fn version(&self) -> u32 {
        1
    }

    async fn get_capabilities(
        &self,
        #[zbus(header)] header: Header<'_>,
        #[zbus(connection)] conn: &Connection,
        options: HashMap<String, OwnedValue>,
    ) -> Result<HashMap<String, HashMap<String, OwnedValue>>, AiError> {
        let core = &self.0.core;
        let mut wanted: Vec<Capability> = Capability::ALL.to_vec();
        for key in options.keys() {
            if key != "capabilities" {
                return Err(unsupported("unknown option").into());
            }
        }
        if let Some(v) = options.get("capabilities") {
            let list =
                Vec::<String>::try_from(v.try_clone().map_err(|_| unsupported("capabilities"))?)
                    .map_err(|_| unsupported("option capabilities must have type as"))?;
            wanted = list.iter().filter_map(|s| Capability::from_id(s)).collect();
        }
        let identity = core.identity(conn, &self.0.channel, &header).await;
        let class = identity.as_ref().map_or(Class::App, Identity::class);
        let disabled = core.disabled();
        let ids: Vec<&str> = wanted.iter().map(|c| c.id()).collect();
        let reply = if disabled || identity.is_err() {
            None
        } else {
            let mut args = Map::new();
            args.insert("capabilities".into(), json!(ids));
            core.inference
                .control("GetCapabilities", args, Vec::new())
                .await
                .ok()
                .map(|(v, _)| v)
        };
        let role = self.0.channel.role();
        let mut out = HashMap::new();
        for cap in wanted {
            let state = if disabled {
                Some("disabled")
            } else if identity.is_err() || !allowed(role, cap) {
                Some("denied")
            } else {
                None
            };
            let entry = reply.as_ref().and_then(|r| r.get(cap.id()));
            out.insert(
                cap.id().to_owned(),
                capability_entry(cap, entry, class, state),
            );
        }
        Ok(out)
    }

    async fn keep_warm(
        &self,
        #[zbus(header)] header: Header<'_>,
        #[zbus(connection)] conn: &Connection,
        capability: &str,
        seconds: u32,
    ) -> Result<(), AiError> {
        let cap =
            Capability::from_id(capability).ok_or_else(|| unsupported("unknown capability"))?;
        if cap == Capability::Chat {
            return Err(unsupported("app chat always uses a fresh worker").into());
        }
        if !allowed(self.0.channel.role(), cap) {
            return Err(denied("this channel may not use this capability").into());
        }
        let identity = self.0.core.identity(conn, &self.0.channel, &header).await?;
        self.0
            .core
            .inference
            .keep_warm(identity.caller(), cap.id(), seconds.min(300))
            .await;
        Ok(())
    }

    /// A D-Bus signal of this interface.
    #[zbus(signal)]
    async fn capabilities_changed(emitter: &SignalEmitter<'_>) -> zbus::Result<()>;
}

macro_rules! image_iface {
    ($name:ident, $iface:literal, $( $method:ident => $cap:expr ),+) => {
        #[doc = concat!("`", $iface, "`.")]
        pub struct $name(Ctx);

        #[zbus::interface(name = $iface)]
        impl $name {
            #[zbus(property)]
    fn version(&self) -> u32 {
        1
    }
            $(
                async fn $method(
                    &self,
                    #[zbus(header)] header: Header<'_>,
                    #[zbus(connection)] conn: &Connection,
                    image: zbus::zvariant::OwnedFd,
                    options: HashMap<String, OwnedValue>,
                ) -> Result<OwnedObjectPath, AiError> {
                    let work = Work {
                        capability: $cap,
                        fd: Some(image.into()),
                        texts: Vec::new(),
                        target: None,
                        options,
                    };
                    Ok(self.0.start(conn, &header, work, false).await?.0)
                }
            )+
        }
    };
}

image_iface!(Ocr, "dev.enzim.AI1.OCR", recognize => Capability::Ocr);
image_iface!(
    Vision,
    "dev.enzim.AI1.Vision",
    detect => Capability::VisionDetect,
    labels => Capability::VisionLabels
);
image_iface!(
    Image,
    "dev.enzim.AI1.Image",
    remove_background => Capability::RemoveBackground,
    segment => Capability::Segment
);

/// `dev.enzim.AI1.Transcription`.
pub struct Transcription(Ctx);

#[zbus::interface(name = "dev.enzim.AI1.Transcription")]
impl Transcription {
    #[zbus(property)]
    fn version(&self) -> u32 {
        1
    }

    async fn transcribe(
        &self,
        #[zbus(header)] header: Header<'_>,
        #[zbus(connection)] conn: &Connection,
        audio: zbus::zvariant::OwnedFd,
        options: HashMap<String, OwnedValue>,
    ) -> Result<OwnedObjectPath, AiError> {
        let work = Work {
            capability: Capability::Transcription,
            fd: Some(audio.into()),
            texts: Vec::new(),
            target: None,
            options,
        };
        Ok(self.0.start(conn, &header, work, false).await?.0)
    }
}

/// `dev.enzim.AI1.Embeddings`.
pub struct Embeddings(Ctx);

#[zbus::interface(name = "dev.enzim.AI1.Embeddings")]
impl Embeddings {
    #[zbus(property)]
    fn version(&self) -> u32 {
        1
    }

    async fn embed_text(
        &self,
        #[zbus(header)] header: Header<'_>,
        #[zbus(connection)] conn: &Connection,
        texts: Vec<String>,
        options: HashMap<String, OwnedValue>,
    ) -> Result<OwnedObjectPath, AiError> {
        let work = Work {
            capability: Capability::Embeddings,
            fd: None,
            texts,
            target: None,
            options,
        };
        Ok(self.0.start(conn, &header, work, false).await?.0)
    }
}

async fn listing(
    ctx: &Ctx,
    conn: &Connection,
    header: &Header<'_>,
    cap: Capability,
    method: &str,
    options: &HashMap<String, OwnedValue>,
    fields: &'static Fields,
) -> Result<Vec<HashMap<String, OwnedValue>>, AiError> {
    if !allowed(ctx.channel.role(), cap) {
        return Err(denied("this channel may not use this capability").into());
    }
    if !options.is_empty() {
        return Err(unsupported("unknown option").into());
    }
    ctx.core.identity(conn, &ctx.channel, header).await?;
    let (v, _) = ctx
        .core
        .inference
        .control(method, Map::new(), Vec::new())
        .await?;
    Ok(values::dicts(&v, fields))
}

/// `dev.enzim.AI1.Text`.
pub struct Text(Ctx);

#[zbus::interface(name = "dev.enzim.AI1.Text")]
impl Text {
    #[zbus(property)]
    fn version(&self) -> u32 {
        1
    }

    async fn transform(
        &self,
        #[zbus(header)] header: Header<'_>,
        #[zbus(connection)] conn: &Connection,
        text: String,
        kind: String,
        options: HashMap<String, OwnedValue>,
    ) -> Result<OwnedObjectPath, AiError> {
        let work = Work {
            capability: Capability::Text,
            fd: None,
            texts: vec![text],
            target: Some(kind),
            options,
        };
        self.0
            .start(conn, &header, work, false)
            .await
            .map(|(path, _)| path)
    }
}

/// `dev.enzim.AI1.Chat`.
pub struct Chat(Ctx);

#[zbus::interface(name = "dev.enzim.AI1.Chat")]
impl Chat {
    #[zbus(property)]
    fn version(&self) -> u32 {
        1
    }

    async fn complete(
        &self,
        #[zbus(header)] header: Header<'_>,
        #[zbus(connection)] conn: &Connection,
        body: String,
        options: HashMap<String, OwnedValue>,
    ) -> Result<(OwnedObjectPath, zbus::zvariant::OwnedFd), AiError> {
        let work = Work {
            capability: Capability::Chat,
            fd: None,
            texts: vec![body],
            target: None,
            options,
        };
        let (path, fd) = self.0.start(conn, &header, work, true).await?;
        let fd = fd.ok_or_else(|| AiError::Internal("internal".into()))?;
        Ok((path, fd.into()))
    }
}

/// `dev.enzim.AI1.Speech`.
pub struct Speech(Ctx);

#[zbus::interface(name = "dev.enzim.AI1.Speech")]
impl Speech {
    #[zbus(property)]
    fn version(&self) -> u32 {
        1
    }

    async fn synthesize(
        &self,
        #[zbus(header)] header: Header<'_>,
        #[zbus(connection)] conn: &Connection,
        text: String,
        options: HashMap<String, OwnedValue>,
    ) -> Result<(OwnedObjectPath, zbus::zvariant::OwnedFd), AiError> {
        let work = Work {
            capability: Capability::Speech,
            fd: None,
            texts: vec![text],
            target: None,
            options,
        };
        let (path, fd) = self.0.start(conn, &header, work, true).await?;
        let fd = fd.ok_or_else(|| AiError::Internal("internal".into()))?;
        Ok((path, fd.into()))
    }

    async fn list_voices(
        &self,
        #[zbus(header)] header: Header<'_>,
        #[zbus(connection)] conn: &Connection,
        options: HashMap<String, OwnedValue>,
    ) -> Result<Vec<HashMap<String, OwnedValue>>, AiError> {
        listing(
            &self.0,
            conn,
            &header,
            Capability::Speech,
            "ListVoices",
            &options,
            values::VOICE,
        )
        .await
    }
}

/// `dev.enzim.AI1.Translation`.
pub struct Translation(Ctx);

#[zbus::interface(name = "dev.enzim.AI1.Translation")]
impl Translation {
    #[zbus(property)]
    fn version(&self) -> u32 {
        1
    }

    async fn translate(
        &self,
        #[zbus(header)] header: Header<'_>,
        #[zbus(connection)] conn: &Connection,
        texts: Vec<String>,
        target: String,
        options: HashMap<String, OwnedValue>,
    ) -> Result<OwnedObjectPath, AiError> {
        let work = Work {
            capability: Capability::Translation,
            fd: None,
            texts,
            target: Some(target),
            options,
        };
        Ok(self.0.start(conn, &header, work, false).await?.0)
    }

    async fn list_language_pairs(
        &self,
        #[zbus(header)] header: Header<'_>,
        #[zbus(connection)] conn: &Connection,
        options: HashMap<String, OwnedValue>,
    ) -> Result<Vec<HashMap<String, OwnedValue>>, AiError> {
        listing(
            &self.0,
            conn,
            &header,
            Capability::Translation,
            "ListLanguagePairs",
            &options,
            values::PAIR,
        )
        .await
    }
}

/// `dev.enzim.AI1.Control`: refused on the bus; per role on channels.
pub struct Control(Ctx);

fn short(name: &str, s: &str) -> Result<(), AiError> {
    if s.is_empty() || s.len() > MAX_ID || s.chars().any(char::is_control) {
        return Err(invalid(&format!("{name} is not a valid id")).into());
    }
    Ok(())
}

impl Control {
    fn read(&self) -> Result<(), AiError> {
        match self.0.channel.role() {
            Some(Role::Settings | Role::Shell) => Ok(()),
            _ => Err(AiError::Denied(
                "Control is only served on a trusted channel".into(),
            )),
        }
    }
    fn write(&self) -> Result<(), AiError> {
        match self.0.channel.role() {
            Some(Role::Settings) => Ok(()),
            _ => Err(AiError::Denied(
                "this Control method needs the settings role".into(),
            )),
        }
    }
    async fn call(&self, method: &str, args: Map<String, J>) -> Result<J, AiError> {
        Ok(self
            .0
            .core
            .inference
            .control(method, args, Vec::new())
            .await?
            .0)
    }
    async fn job(
        &self,
        conn: &Connection,
        method: &str,
        args: Map<String, J>,
    ) -> Result<OwnedObjectPath, AiError> {
        let Channel::Trusted(peer) = &self.0.channel else {
            return Err(AiError::Denied("a trusted channel is required".into()));
        };
        let closed = peer.closed.subscribe();
        let (_, id, events) = self.0.core.inference.control_job(method, args).await?;
        let path = OwnedObjectPath::try_from(format!("{JOB_PREFIX}/{}", self.0.core.next_id()))
            .map_err(|_| AiError::Internal("internal".into()))?;
        let shared = Arc::new(JobShared {
            id,
            state: Mutex::new(None),
            core: Arc::clone(&self.0.core),
        });
        conn.object_server()
            .at(&path, JobObject(Arc::clone(&shared)))
            .await
            .map_err(|_| AiError::Internal("internal".into()))?;
        let emitter = SignalEmitter::new(conn, path.clone())
            .map_err(|_| AiError::Internal("internal".into()))?
            .into_owned();
        tokio::spawn(drive_job(
            conn.clone(),
            shared,
            emitter,
            events,
            path.clone(),
            closed,
        ));
        Ok(path)
    }
}

fn args(pairs: &[(&str, J)]) -> Map<String, J> {
    pairs
        .iter()
        .map(|(k, v)| ((*k).to_owned(), v.clone()))
        .collect()
}

#[zbus::interface(name = "dev.enzim.AI1.Control")]
impl Control {
    #[zbus(property)]
    fn version(&self) -> u32 {
        1
    }

    async fn list_services(&self) -> Result<Vec<HashMap<String, OwnedValue>>, AiError> {
        self.read()?;
        Ok(values::dicts(
            &self.call("ListServices", Map::new()).await?,
            values::SERVICE,
        ))
    }

    async fn list_models(
        &self,
        options: HashMap<String, OwnedValue>,
    ) -> Result<Vec<HashMap<String, OwnedValue>>, AiError> {
        self.read()?;
        for (k, v) in &options {
            if k != "service" || v.value_signature().to_string().as_str() != "s" {
                return Err(unsupported("unknown option").into());
            }
        }
        let a = args(&[("options", J::Object(values::map_to_json(&options)))]);
        Ok(values::dicts(
            &self.call("ListModels", a).await?,
            values::MODEL,
        ))
    }

    async fn select_model(&self, service: String, model: String) -> Result<(), AiError> {
        self.write()?;
        short("service", &service)?;
        short("model", &model)?;
        self.call(
            "SelectModel",
            args(&[("service", json!(service)), ("model", json!(model))]),
        )
        .await?;
        Ok(())
    }

    async fn install_model(
        &self,
        #[zbus(connection)] conn: &Connection,
        model: String,
        options: HashMap<String, OwnedValue>,
    ) -> Result<OwnedObjectPath, AiError> {
        self.write()?;
        short("model", &model)?;
        for (k, v) in &options {
            if !["select", "allow_metered"].contains(&k.as_str())
                || v.value_signature().to_string().as_str() != "b"
            {
                return Err(unsupported("unknown option").into());
            }
        }
        let a = args(&[
            ("model", json!(model)),
            ("options", J::Object(values::map_to_json(&options))),
        ]);
        self.job(conn, "InstallModel", a).await
    }

    async fn add_local_model(
        &self,
        file: zbus::zvariant::OwnedFd,
        service: String,
        options: HashMap<String, OwnedValue>,
    ) -> Result<HashMap<String, OwnedValue>, AiError> {
        self.write()?;
        short("service", &service)?;
        let fd: OwnedFd = file.into();
        let flags = rustix::fs::fcntl_getfl(&fd).map_err(|_| invalid("not a descriptor"))?;
        if flags.contains(rustix::fs::OFlags::PATH) || flags.contains(rustix::fs::OFlags::WRONLY) {
            return Err(invalid("open the model read-only").into());
        }
        let st = rustix::fs::fstat(&fd).map_err(|_| invalid("not a descriptor"))?;
        if !matches!(
            rustix::fs::FileType::from_raw_mode(st.st_mode),
            rustix::fs::FileType::RegularFile | rustix::fs::FileType::Directory
        ) {
            return Err(invalid("a model is a regular file or a folder").into());
        }
        for (k, v) in &options {
            let ok = match k.as_str() {
                "sha256" | "title" => v.value_signature().to_string().as_str() == "s",
                "select" => v.value_signature().to_string().as_str() == "b",
                _ => false,
            };
            if !ok {
                return Err(unsupported("unknown option").into());
            }
        }
        let a = args(&[
            ("service", json!(service)),
            ("options", J::Object(values::map_to_json(&options))),
        ]);
        let (v, _) = self
            .0
            .core
            .inference
            .control("AddLocalModel", a, vec![fd])
            .await?;
        let map = v.as_object().cloned().unwrap_or_default();
        Ok(values::dict(
            &map,
            values::ADDED_MODEL,
            &mut FdPool::default(),
        ))
    }

    async fn remove_model(&self, model: String) -> Result<(), AiError> {
        self.write()?;
        short("model", &model)?;
        self.call("RemoveModel", args(&[("model", json!(model))]))
            .await?;
        Ok(())
    }

    async fn set_runtime(&self, service: String, runtime: String) -> Result<(), AiError> {
        self.write()?;
        short("service", &service)?;
        short("runtime", &runtime)?;
        self.call(
            "SetRuntime",
            args(&[("service", json!(service)), ("runtime", json!(runtime))]),
        )
        .await?;
        Ok(())
    }

    async fn set_service_enabled(&self, service: String, enabled: bool) -> Result<(), AiError> {
        self.write()?;
        short("service", &service)?;
        self.call(
            "SetServiceEnabled",
            args(&[("service", json!(service)), ("enabled", json!(enabled))]),
        )
        .await?;
        Ok(())
    }

    async fn benchmark(
        &self,
        #[zbus(connection)] conn: &Connection,
        service: String,
        runtime: String,
        options: HashMap<String, OwnedValue>,
    ) -> Result<OwnedObjectPath, AiError> {
        self.write()?;
        short("service", &service)?;
        short("runtime", &runtime)?;
        for (k, v) in &options {
            if k != "model" || v.value_signature().to_string().as_str() != "s" {
                return Err(unsupported("unknown option").into());
            }
        }
        let a = args(&[
            ("service", json!(service)),
            ("runtime", json!(runtime)),
            ("options", J::Object(values::map_to_json(&options))),
        ]);
        self.job(conn, "Benchmark", a).await
    }

    async fn get_memory_policy(&self) -> Result<HashMap<String, OwnedValue>, AiError> {
        self.read()?;
        let v = self.call("GetMemoryPolicy", Map::new()).await?;
        let map = v.as_object().cloned().unwrap_or_default();
        Ok(values::dict(
            &map,
            values::MEMORY_POLICY,
            &mut FdPool::default(),
        ))
    }

    async fn set_memory_policy(
        &self,
        changes: HashMap<String, OwnedValue>,
        revision: String,
    ) -> Result<HashMap<String, OwnedValue>, AiError> {
        self.write()?;
        short("revision", &revision)?;
        for (k, v) in &changes {
            if !["cap_mib", "gpu_cap_mib", "idle_unload_seconds"].contains(&k.as_str())
                || v.value_signature().to_string().as_str() != "u"
            {
                return Err(unsupported("unknown change").into());
            }
        }
        let a = args(&[
            ("changes", J::Object(values::map_to_json(&changes))),
            ("revision", json!(revision)),
        ]);
        let v = self.call("SetMemoryPolicy", a).await?;
        let map = v.as_object().cloned().unwrap_or_default();
        Ok(values::dict(
            &map,
            values::MEMORY_POLICY,
            &mut FdPool::default(),
        ))
    }

    /// Apps the person chose to always allow.
    async fn list_grants(&self) -> Result<Vec<HashMap<String, OwnedValue>>, AiError> {
        self.read()?;
        let rows: Vec<J> = self
            .0
            .core
            .grants
            .list()
            .into_iter()
            .map(|g| {
                json!({"app_id": g.app_id, "capability": g.capability,
                       "granted": g.granted, "last_used_unix": g.last_used_unix})
            })
            .collect();
        const GRANT: &Fields = &[
            ("app_id", values::Ty::S),
            ("capability", values::Ty::S),
            ("granted", values::Ty::B),
            ("last_used_unix", values::Ty::T),
        ];
        Ok(values::dicts(&J::Array(rows), GRANT))
    }

    async fn revoke_grant(&self, app_id: String, capability: String) -> Result<(), AiError> {
        self.write()?;
        if !crate::identity::valid_app_id(&app_id) {
            return Err(invalid("app_id").into());
        }
        let cap = if capability.is_empty() {
            None
        } else {
            Some(
                Capability::from_id(&capability)
                    .ok_or_else(|| unsupported("unknown capability"))?,
            )
        };
        let forgotten = self.0.core.grants.revoke(&app_id, cap);
        let n = self.0.core.cancel_app(&app_id, cap);
        log(&format!("revoked {app_id}: cancelled {n} requests"));
        if forgotten > 0 {
            self.0.core.notify_trusted(&["grants".to_owned()]).await;
        }
        Ok(())
    }

    async fn get_activity(&self) -> Result<Vec<HashMap<String, OwnedValue>>, AiError> {
        self.read()?;
        let rows: Vec<J> = lock(&self.0.core.activity)
            .iter()
            .map(|((app, title, cap), a)| {
                json!({
                    "app_id": app, "title": title, "capability": cap,
                    "requests": a.requests, "failures": a.failures, "last_unix": a.last_unix,
                })
            })
            .collect();
        const ACTIVITY: &Fields = &[
            ("app_id", values::Ty::S),
            ("title", values::Ty::S),
            ("capability", values::Ty::S),
            ("requests", values::Ty::U),
            ("failures", values::Ty::U),
            ("last_unix", values::Ty::T),
        ];
        Ok(values::dicts(&J::Array(rows), ACTIVITY))
    }

    /// A D-Bus signal of this interface.
    #[zbus(signal)]
    async fn changed(emitter: &SignalEmitter<'_>, what: &[String]) -> zbus::Result<()>;
}

struct JobShared {
    id: u64,
    state: Mutex<Option<(u32, HashMap<String, OwnedValue>)>>,
    core: Arc<Core>,
}

/// `dev.enzim.AI1.Control.Job` objects (channel-scoped).
pub struct JobObject(Arc<JobShared>);

#[zbus::interface(name = "dev.enzim.AI1.Control.Job")]
impl JobObject {
    async fn cancel(&self) {
        if lock(&self.0.state).is_none() {
            self.0.core.inference.cancel_control(self.0.id).await;
        }
    }

    async fn get_result(&self) -> Result<(u32, HashMap<String, OwnedValue>), AiError> {
        match &*lock(&self.0.state) {
            Some((c, r)) => Ok((*c, values::clone_results(r))),
            None => Err(AiError::Busy("retry_after_ms=500".into())),
        }
    }

    /// A D-Bus signal of this interface.
    #[zbus(signal)]
    async fn progress(emitter: &SignalEmitter<'_>, done: u64, total: u64) -> zbus::Result<()>;

    /// A D-Bus signal of this interface.
    #[zbus(signal)]
    async fn finished(
        emitter: &SignalEmitter<'_>,
        code: u32,
        results: &HashMap<String, OwnedValue>,
    ) -> zbus::Result<()>;
}

async fn drive_job(
    conn: Connection,
    shared: Arc<JobShared>,
    emitter: SignalEmitter<'static>,
    mut events: tokio::sync::mpsc::UnboundedReceiver<JobEvent>,
    path: OwnedObjectPath,
    mut closed: watch::Receiver<bool>,
) {
    const SCALE: f64 = 1_000_000.0;
    let (code, results) = loop {
        let event = tokio::select! {
            event = events.recv() => event,
            () = async { let _ = closed.wait_for(|closed| *closed).await; } => {
                shared.core.inference.cancel(shared.id).await;
                let _ = conn.object_server().remove::<JobObject, _>(&path).await;
                return;
            }
        };
        match event {
            Some(JobEvent::Progress(_, f)) if f.is_finite() && (0.0..=1.0).contains(&f) => {
                #[allow(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "0..=1e6"
                )]
                let done = (f * SCALE) as u64;
                let _ = JobObject::progress(&emitter, done, SCALE as u64).await;
            }
            Some(JobEvent::Progress(..) | JobEvent::PartialText(_)) => {}
            Some(JobEvent::Done(map, fds)) => {
                break (
                    0,
                    values::dict(&map, values::JOB_RESULT, &mut FdPool::new(fds)),
                );
            }
            Some(JobEvent::Failed(f)) if f.error == ErrorName::Cancelled => {
                break (1, HashMap::new());
            }
            Some(JobEvent::Failed(f)) => break (2, failure_results(&f)),
            None => break (2, failure_results(&Failure::internal("internal"))),
        }
    };
    *lock(&shared.state) = Some((code, values::clone_results(&results)));
    let _ = JobObject::finished(&emitter, code, &results).await;
    tokio::time::sleep(shared.core.config.linger).await;
    let _ = conn.object_server().remove::<JobObject, _>(&path).await;
}

/// Serves every interface at `/dev/enzim/AI1` on `conn`.
///
/// # Errors
/// Object server failure.
pub async fn serve(core: &Arc<Core>, conn: &Connection, channel: Channel) -> zbus::Result<()> {
    let ctx = Ctx {
        core: Arc::clone(core),
        channel,
    };
    let server = conn.object_server();
    server.at(OBJECT_PATH, Capabilities(ctx.clone())).await?;
    server.at(OBJECT_PATH, Ocr(ctx.clone())).await?;
    server.at(OBJECT_PATH, Embeddings(ctx.clone())).await?;
    server.at(OBJECT_PATH, Text(ctx.clone())).await?;
    server.at(OBJECT_PATH, Speech(ctx.clone())).await?;
    server.at(OBJECT_PATH, Chat(ctx.clone())).await?;
    server.at(OBJECT_PATH, Transcription(ctx.clone())).await?;
    server.at(OBJECT_PATH, Translation(ctx.clone())).await?;
    server.at(OBJECT_PATH, Vision(ctx.clone())).await?;
    server.at(OBJECT_PATH, Image(ctx.clone())).await?;
    server.at(OBJECT_PATH, Control(ctx)).await?;
    Ok(())
}

/// Registers every interface on a connection builder (trusted channels:
/// the objects exist before the peer can send its first call).
///
/// # Errors
/// Builder failure.
pub fn serve_builder<'a>(
    builder: zbus::connection::Builder<'a>,
    core: &Arc<Core>,
    channel: Channel,
) -> zbus::Result<zbus::connection::Builder<'a>> {
    let ctx = Ctx {
        core: Arc::clone(core),
        channel,
    };
    builder
        .serve_at(OBJECT_PATH, Capabilities(ctx.clone()))?
        .serve_at(OBJECT_PATH, Ocr(ctx.clone()))?
        .serve_at(OBJECT_PATH, Embeddings(ctx.clone()))?
        .serve_at(OBJECT_PATH, Text(ctx.clone()))?
        .serve_at(OBJECT_PATH, Speech(ctx.clone()))?
        .serve_at(OBJECT_PATH, Chat(ctx.clone()))?
        .serve_at(OBJECT_PATH, Transcription(ctx.clone()))?
        .serve_at(OBJECT_PATH, Translation(ctx.clone()))?
        .serve_at(OBJECT_PATH, Vision(ctx.clone()))?
        .serve_at(OBJECT_PATH, Image(ctx.clone()))?
        .serve_at(OBJECT_PATH, Control(ctx))
}

/// Cancels a caller's requests when its unique name leaves the bus.
///
/// # Errors
/// Subscription failure.
pub async fn watch_bus(core: Arc<Core>, conn: Connection) -> zbus::Result<()> {
    use futures_lite::StreamExt as _;
    let dbus = fdo::DBusProxy::new(&conn).await?;
    let mut stream = dbus.receive_name_owner_changed().await?;
    tokio::spawn(async move {
        while let Some(signal) = stream.next().await {
            let Ok(args) = signal.args() else { continue };
            let name = args.name().as_str();
            if name.starts_with(':') && args.new_owner().is_none() {
                core.owner_left(&conn, name).await;
            }
        }
    });
    Ok(())
}

/// Forwards inference `Changed` notifications to Settings and apps.
pub fn forward_changes(core: Arc<Core>, bus: Connection) {
    let mut rx = core.inference.subscribe_changed();
    tokio::spawn(async move {
        loop {
            let what = match rx.recv().await {
                Ok(w) => w,
                Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {
                    vec![
                        "services".into(),
                        "models".into(),
                        "memory".into(),
                        "capabilities".into(),
                    ]
                }
                Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
            };
            if what
                .iter()
                .any(|w| ["capabilities", "services", "models"].contains(&w.as_str()))
                && let Ok(e) = SignalEmitter::new(&bus, OBJECT_PATH)
            {
                let _ = Capabilities::capabilities_changed(&e).await;
            }
            let documented: Vec<String> = what
                .into_iter()
                .filter(|w| ["services", "models", "memory", "grants"].contains(&w.as_str()))
                .collect();
            if documented.is_empty() {
                continue;
            }
            core.notify_trusted(&documented).await;
        }
    });
}
