// SPDX-License-Identifier: MIT
//! The persistent connection to enzimos-inference over `ai.sock`.
//!
//! One connection carries every job. A reader task routes `Progress`,
//! `Done` and `Failed` by job id and `ControlReply` by correlation id. When
//! the connection breaks, every job in flight fails with `Internal` and the
//! next call reconnects. An unreachable service is `Busy` with a retry hint.
use crate::quota::inference_unavailable;
use enzimos_ai_ipc::{
    AsyncChannel, Caller, ErrorName, Failure, Frame, Job, Message, PROTOCOL_VERSION, Phase, Role,
};
use serde_json::{Map, Value};
use std::collections::HashMap;
use std::os::fd::OwnedFd;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::{broadcast, mpsc, oneshot};

const CONNECT_TIMEOUT: Duration = Duration::from_secs(3);
const CONTROL_TIMEOUT: Duration = Duration::from_secs(30);

/// What a job reports.
#[derive(Debug)]
pub enum JobEvent {
    /// Progress.
    Progress(Phase, f64),
    /// Generated text so far.
    PartialText(String),
    /// Success; `h` keys index the descriptors.
    Done(Map<String, Value>, Vec<OwnedFd>),
    /// Failure.
    Failed(Failure),
}

type ControlReply = Result<(Value, Vec<OwnedFd>), Failure>;

struct Conn {
    chan: AsyncChannel,
    send: tokio::sync::Mutex<()>,
    jobs: Mutex<HashMap<u64, mpsc::UnboundedSender<JobEvent>>>,
    controls: Mutex<HashMap<u64, oneshot::Sender<ControlReply>>>,
    dead: AtomicBool,
    disconnected: tokio::sync::Notify,
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn lost() -> Failure {
    Failure {
        message: "the local AI service stopped".into(),
        ..Failure::internal("internal")
    }
}

impl Conn {
    async fn send(&self, frame: Frame) -> Result<(), enzimos_ai_ipc::Error> {
        let _guard = self.send.lock().await;
        self.chan.send(frame).await
    }

    fn fail_all(&self) {
        self.dead.store(true, Ordering::SeqCst);
        self.disconnected.notify_one();
        for (_, tx) in lock(&self.jobs).drain() {
            let _ = tx.send(JobEvent::Failed(lost()));
        }
        for (_, tx) in lock(&self.controls).drain() {
            let _ = tx.send(Err(lost()));
        }
    }

    fn dispatch(&self, frame: Frame, changed: &broadcast::Sender<Vec<String>>) {
        match frame.message {
            Message::Progress {
                id,
                phase,
                fraction,
            } => {
                if let Some(tx) = lock(&self.jobs).get(&id) {
                    let _ = tx.send(JobEvent::Progress(phase, fraction));
                }
            }
            Message::PartialText { id, text } => {
                if text.len() <= enzimos_ai_ipc::MAX_TRANSFORM_OUTPUT
                    && let Some(tx) = lock(&self.jobs).get(&id)
                {
                    let _ = tx.send(JobEvent::PartialText(text));
                }
            }
            Message::Done { id, result } => {
                if let Some(tx) = lock(&self.jobs).remove(&id) {
                    let _ = tx.send(JobEvent::Done(result, frame.fds));
                }
            }
            Message::Failed { id, failure } => {
                if let Some(tx) = lock(&self.jobs).remove(&id) {
                    let _ = tx.send(JobEvent::Failed(failure));
                }
            }
            Message::ControlReply { id, ok, failure } => {
                if let Some(tx) = lock(&self.controls).remove(&id) {
                    let reply = match (ok, failure) {
                        (_, Some(f)) => Err(f),
                        (Some(v), None) => Ok((v, frame.fds)),
                        (None, None) => Ok((Value::Null, frame.fds)),
                    };
                    let _ = tx.send(reply);
                }
            }
            Message::Changed { what } => {
                let _ = changed.send(what);
            }
            _ => {}
        }
    }
}

/// The inference client.
pub struct Inference {
    path: PathBuf,
    conn: tokio::sync::Mutex<Option<Arc<Conn>>>,
    // Set after an unavailable inference service has been logged; the
    // background reconnect loop would otherwise log every few seconds.
    unavailable_logged: std::sync::atomic::AtomicBool,
    changed: broadcast::Sender<Vec<String>>,
    next: AtomicU64,
}

impl Inference {
    /// A client for the socket at `path`. Connects on first use.
    pub fn new(path: PathBuf) -> Arc<Self> {
        Arc::new(Self {
            path,
            conn: tokio::sync::Mutex::new(None),
            unavailable_logged: std::sync::atomic::AtomicBool::new(false),
            changed: broadcast::channel(16).0,
            next: AtomicU64::new(1),
        })
    }

    /// A fresh id for jobs and control calls.
    pub fn next_id(&self) -> u64 {
        self.next.fetch_add(1, Ordering::Relaxed)
    }

    /// `Changed` notifications from inference.
    pub fn subscribe_changed(&self) -> broadcast::Receiver<Vec<String>> {
        self.changed.subscribe()
    }

    /// Whether a live connection exists.
    pub async fn connected(&self) -> bool {
        self.conn
            .lock()
            .await
            .as_ref()
            .is_some_and(|c| !c.dead.load(Ordering::SeqCst))
    }

    async fn connection(&self) -> Result<Arc<Conn>, Failure> {
        let mut slot = self.conn.lock().await;
        if let Some(c) = slot.as_ref()
            && !c.dead.load(Ordering::SeqCst)
        {
            return Ok(Arc::clone(c));
        }
        *slot = None;
        let conn = tokio::time::timeout(CONNECT_TIMEOUT, self.connect())
            .await
            .map_err(|_| inference_unavailable())?
            .map_err(|e| {
                if !self.unavailable_logged.swap(true, Ordering::SeqCst) {
                    crate::log(&format!("inference connection failed: {e}"));
                }
                inference_unavailable()
            })?;
        self.unavailable_logged.store(false, Ordering::SeqCst);
        *slot = Some(Arc::clone(&conn));
        Ok(conn)
    }

    async fn connect(&self) -> Result<Arc<Conn>, enzimos_ai_ipc::Error> {
        let stream = tokio::net::UnixStream::connect(&self.path).await?;
        let chan = AsyncChannel::new(stream);
        chan.send(Frame::new(Message::Hello {
            role: Role::Broker,
            version: PROTOCOL_VERSION,
        }))
        .await?;
        match chan.recv().await?.message {
            Message::Hello {
                role: Role::Inference,
                version: PROTOCOL_VERSION,
            } => {}
            other => {
                return Err(enzimos_ai_ipc::Error::Protocol(format!(
                    "unexpected hello {other:?}"
                )));
            }
        }
        let conn = Arc::new(Conn {
            chan,
            send: tokio::sync::Mutex::new(()),
            jobs: Mutex::new(HashMap::new()),
            controls: Mutex::new(HashMap::new()),
            dead: AtomicBool::new(false),
            disconnected: tokio::sync::Notify::new(),
        });
        let reader = Arc::clone(&conn);
        let changed = self.changed.clone();
        tokio::spawn(async move {
            loop {
                match reader.chan.recv().await {
                    Ok(frame) => reader.dispatch(frame, &changed),
                    Err(e) => {
                        crate::log(&format!("inference connection closed: {e}"));
                        reader.fail_all();
                        let _ = changed.send(vec!["capabilities".into(), "services".into()]);
                        break;
                    }
                }
            }
        });
        crate::log("connected to inference");
        let _ = self
            .changed
            .send(vec!["capabilities".into(), "services".into()]);
        Ok(conn)
    }

    /// Keeps trying to connect in the background so `Changed` flows.
    pub async fn maintain(self: Arc<Self>) {
        loop {
            let retry = tokio::time::Instant::now() + Duration::from_secs(5);
            if let Ok(conn) = self.connection().await {
                // A stored permit also covers a disconnect during the handshake.
                conn.disconnected.notified().await;
            }
            // Bound retries even when the peer repeatedly accepts and closes.
            tokio::time::sleep_until(retry).await;
        }
    }

    /// Submits a job with its descriptors; events arrive on the receiver.
    ///
    /// # Errors
    /// `Busy` when inference is unreachable.
    pub async fn submit(
        &self,
        job: Job,
        fds: Vec<OwnedFd>,
    ) -> Result<mpsc::UnboundedReceiver<JobEvent>, Failure> {
        let conn = self.connection().await?;
        let (tx, rx) = mpsc::unbounded_channel();
        let id = job.id;
        lock(&conn.jobs).insert(id, tx);
        if conn
            .send(Frame::with_fds(Message::Submit(job), fds))
            .await
            .is_err()
        {
            lock(&conn.jobs).remove(&id);
            conn.fail_all();
            return Err(inference_unavailable());
        }
        Ok(rx)
    }

    /// Cancels a job. Best effort and idempotent.
    pub async fn cancel(&self, id: u64) {
        self.send_cancel(id, true).await;
    }

    pub(crate) async fn cancel_control(&self, id: u64) {
        self.send_cancel(id, false).await;
    }

    async fn send_cancel(&self, id: u64, detach: bool) {
        let conn = self.conn.lock().await.clone();
        if let Some(conn) = conn {
            if detach {
                lock(&conn.jobs).remove(&id);
            }
            let _ = conn.send(Frame::new(Message::Cancel { id })).await;
        }
    }

    /// Forwards a keep-warm hint. Best effort.
    pub async fn keep_warm(&self, caller: Caller, capability: &str, seconds: u32) {
        if let Ok(conn) = self.connection().await {
            let _ = conn
                .send(Frame::new(Message::KeepWarm {
                    caller,
                    capability: capability.to_owned(),
                    seconds,
                }))
                .await;
        }
    }

    /// A control or discovery call.
    ///
    /// # Errors
    /// The reply's failure, `Busy` when unreachable, `Internal` on timeout.
    pub async fn control(
        &self,
        method: &str,
        args: Map<String, Value>,
        fds: Vec<OwnedFd>,
    ) -> Result<(Value, Vec<OwnedFd>), Failure> {
        self.control_with_events(method, args, fds, false)
            .await
            .map(|(v, fds, _)| (v, fds))
    }

    /// A control call that starts a job (InstallModel, Benchmark): its id
    /// then also carries `Progress` and one `Done` or `Failed`.
    ///
    /// # Errors
    /// As [`Inference::control`].
    pub async fn control_job(
        &self,
        method: &str,
        args: Map<String, Value>,
    ) -> Result<(Value, u64, mpsc::UnboundedReceiver<JobEvent>), Failure> {
        let (v, _, events) = self
            .control_with_events(method, args, Vec::new(), true)
            .await?;
        let (id, rx) = events.ok_or_else(|| Failure::internal("internal"))?;
        Ok((v, id, rx))
    }

    #[allow(clippy::type_complexity, reason = "private helper")]
    async fn control_with_events(
        &self,
        method: &str,
        args: Map<String, Value>,
        fds: Vec<OwnedFd>,
        job: bool,
    ) -> Result<
        (
            Value,
            Vec<OwnedFd>,
            Option<(u64, mpsc::UnboundedReceiver<JobEvent>)>,
        ),
        Failure,
    > {
        let conn = self.connection().await?;
        let id = self.next_id();
        let (tx, rx) = oneshot::channel();
        lock(&conn.controls).insert(id, tx);
        let events = job.then(|| {
            let (etx, erx) = mpsc::unbounded_channel();
            lock(&conn.jobs).insert(id, etx);
            (id, erx)
        });
        let frame = Frame::with_fds(
            Message::Control {
                id,
                method: method.to_owned(),
                args,
            },
            fds,
        );
        if conn.send(frame).await.is_err() {
            conn.fail_all();
            return Err(inference_unavailable());
        }
        let reply = tokio::time::timeout(CONTROL_TIMEOUT, rx).await;
        let cleanup = || {
            lock(&conn.controls).remove(&id);
            lock(&conn.jobs).remove(&id);
        };
        match reply {
            Ok(Ok(Ok((v, fds)))) => Ok((v, fds, events)),
            Ok(Ok(Err(f))) => {
                cleanup();
                Err(f)
            }
            Ok(Err(_)) => {
                cleanup();
                Err(lost())
            }
            Err(_) => {
                cleanup();
                Err(Failure {
                    message: "the local AI service did not answer".into(),
                    ..Failure::internal("timeout")
                })
            }
        }
    }
}

/// Whether a failure says the method is not implemented by inference.
pub fn is_unsupported(f: &Failure) -> bool {
    f.error == ErrorName::Unsupported
}
