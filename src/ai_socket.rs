// SPDX-License-Identifier: MIT
//! The broker-facing socket: `<runtime dir>/ai.sock`, beside `service.sock`.
//!
//! Only a peer with our UID whose executable is the installed broker
//! (compared by device and inode) is accepted. The first frame in each
//! direction is `Hello`; then the broker sends `Submit`, `Cancel`,
//! `KeepWarm` and `Control`, and receives `Progress`, exactly one
//! `Done`/`Failed` per job, `ControlReply` and `Changed`.
use crate::scheduler::Scheduler;
use enzimos_ai_ipc::{AsyncChannel, ErrorName, Failure, Frame, Message, PROTOCOL_VERSION, Role};
use std::{
    collections::BTreeMap,
    os::unix::fs::MetadataExt,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};
use tokio::{
    net::{UnixListener, UnixStream},
    sync::{mpsc, watch},
};

/// The installed broker.
pub const BROKER_EXE: &str = "/usr/lib/enzimos-ai/enzimos-ai-broker";
/// Concurrent broker connections (one in normal operation, one reconnecting).
const MAX_CONNECTIONS: usize = 2;
/// Jobs in flight on one connection; the broker's own quotas are far lower.
const MAX_JOBS: usize = 64;
const HELLO_TIMEOUT: Duration = Duration::from_secs(5);

/// Who may connect.
#[derive(Debug, Clone)]
pub struct Peers {
    /// The broker executable; `ENZIMOS_AI_BROKER_EXE` overrides it for
    /// development and tests.
    pub broker_exe: PathBuf,
    /// The broker's systemd user unit, checked when `/proc/PID/exe` is
    /// hidden; `ENZIMOS_AI_BROKER_UNIT` overrides it.
    pub broker_unit: String,
}

/// The installed broker unit.
pub const BROKER_UNIT: &str = "enzimos-ai-broker.service";

impl Default for Peers {
    fn default() -> Self {
        Self {
            broker_exe: std::env::var_os("ENZIMOS_AI_BROKER_EXE")
                .map_or_else(|| PathBuf::from(BROKER_EXE), PathBuf::from),
            broker_unit: std::env::var("ENZIMOS_AI_BROKER_UNIT")
                .unwrap_or_else(|_| BROKER_UNIT.to_owned()),
        }
    }
}

/// Whether a `/proc/PID/cgroup` body places the process directly in the
/// user manager's `unit` (cgroup v2 only).
fn in_unit(cgroup: &str, unit: &str) -> bool {
    let mut lines = cgroup.lines();
    let (Some(line), None) = (lines.next(), lines.next()) else {
        return false;
    };
    line.strip_prefix("0::")
        .is_some_and(|path| path.contains("/user@") && path.rsplit('/').next() == Some(unit))
}

/// Same UID and the broker executable (device and inode of `/proc/PID/exe`).
///
/// The pid comes from `SO_PEERCRED`, taken at connect time; a peer that
/// exits and is replaced by another process with the same pid before this
/// check is a residual race that `SO_PEERPIDFD` (Linux 6.5) will close.
#[allow(unsafe_code, reason = "Linux syscall ABI (getuid).")]
fn admitted(stream: &UnixStream, peers: &Peers) -> Result<(), &'static str> {
    let cred = stream.peer_cred().map_err(|_| "peer credentials")?;
    // SAFETY: getuid has no preconditions.
    if cred.uid() != unsafe { libc::getuid() } {
        return Err("peer UID refused");
    }
    let pid = cred.pid().ok_or("peer pid unknown")?;
    match std::fs::metadata(format!("/proc/{pid}/exe")) {
        Ok(exe) => {
            let expected =
                std::fs::metadata(&peers.broker_exe).map_err(|_| "broker not installed")?;
            if exe.dev() != expected.dev() || exe.ino() != expected.ino() {
                return Err("peer is not the broker");
            }
            Ok(())
        }
        // The installed unit's sandboxing (ProtectSystem, PrivateTmp, …)
        // puts a user unit in its own user namespace, where processes of
        // the parent namespace hide /proc/PID/exe. Their cgroup stays
        // readable: require the broker's own unit. A same-UID process could
        // defeat either check (ptrace or cgroup migration); both only keep
        // the broker as the one front door, as in the threat model.
        Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => {
            let cgroup = std::fs::read_to_string(format!("/proc/{pid}/cgroup"))
                .map_err(|_| "peer cgroup")?;
            if in_unit(&cgroup, &peers.broker_unit) {
                Ok(())
            } else {
                Err("peer is not in the broker unit")
            }
        }
        Err(_) => Err("peer executable"),
    }
}

/// Accepts broker connections forever.
pub async fn serve(listener: UnixListener, scheduler: Arc<Scheduler>, peers: Peers) {
    let connections = Arc::new(AtomicUsize::new(0));
    loop {
        let Ok((stream, _)) = listener.accept().await else {
            tokio::time::sleep(Duration::from_millis(100)).await;
            continue;
        };
        if let Err(reason) = admitted(&stream, &peers) {
            eprintln!("inference: ai.sock: {reason}");
            continue;
        }
        if connections.fetch_add(1, Ordering::SeqCst) >= MAX_CONNECTIONS {
            connections.fetch_sub(1, Ordering::SeqCst);
            eprintln!("inference: ai.sock: too many connections");
            continue;
        }
        let scheduler = Arc::clone(&scheduler);
        let connections = Arc::clone(&connections);
        tokio::spawn(async move {
            connection(stream, scheduler).await;
            connections.fetch_sub(1, Ordering::SeqCst);
        });
    }
}

enum ControlJob {
    Install(String, bool, bool),
    Benchmark(crate::scheduler::benchmark::Benchmark),
}

/// Serves one connection until it closes; cancels its jobs then.
pub async fn connection(stream: UnixStream, scheduler: Arc<Scheduler>) {
    let channel = Arc::new(AsyncChannel::new(stream));
    match tokio::time::timeout(HELLO_TIMEOUT, channel.recv()).await {
        Ok(Ok(Frame {
            message:
                Message::Hello {
                    role: Role::Broker,
                    version: PROTOCOL_VERSION,
                },
            ..
        })) => {}
        _ => return,
    }
    let (out, mut outgoing) = mpsc::unbounded_channel::<Frame>();
    let writer = Arc::clone(&channel);
    let writer = tokio::spawn(async move {
        while let Some(frame) = outgoing.recv().await {
            if writer.send(frame).await.is_err() {
                break;
            }
        }
    });
    let _ = out.send(Frame::new(Message::Hello {
        role: Role::Inference,
        version: PROTOCOL_VERSION,
    }));
    let mut changes = scheduler.subscribe();
    let changes_out = out.clone();
    let changes = tokio::spawn(async move {
        while let Ok(what) = changes.recv().await {
            if changes_out
                .send(Frame::new(Message::Changed { what }))
                .is_err()
            {
                break;
            }
        }
    });
    // Job id → its cancel switch. A finished job removes itself.
    let jobs: Arc<std::sync::Mutex<BTreeMap<u64, watch::Sender<bool>>>> = Arc::default();
    let jobs_lock = |jobs: &std::sync::Mutex<BTreeMap<u64, watch::Sender<bool>>>| {
        jobs.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    };
    loop {
        let Ok(Frame { message, fds }) = channel.recv().await else {
            break;
        };
        match message {
            Message::Submit(job) => {
                let id = job.id;
                let duplicate = jobs
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .contains_key(&id);
                if duplicate || jobs_lock(&jobs) >= MAX_JOBS {
                    let failure = if duplicate {
                        Failure::new(ErrorName::InvalidInput, "duplicate job id")
                    } else {
                        Failure::busy("too many jobs", 1000)
                    };
                    let _ = out.send(Frame::new(Message::Failed { id, failure }));
                    continue;
                }
                let (cancel, cancelled) = watch::channel(false);
                jobs.lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .insert(id, cancel);
                let (scheduler, out, jobs) =
                    (Arc::clone(&scheduler), out.clone(), Arc::clone(&jobs));
                tokio::spawn(async move {
                    scheduler.run(job, fds, cancelled, out).await;
                    jobs.lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .remove(&id);
                });
            }
            Message::Cancel { id } => {
                if let Some(c) = jobs
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .get(&id)
                {
                    let _ = c.send(true);
                }
            }
            Message::KeepWarm {
                caller,
                capability,
                seconds,
            } => scheduler.keep_warm(caller, &capability, seconds),
            Message::Control { id, method, args }
                if matches!(method.as_str(), "InstallModel" | "Benchmark") =>
            {
                let duplicate = jobs
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .contains_key(&id);
                let parsed = if duplicate {
                    Err(Failure::new(ErrorName::InvalidInput, "duplicate job id"))
                } else if jobs_lock(&jobs) >= MAX_JOBS {
                    Err(Failure::busy("too many jobs", 1000))
                } else if method == "Benchmark" {
                    scheduler.benchmark_args(&args).map(ControlJob::Benchmark)
                } else {
                    crate::scheduler::model_jobs::install_args(&args).map(
                        |(model, select, allow_metered)| {
                            ControlJob::Install(model, select, allow_metered)
                        },
                    )
                };
                let job = match parsed {
                    Ok(parsed) => parsed,
                    Err(failure) => {
                        let _ = out.send(Frame::new(Message::ControlReply {
                            id,
                            ok: None,
                            failure: Some(failure),
                        }));
                        continue;
                    }
                };
                let (cancel, cancelled) = watch::channel(false);
                jobs.lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .insert(id, cancel);
                let _ = out.send(Frame::new(Message::ControlReply {
                    id,
                    ok: Some(serde_json::json!({})),
                    failure: None,
                }));
                let (scheduler, out, jobs) =
                    (Arc::clone(&scheduler), out.clone(), Arc::clone(&jobs));
                tokio::spawn(async move {
                    match job {
                        ControlJob::Benchmark(benchmark) => {
                            scheduler.benchmark_job(id, benchmark, cancelled, out).await
                        }
                        ControlJob::Install(model, select, allow_metered) => {
                            scheduler
                                .install_job(id, model, select, allow_metered, cancelled, out)
                                .await
                        }
                    }
                    jobs.lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .remove(&id);
                });
            }
            Message::Control { id, method, args } => {
                let (scheduler, out) = (Arc::clone(&scheduler), out.clone());
                tokio::spawn(async move {
                    let reply = match scheduler.control(&method, &args).await {
                        Ok(ok) => Message::ControlReply {
                            id,
                            ok: Some(ok),
                            failure: None,
                        },
                        Err(failure) => Message::ControlReply {
                            id,
                            ok: None,
                            failure: Some(failure),
                        },
                    };
                    let _ = out.send(Frame::new(reply));
                });
            }
            // Anything else is out of protocol for a broker.
            _ => break,
        }
    }
    for cancel in jobs
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .values()
    {
        let _ = cancel.send(true);
    }
    changes.abort();
    drop(out);
    let _ = writer.await;
}

/// Binds `ai.sock` next to the HTTP socket (same private directory).
///
/// # Errors
/// The directory is not private or the socket exists.
pub fn bind(path: &Path) -> Result<UnixListener, String> {
    crate::supervisor::bind(path)
}

#[cfg(test)]
mod tests {
    use super::in_unit;

    #[test]
    fn broker_unit_membership() {
        let unit = "enzimos-ai-broker.service";
        let ok = "0::/user.slice/user-1000.slice/user@1000.service/app.slice/enzimos-ai-broker.service\n";
        assert!(in_unit(ok, unit));
        for bad in [
            "0::/user.slice/user-1000.slice/user@1000.service/app.slice/other.service\n",
            "0::/user.slice/user-1000.slice/user@1000.service/app.slice/enzimos-ai-broker.service/sub\n",
            "0::/system.slice/enzimos-ai-broker.service\n",
            "1:name=x:/\n0::/user.slice/user@1000.service/app.slice/enzimos-ai-broker.service\n",
            "",
        ] {
            assert!(!in_unit(bad, unit), "{bad}");
        }
    }
}
