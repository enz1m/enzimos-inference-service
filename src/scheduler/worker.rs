// SPDX-License-Identifier: MIT
//! One worker process: spawn with a socketpair on fd 3, handshake, load,
//! and classify how it ended.
use super::{cgroup::Leaf, profiles::Model};
use enzimos_ai_ipc::{
    AsyncChannel, Error as IpcError, Frame, Message, ModelFile, PROTOCOL_VERSION, Role,
};
use std::{
    os::{
        fd::{AsRawFd, OwnedFd},
        unix::{net::UnixStream, process::ExitStatusExt},
    },
    path::PathBuf,
    process::Stdio,
    sync::Arc,
    time::Duration,
};
use tokio::{process::Child, sync::mpsc};

/// How long a worker may take to say Hello.
const HELLO_TIMEOUT: Duration = Duration::from_secs(10);
/// How long a model may take to load.
pub const LOAD_TIMEOUT: Duration = Duration::from_secs(120);
/// How long a worker may take to exit after `Shutdown`.
const SHUTDOWN_GRACE: Duration = Duration::from_secs(2);

/// How to start a worker.
pub struct Spawn {
    /// Worker host executable.
    pub exe: PathBuf,
    /// CPUs it may run on.
    pub cpus: Vec<u32>,
    /// Extra environment (tests).
    pub env: Vec<(String, String)>,
    /// Its cgroup leaf, when delegated.
    pub leaf: Option<Leaf>,
    /// Effective OpenVINO preference for this lane.
    pub onnx_devices: String,
}

/// A live worker.
pub struct Worker {
    child: Child,
    /// Process id.
    pub pid: u32,
    channel: Arc<AsyncChannel>,
    /// Frames from the worker; an `Err` or a closed channel means it is gone.
    pub frames: mpsc::Receiver<Result<Frame, IpcError>>,
    /// Its cgroup leaf.
    pub leaf: Option<Leaf>,
    /// Effective OpenVINO preference for this lane.
    pub onnx_devices: String,
    oom_baseline: u64,
    killed_by_us: bool,
}

/// Why a worker ended without answering.
pub const CRASHED: &str = "worker-crashed";
/// The worker was killed for memory.
pub const OUT_OF_MEMORY: &str = "worker-out-of-memory";

/// Classifies an unexpected worker exit: an `oom_kill` in its leaf, or a
/// SIGKILL or SIGTERM we did not send (kernel OOM killer, systemd-oomd,
/// earlyoom, which starts with SIGTERM), is out of memory; anything else is
/// a crash.
pub fn classify(
    status: Option<std::process::ExitStatus>,
    oom_kills: u64,
    killed_by_us: bool,
) -> &'static str {
    if oom_kills > 0 {
        return OUT_OF_MEMORY;
    }
    match status.and_then(|s| s.signal()) {
        Some(libc::SIGKILL | libc::SIGTERM) if !killed_by_us => OUT_OF_MEMORY,
        _ => CRASHED,
    }
}

/// Runs in the child between fork and exec. Only async-signal-safe calls.
/// `harden` runs after it and sets `oom_score_adj` 1000.
#[allow(unsafe_code, reason = "Linux syscall ABI (dup2, fcntl, write).")]
fn child_setup(fd: i32, procs: Option<i32>) -> std::io::Result<()> {
    // SAFETY: plain syscalls on descriptors inherited across fork; no allocation.
    unsafe {
        // Join the cgroup before dup2 can replace its descriptor.
        if let Some(procs) = procs {
            super::cgroup::join_child(procs)?;
        }
        if fd == 3 {
            let flags = libc::fcntl(3, libc::F_GETFD);
            libc::fcntl(3, libc::F_SETFD, flags & !libc::FD_CLOEXEC);
        } else if libc::dup2(fd, 3) != 3 {
            return Err(std::io::Error::last_os_error());
        }
    }
    Ok(())
}

impl Worker {
    /// Starts the worker and completes the Hello exchange.
    ///
    /// # Errors
    /// Spawn, handshake or protocol failure.
    #[allow(unsafe_code, reason = "Fork-child setup must run before exec.")]
    pub async fn start(spawn: Spawn) -> Result<Self, String> {
        let (ours, theirs) = UnixStream::pair().map_err(|e| e.to_string())?;
        let procs = match &spawn.leaf {
            Some(leaf) => Some(leaf.procs().map_err(|e| format!("worker cgroup: {e}"))?),
            None => None,
        };
        let oom_baseline = spawn.leaf.as_ref().map_or(0, Leaf::oom_kills);
        if let Some(leaf) = &spawn.leaf {
            leaf.reset_peak();
        }
        let mut command = tokio::process::Command::new(&spawn.exe);
        command
            .env_clear()
            .envs(spawn.env.iter().map(|(k, v)| (k, v)))
            .env("ENZIMOS_AI_ONNX_DEVICES", &spawn.onnx_devices)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::inherit())
            .kill_on_drop(true);
        let fd = theirs.as_raw_fd();
        let procs_fd = procs.as_ref().map(AsRawFd::as_raw_fd);
        let mut harden = crate::supervisor::harden(
            spawn.cpus.clone(),
            // SAFETY: getpid has no preconditions.
            unsafe { libc::getpid() },
        );
        // SAFETY: child_setup and harden only make async-signal-safe syscalls.
        unsafe {
            command.pre_exec(move || {
                child_setup(fd, procs_fd)?;
                harden()
            });
        }
        let child = command.spawn().map_err(|e| format!("worker spawn: {e}"))?;
        drop(theirs);
        drop(procs);
        let pid = child.id().unwrap_or(0);
        ours.set_nonblocking(true).map_err(|e| e.to_string())?;
        let stream = tokio::net::UnixStream::from_std(ours).map_err(|e| e.to_string())?;
        let channel = Arc::new(AsyncChannel::new(stream));
        let (tx, frames) = mpsc::channel(16);
        let reader = Arc::clone(&channel);
        tokio::spawn(async move {
            loop {
                let frame = reader.recv().await;
                let end = frame.is_err();
                if tx.send(frame).await.is_err() || end {
                    break;
                }
            }
        });
        let mut worker = Self {
            child,
            pid,
            channel,
            frames,
            leaf: spawn.leaf,
            onnx_devices: spawn.onnx_devices,
            oom_baseline,
            killed_by_us: false,
        };
        worker
            .send(Frame::new(Message::Hello {
                role: Role::Inference,
                version: PROTOCOL_VERSION,
            }))
            .await?;
        match tokio::time::timeout(HELLO_TIMEOUT, worker.frames.recv()).await {
            Ok(Some(Ok(Frame {
                message:
                    Message::Hello {
                        role: Role::Worker,
                        version: PROTOCOL_VERSION,
                    },
                ..
            }))) => Ok(worker),
            _ => {
                worker.kill().await;
                Err("worker handshake failed".into())
            }
        }
    }

    /// Sends one frame.
    ///
    /// # Errors
    /// The worker is gone.
    pub async fn send(&self, frame: Frame) -> Result<(), String> {
        self.channel.send(frame).await.map_err(|e| e.to_string())
    }

    /// Opens the model files read-only and sends `Load`; waits for `Loaded`.
    /// Returns the resident size the worker reported, in MiB.
    ///
    /// # Errors
    /// The `Internal` reason or `not-installed`.
    pub async fn load(&mut self, model: &Model) -> Result<u64, &'static str> {
        let mut fds: Vec<OwnedFd> = Vec::new();
        let mut files = Vec::new();
        for (index, file) in model.files.iter().enumerate() {
            let Ok(handle) = std::fs::File::open(&file.path) else {
                return Err("not-installed");
            };
            if let (Some(bytes), Ok(m)) = (file.bytes, handle.metadata())
                && m.len() != bytes
            {
                return Err("not-installed");
            }
            fds.push(handle.into());
            files.push(ModelFile {
                role: file.role.clone(),
                fd: index as u32,
                sha256: file.sha256.clone(),
            });
        }
        let load = Message::Load {
            model: model.id.clone(),
            profile: model.profile.clone(),
            files,
            threads: model.threads,
        };
        if self.send(Frame::with_fds(load, fds)).await.is_err() {
            return Err(self.ended().await);
        }
        match tokio::time::timeout(LOAD_TIMEOUT, self.frames.recv()).await {
            Ok(Some(Ok(Frame {
                message: Message::Loaded { rss_kib },
                ..
            }))) => Ok(rss_kib / 1024),
            Ok(Some(Ok(Frame {
                message: Message::Failed { failure, .. },
                ..
            }))) => {
                self.kill().await;
                Err(if failure.reason.as_deref() == Some(OUT_OF_MEMORY) {
                    OUT_OF_MEMORY
                } else {
                    "model-load-failed"
                })
            }
            Ok(Some(Ok(_))) => {
                self.kill().await;
                Err(CRASHED)
            }
            Ok(_) => Err(self.ended().await),
            Err(_) => {
                self.kill().await;
                Err("timeout")
            }
        }
    }

    /// Waits for an exit we did not ask for and classifies it.
    pub async fn ended(&mut self) -> &'static str {
        let status = tokio::time::timeout(Duration::from_secs(2), self.child.wait())
            .await
            .ok()
            .and_then(Result::ok);
        if status.is_none() {
            // Closed its socket but kept running: not usable.
            self.kill().await;
        }
        let kills = self
            .leaf
            .as_ref()
            .map_or(0, |l| l.oom_kills().saturating_sub(self.oom_baseline));
        classify(status, kills, self.killed_by_us)
    }

    /// SIGKILL and reap.
    pub async fn kill(&mut self) {
        self.killed_by_us = true;
        let _ = self.child.kill().await;
        self.cleanup();
    }

    /// Asks for a clean exit, then kills after a short grace.
    pub async fn shutdown(mut self) {
        let _ = self.send(Frame::new(Message::Shutdown)).await;
        if tokio::time::timeout(SHUTDOWN_GRACE, self.child.wait())
            .await
            .is_err()
        {
            self.kill().await;
        }
        self.cleanup();
    }

    /// Whether the process is still running and its socket open.
    pub fn alive(&mut self) -> bool {
        !self.frames.is_closed() && matches!(self.child.try_wait(), Ok(None))
    }

    /// Peak memory: the leaf's `memory.peak`, else the process's `VmHWM`.
    pub fn peak_mib(&self) -> Option<u64> {
        self.leaf
            .as_ref()
            .and_then(Leaf::peak_mib)
            .or_else(|| status_kib(self.pid, "VmHWM:").map(|k| k / 1024))
    }

    /// Resident memory now: the leaf's `memory.current`, else `VmRSS`.
    pub fn resident_mib(&self) -> Option<u64> {
        self.leaf
            .as_ref()
            .and_then(Leaf::current_mib)
            .or_else(|| status_kib(self.pid, "VmRSS:").map(|k| k / 1024))
    }

    fn cleanup(&self) {
        if let Some(leaf) = &self.leaf {
            leaf.remove();
        }
    }
}

fn status_kib(pid: u32, key: &str) -> Option<u64> {
    std::fs::read_to_string(format!("/proc/{pid}/status"))
        .ok()?
        .lines()
        .find_map(|l| l.strip_prefix(key))?
        .split_whitespace()
        .next()?
        .parse()
        .ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::ExitStatus;

    #[test]
    fn exit_classification() {
        let killed = ExitStatus::from_raw(libc::SIGKILL);
        let segv = ExitStatus::from_raw(libc::SIGSEGV);
        let exit1 = ExitStatus::from_raw(1 << 8);
        assert_eq!(classify(Some(killed), 0, false), OUT_OF_MEMORY);
        assert_eq!(classify(Some(killed), 0, true), CRASHED);
        assert_eq!(classify(Some(segv), 0, false), CRASHED);
        // earlyoom and systemd-oomd start with SIGTERM.
        let term = ExitStatus::from_raw(libc::SIGTERM);
        assert_eq!(classify(Some(term), 0, false), OUT_OF_MEMORY);
        assert_eq!(classify(Some(term), 0, true), CRASHED);
        assert_eq!(classify(Some(exit1), 0, false), CRASHED);
        assert_eq!(classify(Some(exit1), 1, false), OUT_OF_MEMORY);
        assert_eq!(classify(None, 0, false), CRASHED);
    }
}
