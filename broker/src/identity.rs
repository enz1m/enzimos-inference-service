// SPDX-License-Identifier: MIT
//! Who is calling: bus credentials → pidfd → process classification.
//!
//! The broker anchors every caller with a pidfd. The pid is only used while
//! the pidfd shows the process alive, so it cannot have been reused. Each
//! check that cannot be completed fails closed with `Denied`.
//!
//! * A Flatpak app talks through `xdg-dbus-proxy`, which is the bus peer.
//!   Flatpak mounts the app's `.flatpak-info` into the proxy's root, so the
//!   broker reads `/proc/PID/root/.flatpak-info` the same way
//!   xdg-desktop-portal does and takes `[Application] name`.
//! * A process whose root is the broker's own root and that has no
//!   `.flatpak-info` is a native app, attributed by executable name.
//! * A process in another root without Flatpak metadata is an unknown
//!   sandbox and is refused.
use crate::error::denied;
use crate::options::Class;
use enzimos_ai_ipc::{Caller, CallerKind, Failure};
use std::io::Read;
use std::os::fd::{AsFd, AsRawFd, BorrowedFd, OwnedFd};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// A trusted role.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Role {
    /// The Shell: all public interfaces and Control read-only.
    Shell,
    /// Settings: all public interfaces and all of Control.
    Settings,
    /// Voice Typing: `Transcription` only.
    Dictation,
}

impl Role {
    /// The role's name.
    pub fn name(self) -> &'static str {
        match self {
            Self::Shell => "shell",
            Self::Settings => "settings",
            Self::Dictation => "dictation",
        }
    }
    /// Parses a role name.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "shell" => Some(Self::Shell),
            "settings" => Some(Self::Settings),
            "dictation" => Some(Self::Dictation),
            _ => None,
        }
    }
}

/// How a caller was identified.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Origin {
    /// A trusted channel.
    System(Role),
    /// An unsandboxed process.
    Native {
        /// Executable file name, for attribution.
        exe: String,
        /// Executable device and inode, for quotas.
        id: (u64, u64),
    },
    /// A Flatpak app.
    Flatpak {
        /// Verified application id.
        app_id: String,
    },
}

/// A verified caller.
#[derive(Debug, Clone)]
pub struct Identity {
    /// Classification.
    pub origin: Origin,
    /// Lifetime anchor; `None` for launcher-issued channels, whose lifetime
    /// is the connection.
    pub pidfd: Option<Arc<OwnedFd>>,
}

impl Identity {
    /// The attribution sent to inference.
    pub fn caller(&self) -> Caller {
        match &self.origin {
            Origin::System(role) => Caller::system(role.name()),
            Origin::Native { exe, .. } => Caller {
                kind: CallerKind::Native,
                id: exe.clone(),
            },
            Origin::Flatpak { app_id } => Caller {
                kind: CallerKind::Flatpak,
                id: app_id.clone(),
            },
        }
    }
    /// The per-app quota key; `None` for trusted roles (reserved capacity).
    pub fn quota_key(&self) -> Option<String> {
        match &self.origin {
            Origin::System(_) => None,
            Origin::Native { id, .. } => Some(format!("native:{}:{}", id.0, id.1)),
            Origin::Flatpak { app_id } => Some(format!("flatpak:{app_id}")),
        }
    }
    /// Limits class.
    pub fn class(&self) -> Class {
        match self.origin {
            Origin::System(Role::Shell | Role::Dictation) => Class::Shell,
            _ => Class::App,
        }
    }
    /// Activity id: the Flatpak app id, the role, or "" for native apps.
    pub fn activity_id(&self) -> (String, String) {
        match &self.origin {
            Origin::System(r) => (r.name().to_owned(), r.name().to_owned()),
            Origin::Native { exe, .. } => (String::new(), exe.clone()),
            Origin::Flatpak { app_id } => (app_id.clone(), app_id.clone()),
        }
    }
}

/// Whether `id` is a Flatpak application id: two or more dot-separated
/// elements of ASCII letters, digits, `_` and `-`, not starting with a digit.
pub fn valid_app_id(id: &str) -> bool {
    let elements: Vec<&str> = id.split('.').collect();
    id.len() <= 255
        && elements.len() >= 2
        && elements.iter().all(|e| {
            !e.is_empty()
                && !e.starts_with(|c: char| c.is_ascii_digit())
                && e.chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
        })
}

/// `[Application] name` of a `.flatpak-info` key file. `None` when the
/// group or key is missing, repeated, or the id is invalid.
pub fn parse_flatpak_info(text: &str) -> Option<String> {
    let mut group = "";
    let mut name = None;
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(g) = line.strip_prefix('[').and_then(|l| l.strip_suffix(']')) {
            group = g;
            continue;
        }
        if group != "Application" {
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        if key.trim() == "name" {
            if name.is_some() {
                return None;
            }
            name = Some(value.trim().to_owned());
        }
    }
    name.filter(|n| valid_app_id(n))
}

/// Whether the process behind a pidfd is still running.
pub fn alive(pidfd: BorrowedFd<'_>) -> bool {
    let mut fds = [rustix::event::PollFd::new(
        &pidfd,
        rustix::event::PollFlags::IN,
    )];
    let zero = rustix::event::Timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    match rustix::event::poll(&mut fds, Some(&zero)) {
        Ok(0) => true,
        Ok(_) => fds[0].revents().is_empty(),
        Err(_) => false,
    }
}

/// The pid a pidfd refers to, from `/proc/self/fdinfo`.
///
/// # Errors
/// The process has exited or the descriptor is not a pidfd.
pub fn pid_of_pidfd(pidfd: BorrowedFd<'_>) -> std::io::Result<i32> {
    let info = std::fs::read_to_string(format!("/proc/self/fdinfo/{}", pidfd.as_raw_fd()))?;
    info.lines()
        .find_map(|l| l.strip_prefix("Pid:"))
        .and_then(|v| v.trim().parse::<i32>().ok())
        .filter(|pid| *pid > 0)
        .ok_or_else(|| std::io::Error::other("not a live pidfd"))
}

/// Waits until the process behind a pidfd exits.
pub async fn exited(pidfd: Arc<OwnedFd>) {
    let Ok(dup) = pidfd.as_fd().try_clone_to_owned() else {
        return;
    };
    match tokio::io::unix::AsyncFd::with_interest(dup, tokio::io::Interest::READABLE) {
        Ok(fd) => {
            let _ = fd.readable().await;
        }
        Err(_) => std::future::pending().await,
    }
}

/// Reads `/proc` (or a fixture tree with the same layout).
#[derive(Debug, Clone)]
pub struct ProcFs {
    root: PathBuf,
}

impl Default for ProcFs {
    fn default() -> Self {
        Self::new("/proc")
    }
}

const MAX_FLATPAK_INFO: u64 = 64 * 1024;

impl ProcFs {
    /// `/proc` or a fixture root holding `PID/{root,exe,status}` and `self/root`.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    fn path(&self, pid: i32, leaf: &str) -> PathBuf {
        self.root.join(pid.to_string()).join(leaf)
    }

    /// Checks `Uid:` (all four ids) against ours and `TracerPid: 0`.
    fn status_ok(&self, pid: i32, require_untraced: bool) -> bool {
        let Ok(status) = std::fs::read_to_string(self.path(pid, "status")) else {
            return false;
        };
        let uid = rustix::process::getuid().as_raw();
        let mut uid_ok = false;
        let mut untraced = false;
        for line in status.lines() {
            if let Some(v) = line.strip_prefix("Uid:") {
                uid_ok = v
                    .split_whitespace()
                    .all(|u| u.parse::<u32>().ok() == Some(uid))
                    && v.split_whitespace().count() == 4;
            } else if let Some(v) = line.strip_prefix("TracerPid:") {
                untraced = v.trim() == "0";
            }
        }
        uid_ok && (untraced || !require_untraced)
    }

    /// Whether the process was started with a loader injection variable
    /// (`LD_PRELOAD`, `LD_AUDIT`). A same-user process could otherwise run
    /// an installed role executable with its own code loaded into it.
    fn injected(&self, pid: i32) -> bool {
        let Ok(environ) = std::fs::read(self.path(pid, "environ")) else {
            return true;
        };
        environ.split(|b| *b == 0).any(|var| {
            [&b"LD_PRELOAD="[..], b"LD_AUDIT="]
                .iter()
                .any(|k| var.starts_with(k) && var.len() > k.len())
        })
    }

    fn stat_id(path: &Path) -> std::io::Result<(u64, u64)> {
        let st = rustix::fs::stat(path)?;
        Ok((st.st_dev, st.st_ino))
    }

    /// Executable identity of a pid: (dev, ino) and file name.
    fn exe(&self, pid: i32) -> std::io::Result<((u64, u64), String)> {
        let link = self.path(pid, "exe");
        let id = Self::stat_id(&link)?;
        let target = std::fs::read_link(&link)?;
        let name = target
            .file_name()
            .map(|n| {
                n.to_string_lossy()
                    .trim_end_matches(" (deleted)")
                    .to_owned()
            })
            .unwrap_or_default();
        Ok((id, name))
    }

    fn flatpak_info(&self, pid: i32) -> Result<Option<String>, Failure> {
        let root = rustix::fs::open(
            self.path(pid, "root"),
            rustix::fs::OFlags::PATH | rustix::fs::OFlags::DIRECTORY | rustix::fs::OFlags::CLOEXEC,
            rustix::fs::Mode::empty(),
        )
        .map_err(|_| denied("caller's root is not accessible"))?;
        // A fixed basename and NOFOLLOW confine the lookup to the pinned root.
        let file = rustix::fs::openat(
            &root,
            ".flatpak-info",
            rustix::fs::OFlags::RDONLY
                | rustix::fs::OFlags::CLOEXEC
                | rustix::fs::OFlags::NOFOLLOW
                | rustix::fs::OFlags::NONBLOCK,
            rustix::fs::Mode::empty(),
        );
        let file = match file {
            Ok(f) => f,
            Err(rustix::io::Errno::NOENT) => return Ok(None),
            Err(_) => return Err(denied("caller's Flatpak metadata is not readable")),
        };
        let st = rustix::fs::fstat(&file).map_err(|_| denied("metadata stat"))?;
        if rustix::fs::FileType::from_raw_mode(st.st_mode) != rustix::fs::FileType::RegularFile
            || u64::try_from(st.st_size).unwrap_or(u64::MAX) > MAX_FLATPAK_INFO
        {
            return Err(denied("caller's Flatpak metadata is not a small file"));
        }
        let mut text = String::new();
        std::fs::File::from(file)
            .take(MAX_FLATPAK_INFO)
            .read_to_string(&mut text)
            .map_err(|_| denied("caller's Flatpak metadata is not text"))?;
        Ok(Some(text))
    }

    /// Classifies a bus peer. The pidfd must still show the process alive
    /// after everything was read.
    ///
    /// # Errors
    /// `Denied` for anything that cannot be verified.
    pub fn classify(&self, pid: i32, pidfd: BorrowedFd<'_>) -> Result<Origin, Failure> {
        if !self.status_ok(pid, false) {
            return Err(denied("caller runs as another user"));
        }
        let info = self.flatpak_info(pid)?;
        let origin = match info {
            Some(text) => Origin::Flatpak {
                app_id: parse_flatpak_info(&text)
                    .ok_or_else(|| denied("caller's Flatpak metadata has no valid app id"))?,
            },
            None => {
                let theirs = Self::stat_id(&self.path(pid, "root"))
                    .map_err(|_| denied("caller's root is not accessible"))?;
                let ours = Self::stat_id(&self.root.join("self/root"))
                    .map_err(|_| denied("own root is not accessible"))?;
                if theirs != ours {
                    return Err(denied("caller runs in an unknown sandbox"));
                }
                let (id, exe) = self
                    .exe(pid)
                    .map_err(|_| denied("caller's executable is not readable"))?;
                Origin::Native { exe, id }
            }
        };
        if !alive(pidfd) {
            return Err(denied("caller exited"));
        }
        Ok(origin)
    }

    /// Checks that the process behind `pidfd` is an untraced process of
    /// this user whose executable is one of `candidates` (device and
    /// inode). Returns the index of the match.
    ///
    /// # Errors
    /// `Denied` when it is not.
    pub fn verify_exe(
        &self,
        pidfd: BorrowedFd<'_>,
        candidates: &[PathBuf],
    ) -> Result<usize, Failure> {
        let pid = pid_of_pidfd(pidfd).map_err(|_| denied("peer exited"))?;
        if !self.status_ok(pid, true) {
            return Err(denied("peer runs as another user or is traced"));
        }
        if self.injected(pid) {
            return Err(denied("peer was started with LD_PRELOAD or LD_AUDIT"));
        }
        let (id, _) = self
            .exe(pid)
            .map_err(|_| denied("peer executable not readable"))?;
        let found = candidates
            .iter()
            .position(|c| Self::stat_id(c).ok() == Some(id))
            .ok_or_else(|| denied("peer executable is not a trusted role"))?;
        if !alive(pidfd) {
            return Err(denied("peer exited"));
        }
        Ok(found)
    }
}

/// Resolves the identity of a unique bus name.
///
/// # Errors
/// `Denied` when the bus gives no `ProcessFD`, another user id, or the
/// process cannot be classified.
pub async fn resolve_bus_peer(
    conn: &zbus::Connection,
    sender: &str,
    procfs: &ProcFs,
) -> Result<Identity, Failure> {
    let dbus = zbus::fdo::DBusProxy::new(conn)
        .await
        .map_err(|_| denied("bus unavailable"))?;
    let name = zbus::names::BusName::try_from(sender).map_err(|_| denied("bad sender"))?;
    let creds = dbus
        .get_connection_credentials(name)
        .await
        .map_err(|_| denied("no credentials for caller"))?;
    if creds.unix_user_id() != Some(rustix::process::getuid().as_raw()) {
        return Err(denied("caller runs as another user"));
    }
    let pidfd = creds
        .process_fd()
        .ok_or_else(|| denied("the bus did not provide a ProcessFD"))?
        .as_fd()
        .try_clone_to_owned()
        .map_err(|_| denied("ProcessFD"))?;
    let pid = pid_of_pidfd(pidfd.as_fd()).map_err(|_| denied("caller exited"))?;
    if let Some(p) = creds.process_id()
        && i64::from(p) != i64::from(pid)
    {
        return Err(denied("ProcessID and ProcessFD disagree"));
    }
    let procfs = procfs.clone();
    let pidfd = Arc::new(pidfd);
    let anchor = Arc::clone(&pidfd);
    let origin = tokio::task::spawn_blocking(move || procfs.classify(pid, anchor.as_fd()))
        .await
        .map_err(|_| denied("classification failed"))??;
    Ok(Identity {
        origin,
        pidfd: Some(pidfd),
    })
}

/// The peer pidfd of a connected Unix socket (`SO_PEERPIDFD`, Linux 6.5).
///
/// # Errors
/// The kernel does not support it or the peer is gone.
#[allow(unsafe_code, reason = "SO_PEERPIDFD has no safe wrapper in rustix")]
pub fn peer_pidfd(sock: BorrowedFd<'_>) -> std::io::Result<OwnedFd> {
    use std::os::fd::FromRawFd;
    let mut fd: libc::c_int = -1;
    let mut len = std::mem::size_of::<libc::c_int>() as libc::socklen_t;
    // SAFETY: `fd` and `len` are valid for writes of the sizes passed.
    let r = unsafe {
        libc::getsockopt(
            sock.as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_PEERPIDFD,
            (&raw mut fd).cast(),
            &raw mut len,
        )
    };
    if r != 0 || fd < 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: the kernel just installed this descriptor for us to own.
    Ok(unsafe { OwnedFd::from_raw_fd(fd) })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;

    #[test]
    fn flatpak_info_parsing() {
        let ok = "[Application]\nname=org.example.App\nruntime=x\n\n[Instance]\ninstance-id=1\n";
        assert_eq!(
            parse_flatpak_info(ok).as_deref(),
            Some("org.example.App"),
            "name"
        );
        assert_eq!(
            parse_flatpak_info("[Runtime]\nruntime=org.gnome.Platform\n"),
            None,
            "runtime only"
        );
        assert_eq!(
            parse_flatpak_info("[Application]\nname=noDots\n"),
            None,
            "invalid id"
        );
        assert_eq!(
            parse_flatpak_info("[Application]\nname=a.b\nname=c.d\n"),
            None,
            "duplicate"
        );
        assert_eq!(
            parse_flatpak_info("[Instance]\nname=a.b\n"),
            None,
            "wrong group"
        );
    }

    fn me() -> (i32, OwnedFd) {
        let pid = rustix::process::getpid();
        let fd =
            rustix::process::pidfd_open(pid, rustix::process::PidfdFlags::empty()).expect("pidfd");
        (pid.as_raw_nonzero().get(), fd)
    }

    fn status(dir: &Path, uid: u32, tracer: u32) {
        std::fs::write(
            dir.join("status"),
            format!("Name:\tx\nUid:\t{uid}\t{uid}\t{uid}\t{uid}\nTracerPid:\t{tracer}\n"),
        )
        .expect("status");
    }

    /// A fixture /proc: `self/root`, `PID/root`, `PID/exe`, `PID/status`.
    fn fake_proc(
        own_root_is_theirs: bool,
        flatpak_info: Option<&str>,
    ) -> (tempfile::TempDir, i32, OwnedFd) {
        let (pid, fd) = me();
        let t = tempfile::tempdir().expect("tmp");
        let own = t.path().join("host-root");
        std::fs::create_dir_all(&own).expect("own");
        std::fs::create_dir_all(t.path().join("self")).expect("self");
        symlink(&own, t.path().join("self/root")).expect("self root");
        let proc_dir = t.path().join(pid.to_string());
        std::fs::create_dir_all(&proc_dir).expect("pid");
        let theirs = if own_root_is_theirs {
            own
        } else {
            let r = t.path().join("sandbox-root");
            std::fs::create_dir_all(&r).expect("sandbox");
            r
        };
        if let Some(info) = flatpak_info {
            std::fs::write(theirs.join(".flatpak-info"), info).expect("info");
        }
        symlink(&theirs, proc_dir.join("root")).expect("root");
        symlink(std::env::current_exe().expect("exe"), proc_dir.join("exe")).expect("exe");
        status(&proc_dir, rustix::process::getuid().as_raw(), 0);
        std::fs::write(proc_dir.join("environ"), b"HOME=/h\0PATH=/usr/bin\0").expect("environ");
        (t, pid, fd)
    }

    #[test]
    fn flatpak_proxy_root_gives_app_id() {
        let (t, pid, fd) = fake_proc(false, Some("[Application]\nname=org.example.Scanner\n"));
        let origin = ProcFs::new(t.path())
            .classify(pid, fd.as_fd())
            .expect("flatpak");
        assert_eq!(
            origin,
            Origin::Flatpak {
                app_id: "org.example.Scanner".into()
            },
            "app id from the proxy root"
        );
    }

    #[test]
    fn native_in_own_root() {
        let (t, pid, fd) = fake_proc(true, None);
        match ProcFs::new(t.path())
            .classify(pid, fd.as_fd())
            .expect("native")
        {
            Origin::Native { exe, .. } => assert!(!exe.is_empty(), "exe name"),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn ambiguous_callers_are_denied() {
        // Another root without Flatpak metadata: unknown sandbox.
        let (t, pid, fd) = fake_proc(false, None);
        assert!(
            ProcFs::new(t.path()).classify(pid, fd.as_fd()).is_err(),
            "unknown sandbox"
        );
        // Metadata without a valid app id.
        let (t, pid, fd) = fake_proc(false, Some("[Application]\nname=bad\n"));
        assert!(
            ProcFs::new(t.path()).classify(pid, fd.as_fd()).is_err(),
            "bad id"
        );
        // Metadata that is a symlink.
        let (t, pid, fd) = fake_proc(false, None);
        symlink("/etc/hostname", t.path().join("sandbox-root/.flatpak-info")).expect("link");
        assert!(
            ProcFs::new(t.path()).classify(pid, fd.as_fd()).is_err(),
            "symlinked metadata"
        );
        // Missing root.
        let (t, pid, fd) = fake_proc(true, None);
        std::fs::remove_file(t.path().join(pid.to_string()).join("root")).expect("rm");
        assert!(
            ProcFs::new(t.path()).classify(pid, fd.as_fd()).is_err(),
            "no root"
        );
        // Another user.
        let (t, pid, fd) = fake_proc(true, None);
        status(&t.path().join(pid.to_string()), 12345, 0);
        assert!(
            ProcFs::new(t.path()).classify(pid, fd.as_fd()).is_err(),
            "uid"
        );
    }

    #[test]
    fn exited_process_is_denied() {
        let mut child = std::process::Command::new("true").spawn().expect("spawn");
        let pid = rustix::process::Pid::from_child(&child);
        let fd =
            rustix::process::pidfd_open(pid, rustix::process::PidfdFlags::empty()).expect("pidfd");
        child.wait().expect("wait");
        assert!(!alive(fd.as_fd()), "dead");
        assert!(pid_of_pidfd(fd.as_fd()).is_err(), "no pid");
    }

    #[test]
    fn flatpak_metadata_must_be_a_regular_file() {
        let (t, pid, fd) = fake_proc(false, None);
        rustix::fs::mkfifoat(
            rustix::fs::CWD,
            t.path().join("sandbox-root/.flatpak-info"),
            rustix::fs::Mode::RUSR,
        )
        .expect("metadata FIFO");
        let failure = ProcFs::new(t.path())
            .classify(pid, fd.as_fd())
            .expect_err("metadata FIFO must be rejected before attempting to read it");
        assert_eq!(
            failure.message,
            "caller's Flatpak metadata is not a small file"
        );
    }

    #[test]
    fn trusted_exe_verification_uses_inode_and_tracer() {
        let (t, _pid, fd) = fake_proc(true, None);
        let procfs = ProcFs::new(t.path());
        let me = std::env::current_exe().expect("exe");
        let other = PathBuf::from("/usr/bin/true");
        assert_eq!(
            procfs
                .verify_exe(fd.as_fd(), &[other.clone(), me])
                .expect("ok"),
            1,
            "index"
        );
        assert!(
            procfs.verify_exe(fd.as_fd(), &[other]).is_err(),
            "wrong exe"
        );
        // The real /proc: this test binary is not traced (unless under a debugger).
        let (_, fd) = super::tests::me();
        assert!(
            ProcFs::default()
                .verify_exe(fd.as_fd(), &[std::env::current_exe().expect("exe")])
                .is_ok(),
            "real proc"
        );
    }
}
