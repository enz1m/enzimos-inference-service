// SPDX-License-Identifier: MIT
//! Spawns the real worker binary on a socketpair, as enzimos-inference does.
#![allow(
    dead_code,
    unreachable_pub,
    reason = "each test file uses a different subset"
)]
#![allow(unsafe_code, reason = "pre_exec descriptor setup")]

use enzimos_ai_ipc::{
    Caller, Capability, Channel, Frame, Input, Job, Message, ModelFile, PROTOCOL_VERSION, Priority,
    Role,
};
use serde_json::{Map, Value};
use std::{
    os::{
        fd::{AsRawFd, OwnedFd},
        unix::{net::UnixStream, process::CommandExt},
    },
    path::PathBuf,
    process::{Child, Command, Stdio},
};

/// One `models.tsv` row.
pub struct Entry {
    pub profile: String,
    pub model: String,
    pub role: String,
    pub file: String,
    pub sha256: String,
}

pub fn manifest() -> Vec<Entry> {
    include_str!("../../models.tsv")
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .map(|l| {
            let c: Vec<&str> = l.split('\t').collect();
            Entry {
                profile: c[0].into(),
                model: c[1].into(),
                role: c[2].into(),
                file: c[3].into(),
                sha256: c[5].into(),
            }
        })
        .collect()
}

pub fn models_dir() -> PathBuf {
    std::env::var_os("ENZIMOS_AI_MODELS")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/build/enzimos-ai-models"))
}

pub fn ort_path() -> Option<String> {
    if let Ok(p) = std::env::var("ORT_DYLIB_PATH") {
        return Some(p);
    }
    [
        "/usr/lib/libonnxruntime.so.1",
        "/build/enzimos-ai-models/runtime/root/usr/lib/libonnxruntime.so.1",
    ]
    .into_iter()
    .find(|p| std::path::Path::new(p).exists())
    .map(str::to_owned)
}

pub struct Worker {
    pub child: Child,
    pub chan: Channel,
    pub rss_kib: u64,
    pub load_ms: u128,
}

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Starts the worker binary with the IPC socket on fd 3 and says hello.
pub fn start(ort: &str) -> (Child, Channel) {
    let (ours, theirs) = UnixStream::pair().expect("socketpair");
    let raw = theirs.as_raw_fd();
    // ENZIMOS_AI_TEST_WRAPPER="strace -f -Z -o log" qualifies the seccomp
    // allowlist: it lists every call that failed under confinement.
    let mut cmd = match std::env::var("ENZIMOS_AI_TEST_WRAPPER") {
        Ok(w) if !w.is_empty() => {
            let mut parts = w.split_whitespace();
            let mut c = Command::new(parts.next().expect("wrapper"));
            c.args(parts).arg(env!("CARGO_BIN_EXE_enzimos-ai-onnx"));
            c
        }
        _ => Command::new(env!("CARGO_BIN_EXE_enzimos-ai-onnx")),
    };
    cmd.env("ORT_DYLIB_PATH", ort);
    // A private unpacked runtime brings its own protobuf/abseil.
    if let Some(dir) = std::path::Path::new(ort)
        .parent()
        .filter(|d| !d.starts_with("/usr"))
    {
        cmd.env("LD_LIBRARY_PATH", dir);
    }
    cmd.stdin(Stdio::null()).stderr(Stdio::inherit());
    // SAFETY: only async-signal-safe calls between fork and exec.
    unsafe {
        cmd.pre_exec(move || {
            if raw == 3 {
                let flags = libc::fcntl(3, libc::F_GETFD);
                libc::fcntl(3, libc::F_SETFD, flags & !libc::FD_CLOEXEC);
            } else if libc::dup2(raw, 3) < 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    let child = cmd.spawn().expect("spawn worker");
    drop(theirs);
    let mut chan = Channel::new(ours);
    match chan.recv().expect("hello").message {
        Message::Hello {
            role: Role::Worker,
            version,
        } => assert_eq!(version, PROTOCOL_VERSION),
        other => panic!("{other:?}"),
    }
    chan.send(Frame::new(Message::Hello {
        role: Role::Inference,
        version: PROTOCOL_VERSION,
    }))
    .expect("hello");
    (child, chan)
}

/// Loads `model` with its profile from the manifest, or returns None (test
/// skipped) when the runtime or model files are absent.
pub fn spawn(model: &str) -> Option<Worker> {
    let Some(ort) = ort_path() else {
        eprintln!("skipped: no libonnxruntime (set ORT_DYLIB_PATH)");
        return None;
    };
    let entries: Vec<Entry> = manifest()
        .into_iter()
        .filter(|e| e.model == model)
        .collect();
    assert!(!entries.is_empty(), "unknown model {model}");
    let dir = models_dir().join(model);
    let mut fds: Vec<OwnedFd> = Vec::new();
    let mut files = Vec::new();
    for e in &entries {
        let Ok(f) = std::fs::File::open(dir.join(&e.file)) else {
            eprintln!("skipped: {model}/{} missing (run fetch-models.sh)", e.file);
            return None;
        };
        files.push(ModelFile {
            role: e.role.clone(),
            fd: fds.len() as u32,
            sha256: e.sha256.clone(),
        });
        fds.push(f.into());
    }
    let (child, mut chan) = start(&ort);
    let started = std::time::Instant::now();
    chan.send(Frame::with_fds(
        Message::Load {
            model: model.into(),
            profile: entries[0].profile.clone(),
            files,
            threads: 2,
        },
        fds,
    ))
    .expect("load");
    let rss_kib = match chan.recv().expect("loaded").message {
        Message::Loaded { rss_kib } => rss_kib,
        other => panic!("load failed: {other:?}"),
    };
    Some(Worker {
        child,
        chan,
        rss_kib,
        load_ms: started.elapsed().as_millis(),
    })
}

/// A sealed memfd with `bytes`.
pub fn sealed(bytes: &[u8]) -> OwnedFd {
    use rustix::fs::{MemfdFlags, SealFlags, fcntl_add_seals, memfd_create};
    let fd = memfd_create("input", MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING).expect("memfd");
    let mut done = 0;
    while done < bytes.len() {
        done += rustix::io::write(&fd, &bytes[done..]).expect("write");
    }
    fcntl_add_seals(&fd, SealFlags::WRITE | SealFlags::GROW | SealFlags::SHRINK).expect("seal");
    fd
}

pub fn job(id: u64, capability: Capability) -> Job {
    Job {
        id,
        capability,
        caller: Caller::system("shell"),
        priority: Priority::Interactive,
        options: Map::new(),
        texts: Vec::new(),
        target: None,
        input: None,
        timeout_ms: 120_000,
        keep_warm_seconds: 0,
    }
}

pub fn encoded_input(bytes: &[u8]) -> Input {
    Input {
        format: "encoded".into(),
        bytes: bytes.len() as u64,
        width: None,
        height: None,
        stride: None,
        channels: None,
    }
}

pub fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(name),
    )
    .expect("fixture")
}

/// Runs a job and returns the terminal message and its descriptors,
/// skipping Progress.
pub fn run(w: &mut Worker, job: Job, fds: Vec<OwnedFd>) -> (Message, Vec<OwnedFd>, u128) {
    let started = std::time::Instant::now();
    w.chan
        .send(Frame::with_fds(Message::Run(job), fds))
        .expect("run");
    loop {
        let f = w.chan.recv().expect("reply");
        match f.message {
            Message::Progress { .. } => {}
            m => return (m, f.fds, started.elapsed().as_millis()),
        }
    }
}

/// Unwraps `Done`.
pub fn done(m: Message) -> Map<String, Value> {
    match m {
        Message::Done { result, .. } => result,
        other => panic!("expected Done, got {other:?}"),
    }
}

/// Reads a whole descriptor.
pub fn read_all(fd: &OwnedFd) -> Vec<u8> {
    let mut out = Vec::new();
    let mut buf = [0u8; 65536];
    let mut off = 0u64;
    loop {
        let n = rustix::io::pread(fd, &mut buf, off).expect("pread");
        if n == 0 {
            break;
        }
        out.extend_from_slice(&buf[..n]);
        off += n as u64;
    }
    out
}
