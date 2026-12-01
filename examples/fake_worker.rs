// SPDX-License-Identifier: MIT
//! A worker host that speaks the enzimos-ai-ipc worker protocol on fd 3,
//! for scheduler tests. `Run` jobs choose a behaviour with
//! `options["fake"]`: `ok` (default), `sleep` (`ms`, honours Cancel),
//! `ignore-cancel`, `crash` (abort), `oom` (SIGKILL itself, as the OOM
//! killer would), `fd` (returns a memfd), `alloc` (`mib`, touches the pages). `FAKE_WORKER_LOG` names a
//! file that receives one line per event.
#![allow(clippy::print_stderr, reason = "test fixture")]
use enzimos_ai_ipc::{Channel, ErrorName, Failure, Frame, Message, PROTOCOL_VERSION, Role};
use serde_json::{Map, Value, json};
use sha2::Digest;
use std::{
    io::{Read, Write},
    os::{fd::FromRawFd, unix::net::UnixStream},
    sync::mpsc,
    time::{Duration, Instant},
};

fn log(line: &str) {
    if let Some(path) = std::env::var_os("FAKE_WORKER_LOG")
        && let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
    {
        let _ = writeln!(f, "{} {line}", std::process::id());
    }
}

#[allow(unsafe_code, reason = "fd 3 is the socketpair inference passed us.")]
fn main() {
    // SAFETY: inference placed one end of a socketpair on fd 3 and nothing else owns it.
    let stream = unsafe { UnixStream::from_raw_fd(3) };
    let mut tx = Channel::new(stream.try_clone().expect("clone"));
    let mut rx = Channel::new(stream);
    let (frames, inbox) = mpsc::channel();
    std::thread::spawn(move || {
        while let Ok(frame) = rx.recv() {
            if frames.send(frame).is_err() {
                break;
            }
        }
    });
    let Ok(Frame {
        message: Message::Hello {
            role: Role::Inference,
            ..
        },
        ..
    }) = inbox.recv()
    else {
        std::process::exit(2);
    };
    tx.send(Frame::new(Message::Hello {
        role: Role::Worker,
        version: PROTOCOL_VERSION,
    }))
    .expect("hello");
    let cgroup = std::fs::read_to_string("/proc/self/cgroup").unwrap_or_default();
    let adj = std::fs::read_to_string("/proc/self/oom_score_adj").unwrap_or_default();
    log(&format!(
        "start cgroup={} oom_score_adj={}",
        cgroup.trim(),
        adj.trim()
    ));
    let mut model = String::new();
    while let Ok(Frame { message, fds }) = inbox.recv() {
        match message {
            Message::Load {
                model: m, files, ..
            } => {
                for (file, fd) in files.iter().zip(fds) {
                    let mut body = Vec::new();
                    std::fs::File::from(fd)
                        .read_to_end(&mut body)
                        .expect("read");
                    let digest = sha2::Sha256::digest(&body)
                        .iter()
                        .map(|b| format!("{b:02x}"))
                        .collect::<String>();
                    if digest != file.sha256 {
                        log("load-mismatch");
                        let failure =
                            Failure::new(ErrorName::InvalidInput, "model digest mismatch");
                        let _ = tx.send(Frame::new(Message::Failed { id: 0, failure }));
                        std::process::exit(1);
                    }
                }
                log(&format!("load {m}"));
                model = m;
                tx.send(Frame::new(Message::Loaded { rss_kib: 4096 }))
                    .expect("loaded");
            }
            Message::Run(job) => {
                let id = job.id;
                log(&format!("run {id}"));
                let mode = job
                    .options
                    .get("fake")
                    .and_then(Value::as_str)
                    .unwrap_or("ok");
                let input_bytes = fds
                    .into_iter()
                    .next()
                    .map(|fd| std::fs::File::from(fd).metadata().map_or(0, |m| m.len()));
                let ms = job.options.get("ms").and_then(Value::as_u64).unwrap_or(0);
                let mut result = Map::new();
                result.insert("pid".into(), json!(std::process::id()));
                result.insert("model".into(), json!(model));
                result.insert("input_bytes".into(), json!(input_bytes));
                result.insert("text".into(), json!("hello"));
                let mut out_fds = Vec::new();
                match mode {
                    "crash" => std::process::abort(),
                    "oom" => {
                        // SAFETY: raising a signal on ourselves.
                        unsafe { libc::raise(libc::SIGKILL) };
                    }
                    "sleep" | "ignore-cancel" => {
                        let end = Instant::now() + Duration::from_millis(ms);
                        let mut cancelled = false;
                        while Instant::now() < end {
                            if let Ok(Frame {
                                message: Message::Cancel { .. },
                                ..
                            }) = inbox.recv_timeout(Duration::from_millis(20))
                                && mode == "sleep"
                            {
                                cancelled = true;
                                break;
                            }
                        }
                        if cancelled {
                            log(&format!("cancelled {id}"));
                            let failure = Failure::new(ErrorName::Cancelled, "cancelled");
                            tx.send(Frame::new(Message::Failed { id, failure }))
                                .expect("failed");
                            continue;
                        }
                    }
                    "alloc" => {
                        // Touch every page so the charge is real.
                        let mib = job.options.get("mib").and_then(Value::as_u64).unwrap_or(1);
                        let mut hog = vec![0u8; (mib as usize) << 20];
                        for page in hog.chunks_mut(4096) {
                            page[0] = 1;
                        }
                        result.insert(
                            "allocated".into(),
                            json!(hog.iter().filter(|b| **b == 1).count()),
                        );
                    }
                    "fd" => {
                        let fd = rustix_memfd(b"payload");
                        out_fds.push(fd);
                        result.insert("output".into(), json!(0));
                    }
                    _ => {}
                }
                tx.send(Frame::new(Message::Progress {
                    id,
                    phase: enzimos_ai_ipc::Phase::Running,
                    fraction: 1.0,
                }))
                .expect("progress");
                tx.send(Frame::with_fds(Message::Done { id, result }, out_fds))
                    .expect("done");
            }
            Message::Cancel { .. } => {}
            Message::Shutdown => {
                log("shutdown");
                std::process::exit(0);
            }
            _ => std::process::exit(3),
        }
    }
}

#[allow(unsafe_code, reason = "memfd_create through libc.")]
fn rustix_memfd(bytes: &[u8]) -> std::os::fd::OwnedFd {
    use std::os::fd::FromRawFd as _;
    // SAFETY: a NUL-terminated name and valid flags.
    let fd = unsafe { libc::memfd_create(c"out".as_ptr(), libc::MFD_CLOEXEC) };
    assert!(fd >= 0, "memfd");
    // SAFETY: memfd_create returned a new descriptor we own.
    let fd = unsafe { std::os::fd::OwnedFd::from_raw_fd(fd) };
    std::fs::File::from(fd.try_clone().expect("dup"))
        .write_all(bytes)
        .expect("write");
    fd
}
