// SPDX-License-Identifier: MIT
//! The worker side of the inference ↔ worker protocol.
use crate::{
    profiles::{self, Output},
    runtime::{self, Current},
};
use enzimos_ai_confine::Policy;
use enzimos_ai_ipc::{
    Channel, Error as IpcError, ErrorName, Failure, Frame, Job, Message, ModelFile,
    PROTOCOL_VERSION, Role,
};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    os::{fd::OwnedFd, unix::net::UnixStream},
    sync::{Arc, mpsc},
    time::{Duration, Instant},
};

/// Largest model file accepted (API.md: 4 GiB per local model in total).
const MAX_MODEL_BYTES: u64 = 4 << 30;

/// How the worker is set up.
#[derive(Debug, Clone)]
pub struct Options {
    /// Path of `libonnxruntime.so`.
    pub ort_path: String,
    /// Confinement; `read_paths` is normally empty.
    pub policy: Policy,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            ort_path: std::env::var("ORT_DYLIB_PATH")
                .unwrap_or_else(|_| runtime::DEFAULT_ORT.to_owned()),
            policy: Policy::default(),
        }
    }
}

fn send(chan: &mut Channel, frame: Frame) -> Result<(), String> {
    chan.send(frame).map_err(|e| format!("send: {e}"))
}

fn fail_load(chan: &mut Channel, failure: Failure) -> String {
    let message = failure.message.clone();
    let _ = chan.send(Frame::new(Message::Failed { id: 0, failure }));
    format!("load failed: {message}")
}

/// Resident set size from an already-open `/proc/self/statm`.
fn rss_kib(statm: Option<&OwnedFd>, page_kib: u64) -> u64 {
    let Some(fd) = statm else { return 0 };
    let mut buf = [0u8; 128];
    let n = rustix::io::pread(fd, &mut buf, 0).unwrap_or(0);
    let text = std::str::from_utf8(&buf[..n]).unwrap_or("");
    let pages: u64 = text
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    pages * page_kib
}

/// Serves one model until `Shutdown` or EOF.
///
/// # Errors
/// A protocol error, a failed load or confinement; the process should exit
/// non-zero.
pub fn serve(stream: UnixStream, options: &Options) -> Result<(), String> {
    let mut chan = Channel::new(stream);
    send(
        &mut chan,
        Frame::new(Message::Hello {
            role: Role::Worker,
            version: PROTOCOL_VERSION,
        }),
    )?;
    match chan.recv().map_err(|e| format!("hello: {e}"))?.message {
        Message::Hello {
            role: Role::Inference,
            version: PROTOCOL_VERSION,
        } => {}
        other => return Err(format!("unexpected hello: {other:?}")),
    }
    let load = chan.recv().map_err(|e| format!("load: {e}"))?;
    let Message::Load {
        model,
        profile,
        files,
        threads,
    } = load.message
    else {
        return Err("expected Load".into());
    };
    let Some(spec) = profiles::spec(&profile) else {
        return Err(fail_load(
            &mut chan,
            Failure::new(ErrorName::Unsupported, "unknown model profile"),
        ));
    };
    if let Err(f) = check_roles(spec, &files, load.fds.len()) {
        return Err(fail_load(&mut chan, f));
    }

    // Everything that needs the filesystem happens before confinement.
    let env = match runtime::init(&options.ort_path) {
        Ok(env) => env,
        Err(e) => return Err(fail_load(&mut chan, runtime::fail(e))),
    };
    let statm = rustix::fs::open(
        "/proc/self/statm",
        rustix::fs::OFlags::RDONLY | rustix::fs::OFlags::CLOEXEC,
        rustix::fs::Mode::empty(),
    )
    .ok();
    // rustix reads the page size from /proc/self/auxv on first use.
    let page_kib = rustix::param::page_size() as u64 / 1024;
    let started = Instant::now();
    crate::accelerator::prepare();
    if let Err(e) = enzimos_ai_confine::confine(&options.policy) {
        return Err(fail_load(
            &mut chan,
            runtime::fail(format!("confinement failed: {e}")),
        ));
    }

    // Model bytes are untrusted until their hashes match.
    let mut bytes: HashMap<String, Vec<u8>> = HashMap::new();
    let mut digests: HashMap<String, String> = HashMap::new();
    for file in &files {
        let fd = &load.fds[file.fd as usize];
        let data = match runtime::read_fd(fd, MAX_MODEL_BYTES) {
            Ok(d) => d,
            Err(f) => return Err(fail_load(&mut chan, f)),
        };
        let digest = hex(&Sha256::digest(&data));
        if !digest.eq_ignore_ascii_case(&file.sha256) {
            let mut f = Failure::new(ErrorName::InvalidInput, "model-hash-mismatch");
            f.reason = Some(format!("role {}", file.role));
            return Err(fail_load(&mut chan, f));
        }
        bytes.insert(file.role.clone(), data);
        digests.insert(file.role.clone(), digest);
    }
    drop(load.fds);
    let model_impl = match profiles::load(
        &env,
        spec,
        &model,
        &bytes,
        &digests,
        threads.clamp(1, 8) as usize,
    ) {
        Ok(m) => m,
        Err(f) => return Err(fail_load(&mut chan, f)),
    };
    crate::accelerator::finish_loading();
    drop(bytes);
    let rss = rss_kib(statm.as_ref(), page_kib);
    eprintln!(
        "enzimos-ai-onnx: loaded {model} ({profile}) in {} ms, rss {rss} KiB",
        started.elapsed().as_millis()
    );
    send(&mut chan, Frame::new(Message::Loaded { rss_kib: rss }))?;
    run_loop(chan, model_impl)
}

fn check_roles(spec: &profiles::Spec, files: &[ModelFile], nfds: usize) -> Result<(), Failure> {
    let bad = |m: &str| Failure::new(ErrorName::InvalidInput, m);
    for file in files {
        if file.fd as usize >= nfds {
            return Err(bad("model file descriptor missing"));
        }
        if !spec.roles.contains(&file.role.as_str()) {
            return Err(bad("unexpected model file role"));
        }
        if file.sha256.len() != 64 {
            return Err(bad("model file sha256"));
        }
    }
    for role in spec.roles {
        if files.iter().filter(|f| f.role == *role).count() != 1 {
            return Err(bad("model file role missing or repeated"));
        }
    }
    Ok(())
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

enum Inbound {
    Run(Box<Job>, Vec<OwnedFd>),
    Stop,
}

fn run_loop(mut chan: Channel, mut model: Box<dyn profiles::Model>) -> Result<(), String> {
    let current = Arc::new(Current::default());
    let reader = chan.stream().try_clone().map_err(|e| format!("dup: {e}"))?;
    let (tx, rx) = mpsc::channel();
    {
        let current = Arc::clone(&current);
        std::thread::Builder::new()
            .name("ipc-reader".into())
            .spawn(move || read_loop(Channel::new(reader), &current, &tx))
            .map_err(|e| format!("reader thread: {e}"))?;
    }
    {
        let current = Arc::clone(&current);
        std::thread::Builder::new()
            .name("watchdog".into())
            .spawn(move || current.watchdog())
            .map_err(|e| format!("watchdog thread: {e}"))?;
    }
    while let Ok(Inbound::Run(job, fds)) = rx.recv() {
        let id = job.id;
        let deadline = Instant::now() + Duration::from_millis(u64::from(job.timeout_ms.max(1)));
        let outcome = current
            .begin(id, deadline)
            .and_then(|ctx| run_job(model.as_mut(), &job, fds, &ctx, &mut chan));
        current.end();
        let frame = match outcome {
            Ok(Output { result, fds }) => Frame::with_fds(Message::Done { id, result }, fds),
            Err(failure) => Frame::new(Message::Failed { id, failure }),
        };
        send(&mut chan, frame)?;
    }
    Ok(())
}

fn run_job(
    model: &mut dyn profiles::Model,
    job: &Job,
    mut fds: Vec<OwnedFd>,
    ctx: &runtime::Ctx,
    chan: &mut Channel,
) -> Result<Output, Failure> {
    if job.capability != model.capability() {
        return Err(Failure::new(
            ErrorName::Unsupported,
            "capability not served by this worker",
        ));
    }
    let input = if fds.is_empty() {
        None
    } else {
        Some(fds.swap_remove(0))
    };
    let _ = chan.send(Frame::new(Message::Progress {
        id: job.id,
        phase: enzimos_ai_ipc::Phase::Running,
        fraction: -1.0,
    }));
    model.run(job, input, ctx)
}

fn read_loop(mut chan: Channel, current: &Current, tx: &mpsc::Sender<Inbound>) {
    loop {
        let frame = match chan.recv() {
            Ok(f) => f,
            Err(IpcError::Closed) => break,
            Err(e) => {
                eprintln!("enzimos-ai-onnx: {e}");
                break;
            }
        };
        match frame.message {
            Message::Run(job) => {
                if tx.send(Inbound::Run(Box::new(job), frame.fds)).is_err() {
                    break;
                }
            }
            Message::Cancel { id } => current.cancel(id),
            Message::Shutdown => break,
            other => {
                eprintln!("enzimos-ai-onnx: unexpected message {}", kind(&other));
                break;
            }
        }
    }
    // Stop the running job too: inference has gone or asked us to exit.
    current.cancel_any();
    let _ = tx.send(Inbound::Stop);
}

fn kind(m: &Message) -> &'static str {
    match m {
        Message::Hello { .. } => "hello",
        Message::Load { .. } => "load",
        _ => "other",
    }
}
