// SPDX-License-Identifier: MIT
//! The broker socket and scheduler with the fake worker host
//! (`examples/fake_worker.rs`) and fake cgroup, PSI and meminfo files.
#![allow(
    clippy::unwrap_used,
    clippy::panic,
    clippy::missing_assert_message,
    reason = "test fixture helpers report failures by panicking"
)]
use enzimos_ai_ipc::{
    AsyncChannel, Caller, CallerKind, Capability, ErrorName, Failure, Frame, Input, Job, Message,
    PROTOCOL_VERSION, Phase, Priority, Role,
};
use enzimos_inference_service::{
    ai_socket,
    scheduler::{self, Scheduler, transcription::Transcriber},
};
use serde_json::{Map, Value, json};
use std::{
    os::{fd::OwnedFd, unix::fs::PermissionsExt},
    path::PathBuf,
    sync::Arc,
    time::Duration,
};

const MIB: u64 = 1024 * 1024;

fn fake_worker() -> PathBuf {
    let exe = std::env::current_exe().unwrap();
    exe.parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("examples/fake_worker")
}

fn sha256(bytes: &[u8]) -> String {
    use sha2::Digest;
    sha2::Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

struct Fixture {
    dir: tempfile::TempDir,
    scheduler: Arc<Scheduler>,
    socket: PathBuf,
}

impl Fixture {
    fn path(&self, p: &str) -> PathBuf {
        self.dir.path().join(p)
    }
    /// Sets the fake AI slice's charge (its limit is 2400 MiB).
    fn set_current(&self, mib: u64) {
        std::fs::write(
            self.path("cg/ai.slice/memory.current"),
            (mib * MIB).to_string(),
        )
        .unwrap();
    }
    fn set_psi(&self, avg10: f64) {
        std::fs::write(
            self.path("pressure"),
            format!("some avg10={avg10:.2} avg60=0.00 avg300=0.00 total=1\nfull avg10=0.00 avg60=0.00 avg300=0.00 total=0\n"),
        )
        .unwrap();
    }
    fn log(&self) -> String {
        std::fs::read_to_string(self.path("worker.log")).unwrap_or_default()
    }
}

fn start(peer: Option<PathBuf>) -> Fixture {
    start_with(peer, false)
}

fn start_with(peer: Option<PathBuf>, real_cgroups: bool) -> Fixture {
    start_cooling(peer, real_cgroups, Duration::ZERO)
}

fn start_cooling(peer: Option<PathBuf>, real_cgroups: bool, load_cooldown: Duration) -> Fixture {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    std::fs::set_permissions(root, std::fs::Permissions::from_mode(0o700)).unwrap();
    // Fake cgroup tree: a 2400 MiB AI slice holding our service.
    let slice = root.join("cg/ai.slice");
    std::fs::create_dir_all(slice.join("ai.service")).unwrap();
    std::fs::write(slice.join("memory.max"), (2700 * MIB).to_string()).unwrap();
    std::fs::write(slice.join("memory.high"), (2400 * MIB).to_string()).unwrap();
    std::fs::write(root.join("proc-cgroup"), "0::/ai.slice/ai.service\n").unwrap();
    std::fs::write(
        root.join("meminfo"),
        "MemTotal:        8038400 kB\nMemAvailable:    4000000 kB\n",
    )
    .unwrap();
    // Models: one OCR and one embeddings model, served by the fake host.
    let workers = root.join("workers");
    std::fs::create_dir_all(&workers).unwrap();
    std::os::unix::fs::symlink(fake_worker(), workers.join("enzimos-ai-fake")).unwrap();
    let mut models = Map::new();
    for (id, capability) in [("fake-ocr", "ocr"), ("fake-embed", "embeddings")] {
        let body = format!("weights of {id}");
        let file = root.join(format!("{id}.onnx"));
        std::fs::write(&file, &body).unwrap();
        models.insert(
            id.into(),
            json!({"capability": capability, "host": "fake", "profile": format!("{capability}-fake"),
                   "title": id, "threads": 1, "memory_hint_mib": 400, "license": "MIT",
                   "languages": ["en"],
                   "files": [{"role": "model", "path": file, "sha256": sha256(body.as_bytes()),
                              "bytes": body.len()}]}),
        );
    }
    std::fs::write(
        root.join("ai-models.json"),
        json!({"schema": 1, "models": models}).to_string(),
    )
    .unwrap();
    let state = root.join("state");
    std::fs::create_dir_all(&state).unwrap();
    std::fs::set_permissions(&state, std::fs::Permissions::from_mode(0o700)).unwrap();
    let cfg = scheduler::Config {
        state_dir: Some(state),
        model_sources: vec![(root.join("ai-models.json"), "system".into())],
        worker_dir: workers,
        worker_env: vec![(
            "FAKE_WORKER_LOG".into(),
            root.join("worker.log").display().to_string(),
        )],
        paths: if real_cgroups {
            scheduler::cgroup::Paths::default()
        } else {
            scheduler::cgroup::Paths {
                cgroup_root: root.join("cg"),
                proc_self_cgroup: root.join("proc-cgroup"),
                pressure: root.join("pressure"),
                meminfo: root.join("meminfo"),
            }
        },
        delegate: real_cgroups,
        apply_cap: false,
        dictation_unit: "dictation.service".into(),
        dictation_reserve_mib: 512,
        cpus: enzimos_inference_service::policy::cpu_budget(None),
        sysfs: root.join("sys"),
        load_cooldown,
        model_tool: root.join("model-tool"),
        model_tool_transient: false,
    };
    let scheduler = Scheduler::new(cfg);
    let socket = root.join("run/ai.sock");
    let listener = ai_socket::bind(&socket).unwrap();
    let peers = ai_socket::Peers {
        broker_exe: peer.unwrap_or_else(|| std::env::current_exe().unwrap()),
        broker_unit: ai_socket::BROKER_UNIT.to_owned(),
    };
    tokio::spawn(ai_socket::serve(listener, Arc::clone(&scheduler), peers));
    tokio::spawn(Arc::clone(&scheduler).monitor());
    let f = Fixture {
        dir,
        scheduler,
        socket,
    };
    f.set_current(100);
    f.set_psi(0.0);
    f
}

struct Broker {
    channel: AsyncChannel,
    next: u64,
}

async fn connect(f: &Fixture) -> Broker {
    let stream = tokio::net::UnixStream::connect(&f.socket).await.unwrap();
    let channel = AsyncChannel::new(stream);
    channel
        .send(Frame::new(Message::Hello {
            role: Role::Broker,
            version: PROTOCOL_VERSION,
        }))
        .await
        .unwrap();
    let hello = channel.recv().await.unwrap();
    assert!(matches!(
        hello.message,
        Message::Hello {
            role: Role::Inference,
            ..
        }
    ));
    Broker { channel, next: 1 }
}

fn memfd(bytes: &[u8]) -> OwnedFd {
    let fd = rustix::fs::memfd_create("in", rustix::fs::MemfdFlags::CLOEXEC).unwrap();
    rustix::io::write(&fd, bytes).unwrap();
    fd
}

/// Everything a job produced, ending with its terminal frame.
struct Outcome {
    phases: Vec<Phase>,
    result: Result<(Map<String, Value>, Vec<OwnedFd>), Failure>,
}

impl Broker {
    async fn submit(&mut self, capability: Capability, options: Value, keep_warm: u32) -> u64 {
        let id = self.next;
        self.next += 1;
        let audio_rate = (capability == Capability::Transcription)
            .then(|| options.get("fixture_sample_rate").and_then(Value::as_u64))
            .flatten()
            .map(|rate| rate as u32);
        let (format, bytes): (&str, &[u8]) = match (capability, audio_rate) {
            (Capability::Transcription, Some(_)) => ("s16le", &[1, 0, 2, 0]),
            (Capability::Transcription, None) => ("wav", b"fixture"),
            _ => ("encoded", b"image"),
        };
        let mut options = options.as_object().cloned().unwrap_or_default();
        options.remove("fixture_sample_rate");
        let job = Job {
            id,
            capability,
            caller: Caller {
                kind: CallerKind::Native,
                id: "test".into(),
            },
            priority: Priority::Interactive,
            options,
            texts: Vec::new(),
            target: None,
            input: Some(Input {
                format: format.into(),
                bytes: bytes.len() as u64,
                width: None,
                height: None,
                stride: audio_rate,
                channels: audio_rate.map(|_| 1),
            }),
            timeout_ms: 20_000,
            keep_warm_seconds: keep_warm,
        };
        self.channel
            .send(Frame::with_fds(Message::Submit(job), vec![memfd(bytes)]))
            .await
            .unwrap();
        id
    }

    async fn outcome(&mut self, id: u64) -> Outcome {
        let mut phases = Vec::new();
        loop {
            let frame = tokio::time::timeout(Duration::from_secs(30), self.channel.recv())
                .await
                .expect("frame in time")
                .expect("frame");
            match frame.message {
                Message::Progress { id: i, phase, .. } if i == id => phases.push(phase),
                Message::Done { id: i, result } if i == id => {
                    return Outcome {
                        phases,
                        result: Ok((result, frame.fds)),
                    };
                }
                Message::Failed { id: i, failure } if i == id => {
                    return Outcome {
                        phases,
                        result: Err(failure),
                    };
                }
                _ => {}
            }
        }
    }

    async fn run(&mut self, capability: Capability, options: Value) -> Outcome {
        let id = self.submit(capability, options, 0).await;
        self.outcome(id).await
    }

    async fn control(&mut self, method: &str, args: Value) -> Result<Value, Failure> {
        let id = self.next;
        self.next += 1;
        self.channel
            .send(Frame::new(Message::Control {
                id,
                method: method.into(),
                args: args.as_object().cloned().unwrap_or_default(),
            }))
            .await
            .unwrap();
        loop {
            let frame = self.channel.recv().await.unwrap();
            if let Message::ControlReply { id: i, ok, failure } = frame.message
                && i == id
            {
                return match (ok, failure) {
                    (Some(ok), None) => Ok(ok),
                    (None, Some(f)) => Err(f),
                    other => panic!("bad reply {other:?}"),
                };
            }
        }
    }
}

fn pid(o: &Outcome) -> u64 {
    o.result.as_ref().expect("done").0["pid"].as_u64().unwrap()
}

fn failure(o: &Outcome) -> &Failure {
    o.result.as_ref().expect_err("failed")
}

async fn wait_until(mut check: impl FnMut() -> bool, limit: Duration) -> bool {
    let end = tokio::time::Instant::now() + limit;
    while tokio::time::Instant::now() < end {
        if check() {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    check()
}

#[tokio::test]
async fn jobs_load_once_reuse_the_lane_and_return_descriptors() {
    let f = start(None);
    let mut b = connect(&f).await;
    let first = b.run(Capability::Ocr, json!({})).await;
    assert_eq!(
        first.phases[..3],
        [Phase::Queued, Phase::Loading, Phase::Running]
    );
    let (result, _) = first.result.as_ref().unwrap();
    assert_eq!(result["model"], "fake-ocr");
    assert_eq!(result["input_bytes"], 5);
    let second = b.run(Capability::Ocr, json!({"fake": "fd"})).await;
    assert!(
        !second.phases.contains(&Phase::Loading),
        "the lane stayed loaded"
    );
    assert_eq!(pid(&first), pid(&second));
    let (result, fds) = second.result.unwrap();
    assert_eq!(result["output"], 0);
    let mut buf = [0u8; 7];
    rustix::io::pread(&fds[0], &mut buf, 0).unwrap();
    assert_eq!(&buf, b"payload");
    assert_eq!(f.scheduler.resident(), ["fake-ocr"]);
    assert!(f.log().contains("load fake-ocr"), "{}", f.log());
    let none = b.run(Capability::Translation, json!({})).await;
    assert_eq!(failure(&none).error, ErrorName::NotInstalled);
}

#[tokio::test]
async fn cancel_crash_and_out_of_memory_are_per_job() {
    let f = start(None);
    let mut b = connect(&f).await;
    let warm = b.run(Capability::Ocr, json!({})).await;
    let id = b
        .submit(Capability::Ocr, json!({"fake": "sleep", "ms": 20000}), 0)
        .await;
    tokio::time::sleep(Duration::from_millis(300)).await;
    b.channel
        .send(Frame::new(Message::Cancel { id }))
        .await
        .unwrap();
    let started = std::time::Instant::now();
    let cancelled = b.outcome(id).await;
    assert_eq!(failure(&cancelled).error, ErrorName::Cancelled);
    assert!(started.elapsed() < Duration::from_secs(2));
    let after = b.run(Capability::Ocr, json!({})).await;
    assert_eq!(pid(&warm), pid(&after));
    let id = b
        .submit(
            Capability::Ocr,
            json!({"fake": "ignore-cancel", "ms": 20000}),
            0,
        )
        .await;
    tokio::time::sleep(Duration::from_millis(300)).await;
    b.channel
        .send(Frame::new(Message::Cancel { id }))
        .await
        .unwrap();
    assert_eq!(failure(&b.outcome(id).await).error, ErrorName::Cancelled);
    let fresh = b.run(Capability::Ocr, json!({})).await;
    assert_ne!(pid(&fresh), pid(&warm));
    let crash = b.run(Capability::Ocr, json!({"fake": "crash"})).await;
    let f1 = failure(&crash);
    assert_eq!(
        (f1.error, f1.reason.as_deref()),
        (ErrorName::Internal, Some("worker-crashed"))
    );
    let oom = b.run(Capability::Ocr, json!({"fake": "oom"})).await;
    let f2 = failure(&oom);
    assert_eq!(
        (f2.error, f2.reason.as_deref()),
        (ErrorName::Internal, Some("worker-out-of-memory"))
    );
    let ok = b.run(Capability::Ocr, json!({})).await;
    assert!(ok.result.is_ok());
    drop(f);
}

#[tokio::test]
async fn admission_refuses_without_headroom_and_under_pressure() {
    let f = start(None);
    let mut b = connect(&f).await;
    // 2400 - 1950 = 450 MiB headroom; a cold lane needs 400 * 1.25 = 500.
    f.set_current(1950);
    let busy = b.run(Capability::Ocr, json!({})).await;
    let e = failure(&busy);
    assert_eq!(e.error, ErrorName::Busy);
    assert_eq!(e.message, "memory-headroom");
    assert!(e.retry_after_ms.is_some());
    f.set_current(100);
    let dictation = f.path("cg/ai.slice/dictation.service");
    std::fs::create_dir_all(&dictation).unwrap();
    std::fs::write(dictation.join("cgroup.procs"), "123\n").unwrap();
    std::fs::write(dictation.join("memory.current"), (12 * MIB).to_string()).unwrap();
    f.set_current(1450);
    // 950 headroom - 500 dictation reserve = 450 < 500.
    assert_eq!(
        failure(&b.run(Capability::Ocr, json!({})).await).error,
        ErrorName::Busy
    );
    std::fs::write(dictation.join("cgroup.procs"), "").unwrap();
    assert!(b.run(Capability::Ocr, json!({})).await.result.is_ok());
    f.set_current(100);
    std::fs::write(
        f.path("meminfo"),
        "MemTotal: 8038400 kB\nMemAvailable: 1000000 kB\n",
    )
    .unwrap();
    let e = b.run(Capability::Embeddings, json!({})).await;
    assert_eq!(failure(&e).message, "host-memory");
    std::fs::write(
        f.path("meminfo"),
        "MemTotal: 8038400 kB\nMemAvailable: 4000000 kB\n",
    )
    .unwrap();
    f.set_psi(30.0);
    let e = b.run(Capability::Embeddings, json!({})).await;
    assert_eq!(failure(&e).message, "memory-pressure");
    assert!(
        f.scheduler.resident().is_empty(),
        "idle lanes evicted under pressure"
    );
    f.set_psi(0.0);
    assert!(
        b.run(Capability::Embeddings, json!({}))
            .await
            .result
            .is_ok()
    );
}

#[tokio::test]
async fn a_request_waits_for_a_cooling_lane_instead_of_failing_busy() {
    let f = start_cooling(None, false, Duration::from_millis(1500));
    let mut b = connect(&f).await;
    assert!(b.run(Capability::Ocr, json!({})).await.result.is_ok());
    // 450 MiB headroom; the cold embeddings lane needs 500, and the
    // just-loaded OCR lane may not be evicted during its load cooldown.
    f.set_current(1950);
    // Memory comes back while the request waits, as when another job ends.
    let charge = f.path("cg/ai.slice/memory.current");
    let release = tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(1200)).await;
        std::fs::write(charge, (100 * MIB).to_string()).unwrap();
    });
    let started = std::time::Instant::now();
    let embed = b.run(Capability::Embeddings, json!({})).await;
    assert!(embed.result.is_ok(), "{:?}", embed.result);
    assert!(started.elapsed() >= Duration::from_millis(1000));
    release.await.unwrap();
}

#[tokio::test]
async fn another_model_evicts_an_idle_lane() {
    let f = start(None);
    let mut b = connect(&f).await;
    assert!(b.run(Capability::Ocr, json!({})).await.result.is_ok());
    // 450 MiB headroom; the cold embeddings lane needs 500: the OCR lane must go.
    f.set_current(1950);
    let embed = b.run(Capability::Embeddings, json!({})).await;
    // The fake charge does not drop when the OCR worker exits, so the
    // re-measured headroom still refuses; the eviction itself happened.
    assert_eq!(failure(&embed).error, ErrorName::Busy);
    assert!(f.scheduler.resident().is_empty());
    assert!(f.log().contains("shutdown"));
    f.set_current(100);
    assert!(
        b.run(Capability::Embeddings, json!({}))
            .await
            .result
            .is_ok()
    );
}

#[tokio::test]
async fn idle_unload_and_keep_warm() {
    let f = start(None);
    let mut b = connect(&f).await;
    let policy = b.control("GetMemoryPolicy", json!({})).await.unwrap();
    assert_eq!(policy["cap_mib"], 2400);
    assert_eq!(policy["idle_unload_seconds"], 15);
    assert_eq!(policy["used_mib"], 100);
    let stale = b
        .control(
            "SetMemoryPolicy",
            json!({"changes": {"idle_unload_seconds": 2}, "revision": "7"}),
        )
        .await
        .unwrap_err();
    assert_eq!(
        (stale.error, stale.message.as_str()),
        (ErrorName::Busy, "stale-revision")
    );
    let policy = b
        .control(
            "SetMemoryPolicy",
            json!({"changes": {"idle_unload_seconds": 2}, "revision": policy["revision"]}),
        )
        .await
        .unwrap();
    assert_eq!(policy["idle_unload_seconds"], 2);
    assert!(b.run(Capability::Ocr, json!({})).await.result.is_ok());
    assert!(wait_until(|| f.scheduler.resident().is_empty(), Duration::from_secs(5)).await);
    let id = b.submit(Capability::Ocr, json!({}), 5).await;
    assert!(b.outcome(id).await.result.is_ok());
    tokio::time::sleep(Duration::from_secs(3)).await;
    assert_eq!(f.scheduler.resident(), ["fake-ocr"]);
    f.set_psi(50.0);
    assert!(wait_until(|| f.scheduler.resident().is_empty(), Duration::from_secs(3)).await);
    f.set_psi(0.0);
    b.channel
        .send(Frame::new(Message::KeepWarm {
            caller: Caller::system("shell"),
            capability: "ocr".into(),
            seconds: 4,
        }))
        .await
        .unwrap();
    assert!(b.run(Capability::Ocr, json!({})).await.result.is_ok());
    tokio::time::sleep(Duration::from_millis(2500)).await;
    assert_eq!(f.scheduler.resident(), ["fake-ocr"]);
    assert!(wait_until(|| f.scheduler.resident().is_empty(), Duration::from_secs(5)).await);
    let stored = std::fs::read_to_string(f.path("state/ai-memory.json")).unwrap();
    assert!(stored.contains("\"idle_unload_seconds\": 2"));
}

#[tokio::test]
async fn control_lists_selects_and_disables() {
    let f = start(None);
    let mut b = connect(&f).await;
    let services = b.control("ListServices", json!({})).await.unwrap();
    let ocr = services
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["id"] == "ocr")
        .unwrap()
        .clone();
    assert_eq!(ocr["state"], "ready");
    assert_eq!(ocr["model"], "fake-ocr");
    let caps = b
        .control(
            "GetCapabilities",
            json!({"capabilities": ["ocr", "translation"]}),
        )
        .await
        .unwrap();
    assert_eq!(caps.as_object().unwrap().len(), 2);
    assert_eq!(caps["ocr"]["state"], "ready");
    assert_eq!(caps["translation"]["state"], "unavailable");
    assert_eq!(caps["ocr"]["limits"]["max_side"], 16384);
    let models = b
        .control("ListModels", json!({"service": "embeddings"}))
        .await
        .unwrap();
    assert_eq!(models.as_array().unwrap().len(), 1);
    assert_eq!(models[0]["selected_for"], json!(["embeddings"]));
    let wrong = b
        .control(
            "SelectModel",
            json!({"service": "ocr", "model": "fake-embed"}),
        )
        .await
        .unwrap_err();
    assert_eq!(wrong.error, ErrorName::InvalidInput);
    b.control(
        "SelectModel",
        json!({"service": "ocr", "model": "fake-ocr"}),
    )
    .await
    .unwrap();
    b.control(
        "SetServiceEnabled",
        json!({"service": "ocr", "enabled": false}),
    )
    .await
    .unwrap();
    let disabled = b.run(Capability::Ocr, json!({})).await;
    assert_eq!(failure(&disabled).error, ErrorName::Disabled);
    let unsupported = b
        .control("SetRuntime", json!({"service": "ocr", "runtime": "cuda"}))
        .await
        .unwrap_err();
    assert_eq!(unsupported.error, ErrorName::Unsupported);
    let install = b
        .control(
            "InstallModel",
            json!({"model": "x", "options": {"mystery": true}}),
        )
        .await
        .unwrap_err();
    assert_eq!(install.error, ErrorName::Unsupported);
    let choices = std::fs::read_to_string(f.path("state/ai-services.json")).unwrap();
    assert!(choices.contains("\"ocr\""));
}

#[tokio::test]
async fn only_the_broker_executable_may_connect() {
    let f = start(Some(PathBuf::from("/usr/bin/true")));
    let stream = tokio::net::UnixStream::connect(&f.socket).await.unwrap();
    let channel = AsyncChannel::new(stream);
    let _ = channel
        .send(Frame::new(Message::Hello {
            role: Role::Broker,
            version: PROTOCOL_VERSION,
        }))
        .await;
    let reply = tokio::time::timeout(Duration::from_secs(5), channel.recv())
        .await
        .unwrap();
    assert!(reply.is_err(), "refused peers get no Hello");
    let g = start(None);
    let stream = tokio::net::UnixStream::connect(&g.socket).await.unwrap();
    let channel = AsyncChannel::new(stream);
    channel
        .send(Frame::new(Message::Hello {
            role: Role::Broker,
            version: PROTOCOL_VERSION + 1,
        }))
        .await
        .unwrap();
    assert!(channel.recv().await.is_err());
}

/// Real cgroup v2 delegation and a real OOM kill in a worker leaf. Run it in
/// a delegated scope:
///
/// ```sh
/// systemd-run --user --scope -p Delegate=yes -p MemoryMax=2G \
///   env ENZIMOS_TEST_DELEGATED=1 <ai_socket test binary> --exact \
///   delegated_worker_leaf_reports_out_of_memory --nocapture
/// ```
#[tokio::test]
async fn delegated_worker_leaf_reports_out_of_memory() {
    if std::env::var_os("ENZIMOS_TEST_DELEGATED").is_none() {
        eprintln!("skipped: needs a delegated cgroup (see the doc comment)");
        return;
    }
    let f = start_with(None, true);
    let own = std::fs::read_to_string("/proc/self/cgroup").unwrap();
    assert!(own.trim_end().ends_with("/supervisor"), "{own}");
    let mut b = connect(&f).await;
    let small = b
        .run(Capability::Ocr, json!({"fake": "alloc", "mib": 32}))
        .await;
    assert!(small.result.is_ok(), "{:?}", small.result.err());
    let log = f.log();
    assert!(
        log.contains("/workers/fake-ocr oom_score_adj=1000"),
        "{log}"
    );
    // The leaf allows max(500 * 1.5, 256) = 750 MiB; 1 GiB is OOM-killed there.
    let oom = b
        .run(Capability::Ocr, json!({"fake": "alloc", "mib": 1024}))
        .await;
    let e = failure(&oom);
    assert_eq!(
        (e.error, e.reason.as_deref()),
        (ErrorName::Internal, Some("worker-out-of-memory"))
    );
    assert!(b.run(Capability::Ocr, json!({})).await.result.is_ok());
}

#[tokio::test]
async fn transcription_uses_the_existing_speech_path() {
    let f = start(None);
    f.scheduler.set_transcriber(Transcriber {
        model: Arc::new(|| Some("whisper-base".to_owned())),
        run: Arc::new(|wav, language| {
            Box::pin(async move {
                let mut r = Map::new();
                r.insert("text".into(), json!(format!("{} bytes", wav.len())));
                r.insert("language".into(), json!(language));
                r.insert("model".into(), json!("whisper-base"));
                Ok(r)
            })
        }),
    });
    let mut b = connect(&f).await;
    let caps = b.control("GetCapabilities", json!({})).await.unwrap();
    assert_eq!(caps["transcription"]["state"], "ready");
    let raw = b
        .run(
            Capability::Transcription,
            json!({"fixture_sample_rate": 16000}),
        )
        .await;
    let (result, _) = raw.result.unwrap();
    assert_eq!(result["text"], "48 bytes");
    assert!(raw.phases.contains(&Phase::Running));
    let wrong = b
        .run(
            Capability::Transcription,
            json!({"fixture_sample_rate": 48000}),
        )
        .await;
    assert_eq!(failure(&wrong).error, ErrorName::Unsupported);
    b.control(
        "SetServiceEnabled",
        json!({"service": "transcription", "enabled": false}),
    )
    .await
    .unwrap();
    let off = b.run(Capability::Transcription, json!({})).await;
    assert_eq!(failure(&off).error, ErrorName::Disabled);
}

#[tokio::test]
async fn install_and_remove_run_the_model_tool() {
    use std::os::unix::fs::PermissionsExt as _;
    let f = start(None);
    std::fs::write(
        f.path("model-tool"),
        "#!/bin/sh\n\
         echo \"$@\" >> \"$(dirname \"$0\")/tool.log\"\n\
         case \"$3\" in\n\
           ok) echo 'progress 0 100'; echo 'progress 60 100'; echo 'progress 100 100';;\n\
           missing) echo 'the model is not offered: unknown' >&2; exit 1;;\n\
           slow) exec sleep 30;;\n\
         esac\n",
    )
    .unwrap();
    std::fs::set_permissions(f.path("model-tool"), std::fs::Permissions::from_mode(0o755)).unwrap();
    let mut b = connect(&f).await;

    let id = b.next;
    assert_eq!(
        b.control(
            "InstallModel",
            json!({"model": "ok", "options": {"allow_metered": true}})
        )
        .await
        .unwrap(),
        json!({})
    );
    let done = b.outcome(id).await;
    assert!(done.phases.iter().all(|p| *p == Phase::Running));
    assert_eq!(done.phases.len(), 3);
    assert_eq!(done.result.as_ref().unwrap().0["model"], "ok");
    let log = std::fs::read_to_string(f.path("tool.log")).unwrap();
    assert!(log.contains("catalog-v2 install ok --allow-metered"));

    let id = b.next;
    b.control("InstallModel", json!({"model": "missing"}))
        .await
        .unwrap();
    assert_eq!(failure(&b.outcome(id).await).error, ErrorName::NotInstalled);

    let id = b.next;
    b.control("InstallModel", json!({"model": "slow"}))
        .await
        .unwrap();
    b.channel
        .send(Frame::new(Message::Cancel { id }))
        .await
        .unwrap();
    assert_eq!(failure(&b.outcome(id).await).error, ErrorName::Cancelled);

    let system = b
        .control("RemoveModel", json!({"model": "fake-ocr"}))
        .await
        .unwrap_err();
    assert_eq!(system.error, ErrorName::Denied);
    let unknown = b
        .control("RemoveModel", json!({"model": "nope"}))
        .await
        .unwrap_err();
    assert_eq!(unknown.error, ErrorName::NotInstalled);
    let bad = b
        .control("InstallModel", json!({"model": "../x"}))
        .await
        .unwrap_err();
    assert_eq!(bad.error, ErrorName::InvalidInput);
}

#[tokio::test]
async fn model_tables_changed_outside_the_service_apply_without_a_restart() {
    let f = start(None);
    let mut b = connect(&f).await;
    let shipped = std::fs::read_to_string(f.path("ai-models.json")).unwrap();
    let mut table: Value = serde_json::from_str(&shipped).unwrap();
    // Package and command-line installs replace the table file in one rename.
    let publish = |table: &Value| {
        let pending = f.path("ai-models.json.pending");
        std::fs::write(&pending, table.to_string()).unwrap();
        std::fs::rename(&pending, f.path("ai-models.json")).unwrap();
    };
    assert!(pid(&b.run(Capability::Ocr, json!({})).await) > 0);

    let ocr = table["models"]
        .as_object_mut()
        .unwrap()
        .remove("fake-ocr")
        .unwrap();
    publish(&table);
    let gone = b.run(Capability::Ocr, json!({})).await;
    assert_eq!(failure(&gone).error, ErrorName::NotInstalled);
    let caps = b
        .control("GetCapabilities", json!({"capabilities": ["ocr"]}))
        .await
        .unwrap();
    assert_eq!(caps["ocr"]["state"], "unavailable");

    table["models"]["fake-ocr"] = ocr;
    publish(&table);
    let listed = b
        .control("ListModels", json!({"service": "ocr"}))
        .await
        .unwrap();
    assert_eq!(listed[0]["id"], "fake-ocr");
    assert!(pid(&b.run(Capability::Ocr, json!({})).await) > 0);

    // An unchanged table is not re-read or announced again.
    let mut changes = f.scheduler.subscribe();
    b.control("ListModels", json!({"service": "ocr"}))
        .await
        .unwrap();
    assert!(changes.try_recv().is_err());
    publish(&table);
    b.control("ListModels", json!({"service": "ocr"}))
        .await
        .unwrap();
    assert!(changes.try_recv().unwrap().contains(&"models".to_owned()));
}
