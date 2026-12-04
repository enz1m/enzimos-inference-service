// SPDX-License-Identifier: MIT
//! A fake enzimos-inference speaking enzimos-ai-ipc with canned results.
//!
//! Input bytes steer it: `SLOW…` waits until cancelled (or 60 s), `CRASH…`
//! fails with `worker-crashed`, anything else succeeds at once. It records
//! every job and cancel for assertions.
#![allow(
    dead_code,
    unreachable_pub,
    missing_docs,
    reason = "test fixture shared by several targets"
)]
use enzimos_ai_ipc::{
    AsyncChannel, Capability, Failure, Frame, Job, Message, PROTOCOL_VERSION, Phase, Role,
};
use serde_json::{Map, Value, json};
use std::collections::HashSet;
use std::os::fd::{AsFd, OwnedFd};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

#[derive(Debug, Default)]
pub struct Log {
    pub jobs: Vec<Job>,
    pub cancels: Vec<u64>,
    pub controls: Vec<(String, Map<String, Value>)>,
    pub keep_warm: Vec<(String, u32)>,
    pub input_bytes: Vec<Vec<u8>>,
}

#[derive(Clone, Default)]
pub struct Fake {
    pub log: Arc<Mutex<Log>>,
    cancelled: Arc<Mutex<HashSet<u64>>>,
    kill: Arc<tokio::sync::Notify>,
}

fn read_all(fd: &OwnedFd) -> Vec<u8> {
    let mut out = Vec::new();
    let mut buf = [0u8; 65536];
    let mut off = 0u64;
    while let Ok(n) = rustix::io::pread(fd.as_fd(), &mut buf, off) {
        if n == 0 {
            break;
        }
        out.extend_from_slice(&buf[..n]);
        off += n as u64;
    }
    out
}

fn sealed(bytes: &[u8]) -> OwnedFd {
    use rustix::fs::{MemfdFlags, SealFlags};
    let fd = rustix::fs::memfd_create("fake", MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING)
        .expect("memfd");
    rustix::io::write(&fd, bytes).expect("write");
    rustix::fs::fcntl_add_seals(
        &fd,
        SealFlags::WRITE | SealFlags::GROW | SealFlags::SHRINK | SealFlags::SEAL,
    )
    .expect("seal");
    fd
}

fn result(job: &Job, input: &[u8]) -> (Map<String, Value>, Vec<OwnedFd>) {
    let v = match job.capability {
        Capability::Ocr => json!({
            "text": format!("fake:{}", input.len()), "width": 64, "height": 32,
            "language": "en", "model": "fake-ocr",
            "lines": [{"text": format!("fake:{}", input.len()), "box": [1, 2, 30, 10],
                       "confidence": 0.9, "block": 0}],
        }),
        Capability::RemoveBackground => {
            json!({"cutout": 0, "box": [0, 0, 4, 4], "width": 4, "height": 4, "model": "fake-cut"})
        }
        Capability::Segment => {
            json!({"mask": 0, "box": job.options["boxes"][0], "width": 4, "height": 4, "model": "fake-sam"})
        }
        Capability::Embeddings => json!({
            "space": "fake-1", "dimensions": 2, "count": job.texts.len(),
            "vectors": job.texts.iter().map(|_| json!([0.6, 0.8])).collect::<Vec<_>>(),
            "truncated": job.texts.iter().map(|_| false).collect::<Vec<_>>(),
        }),
        Capability::Transcription => {
            json!({"text": "hello", "language": "en", "model": "fake-asr"})
        }
        Capability::Translation => {
            json!({"translations": job.texts, "source": "en", "target": job.target, "model": "fake-mt"})
        }
        Capability::Text => {
            json!({"text": "Transformed text", "model": "fixture", "prompt_version": 1})
        }
        Capability::Chat => json!({"model": "fake-chat"}),
        Capability::Speech => {
            json!({"sample_rate": 24000, "duration_ms": 10, "voice": "fake", "model": "fake-tts"})
        }
        Capability::VisionDetect => {
            json!({"objects": [], "vocabulary": "coco-80", "width": 4, "height": 4, "model": "fake-det"})
        }
        Capability::VisionLabels => {
            json!({"labels": [{"label": "cat", "label_id": "n1", "confidence": 0.7}], "vocabulary": "imagenet", "model": "fake-cls"})
        }
    };
    let fds = if matches!(
        job.capability,
        Capability::RemoveBackground | Capability::Segment
    ) {
        vec![sealed(b"\x89PNG fake")]
    } else {
        Vec::new()
    };
    (v.as_object().cloned().unwrap_or_default(), fds)
}

fn control_reply(method: &str) -> Result<Value, Failure> {
    Ok(match method {
        "GetCapabilities" => json!({
            "chat": {"state": "ready", "model": {"id": "fake-chat"}},
            "ocr": {"state": "ready", "languages": ["en"], "quality": "standard", "speed": "fast",
                    "model": {"id": "fake-ocr", "title": "Fake OCR", "license": "Apache-2.0", "bytes": 1234}},
            "translation": {"state": "installable", "download_bytes": 5000, "languages": []},
        }),
        "ListServices" => json!([{"id": "ocr", "title": "Text recognition", "state": "ready",
            "enabled": true, "model": "fake-ocr", "runtime": "cpu",
            "runtimes": [{"id": "cpu", "available": true, "qualified": true, "selected": true}],
            "resident": false, "memory_mib": 120, "languages": ["en"]}]),
        "GetMemoryPolicy" | "SetMemoryPolicy" => json!({"revision": "r1", "cap_mib": 2400,
            "default_cap_mib": 2400, "min_cap_mib": 1024, "safe_max_cap_mib": 4800,
            "ram_total_mib": 16000, "ram_available_mib": 9000, "gpus": [], "gpu_cap_mib": 0,
            "gpu_safe_max_mib": 0, "used_mib": 0, "idle_unload_seconds": 15,
            "idle_unload_min": 2, "idle_unload_max": 600}),
        "ListVoices" => {
            json!([{"id": "fake", "title": "Fake", "language": "en", "installed": true, "sample_rate": 24000}])
        }
        "SetRuntime" | "SelectModel" | "SetServiceEnabled" | "RemoveModel" => Value::Null,
        "Benchmark" => json!({"job": true}),
        _ => {
            return Err(Failure::new(
                enzimos_ai_ipc::ErrorName::Unsupported,
                "not in the fake",
            ));
        }
    })
}

impl Fake {
    /// Listens on `path` until the runtime ends.
    pub fn spawn(path: &Path) -> Self {
        let fake = Self::default();
        let listener = tokio::net::UnixListener::bind(path).expect("bind fake inference");
        let f = fake.clone();
        tokio::spawn(async move {
            while let Ok((stream, _)) = listener.accept().await {
                let f = f.clone();
                tokio::spawn(async move { f.serve(stream).await });
            }
        });
        fake
    }

    /// Drops every open connection, like a restarting service.
    pub fn kill_connections(&self) {
        self.kill.notify_waiters();
    }

    pub fn jobs(&self) -> Vec<Job> {
        self.log.lock().expect("log").jobs.clone()
    }

    pub fn cancels(&self) -> Vec<u64> {
        self.log.lock().expect("log").cancels.clone()
    }

    async fn serve(self, stream: tokio::net::UnixStream) {
        let chan = Arc::new(AsyncChannel::new(stream));
        let send = Arc::new(tokio::sync::Mutex::new(()));
        match chan.recv().await {
            Ok(Frame {
                message:
                    Message::Hello {
                        role: Role::Broker, ..
                    },
                ..
            }) => {}
            _ => return,
        }
        let _ = chan
            .send(Frame::new(Message::Hello {
                role: Role::Inference,
                version: PROTOCOL_VERSION,
            }))
            .await;
        loop {
            let frame = tokio::select! {
                f = chan.recv() => match f {
                    Ok(f) => f,
                    Err(_) => break,
                },
                () = self.kill.notified() => {
                    let _ = rustix::net::shutdown(chan.stream(), rustix::net::Shutdown::Both);
                    break;
                }
            };
            let (c, sl) = (Arc::clone(&chan), Arc::clone(&send));
            let out = move |m: Message, fds: Vec<OwnedFd>| {
                let chan = Arc::clone(&c);
                let send = Arc::clone(&sl);
                async move {
                    let _g = send.lock().await;
                    let _ = chan.send(Frame::with_fds(m, fds)).await;
                }
            };
            match frame.message {
                Message::Submit(job) => {
                    let input = frame.fds.first().map(read_all).unwrap_or_default();
                    {
                        let mut log = self.log.lock().expect("log");
                        log.jobs.push(job.clone());
                        log.input_bytes.push(input.clone());
                    }
                    let me = self.clone();
                    let fds = frame.fds;
                    tokio::spawn(async move {
                        let id = job.id;
                        if job.capability == Capability::Speech
                            && let Some(pipe) = fds.first()
                        {
                            let _ = rustix::io::write(pipe, &[0u8; 64]);
                        }
                        if job.capability == Capability::Chat
                            && let Some(pipe) = fds.first()
                        {
                            let _ = rustix::io::write(pipe, b"{\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}\n");
                        }
                        drop(fds);
                        if input.starts_with(b"SLOW") {
                            out(
                                Message::Progress {
                                    id,
                                    phase: Phase::Queued,
                                    fraction: -1.0,
                                },
                                vec![],
                            )
                            .await;
                            for _ in 0..600 {
                                if me.cancelled.lock().expect("c").contains(&id) {
                                    out(
                                        Message::Failed {
                                            id,
                                            failure: Failure::new(
                                                enzimos_ai_ipc::ErrorName::Cancelled,
                                                "cancelled",
                                            ),
                                        },
                                        vec![],
                                    )
                                    .await;
                                    return;
                                }
                                tokio::time::sleep(Duration::from_millis(100)).await;
                            }
                        }
                        if input.starts_with(b"CRASH") {
                            out(
                                Message::Failed {
                                    id,
                                    failure: Failure::internal("worker-crashed"),
                                },
                                vec![],
                            )
                            .await;
                            return;
                        }
                        out(
                            Message::Progress {
                                id,
                                phase: Phase::Loading,
                                fraction: -1.0,
                            },
                            vec![],
                        )
                        .await;
                        out(
                            Message::Progress {
                                id,
                                phase: Phase::Running,
                                fraction: 0.5,
                            },
                            vec![],
                        )
                        .await;
                        let (result, fds) = result(&job, &input);
                        out(Message::Done { id, result }, fds).await;
                    });
                }
                Message::Cancel { id } => {
                    self.log.lock().expect("log").cancels.push(id);
                    self.cancelled.lock().expect("c").insert(id);
                }
                Message::KeepWarm {
                    capability,
                    seconds,
                    ..
                } => {
                    self.log
                        .lock()
                        .expect("log")
                        .keep_warm
                        .push((capability, seconds));
                }
                Message::Control { id, method, args } => {
                    self.log
                        .lock()
                        .expect("log")
                        .controls
                        .push((method.clone(), args));
                    let reply = control_reply(&method);
                    let is_job = method == "Benchmark";
                    let (ok, failure) = match reply {
                        Ok(v) => (Some(v), None),
                        Err(f) => (None, Some(f)),
                    };
                    out(
                        Message::ControlReply {
                            id,
                            ok,
                            failure: failure.clone(),
                        },
                        vec![],
                    )
                    .await;
                    if is_job && failure.is_none() {
                        out(
                            Message::Progress {
                                id,
                                phase: Phase::Running,
                                fraction: 0.5,
                            },
                            vec![],
                        )
                        .await;
                        let result = json!({"runtime": "cpu", "model": "fake-ocr", "ok": true,
                            "load_ms": 5, "first_result_ms": 7, "total_ms": 9,
                            "peak_memory_mib": 100, "throughput": 3.5, "unit": "images/s"});
                        out(
                            Message::Done {
                                id,
                                result: result.as_object().cloned().unwrap_or_default(),
                            },
                            vec![],
                        )
                        .await;
                    }
                }
                _ => {}
            }
        }
    }
}
