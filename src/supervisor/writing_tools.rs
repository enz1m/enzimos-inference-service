// SPDX-License-Identifier: MIT
use super::{Abort, Supervisor, policy};
use crate::scheduler::Scheduler;
use enzimos_ai_ipc::{ErrorName, Failure, Frame, MAX_TRANSFORM_OUTPUT, Message, Phase};
use http_body_util::{BodyExt, Full};
use hyper::{Request, body::Bytes, client::conn::http1};
use hyper_util::rt::TokioIo;
use serde_json::Value;
use std::time::{Duration, Instant};
use tokio::{net::UnixStream, sync::mpsc};

const PATH: &str = "/v1/chat/completions";
const WIRE_LIMIT: usize = 1024 * 1024;
const PARTIAL_INTERVAL: Duration = Duration::from_millis(100);
const MAX_PARTIALS: u32 = 32;

impl Supervisor {
    pub(crate) fn app_text_model(&self) -> Option<String> {
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let id = state.config["default_model"].as_str()?;
        state.config["models"].get(id)?;
        Some(id.to_owned())
    }

    pub(crate) async fn transform_text(
        &self,
        scheduler: &Scheduler,
        body: Value,
        out: &mpsc::UnboundedSender<Frame>,
        id: u64,
    ) -> Result<(String, String), Failure> {
        self.generate_app_text(
            scheduler,
            enzimos_ai_ipc::Capability::Text,
            body,
            out,
            id,
            |path, body| {
                stream(path, body, |text| {
                    let _ = out.send(Frame::new(Message::PartialText {
                        id,
                        text: text.to_owned(),
                    }));
                })
            },
        )
        .await
    }

    pub(crate) async fn generate_app_text<T, F, Fut>(
        &self,
        scheduler: &Scheduler,
        capability: enzimos_ai_ipc::Capability,
        body: Value,
        out: &mpsc::UnboundedSender<Frame>,
        id: u64,
        stream: F,
    ) -> Result<(T, String), Failure>
    where
        F: FnOnce(std::path::PathBuf, Value) -> Fut,
        Fut: std::future::Future<Output = Result<T, Failure>>,
    {
        let busy = || Failure::busy("local text engine busy", 1000);
        let mut engine = self.engine.try_write().map_err(|_| busy())?;
        let config = {
            let state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if state.jobs != 0 {
                return Err(busy());
            }
            state.config.clone()
        };
        let mut body = body
            .as_object()
            .cloned()
            .ok_or_else(|| Failure::internal("internal"))?;
        let model = policy::check_request(PATH, &mut body, &config)
            .map_err(|_| Failure::new(ErrorName::NotInstalled, "no local text model"))?;
        let limit_mib = policy::memory_mib(&config) as u64;
        let weights_mib = config["models"][&model]["path"]
            .as_str()
            .and_then(|path| std::fs::metadata(path).ok())
            .map_or(limit_mib, |meta| meta.len().div_ceil(1 << 20));
        if weights_mib > limit_mib {
            return Err(Failure::internal("worker-out-of-memory"));
        }
        // Retire the Assistant's process before measuring memory for a fresh worker.
        self.stop(&mut engine).await;
        let (_reservation, _job) =
            scheduler.admit_app_text(capability, limit_mib, weights_mib, |budget| {
                self.admit_with_budget(Some(budget)).map_err(|()| busy())
            })?;
        let mut abort = Abort {
            supervisor: self,
            armed: true,
        };
        let preempt = self.app_text_preempt.notified();
        let generate = async {
            let _ = out.send(Frame::new(Message::Progress {
                id,
                phase: Phase::Loading,
                fraction: -1.0,
            }));
            // The broker stream cannot retry once it owns the output pipe.
            // Keep larger input on the engine that can preflight its context.
            let small_enough = serde_json::to_vec(&body).is_ok_and(|bytes| bytes.len() <= 2048);
            if !small_enough
                || !self
                    .try_openvino_text(&mut engine, &config, &model, PATH, &body)
                    .await
            {
                self.start(&mut engine, &model).await.map_err(|e| match e {
                    super::Failure::ModelLoad("model-out-of-memory") => {
                        Failure::internal("worker-out-of-memory")
                    }
                    _ => Failure::internal("worker-crashed"),
                })?;
            }
            let body = Value::Object(body);
            self.ensure_request_context(&mut engine, &model, PATH, &body)
                .await
                .map_err(|_| Failure::internal("worker-crashed"))?;
            let _ = out.send(Frame::new(Message::Progress {
                id,
                phase: Phase::Running,
                fraction: -1.0,
            }));
            let result = stream(self.engine_socket(), body).await;
            self.stop(&mut engine).await;
            let out_of_memory = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .failure
                .as_deref()
                == Some(super::MEMORY_BUDGET_EXCEEDED);
            if result.is_err() && out_of_memory {
                return Err(Failure::internal("worker-out-of-memory"));
            }
            result
        };
        let result = tokio::select! {
            biased;
            () = preempt => return Err(Failure::new(ErrorName::Cancelled, "speech requested the runtime")),
            result = generate => result,
        };
        abort.armed = engine.child.is_some();
        result.map(|text| (text, model))
    }
}

pub(super) struct ConnectionTask(tokio::task::JoinHandle<()>);

impl Drop for ConnectionTask {
    fn drop(&mut self) {
        self.0.abort();
    }
}

pub(super) async fn open_stream(
    path: std::path::PathBuf,
    body: Value,
) -> Result<(hyper::body::Incoming, ConnectionTask), Failure> {
    let bad_reply = || Failure::internal("worker-crashed");
    let socket = UnixStream::connect(path).await.map_err(|_| bad_reply())?;
    let (mut client, connection) = http1::handshake(TokioIo::new(socket))
        .await
        .map_err(|_| bad_reply())?;
    let _task = ConnectionTask(tokio::spawn(async move {
        let _ = connection.await;
    }));
    let request = Request::post(PATH)
        .header("Host", "localhost")
        .header("Content-Type", "application/json")
        .header("Connection", "close")
        .body(Full::new(Bytes::from(body.to_string())))
        .map_err(|_| bad_reply())?;
    let reply = client
        .send_request(request)
        .await
        .map_err(|_| bad_reply())?;
    if !reply.status().is_success() {
        return Err(if reply.status() == 400 {
            Failure::new(ErrorName::InvalidInput, "text does not fit the local model")
        } else {
            bad_reply()
        });
    }
    Ok((reply.into_body(), _task))
}

async fn stream(
    path: std::path::PathBuf,
    body: Value,
    mut partial: impl FnMut(&str),
) -> Result<String, Failure> {
    let bad_reply = || Failure::internal("worker-crashed");
    let (mut body, _task) = open_stream(path, body).await?;
    let mut line = Vec::new();
    let mut total = 0;
    let mut text = String::new();
    let mut last_partial = None;
    let mut partials = 0;
    let mut finished = false;
    while let Some(frame) = body.frame().await {
        let Ok(bytes) = frame.map_err(|_| bad_reply())?.into_data() else {
            continue;
        };
        total += bytes.len();
        if total > WIRE_LIMIT {
            return Err(Failure::new(
                ErrorName::TooLarge,
                "model response exceeded wire limit",
            ));
        }
        for piece in bytes.split_inclusive(|&byte| byte == b'\n') {
            line.extend_from_slice(piece);
            if piece.last() != Some(&b'\n') {
                continue;
            }
            if let Some(data) = line.strip_prefix(b"data:") {
                let data = data.trim_ascii();
                if data == b"[DONE]" {
                    return if finished && !text.trim().is_empty() {
                        Ok(text)
                    } else {
                        Err(bad_reply())
                    };
                }
                let event: Value = serde_json::from_slice(data).map_err(|_| bad_reply())?;
                if event.get("error").is_some() {
                    return Err(bad_reply());
                }
                let choice = &event["choices"][0];
                match choice["finish_reason"].as_str() {
                    Some("length") => {
                        return Err(Failure::new(
                            ErrorName::TooLarge,
                            "model output token limit reached",
                        ));
                    }
                    Some("stop") => finished = true,
                    Some(_) => return Err(bad_reply()),
                    None => {}
                }
                if let Some(delta) = choice["delta"]["content"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                {
                    text.push_str(&delta.replace('\0', "�"));
                    if text.len() > MAX_TRANSFORM_OUTPUT {
                        return Err(Failure::new(
                            ErrorName::TooLarge,
                            "transformed text exceeded byte limit",
                        ));
                    }
                    if partials < MAX_PARTIALS
                        && last_partial
                            .is_none_or(|last: Instant| last.elapsed() >= PARTIAL_INTERVAL)
                    {
                        partial(&text);
                        last_partial = Some(Instant::now());
                        partials += 1;
                    }
                }
            }
            line.clear();
        }
    }
    Err(bad_reply())
}
