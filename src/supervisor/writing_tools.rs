// SPDX-License-Identifier: MIT
use super::{Abort, Supervisor, policy};
use crate::scheduler::Scheduler;
use enzimos_ai_ipc::{ErrorName, Failure, Frame, MAX_TRANSFORM_OUTPUT, Message, Phase};
use http_body_util::{BodyExt, Full};
use hyper::{Request, body::Bytes, client::conn::http1};
use hyper_util::rt::TokioIo;
use serde_json::{Map, Value, json};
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

    pub(super) async fn writing_completion(
        &self,
        mut body: Map<String, Value>,
    ) -> Result<Option<(u16, Value)>, super::Failure> {
        body.remove("enzimos_writing");
        body.insert("stream".into(), Value::Bool(true));
        let scheduler = self
            .idle_policy
            .lock()
            .unwrap()
            .upgrade()
            .ok_or_else(|| super::unavailable("Writing unavailable"))?;
        let (out, _) = mpsc::unbounded_channel();
        let reply = match self
            .transform_text(&scheduler, Value::Object(body), &out, 0)
            .await
        {
            Ok((text, model)) => (
                200,
                json!({"model": model, "choices": [{"finish_reason": "stop", "message": {"role":"assistant", "content":text}}]}),
            ),
            Err(error) if error.error == ErrorName::TooLarge => {
                (413, json!({"error":"writing-too-long"}))
            }
            Err(error) if error.error == ErrorName::Busy => (429, json!({"error":"writing-busy"})),
            Err(_) => (503, json!({"error":"writing-runtime-unavailable"})),
        };
        Ok(Some(reply))
    }

    pub(crate) async fn transform_text(
        &self,
        scheduler: &Scheduler,
        mut body: Value,
        out: &mpsc::UnboundedSender<Frame>,
        id: u64,
    ) -> Result<(String, String), Failure> {
        let runtime = scheduler
            .service_runtime("text")
            .unwrap_or_else(|| "auto".into());
        let fields = body
            .as_object_mut()
            .ok_or_else(|| Failure::internal("internal"))?;
        let friendly = fields.remove("enzimos_friendly") == Some(Value::Bool(true));
        let chars = fields
            .remove("enzimos_selection_chars")
            .and_then(|n| n.as_u64());
        // Longer edits can lose facts on this model even before the NPU reaches its limit.
        let skip_npu = matches!(runtime.as_str(), "auto" | "openvino-npu")
            && (friendly || chars.is_some_and(|n| n > 128))
            && body["model"]
                .as_str()
                .map(str::to_owned)
                .or_else(|| self.app_text_model())
                .as_deref()
                == Some(super::openvino::TEXT_LEGACY);
        let run = |runtime, skip_npu: bool| {
            let mut body = body.clone();
            if skip_npu {
                body["enzimos_skip_npu"] = Value::Bool(true);
            }
            self.generate_app_text(
                scheduler,
                enzimos_ai_ipc::Capability::Text,
                body,
                out,
                id,
                runtime,
                |path, body| async move {
                    let check = body["model"] == super::openvino::TEXT_LEGACY
                        && self.state.lock().unwrap().backend.as_deref() == Some("openvino-npu");
                    let text = stream(path, body, |text| {
                        if check {
                            return;
                        }
                        let _ = out.send(Frame::new(Message::PartialText {
                            id,
                            text: text.to_owned(),
                        }));
                    })
                    .await
                    .map_err(|error| {
                        if check && error.error == ErrorName::Internal {
                            Failure::new(ErrorName::Unsupported, "incomplete text edit")
                        } else {
                            error
                        }
                    })?;
                    if check && (text.contains("</think>") || text.contains("<think>")) {
                        return Err(Failure::new(ErrorName::Unsupported, "incomplete text edit"));
                    }
                    Ok(text)
                },
            )
        };
        if skip_npu {
            return run(Some("auto"), true).await;
        }
        let result = run(Some(runtime.as_str()), false).await;
        if !result
            .as_ref()
            .is_err_and(|e| matches!(e.error, ErrorName::TooLarge | ErrorName::Unsupported))
        {
            return result;
        }
        if runtime == "openvino-npu" {
            return run(Some("auto"), true).await;
        }
        if runtime == "auto"
            && self
                .state
                .lock()
                .unwrap()
                .backend
                .as_deref()
                .is_some_and(|id| id.starts_with("openvino-"))
        {
            return run(None, false).await;
        }
        result
    }

    pub(crate) async fn generate_app_text<T, F, Fut>(
        &self,
        scheduler: &Scheduler,
        capability: enzimos_ai_ipc::Capability,
        body: Value,
        out: &mpsc::UnboundedSender<Frame>,
        id: u64,
        choice: Option<&str>,
        stream: F,
    ) -> Result<(T, String), Failure>
    where
        F: FnOnce(std::path::PathBuf, Value) -> Fut,
        Fut: std::future::Future<Output = Result<T, Failure>>,
    {
        let busy = || Failure::busy("local text engine busy", 1000);
        let mut engine = match self.engine.try_write() {
            Ok(engine) => engine,
            Err(_)
                if self
                    .calibration_active
                    .load(std::sync::atomic::Ordering::Acquire) =>
            {
                // Yield background qualification just as a foreground chat would.
                let _foreground = self.admit().map_err(|_| busy())?;
                self.engine.write().await
            }
            Err(_) => return Err(busy()),
        };
        let mut config = {
            let state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if state.jobs != 0 {
                return Err(busy());
            }
            state.config.clone()
        };
        let runtime = choice.unwrap_or("auto");
        config["backend"] = json!(runtime);
        config["gpu_device"] = Value::Null;
        let mut body = body
            .as_object()
            .cloned()
            .ok_or_else(|| Failure::internal("internal"))?;
        let model = policy::check_request(PATH, &mut body, &config)
            .map_err(|_| Failure::new(ErrorName::NotInstalled, "no local text model"))?;
        if body.contains_key("enzimos_skip_npu") {
            config["processing_unit"] = json!("auto");
        }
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
            // Auto keeps larger input on the engine that can preflight its context.
            let small_enough = serde_json::to_vec(&body).is_ok_and(|bytes| bytes.len() <= 2048);
            let pinned = super::openvino::text_unit(runtime).is_some();
            let penalty = body.remove("repeat_penalty");
            let native = choice.is_some()
                && (pinned || small_enough)
                && self
                    .try_openvino_text(&mut engine, &config, &model, PATH, &body)
                    .await;
            body.remove("enzimos_skip_npu");
            if native {
                if let Some(penalty) = penalty {
                    body.insert("repetition_penalty".into(), penalty);
                }
                // NPU compilation reserves 256 output tokens. A length finish is an error.
                if self.state.lock().unwrap().backend.as_deref() == Some("openvino-npu")
                    && body["max_tokens"].as_u64().is_some_and(|n| n > 256)
                {
                    body.insert("max_tokens".into(), json!(256));
                }
            } else {
                if pinned {
                    self.state.lock().unwrap().failure = Some("text-runtime-unavailable".into());
                    return Err(Failure::new(
                        ErrorName::Unsupported,
                        "selected text runtime unavailable",
                    ));
                }
                if let Some(penalty) = penalty {
                    body.insert("repeat_penalty".into(), penalty);
                }
                let loaded = if runtime == "auto" {
                    self.start(&mut engine, &model).await
                } else {
                    self.start_on(&mut engine, &model, Some(runtime)).await
                };
                loaded.map_err(|e| match e {
                    super::Failure::ModelLoad("model-out-of-memory") => {
                        Failure::internal("worker-out-of-memory")
                    }
                    _ => {
                        self.state.lock().unwrap().failure =
                            Some("text-runtime-unavailable".into());
                        Failure::internal("worker-crashed")
                    }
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
            let mut state = self.state.lock().unwrap();
            if result.is_ok()
                && matches!(
                    state.failure.as_deref(),
                    Some("writing-too-long" | "text-runtime-unavailable")
                )
            {
                state.failure = None;
            }
            let out_of_memory = state.failure.as_deref() == Some(super::MEMORY_BUDGET_EXCEEDED);
            if native && let Err(error) = &result {
                if matches!(error.error, ErrorName::InvalidInput | ErrorName::TooLarge) {
                    state.failure = Some("writing-too-long".into());
                    return Err(Failure::new(
                        ErrorName::TooLarge,
                        "text too long for this processing unit",
                    ));
                }
                if pinned {
                    state.failure = Some("text-runtime-unavailable".into());
                }
            }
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
