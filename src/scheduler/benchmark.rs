// SPDX-License-Identifier: MIT
use super::{Scheduler, lock, profiles::Model, until_cancelled};
use enzimos_ai_ipc::{
    Caller, Capability, ErrorName, Failure, Frame, Input, Job, Message, Priority,
};
use serde_json::{Map, Value, json};
use std::io::Write as _;
use std::os::fd::OwnedFd;
use std::time::Duration;
use tokio::sync::{mpsc, watch};

pub(crate) enum Benchmark {
    Worker(Model),
    Legacy {
        supervisor: std::sync::Arc<crate::supervisor::Supervisor>,
        model: String,
        runtime: String,
    },
}

impl Scheduler {
    pub(crate) fn benchmark_args(&self, args: &Map<String, Value>) -> Result<Benchmark, Failure> {
        self.refresh_models();
        let invalid = || Failure::new(ErrorName::InvalidInput, "invalid benchmark parameters");
        let unavailable = || Failure::new(ErrorName::NotInstalled, "model is not installed");
        let unsupported = || {
            Failure::new(
                ErrorName::Unsupported,
                "runtime is not available for this service",
            )
        };
        let service = args
            .get("service")
            .and_then(Value::as_str)
            .ok_or_else(invalid)?;
        let runtime = args
            .get("runtime")
            .and_then(Value::as_str)
            .ok_or_else(invalid)?;
        let given_model = args
            .get("options")
            .and_then(|options| options.get("model"))
            .and_then(Value::as_str);
        if matches!(service, "chat" | "text" | "dictation" | "transcription")
            && let Some(supervisor) = self.legacy()
        {
            if matches!(service, "transcription" | "text")
                && lock(&self.inner)
                    .services
                    .choices
                    .disabled
                    .contains(service)
            {
                return Err(Failure::new(ErrorName::Disabled, "service is disabled"));
            }
            let speech = matches!(service, "transcription" | "dictation");
            let (model, non_speech_runtime_ok) = {
                let state = lock(&supervisor.state);
                let default = if speech {
                    "default_speech_model"
                } else {
                    "default_model"
                };
                let model = given_model
                    .or_else(|| state.config[default].as_str())
                    .ok_or_else(unavailable)?;
                let valid = state.config["models"].get(model).is_some()
                    && (crate::policy::kind(&state.config, model) == "speech") == speech;
                if !valid {
                    return Err(unavailable());
                }
                let non_speech_runtime_ok =
                    runtime == "auto" || state.config["runtimes"].get(runtime).is_some();
                (model.to_owned(), non_speech_runtime_ok)
            };
            let runtime_ok = if speech {
                matches!(runtime, "cpu" | "auto")
                    || supervisor
                        .speech_runtimes_for_model(&model)
                        .iter()
                        .any(|(id, _)| *id == runtime)
            } else {
                non_speech_runtime_ok
            };
            if !runtime_ok {
                return Err(unsupported());
            }
            return Ok(Benchmark::Legacy {
                supervisor: supervisor.clone(),
                model,
                runtime: runtime.to_owned(),
            });
        }
        let capability = Capability::from_id(service).ok_or_else(unsupported)?;
        if !matches!(runtime, "cpu" | "auto") {
            return Err(unsupported());
        }
        let inner = lock(&self.inner);
        if inner.services.choices.disabled.contains(service) {
            return Err(Failure::new(ErrorName::Disabled, "service is disabled"));
        }
        let model = if let Some(id) = given_model {
            inner
                .models
                .get(id)
                .filter(|m| m.installed() && m.capability == capability)
                .cloned()
                .ok_or_else(unavailable)?
        } else {
            Self::select(&inner, capability)?
        };
        Ok(Benchmark::Worker(model))
    }

    pub(crate) async fn benchmark_job(
        &self,
        id: u64,
        benchmark: Benchmark,
        mut cancel: watch::Receiver<bool>,
        out: mpsc::UnboundedSender<Frame>,
    ) {
        let outcome = match benchmark {
            Benchmark::Worker(model) => match fixture(id, &model) {
                Ok((job, fds)) => self.execute(job, fds, &mut cancel, &out, Some(model)).await,
                Err(error) => Err(error),
            },
            Benchmark::Legacy {
                supervisor,
                model,
                runtime,
            } => {
                let operation = supervisor.control_benchmark(&model, &runtime);
                let outcome = tokio::select! {
                    result = tokio::time::timeout(Duration::from_secs(150), operation) =>
                        result.unwrap_or_else(|_| Err(Failure::internal("timeout"))),
                    () = until_cancelled(&mut cancel) => Err(Failure::new(ErrorName::Cancelled, "cancelled")),
                };
                outcome.map(|result| {
                    let _ = out.send(Frame::new(Message::Done { id, result }));
                })
            }
        };
        if let Err(failure) = outcome {
            let _ = out.send(Frame::new(Message::Failed { id, failure }));
        }
    }
}

fn fixture(id: u64, model: &Model) -> Result<(Job, Vec<OwnedFd>), Failure> {
    let capability = model.capability;
    let mut job = Job {
        id,
        capability,
        caller: Caller::system("settings"),
        priority: Priority::Interactive,
        options: Map::new(),
        texts: Vec::new(),
        target: None,
        input: None,
        timeout_ms: 120_000,
        keep_warm_seconds: 0,
    };
    let assets: Option<(&[u8], &str)> = match capability {
        Capability::Text | Capability::Chat => {
            return Err(Failure::new(
                ErrorName::Unsupported,
                "Writing Tools uses the Assistant benchmark",
            ));
        }
        Capability::Ocr => Some((
            include_bytes!("../../workers/onnx/tests/fixtures/ocr-page.png"),
            "encoded",
        )),
        Capability::VisionDetect | Capability::VisionLabels => Some((
            include_bytes!("../../workers/onnx/tests/fixtures/photo-dog-cat.jpg"),
            "encoded",
        )),
        Capability::RemoveBackground => Some((
            include_bytes!("../../workers/onnx/tests/fixtures/matte-disc.png"),
            "encoded",
        )),
        Capability::Segment => {
            // The dog in the fixture photo.
            job.options
                .insert("boxes".into(), serde_json::json!([[186, 54, 84, 180]]));
            Some((
                include_bytes!("../../workers/onnx/tests/fixtures/photo-dog-cat.jpg"),
                "encoded",
            ))
        }
        Capability::Transcription => Some((include_bytes!("../supervisor/benchmark.wav"), "wav")),
        Capability::Translation => {
            // Translate from the model's own source language into its target.
            let (source, target) = match model.languages.as_slice() {
                [source, target] => (source.as_str(), target.as_str()),
                _ => ("en", "fr"),
            };
            job.texts.push(sample_sentence(source).into());
            job.target = Some(target.into());
            job.options.insert("source".into(), source.into());
            None
        }
        Capability::Embeddings | Capability::Speech => {
            job.texts
                .push("A walk through the park on a sunny day.".into());
            None
        }
    };
    if capability == Capability::Speech {
        return Ok((job, vec![discarded_audio()?]));
    }
    if let Some((bytes, format)) = assets {
        use rustix::fs::{MemfdFlags, SealFlags, fcntl_add_seals, memfd_create};
        let failure = |_| Failure::internal("benchmark fixture unavailable");
        let fd = memfd_create(
            "ai-benchmark",
            MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING,
        )
        .map_err(failure)?;
        let mut file = std::fs::File::from(fd);
        file.write_all(bytes)
            .map_err(|_| Failure::internal("benchmark fixture unavailable"))?;
        fcntl_add_seals(
            &file,
            SealFlags::WRITE | SealFlags::GROW | SealFlags::SHRINK | SealFlags::SEAL,
        )
        .map_err(failure)?;
        job.input = Some(Input {
            format: format.into(),
            bytes: bytes.len() as u64,
            width: None,
            height: None,
            stride: None,
            channels: None,
        });
        Ok((job, vec![file.into()]))
    } else {
        Ok((job, Vec::new()))
    }
}

fn sample_sentence(language: &str) -> &'static str {
    match language.split('-').next().unwrap_or(language) {
        "de" => "Ein Spaziergang durch den Park an einem sonnigen Tag.",
        "fr" => "Une promenade dans le parc par une journée ensoleillée.",
        "es" => "Un paseo por el parque en un día soleado.",
        _ => "A walk through the park on a sunny day.",
    }
}

/// The write end of a pipe whose audio is read and dropped, so synthesis is
/// measured without a playback device.
fn discarded_audio() -> Result<OwnedFd, Failure> {
    let (reader, writer) = rustix::pipe::pipe_with(rustix::pipe::PipeFlags::CLOEXEC)
        .map_err(|_| Failure::internal("benchmark audio pipe unavailable"))?;
    std::thread::Builder::new()
        .name("benchmark-audio".into())
        .spawn(move || {
            let _ = std::io::copy(&mut std::fs::File::from(reader), &mut std::io::sink());
        })
        .map_err(|_| Failure::internal("benchmark audio pipe unavailable"))?;
    Ok(writer)
}

pub(super) fn units(capability: Capability, result: &Map<String, Value>) -> (f64, &'static str) {
    match capability {
        Capability::Ocr => (
            result
                .get("lines")
                .and_then(Value::as_array)
                .map_or(0, Vec::len) as f64,
            "lines/s",
        ),
        Capability::Embeddings | Capability::Translation => (1.0, "texts/s"),
        Capability::Speech | Capability::Transcription => (
            result
                .get("duration_ms")
                .and_then(Value::as_f64)
                .unwrap_or_default()
                / 1000.0,
            "× realtime",
        ),
        _ => (1.0, "images/s"),
    }
}

pub(crate) fn result(
    model: &str,
    runtime: &str,
    load: Duration,
    first: Duration,
    peak: Option<u64>,
    throughput: f64,
    unit: &str,
) -> Map<String, Value> {
    let millis = |d: Duration| u32::try_from(d.as_millis()).unwrap_or(u32::MAX);
    Map::from_iter([
        ("model".into(), json!(model)),
        ("runtime".into(), json!(runtime)),
        ("ok".into(), json!(true)),
        ("load_ms".into(), json!(millis(load))),
        ("first_result_ms".into(), json!(millis(first))),
        ("total_ms".into(), json!(millis(load.saturating_add(first)))),
        ("peak_memory_mib".into(), json!(peak.unwrap_or_default())),
        ("throughput".into(), json!(throughput)),
        ("unit".into(), json!(unit)),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scheduler::{Config, Scheduler};
    use crate::supervisor::Supervisor;
    use std::sync::Arc;

    #[test]
    fn speech_benchmark_runtime_validation_does_not_deadlock() {
        let dir = tempfile::tempdir().unwrap();
        let model_file = dir.path().join("ggml-base.bin");
        std::fs::write(&model_file, b"").unwrap();
        let cfg = json!({
            "schema": 1,
            "default_speech_model": "whisper-base",
            "models": {
                "whisper-base": {
                    "kind": "speech",
                    "architecture": "whisper",
                    "path": model_file,
                    "sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
                }
            },
            "runtimes": {
                "cpu": {"server": "/usr/bin/true"}
            }
        });
        let supervisor = Supervisor::new(cfg, dir.path(), None).unwrap();
        let scheduler = Scheduler::new(Config::installed(Some(dir.path().to_path_buf())));
        scheduler.set_legacy(Arc::downgrade(&supervisor));

        // Passing a non-cpu/auto runtime exercises speech_runtimes_for_model() after
        // releasing supervisor.state; previously this self-deadlocked.
        let npu_args = Map::from_iter([
            ("service".into(), json!("transcription")),
            ("runtime".into(), json!("openvino-npu")),
        ]);
        let err = scheduler
            .benchmark_args(&npu_args)
            .err()
            .expect("unsupported runtime should return an error without hanging");
        assert_eq!(err.error, ErrorName::Unsupported);

        // CPU runtime should succeed cleanly.
        let cpu_args = Map::from_iter([
            ("service".into(), json!("transcription")),
            ("runtime".into(), json!("cpu")),
        ]);
        assert!(scheduler.benchmark_args(&cpu_args).is_ok());
    }
}
