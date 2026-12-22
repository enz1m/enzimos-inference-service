// SPDX-License-Identifier: MIT
//! enzimos-inference --config FILE --socket PATH [--preferences FILE] [--state DIR]
//!
//! Serves the HTTP engine socket at PATH and the broker socket `ai.sock` in
//! the same private directory. The AI scheduler's files live in `--state`
//! (default: the directory of `--preferences`).
use base64::Engine as _;
use enzimos_ai_ipc::{ErrorName, Failure};
use enzimos_inference_service::{
    ai_socket, policy,
    scheduler::{self, ExternalUsage, Scheduler, transcription::Transcriber},
    supervisor::{self as engine, Supervisor},
};
use serde_json::{Value, json};
use std::{
    path::PathBuf,
    process::ExitCode,
    sync::{Arc, Weak},
};

fn main() -> ExitCode {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let (mut config, mut socket, mut preferences, mut state) = (None, None, None, None);
    let mut rest = args.iter();
    while let Some(flag) = rest.next() {
        let value = rest.next().cloned();
        match flag.as_str() {
            "--config" => config = value,
            "--socket" => socket = value,
            "--preferences" => preferences = value,
            "--state" => state = value,
            _ => return usage(),
        }
    }
    let (Some(config), Some(socket)) = (config, socket) else {
        return usage();
    };
    let config_path = PathBuf::from(&config);
    // Catalog workers may run before any chat or speech model is registered.
    let config = match std::fs::read(&config_path) {
        Ok(raw) => serde_json::from_slice::<serde_json::Value>(&raw).ok(),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            Some(enzimos_inference_service::models::fresh_config(
                std::path::Path::new(enzimos_inference_service::models::RUNTIMES),
            ))
        }
        Err(_) => None,
    };
    let Some(mut config) = config else {
        eprintln!("inference: configuration unavailable");
        return ExitCode::FAILURE;
    };
    enzimos_inference_service::models::adopt_vulkan(
        &mut config,
        std::path::Path::new(enzimos_inference_service::models::RUNTIMES),
    );
    let Ok(runtime) = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    else {
        return ExitCode::FAILURE;
    };
    let state = state.map(PathBuf::from).or_else(|| {
        preferences
            .as_ref()
            .and_then(|p| PathBuf::from(p).parent().map(PathBuf::from))
    });
    runtime.block_on(async move {
        let socket = PathBuf::from(socket);
        // Create the supervisor leaf before spawning children for cgroup delegation.
        let scheduler = Scheduler::new(scheduler::Config::installed(state.clone()));
        let ai_path = socket.with_file_name("ai.sock");
        let listener = match enzimos_inference_service::supervisor::bind(&socket) {
            Ok(listener) => listener,
            Err(error) => {
                eprintln!("inference: {error}");
                return ExitCode::FAILURE;
            }
        };
        let supervisor = match Supervisor::new(
            config,
            socket.parent().unwrap(),
            preferences.as_deref().map(std::path::Path::new),
        ) {
            Ok(supervisor) => supervisor,
            Err(error) => {
                let _ = std::fs::remove_file(&socket);
                eprintln!("inference: {error}");
                return ExitCode::FAILURE;
            }
        };
        let ai_listener = match ai_socket::bind(&ai_path) {
            Ok(listener) => listener,
            Err(error) => {
                let _ = std::fs::remove_file(&socket);
                eprintln!("inference: ai.sock: {error}");
                return ExitCode::FAILURE;
            }
        };
        supervisor.set_config_path(config_path);
        supervisor.set_qualification_state(state.as_deref());
        hook(&scheduler, Arc::downgrade(&supervisor));
        scheduler.set_legacy(Arc::downgrade(&supervisor));
        supervisor.set_idle_policy(Arc::downgrade(&scheduler));
        scheduler.set_transcriber(transcriber(Arc::downgrade(&supervisor)));
        scheduler.set_app_text(Arc::downgrade(&supervisor));
        scheduler.apply_cap().await;
        tokio::spawn(Arc::clone(&scheduler).monitor());
        tokio::spawn(ai_socket::serve(
            ai_listener,
            Arc::clone(&scheduler),
            ai_socket::Peers::default(),
        ));
        let (Ok(mut term), Ok(mut int)) = (
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()),
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::interrupt()),
        ) else {
            return ExitCode::FAILURE;
        };
        tokio::spawn(supervisor.clone().monitor());
        tokio::spawn(Arc::clone(&supervisor).monitor_acceleration());
        tokio::select! {
            () = supervisor.clone().serve(listener) => {}
            _ = term.recv() => {}
            _ = int.recv() => {}
        }
        let mut engine = supervisor.engine.write().await;
        supervisor.stop(&mut engine).await;
        let _ = std::fs::remove_file(&socket);
        let _ = std::fs::remove_file(&ai_path);
        ExitCode::SUCCESS
    })
}

/// Accounts for the Assistant's chat engine and lists `chat` and
/// `dictation` beside the scheduler's services.
fn hook(scheduler: &Scheduler, supervisor: Weak<Supervisor>) {
    let usage = Weak::clone(&supervisor);
    scheduler.set_chat_usage(Arc::new(move || {
        let Some(supervisor) = usage.upgrade() else {
            return ExternalUsage::default();
        };
        let state = supervisor
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.jobs == 0 {
            return ExternalUsage::default();
        }
        // While it loads or answers, the engine may grow to its budget.
        let budget = state.worker_memory_mib() as u64;
        let resident = state.pid.map_or(0, |pid| {
            std::fs::read_to_string(format!("/proc/{pid}/statm"))
                .ok()
                .and_then(|t| t.split_whitespace().nth(1)?.parse::<u64>().ok())
                .map_or(0, |pages| pages * 4 / 1024)
        });
        ExternalUsage {
            reserved_mib: budget.saturating_sub(resident),
        }
    }));
    scheduler.set_external_services(Arc::new(move || {
        let Some(supervisor) = supervisor.upgrade() else {
            return Vec::new();
        };
        let (runtimes, backend, model, speech, loaded, memory_mib) = {
            let state = supervisor
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let config = &state.config;
            (
                config["runtimes"]
                    .as_object()
                    .map(|r| r.keys().cloned().collect::<Vec<_>>())
                    .unwrap_or_default(),
                config["backend"].as_str().unwrap_or("auto").to_owned(),
                config["default_model"]
                    .as_str()
                    .unwrap_or_default()
                    .to_owned(),
                config["default_speech_model"]
                    .as_str()
                    .unwrap_or_default()
                    .to_owned(),
                state.loaded.clone(),
                policy::memory_mib(config) as u64,
            )
        };
        let entry =
            |id: &str, title: &str, model: &str, runtime: &str, runtimes: &[String]| -> Value {
                json!({"id": id, "title": title,
                   "state": if model.is_empty() { "unavailable" } else { "ready" },
                   "enabled": true, "model": model, "runtime": runtime,
                   "runtimes": runtimes.iter().map(|r| json!({"id": r, "available": true,
                        "qualified": r == "cpu", "selected": r == runtime})).collect::<Vec<_>>(),
                   "resident": loaded.as_deref() == Some(model) && !model.is_empty(),
                   "memory_mib": memory_mib, "languages": []})
            };
        let speech_runtimes: Vec<String> = supervisor
            .speech_runtimes()
            .into_iter()
            .map(|(id, _)| id.to_owned())
            .collect();
        vec![
            entry("chat", "Assistant", &model, &backend, &runtimes),
            entry(
                "dictation",
                "Voice Typing",
                &speech,
                "auto",
                &speech_runtimes,
            ),
        ]
    }));
}

/// `transcription` jobs reuse the supervisor's speech path.
fn transcriber(supervisor: Weak<Supervisor>) -> Transcriber {
    let model_of = Weak::clone(&supervisor);
    let model = move || -> Option<String> {
        let supervisor = model_of.upgrade()?;
        let state = supervisor
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let id = state.config["default_speech_model"].as_str()?.to_owned();
        (state.config["models"][&id]["kind"] == "speech").then_some(id)
    };
    let model = Arc::new(model);
    let chosen = Arc::clone(&model);
    Transcriber {
        model,
        run: Arc::new(move |wav, language| {
            let supervisor = Weak::clone(&supervisor);
            let model = chosen();
            Box::pin(async move {
                let (Some(supervisor), Some(model)) = (supervisor.upgrade(), model) else {
                    return Err(Failure::new(ErrorName::NotInstalled, "no speech model"));
                };
                let mut body = serde_json::Map::new();
                body.insert("model".into(), json!(model));
                body.insert("language".into(), json!(language));
                body.insert(
                    "wav_base64".into(),
                    json!(base64::engine::general_purpose::STANDARD.encode(&wav)),
                );
                match supervisor.transcribe(body, false).await {
                    Ok(Some((200, reply))) => {
                        let mut result = serde_json::Map::new();
                        result.insert("text".into(), reply["text"].clone());
                        result.insert("model".into(), json!(model));
                        result.insert(
                            "language".into(),
                            json!(if language == "auto" { "" } else { "en" }),
                        );
                        Ok(result)
                    }
                    Ok(Some((429, _))) => Err(Failure::busy("speech engine busy", 1000)),
                    Err(engine::Failure::Bad(m)) => Err(Failure::new(ErrorName::Unsupported, m)),
                    Err(engine::Failure::ModelLoad(code)) => Err(Failure::internal(code)),
                    _ => Err(Failure::internal("internal")),
                }
            })
        }),
    }
}

fn usage() -> ExitCode {
    eprintln!(
        "usage: enzimos-inference --config FILE --socket PATH [--preferences FILE] [--state DIR]"
    );
    ExitCode::from(2)
}
