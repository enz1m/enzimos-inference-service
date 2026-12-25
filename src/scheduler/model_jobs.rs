// SPDX-License-Identifier: MIT
//! `InstallModel` and `RemoveModel`: catalog v2 changes run by the model
//! tool outside this sandbox, then the model table is reloaded.
use super::Scheduler;
use enzimos_ai_ipc::{ErrorName, Failure, Frame, Message, Phase};
use serde_json::{Map, Value, json};
use std::{process::Stdio, sync::atomic::AtomicU64};
use tokio::{
    io::{AsyncBufReadExt, BufReader},
    sync::{mpsc, watch},
};

/// Verified catalog v2 offers from the account's cache, re-verified only
/// when the cache file changes. Empty without a trusted v2 signer.
pub fn offers() -> Vec<crate::models::catalog_v2::Offer> {
    use crate::models::catalog_v2::{Source, install::cache_path, now};
    static CACHE: std::sync::Mutex<
        Option<(std::time::SystemTime, Vec<crate::models::catalog_v2::Offer>)>,
    > = std::sync::Mutex::new(None);
    let Some(path) = cache_path() else {
        return Vec::new();
    };
    let Ok(modified) = std::fs::metadata(&path).and_then(|m| m.modified()) else {
        return Vec::new();
    };
    let mut cache = CACHE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some((at, offers)) = cache.as_ref()
        && *at == modified
    {
        return offers.clone();
    }
    let offers: Vec<_> = Source::default()
        .open(&path, now())
        .map(|v| v.offers(CLIENT).cloned().collect())
        .unwrap_or_default();
    *cache = Some((modified, offers.clone()));
    offers
}

/// This client's version for offers' `min_client`.
pub const CLIENT: &str = env!("CARGO_PKG_VERSION");

static UNIT_SEQUENCE: AtomicU64 = AtomicU64::new(0);

fn valid_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b"-._".contains(&b))
}

/// Checks `InstallModel` arguments before the job is acknowledged.
///
/// # Errors
/// A bad model id or option.
pub fn install_args(args: &Map<String, Value>) -> Result<(String, bool, bool), Failure> {
    let model = args
        .get("model")
        .and_then(Value::as_str)
        .filter(|m| valid_id(m))
        .ok_or_else(|| Failure::new(ErrorName::InvalidInput, "invalid model id"))?;
    let options = args.get("options").and_then(Value::as_object);
    let mut select = false;
    let mut allow_metered = false;
    for (key, value) in options.into_iter().flatten() {
        match (key.as_str(), value.as_bool()) {
            ("select", Some(b)) => select = b,
            ("allow_metered", Some(b)) => allow_metered = b,
            _ => return Err(Failure::new(ErrorName::Unsupported, "unsupported option")),
        }
    }
    Ok((model.to_owned(), select, allow_metered))
}

impl Scheduler {
    fn model_tool(&self, args: &[&str]) -> (tokio::process::Command, Option<String>) {
        if self.cfg.model_tool_transient {
            let unit = format!(
                "enzimos-ai-model-{}-{}",
                std::process::id(),
                UNIT_SEQUENCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            );
            let mut cmd = tokio::process::Command::new("/usr/bin/systemd-run");
            cmd.args(["--user", "--wait", "--pipe", "--quiet", "--collect"])
                .arg(format!("--unit={unit}"))
                .args(["-p", "NoNewPrivileges=yes", "-p", "UMask=0077", "--"])
                .arg(&self.cfg.model_tool)
                .args(args);
            (cmd, Some(unit))
        } else {
            let mut cmd = tokio::process::Command::new(&self.cfg.model_tool);
            cmd.args(args);
            (cmd, None)
        }
    }

    /// Runs an acknowledged install job, reporting `Progress` (fraction of
    /// bytes) and then `Done` or `Failed` with the job id.
    pub async fn install_job(
        &self,
        id: u64,
        model: String,
        select: bool,
        allow_metered: bool,
        mut cancelled: watch::Receiver<bool>,
        out: mpsc::UnboundedSender<Frame>,
    ) {
        let mut args = vec!["catalog-v2", "install", model.as_str()];
        if allow_metered {
            args.push("--allow-metered");
        }
        let (mut cmd, unit) = self.model_tool(&args);
        cmd.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        let send = |message| {
            let _ = out.send(Frame::new(message));
        };
        let Ok(mut child) = cmd.spawn() else {
            send(Message::Failed {
                id,
                failure: Failure::internal("internal"),
            });
            return;
        };
        let stdout = child.stdout.take();
        let stderr = child.stderr.take();
        let errors = tokio::spawn(async move {
            let mut last = String::new();
            if let Some(stderr) = stderr {
                let mut lines = BufReader::new(stderr).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    last = line;
                }
            }
            last
        });
        let progress = async {
            if let Some(stdout) = stdout {
                let mut lines = BufReader::new(stdout).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    let mut fields = line.split_ascii_whitespace();
                    if fields.next() != Some("progress") {
                        continue;
                    }
                    let (Some(Ok(done)), Some(Ok(total))) = (
                        fields.next().map(str::parse::<u64>),
                        fields.next().map(str::parse::<u64>),
                    ) else {
                        continue;
                    };
                    #[allow(clippy::cast_precision_loss, reason = "progress only")]
                    let fraction = if total == 0 {
                        -1.0
                    } else {
                        done as f64 / total as f64
                    };
                    send(Message::Progress {
                        id,
                        phase: Phase::Running,
                        fraction,
                    });
                }
            }
            child.wait().await
        };
        let status = tokio::select! {
            status = progress => status.ok(),
            _ = cancelled.wait_for(|c| *c) => None,
        };
        let Some(status) = status else {
            if let Some(unit) = unit {
                let _ = tokio::process::Command::new("/usr/bin/systemctl")
                    .args(["--user", "stop", &unit])
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status()
                    .await;
            }
            let _ = child.kill().await;
            // A stopped tool leaves its partial download behind.
            let (mut discard, _) = self.model_tool(&["catalog-v2", "discard-unfinished"]);
            let _ = discard
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .await;
            errors.abort();
            send(Message::Failed {
                id,
                failure: Failure::new(ErrorName::Cancelled, "cancelled"),
            });
            return;
        };
        let message = errors.await.unwrap_or_default();
        if !status.success() {
            let failure = if message.contains("not offered") {
                Failure::new(ErrorName::NotInstalled, "the model is not offered")
            } else if message.contains("metered") {
                Failure::new(ErrorName::Denied, "metered network")
            } else {
                let mut f = Failure::internal("install-failed");
                f.message = "the download or verification failed".into();
                f
            };
            send(Message::Failed { id, failure });
            return;
        }
        self.reload_models();
        let mut selected = Vec::new();
        if select {
            let capabilities: Vec<String> = {
                let inner = super::lock(&self.inner);
                inner
                    .models
                    .values()
                    .filter(|m| m.id == model || m.id.starts_with(&format!("{model}.")))
                    .map(|m| m.capability.id().to_owned())
                    .collect()
            };
            for service in capabilities {
                let mut select_args = Map::new();
                select_args.insert("service".into(), json!(service));
                let mid = {
                    let inner = super::lock(&self.inner);
                    inner
                        .models
                        .values()
                        .find(|m| {
                            m.capability.id() == service
                                && (m.id == model || m.id.starts_with(&format!("{model}.")))
                        })
                        .map(|m| m.id.clone())
                };
                if let Some(mid) = mid {
                    select_args.insert("model".into(), json!(mid));
                    if self.control("SelectModel", &select_args).await.is_ok() {
                        selected.push(service);
                    }
                }
            }
        }
        let mut result = Map::new();
        result.insert("model".into(), json!(model));
        result.insert("selected_for".into(), json!(selected));
        send(Message::Done { id, result });
    }

    /// Removes a catalog v2 model (system models are not removable).
    ///
    /// # Errors
    /// Unknown or system model, or the tool failed.
    pub async fn remove_model(&self, args: &Map<String, Value>) -> Result<Value, Failure> {
        let model = args
            .get("model")
            .and_then(Value::as_str)
            .filter(|m| valid_id(m))
            .ok_or_else(|| Failure::new(ErrorName::InvalidInput, "invalid model id"))?
            .to_owned();
        let source = {
            let inner = super::lock(&self.inner);
            inner
                .models
                .values()
                .find(|m| m.id == model || m.id.starts_with(&format!("{model}.")))
                .map(|m| m.source.clone())
        };
        let source = source.or_else(|| {
            crate::supervisor::openvino::installed_companions()
                .iter()
                .any(|bundle| bundle.id == model)
                .then(|| "catalog".to_owned())
        });
        match source.as_deref() {
            Some("catalog") => {}
            Some(_) => return Err(Failure::new(ErrorName::Denied, "model is not removable")),
            None => return Err(Failure::new(ErrorName::NotInstalled, "unknown model")),
        }
        let (mut cmd, _) = self.model_tool(&["catalog-v2", "remove", &model]);
        let status = cmd
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .status()
            .await
            .map_err(|_| Failure::internal("internal"))?;
        if !status.success() {
            return Err(Failure::internal("remove-failed"));
        }
        // Lanes of the removed model are retired when idle by the normal
        // unload path; new requests no longer select it.
        self.reload_models();
        Ok(json!({}))
    }
}
