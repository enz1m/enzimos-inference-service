// SPDX-License-Identifier: MIT
//! `Control` calls from the broker (Settings and discovery).
use super::{Inner, LaneState, Scheduler, lock, profiles::Model};
use enzimos_ai_ipc::{Capability, ErrorName, Failure};
use serde_json::{Map, Value, json};

fn unsupported(m: &str) -> Failure {
    Failure::new(ErrorName::Unsupported, m)
}
fn invalid(m: &str) -> Failure {
    Failure::new(ErrorName::InvalidInput, m)
}

fn arg_str<'a>(args: &'a Map<String, Value>, key: &str) -> Result<&'a str, Failure> {
    args.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| invalid("missing string argument"))
}

/// English titles for the worker-hosted services.
fn title(capability: Capability) -> &'static str {
    match capability {
        Capability::Ocr => "Text recognition",
        Capability::Embeddings => "Text embeddings",
        Capability::Text => "Writing Tools",
        Capability::Chat => "Chat",
        Capability::Speech => "Speech synthesis",
        Capability::Transcription => "Transcription",
        Capability::Translation => "Translation",
        Capability::VisionDetect => "Object detection",
        Capability::VisionLabels => "Image labels",
        Capability::RemoveBackground => "Background removal",
        Capability::Segment => "Object selection",
    }
}

/// API.md "Limits", reported in `GetCapabilities`.
fn limits(capability: Capability) -> Value {
    match capability {
        Capability::Ocr
        | Capability::VisionDetect
        | Capability::VisionLabels
        | Capability::RemoveBackground
        | Capability::Segment => json!({
            "max_encoded_bytes": 32u64 << 20, "max_pixels": 40_000_000u64, "max_side": 16384,
            "timeout_ms": 30_000, "max_timeout_ms": 120_000}),
        Capability::Embeddings => json!({
            "max_texts": 256, "max_text_bytes": 8192, "max_total_bytes": 512 * 1024,
            "max_inline_texts": 64}),
        Capability::Text => json!({"max_text_bytes": enzimos_ai_ipc::MAX_TRANSFORM_BYTES,
            "max_result_bytes": enzimos_ai_ipc::MAX_TRANSFORM_OUTPUT, "timeout_ms": 120_000, "max_timeout_ms": 120_000}),
        Capability::Chat => json!({
            "max_text_bytes": enzimos_ai_ipc::MAX_CHAT_BYTES,
            "max_result_bytes": enzimos_ai_ipc::MAX_CHAT_STREAM_BYTES,
        }),
        Capability::Speech => {
            json!({"max_text_bytes": 4096, "sample_rate": 24_000, "max_seconds": 600})
        }
        Capability::Transcription => json!({
            "max_encoded_bytes": 25u64 << 20, "max_seconds": 120, "max_timeout_ms": 300_000}),
        Capability::Translation => json!({"max_segments": 128, "max_total_bytes": 64 * 1024}),
    }
}

/// Services that run on the scheduler, by public id.
fn worker_service(id: &str) -> Option<Capability> {
    Capability::from_id(id)
}

impl Scheduler {
    /// Handles one `Control` call.
    ///
    /// # Errors
    /// The typed failure for the reply.
    pub async fn control(&self, method: &str, args: &Map<String, Value>) -> Result<Value, Failure> {
        self.refresh_models();
        match method {
            "GetCapabilities" => Ok(self.capabilities(args)),
            "ListServices" => Ok(self.list_services()),
            "ListModels" => Ok(self.list_models(args)),
            "ListLanguagePairs" => Ok(self.language_pairs()),
            "SelectModel" | "SetRuntime"
                if args.get("service").and_then(Value::as_str) == Some("chat") =>
            {
                self.control_chat(method, args).await
            }
            "SelectModel" => self.select_model(args),
            "SetRuntime" => self.set_runtime(args),
            "SetServiceEnabled" => self.set_enabled(args),
            "GetMemoryPolicy" => Ok(self.memory_policy()),
            "SetMemoryPolicy" => self.set_memory_policy(args).await,
            "RemoveModel" => self.remove_model(args).await,
            // InstallModel is dispatched as an asynchronous job by the broker socket.
            "InstallModel" | "AddLocalModel" => Err(unsupported(
                "model management is not available on this path",
            )),
            "Benchmark" => Err(unsupported("benchmarks require a job channel")),
            // Grants and activity are the broker's.
            _ => Err(unsupported("unknown control method")),
        }
    }

    fn state_of(&self, inner: &Inner, capability: Capability) -> &'static str {
        if matches!(capability, Capability::Text | Capability::Chat) {
            return if inner.services.choices.disabled.contains(capability.id()) {
                "disabled"
            } else if self.app_text_model().is_some() {
                "ready"
            } else {
                "unavailable"
            };
        }
        if capability == Capability::Transcription
            && self.transcription_model().is_some()
            && !inner.services.choices.disabled.contains(capability.id())
        {
            return "ready";
        }
        match Self::select(inner, capability) {
            Ok(_) => "ready",
            Err(f) if f.error == ErrorName::Disabled => "disabled",
            Err(_)
                if super::model_jobs::offers()
                    .iter()
                    .any(|o| o.capabilities.iter().any(|c| c == capability.id())) =>
            {
                "installable"
            }
            Err(_) => "unavailable",
        }
    }

    fn capabilities(&self, args: &Map<String, Value>) -> Value {
        let filter = args
            .get("capabilities")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_str).collect::<Vec<_>>());
        let inner = lock(&self.inner);
        let mut out = Map::new();
        for capability in Capability::ALL {
            if filter
                .as_ref()
                .is_some_and(|f| !f.contains(&capability.id()))
            {
                continue;
            }
            let state = self.state_of(&inner, capability);
            let mut entry = json!({"state": state, "version": 1, "limits": limits(capability),
                                   "languages": [], "quality": "standard", "speed": "medium"});
            if let Ok(model) = Self::select(&inner, capability) {
                entry["languages"] = json!(model.languages);
                if !model.quality.is_empty() {
                    entry["quality"] = json!(model.quality);
                }
                entry["model"] = json!({"id": model.id, "title": model.title,
                                        "license": model.license, "bytes": model.bytes()});
            }
            if matches!(capability, Capability::Text | Capability::Chat)
                && let Some(id) = self.app_text_model()
            {
                entry["model"] = json!({"id": id, "title": id});
            }
            out.insert(capability.id().into(), entry);
        }
        Value::Object(out)
    }

    fn list_services(&self) -> Value {
        let hook = lock(&self.external_services).clone();
        let mut services = hook.map(|h| h()).unwrap_or_default();
        let inner = lock(&self.inner);
        for capability in Capability::ALL {
            let id = capability.id();
            if capability == Capability::Chat {
                // Keep the supervisor's runtime and model details.
                if let Some(chat) = services.iter_mut().find(|row| row["id"] == id)
                    && self.state_of(&inner, capability) == "disabled"
                {
                    chat["enabled"] = json!(false);
                    chat["state"] = json!("disabled");
                }
                continue;
            }
            if capability == Capability::Text {
                let mut entry = services
                    .iter()
                    .find(|row| row["id"] == "chat")
                    .cloned()
                    .unwrap_or_else(|| json!({"runtimes": [], "languages": []}));
                let runtime = inner
                    .services
                    .choices
                    .runtime
                    .get(id)
                    .map_or("auto", String::as_str);
                entry["runtime"] = json!(runtime);
                if let Some(supervisor) = self.legacy() {
                    let runtimes =
                        supervisor.text_runtimes(entry["model"].as_str().unwrap_or_default());
                    entry["runtimes"] = Value::Array(runtimes.iter().map(|name| json!({
                        "id": name, "available": true, "qualified": name == "cpu", "selected": name == runtime
                    })).collect());
                }
                entry["id"] = json!(id);
                entry["title"] = json!(title(capability));
                entry["state"] = json!(self.state_of(&inner, capability));
                entry["enabled"] = json!(!inner.services.choices.disabled.contains(id));
                services.push(entry);
                continue;
            }
            let model = Self::select(&inner, capability).ok();
            let external = (capability == Capability::Transcription && model.is_none())
                .then(|| self.transcription_model())
                .flatten();
            let runtime = inner
                .services
                .choices
                .runtime
                .get(id)
                .cloned()
                .unwrap_or_else(|| "auto".into());
            let qualified = model
                .as_ref()
                .is_some_and(|m| inner.measured.contains_key(&m.id));
            let runtimes = if capability == Capability::Transcription
                && let Some(legacy) = self.legacy()
            {
                legacy
                    .speech_runtimes()
                    .into_iter()
                    .map(|(rid, rt_qualified)| {
                        json!({
                            "id": rid,
                            "available": true,
                            "qualified": rt_qualified,
                            "selected": runtime == rid || (runtime == "auto" && rid == "cpu"),
                        })
                    })
                    .collect::<Vec<_>>()
            } else {
                vec![json!({
                    "id": "cpu",
                    "available": true,
                    "qualified": qualified,
                    "selected": runtime == "cpu" || runtime == "auto",
                })]
            };
            services.push(json!({
                "id": id,
                "title": title(capability),
                "state": self.state_of(&inner, capability),
                "enabled": !inner.services.choices.disabled.contains(id),
                "model": model.as_ref().map_or_else(|| external.clone().unwrap_or_default(), |m| m.id.clone()),
                "runtime": runtime,
                "runtimes": runtimes,
                "resident": model.as_ref().is_some_and(|m| inner.lanes.get(&m.id)
                    .is_some_and(|l| l.state != LaneState::Loading)),
                "memory_mib": model.as_ref().map_or(0, |m| Self::expected_peak(&inner, m)),
                "languages": model.as_ref().map_or_else(Vec::new, |m| m.languages.clone()),
            }));
        }
        Value::Array(services)
    }

    fn model_entry(inner: &Inner, m: &Model) -> Value {
        let selected_for = inner
            .services
            .choices
            .selected
            .iter()
            .filter(|(_, id)| **id == m.id)
            .map(|(s, _)| s.clone())
            .collect::<Vec<_>>();
        let selected_for = if selected_for.is_empty()
            && Self::select(inner, m.capability).is_ok_and(|s| s.id == m.id)
        {
            vec![m.capability.id().to_owned()]
        } else {
            selected_for
        };
        json!({
            "id": m.id, "title": m.title, "services": [m.capability.id()],
            "installed": m.installed(), "downloadable": false, "source": m.source,
            "selected_for": selected_for, "bytes": m.bytes(),
            "memory_mib": Self::expected_peak(inner, m), "license": m.license,
            "license_url": m.license_url, "attribution": m.attribution,
            "runtimes": ["cpu"], "languages": m.languages,
            "quality": if m.quality.is_empty() { "standard" } else { m.quality.as_str() },
            "removable": m.source != "system",
        })
    }

    fn list_models(&self, args: &Map<String, Value>) -> Value {
        let service = args
            .get("options")
            .and_then(|options| options.get("service"))
            .or_else(|| args.get("service"))
            .and_then(Value::as_str);
        let legacy = self
            .legacy()
            .map_or_else(Vec::new, |legacy| legacy.control_models(service));
        let offers = super::model_jobs::offers();
        let inner = lock(&self.inner);
        let mut out: Vec<Value> = inner
            .models
            .values()
            .filter(|m| service.is_none_or(|s| s == m.capability.id()))
            .map(|m| Self::model_entry(&inner, m))
            .collect();
        out.extend(legacy);
        for bundle in crate::supervisor::openvino::installed_companions() {
            if service.is_some_and(|s| !bundle.capabilities.iter().any(|c| c == s)) {
                continue;
            }
            out.push(json!({
                "id": bundle.id, "title": bundle.title, "services": bundle.capabilities,
                "installed": true, "source": "catalog", "selected_for": [],
                "bytes": bundle.files.iter().map(|file| file.bytes).sum::<u64>(),
                "memory_mib": bundle.memory.peak_mib, "license": bundle.license,
                "license_url": bundle.license_url, "attribution": bundle.attribution,
                "runtimes": ["openvino"], "languages": bundle.languages,
                "quality": bundle.quality, "removable": true, "accelerator_bundle": true,
            }));
        }
        let openvino = self
            .legacy()
            .is_some_and(|supervisor| supervisor.openvino_available());
        for offer in offers {
            let installed = inner
                .models
                .values()
                .any(|m| m.id == offer.id || m.id.starts_with(&format!("{}.", offer.id)));
            let accelerator_bundle = offer.runtime.engine == "openvino";
            let has_base =
                crate::supervisor::openvino::companion_base(&offer.id).is_none_or(|id| {
                    out.iter()
                        .any(|row| row["id"] == id && row["installed"] == true)
                });
            if installed
                || (accelerator_bundle && out.iter().any(|row| row["id"] == offer.id))
                || service.is_some_and(|s| !offer.capabilities.iter().any(|c| c == s))
            {
                continue;
            }
            out.push(json!({
                "id": offer.id, "title": offer.title, "services": offer.capabilities,
                "installed": false, "downloadable": !accelerator_bundle || (openvino && has_base), "source": "catalog",
                "selected_for": [], "bytes": offer.bytes(),
                "memory_mib": offer.memory.peak_mib, "license": offer.license,
                "license_url": offer.license_url, "attribution": offer.attribution,
                "runtimes": ["cpu"], "languages": offer.languages,
                "quality": offer.quality, "removable": false, "accelerator_bundle": accelerator_bundle,
            }));
        }
        Value::Array(out)
    }

    /// Translation directions: installed models first, then catalog offers.
    fn language_pairs(&self) -> Value {
        let offers = super::model_jobs::offers();
        let inner = lock(&self.inner);
        let mut out: Vec<Value> = Vec::new();
        let mut seen = std::collections::BTreeSet::new();
        let installed = inner
            .models
            .values()
            .filter(|m| m.capability == Capability::Translation && m.installed())
            .map(|m| (m.id.clone(), m.languages.clone(), true));
        let offered = offers
            .iter()
            .filter(|o| {
                o.capabilities
                    .iter()
                    .any(|c| c == Capability::Translation.id())
            })
            .map(|o| (o.id.clone(), o.languages.clone(), false));
        for (model, languages, installed) in installed.chain(offered) {
            let [source, target] = languages.as_slice() else {
                continue;
            };
            if seen.insert((source.clone(), target.clone())) {
                out.push(json!({"source": source, "target": target,
                                "installed": installed, "model": model}));
            }
        }
        Value::Array(out)
    }

    async fn control_chat(
        &self,
        method: &str,
        args: &Map<String, Value>,
    ) -> Result<Value, Failure> {
        let supervisor = self
            .legacy()
            .ok_or_else(|| unsupported("chat engine unavailable"))?;
        let (key, value) = if method == "SetRuntime" {
            ("backend", arg_str(args, "runtime")?)
        } else {
            ("default_model", arg_str(args, "model")?)
        };
        let result = supervisor.control_preference(key, value).await?;
        self.emit(&["services", "models"]);
        Ok(result)
    }

    fn select_model(&self, args: &Map<String, Value>) -> Result<Value, Failure> {
        let service = arg_str(args, "service")?;
        let model = arg_str(args, "model")?;
        let capability =
            worker_service(service).ok_or_else(|| unsupported("service not managed here"))?;
        let mut inner = lock(&self.inner);
        let m = inner
            .models
            .get(model)
            .filter(|m| m.capability == capability)
            .ok_or_else(|| invalid("model does not serve this service"))?;
        if !m.installed() {
            return Err(Failure::new(ErrorName::NotInstalled, "model not installed"));
        }
        let mut next = inner.services.choices.clone();
        next.selected.insert(service.into(), model.into());
        inner
            .services
            .replace(next)
            .map_err(|_| Failure::internal("internal"))?;
        drop(inner);
        self.emit(&["services", "models"]);
        Ok(json!({}))
    }

    fn set_runtime(&self, args: &Map<String, Value>) -> Result<Value, Failure> {
        let service = arg_str(args, "service")?;
        let runtime = arg_str(args, "runtime")?;
        worker_service(service).ok_or_else(|| unsupported("service not managed here"))?;
        let allowed = matches!(runtime, "auto" | "cpu")
            || (service == "text"
                && self.legacy().is_some_and(|supervisor| {
                    supervisor.app_text_model().is_some_and(|model| {
                        supervisor
                            .text_runtimes(&model)
                            .iter()
                            .any(|id| id == runtime)
                    })
                }))
            || (service == "transcription"
                && self.legacy().is_some_and(|legacy| {
                    legacy
                        .speech_runtimes()
                        .iter()
                        .any(|(id, _)| *id == runtime)
                }));
        if !allowed {
            return Err(unsupported("runtime not installed for this service"));
        }
        let mut inner = lock(&self.inner);
        let mut next = inner.services.choices.clone();
        if runtime == "auto" {
            next.runtime.remove(service);
        } else {
            next.runtime.insert(service.into(), runtime.into());
        }
        inner
            .services
            .replace(next)
            .map_err(|_| Failure::internal("internal"))?;
        drop(inner);
        self.emit(&["services"]);
        Ok(json!({}))
    }

    fn set_enabled(&self, args: &Map<String, Value>) -> Result<Value, Failure> {
        let service = arg_str(args, "service")?;
        let enabled = args
            .get("enabled")
            .and_then(Value::as_bool)
            .ok_or_else(|| invalid("missing boolean argument"))?;
        worker_service(service).ok_or_else(|| unsupported("service not managed here"))?;
        let mut inner = lock(&self.inner);
        let mut next = inner.services.choices.clone();
        if enabled {
            next.disabled.remove(service);
        } else {
            next.disabled.insert(service.into());
        }
        inner
            .services
            .replace(next)
            .map_err(|_| Failure::internal("internal"))?;
        drop(inner);
        self.emit(&["services", "capabilities"]);
        Ok(json!({}))
    }

    /// AI memory in use now: the tightest limited cgroup level's charge
    /// (the AI slice when installed), else our resident lanes.
    fn used_mib(&self, inner: &Inner) -> u64 {
        self.own_cgroup()
            .map(|p| super::cgroup::headroom(&self.cfg.paths.cgroup_root, &p))
            .and_then(|h| h.levels.first().map(|l| l.current_mib))
            .unwrap_or_else(|| inner.lanes.values().map(super::Lane::resident_mib).sum())
    }

    fn memory_policy(&self) -> Value {
        let machine = self.machine();
        let policy = self.active_policy();
        policy.describe(&machine, self.used_mib(&lock(&self.inner)))
    }

    async fn set_memory_policy(&self, args: &Map<String, Value>) -> Result<Value, Failure> {
        let changes = args
            .get("changes")
            .and_then(Value::as_object)
            .ok_or_else(|| invalid("missing changes"))?;
        let revision = arg_str(args, "revision")?;
        let machine = self.machine();
        let cap_changed = {
            let mut inner = lock(&self.inner);
            let before = inner.policy.stored.cap_mib;
            let next = inner.policy.stored.change(changes, revision, &machine)?;
            let after = next.cap_mib;
            inner
                .policy
                .replace(next)
                .map_err(|_| Failure::internal("internal"))?;
            before != after
        };
        if cap_changed {
            self.apply_cap().await;
        }
        self.emit(&["memory"]);
        Ok(self.memory_policy())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{os::unix::fs::PermissionsExt as _, sync::Arc};

    #[test]
    fn writing_runtime_survives_restart_without_changing_chat() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
        let open = || {
            let scheduler = Scheduler::new(crate::scheduler::Config::installed(Some(
                dir.path().to_owned(),
            )));
            scheduler
                .set_external_services(Arc::new(|| vec![json!({"id":"chat", "runtime":"vulkan"})]));
            scheduler
        };
        let args = json!({"service":"text","runtime":"cpu"});
        open().set_runtime(args.as_object().unwrap()).unwrap();
        let services = open().list_services();
        let runtime = |id| {
            services
                .as_array()
                .unwrap()
                .iter()
                .find(|row| row["id"] == id)
                .unwrap()["runtime"]
                .clone()
        };
        assert_eq!(runtime("text"), "cpu");
        assert_eq!(runtime("chat"), "vulkan");
    }
}
