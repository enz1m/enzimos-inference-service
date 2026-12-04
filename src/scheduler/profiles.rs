// SPDX-License-Identifier: MIT
//! The model table for the worker-hosted capabilities.
//!
//! `ai-models.json` (system: `/usr/share/enzimos-ai/ai-models.json`;
//! account: `<state>/ai-models.json`, written by installs) maps a model id to
//! the capability it serves, the worker host and profile that run it and
//! its files:
//!
//! ```json
//! {"schema": 1, "models": {"ppocr-v5-mobile-en": {
//!   "capability": "ocr", "host": "onnx", "profile": "ocr-ppocr-v5",
//!   "title": "PP-OCRv5 mobile (English)", "threads": 2,
//!   "memory_hint_mib": 150, "license": "Apache-2.0",
//!   "license_url": "https://…", "attribution": "PaddlePaddle authors",
//!   "languages": ["en"], "quality": "standard",
//!   "files": [{"role": "det", "path": "/usr/share/…/det.onnx",
//!              "sha256": "…", "bytes": 4724235}]}}}
//! ```
//!
//! Field names follow catalog v2 offers where they overlap (`capability`,
//! `profile`, `files[].role/sha256/bytes`, `license*`, `languages`,
//! `quality`, `memory_mib` is accepted as an alias of `memory_hint_mib`).
//! Unknown fields are ignored so catalog v2 can add more.
use enzimos_ai_ipc::Capability;
use serde::Deserialize;
use std::{collections::BTreeMap, path::PathBuf};

/// One model file.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct File {
    /// Role inside the profile (`det`, `rec`, `model`, `tokenizer`, …).
    pub role: String,
    /// Absolute path.
    pub path: PathBuf,
    /// Lowercase hex SHA-256; the worker verifies it.
    pub sha256: String,
    /// Size, when known.
    #[serde(default)]
    pub bytes: Option<u64>,
}

/// A model a worker host can load.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Model {
    /// Model id (the table key).
    #[serde(skip)]
    pub id: String,
    /// What it serves.
    pub capability: Capability,
    /// Worker host: `onnx` → `enzimos-ai-onnx`.
    pub host: String,
    /// The worker profile id.
    pub profile: String,
    /// Display title.
    #[serde(default)]
    pub title: String,
    /// Threads (1 or 2).
    #[serde(default = "two")]
    pub threads: u32,
    /// Catalog RAM hint.
    #[serde(default, alias = "memory_mib")]
    pub memory_hint_mib: u64,
    /// SPDX id.
    #[serde(default)]
    pub license: String,
    /// License URL.
    #[serde(default)]
    pub license_url: String,
    /// Attribution text.
    #[serde(default)]
    pub attribution: String,
    /// BCP 47 tags.
    #[serde(default)]
    pub languages: Vec<String>,
    /// `basic` | `standard` | `high`.
    #[serde(default)]
    pub quality: String,
    /// Files.
    pub files: Vec<File>,
    /// `system`, `catalog` or `user`.
    #[serde(skip)]
    pub source: String,
}

fn two() -> u32 {
    2
}

impl Model {
    /// Driver acceleration is limited to the exact release-pinned graph and
    /// profile. User-registered graphs always run inside the CPU sandbox.
    pub(super) fn openvino_eligible(&self) -> bool {
        if self.source == "user"
            || !matches!(
                self.capability,
                Capability::Ocr
                    | Capability::Embeddings
                    | Capability::VisionDetect
                    | Capability::VisionLabels
                    | Capability::RemoveBackground
                    | Capability::Segment
            )
        {
            return false;
        }
        static PINS: std::sync::LazyLock<serde_json::Value> = std::sync::LazyLock::new(|| {
            serde_json::from_str(include_str!("../../deploy/catalog-v2/offers.in.json"))
                .unwrap_or_default()
        });
        PINS["offers"]
            .as_array()
            .into_iter()
            .flatten()
            .any(|offer| {
                offer["id"] == self.id
                    && offer["profile"] == self.profile
                    && offer["files"].as_array().is_some_and(|files| {
                        files.len() == self.files.len()
                            && self.files.iter().all(|file| {
                                files.iter().any(|pin| {
                                    pin["role"] == file.role && pin["sha256"] == file.sha256
                                })
                            })
                    })
            })
    }

    /// Expected peak before a local measurement exists: the hint plus 25%,
    /// with a floor so an unset hint cannot admit a model for free.
    pub fn fallback_peak_mib(&self) -> u64 {
        (self.memory_hint_mib.max(64) * 5).div_ceil(4)
    }
    /// Every file exists.
    pub fn installed(&self) -> bool {
        !self.files.is_empty() && self.files.iter().all(|f| f.path.is_file())
    }
    /// Sum of file sizes.
    pub fn bytes(&self) -> u64 {
        self.files
            .iter()
            .map(|f| {
                f.bytes
                    .or_else(|| std::fs::metadata(&f.path).ok().map(|m| m.len()))
                    .unwrap_or(0)
            })
            .sum()
    }
}

#[derive(Deserialize)]
struct Document {
    schema: u32,
    models: BTreeMap<String, Model>,
}

fn valid_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b"-._".contains(&b))
}

/// Parses one table. Invalid entries are dropped (logged), not fatal.
///
/// # Errors
/// The document is not schema 1 JSON.
pub fn parse(body: &[u8], source: &str) -> Result<Vec<Model>, String> {
    let doc: Document = serde_json::from_slice(body).map_err(|e| e.to_string())?;
    if doc.schema != 1 {
        return Err("unsupported ai-models schema".into());
    }
    let mut out = Vec::new();
    for (id, mut model) in doc.models {
        let ok = valid_id(&id)
            && valid_id(&model.host)
            && valid_id(&model.profile)
            && (1..=4).contains(&model.threads)
            && !model.files.is_empty()
            && model.files.len() <= enzimos_ai_ipc::MAX_FDS
            && model.files.iter().all(|f| {
                f.path.is_absolute()
                    && valid_id(&f.role)
                    && f.sha256.len() == 64
                    && f.sha256
                        .bytes()
                        .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
            });
        if !ok {
            eprintln!("inference: ignoring invalid AI model entry");
            continue;
        }
        model.id = id;
        model.source = source.into();
        out.push(model);
    }
    Ok(out)
}

/// Worker host for a catalog v2 engine, when inference runs it in a worker.
fn host_for_engine(engine: &str) -> Option<&'static str> {
    matches!(engine, "onnxruntime" | "sherpa-onnx").then_some("onnx")
}

/// Models installed from catalog v2 (`~/.config/enzimos/ai-models.json`,
/// [`crate::models::catalog_v2::Registry`]). Revoked bundles and engines
/// that no worker host runs are left out; one entry is made per worker
/// capability the bundle serves.
pub fn from_catalog(registry: &crate::models::catalog_v2::Registry) -> Vec<Model> {
    let mut out = Vec::new();
    for installed in registry.models.values().filter(|m| m.usable()) {
        let Some(host) = host_for_engine(&installed.runtime.engine) else {
            continue;
        };
        for capability in installed
            .capabilities
            .iter()
            .filter_map(|c| Capability::from_id(c))
        {
            if capability == Capability::Transcription {
                continue;
            }
            let id = if installed.capabilities.len() == 1 {
                installed.id.clone()
            } else {
                format!("{}.{}", installed.id, capability.id())
            };
            if !valid_id(&id) || !valid_id(&installed.profile) {
                continue;
            }
            out.push(Model {
                id,
                capability,
                host: host.into(),
                profile: installed.profile.clone(),
                title: installed.title.clone(),
                threads: installed.memory.threads.unwrap_or(2).clamp(1, 4),
                memory_hint_mib: u64::from(installed.memory.peak_mib),
                license: installed.license.clone(),
                license_url: installed.license_url.clone(),
                attribution: installed.attribution.clone(),
                languages: installed.languages.clone(),
                quality: installed.quality.clone(),
                files: installed
                    .files
                    .iter()
                    .map(|f| File {
                        role: f.role.clone(),
                        path: installed.path.join(&f.name),
                        sha256: f.sha256.clone(),
                        bytes: Some(f.bytes),
                    })
                    .collect(),
                source: "catalog".into(),
            });
        }
    }
    out
}

/// All known models: later sources override earlier ones with the same id.
/// A source tagged `catalog` is a catalog v2 registry ([`from_catalog`]);
/// the others are schema 1 tables.
pub fn load(sources: &[(PathBuf, String)]) -> BTreeMap<String, Model> {
    let mut table = BTreeMap::new();
    for (path, source) in sources {
        let Ok(body) = std::fs::read(path) else {
            continue;
        };
        let models = if source == "catalog" {
            serde_json::from_slice::<crate::models::catalog_v2::Registry>(&body)
                .map(|registry| from_catalog(&registry))
                .map_err(|e| e.to_string())
        } else {
            parse(&body, source)
        };
        match models {
            Ok(models) => {
                for m in models {
                    table.insert(m.id.clone(), m);
                }
            }
            Err(e) => eprintln!("inference: ignoring {}: {e}", path.display()),
        }
    }
    table
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_and_drops_invalid_entries() {
        let sha = "a".repeat(64);
        let body = serde_json::json!({"schema": 1, "models": {
            "ok": {"capability": "ocr", "host": "onnx", "profile": "ocr-ppocr-v5",
                   "memory_mib": 120, "files": [{"role": "det", "path": "/x/det.onnx", "sha256": sha}],
                   "future_field": true},
            "relative": {"capability": "ocr", "host": "onnx", "profile": "p",
                   "files": [{"role": "det", "path": "x", "sha256": sha}]},
            "Bad Id": {"capability": "ocr", "host": "onnx", "profile": "p",
                   "files": [{"role": "det", "path": "/x", "sha256": sha}]},
            "upper": {"capability": "ocr", "host": "onnx", "profile": "p",
                   "files": [{"role": "det", "path": "/x", "sha256": "A".repeat(64)}]},
        }});
        let models = parse(body.to_string().as_bytes(), "system").unwrap();
        assert_eq!(models.len(), 1);
        let m = &models[0];
        assert_eq!(m.id, "ok");
        assert_eq!(m.capability, Capability::Ocr);
        assert_eq!(m.memory_hint_mib, 120);
        assert_eq!(m.fallback_peak_mib(), 150);
        assert_eq!(m.threads, 2);
        assert!(!m.installed());
        assert!(parse(br#"{"schema": 2, "models": {}}"#, "system").is_err());
    }

    #[test]
    fn catalog_installs_become_worker_models() {
        let sha = "b".repeat(64);
        let entry = |id: &str, caps: serde_json::Value, engine: &str, revoked: bool| {
            let mut v = serde_json::json!({
                "id": id, "revision": 1, "title": "T", "capabilities": caps,
                "profile": "ocr-ppocr-v5", "runtime": {"engine": engine},
                "languages": ["en"], "license": "Apache-2.0", "license_url": "u",
                "attribution": "a", "memory": {"resident_mib": 80, "peak_mib": 120, "threads": 1},
                "quality": "standard", "path": "/store/d", "digest": "d",
                "files": [{"role": "det", "name": "det.onnx", "bytes": 3, "sha256": sha}],
                "catalog_sequence": 4
            });
            if revoked {
                v["revoked"] = "bad".into();
            }
            v
        };
        let registry: crate::models::catalog_v2::Registry = serde_json::from_value(serde_json::json!({
            "schema": 1, "models": {
                "ocr": entry("ocr", serde_json::json!(["ocr"]), "onnxruntime", false),
                "both": entry("both", serde_json::json!(["vision.detect", "vision.labels"]), "onnxruntime", false),
                "gone": entry("gone", serde_json::json!(["ocr"]), "onnxruntime", true),
                "llm": entry("llm", serde_json::json!(["ocr"]), "llama.cpp", false),
            }
        }))
        .unwrap();
        let models = from_catalog(&registry);
        let ids: Vec<_> = models.iter().map(|m| m.id.as_str()).collect();
        assert_eq!(ids, ["both.vision.detect", "both.vision.labels", "ocr"]);
        let ocr = &models[2];
        assert_eq!(ocr.host, "onnx");
        assert_eq!(ocr.threads, 1);
        assert_eq!(ocr.memory_hint_mib, 120);
        assert_eq!(ocr.files[0].path, PathBuf::from("/store/d/det.onnx"));
        assert_eq!(ocr.source, "catalog");
    }
}
