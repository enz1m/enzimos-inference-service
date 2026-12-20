// SPDX-License-Identifier: MIT
//! Verified offers for new downloads. The installed registry is independent of this cache.

use crate::scheduler::memory_policy::Machine;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    collections::BTreeSet,
    io::{Read, Write},
    path::Path,
    process::{Command, Stdio},
};

const ORIGIN: &str = "https://ai.enzim.dev";
const KEYRING: &str = "/usr/share/pacman/keyrings/enzimos.gpg";
const SIGNER: &str = "66CEB56F3018F39D2491A3B24C558611AFC55399";
const MAX_CATALOG: u64 = 64 * 1024;
const MAX_SIGNATURE: u64 = 8 * 1024;

/// The source and trust anchor for the model catalog.
pub struct Source<'a> {
    origin: &'a str,
    keyring: &'a Path,
    signer: &'a str,
}

impl Default for Source<'static> {
    fn default() -> Self {
        Self {
            origin: ORIGIN,
            keyring: Path::new(KEYRING),
            signer: SIGNER,
        }
    }
}

#[cfg(feature = "catalog-fixture")]
impl<'a> Source<'a> {
    /// Uses throwaway trust material in a fixture build.
    pub fn fixture(origin: &'a str, keyring: &'a Path, signer: &'a str) -> Self {
        Self {
            origin,
            keyring,
            signer,
        }
    }
}

/// What the model can do.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    /// Text generation.
    Text,
    /// Text generation with an optional vision capability.
    Vision,
    /// Speech recognition.
    Speech,
    /// Streaming recognition or endpoint detection.
    Streaming,
}

/// Installed engine required by the offer.
#[derive(Debug, Deserialize)]
#[serde(tag = "engine", rename_all = "kebab-case", deny_unknown_fields)]
pub enum Runtime {
    /// A llama.cpp GGUF, with its architecture identifier.
    LlamaCpu { architecture: String },
    /// A whisper.cpp model file.
    Whisper,
    /// The Kroko English streaming bundle.
    Kroko,
    /// Silero voice activity detection.
    SileroVad,
    /// A sherpa-onnx model in a compressed folder.
    SherpaOnnx {
        architecture: String,
        folder: String,
    },
}

/// One offer in the authenticated index.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Offer {
    /// Registry ID.
    pub id: String,
    /// Display name.
    pub title: String,
    /// Description for the model picker.
    pub description: String,
    /// Model license.
    pub license: String,
    /// Model capability.
    pub kind: Kind,
    /// Stable download URL.
    pub url: String,
    /// SHA-256 of the distributed bytes.
    pub sha256: String,
    /// Download size in bytes.
    pub bytes: u64,
    /// Suggested first model of this kind.
    pub default: bool,
    /// Engine and format needed to import the file.
    pub runtime: Runtime,
}

fn component(s: &str) -> bool {
    (1..=128).contains(&s.len())
        && s.starts_with(|c: char| c.is_ascii_alphanumeric())
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
}

fn label(s: &str) -> bool {
    (1..=128).contains(&s.len()) && !s.chars().any(char::is_control)
}

impl Offer {
    fn valid(&self, origin: &str) -> bool {
        let extension = match (&self.runtime, self.kind) {
            (Runtime::LlamaCpu { architecture }, Kind::Text | Kind::Vision)
                if component(architecture) =>
            {
                ".gguf"
            }
            (Runtime::Kroko, Kind::Streaming) if self.id == "kroko-en-streaming" => ".data",
            (Runtime::SileroVad, Kind::Streaming) if self.id == "silero-vad" => ".onnx",
            (Runtime::Whisper, Kind::Speech) => ".bin",
            (
                Runtime::SherpaOnnx {
                    architecture,
                    folder,
                },
                Kind::Speech,
            ) if component(architecture) && component(folder) => ".tar.bz2",
            _ => return false,
        };
        self.id.len() <= 64
            && self.id == self.id.to_ascii_lowercase()
            && component(&self.id)
            && label(&self.title)
            && label(&self.description)
            && label(&self.license)
            && super::policy::hex64(&self.sha256)
            && (1..=8 * 1024 * 1024 * 1024).contains(&self.bytes)
            && self
                .url
                .strip_prefix(&format!("{origin}/v1/models/{}/", self.id))
                .is_some_and(|file| component(file) && file.ends_with(extension))
    }

    /// Whether this installation can load the offer.
    #[must_use]
    pub fn available(&self, config: &Value) -> bool {
        if self.kind == Kind::Streaming {
            return Path::new(super::streaming::BUNDLED)
                .join("launch")
                .is_file();
        }
        let Some(server) = config["runtimes"]["cpu"]["server"].as_str() else {
            return false;
        };
        Path::new(server).is_file()
            && match &self.runtime {
                Runtime::LlamaCpu { architecture } => {
                    // Llama is supported by the baseline runtime before architecture markers.
                    (self.id == QWEN_ID && self.sha256 == QWEN_SHA)
                        || architecture == "llama"
                        || Path::new(server).parent().is_some_and(|folder| {
                            folder
                                .join("supported-architectures")
                                .join(architecture)
                                .is_file()
                        })
                }
                Runtime::Kroko | Runtime::SileroVad => false,
                Runtime::Whisper => config["speech"]["cli"]
                    .as_str()
                    .is_some_and(|path| Path::new(path).is_file()),
                Runtime::SherpaOnnx { .. } => config["speech"]["onnx"]
                    .as_str()
                    .is_some_and(|path| Path::new(path).is_file()),
            }
    }

    /// The pinned URL's file name. Validated offers always have one.
    #[must_use]
    pub fn filename(&self) -> &str {
        self.url.rsplit('/').next().unwrap_or_default()
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Catalog {
    schema: u32,
    sequence: u64,
    models: Vec<Offer>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Signed {
    catalog: String,
    signature: String,
}

fn bounded_read(path: &Path, limit: u64) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    std::fs::File::open(path)
        .and_then(|file| file.take(limit + 1).read_to_end(&mut bytes))
        .map_err(|e| e.to_string())?;
    if bytes.len() as u64 > limit {
        return Err("catalog exceeds its size limit".into());
    }
    Ok(bytes)
}

impl Source<'_> {
    fn verify(&self, signed: &Signed) -> Result<Catalog, String> {
        use base64::{Engine as _, engine::general_purpose::STANDARD};

        let signature = STANDARD
            .decode(&signed.signature)
            .map_err(|e| e.to_string())?;
        if signature.len() as u64 > MAX_SIGNATURE || signed.catalog.len() as u64 > MAX_CATALOG {
            return Err("catalog exceeds its size limit".into());
        }
        let mut sig = tempfile::NamedTempFile::new().map_err(|e| e.to_string())?;
        sig.write_all(&signature).map_err(|e| e.to_string())?;
        let mut document = tempfile::NamedTempFile::new().map_err(|e| e.to_string())?;
        document
            .write_all(signed.catalog.as_bytes())
            .map_err(|e| e.to_string())?;
        let result = Command::new("/usr/bin/gpgv")
            .args(["--status-fd", "1", "--keyring"])
            .arg(self.keyring)
            .args(["--"])
            .arg(sig.path())
            .arg(document.path())
            .stdin(Stdio::null())
            .output()
            .map_err(|e| format!("gpgv: {e}"))?;
        let trusted = String::from_utf8_lossy(&result.stdout).lines().any(|line| {
            line.strip_prefix("[GNUPG:] VALIDSIG ")
                .is_some_and(|fields| {
                    let fields: Vec<_> = fields.split_ascii_whitespace().collect();
                    fields.len() == 10
                        && fields[9] == self.signer
                        && matches!(fields[7], "8" | "9" | "10")
                })
        });
        if !result.status.success() || !trusted {
            return Err("catalog signature verification failed".into());
        }
        let catalog: Catalog = serde_json::from_str(&signed.catalog).map_err(|e| e.to_string())?;
        let mut ids = BTreeSet::new();
        let mut defaults = BTreeSet::new();
        if catalog.schema != 1
            || catalog.sequence == 0
            || catalog.models.len() > 16
            || !catalog.models.iter().all(|offer| {
                offer.valid(self.origin)
                    && ids.insert(&offer.id)
                    && (!offer.default
                        || (offer.kind != Kind::Streaming
                            && defaults.insert(offer.kind == Kind::Speech)))
            })
        {
            return Err("invalid signed catalog".into());
        }
        Ok(catalog)
    }

    fn read(&self, cache: &Path) -> Result<(Signed, Catalog), String> {
        let bytes = bounded_read(cache, 2 * MAX_CATALOG + 2 * MAX_SIGNATURE)?;
        let signed: Signed = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
        let verified = self.verify(&signed)?;
        Ok((signed, verified))
    }

    /// Opens cached offers after verifying their signature again.
    ///
    /// # Errors
    /// The cache is missing, malformed, or untrusted.
    pub fn offers(&self, cache: &Path) -> Result<Vec<Offer>, String> {
        Ok(self.read(cache)?.1.models)
    }

    /// Fetches and verifies a replacement before atomically publishing it.
    ///
    /// # Errors
    /// Fetch, verification, sequence, or cache publication fails.
    pub fn refresh(&self, cache: &Path) -> Result<(), String> {
        use base64::{Engine as _, engine::general_purpose::STANDARD};

        let parent = cache.parent().ok_or("catalog cache needs a directory")?;
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        let lock = std::fs::File::create(parent.join("catalog.lock")).map_err(|e| e.to_string())?;
        lock.lock().map_err(|e| e.to_string())?;
        let staged = tempfile::NamedTempFile::new_in(parent).map_err(|e| e.to_string())?;
        let get = |name: &str, limit: u64| -> Result<Vec<u8>, String> {
            let result = curl()
                .args([
                    "--max-time",
                    "12",
                    "--max-filesize",
                    &limit.to_string(),
                    "--output",
                ])
                .arg(staged.path())
                .arg(format!("{}/v1/{name}", self.origin))
                .output()
                .map_err(|e| format!("curl: {e}"))?;
            if !result.status.success() {
                return Err(format!(
                    "catalog fetch failed: {}",
                    String::from_utf8_lossy(&result.stderr).trim()
                ));
            }
            bounded_read(staged.path(), limit)
        };
        let signed = Signed {
            catalog: String::from_utf8(get("catalog.json", MAX_CATALOG)?)
                .map_err(|e| e.to_string())?,
            signature: STANDARD.encode(get("catalog.json.sig", MAX_SIGNATURE)?),
        };
        let next = self.verify(&signed)?;
        if let Ok((previous, current)) = self.read(cache) {
            if next.sequence < current.sequence
                || (next.sequence == current.sequence && signed.catalog != previous.catalog)
            {
                return Err("catalog sequence has not advanced".into());
            }
            if next.sequence == current.sequence {
                return Ok(());
            }
        }
        let mut staged = tempfile::NamedTempFile::new_in(parent).map_err(|e| e.to_string())?;
        serde_json::to_writer(&mut staged, &signed).map_err(|e| e.to_string())?;
        staged.as_file().sync_all().map_err(|e| e.to_string())?;
        staged.persist(cache).map_err(|e| e.to_string())?;
        std::fs::File::open(parent)
            .and_then(|dir| dir.sync_all())
            .map_err(|e| e.to_string())
    }
}

/// Creates a curl command restricted to HTTPS, including redirects.
#[must_use]
pub fn curl() -> Command {
    let mut command = Command::new("/usr/bin/curl");
    command
        .args([
            "--disable",
            "--fail",
            "--location",
            "--max-redirs",
            "8",
            "--silent",
            "--show-error",
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "--connect-timeout",
            "10",
        ])
        .stdin(Stdio::null());
    command
}

/// The optional large Assistant model.
pub const QWEN_ID: &str = "qwen3.5-9b";
pub(crate) const QWEN_SHA: &str =
    "03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8";

fn large_model_gpu(gpu: &super::policy::Gpu, machine: &Machine) -> bool {
    let name = gpu.name.to_ascii_lowercase();
    matches!(gpu.runtime.as_str(), "vulkan" | "cuda")
        && gpu.memory_mib >= 8192
        && !["llvmpipe", "lavapipe", "swiftshader"]
            .iter()
            .any(|s| name.contains(s))
        && (gpu.runtime == "cuda"
            || machine.gpus.iter().any(|device| {
                if device.unified {
                    machine.ram_total_mib >= 14 * 1024
                } else {
                    device.vram_total_mib >= 8192
                }
            }))
}

/// Adds the package-pinned offer independently of the signed network index.
pub fn include_optional(offers: &mut Vec<Offer>, config: &Value) {
    offers.retain(|offer| offer.id != QWEN_ID);
    if config["models"]
        .get(QWEN_ID)
        .is_some_and(|item| item["sha256"] != QWEN_SHA)
    {
        return;
    }
    if config["models"].get(QWEN_ID).is_none() {
        let installed = super::fresh_config(Path::new(super::RUNTIMES));
        let machine = Machine::detect();
        if !super::policy::list_gpus(&installed).iter().any(|gpu| {
            config["runtimes"].get(&gpu.runtime).is_some() && large_model_gpu(gpu, &machine)
        }) {
            return;
        }
    }
    offers.push(Offer {
        id: QWEN_ID.into(),
        title: "Qwen3.5 9B (Q4_K_M)".into(),
        description: "Larger Assistant model for GPUs with 8 GB or more, including shared memory on 16 GB systems".into(),
        license: "Apache-2.0".into(),
        kind: Kind::Text,
        url: "https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/3885219b6810b007914f3a7950a8d1b469d598a5/Qwen3.5-9B-Q4_K_M.gguf".into(),
        sha256: QWEN_SHA.into(),
        bytes: 5_680_522_464,
        default: false,
        runtime: Runtime::LlamaCpu { architecture: "qwen35".into() },
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{policy::Gpu, scheduler::memory_policy};

    #[test]
    fn large_model_needs_a_hardware_runtime_and_enough_memory() {
        let mut machine = Machine {
            ram_total_mib: 15 * 1024,
            ram_available_mib: 10 * 1024,
            gpus: vec![memory_policy::Gpu {
                name: "xe".into(),
                unified: true,
                vram_total_mib: 0,
                vram_used_mib: 0,
            }],
        };
        let mut gpu = Gpu {
            runtime: "vulkan".into(),
            id: "Vulkan0".into(),
            name: "Intel Graphics".into(),
            memory_mib: 8192,
        };
        assert!(large_model_gpu(&gpu, &machine));
        machine.ram_total_mib = 12 * 1024;
        assert!(!large_model_gpu(&gpu, &machine));
        machine.gpus[0].unified = false;
        machine.gpus[0].vram_total_mib = 8192;
        assert!(large_model_gpu(&gpu, &machine));
        gpu.name = "llvmpipe".into();
        assert!(!large_model_gpu(&gpu, &machine));
        gpu.name = "GPU".into();
        gpu.runtime = "cuda".into();
        assert!(large_model_gpu(&gpu, &machine));
        gpu.memory_mib = 8191;
        assert!(!large_model_gpu(&gpu, &machine));
    }
}
