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
                    optional_variant(&self.id, &self.sha256).is_some()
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

/// Optional package-pinned Qwen3.5 2B chat model.
pub const QWEN_2B_ID: &str = "qwen3.5-2b";
pub(crate) const QWEN_2B_SHA: &str =
    "aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223";

/// Optional package-pinned Qwen3.5 4B chat model.
pub const QWEN_4B_ID: &str = "qwen3.5-4b";
pub(crate) const QWEN_4B_SHA: &str =
    "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4";

/// Optional package-pinned Gemma 4 E4B chat model.
pub const GEMMA_4_E4B_ID: &str = "gemma-4-e4b";
pub(crate) const GEMMA_4_E4B_SHA: &str =
    "85a896a047553e842f25297ee5b031d64ff30147d9c4af17b1e4b394cd1fab87";

/// The optional large Assistant model.
pub const QWEN_ID: &str = "qwen3.5-9b";
pub(crate) const QWEN_SHA: &str =
    "03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8";

pub(crate) const IQ_ID: &str = "qwen3.5-9b-iq2-m";
pub(crate) const IQ_SHA: &str = "a31b6b4c603ddd66b5496ee065c9dd13b2b6de77dce9e5d59609aef8d39868e7";

#[derive(Clone, Copy)]
pub(crate) struct Variant {
    pub(crate) id: &'static str,
    pub(crate) title: &'static str,
    pub(crate) sha: &'static str,
    pub(crate) url: &'static str,
    pub(crate) architecture: &'static str,
    pub(crate) license: &'static str,
    pub(crate) bytes: u64,
    pub(crate) gpu_mib: u64,
    pub(crate) min_ram_mib: u64,
    pub(crate) worker_mib: u64,
    pub(crate) gpu_context: u64,
    pub(crate) requires_gpu: bool,
    pub(crate) disable_ctx_checkpoints: bool,
    pub(crate) cpu_per_layer_embeddings: bool,
    pub(crate) supports_reasoning: bool,
    pub(crate) description: &'static str,
}

const VARIANTS: [Variant; 5] = [
    Variant {
        id: QWEN_2B_ID,
        title: "Qwen3.5 2B (Q4_K_M)",
        sha: QWEN_2B_SHA,
        url: "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/f6d5376be1edb4d416d56da11e5397a961aca8ae/Qwen3.5-2B-Q4_K_M.gguf",
        architecture: "qwen35",
        license: "Apache-2.0",
        bytes: 1_280_835_840,
        gpu_mib: 2048,
        min_ram_mib: 0,
        worker_mib: 3072,
        gpu_context: 65536,
        requires_gpu: false,
        disable_ctx_checkpoints: false,
        cpu_per_layer_embeddings: false,
        supports_reasoning: true,
        description: "Compact tool-use model with thinking support (~2.5 GB RAM or 2 GB+ GPU at 8K)",
    },
    Variant {
        id: QWEN_4B_ID,
        title: "Qwen3.5 4B (Q4_K_M)",
        sha: QWEN_4B_SHA,
        url: "https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/e87f176479d0855a907a41277aca2f8ee7a09523/Qwen3.5-4B-Q4_K_M.gguf",
        architecture: "qwen35",
        license: "Apache-2.0",
        bytes: 2_740_937_888,
        gpu_mib: 4096,
        min_ram_mib: 7 * 1024,
        worker_mib: 6144,
        gpu_context: 65536,
        requires_gpu: false,
        disable_ctx_checkpoints: false,
        cpu_per_layer_embeddings: false,
        supports_reasoning: true,
        description: "Balanced model with thinking support (4 GB+ GPU or 8 GB+ RAM; ~3.5 GB VRAM at 8K)",
    },
    Variant {
        id: GEMMA_4_E4B_ID,
        title: "Gemma 4 E4B (Q4_K_M)",
        sha: GEMMA_4_E4B_SHA,
        url: "https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/resolve/bfc15c382204943c3a8fff0c750b94ae2364d7a3/gemma-4-E4B-it-Q4_K_M.gguf",
        architecture: "gemma4",
        license: "Apache-2.0",
        bytes: 4_977_171_584,
        gpu_mib: 4096,
        min_ram_mib: 12 * 1024,
        worker_mib: 9216,
        gpu_context: 65536,
        requires_gpu: false,
        disable_ctx_checkpoints: false,
        cpu_per_layer_embeddings: true,
        supports_reasoning: true,
        description: "Gemma 4 with CPU per-layer embeddings (4 GB+ GPU + 8 GB+ RAM, or 12 GB+ RAM)",
    },
    Variant {
        id: QWEN_ID,
        title: "Qwen3.5 9B (Q4_K_M)",
        sha: QWEN_SHA,
        url: "https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/3885219b6810b007914f3a7950a8d1b469d598a5/Qwen3.5-9B-Q4_K_M.gguf",
        architecture: "qwen35",
        license: "Apache-2.0",
        bytes: 5_680_522_464,
        gpu_mib: 8192,
        min_ram_mib: 14 * 1024,
        worker_mib: 9216,
        gpu_context: 65536,
        requires_gpu: true,
        disable_ctx_checkpoints: true,
        cpu_per_layer_embeddings: false,
        supports_reasoning: true,
        description: "Larger Assistant model for GPUs with 8 GB or more, including shared memory on 16 GB systems",
    },
    Variant {
        id: IQ_ID,
        title: "Qwen3.5 9B (UD-IQ2_M)",
        sha: IQ_SHA,
        url: "https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/3885219b6810b007914f3a7950a8d1b469d598a5/Qwen3.5-9B-UD-IQ2_M.gguf",
        architecture: "qwen35",
        license: "Apache-2.0",
        bytes: 3_649_365_216,
        gpu_mib: 6144,
        min_ram_mib: 14 * 1024,
        worker_mib: 9216,
        gpu_context: 65536,
        requires_gpu: true,
        disable_ctx_checkpoints: false,
        cpu_per_layer_embeddings: false,
        supports_reasoning: true,
        description: "Larger Assistant model for GPUs with 6–8 GB of memory",
    },
];

/// Whether the package provides the offer instead of the network index.
pub fn package_offer(id: &str) -> bool {
    VARIANTS.iter().any(|v| v.id == id)
}

pub(crate) fn optional_variant(id: &str, digest: &str) -> Option<Variant> {
    VARIANTS.into_iter().find(|v| v.id == id && v.sha == digest)
}

fn gpu_variant(gpu: &super::policy::Gpu, machine: &Machine) -> Option<Variant> {
    let name = gpu.name.to_ascii_lowercase();
    if !matches!(gpu.runtime.as_str(), "vulkan" | "cuda")
        || ["llvmpipe", "lavapipe", "swiftshader"]
            .iter()
            .any(|s| name.contains(s))
    {
        return None;
    }
    VARIANTS
        .into_iter()
        .filter(|v| v.requires_gpu)
        .find(|v| {
            gpu.memory_mib >= v.gpu_mib
                && (gpu.runtime == "cuda"
                    || machine.gpus.iter().any(|device| {
                        if device.unified {
                            machine.ram_total_mib >= 14 * 1024
                        } else {
                            device.vram_total_mib >= v.gpu_mib
                        }
                    }))
        })
}

fn has_discrete_gpu(gpu: &super::policy::Gpu, machine: &Machine, required_mib: u64) -> bool {
    let name = gpu.name.to_ascii_lowercase();
    if !matches!(gpu.runtime.as_str(), "vulkan" | "cuda")
        || ["llvmpipe", "lavapipe", "swiftshader"]
            .iter()
            .any(|s| name.contains(s))
        || gpu.memory_mib < required_mib
    {
        return false;
    }
    gpu.runtime == "cuda"
        || machine
            .gpus
            .iter()
            .any(|device| !device.unified && device.vram_total_mib >= required_mib)
}

fn variant_fits(
    v: Variant,
    best_9b: Option<Variant>,
    gpus: &[super::policy::Gpu],
    machine: &Machine,
) -> bool {
    if v.requires_gpu {
        return best_9b.is_some_and(|pick| pick.id == v.id);
    }
    let discrete_ok = gpus
        .iter()
        .any(|gpu| has_discrete_gpu(gpu, machine, v.gpu_mib))
        && (!v.cpu_per_layer_embeddings || machine.ram_total_mib >= 7 * 1024);
    v.min_ram_mib == 0 || machine.ram_total_mib >= v.min_ram_mib || discrete_ok
}

fn estimated_memory_gib(v: Variant) -> u64 {
    match v.id {
        QWEN_2B_ID => 3,
        QWEN_4B_ID => 5,
        GEMMA_4_E4B_ID => 7,
        IQ_ID => 6,
        _ => 8,
    }
}

fn offer_description(
    v: Variant,
    best_9b: Option<Variant>,
    gpus: &[super::policy::Gpu],
    machine: &Machine,
) -> String {
    if variant_fits(v, best_9b, gpus, machine) {
        v.description.to_owned()
    } else {
        format!(
            "{} Needs about {} GB of memory; may not load on this device.",
            v.description,
            estimated_memory_gib(v),
        )
    }
}

/// Adds compatible package-pinned optional offers and preserves installed variants.
///
/// All four optional models (Qwen3.5 2B, Qwen3.5 4B, Gemma 4 E4B, and Qwen3.5 9B)
/// are always listed on every machine so the user decides; models whose estimated
/// footprint exceeds the device's available RAM/VRAM carry a plain advisory note.
pub fn include_optional(offers: &mut Vec<Offer>, config: &Value) {
    offers.retain(|offer| !package_offer(&offer.id));
    let installed = super::fresh_config(Path::new(super::RUNTIMES));
    let machine = Machine::detect();
    let gpus: Vec<_> = super::policy::list_gpus(&installed)
        .into_iter()
        .filter(|gpu| config["runtimes"].get(&gpu.runtime).is_some())
        .collect();
    let best_9b = gpus
        .iter()
        .filter_map(|gpu| gpu_variant(gpu, &machine))
        .max_by_key(|v| v.gpu_mib);
    let pick_9b = best_9b.map_or(QWEN_ID, |v| v.id);
    for v in VARIANTS {
        match config["models"].get(v.id) {
            Some(item) if item["sha256"] != v.sha => continue,
            None if v.requires_gpu && v.id != pick_9b => continue,
            _ => {}
        }
        offers.push(Offer {
            id: v.id.into(),
            title: v.title.into(),
            description: offer_description(v, best_9b, &gpus, &machine),
            license: v.license.into(),
            kind: Kind::Text,
            url: v.url.into(),
            sha256: v.sha.into(),
            bytes: v.bytes,
            default: false,
            runtime: Runtime::LlamaCpu {
                architecture: v.architecture.into(),
            },
        });
    }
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
        assert_eq!(gpu_variant(&gpu, &machine).unwrap().id, QWEN_ID);
        machine.ram_total_mib = 12 * 1024;
        assert!(gpu_variant(&gpu, &machine).is_none());
        machine.gpus[0].unified = false;
        machine.gpus[0].vram_total_mib = 8192;
        assert_eq!(gpu_variant(&gpu, &machine).unwrap().id, QWEN_ID);
        gpu.name = "llvmpipe".into();
        assert!(gpu_variant(&gpu, &machine).is_none());
        gpu.name = "GPU".into();
        gpu.runtime = "cuda".into();
        assert_eq!(gpu_variant(&gpu, &machine).unwrap().id, QWEN_ID);
        for mib in [6144, 8191] {
            gpu.memory_mib = mib;
            assert_eq!(gpu_variant(&gpu, &machine).unwrap().id, IQ_ID);
        }
        gpu.memory_mib = 6143;
        assert!(gpu_variant(&gpu, &machine).is_none());
    }

    #[test]
    fn optional_offers_always_listed_with_memory_warning_when_tight() {
        let listed_and_warned = |gpus: &[Gpu], machine: &Machine| -> (Vec<&'static str>, Vec<&'static str>) {
            let best_9b = gpus
                .iter()
                .filter_map(|gpu| gpu_variant(gpu, machine))
                .max_by_key(|v| v.gpu_mib);
            let pick_9b = best_9b.map_or(QWEN_ID, |v| v.id);
            let mut listed = Vec::new();
            let mut warned = Vec::new();
            for v in VARIANTS {
                if v.requires_gpu && v.id != pick_9b {
                    continue;
                }
                listed.push(v.id);
                let desc = offer_description(v, best_9b, gpus, machine);
                if desc.contains("may not load on this device") {
                    warned.push(v.id);
                }
            }
            (listed, warned)
        };

        // 8 GB CPU-only: all 4 listed; Gemma 4 E4B and Qwen3.5 9B carry a warning
        let cpu_8g = Machine {
            ram_total_mib: 8 * 1024,
            ram_available_mib: 5 * 1024,
            gpus: vec![],
        };
        let (listed, warned) = listed_and_warned(&[], &cpu_8g);
        assert_eq!(listed, vec![QWEN_2B_ID, QWEN_4B_ID, GEMMA_4_E4B_ID, QWEN_ID]);
        assert_eq!(warned, vec![GEMMA_4_E4B_ID, QWEN_ID]);

        // 8 GB unified iGPU: shared memory does NOT clear the warning for Gemma/9B
        let igpu_8g = Machine {
            ram_total_mib: 8 * 1024,
            ram_available_mib: 5 * 1024,
            gpus: vec![memory_policy::Gpu {
                name: "i915".into(),
                unified: true,
                vram_total_mib: 0,
                vram_used_mib: 0,
            }],
        };
        let vk_shared = [Gpu {
            runtime: "vulkan".into(),
            id: "Vulkan0".into(),
            name: "Intel Graphics".into(),
            memory_mib: 6144,
        }];
        let (listed, warned) = listed_and_warned(&vk_shared, &igpu_8g);
        assert_eq!(listed, vec![QWEN_2B_ID, QWEN_4B_ID, GEMMA_4_E4B_ID, QWEN_ID]);
        assert_eq!(warned, vec![GEMMA_4_E4B_ID, QWEN_ID]);

        // 8 GB RAM + 4 GB discrete GPU: Gemma 4 E4B fits; only Qwen3.5 9B warns
        let dgpu_4g = Machine {
            ram_total_mib: 8 * 1024,
            ram_available_mib: 5 * 1024,
            gpus: vec![memory_policy::Gpu {
                name: "amdgpu".into(),
                unified: false,
                vram_total_mib: 4096,
                vram_used_mib: 0,
            }],
        };
        let vk_4g = [Gpu {
            runtime: "vulkan".into(),
            id: "Vulkan0".into(),
            name: "Radeon RX".into(),
            memory_mib: 4096,
        }];
        let (listed, warned) = listed_and_warned(&vk_4g, &dgpu_4g);
        assert_eq!(listed, vec![QWEN_2B_ID, QWEN_4B_ID, GEMMA_4_E4B_ID, QWEN_ID]);
        assert_eq!(warned, vec![QWEN_ID]);

        // 16 GB unified laptop (15 GiB MemTotal + 10 GB shared Vulkan): all 4 listed, no warnings
        let unified_16g = Machine {
            ram_total_mib: 15 * 1024,
            ram_available_mib: 11 * 1024,
            gpus: vec![memory_policy::Gpu {
                name: "xe".into(),
                unified: true,
                vram_total_mib: 0,
                vram_used_mib: 0,
            }],
        };
        let vk_10g = [Gpu {
            runtime: "vulkan".into(),
            id: "Vulkan0".into(),
            name: "Intel Graphics".into(),
            memory_mib: 10240,
        }];
        let (listed, warned) = listed_and_warned(&vk_10g, &unified_16g);
        assert_eq!(listed, vec![QWEN_2B_ID, QWEN_4B_ID, GEMMA_4_E4B_ID, QWEN_ID]);
        assert!(warned.is_empty());
    }
}
