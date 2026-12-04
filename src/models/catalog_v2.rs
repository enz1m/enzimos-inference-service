// SPDX-License-Identifier: MIT
//! Catalog v2: signed offers for the Local AI services (OCR, embeddings,
//! vision, speech and later capabilities), published at
//! `https://ai.enzim.dev/v2/catalog.json` with a detached OpenPGP signature
//! in `catalog.json.sig`.
//!
//! v1 (`catalog.rs`) stays frozen because released clients reject unknown
//! fields. v2 differs on purpose:
//! - its own signing key and keyring, separate from the archive key;
//! - `expires` bounds how long an old signed snapshot can be replayed, and a
//!   monotonic high-water mark rejects an older `sequence`;
//! - unknown fields are ignored everywhere, so the format can grow under
//!   `schema: 2`. Missing or malformed required fields reject the whole
//!   catalog. An offer for an unknown capability or engine, or one that
//!   needs a newer client (`min_client`), is hidden instead;
//! - offers pin every file of a bundle, with license, attribution, runtime
//!   ABI, languages and per-device qualification;
//! - `revoked` disables installed copies without deleting them.
//!
//! Installation and the installed registry are in [`install`].

pub mod install;
mod time;

use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};
use std::{
    collections::BTreeSet,
    fmt,
    io::{Read as _, Write as _},
    path::Path,
    process::{Command, Stdio},
};

pub use install::{CapabilityModels, Installed, Registry, Store, inventory, user_inventory};
pub use time::{now, parse_utc};

/// Production origin.
pub const ORIGIN: &str = "https://ai.enzim.dev";
/// Keyring holding the v2 catalog key, shipped by a signed OS update.
pub const KEYRING: &str = "/usr/share/enzimos/keys/ai-catalog-v2.gpg";
/// Primary-key fingerprints accepted for v2: the dedicated catalog key, whose
/// public keyring `deploy/keys/ai-catalog-v2.gpg` is installed at
/// [`KEYRING`]. A signature from any other key is refused. A rotation lists
/// the old and the new fingerprint for one release.
pub const SIGNERS: &[&str] = &["BB0393B866531B8E90983457E6D1B022DDFE7D72"];
/// This client's version, compared with an offer's `min_client`.
pub const CLIENT: &str = env!("CARGO_PKG_VERSION");

const MAX_CATALOG: u64 = 512 * 1024;
const MAX_SIGNATURE: u64 = 8 * 1024;
const MAX_OFFERS: usize = 256;
const MAX_FILES: usize = 64;
const MAX_REVOKED: usize = 1024;
/// Upper bound on one bundle's download.
pub const MAX_BUNDLE_BYTES: u64 = 4 * 1024 * 1024 * 1024;
/// A signed catalog is valid for at most this long after `generated`.
const MAX_VALIDITY: u64 = 120 * 24 * 3600;
/// Tolerated clock difference for `generated` in the future.
const CLOCK_SKEW: u64 = 24 * 3600;

/// Capability ids this client can serve (`org.enzimos.AI1` API.md, plus
/// `chat`). Offers for other ids are hidden.
pub const CAPABILITIES: [&str; 10] = [
    "ocr",
    "embeddings",
    "speech",
    "transcription",
    "translation",
    "vision.detect",
    "vision.labels",
    "image.remove-background",
    "image.segment",
    "chat",
];

/// Runtime engines this client knows.
pub const ENGINES: [&str; 6] = [
    "onnxruntime",
    "openvino",
    "llama.cpp",
    "whisper.cpp",
    "sherpa-onnx",
    "bergamot",
];

/// Why a catalog was not accepted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// Missing, malformed or untrusted signature.
    Signature,
    /// The catalog's `expires` has passed.
    Expired,
    /// `generated` is too far in the future or the validity is too long.
    NotYetValid,
    /// The sequence is older than one already accepted, or the same
    /// sequence carries different content.
    Rollback,
    /// The signed document breaks the format.
    Invalid(String),
    /// Reading, fetching or storing failed.
    Io(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Signature => f.write_str("catalog signature verification failed"),
            Self::Expired => f.write_str("the model catalog has expired"),
            Self::NotYetValid => f.write_str("the model catalog is not valid yet"),
            Self::Rollback => f.write_str("catalog sequence has not advanced"),
            Self::Invalid(why) => write!(f, "invalid signed catalog: {why}"),
            Self::Io(why) => f.write_str(why),
        }
    }
}

impl std::error::Error for Error {}

fn io(error: impl fmt::Display) -> Error {
    Error::Io(error.to_string())
}

/// The signed document.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Catalog {
    /// Always 2. A breaking format gets a new URL.
    pub schema: u32,
    /// Strictly increasing per publication.
    pub sequence: u64,
    /// RFC 3339 UTC (`YYYY-MM-DDTHH:MM:SSZ`).
    pub generated: String,
    /// RFC 3339 UTC; after it, offers are hidden and refreshes refuse it.
    pub expires: String,
    /// Downloadable bundles.
    pub offers: Vec<Offer>,
    /// Withdrawn bundles.
    pub revoked: Vec<Revocation>,
}

/// One downloadable model bundle.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Offer {
    /// Stable id, lowercase.
    pub id: String,
    /// Bundle revision; a new revision has new files.
    pub revision: u32,
    /// Display name.
    pub title: String,
    /// One-line description.
    pub description: String,
    /// Capability ids served (`ocr`, `embeddings`, …).
    pub capabilities: Vec<String>,
    /// Worker profile that loads the bundle (for example `ocr-ppocr-v5`).
    pub profile: String,
    /// Engine and ABI the profile needs.
    pub runtime: Runtime,
    /// BCP 47 language tags the model supports.
    pub languages: Vec<String>,
    /// ISO 15924 script codes, when they matter (OCR).
    #[serde(default)]
    pub scripts: Vec<String>,
    /// Every pinned file.
    pub files: Vec<File>,
    /// SPDX license expression.
    pub license: String,
    /// Where the license text is.
    pub license_url: String,
    /// Attribution text that must be shown with the model.
    pub attribution: String,
    /// Upstream source of the weights.
    #[serde(default)]
    pub source_url: Option<String>,
    /// Expected memory.
    pub memory: Memory,
    /// `basic`, `standard` or `high`; other values display as given.
    pub quality: String,
    /// Per-device measurements from the release's qualification.
    #[serde(default)]
    pub qualification: Vec<Qualification>,
    /// Capabilities this offer is the suggested default for.
    #[serde(default)]
    pub default_for: Vec<String>,
    /// Oldest client version (`x.y.z`) that may install this offer.
    #[serde(default)]
    pub min_client: Option<String>,
    /// Offer ids this one replaces.
    #[serde(default)]
    pub supersedes: Vec<String>,
}

/// Engine, runtime version and ABI requirements.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct Runtime {
    /// One of [`ENGINES`]; other values hide the offer.
    pub engine: String,
    /// Oldest runtime version (`onnxruntime` `1.20`, `sherpa-onnx` `1.12`).
    #[serde(default)]
    pub min_version: Option<String>,
    /// Highest ONNX opset the graphs use.
    #[serde(default)]
    pub max_opset: Option<u32>,
    /// Exact engine revision for ABI-pinned engines (llama.cpp).
    #[serde(default)]
    pub revision: Option<String>,
    /// Model architecture (GGUF `general.architecture`).
    #[serde(default)]
    pub architecture: Option<String>,
}

/// One pinned file of a bundle.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct File {
    /// Role in the profile (`det`, `rec`, `dict`, `model`, `tokenizer`, …).
    pub role: String,
    /// Download URL under `/v2/models/<id>/`.
    pub url: String,
    /// Exact size.
    pub bytes: u64,
    /// SHA-256 of the bytes, lowercase hex.
    pub sha256: String,
}

impl File {
    /// The file name, the URL's last segment. Validated offers always have one.
    #[must_use]
    pub fn name(&self) -> &str {
        self.url.rsplit('/').next().unwrap_or_default()
    }
}

/// Expected memory use. Admission uses locally measured peaks when it has
/// them; these are the fallback.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
pub struct Memory {
    /// Resident after load, MiB.
    pub resident_mib: u32,
    /// Peak while running, MiB.
    pub peak_mib: u32,
    /// Suggested thread count.
    #[serde(default)]
    pub threads: Option<u32>,
}

/// Qualification of an offer on one device class.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct Qualification {
    /// Stable hardware class identifier used to select qualification data.
    pub device: String,
    /// `qualified`, `degraded` or `unqualified`.
    pub status: String,
    /// Runtime version used.
    #[serde(default)]
    pub runtime_version: Option<String>,
    /// Cold load time.
    #[serde(default)]
    pub load_ms: Option<u64>,
    /// Time to the first result after load.
    #[serde(default)]
    pub first_result_ms: Option<u64>,
    /// Measured `memory.peak`.
    #[serde(default)]
    pub peak_mib: Option<u32>,
    /// When it was measured (`YYYY-MM-DD`).
    #[serde(default)]
    pub date: Option<String>,
}

/// A withdrawn bundle.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct Revocation {
    /// Offer id.
    pub id: String,
    /// Bundle digest ([`Offer::digest`]); absent revokes every revision.
    #[serde(default)]
    pub digest: Option<String>,
    /// Shown in Settings.
    pub reason: String,
}

impl Revocation {
    /// Whether this revokes bundle `digest` of offer `id`.
    #[must_use]
    pub fn covers(&self, id: &str, digest: &str) -> bool {
        self.id == id && self.digest.as_deref().is_none_or(|d| d == digest)
    }
}

fn component(s: &str) -> bool {
    (1..=128).contains(&s.len())
        && s.starts_with(|c: char| c.is_ascii_alphanumeric())
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
}

fn lower_id(s: &str) -> bool {
    s.len() <= 64 && component(s) && s == s.to_ascii_lowercase()
}

fn text(s: &str, max: usize) -> bool {
    (1..=max).contains(&s.len()) && !s.chars().any(char::is_control)
}

fn https(s: &str) -> bool {
    s.len() <= 512
        && s.strip_prefix("https://").is_some_and(|rest| {
            !rest.is_empty() && !rest.chars().any(|c| c.is_whitespace() || c.is_control())
        })
}

fn language(s: &str) -> bool {
    (2..=35).contains(&s.len())
        && s.split('-').all(|part| {
            (1..=8).contains(&part.len()) && part.bytes().all(|b| b.is_ascii_alphanumeric())
        })
}

fn script(s: &str) -> bool {
    s.len() == 4
        && s.starts_with(|c: char| c.is_ascii_uppercase())
        && s.bytes().skip(1).all(|b| b.is_ascii_lowercase())
}

/// Parses `x.y.z` (missing parts are 0).
fn version(s: &str) -> Option<[u64; 3]> {
    let mut parts = [0; 3];
    let mut count = 0;
    for (slot, part) in parts.iter_mut().zip(s.split('.')) {
        *slot = part.parse().ok().filter(|_| part.len() <= 9)?;
        count += 1;
    }
    (count >= 1 && s.split('.').count() == count).then_some(parts)
}

/// SHA-256 naming a bundle in the content store: domain-separated from v1
/// folder digests, over `role\tname\tsha256` lines sorted by role.
#[must_use]
pub fn bundle_digest<'a>(files: impl IntoIterator<Item = (&'a str, &'a str, &'a str)>) -> String {
    let mut lines: Vec<_> = files.into_iter().collect();
    lines.sort_unstable();
    let mut digest = Sha256::new();
    digest.update(b"enzimos-ai-bundle-v2\n");
    for (role, name, sha) in lines {
        digest.update(format!("{role}\t{name}\t{sha}\n"));
    }
    format!("{:x}", digest.finalize())
}

impl Offer {
    /// Checks every required field; an error rejects the whole catalog.
    fn check(&self, origin: &str) -> Result<(), String> {
        let fail = |what: &str| Err(format!("offer {:?}: {what}", self.id));
        if !lower_id(&self.id) {
            return fail("id");
        }
        if self.revision == 0 {
            return fail("revision");
        }
        if !text(&self.title, 128) || !text(&self.description, 512) {
            return fail("title or description");
        }
        if self.capabilities.is_empty()
            || self.capabilities.len() > 16
            || !self.capabilities.iter().all(|c| component(c))
        {
            return fail("capabilities");
        }
        if !self
            .default_for
            .iter()
            .all(|c| self.capabilities.contains(c))
        {
            return fail("default_for names a capability the offer lacks");
        }
        if !component(&self.profile) || !component(&self.runtime.engine) {
            return fail("profile or runtime");
        }
        let runtime = &self.runtime;
        if !runtime
            .min_version
            .as_deref()
            .is_none_or(|v| version(v).is_some())
            || !runtime.revision.as_deref().is_none_or(component)
            || !runtime.architecture.as_deref().is_none_or(component)
        {
            return fail("runtime");
        }
        if self.languages.is_empty()
            || self.languages.len() > 256
            || !self.languages.iter().all(|l| language(l))
            || self.scripts.len() > 64
            || !self.scripts.iter().all(|s| script(s))
        {
            return fail("languages or scripts");
        }
        if !text(&self.license, 256)
            || !https(&self.license_url)
            || !text(&self.attribution, 2048)
            || !self.source_url.as_deref().is_none_or(https)
        {
            return fail("license");
        }
        if self.memory.resident_mib == 0
            || self.memory.peak_mib < self.memory.resident_mib
            || self.memory.peak_mib > 64 * 1024
            || self.memory.threads.is_some_and(|t| !(1..=64).contains(&t))
        {
            return fail("memory");
        }
        if !component(&self.quality) {
            return fail("quality");
        }
        if self.qualification.len() > 64
            || !self
                .qualification
                .iter()
                .all(|q| component(&q.device) && component(&q.status))
        {
            return fail("qualification");
        }
        if !self
            .min_client
            .as_deref()
            .is_none_or(|v| version(v).is_some())
        {
            return fail("min_client");
        }
        if self.supersedes.len() > 16 || !self.supersedes.iter().all(|id| lower_id(id)) {
            return fail("supersedes");
        }
        if self.files.is_empty() || self.files.len() > MAX_FILES {
            return fail("files");
        }
        let prefix = format!("{origin}/v2/models/{}/", self.id);
        let mut roles = BTreeSet::new();
        let mut names = BTreeSet::new();
        let mut total: u64 = 0;
        for file in &self.files {
            let name = file.url.strip_prefix(&prefix).filter(|n| component(n));
            let Some(name) = name else {
                return fail("file URL");
            };
            if !component(&file.role) || !roles.insert(&file.role) || !names.insert(name) {
                return fail("duplicate or invalid file role or name");
            }
            if !crate::policy::hex64(&file.sha256) || file.bytes == 0 {
                return fail("file digest or size");
            }
            total = total.saturating_add(file.bytes);
        }
        if total > MAX_BUNDLE_BYTES {
            return fail("bundle too large");
        }
        Ok(())
    }

    /// The bundle digest that names its folder in the content store.
    #[must_use]
    pub fn digest(&self) -> String {
        bundle_digest(
            self.files
                .iter()
                .map(|f| (f.role.as_str(), f.name(), f.sha256.as_str())),
        )
    }

    /// Total download size.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.files.iter().map(|f| f.bytes).sum()
    }

    /// Whether this client can use the offer: a known engine, at least one
    /// known capability, and `min_client` not newer than `client`.
    #[must_use]
    pub fn supported(&self, client: &str) -> bool {
        ENGINES.contains(&self.runtime.engine.as_str())
            && self
                .capabilities
                .iter()
                .any(|c| CAPABILITIES.contains(&c.as_str()))
            && self
                .min_client
                .as_deref()
                .and_then(version)
                .is_none_or(|min| version(client).is_some_and(|have| have >= min))
    }
}

impl Catalog {
    fn check(&self, origin: &str, now: u64) -> Result<(), Error> {
        if self.schema != 2 {
            return Err(Error::Invalid("schema".into()));
        }
        if self.sequence == 0 {
            return Err(Error::Invalid("sequence".into()));
        }
        let (Some(generated), Some(expires)) =
            (parse_utc(&self.generated), parse_utc(&self.expires))
        else {
            return Err(Error::Invalid("timestamps".into()));
        };
        if expires <= generated || expires - generated > MAX_VALIDITY {
            return Err(Error::Invalid("validity period".into()));
        }
        if self.offers.len() > MAX_OFFERS || self.revoked.len() > MAX_REVOKED {
            return Err(Error::Invalid("too many entries".into()));
        }
        let mut ids = BTreeSet::new();
        for offer in &self.offers {
            offer.check(origin).map_err(Error::Invalid)?;
            if !ids.insert(&offer.id) {
                return Err(Error::Invalid(format!("duplicate offer {:?}", offer.id)));
            }
        }
        for revocation in &self.revoked {
            if !lower_id(&revocation.id)
                || !revocation
                    .digest
                    .as_deref()
                    .is_none_or(crate::policy::hex64)
                || !text(&revocation.reason, 512)
            {
                return Err(Error::Invalid("revocation".into()));
            }
        }
        if generated > now.saturating_add(CLOCK_SKEW) {
            return Err(Error::NotYetValid);
        }
        Ok(())
    }

    /// The revocation covering bundle `digest` of offer `id`, if any.
    #[must_use]
    pub fn revocation(&self, id: &str, digest: &str) -> Option<&Revocation> {
        self.revoked.iter().find(|r| r.covers(id, digest))
    }
}

/// A catalog whose signature and format were verified.
#[derive(Debug, Clone)]
pub struct Verified {
    /// The document.
    pub catalog: Catalog,
    /// `expires` has passed: no offers, but revocations still apply.
    pub expired: bool,
    /// SHA-256 of the signed bytes.
    pub sha256: String,
}

impl Verified {
    /// Offers this client may install now: not expired, supported and not
    /// revoked.
    pub fn offers<'a>(&'a self, client: &'a str) -> impl Iterator<Item = &'a Offer> + 'a {
        self.catalog.offers.iter().filter(move |offer| {
            !self.expired
                && offer.supported(client)
                && self
                    .catalog
                    .revocation(&offer.id, &offer.digest())
                    .is_none()
        })
    }

    /// The installable offer `id`.
    #[must_use]
    pub fn offer<'a>(&'a self, id: &str, client: &'a str) -> Option<&'a Offer> {
        self.offers(client).find(|offer| offer.id == id)
    }
}

/// Stored verified pair.
#[derive(Deserialize, Serialize)]
struct Signed {
    catalog: String,
    signature: String,
}

/// Highest accepted sequence and the digest of that document.
#[derive(Deserialize, Serialize, PartialEq, Eq)]
struct HighWater {
    sequence: u64,
    sha256: String,
}

fn bounded_read(path: &Path, limit: u64) -> Result<Vec<u8>, Error> {
    let mut bytes = Vec::new();
    std::fs::File::open(path)
        .and_then(|file| file.take(limit + 1).read_to_end(&mut bytes))
        .map_err(io)?;
    if bytes.len() as u64 > limit {
        return Err(Error::Io("catalog exceeds its size limit".into()));
    }
    Ok(bytes)
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), Error> {
    let parent = path.parent().ok_or_else(|| io("no parent directory"))?;
    let mut staged = tempfile::NamedTempFile::new_in(parent).map_err(io)?;
    staged.write_all(bytes).map_err(io)?;
    staged.as_file().sync_all().map_err(io)?;
    staged.persist(path).map_err(io)?;
    std::fs::File::open(parent)
        .and_then(|dir| dir.sync_all())
        .map_err(io)
}

/// Origin and trust anchor for catalog v2.
#[derive(Debug, Clone, Copy)]
pub struct Source<'a> {
    origin: &'a str,
    keyring: &'a Path,
    signers: &'a [&'a str],
}

impl Default for Source<'static> {
    fn default() -> Self {
        Self {
            origin: ORIGIN,
            keyring: Path::new(KEYRING),
            signers: SIGNERS,
        }
    }
}

impl<'a> Source<'a> {
    /// A source with other trust material: fixtures and staging only.
    #[cfg(any(test, feature = "catalog-fixture"))]
    #[must_use]
    pub fn fixture(origin: &'a str, keyring: &'a Path, signers: &'a [&'a str]) -> Self {
        Self {
            origin,
            keyring,
            signers,
        }
    }

    fn signature_ok(&self, document: &[u8], signature: &[u8]) -> Result<bool, Error> {
        if self.signers.is_empty() || signature.is_empty() {
            return Ok(false);
        }
        let mut sig = tempfile::NamedTempFile::new().map_err(io)?;
        sig.write_all(signature).map_err(io)?;
        let mut doc = tempfile::NamedTempFile::new().map_err(io)?;
        doc.write_all(document).map_err(io)?;
        let result = Command::new("/usr/bin/gpgv")
            .args(["--status-fd", "1", "--keyring"])
            .arg(self.keyring)
            .arg("--")
            .arg(sig.path())
            .arg(doc.path())
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()
            .map_err(|e| Error::Io(format!("gpgv: {e}")))?;
        let stdout = String::from_utf8_lossy(&result.stdout);
        let mut good = 0;
        let mut trusted = false;
        for line in stdout.lines() {
            if line.starts_with("[GNUPG:] GOODSIG ") {
                good += 1;
            }
            if let Some(fields) = line.strip_prefix("[GNUPG:] VALIDSIG ") {
                let fields: Vec<_> = fields.split_ascii_whitespace().collect();
                // Field 10 is the primary key's fingerprint, field 8 the hash
                // algorithm: SHA-256, SHA-384 or SHA-512.
                trusted = fields.len() == 10
                    && self.signers.contains(&fields[9])
                    && matches!(fields[7], "8" | "9" | "10");
            }
        }
        // Exactly one signature, so an appended second one cannot be
        // smuggled past the fingerprint check.
        Ok(result.status.success() && good == 1 && trusted)
    }

    /// Verifies a signed document at time `now` (Unix seconds). An expired
    /// catalog verifies with [`Verified::expired`] set.
    ///
    /// # Errors
    /// The signature, the format or the timestamps are wrong.
    pub fn verify(&self, document: &[u8], signature: &[u8], now: u64) -> Result<Verified, Error> {
        if document.len() as u64 > MAX_CATALOG || signature.len() as u64 > MAX_SIGNATURE {
            return Err(Error::Invalid("size limit".into()));
        }
        if !self.signature_ok(document, signature)? {
            return Err(Error::Signature);
        }
        let catalog: Catalog =
            serde_json::from_slice(document).map_err(|e| Error::Invalid(e.to_string()))?;
        catalog.check(self.origin, now)?;
        let expires = parse_utc(&catalog.expires).unwrap_or_default();
        Ok(Verified {
            catalog,
            expired: now >= expires,
            sha256: format!("{:x}", Sha256::digest(document)),
        })
    }

    fn high_water_path(cache: &Path) -> std::path::PathBuf {
        cache.with_extension("highwater")
    }

    fn high_water(cache: &Path) -> Result<Option<HighWater>, Error> {
        match std::fs::read(Self::high_water_path(cache)) {
            Ok(bytes) => serde_json::from_slice(&bytes)
                .map(Some)
                .map_err(|_| Error::Io("the catalog state is damaged".into())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(io(e)),
        }
    }

    /// Opens the cached catalog, verifying it again. A cache older than the
    /// recorded high-water mark is refused. An expired cache still opens so
    /// its revocations apply; its offers are hidden.
    ///
    /// # Errors
    /// The cache is missing, damaged, untrusted or rolled back.
    pub fn open(&self, cache: &Path, now: u64) -> Result<Verified, Error> {
        use base64::{Engine as _, engine::general_purpose::STANDARD};
        let bytes = bounded_read(cache, 2 * MAX_CATALOG + 2 * MAX_SIGNATURE)?;
        let signed: Signed = serde_json::from_slice(&bytes).map_err(io)?;
        let signature = STANDARD.decode(&signed.signature).map_err(io)?;
        let verified = self.verify(signed.catalog.as_bytes(), &signature, now)?;
        if let Some(mark) = Self::high_water(cache)?
            && (verified.catalog.sequence < mark.sequence
                || (verified.catalog.sequence == mark.sequence && verified.sha256 != mark.sha256))
        {
            return Err(Error::Rollback);
        }
        Ok(verified)
    }

    /// Fetches `/v2/catalog.json` and its signature with HTTPS-only curl,
    /// then [`Self::refresh_with`].
    ///
    /// # Errors
    /// See [`Self::refresh_with`].
    pub fn refresh(&self, cache: &Path, now: u64) -> Result<Verified, Error> {
        let parent = cache
            .parent()
            .ok_or_else(|| io("catalog cache needs a directory"))?;
        std::fs::create_dir_all(parent).map_err(io)?;
        self.refresh_with(cache, now, |name, limit| {
            let staged = tempfile::NamedTempFile::new_in(parent).map_err(|e| e.to_string())?;
            let result = super::catalog::curl()
                .args([
                    "--max-time",
                    "12",
                    "--max-filesize",
                    &limit.to_string(),
                    "--output",
                ])
                .arg(staged.path())
                .arg(format!("{}/v2/{name}", self.origin))
                .output()
                .map_err(|e| format!("curl: {e}"))?;
            if !result.status.success() {
                return Err(format!(
                    "catalog fetch failed: {}",
                    String::from_utf8_lossy(&result.stderr).trim()
                ));
            }
            bounded_read(staged.path(), limit).map_err(|e| e.to_string())
        })
    }

    /// Gets a new catalog through `fetch(name, limit)`, verifies it, refuses
    /// an expired one or a rollback, and atomically replaces the cache and
    /// then the high-water mark. Concurrent refreshes serialize on a lock.
    ///
    /// # Errors
    /// Fetch, verification, expiry, sequence or storage fails; the cache is
    /// then unchanged.
    pub fn refresh_with(
        &self,
        cache: &Path,
        now: u64,
        mut fetch: impl FnMut(&str, u64) -> Result<Vec<u8>, String>,
    ) -> Result<Verified, Error> {
        use base64::{Engine as _, engine::general_purpose::STANDARD};
        let parent = cache
            .parent()
            .ok_or_else(|| io("catalog cache needs a directory"))?;
        std::fs::create_dir_all(parent).map_err(io)?;
        let lock = std::fs::File::create(parent.join("catalog-v2.lock")).map_err(io)?;
        lock.lock().map_err(io)?;
        let document = fetch("catalog.json", MAX_CATALOG).map_err(Error::Io)?;
        let signature = fetch("catalog.json.sig", MAX_SIGNATURE).map_err(Error::Io)?;
        let next = self.verify(&document, &signature, now)?;
        if next.expired {
            return Err(Error::Expired);
        }
        let mark = Self::high_water(cache)?;
        if let Some(mark) = &mark
            && (next.catalog.sequence < mark.sequence
                || (next.catalog.sequence == mark.sequence && next.sha256 != mark.sha256))
        {
            return Err(Error::Rollback);
        }
        let document =
            String::from_utf8(document).map_err(|_| Error::Invalid("not UTF-8".into()))?;
        let signed = Signed {
            catalog: document,
            signature: STANDARD.encode(&signature),
        };
        write_atomic(cache, &serde_json::to_vec(&signed).map_err(io)?)?;
        let next_mark = HighWater {
            sequence: next.catalog.sequence,
            sha256: next.sha256.clone(),
        };
        if mark.as_ref() != Some(&next_mark) {
            write_atomic(
                &Self::high_water_path(cache),
                &serde_json::to_vec(&next_mark).map_err(io)?,
            )?;
        }
        Ok(next)
    }
}

#[cfg(test)]
pub(crate) mod tests;
