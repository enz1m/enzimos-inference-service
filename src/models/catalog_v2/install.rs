// SPDX-License-Identifier: MIT
//! Installed v2 bundles: transactional installs into the content store
//! (`~/.local/share/enzimos/models/<bundle digest>/`), their registry
//! (`~/.config/enzimos/ai-models.json`), revocation, and the per-capability
//! inventory the scheduler reads.
//!
//! An install downloads every file into a private staging folder beside the
//! store, checks each file's size and SHA-256, makes the files read-only and
//! renames the folder into place in one step. A failed download keeps its
//! staging folder for the next try unless the disk is full, and any other
//! failure removes it. Both leave the store and the registry as they were. The registry is
//! separate from `inference.json`, whose released validators reject new
//! model kinds.

use super::{CAPABILITIES, Catalog, File, Memory, Offer, Runtime, Verified, bundle_digest};
use crate::policy;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Registry file name in the user's `enzimos` configuration folder.
pub const REGISTRY: &str = "ai-models.json";
/// Catalog cache name in the user's `enzimos-inference` state folder.
pub const CACHE: &str = "model-catalog-v2.json";
const STAGING: &str = ".v2-staging-";

/// The held store lock. A process started meanwhile shares the open file until
/// it runs its own program, so closing the file alone may not release the lock.
struct Lock(std::fs::File);

impl Drop for Lock {
    fn drop(&mut self) {
        let _ = self.0.unlock();
    }
}
const LOCK: &str = "ai-models.lock";

/// One file of an installed bundle.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct InstalledFile {
    /// Role in the profile.
    pub role: String,
    /// File name inside the bundle folder.
    pub name: String,
    /// Size in bytes.
    pub bytes: u64,
    /// SHA-256.
    pub sha256: String,
}

/// An installed v2 bundle.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct Installed {
    /// Offer id.
    pub id: String,
    /// Offer revision.
    pub revision: u32,
    /// Display name.
    pub title: String,
    /// Capability ids.
    pub capabilities: Vec<String>,
    /// Worker profile.
    pub profile: String,
    /// Engine and ABI.
    pub runtime: Runtime,
    /// BCP 47 languages.
    pub languages: Vec<String>,
    /// ISO 15924 scripts.
    #[serde(default)]
    pub scripts: Vec<String>,
    /// SPDX license expression.
    pub license: String,
    /// License text URL.
    pub license_url: String,
    /// Attribution to show.
    pub attribution: String,
    /// Expected memory from the catalog.
    pub memory: Memory,
    /// Quality tier.
    pub quality: String,
    /// The bundle folder, `<store>/<digest>`.
    pub path: PathBuf,
    /// Bundle digest ([`bundle_digest`]).
    pub digest: String,
    /// Files in the folder.
    pub files: Vec<InstalledFile>,
    /// Catalog sequence the install came from.
    pub catalog_sequence: u64,
    /// Set when a catalog revoked this bundle: the reason. A revoked model
    /// is not used and stays on disk until the user removes it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revoked: Option<String>,
    /// Fields written by newer versions, kept on rewrite.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

impl Installed {
    fn from_offer(offer: &Offer, path: PathBuf, digest: String, sequence: u64) -> Self {
        Self {
            id: offer.id.clone(),
            revision: offer.revision,
            title: offer.title.clone(),
            capabilities: offer.capabilities.clone(),
            profile: offer.profile.clone(),
            runtime: offer.runtime.clone(),
            languages: offer.languages.clone(),
            scripts: offer.scripts.clone(),
            license: offer.license.clone(),
            license_url: offer.license_url.clone(),
            attribution: offer.attribution.clone(),
            memory: offer.memory,
            quality: offer.quality.clone(),
            path,
            digest,
            files: offer
                .files
                .iter()
                .map(|f| InstalledFile {
                    role: f.role.clone(),
                    name: f.name().to_owned(),
                    bytes: f.bytes,
                    sha256: f.sha256.clone(),
                })
                .collect(),
            catalog_sequence: sequence,
            revoked: None,
            extra: Map::new(),
        }
    }

    /// Whether the model may be used.
    #[must_use]
    pub fn usable(&self) -> bool {
        self.revoked.is_none()
    }

    /// The path of the file with `role`.
    #[must_use]
    pub fn file(&self, role: &str) -> Option<PathBuf> {
        self.files
            .iter()
            .find(|f| f.role == role)
            .map(|f| self.path.join(&f.name))
    }

    /// Checks the folder against the record: named by its digest, the
    /// digest matching the files, and each file a regular file with its
    /// recorded SHA-256 (cached by file identity, see
    /// [`policy::digest_matches`]).
    ///
    /// # Errors
    /// Says what does not match.
    pub fn verify(&self) -> Result<(), String> {
        let named = self.path.file_name().and_then(|n| n.to_str()) == Some(self.digest.as_str());
        let computed = bundle_digest(
            self.files
                .iter()
                .map(|f| (f.role.as_str(), f.name.as_str(), f.sha256.as_str())),
        );
        if !named
            || computed != self.digest
            || !std::fs::symlink_metadata(&self.path).is_ok_and(|m| m.is_dir())
        {
            return Err(format!(
                "{}: the model folder does not match its record",
                self.id
            ));
        }
        for file in &self.files {
            let path = self.path.join(&file.name);
            let regular = std::fs::symlink_metadata(&path)
                .is_ok_and(|m| m.is_file() && m.len() == file.bytes);
            if !regular
                || !policy::digest_matches(&path, &file.sha256).map_err(|e| e.to_string())?
            {
                return Err(format!(
                    "{}: {} does not match its digest",
                    self.id, file.name
                ));
            }
        }
        Ok(())
    }
}

/// `ai-models.json`.
#[derive(Debug, Clone, Default, PartialEq, Deserialize, Serialize)]
pub struct Registry {
    /// Format version, 1.
    #[serde(default = "one")]
    pub schema: u32,
    /// Installed bundles by offer id.
    #[serde(default)]
    pub models: BTreeMap<String, Installed>,
    /// Fields written by newer versions, kept on rewrite.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

fn one() -> u32 {
    1
}

/// Models for one capability.
#[derive(Debug, Clone, Default)]
pub struct CapabilityModels {
    /// Installed bundles serving it, revoked ones included (check
    /// [`Installed::usable`]); revocations from the current catalog are
    /// already applied.
    pub installed: Vec<Installed>,
    /// Offers that can be installed now. An offer whose
    /// [`Offer::digest`] equals an installed digest is already installed;
    /// the same id with another digest is an update.
    pub offers: Vec<Offer>,
    /// The catalog's suggested default offer id.
    pub default_offer: Option<String>,
}

/// Lists installed models and installable offers for every capability this
/// client knows.
#[must_use]
pub fn inventory(
    verified: Option<&Verified>,
    registry: &Registry,
    client: &str,
) -> BTreeMap<&'static str, CapabilityModels> {
    let catalog: Option<&Catalog> = verified.map(|v| &v.catalog);
    CAPABILITIES
        .iter()
        .map(|&capability| {
            let has = |caps: &[String]| caps.iter().any(|c| c == capability);
            let installed = registry
                .models
                .values()
                .filter(|m| has(&m.capabilities))
                .map(|m| {
                    let mut m = m.clone();
                    if m.revoked.is_none()
                        && let Some(r) = catalog.and_then(|c| c.revocation(&m.id, &m.digest))
                    {
                        m.revoked = Some(r.reason.clone());
                    }
                    m
                })
                .collect();
            let offers: Vec<Offer> = verified
                .into_iter()
                .flat_map(|v| v.offers(client))
                .filter(|o| has(&o.capabilities))
                .cloned()
                .collect();
            let default_offer = offers
                .iter()
                .find(|o| has(&o.default_for))
                .map(|o| o.id.clone());
            (
                capability,
                CapabilityModels {
                    installed,
                    offers,
                    default_offer,
                },
            )
        })
        .collect()
}

fn home(var: &str, fallback: &str) -> Option<PathBuf> {
    std::env::var_os(var)
        .map(PathBuf::from)
        .filter(|path| path.is_absolute())
        .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(fallback)))
}

/// The user's catalog v2 cache path.
#[must_use]
pub fn cache_path() -> Option<PathBuf> {
    home("XDG_STATE_HOME", ".local/state").map(|p| p.join("enzimos-inference").join(CACHE))
}

/// The inventory for the current user: the cached catalog if it verifies
/// (an unusable cache only hides offers) and the installed registry.
///
/// # Errors
/// The registry cannot be read.
pub fn user_inventory(
    source: &super::Source<'_>,
    client: &str,
) -> Result<BTreeMap<&'static str, CapabilityModels>, String> {
    let store = Store::for_user()?;
    let registry = store.registry()?;
    let verified = cache_path().and_then(|cache| source.open(&cache, super::now()).ok());
    Ok(inventory(verified.as_ref(), &registry, client))
}

/// Downloads `file` to `dest` with HTTPS-only curl, capped at its size.
/// Continues a partial `dest` where the server allows it.
///
/// # Errors
/// curl fails; `StorageFull` when it could not write `dest`.
pub fn curl_download(file: &File, dest: &Path) -> io::Result<()> {
    const WRITE_ERROR: i32 = 23;
    const NO_RANGES: i32 = 33;
    if std::fs::metadata(dest).is_ok_and(|m| m.len() == file.bytes) {
        return Ok(());
    }
    let run = || {
        super::super::catalog::curl()
            .args([
                "--speed-limit",
                "1024",
                "--speed-time",
                "45",
                "--max-filesize",
                &file.bytes.to_string(),
                "--continue-at",
                "-",
                "--output",
            ])
            .arg(dest)
            .arg(&file.url)
            .output()
            .map_err(|e| io::Error::new(e.kind(), format!("curl: {e}")))
    };
    let mut result = run()?;
    if result.status.code() == Some(NO_RANGES) {
        std::fs::remove_file(dest)?;
        result = run()?;
    }
    if result.status.success() {
        Ok(())
    } else {
        let kind = if result.status.code() == Some(WRITE_ERROR) {
            io::ErrorKind::StorageFull
        } else {
            io::ErrorKind::Other
        };
        let detail = String::from_utf8_lossy(&result.stderr);
        Err(io::Error::new(
            kind,
            format!("the download failed: {}", detail.trim()),
        ))
    }
}

fn set_mode(path: &Path, mode: u32) -> Result<(), String> {
    use std::os::unix::fs::PermissionsExt as _;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode))
        .map_err(|e| format!("{}: {e}", path.display()))
}

/// Removes a store folder this module created: a real directory directly
/// in `root`, named by a digest or a staging prefix. Its files are
/// read-only but removable once the folder is writable.
fn remove_tree(root: &Path, dir: &Path) -> Result<(), String> {
    let ours = dir.parent() == Some(root)
        && dir
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| policy::hex64(n.strip_prefix(STAGING).unwrap_or(n)));
    match std::fs::symlink_metadata(dir) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e.to_string()),
        Ok(m) if !ours || !m.is_dir() => Err(format!("{}: not a model folder", dir.display())),
        Ok(_) => {
            set_mode(dir, 0o700)?;
            std::fs::remove_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))
        }
    }
}

/// Removes the staging folder unless disarmed.
struct Staging<'a> {
    root: &'a Path,
    dir: Option<PathBuf>,
}

impl Drop for Staging<'_> {
    fn drop(&mut self) {
        if let Some(dir) = self.dir.take() {
            let _ = remove_tree(self.root, &dir);
        }
    }
}

fn check_file(path: &Path, file: &File) -> Result<(), String> {
    let meta = std::fs::symlink_metadata(path).map_err(|e| format!("{}: {e}", file.name()))?;
    if !meta.is_file() {
        return Err(format!(
            "{}: the download is not a regular file",
            file.name()
        ));
    }
    if meta.len() != file.bytes {
        return Err(format!(
            "{}: the download size does not match the catalog",
            file.name()
        ));
    }
    let sha = policy::file_sha256(path).map_err(|e| format!("{}: {e}", file.name()))?;
    if sha != file.sha256 {
        return Err(format!(
            "{}: the download's SHA-256 does not match the catalog",
            file.name()
        ));
    }
    std::fs::File::open(path)
        .and_then(|f| f.sync_all())
        .map_err(|e| e.to_string())
}

/// The content store and the registry of one account.
#[derive(Debug, Clone)]
pub struct Store {
    root: PathBuf,
    registry: PathBuf,
}

impl Store {
    /// A store at `root` with its registry file at `registry`.
    #[must_use]
    pub fn new(root: impl Into<PathBuf>, registry: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            registry: registry.into(),
        }
    }

    /// `~/.local/share/enzimos/models` and `~/.config/enzimos/ai-models.json`.
    ///
    /// # Errors
    /// There is no home directory.
    pub fn for_user() -> Result<Self, String> {
        let data = home("XDG_DATA_HOME", ".local/share").ok_or("no home directory")?;
        let config = home("XDG_CONFIG_HOME", ".config").ok_or("no home directory")?;
        Ok(Self::new(
            data.join("enzimos/models"),
            config.join("enzimos").join(REGISTRY),
        ))
    }

    /// The registry file.
    #[must_use]
    pub fn registry_path(&self) -> &Path {
        &self.registry
    }

    /// Reads the registry; a missing file is an empty registry.
    ///
    /// # Errors
    /// The file cannot be read or parsed.
    pub fn registry(&self) -> Result<Registry, String> {
        match std::fs::read(&self.registry) {
            Ok(bytes) => {
                let registry: Registry = serde_json::from_slice(&bytes)
                    .map_err(|e| format!("{}: {e}", self.registry.display()))?;
                if registry.schema != 1 {
                    return Err("unsupported AI model registry schema".into());
                }
                Ok(registry)
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Registry {
                schema: 1,
                ..Registry::default()
            }),
            Err(e) => Err(format!("{}: {e}", self.registry.display())),
        }
    }

    fn lock(&self) -> Result<Lock, String> {
        let parent = self
            .registry
            .parent()
            .ok_or("the registry needs a folder")?;
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        let lock =
            std::fs::File::create(parent.join(LOCK)).map_err(|e| e.to_string())?;
        lock.lock().map_err(|e| e.to_string())?;
        Ok(Lock(lock))
    }

    fn save(&self, registry: &Registry) -> Result<(), String> {
        use std::os::unix::fs::PermissionsExt as _;
        let parent = self
            .registry
            .parent()
            .ok_or("the registry needs a folder")?;
        let mut staged = tempfile::NamedTempFile::new_in(parent).map_err(|e| e.to_string())?;
        staged
            .as_file()
            .set_permissions(std::fs::Permissions::from_mode(0o600))
            .map_err(|e| e.to_string())?;
        let mut bytes = serde_json::to_vec_pretty(registry).map_err(|e| e.to_string())?;
        bytes.push(b'\n');
        staged.write_all(&bytes).map_err(|e| e.to_string())?;
        staged.as_file().sync_all().map_err(|e| e.to_string())?;
        staged.persist(&self.registry).map_err(|e| e.to_string())?;
        std::fs::File::open(parent)
            .and_then(|d| d.sync_all())
            .map_err(|e| e.to_string())
    }

    /// Removes `dir` if no registry entry uses it.
    fn reclaim(&self, registry: &Registry, dir: &Path) {
        if registry.models.values().all(|m| m.path != dir) {
            let _ = remove_tree(&self.root, dir);
        }
    }

    /// Checks a bundle folder that already exists under the digest name.
    fn check_existing(dir: &Path, offer: &Offer) -> Result<(), String> {
        for file in &offer.files {
            let path = dir.join(file.name());
            if !std::fs::symlink_metadata(&path).is_ok_and(|m| m.is_file() && m.len() == file.bytes)
                || !policy::digest_matches(&path, &file.sha256).map_err(|e| e.to_string())?
            {
                return Err("the stored model folder's digest does not match its name".into());
            }
        }
        Ok(())
    }

    /// Installs offer `id` from a verified catalog, getting each file with
    /// `download(file, dest)`. Replaces an older revision of the same id and
    /// reclaims its folder.
    ///
    /// # Errors
    /// The offer is not installable, a download or check fails, or the store
    /// cannot be written; nothing is changed then.
    pub fn install(
        &self,
        verified: &Verified,
        id: &str,
        client: &str,
        mut download: impl FnMut(&File, &Path) -> io::Result<()>,
    ) -> Result<Installed, String> {
        let offer = verified.offer(id, client).ok_or(
            "the model is not offered: unknown, revoked, unsupported, or the catalog has expired",
        )?;
        let digest = offer.digest();
        let _lock = self.lock()?;
        let mut registry = self.registry()?;
        if let Some(current) = registry.models.get(id)
            && current.digest == digest
            && current.usable()
            && current.verify().is_ok()
        {
            return Ok(current.clone());
        }
        std::fs::create_dir_all(&self.root).map_err(|e| e.to_string())?;
        let target = self.root.join(&digest);
        let created = if std::fs::symlink_metadata(&target).is_ok_and(|m| m.is_dir()) {
            Self::check_existing(&target, offer)?;
            false
        } else {
            let dir = self.root.join(format!("{STAGING}{digest}"));
            self.remove_staging(|path| path != dir);
            if !dir.is_dir() {
                std::fs::create_dir(&dir).map_err(|e| e.to_string())?;
            }
            let mut staging = Staging {
                root: &self.root,
                dir: Some(dir.clone()),
            };
            set_mode(&dir, 0o700)?;
            for file in &offer.files {
                let dest = dir.join(file.name());
                if let Err(error) = download(file, &dest) {
                    if error.kind() != io::ErrorKind::StorageFull {
                        staging.dir = None;
                        // Only an empty folder goes; the next try continues the rest.
                        let _ = std::fs::remove_dir(&dir);
                    }
                    return Err(error.to_string());
                }
                check_file(&dest, file)?;
                set_mode(&dest, 0o444)?;
            }
            set_mode(&dir, 0o555)?;
            std::fs::rename(&dir, &target).map_err(|e| e.to_string())?;
            staging.dir = None;
            std::fs::File::open(&self.root)
                .and_then(|d| d.sync_all())
                .map_err(|e| e.to_string())?;
            true
        };
        let installed =
            Installed::from_offer(offer, target.clone(), digest, verified.catalog.sequence);
        let previous = registry.models.insert(id.to_owned(), installed.clone());
        if let Err(error) = self.save(&registry) {
            if created {
                let _ = remove_tree(&self.root, &target);
            }
            return Err(error);
        }
        if let Some(previous) = previous {
            self.reclaim(&registry, &previous.path);
        }
        Ok(installed)
    }

    /// Removes unfinished installs begun at least `age` ago. Does nothing
    /// while another install runs.
    pub fn discard_unfinished(&self, age: Duration) {
        let Some(parent) = self.registry.parent() else {
            return;
        };
        let Ok(lock) = std::fs::File::create(parent.join(LOCK)) else {
            return;
        };
        if lock.try_lock().is_ok() {
            let _lock = Lock(lock);
            self.remove_staging(|path| {
                let begun = std::fs::symlink_metadata(path).and_then(|m| m.modified());
                begun.is_ok_and(|begun| begun.elapsed().unwrap_or_default() >= age)
            });
        }
    }

    /// Needs the lock.
    fn remove_staging(&self, unwanted: impl Fn(&Path) -> bool) {
        for entry in std::fs::read_dir(&self.root).into_iter().flatten().flatten() {
            if entry.file_name().to_string_lossy().starts_with(STAGING) && unwanted(&entry.path()) {
                let _ = remove_tree(&self.root, &entry.path());
            }
        }
    }

    /// Unregisters `id` and reclaims its folder.
    ///
    /// # Errors
    /// It is not installed or the registry cannot be written.
    pub fn remove(&self, id: &str) -> Result<(), String> {
        let _lock = self.lock()?;
        let mut registry = self.registry()?;
        let removed = registry
            .models
            .remove(id)
            .ok_or_else(|| format!("no model named {id}"))?;
        self.save(&registry)?;
        self.reclaim(&registry, &removed.path);
        Ok(())
    }

    /// Marks installed bundles that `verified` revokes. They stay on disk
    /// until the user removes them. Returns the newly revoked ids.
    ///
    /// # Errors
    /// The registry cannot be read or written.
    pub fn apply_revocations(&self, verified: &Verified) -> Result<Vec<String>, String> {
        let _lock = self.lock()?;
        let mut registry = self.registry()?;
        let mut revoked = Vec::new();
        for model in registry.models.values_mut() {
            if model.revoked.is_none()
                && let Some(r) = verified.catalog.revocation(&model.id, &model.digest)
            {
                model.revoked = Some(r.reason.clone());
                revoked.push(model.id.clone());
            }
        }
        if !revoked.is_empty() {
            self.save(&registry)?;
        }
        Ok(revoked)
    }
}
