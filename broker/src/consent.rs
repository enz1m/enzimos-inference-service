// SPDX-License-Identifier: MIT
//! Consent prompts for Flatpak callers.
//!
//! The Shell Access dialog offers Allow or Deny, with a choice to always
//! allow the app. The broker supplies the verified app identity and fixed
//! wording. An app that is always allowed is remembered until Settings
//! revokes it; otherwise an answer covers the app's follow-up requests for
//! the same capability only while they keep arriving within a short window.
use enzimos_ai_ipc::Capability;
use std::collections::HashMap;
use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use zbus::zvariant::{ObjectPath, OwnedValue, Value};

/// Bus name of the Shell's portal backend.
pub const BACKEND: &str = "org.freedesktop.impl.portal.desktop.enzui";
const PATH: &str = "/org/freedesktop/portal/desktop";
const ACCESS: &str = "org.freedesktop.impl.portal.Access";
const REQUEST: &str = "org.freedesktop.impl.portal.Request";
/// An unanswered prompt counts as a denial after this long.
pub const PROMPT_TIMEOUT: Duration = Duration::from_secs(300);
/// How long an Allow keeps covering an app's further requests for the same
/// capability after its last one, so one question with several model calls
/// is asked about once.
pub const FOLLOW_UP: Duration = Duration::from_secs(60);
/// The longest an Allow covers follow-up requests in total.
const FOLLOW_UP_LIMIT: Duration = Duration::from_secs(600);
/// The dialog choice that remembers an Allow.
const ALWAYS: &str = "always";
/// Most remembered apps and capabilities.
const MAX_GRANTS: usize = 512;

/// What to ask about.
#[derive(Debug, Clone)]
pub struct Ask {
    /// Verified Flatpak app id.
    pub app_id: String,
    /// The capability requested.
    pub capability: Capability,
    /// Validated `wayland:HANDLE` / `x11:XID`, or empty.
    pub parent_window: String,
}

/// The user's answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Answer {
    /// Allow this request and its immediate follow-ups.
    AllowOnce,
    /// Allow this app until Settings revokes it.
    AllowAlways,
    /// Deny (also: dismissed, timed out, no dialog available).
    Deny,
}

/// A remembered decision for one app and capability.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Grant {
    /// Flatpak app id.
    pub app_id: String,
    /// Capability id.
    pub capability: String,
    /// Allowed (true) or denied (false).
    pub granted: bool,
    /// Last use, seconds since the epoch.
    pub last_used_unix: u64,
}

#[derive(Debug, Default)]
struct Remembered {
    grants: Vec<Grant>,
    /// Recent Allow answers: (app, capability) -> (first allowed, last used).
    recent: HashMap<(String, String), (Instant, Instant)>,
}

/// Remembered grants, saved to `file` when there is one.
#[derive(Debug)]
pub struct Grants {
    state: std::sync::Mutex<Remembered>,
    file: Option<PathBuf>,
    follow_up: Duration,
}

impl Default for Grants {
    fn default() -> Self {
        Self::new(None, FOLLOW_UP)
    }
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

impl Grants {
    /// Loads the grants saved in `file`, if any; a missing or malformed file
    /// remembers nothing.
    pub fn new(file: Option<PathBuf>, follow_up: Duration) -> Self {
        let grants = file
            .as_deref()
            .and_then(|path| std::fs::read(path).ok())
            .map(|bytes| parse_grants(&bytes))
            .unwrap_or_default();
        Self {
            state: std::sync::Mutex::new(Remembered {
                grants,
                recent: HashMap::new(),
            }),
            file,
            follow_up,
        }
    }
    fn lock(&self) -> std::sync::MutexGuard<'_, Remembered> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
    /// All remembered grants.
    pub fn list(&self) -> Vec<Grant> {
        self.lock().grants.clone()
    }
    /// The remembered answer, if any; a recent Allow counts as allowed.
    /// An allowed lookup counts as a use.
    pub fn lookup(&self, app_id: &str, capability: Capability) -> Option<bool> {
        let mut state = self.lock();
        let now = Instant::now();
        let follow_up = self.follow_up;
        state.recent.retain(|_, (first, last)| {
            now.duration_since(*last) < follow_up && now.duration_since(*first) < FOLLOW_UP_LIMIT
        });
        if let Some(grant) = state
            .grants
            .iter_mut()
            .find(|g| g.app_id == app_id && g.capability == capability.id())
        {
            if grant.granted {
                grant.last_used_unix = now_unix();
            }
            return Some(grant.granted);
        }
        let key = (app_id.to_owned(), capability.id().to_owned());
        state.recent.get_mut(&key).map(|(_, last)| {
            *last = now;
            true
        })
    }
    /// Records an Allow: remembered for good when `always`, otherwise for
    /// the app's immediate follow-up requests.
    pub fn allow(&self, app_id: &str, capability: Capability, always: bool) {
        let mut state = self.lock();
        let now = Instant::now();
        if self.follow_up > Duration::ZERO {
            state
                .recent
                .insert((app_id.to_owned(), capability.id().to_owned()), (now, now));
        }
        if !always {
            return;
        }
        state
            .grants
            .retain(|g| !(g.app_id == app_id && g.capability == capability.id()));
        if state.grants.len() >= MAX_GRANTS {
            crate::log("too many remembered AI grants; not remembering another");
            return;
        }
        state.grants.push(Grant {
            app_id: app_id.to_owned(),
            capability: capability.id().to_owned(),
            granted: true,
            last_used_unix: now_unix(),
        });
        self.save(&state.grants);
    }
    /// Forgets grants of an app (one capability, or all when `None`);
    /// returns how many remembered grants were removed.
    pub fn revoke(&self, app_id: &str, capability: Option<Capability>) -> usize {
        let mut state = self.lock();
        let before = state.grants.len();
        state
            .grants
            .retain(|g| !(g.app_id == app_id && capability.is_none_or(|c| g.capability == c.id())));
        state
            .recent
            .retain(|(app, cap), _| !(app == app_id && capability.is_none_or(|c| cap == c.id())));
        let removed = before - state.grants.len();
        if removed > 0 {
            self.save(&state.grants);
        }
        removed
    }
    fn save(&self, grants: &[Grant]) {
        let Some(path) = &self.file else { return };
        if let Err(error) = write_grants(path, grants) {
            crate::log(&format!("saving AI grants: {error}"));
        }
    }
}

fn parse_grants(bytes: &[u8]) -> Vec<Grant> {
    let Ok(serde_json::Value::Array(rows)) = serde_json::from_slice(bytes) else {
        return Vec::new();
    };
    rows.iter()
        .filter_map(|row| {
            let app_id = row["app_id"].as_str()?;
            let capability = Capability::from_id(row["capability"].as_str()?)?;
            (row["granted"] == true && crate::identity::valid_app_id(app_id)).then(|| Grant {
                app_id: app_id.to_owned(),
                capability: capability.id().to_owned(),
                granted: true,
                last_used_unix: row["last_used_unix"].as_u64().unwrap_or(0),
            })
        })
        .take(MAX_GRANTS)
        .collect()
}

fn write_grants(path: &std::path::Path, grants: &[Grant]) -> std::io::Result<()> {
    use std::io::Write as _;
    use std::os::unix::fs::OpenOptionsExt as _;
    let rows: Vec<serde_json::Value> = grants
        .iter()
        .map(|g| {
            serde_json::json!({"app_id": g.app_id, "capability": g.capability,
                "granted": g.granted, "last_used_unix": g.last_used_unix})
        })
        .collect();
    let dir = path.parent().ok_or(std::io::ErrorKind::InvalidInput)?;
    std::fs::create_dir_all(dir)?;
    let temporary = dir.join(format!(
        ".{}.{}",
        path.file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("grants"),
        std::process::id()
    ));
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(&temporary)?;
    file.write_all(serde_json::Value::Array(rows).to_string().as_bytes())?;
    file.sync_all()?;
    std::fs::rename(&temporary, path)
}

/// A consent prompt implementation.
pub trait Consent: Send + Sync {
    /// Asks the user. Dropping the future withdraws the prompt.
    fn ask(&self, ask: Ask) -> Pin<Box<dyn Future<Output = Answer> + Send + '_>>;
}

fn verb(c: Capability) -> &'static str {
    match c {
        Capability::Ocr => "recognize text in an image",
        Capability::Embeddings => "analyze text for search",
        Capability::Chat => "generate replies using the system AI model",
        Capability::Text => "transform text using Writing Tools",
        Capability::Speech => "read text aloud",
        Capability::Transcription => "transcribe audio",
        Capability::Translation => "translate text",
        Capability::VisionDetect => "find objects in an image",
        Capability::VisionLabels => "describe an image",
        Capability::RemoveBackground => "remove the background of an image",
        Capability::Segment => "select objects in an image",
    }
}

/// The installed app's name from its exported desktop file, or `None`.
///
/// Only the system and user Flatpak exports are read, by the verified id.
pub fn app_name(app_id: &str) -> Option<String> {
    let data_home = std::env::var_os("XDG_DATA_HOME")
        .map(std::path::PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| {
            std::env::var_os("HOME").map(|h| std::path::PathBuf::from(h).join(".local/share"))
        });
    let file = format!("{app_id}.desktop");
    data_home
        .map(|d| d.join("flatpak/exports/share/applications"))
        .into_iter()
        .chain([std::path::PathBuf::from(
            "/var/lib/flatpak/exports/share/applications",
        )])
        .find_map(|dir| {
            use std::io::Read as _;
            let mut text = String::new();
            std::fs::File::open(dir.join(&file))
                .ok()?
                .take(64 * 1024)
                .read_to_string(&mut text)
                .ok()?;
            desktop_name(&text)
        })
}

/// `Name=` of the `[Desktop Entry]` group, if it is a short plain label.
fn desktop_name(text: &str) -> Option<String> {
    let mut entry = false;
    for line in text.lines() {
        let line = line.trim();
        if line.starts_with('[') {
            entry = line == "[Desktop Entry]";
        } else if entry && let Some(name) = line.strip_prefix("Name=") {
            let name = name.trim();
            let plain = !name.is_empty()
                && name.chars().count() <= 60
                && !name.chars().any(|c| c.is_control() || c == '\\');
            return plain.then(|| name.to_owned());
        }
    }
    None
}

/// The fixed dialog wording: (title, subtitle, body).
pub fn wording(ask: &Ask) -> (String, String, String) {
    wording_named(ask, app_name(&ask.app_id).as_deref())
}

fn wording_named(ask: &Ask, name: Option<&str>) -> (String, String, String) {
    let (who, whom) = match name {
        Some(name) => (name.to_owned(), format!("{name} ({})", ask.app_id)),
        None => (ask.app_id.clone(), ask.app_id.clone()),
    };
    (
        format!("Allow {who} to use on-device AI?"),
        format!("{whom} wants to {}.", verb(ask.capability)),
        "The data stays on this device and is not stored. You can change this in Settings \u{203a} AI."
            .to_owned(),
    )
}

/// Prompts through the Shell's Access dialog.
pub struct PortalConsent {
    conn: zbus::Connection,
    gate: tokio::sync::Semaphore,
    next: AtomicU64,
}

impl PortalConsent {
    /// Uses the broker's session bus connection.
    pub fn new(conn: zbus::Connection) -> Self {
        Self {
            conn,
            gate: tokio::sync::Semaphore::new(1),
            next: AtomicU64::new(1),
        }
    }

    fn handle(&self) -> Option<ObjectPath<'static>> {
        let me = self
            .conn
            .unique_name()?
            .as_str()
            .trim_start_matches(':')
            .replace('.', "_");
        let n = self.next.fetch_add(1, Ordering::Relaxed);
        ObjectPath::try_from(format!("{PATH}/request/{me}/enzimos_ai_{n}")).ok()
    }

    async fn prompt(&self, ask: Ask) -> Answer {
        let Ok(_permit) = self.gate.acquire().await else {
            return Answer::Deny;
        };
        let Some(handle) = self.handle() else {
            return Answer::Deny;
        };
        let (title, subtitle, body) = wording(&ask);
        let mut options: HashMap<&str, Value<'_>> = HashMap::new();
        options.insert("grant_label", Value::from("Allow"));
        options.insert("deny_label", Value::from("Deny"));
        options.insert("modal", Value::from(true));
        let choices = vec![(
            ALWAYS,
            "Always allow for this app",
            Vec::<(&str, &str)>::new(),
            "false",
        )];
        options.insert("choices", Value::from(choices));
        // Closes the dialog if this future is dropped before an answer.
        let mut guard = CloseOnDrop {
            conn: self.conn.clone(),
            handle: Some(handle.clone()),
        };
        let args = (
            &handle,
            ask.app_id.as_str(),
            ask.parent_window.as_str(),
            title.as_str(),
            subtitle.as_str(),
            body.as_str(),
            options,
        );
        let call = self
            .conn
            .call_method(Some(BACKEND), PATH, Some(ACCESS), "AccessDialog", &args);
        let answer = match tokio::time::timeout(PROMPT_TIMEOUT, call).await {
            Ok(Ok(reply)) => match reply
                .body()
                .deserialize::<(u32, HashMap<String, OwnedValue>)>()
            {
                Ok((0, results)) if always_chosen(&results) => Answer::AllowAlways,
                Ok((0, _)) => Answer::AllowOnce,
                _ => Answer::Deny,
            },
            Ok(Err(e)) => {
                crate::log(&format!("consent dialog unavailable: {e}"));
                Answer::Deny
            }
            Err(_) => Answer::Deny,
        };
        if answer != Answer::Deny {
            guard.handle = None;
        }
        answer
    }
}

/// Whether the dialog's results check the always-allow choice.
fn always_chosen(results: &HashMap<String, OwnedValue>) -> bool {
    results
        .get("choices")
        .and_then(|value| value.try_clone().ok())
        .and_then(|value| Vec::<(String, String)>::try_from(value).ok())
        .is_some_and(|choices| {
            choices
                .iter()
                .any(|(id, value)| id == ALWAYS && value == "true")
        })
}

impl Consent for PortalConsent {
    fn ask(&self, ask: Ask) -> Pin<Box<dyn Future<Output = Answer> + Send + '_>> {
        Box::pin(self.prompt(ask))
    }
}

struct CloseOnDrop {
    conn: zbus::Connection,
    handle: Option<ObjectPath<'static>>,
}

impl Drop for CloseOnDrop {
    fn drop(&mut self) {
        let Some(handle) = self.handle.take() else {
            return;
        };
        let conn = self.conn.clone();
        if let Ok(rt) = tokio::runtime::Handle::try_current() {
            rt.spawn(async move {
                let _ = conn
                    .call_method(Some(BACKEND), &handle, Some(REQUEST), "Close", &())
                    .await;
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wording_is_fixed_and_names_the_verified_app() {
        let ask = Ask {
            app_id: "org.example.App".into(),
            capability: Capability::Ocr,
            parent_window: "wayland:abc".into(),
        };
        let (t, s, b) = wording_named(&ask, None);
        assert!(t.contains("org.example.App"), "title");
        assert!(s.contains("recognize text"), "subtitle");
        assert!(!b.contains("wayland"), "no caller text");
        let (t, s, _) = wording_named(&ask, Some("Photos"));
        assert_eq!(t, "Allow Photos to use on-device AI?");
        assert_eq!(
            s,
            "Photos (org.example.App) wants to recognize text in an image."
        );
    }

    #[test]
    fn an_allow_covers_only_quick_follow_ups_for_the_same_capability() {
        let grants = Grants::new(None, Duration::from_millis(200));
        assert_eq!(grants.lookup("org.example.App", Capability::Chat), None);
        grants.allow("org.example.App", Capability::Chat, false);
        assert_eq!(
            grants.lookup("org.example.App", Capability::Chat),
            Some(true)
        );
        assert_eq!(grants.lookup("org.example.App", Capability::Ocr), None);
        assert_eq!(grants.lookup("org.example.Other", Capability::Chat), None);
        assert!(grants.list().is_empty(), "not remembered");
        std::thread::sleep(Duration::from_millis(250));
        assert_eq!(grants.lookup("org.example.App", Capability::Chat), None);

        grants.allow("org.example.App", Capability::Chat, false);
        assert_eq!(grants.revoke("org.example.App", None), 0);
        assert_eq!(
            grants.lookup("org.example.App", Capability::Chat),
            None,
            "revoked"
        );
    }

    #[test]
    fn always_allow_is_saved_privately_and_revocable() {
        let dir = tempfile::tempdir().expect("dir");
        let file = dir.path().join("state/grants.json");
        let grants = Grants::new(Some(file.clone()), Duration::ZERO);
        grants.allow("org.example.App", Capability::Chat, true);
        assert_eq!(
            grants.lookup("org.example.App", Capability::Chat),
            Some(true)
        );
        {
            use std::os::unix::fs::PermissionsExt as _;
            let mode = std::fs::metadata(&file)
                .expect("saved")
                .permissions()
                .mode();
            assert_eq!(mode & 0o777, 0o600);
        }
        let reloaded = Grants::new(Some(file.clone()), Duration::ZERO);
        assert_eq!(
            reloaded.lookup("org.example.App", Capability::Chat),
            Some(true)
        );
        assert_eq!(reloaded.lookup("org.example.App", Capability::Ocr), None);
        assert_eq!(
            reloaded.revoke("org.example.App", Some(Capability::Chat)),
            1
        );
        let reloaded = Grants::new(Some(file), Duration::ZERO);
        assert!(reloaded.list().is_empty());
    }

    #[test]
    fn saved_grants_keep_only_valid_allowed_rows() {
        let rows = br#"[{"app_id":"org.example.App","capability":"chat","granted":true},
            {"app_id":"bad id","capability":"chat","granted":true},
            {"app_id":"org.example.App","capability":"unknown","granted":true},
            {"app_id":"org.example.Other","capability":"ocr","granted":false}]"#;
        let grants = parse_grants(rows);
        assert_eq!(grants.len(), 1);
        assert_eq!(grants[0].capability, "chat");
        assert!(parse_grants(b"not json").is_empty());
    }

    #[test]
    fn the_always_choice_is_read_from_the_dialog_results() {
        let mut results = HashMap::new();
        assert!(!always_chosen(&results));
        let choices = vec![("always".to_owned(), "true".to_owned())];
        results.insert(
            "choices".to_owned(),
            OwnedValue::try_from(Value::from(choices)).expect("value"),
        );
        assert!(always_chosen(&results));
    }

    #[test]
    fn desktop_name_reads_only_the_main_group() {
        let text = "[Desktop Action new]\nName=New\n[Desktop Entry]\nName[de]=Fotos\nName=Photos\n";
        assert_eq!(desktop_name(text).as_deref(), Some("Photos"));
        assert_eq!(desktop_name("[Desktop Entry]\nName=\n"), None);
        assert_eq!(
            desktop_name(&format!("[Desktop Entry]\nName={}\n", "x".repeat(61))),
            None
        );
        assert_eq!(desktop_name("[Other]\nName=Photos\n"), None);
    }
}
