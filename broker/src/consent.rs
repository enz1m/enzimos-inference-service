// SPDX-License-Identifier: MIT
//! Consent prompts for Flatpak callers.
//!
//! v1 offers "Allow once" and "Deny" for every Flatpak request. The prompt
//! is the Shell's Access dialog (`org.freedesktop.impl.portal.Access` on
//! `org.freedesktop.impl.portal.desktop.enzui`), always with the broker's
//! fixed wording, the verified app id and the name from that app's
//! installed desktop file; nothing the caller supplies in the request is
//! shown except the validated `parent_window` handle. One prompt is shown
//! at a time; the answer is bound to the one request that asked.
use enzimos_ai_ipc::Capability;
use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;
use zbus::zvariant::{ObjectPath, OwnedValue, Value};

/// Bus name of the Shell's portal backend.
pub const BACKEND: &str = "org.freedesktop.impl.portal.desktop.enzui";
const PATH: &str = "/org/freedesktop/portal/desktop";
const ACCESS: &str = "org.freedesktop.impl.portal.Access";
const REQUEST: &str = "org.freedesktop.impl.portal.Request";
/// An unanswered prompt counts as a denial after this long.
pub const PROMPT_TIMEOUT: Duration = Duration::from_secs(300);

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
    /// Allow this one request.
    AllowOnce,
    /// Deny (also: dismissed, timed out, no dialog available).
    Deny,
}

/// A remembered decision for one app and capability.
///
/// v1 never stores one ("Allow once" only); the model and the Control
/// methods exist so Settings › Apps can list and revoke grants once they
/// are offered. A revoke always cancels the app's queued and running work.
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

/// Remembered grants, kept in memory.
#[derive(Debug, Default)]
pub struct Grants(std::sync::Mutex<Vec<Grant>>);

impl Grants {
    fn lock(&self) -> std::sync::MutexGuard<'_, Vec<Grant>> {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
    /// All grants.
    pub fn list(&self) -> Vec<Grant> {
        self.lock().clone()
    }
    /// The remembered answer, if any.
    pub fn lookup(&self, app_id: &str, capability: Capability) -> Option<bool> {
        self.lock()
            .iter()
            .find(|g| g.app_id == app_id && g.capability == capability.id())
            .map(|g| g.granted)
    }
    /// Forgets grants of an app (one capability, or all when `None`);
    /// returns how many were removed.
    pub fn revoke(&self, app_id: &str, capability: Option<Capability>) -> usize {
        let mut g = self.lock();
        let before = g.len();
        g.retain(|g| !(g.app_id == app_id && capability.is_none_or(|c| g.capability == c.id())));
        before - g.len()
    }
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
        Capability::Text => "transform text using Writing Tools",
        Capability::Speech => "read text aloud",
        Capability::Transcription => "transcribe audio",
        Capability::Translation => "translate text",
        Capability::VisionDetect => "find objects in an image",
        Capability::VisionLabels => "describe an image",
        Capability::RemoveBackground => "remove the background of an image",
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
        "The data stays on this device and is not stored. You will be asked again next time."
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
        options.insert("grant_label", Value::from("Allow once"));
        options.insert("deny_label", Value::from("Deny"));
        options.insert("modal", Value::from(true));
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
                Ok((0, _)) => Answer::AllowOnce,
                _ => Answer::Deny,
            },
            Ok(Err(e)) => {
                crate::log(&format!("consent dialog unavailable: {e}"));
                Answer::Deny
            }
            Err(_) => Answer::Deny,
        };
        if answer == Answer::AllowOnce {
            guard.handle = None;
        }
        answer
    }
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
