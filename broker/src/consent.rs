// SPDX-License-Identifier: MIT
//! Consent prompts for Flatpak callers.
//!
//! v1 offers "Allow once" and "Deny" for every Flatpak request. The prompt
//! is the Shell's Access dialog (`org.freedesktop.impl.portal.Access` on
//! `org.freedesktop.impl.portal.desktop.enzui`), always with the broker's
//! fixed wording and the verified app id; nothing the caller supplies is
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

/// The fixed dialog wording: (title, subtitle, body).
pub fn wording(ask: &Ask) -> (String, String, String) {
    (
        format!("Allow {} to use on-device AI?", ask.app_id),
        format!("{} wants to {}.", ask.app_id, verb(ask.capability)),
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
        let (t, s, b) = wording(&Ask {
            app_id: "org.example.App".into(),
            capability: Capability::Ocr,
            parent_window: "wayland:abc".into(),
        });
        assert!(t.contains("org.example.App"), "title");
        assert!(s.contains("recognize text"), "subtitle");
        assert!(!b.contains("wayland"), "no caller text");
    }
}
