// SPDX-License-Identifier: MIT
//! enzimos-ai-broker: the app-facing front of the enzimOS local AI services.
//!
//! It owns `dev.enzim.AI1` on the session bus and serves the same object
//! over trusted peer-to-peer channels for the Shell, Settings and
//! Dictation. It identifies callers, validates options and descriptors,
//! applies quotas and consent, and forwards normalized jobs to
//! enzimos-inference over the private `enzimos-ai-ipc` socket. It never
//! decodes media and never picks models.

pub mod consent;
pub mod core;
pub mod error;
pub mod identity;
pub mod inference;
pub mod intake;
pub mod options;
pub mod quota;
pub mod trusted;
pub mod values;

use identity::Role;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

/// Well-known bus name.
pub const BUS_NAME: &str = "dev.enzim.AI1";
/// Main object path.
pub const OBJECT_PATH: &str = "/dev/enzim/AI1";

/// Writes one line to stderr (the journal).
pub fn log(line: &str) {
    eprintln!("enzimos-ai-broker: {line}");
}

/// Which executables may hold a trusted role.
#[derive(Debug, Clone, Default)]
pub struct RoleTable {
    /// Executables connecting to `trusted.sock`, by role.
    pub roles: Vec<(Role, PathBuf)>,
    /// Launchers connecting to `issuer.sock` and the roles they may issue.
    pub launchers: Vec<(PathBuf, Vec<Role>)>,
}

impl RoleTable {
    /// The installed executables.
    pub fn installed() -> Self {
        let shell = ["/usr/lib/enzimos-desktop/bin/enzimos-shell", "/usr/bin/enzimos-shell"];
        Self {
            roles: vec![
                (Role::Shell, shell[0].into()),
                (Role::Shell, shell[1].into()),
                (Role::Settings, "/usr/lib/enzimos-desktop/bin/enzimos-settings".into()),
                (Role::Settings, "/usr/bin/enzimos-settings".into()),
                (Role::Dictation, "/usr/bin/enzimos-dictation".into()),
            ],
            launchers: shell
                .into_iter()
                .map(|path| (path.into(), vec![Role::Settings, Role::Dictation]))
                .collect(),
        }
    }

    /// Parses `{"roles": {"shell": ["/path"], …}, "launchers": {"/path": ["settings"]}}`.
    ///
    /// # Errors
    /// Malformed JSON, unknown roles or relative paths.
    pub fn from_json(text: &str) -> Result<Self, String> {
        let v: serde_json::Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
        let mut table = Self::default();
        let abs = |p: &str| -> Result<PathBuf, String> {
            Path::new(p)
                .is_absolute()
                .then(|| PathBuf::from(p))
                .ok_or_else(|| format!("{p} is not absolute"))
        };
        let roles = |v: &serde_json::Value| -> Result<Vec<String>, String> {
            v.as_array()
                .ok_or("expected a list")?
                .iter()
                .map(|s| {
                    s.as_str()
                        .map(str::to_owned)
                        .ok_or_else(|| "expected strings".to_owned())
                })
                .collect()
        };
        if let Some(map) = v.get("roles").and_then(serde_json::Value::as_object) {
            for (name, paths) in map {
                let role = Role::from_name(name).ok_or_else(|| format!("unknown role {name}"))?;
                for p in roles(paths)? {
                    table.roles.push((role, abs(&p)?));
                }
            }
        }
        if let Some(map) = v.get("launchers").and_then(serde_json::Value::as_object) {
            for (path, names) in map {
                let list = roles(names)?
                    .iter()
                    .map(|n| Role::from_name(n).ok_or_else(|| format!("unknown role {n}")))
                    .collect::<Result<Vec<_>, _>>()?;
                table.launchers.push((abs(path)?, list));
            }
        }
        Ok(table)
    }
}

/// Broker configuration.
#[derive(Debug, Clone)]
pub struct Config {
    /// `$XDG_RUNTIME_DIR/enzimos-inference/ai.sock`.
    pub inference_socket: PathBuf,
    /// `$XDG_RUNTIME_DIR/enzimos-ai`, holding `issuer.sock` and `trusted.sock`.
    pub channel_dir: PathBuf,
    /// `$XDG_CONFIG_HOME/enzimos/local-ai-disabled`: Local AI turned off.
    pub disabled_flag: PathBuf,
    /// `/proc`, or a fixture tree in tests.
    pub proc_root: PathBuf,
    /// Trusted executables.
    pub roles: RoleTable,
    /// How long finished request objects stay (60 s).
    pub linger: Duration,
    /// Where apps that are always allowed are remembered, or `None` to keep
    /// them only in memory.
    pub grants_file: Option<PathBuf>,
    /// How long an Allow covers an app's follow-up requests.
    pub consent_follow_up: Duration,
}

impl Config {
    /// The installed configuration for a runtime and config directory.
    pub fn installed(runtime_dir: &Path, config_dir: &Path) -> Self {
        Self {
            inference_socket: runtime_dir.join("enzimos-inference/ai.sock"),
            channel_dir: runtime_dir.join("enzimos-ai"),
            disabled_flag: config_dir.join("enzimos/local-ai-disabled"),
            proc_root: "/proc".into(),
            roles: RoleTable::installed(),
            linger: Duration::from_secs(60),
            grants_file: Some(config_dir.join("enzimos/ai-app-grants.json")),
            consent_follow_up: consent::FOLLOW_UP,
        }
    }

    /// From `XDG_RUNTIME_DIR` and `XDG_CONFIG_HOME` (or `~/.config`).
    ///
    /// # Errors
    /// `XDG_RUNTIME_DIR` is unset or relative.
    pub fn from_env() -> Result<Self, String> {
        let runtime = std::env::var_os("XDG_RUNTIME_DIR")
            .map(PathBuf::from)
            .filter(|p| p.is_absolute())
            .ok_or("XDG_RUNTIME_DIR is not set")?;
        let config = std::env::var_os("XDG_CONFIG_HOME")
            .map(PathBuf::from)
            .filter(|p| p.is_absolute())
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))
            .ok_or("no config directory")?;
        Ok(Self::installed(&runtime, &config))
    }
}

/// A running broker.
pub struct Broker {
    /// Shared state.
    pub core: Arc<core::Core>,
    /// The session bus connection.
    pub bus: zbus::Connection,
}

/// Starts the broker on `bus`: serves the object, requests the name when
/// `own_name`, listens on the trusted sockets, and tracks callers leaving.
///
/// # Errors
/// Bus or socket setup failure.
pub async fn start(
    config: Config,
    bus: zbus::Connection,
    own_name: bool,
) -> Result<Broker, String> {
    let consent: Arc<dyn consent::Consent> = Arc::new(consent::PortalConsent::new(bus.clone()));
    start_with_consent(config, bus, own_name, consent).await
}

/// [`start`] with a given consent implementation.
///
/// # Errors
/// Bus or socket setup failure.
pub async fn start_with_consent(
    config: Config,
    bus: zbus::Connection,
    own_name: bool,
    consent: Arc<dyn consent::Consent>,
) -> Result<Broker, String> {
    start_inner(config, bus, own_name, consent, listenfd::ListenFd::empty()).await
}

/// Starts the session service with the trusted listeners supplied by the user manager.
///
/// # Errors
/// The bus or channel listeners could not be initialized.
pub async fn start_activated(
    config: Config,
    bus: zbus::Connection,
    listeners: listenfd::ListenFd,
) -> Result<Broker, String> {
    let consent = Arc::new(consent::PortalConsent::new(bus.clone()));
    start_inner(config, bus, true, consent, listeners).await
}

async fn start_inner(
    config: Config,
    bus: zbus::Connection,
    own_name: bool,
    consent: Arc<dyn consent::Consent>,
    listeners: listenfd::ListenFd,
) -> Result<Broker, String> {
    let core = core::Core::new(config, consent);
    core::serve(&core, &bus, core::Channel::Bus)
        .await
        .map_err(|e| format!("serving the object: {e}"))?;
    core::watch_bus(Arc::clone(&core), bus.clone())
        .await
        .map_err(|e| format!("watching the bus: {e}"))?;
    trusted::listen(Arc::clone(&core), listeners).map_err(|e| format!("trusted sockets: {e}"))?;
    tokio::spawn(Arc::clone(&core.inference).maintain());
    core::forward_changes(Arc::clone(&core), bus.clone());
    if own_name {
        bus.request_name_with_flags(BUS_NAME, zbus::fdo::RequestNameFlags::DoNotQueue.into())
            .await
            .map_err(|e| format!("requesting {BUS_NAME}: {e}"))?;
    }
    Ok(Broker { core, bus })
}

impl Broker {
    /// Waits for a quiet bus with no open channels or session state to preserve.
    pub async fn wait_idle(&self) {
        use futures_lite::StreamExt as _;

        // The bus also sends NameOwnerChanged for unrelated applications.
        let mut messages = zbus::MessageStream::from(&self.bus);
        loop {
            let quiet = tokio::time::sleep(Duration::from_secs(360));
            tokio::pin!(quiet);
            loop {
                tokio::select! {
                    biased;
                    _ = self.core.channel_activity.notified() => break,
                    message = messages.next() => match message {
                        Some(Ok(m)) if m.message_type() != zbus::message::Type::MethodCall => {}
                        Some(Ok(_)) => break,
                        _ => return,
                    },
                    _ = &mut quiet => {
                        if self.core.idle() {
                            return;
                        }
                        break;
                    }
                }
            }
        }
    }
}
