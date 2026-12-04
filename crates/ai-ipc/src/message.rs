// SPDX-License-Identifier: MIT
//! Message types. JSON, `type`-tagged, snake_case.
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Public capability ids (API.md "Capabilities") plus the internal routes
/// that share the memory budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Capability {
    /// `ocr`
    #[serde(rename = "ocr")]
    Ocr,
    /// `embeddings`
    #[serde(rename = "embeddings")]
    Embeddings,
    /// `text` (Writing Tools)
    #[serde(rename = "text")]
    Text,
    /// `chat`, isolated chat completions.
    #[serde(rename = "chat")]
    Chat,
    /// `speech` (TTS)
    #[serde(rename = "speech")]
    Speech,
    /// `transcription` (batch ASR)
    #[serde(rename = "transcription")]
    Transcription,
    /// `translation`
    #[serde(rename = "translation")]
    Translation,
    /// `vision.detect`
    #[serde(rename = "vision.detect")]
    VisionDetect,
    /// `vision.labels`
    #[serde(rename = "vision.labels")]
    VisionLabels,
    /// `image.remove-background`
    #[serde(rename = "image.remove-background")]
    RemoveBackground,
    /// `image.segment`, objects selected by box or point prompts.
    #[serde(rename = "image.segment")]
    Segment,
}

impl Capability {
    /// All public capabilities in API order.
    pub const ALL: [Self; 11] = [
        Self::Ocr,
        Self::Embeddings,
        Self::Text,
        Self::Chat,
        Self::Speech,
        Self::Transcription,
        Self::Translation,
        Self::VisionDetect,
        Self::VisionLabels,
        Self::RemoveBackground,
        Self::Segment,
    ];
    /// The public id string.
    pub fn id(self) -> &'static str {
        match self {
            Self::Ocr => "ocr",
            Self::Embeddings => "embeddings",
            Self::Text => "text",
            Self::Chat => "chat",
            Self::Speech => "speech",
            Self::Transcription => "transcription",
            Self::Translation => "translation",
            Self::VisionDetect => "vision.detect",
            Self::VisionLabels => "vision.labels",
            Self::RemoveBackground => "image.remove-background",
            Self::Segment => "image.segment",
        }
    }
    /// Parses a public id.
    pub fn from_id(id: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|c| c.id() == id)
    }
    /// Whether the input is an image descriptor.
    pub fn takes_image(self) -> bool {
        matches!(
            self,
            Self::Ocr
                | Self::VisionDetect
                | Self::VisionLabels
                | Self::RemoveBackground
                | Self::Segment
        )
    }
}

/// How the broker identified the caller.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CallerKind {
    /// Shell, Settings or Dictation on a trusted channel.
    System,
    /// An unsandboxed process.
    Native,
    /// A Flatpak app with verified metadata.
    Flatpak,
}

/// The attributed caller. Inference uses it for quotas, fairness, activity
/// and to keep per-caller state (caches) apart; it never trusts it for
/// authorization, which the broker already did.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Caller {
    /// Trust tier.
    pub kind: CallerKind,
    /// Flatpak app id, trusted role (`shell`, `settings`, `dictation`) or
    /// the executable name of a native app.
    pub id: String,
}

impl Caller {
    /// A trusted role.
    pub fn system(role: &str) -> Self {
        Self {
            kind: CallerKind::System,
            id: role.into(),
        }
    }
}

/// Scheduling class.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Priority {
    /// Streaming speech, incremental TTS. System callers only.
    Realtime,
    /// A user waits on it.
    Interactive,
    /// Unattended work.
    Background,
}

/// Request phases reported in `Progress`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    /// Waiting for admission.
    Queued,
    /// Waiting on a consent prompt (broker only).
    Consent,
    /// Loading a model.
    Loading,
    /// Running.
    Running,
}

/// `org.enzimos.AI1.Error.*` names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ErrorName {
    /// No model installed.
    NotInstalled,
    /// Turned off.
    Disabled,
    /// Refused by consent or identity.
    Denied,
    /// Unknown option, value, format or language.
    Unsupported,
    /// Bad descriptor or content.
    InvalidInput,
    /// Over a limit.
    TooLarge,
    /// Quota, queue or memory headroom; see `retry_after_ms`.
    Busy,
    /// Cancelled.
    Cancelled,
    /// Worker or service failure; see `reason`.
    Internal,
}

impl ErrorName {
    /// The suffix after `org.enzimos.AI1.Error.`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::NotInstalled => "NotInstalled",
            Self::Disabled => "Disabled",
            Self::Denied => "Denied",
            Self::Unsupported => "Unsupported",
            Self::InvalidInput => "InvalidInput",
            Self::TooLarge => "TooLarge",
            Self::Busy => "Busy",
            Self::Cancelled => "Cancelled",
            Self::Internal => "Internal",
        }
    }
}

/// A failure body shared by [`Message::Failed`] and [`Message::ControlReply`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Failure {
    /// Error name.
    pub error: ErrorName,
    /// Short non-localized diagnostic; never contains user content.
    pub message: String,
    /// For `Busy`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retry_after_ms: Option<u32>,
    /// For `Internal`: `worker-crashed`, `worker-out-of-memory`, `timeout`,
    /// `model-changed`, `internal`. For `NotInstalled`, the catalog offer
    /// fields go in [`Failure::extra`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Additional typed results (`installable`, `download_bytes`).
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub extra: Map<String, Value>,
}

impl Failure {
    /// A failure with just a name and message.
    pub fn new(error: ErrorName, message: impl Into<String>) -> Self {
        Self {
            error,
            message: message.into(),
            retry_after_ms: None,
            reason: None,
            extra: Map::new(),
        }
    }
    /// `Busy` with a retry hint.
    pub fn busy(message: impl Into<String>, retry_after_ms: u32) -> Self {
        Self {
            retry_after_ms: Some(retry_after_ms),
            ..Self::new(ErrorName::Busy, message)
        }
    }
    /// `Internal` with a reason.
    pub fn internal(reason: &str) -> Self {
        Self {
            reason: Some(reason.into()),
            ..Self::new(ErrorName::Internal, reason)
        }
    }
}

/// What the attached input descriptor (frame fd 0) holds. The broker has
/// already checked the descriptor type and sealed it, and checked
/// `bytes` against the capability's encoded-size limit. Nobody but the
/// confined worker decodes it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Input {
    /// `encoded`, `rgba8`, `bgra8` for images; `wav`, `s16le` for audio.
    pub format: String,
    /// Size of the sealed memfd.
    pub bytes: u64,
    /// Raw formats only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    /// Raw formats only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
    /// Raw image stride, or raw audio sample rate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stride: Option<u32>,
    /// Raw audio channels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub channels: Option<u32>,
}

/// A normalized job from the broker.
///
/// `options` holds only the documented capability-specific keys with their
/// documented types (the broker rejected everything else with
/// `Unsupported`); the common options are lifted into fields.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Job {
    /// Broker-chosen id, unique per connection.
    pub id: u64,
    /// What to run.
    pub capability: Capability,
    /// Who asked.
    pub caller: Caller,
    /// Scheduling class.
    pub priority: Priority,
    /// Capability-specific options (see the introspection XML).
    pub options: Map<String, Value>,
    /// Text inputs (embeddings, speech, translation).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub texts: Vec<String>,
    /// Translation target.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<String>,
    /// Descriptor input; the descriptor is fd 0 of the frame.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input: Option<Input>,
    /// Bound on the whole job, already clamped to the capability maximum.
    pub timeout_ms: u32,
    /// Advisory keep-warm after the job, clamped to 300.
    #[serde(default)]
    pub keep_warm_seconds: u32,
}

/// Peer roles in [`Message::Hello`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    /// enzimos-ai-broker
    Broker,
    /// enzimos-inference
    Inference,
    /// A confined worker host.
    Worker,
}

/// A model file passed to a worker. The descriptor is opened read-only by
/// inference after the registry identity check; the worker reads it through
/// `/proc/self/fd/N` or mmap and never opens model paths itself.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelFile {
    /// Role inside the model profile, for example `det`, `rec`, `dict`,
    /// `model`, `tokenizer`, `labels`.
    pub role: String,
    /// Index of the descriptor in the frame.
    pub fd: u32,
    /// Expected SHA-256; the worker verifies it before use.
    pub sha256: String,
}

/// Every message on every hop.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Message {
    /// First frame in each direction.
    Hello {
        /// Sender's role.
        role: Role,
        /// [`crate::PROTOCOL_VERSION`].
        version: u32,
    },

    // ── broker → inference ──
    /// Run a job. Input descriptor, if any, is fd 0.
    Submit(Job),
    /// Cancel a job. Idempotent; unknown ids are ignored.
    Cancel {
        /// Job id.
        id: u64,
    },
    /// Advisory keep-warm hint (`Capabilities.KeepWarm`). `seconds = 0` clears it.
    KeepWarm {
        /// Who asked.
        caller: Caller,
        /// Capability id.
        capability: String,
        /// Clamped to 300 by the receiver too.
        seconds: u32,
    },
    /// A control or discovery call. `method` is a Control method name
    /// (`ListServices`, `GetMemoryPolicy`, …) or `GetCapabilities`;
    /// `args` is a JSON object with the D-Bus argument names as keys.
    /// Descriptors (AddLocalModel) are attached as fd 0.
    Control {
        /// Correlation id.
        id: u64,
        /// Method name.
        method: String,
        /// Named arguments.
        args: Map<String, Value>,
    },

    // ── inference → broker, and worker → inference ──
    /// Progress of a job.
    Progress {
        /// Job id.
        id: u64,
        /// Phase.
        phase: Phase,
        /// 0..1 or -1.
        fraction: f64,
    },
    /// A coalesced snapshot of a text transform.
    PartialText {
        /// Job id.
        id: u64,
        /// Generated text so far.
        text: String,
    },
    /// A job's successful result. `result` follows the XML result keys;
    /// a key whose D-Bus type is `h` holds the index of a frame descriptor.
    Done {
        /// Job id.
        id: u64,
        /// Result dictionary.
        result: Map<String, Value>,
    },
    /// A job's failure.
    Failed {
        /// Job id.
        id: u64,
        /// The failure.
        failure: Failure,
    },
    /// Reply to [`Message::Control`]: exactly one of `ok` / `failure`.
    ControlReply {
        /// Correlation id.
        id: u64,
        /// Success value.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        ok: Option<Value>,
        /// Failure.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        failure: Option<Failure>,
    },
    /// Settings should re-read: `services`, `models`, `memory`, `grants`,
    /// `capabilities`.
    Changed {
        /// What changed.
        what: Vec<String>,
    },

    // ── inference → worker ──
    /// Load a model. Model files are attached in `files` order.
    Load {
        /// Model id.
        model: String,
        /// Profile the worker must implement (for example `ocr-ppocr-v5`).
        profile: String,
        /// Files.
        files: Vec<ModelFile>,
        /// Threads the worker may use.
        threads: u32,
    },
    /// The model loaded.
    Loaded {
        /// Resident memory after load.
        rss_kib: u64,
    },
    /// Run one job on the loaded model; same shape and fd convention as
    /// [`Message::Submit`]. The worker replies with Progress/Done/Failed.
    Run(Job),
    /// Exit cleanly.
    Shutdown,
}
