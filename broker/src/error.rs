// SPDX-License-Identifier: MIT
//! `org.enzimos.AI1.Error.*` on the bus, and failure dictionaries in
//! `Response`.
use enzimos_ai_ipc::{ErrorName, Failure};
use std::collections::HashMap;
use zbus::zvariant::{OwnedValue, Value};

/// Errors returned by methods before a request exists.
#[derive(Debug, zbus::DBusError)]
#[zbus(prefix = "org.enzimos.AI1.Error")]
pub enum AiError {
    /// Transport failure inside zbus.
    #[zbus(error)]
    ZBus(zbus::Error),
    /// No model installed.
    NotInstalled(String),
    /// Turned off.
    Disabled(String),
    /// Refused.
    Denied(String),
    /// Unknown option, value, format or language.
    Unsupported(String),
    /// Bad descriptor or content.
    InvalidInput(String),
    /// Over a limit.
    TooLarge(String),
    /// Quota; the message is `retry_after_ms=N`.
    Busy(String),
    /// Cancelled.
    Cancelled(String),
    /// Internal failure.
    Internal(String),
}

impl From<Failure> for AiError {
    fn from(f: Failure) -> Self {
        let m = f.message;
        match f.error {
            ErrorName::NotInstalled => Self::NotInstalled(m),
            ErrorName::Disabled => Self::Disabled(m),
            ErrorName::Denied => Self::Denied(m),
            ErrorName::Unsupported => Self::Unsupported(m),
            ErrorName::InvalidInput => Self::InvalidInput(m),
            ErrorName::TooLarge => Self::TooLarge(m),
            ErrorName::Busy => Self::Busy(format!(
                "retry_after_ms={}",
                f.retry_after_ms.unwrap_or(1000)
            )),
            ErrorName::Cancelled => Self::Cancelled(m),
            ErrorName::Internal => Self::Internal(f.reason.unwrap_or(m)),
        }
    }
}

/// Shorthand constructors for [`Failure`].
pub(crate) fn fail(error: ErrorName, message: &str) -> Failure {
    Failure::new(error, message)
}

/// `Denied` with a diagnostic.
pub(crate) fn denied(message: &str) -> Failure {
    fail(ErrorName::Denied, message)
}

/// `InvalidInput` with a diagnostic.
pub(crate) fn invalid(message: &str) -> Failure {
    fail(ErrorName::InvalidInput, message)
}

/// `Unsupported` with a diagnostic.
pub(crate) fn unsupported(message: &str) -> Failure {
    fail(ErrorName::Unsupported, message)
}

/// `TooLarge` with a diagnostic.
pub(crate) fn too_large(message: &str) -> Failure {
    fail(ErrorName::TooLarge, message)
}

/// The `results` of a failed `Response`: `error`, `message` and the typed
/// extras (`retry_after_ms`, `reason`, `installable`, `download_bytes`).
pub fn failure_results(f: &Failure) -> HashMap<String, OwnedValue> {
    let mut out = HashMap::new();
    let mut put = |k: &str, v: Value<'_>| {
        if let Ok(v) = OwnedValue::try_from(v) {
            out.insert(k.to_owned(), v);
        }
    };
    put("error", Value::from(f.error.as_str()));
    put("message", Value::from(f.message.as_str()));
    if f.error == ErrorName::Busy {
        put(
            "retry_after_ms",
            Value::from(f.retry_after_ms.unwrap_or(1000)),
        );
    }
    if f.error == ErrorName::Internal {
        put(
            "reason",
            Value::from(f.reason.clone().unwrap_or_else(|| "internal".into())),
        );
    }
    if let Some(b) = f
        .extra
        .get("installable")
        .and_then(serde_json::Value::as_bool)
    {
        put("installable", Value::from(b));
    }
    if let Some(n) = f
        .extra
        .get("download_bytes")
        .and_then(serde_json::Value::as_u64)
    {
        put("download_bytes", Value::from(n));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn busy_carries_retry_in_message_and_results() {
        let f = Failure::busy("queue full", 1500);
        let r = failure_results(&f);
        assert_eq!(
            u32::try_from(r["retry_after_ms"].clone()).expect("u32"),
            1500,
            "retry in results"
        );
        match AiError::from(f) {
            AiError::Busy(m) => assert_eq!(m, "retry_after_ms=1500", "message"),
            other => panic!("{other:?}"),
        }
    }
}
