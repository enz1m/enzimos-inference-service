// SPDX-License-Identifier: MIT
//! Per-service choices from Settings: selected model, runtime, enabled.
//! Stored in `<state>/ai-services.json` (0600, atomic).
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::PathBuf,
};

/// The stored choices.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Choices {
    /// Always 1.
    pub schema: u32,
    /// Service id → model id.
    #[serde(default)]
    pub selected: BTreeMap<String, String>,
    /// Service id → runtime id (absent: `auto`).
    #[serde(default)]
    pub runtime: BTreeMap<String, String>,
    /// Disabled service ids.
    #[serde(default)]
    pub disabled: BTreeSet<String>,
}

/// The file and its value.
#[derive(Debug)]
pub struct Store {
    path: Option<PathBuf>,
    /// Current value.
    pub choices: Choices,
}

impl Store {
    /// Loads the file, or starts empty.
    pub fn open(path: Option<PathBuf>) -> Self {
        let choices = path
            .as_deref()
            .and_then(|p| super::memory_policy::read_private(p).ok().flatten())
            .and_then(|b| serde_json::from_slice::<Choices>(&b).ok())
            .filter(|c| c.schema == 1)
            .unwrap_or_else(|| Choices {
                schema: 1,
                ..Choices::default()
            });
        Self { path, choices }
    }

    /// Writes `next` and adopts it.
    ///
    /// # Errors
    /// The file could not be written; nothing changes.
    pub fn replace(&mut self, next: Choices) -> std::io::Result<()> {
        if let Some(path) = &self.path {
            let body = serde_json::to_vec_pretty(&next).map_err(std::io::Error::other)?;
            super::memory_policy::write_private_atomic(path, &body)?;
        }
        self.choices = next;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("ai-services.json");
        let mut store = Store::open(Some(path.clone()));
        let mut next = store.choices.clone();
        next.selected.insert("ocr".into(), "m".into());
        next.disabled.insert("speech".into());
        store.replace(next).unwrap();
        let again = Store::open(Some(path));
        assert_eq!(again.choices.selected["ocr"], "m");
        assert!(again.choices.disabled.contains("speech"));
    }
}
