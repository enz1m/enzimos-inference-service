// SPDX-License-Identifier: MIT
//! Typed conversion between the JSON dictionaries of the private protocol
//! and the `a{sv}` dictionaries of the public API.
//!
//! JSON does not carry D-Bus types, so every documented key has a type in a
//! schema below, taken from the introspection XML. Keys that a schema does
//! not list get a type inferred from the JSON value (strings, booleans,
//! numbers, arrays and objects), so newer services can add result keys.
//! Only listed `h` keys ever become descriptors.
use std::collections::HashMap;
use std::os::fd::OwnedFd;
use zbus::zvariant::{Fd, OwnedValue, Value};

/// A D-Bus type in a schema.
#[derive(Debug, Clone, Copy)]
pub enum Ty {
    /// `s`
    S,
    /// `u`
    U,
    /// `i`
    I,
    /// `t`
    T,
    /// `d`
    D,
    /// `b`
    B,
    /// `h`: the JSON value is an index into the frame's descriptors.
    H,
    /// `(iiii)` from `[x, y, w, h]`.
    Rect,
    /// `as`
    As,
    /// `ab`
    Ab,
    /// `aad`
    Aad,
    /// `a{sv}` with known fields.
    Dict(&'static [(&'static str, Ty)]),
    /// `aa{sv}` with known fields.
    Dicts(&'static [(&'static str, Ty)]),
}

/// A schema for one dictionary.
pub type Fields = [(&'static str, Ty)];

/// Descriptors of one frame, each usable once.
#[derive(Debug, Default)]
pub struct FdPool(Vec<Option<OwnedFd>>);

impl FdPool {
    /// Wraps a frame's descriptors.
    pub fn new(fds: Vec<OwnedFd>) -> Self {
        Self(fds.into_iter().map(Some).collect())
    }
    fn take(&mut self, index: u64) -> Option<OwnedFd> {
        self.0.get_mut(usize::try_from(index).ok()?)?.take()
    }
}

fn owned(v: Value<'_>) -> Option<OwnedValue> {
    OwnedValue::try_from(v).ok()
}

/// Converts one JSON value to the schema type. `None` on a type mismatch.
pub fn to_value(json: &serde_json::Value, ty: Ty, fds: &mut FdPool) -> Option<OwnedValue> {
    use serde_json::Value as J;
    match (ty, json) {
        (Ty::S, J::String(s)) => owned(Value::from(s.as_str())),
        (Ty::U, J::Number(n)) => owned(Value::from(u32::try_from(n.as_u64()?).ok()?)),
        (Ty::I, J::Number(n)) => owned(Value::from(i32::try_from(n.as_i64()?).ok()?)),
        (Ty::T, J::Number(n)) => owned(Value::from(n.as_u64()?)),
        (Ty::D, J::Number(n)) => owned(Value::from(n.as_f64()?)),
        (Ty::B, J::Bool(b)) => owned(Value::from(*b)),
        (Ty::H, J::Number(n)) => owned(Value::Fd(Fd::from(fds.take(n.as_u64()?)?))),
        (Ty::Rect, J::Array(a)) if a.len() == 4 => {
            let mut r = [0i32; 4];
            for (slot, v) in r.iter_mut().zip(a) {
                *slot = i32::try_from(v.as_i64()?).ok()?;
            }
            owned(Value::from((r[0], r[1], r[2], r[3])))
        }
        (Ty::As, J::Array(a)) => {
            let v: Option<Vec<String>> = a.iter().map(|s| s.as_str().map(str::to_owned)).collect();
            owned(Value::from(v?))
        }
        (Ty::Ab, J::Array(a)) => {
            let v: Option<Vec<bool>> = a.iter().map(serde_json::Value::as_bool).collect();
            owned(Value::from(v?))
        }
        (Ty::Aad, J::Array(rows)) => {
            let v: Option<Vec<Vec<f64>>> = rows
                .iter()
                .map(|r| {
                    r.as_array()?
                        .iter()
                        .map(serde_json::Value::as_f64)
                        .collect()
                })
                .collect();
            owned(Value::from(v?))
        }
        (Ty::Dict(fields), J::Object(map)) => owned(Value::from(dict(map, fields, fds))),
        (Ty::Dicts(fields), J::Array(items)) => {
            let v: Option<Vec<HashMap<String, OwnedValue>>> = items
                .iter()
                .map(|i| Some(dict(i.as_object()?, fields, fds)))
                .collect();
            owned(Value::from(v?))
        }
        _ => None,
    }
}

/// Converts a JSON object with a schema. Mismatched keys are dropped.
pub fn dict(
    map: &serde_json::Map<String, serde_json::Value>,
    fields: &Fields,
    fds: &mut FdPool,
) -> HashMap<String, OwnedValue> {
    let mut out = HashMap::new();
    for (key, value) in map {
        let converted = match fields.iter().find(|(k, _)| k == key) {
            Some((_, ty)) => to_value(value, *ty, fds),
            None => infer(value),
        };
        if let Some(v) = converted {
            out.insert(key.clone(), v);
        }
    }
    out
}

/// A list of objects with a schema; non-objects are skipped.
pub fn dicts(items: &serde_json::Value, fields: &Fields) -> Vec<HashMap<String, OwnedValue>> {
    let mut fds = FdPool::default();
    items
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(serde_json::Value::as_object)
                .map(|m| dict(m, fields, &mut fds))
                .collect()
        })
        .unwrap_or_default()
}

/// A type for a key no schema lists. Never a descriptor.
pub fn infer(json: &serde_json::Value) -> Option<OwnedValue> {
    use serde_json::Value as J;
    match json {
        J::String(s) => owned(Value::from(s.as_str())),
        J::Bool(b) => owned(Value::from(*b)),
        J::Number(n) => {
            if let Some(u) = n.as_u64() {
                match u32::try_from(u) {
                    Ok(u) => owned(Value::from(u)),
                    Err(_) => owned(Value::from(u)),
                }
            } else if let Some(i) = n.as_i64() {
                owned(Value::from(i))
            } else {
                owned(Value::from(n.as_f64()?))
            }
        }
        J::Array(a) if a.iter().all(serde_json::Value::is_string) => {
            to_value(json, Ty::As, &mut FdPool::default())
        }
        J::Array(a) if !a.is_empty() && a.iter().all(serde_json::Value::is_number) => {
            let v: Option<Vec<f64>> = a.iter().map(serde_json::Value::as_f64).collect();
            owned(Value::from(v?))
        }
        J::Array(a) if a.iter().all(serde_json::Value::is_object) => {
            to_value(json, Ty::Dicts(&[]), &mut FdPool::default())
        }
        J::Object(_) => to_value(json, Ty::Dict(&[]), &mut FdPool::default()),
        _ => None,
    }
}

/// Converts a D-Bus value to JSON, for Control arguments. Descriptors and
/// unsupported types give `None`.
pub fn to_json(v: &Value<'_>) -> Option<serde_json::Value> {
    use serde_json::Value as J;
    Some(match v {
        Value::Str(s) => J::from(s.as_str()),
        Value::Bool(b) => J::from(*b),
        Value::U8(n) => J::from(*n),
        Value::U16(n) => J::from(*n),
        Value::U32(n) => J::from(*n),
        Value::U64(n) => J::from(*n),
        Value::I16(n) => J::from(*n),
        Value::I32(n) => J::from(*n),
        Value::I64(n) => J::from(*n),
        Value::F64(n) => J::from(*n),
        Value::Value(inner) => to_json(inner)?,
        Value::Array(a) => J::Array(a.iter().map(to_json).collect::<Option<_>>()?),
        Value::Dict(d) => {
            let mut m = serde_json::Map::new();
            for (k, v) in d.iter() {
                let Value::Str(k) = k else { return None };
                m.insert(k.as_str().to_owned(), to_json(v)?);
            }
            J::Object(m)
        }
        _ => return None,
    })
}

/// Converts an `a{sv}` to a JSON object, dropping unconvertible values.
pub fn map_to_json(
    map: &HashMap<String, OwnedValue>,
) -> serde_json::Map<String, serde_json::Value> {
    map.iter()
        .filter_map(|(k, v)| Some((k.clone(), to_json(v)?)))
        .collect()
}

/// Duplicates a result dictionary, including its descriptors.
pub fn clone_results(r: &HashMap<String, OwnedValue>) -> HashMap<String, OwnedValue> {
    r.iter()
        .filter_map(|(k, v)| Some((k.clone(), v.try_clone().ok()?)))
        .collect()
}

// ── Schemas from the introspection XML ──

const BOX_WORD: &Fields = &[("text", Ty::S), ("box", Ty::Rect), ("confidence", Ty::D)];
const OCR_LINE: &Fields = &[
    ("text", Ty::S),
    ("box", Ty::Rect),
    ("confidence", Ty::D),
    ("block", Ty::U),
    ("words", Ty::Dicts(BOX_WORD)),
];
/// `OCR.Recognize` results.
pub const OCR: &Fields = &[
    ("text", Ty::S),
    ("width", Ty::U),
    ("height", Ty::U),
    ("lines", Ty::Dicts(OCR_LINE)),
    ("language", Ty::S),
    ("model", Ty::S),
];
/// `Embeddings.EmbedText` results.
pub const EMBEDDINGS: &Fields = &[
    ("space", Ty::S),
    ("dimensions", Ty::U),
    ("count", Ty::U),
    ("vectors", Ty::Aad),
    ("vectors_fd", Ty::H),
    ("truncated", Ty::Ab),
];
/// `Text.Transform` results.
pub const TEXT: &Fields = &[("text", Ty::S), ("model", Ty::S), ("prompt_version", Ty::U)];
/// `Speech.Synthesize` results.
pub const SPEECH: &Fields = &[
    ("sample_rate", Ty::U),
    ("duration_ms", Ty::U),
    ("voice", Ty::S),
    ("model", Ty::S),
];
const SEGMENT: &Fields = &[("start_ms", Ty::U), ("end_ms", Ty::U), ("text", Ty::S)];
/// `Transcription.Transcribe` results.
pub const TRANSCRIPTION: &Fields = &[
    ("text", Ty::S),
    ("language", Ty::S),
    ("model", Ty::S),
    ("segments", Ty::Dicts(SEGMENT)),
];
/// `Translation.Translate` results.
pub const TRANSLATION: &Fields = &[
    ("translations", Ty::As),
    ("source", Ty::S),
    ("target", Ty::S),
    ("model", Ty::S),
];
const OBJECT: &Fields = &[
    ("label", Ty::S),
    ("label_id", Ty::S),
    ("confidence", Ty::D),
    ("box", Ty::Rect),
];
/// `Vision.Detect` results.
pub const DETECT: &Fields = &[
    ("objects", Ty::Dicts(OBJECT)),
    ("vocabulary", Ty::S),
    ("width", Ty::U),
    ("height", Ty::U),
    ("model", Ty::S),
];
const LABEL: &Fields = &[("label", Ty::S), ("label_id", Ty::S), ("confidence", Ty::D)];
/// `Vision.Labels` results.
pub const LABELS: &Fields = &[
    ("labels", Ty::Dicts(LABEL)),
    ("vocabulary", Ty::S),
    ("model", Ty::S),
];
/// `Image.RemoveBackground` results.
pub const CUTOUT: &Fields = &[
    ("cutout", Ty::H),
    ("mask", Ty::H),
    ("box", Ty::Rect),
    ("width", Ty::U),
    ("height", Ty::U),
    ("model", Ty::S),
];
/// `Image.Segment` results.
pub const SEGMENTATION: &Fields = &[
    ("mask", Ty::H),
    ("box", Ty::Rect),
    ("width", Ty::U),
    ("height", Ty::U),
    ("model", Ty::S),
];
const MODEL_REF: &Fields = &[
    ("id", Ty::S),
    ("title", Ty::S),
    ("license", Ty::S),
    ("bytes", Ty::T),
];
/// One `GetCapabilities` entry.
pub const CAPABILITY: &Fields = &[
    ("state", Ty::S),
    ("version", Ty::U),
    ("languages", Ty::As),
    ("quality", Ty::S),
    ("speed", Ty::S),
    ("model", Ty::Dict(MODEL_REF)),
    ("download_bytes", Ty::T),
    ("limits", Ty::Dict(&[])),
];
/// `Speech.ListVoices` entries.
pub const VOICE: &Fields = &[
    ("id", Ty::S),
    ("title", Ty::S),
    ("language", Ty::S),
    ("installed", Ty::B),
    ("sample_rate", Ty::U),
];
/// `Translation.ListLanguagePairs` entries.
pub const PAIR: &Fields = &[
    ("source", Ty::S),
    ("target", Ty::S),
    ("installed", Ty::B),
    ("model", Ty::S),
];
const RUNTIME: &Fields = &[
    ("id", Ty::S),
    ("available", Ty::B),
    ("qualified", Ty::B),
    ("selected", Ty::B),
];
/// `Control.ListServices` entries.
pub const SERVICE: &Fields = &[
    ("id", Ty::S),
    ("title", Ty::S),
    ("state", Ty::S),
    ("enabled", Ty::B),
    ("model", Ty::S),
    ("runtime", Ty::S),
    ("runtimes", Ty::Dicts(RUNTIME)),
    ("resident", Ty::B),
    ("memory_mib", Ty::U),
    ("languages", Ty::As),
];
/// `Control.ListModels` entries.
pub const MODEL: &Fields = &[
    ("id", Ty::S),
    ("title", Ty::S),
    ("services", Ty::As),
    ("installed", Ty::B),
    ("downloadable", Ty::B),
    ("source", Ty::S),
    ("selected_for", Ty::As),
    ("bytes", Ty::T),
    ("memory_mib", Ty::U),
    ("license", Ty::S),
    ("license_url", Ty::S),
    ("attribution", Ty::S),
    ("runtimes", Ty::As),
    ("languages", Ty::As),
    ("quality", Ty::S),
    ("removable", Ty::B),
];
const GPU: &Fields = &[
    ("name", Ty::S),
    ("vram_total_mib", Ty::U),
    ("vram_free_mib", Ty::U),
    ("unified", Ty::B),
];
/// `Control.GetMemoryPolicy` / `SetMemoryPolicy`.
pub const MEMORY_POLICY: &Fields = &[
    ("revision", Ty::S),
    ("cap_mib", Ty::U),
    ("default_cap_mib", Ty::U),
    ("min_cap_mib", Ty::U),
    ("safe_max_cap_mib", Ty::U),
    ("ram_total_mib", Ty::U),
    ("ram_available_mib", Ty::U),
    ("gpus", Ty::Dicts(GPU)),
    ("gpu_cap_mib", Ty::U),
    ("gpu_safe_max_mib", Ty::U),
    ("used_mib", Ty::U),
    ("idle_unload_seconds", Ty::U),
    ("idle_unload_min", Ty::U),
    ("idle_unload_max", Ty::U),
];
/// `Control.AddLocalModel` reply.
pub const ADDED_MODEL: &Fields = &[
    ("id", Ty::S),
    ("title", Ty::S),
    ("bytes", Ty::T),
    ("sha256", Ty::S),
    ("services", Ty::As),
];
/// Install and benchmark job results.
pub const JOB_RESULT: &Fields = &[
    ("runtime", Ty::S),
    ("model", Ty::S),
    ("ok", Ty::B),
    ("load_ms", Ty::U),
    ("first_result_ms", Ty::U),
    ("total_ms", Ty::U),
    ("peak_memory_mib", Ty::U),
    ("throughput", Ty::D),
    ("unit", Ty::S),
];

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn ocr_result_gets_documented_types_and_fds_only_where_listed() {
        let memfd = rustix::fs::memfd_create("t", rustix::fs::MemfdFlags::CLOEXEC).expect("memfd");
        let mut fds = FdPool::new(vec![memfd]);
        let r = json!({
            "text": "Hello", "width": 10, "height": 20, "model": "m",
            "lines": [{"text": "Hello", "box": [1, 2, 3, 4], "confidence": 0.5, "block": 0,
                       "words": [{"text": "Hello", "box": [1, 2, 3, 4], "confidence": 1}]}],
            "future_key": 0,
            "sneaky_fd": 0
        });
        let d = dict(r.as_object().expect("obj"), OCR, &mut fds);
        assert_eq!(
            d["width"].value_signature().to_string().as_str(),
            "u",
            "width"
        );
        assert_eq!(
            d["lines"].value_signature().to_string().as_str(),
            "aa{sv}",
            "lines"
        );
        assert_eq!(
            d["future_key"].value_signature().to_string().as_str(),
            "u",
            "inferred"
        );
        assert_eq!(
            d["sneaky_fd"].value_signature().to_string().as_str(),
            "u",
            "not an fd"
        );
        let lines: Vec<HashMap<String, OwnedValue>> = d["lines"]
            .try_clone()
            .expect("clone")
            .try_into()
            .expect("lines");
        assert_eq!(
            lines[0]["box"].value_signature().to_string().as_str(),
            "(iiii)",
            "box"
        );
        assert_eq!(
            lines[0]["confidence"]
                .value_signature()
                .to_string()
                .as_str(),
            "d",
            "conf"
        );
    }

    #[test]
    fn fd_keys_take_each_descriptor_once() {
        let a = rustix::fs::memfd_create("a", rustix::fs::MemfdFlags::CLOEXEC).expect("memfd");
        let mut fds = FdPool::new(vec![a]);
        let r = json!({"cutout": 0, "mask": 0, "box": [0, 0, 1, 1]});
        let d = dict(r.as_object().expect("obj"), CUTOUT, &mut fds);
        let n = ["cutout", "mask"]
            .iter()
            .filter(|k| d.contains_key(**k))
            .count();
        assert_eq!(n, 1, "one descriptor, one key");
    }

    #[test]
    fn mismatched_types_are_dropped() {
        let r = json!({"width": -1, "text": 5, "lines": "x"});
        let d = dict(r.as_object().expect("obj"), OCR, &mut FdPool::default());
        assert!(d.is_empty(), "{d:?}");
    }

    #[test]
    fn dbus_to_json_round_trip() {
        let mut m = HashMap::new();
        m.insert("cap_mib".to_owned(), OwnedValue::from(3000u32));
        m.insert(
            "select".to_owned(),
            OwnedValue::try_from(Value::from(true)).expect("v"),
        );
        let j = map_to_json(&m);
        assert_eq!(j["cap_mib"], json!(3000), "u");
        assert_eq!(j["select"], json!(true), "b");
    }
}
