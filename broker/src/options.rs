// SPDX-License-Identifier: MIT
//! Option validation and normalization (API.md "Limits", XML options).
//!
//! Pure functions over the D-Bus dictionary, so they can be fuzzed without
//! a bus. Unknown keys and wrong types fail with `Unsupported`; values out
//! of range with `InvalidInput`; sizes over a limit with `TooLarge`. Nothing
//! here decodes media: image and audio sizes are byte bounds and raw
//! `stride * height` arithmetic only.
use crate::error::{invalid, too_large, unsupported};
use enzimos_ai_ipc::{Capability, Failure, Input};
use serde_json::{Map, Value as J, json};
use std::collections::HashMap;
use zbus::zvariant::{OwnedValue, Value};

const MIB: u64 = 1 << 20;
/// Default confidence threshold for object detection.
const DETECT_THRESHOLD: f64 = 0.5;
/// Encoded image bytes.
pub const MAX_ENCODED_IMAGE: u64 = 32 * MIB;
/// Decoded pixels.
pub const MAX_PIXELS: u64 = 40_000_000;
/// Longest image side.
pub const MAX_SIDE: u32 = 16_384;
/// Raw `stride * height`.
pub const MAX_RAW_IMAGE: u64 = 160 * MIB;
/// Encoded audio bytes.
pub const MAX_AUDIO: u64 = 25 * MIB;
const MAX_TOKEN: usize = 64;
/// Most boxes or points in one segmentation request.
pub const MAX_PROMPTS: usize = 16;
const MAX_KEEP_WARM: u32 = 300;
const AUDIO_RATES: [u32; 7] = [8000, 16000, 22050, 24000, 32000, 44100, 48000];

/// Who asks, for the limits that depend on it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Class {
    /// Native and Flatpak apps.
    App,
    /// The Shell and Dictation (longer audio).
    Shell,
}

/// A validated request.
#[derive(Debug, Clone, PartialEq)]
pub struct Parsed {
    /// `handle_token`.
    pub token: Option<String>,
    /// Clamped to the capability maximum.
    pub timeout_ms: u32,
    /// Clamped to 300.
    pub keep_warm_seconds: u32,
    /// `parent_window`, empty when absent.
    pub parent_window: String,
    /// Capability options with defaults filled in, for the Job.
    pub options: Map<String, J>,
    /// Raw input description (format, width, height, stride / rate, channels).
    pub input: Option<InputSpec>,
}

/// The input descriptor's declared layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InputSpec {
    /// PNG, JPEG or WebP.
    EncodedImage,
    /// `rgba8` / `bgra8`.
    RawImage {
        /// Format name.
        format: &'static str,
        /// Pixels.
        width: u32,
        /// Pixels.
        height: u32,
        /// Bytes per row.
        stride: u32,
    },
    /// A WAV file.
    Wav,
    /// Raw s16le PCM.
    Pcm {
        /// Hz.
        rate: u32,
        /// 1 or 2.
        channels: u32,
    },
}

/// Default and maximum `timeout_ms`.
pub fn timeouts(cap: Capability) -> (u32, u32) {
    match cap {
        Capability::Text | Capability::Chat => (120_000, 120_000),
        Capability::Speech => (120_000, 600_000),
        Capability::Transcription => (120_000, 300_000),
        _ => (30_000, 120_000),
    }
}

/// Longest transcription input.
pub fn max_audio_seconds(class: Class) -> u64 {
    match class {
        Class::App => 120,
        Class::Shell => 600,
    }
}

/// `GetCapabilities()[id]["limits"]`.
pub fn limits(cap: Capability, class: Class) -> Map<String, J> {
    let (default_timeout, max_timeout) = timeouts(cap);
    let mut m = match cap {
        c if c.takes_image() => json!({
            "max_encoded_bytes": MAX_ENCODED_IMAGE,
            "max_pixels": MAX_PIXELS,
            "max_side": MAX_SIDE,
            "max_raw_bytes": MAX_RAW_IMAGE,
        }),
        Capability::Embeddings => json!({
            "max_texts": 256, "max_text_bytes": 8192,
            "max_total_bytes": 524_288, "max_inline_texts": 64,
        }),
        Capability::Text => json!({
            "max_text_bytes": enzimos_ai_ipc::MAX_TRANSFORM_BYTES,
            "max_result_bytes": enzimos_ai_ipc::MAX_TRANSFORM_OUTPUT,
        }),
        Capability::Chat => json!({
            "max_text_bytes": enzimos_ai_ipc::MAX_CHAT_BYTES,
            "max_result_bytes": enzimos_ai_ipc::MAX_CHAT_STREAM_BYTES,
        }),
        Capability::Speech => json!({
            "max_text_bytes": 4096, "sample_rate": 24000, "max_seconds": 600,
        }),
        Capability::Transcription => json!({
            "max_encoded_bytes": MAX_AUDIO, "max_seconds": max_audio_seconds(class),
        }),
        _ => json!({ "max_segments": 128, "max_total_bytes": 65_536 }),
    };
    if let Some(m) = m.as_object_mut() {
        m.insert("timeout_ms".into(), json!(default_timeout));
        m.insert("max_timeout_ms".into(), json!(max_timeout));
        m.entry("max_result_bytes").or_insert(json!(4 * MIB));
        m.insert("max_output_fd_bytes".into(), json!(256 * MIB));
    }
    match m {
        J::Object(m) => m,
        _ => Map::new(),
    }
}

fn keys(cap: Capability) -> &'static [&'static str] {
    match cap {
        Capability::Ocr => &[
            "format",
            "width",
            "height",
            "stride",
            "region",
            "level",
            "languages",
        ],
        Capability::VisionDetect | Capability::VisionLabels => &[
            "format",
            "width",
            "height",
            "stride",
            "region",
            "threshold",
            "max_results",
        ],
        Capability::RemoveBackground => &[
            "format", "width", "height", "stride", "region", "output", "crop",
        ],
        Capability::Segment => &[
            "format",
            "width",
            "height",
            "stride",
            "boxes",
            "points",
            "background",
        ],
        Capability::Embeddings => &["kind", "output"],
        Capability::Text | Capability::Chat => &[],
        Capability::Speech => &["voice", "rate"],
        Capability::Transcription => &[
            "format",
            "sample_rate",
            "channels",
            "language",
            "timestamps",
        ],
        Capability::Translation => &["source"],
    }
}

const COMMON: [&str; 4] = [
    "handle_token",
    "timeout_ms",
    "keep_warm_seconds",
    "parent_window",
];

struct Opts<'a>(&'a HashMap<String, OwnedValue>);

impl Opts<'_> {
    fn get(&self, key: &str, sig: &str) -> Result<Option<&OwnedValue>, Failure> {
        match self.0.get(key) {
            None => Ok(None),
            Some(v) if v.value_signature().to_string().as_str() == sig => Ok(Some(v)),
            Some(_) => Err(unsupported(&format!("option {key} must have type {sig}"))),
        }
    }
    fn s(&self, key: &str) -> Result<Option<String>, Failure> {
        Ok(match self.get(key, "s")?.map(|v| &**v) {
            Some(Value::Str(s)) => Some(s.as_str().to_owned()),
            _ => None,
        })
    }
    fn u(&self, key: &str) -> Result<Option<u32>, Failure> {
        Ok(match self.get(key, "u")?.map(|v| &**v) {
            Some(Value::U32(n)) => Some(*n),
            _ => None,
        })
    }
    fn d(&self, key: &str) -> Result<Option<f64>, Failure> {
        Ok(match self.get(key, "d")?.map(|v| &**v) {
            Some(Value::F64(n)) => Some(*n),
            _ => None,
        })
    }
    fn b(&self, key: &str) -> Result<Option<bool>, Failure> {
        Ok(match self.get(key, "b")?.map(|v| &**v) {
            Some(Value::Bool(b)) => Some(*b),
            _ => None,
        })
    }
    fn strings(&self, key: &str) -> Result<Option<Vec<String>>, Failure> {
        let Some(v) = self.get(key, "as")? else {
            return Ok(None);
        };
        let Value::Array(a) = &**v else {
            return Ok(None);
        };
        if a.len() > 16 {
            return Err(invalid(&format!("option {key} has too many entries")));
        }
        Ok(Some(
            a.iter()
                .filter_map(|v| match v {
                    Value::Str(s) => Some(s.as_str().to_owned()),
                    _ => None,
                })
                .collect(),
        ))
    }
    /// An array of integer tuples (`a(ii)`, `a(iiii)`), at most
    /// [`MAX_PROMPTS`] long.
    fn tuples<const N: usize>(&self, key: &str) -> Result<Vec<[i32; N]>, Failure> {
        let sig = format!("a({})", "i".repeat(N));
        let Some(v) = self.get(key, &sig)? else {
            return Ok(Vec::new());
        };
        let Value::Array(items) = &**v else {
            return Ok(Vec::new());
        };
        if items.len() > MAX_PROMPTS {
            return Err(too_large(&format!("at most {MAX_PROMPTS} {key}")));
        }
        items
            .iter()
            .map(|item| {
                let Value::Structure(s) = item else {
                    return Err(invalid(&format!("option {key} must have type {sig}")));
                };
                let mut out = [0i32; N];
                for (slot, f) in out.iter_mut().zip(s.fields()) {
                    let Value::I32(n) = f else {
                        return Err(invalid(&format!("option {key} must have type {sig}")));
                    };
                    *slot = *n;
                }
                Ok(out)
            })
            .collect()
    }
    fn rect(&self, key: &str) -> Result<Option<[i32; 4]>, Failure> {
        let Some(v) = self.get(key, "(iiii)")? else {
            return Ok(None);
        };
        let Value::Structure(s) = &**v else {
            return Ok(None);
        };
        let mut r = [0i32; 4];
        for (slot, f) in r.iter_mut().zip(s.fields()) {
            let Value::I32(n) = f else { return Ok(None) };
            *slot = *n;
        }
        Ok(Some(r))
    }
}

fn token_ok(t: &str) -> bool {
    (1..=MAX_TOKEN).contains(&t.len()) && t.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

fn parent_ok(p: &str) -> bool {
    p.is_empty()
        || (p.len() <= 256
            && (p.starts_with("wayland:") || p.starts_with("x11:"))
            && p.bytes().all(|b| b.is_ascii_graphic()))
}

/// A BCP 47 tag shape: 2–8 alphanumeric subtags separated by `-`.
pub fn language_tag_ok(t: &str) -> bool {
    t.len() <= 35
        && t.split('-').enumerate().all(|(i, s)| {
            let alpha = s.bytes().all(|b| b.is_ascii_alphabetic());
            let alnum = s.bytes().all(|b| b.is_ascii_alphanumeric());
            if i == 0 {
                (2..=8).contains(&s.len()) && alpha
            } else {
                (1..=8).contains(&s.len()) && alnum
            }
        })
}

fn one_of(
    key: &str,
    value: Option<String>,
    allowed: &[&str],
    default: &str,
) -> Result<String, Failure> {
    match value {
        None => Ok(default.to_owned()),
        Some(v) if allowed.contains(&v.as_str()) => Ok(v),
        Some(v) => Err(unsupported(&format!(
            "option {key} does not support {:?}",
            v.chars().take(32).collect::<String>()
        ))),
    }
}

fn unit_interval(key: &str, v: Option<f64>, default: f64) -> Result<f64, Failure> {
    let v = v.unwrap_or(default);
    if v.is_finite() && (0.0..=1.0).contains(&v) {
        Ok(v)
    } else {
        Err(invalid(&format!("option {key} must be within 0..1")))
    }
}

fn image(o: &Opts<'_>, out: &mut Map<String, J>) -> Result<InputSpec, Failure> {
    let format = one_of(
        "format",
        o.s("format")?,
        &["encoded", "rgba8", "bgra8"],
        "encoded",
    )?;
    let (w, h, s) = (o.u("width")?, o.u("height")?, o.u("stride")?);
    let spec = if format == "encoded" {
        if w.is_some() || h.is_some() || s.is_some() {
            return Err(invalid("width, height and stride are for raw formats"));
        }
        InputSpec::EncodedImage
    } else {
        let (Some(width), Some(height), Some(stride)) = (w, h, s) else {
            return Err(invalid("raw formats need width, height and stride"));
        };
        if width == 0 || height == 0 {
            return Err(invalid("empty image"));
        }
        if width > MAX_SIDE || height > MAX_SIDE {
            return Err(too_large("image side over max_side"));
        }
        if u64::from(width) * u64::from(height) > MAX_PIXELS {
            return Err(too_large("image over max_pixels"));
        }
        if u64::from(stride) < u64::from(width) * 4 {
            return Err(invalid("stride is less than width * 4"));
        }
        if u64::from(stride) * u64::from(height) > MAX_RAW_IMAGE {
            return Err(too_large("stride * height over max_raw_bytes"));
        }
        InputSpec::RawImage {
            format: if format == "rgba8" { "rgba8" } else { "bgra8" },
            width,
            height,
            stride,
        }
    };
    if let Some([x, y, rw, rh]) = o.rect("region")? {
        if x < 0 || y < 0 || rw <= 0 || rh <= 0 {
            return Err(invalid("region must be inside the image and not empty"));
        }
        let (x2, y2) = (i64::from(x) + i64::from(rw), i64::from(y) + i64::from(rh));
        let limit = i64::from(MAX_SIDE);
        let outside = match spec {
            InputSpec::RawImage { width, height, .. } => {
                x2 > i64::from(width) || y2 > i64::from(height)
            }
            _ => x2 > limit || y2 > limit,
        };
        if outside {
            return Err(invalid("region must be inside the image"));
        }
        out.insert("region".into(), json!([x, y, rw, rh]));
    }
    Ok(spec)
}

/// Validates the options of a work method.
///
/// # Errors
/// `Unsupported`, `InvalidInput` or `TooLarge` as documented.
pub fn parse(
    cap: Capability,
    raw: &HashMap<String, OwnedValue>,
    class: Class,
) -> Result<Parsed, Failure> {
    let allowed = keys(cap);
    if raw.len() > 32 {
        return Err(invalid("too many options"));
    }
    for key in raw.keys() {
        if !COMMON.contains(&key.as_str()) && !allowed.contains(&key.as_str()) {
            return Err(unsupported(&format!(
                "unknown option {:?}",
                key.chars().take(64).collect::<String>()
            )));
        }
    }
    let o = Opts(raw);
    let token = o.s("handle_token")?;
    if let Some(t) = &token
        && !token_ok(t)
    {
        return Err(invalid("handle_token must match [A-Za-z0-9_]{1,64}"));
    }
    let (default_timeout, max_timeout) = timeouts(cap);
    let timeout_ms = match o.u("timeout_ms")? {
        None => default_timeout,
        Some(0) => return Err(invalid("timeout_ms must be positive")),
        Some(t) => t.min(max_timeout),
    };
    let keep_warm_seconds = o.u("keep_warm_seconds")?.unwrap_or(0).min(MAX_KEEP_WARM);
    let parent_window = o.s("parent_window")?.unwrap_or_default();
    if !parent_ok(&parent_window) {
        return Err(invalid("parent_window must be wayland:HANDLE or x11:XID"));
    }
    let mut out = Map::new();
    let mut input = None;
    match cap {
        Capability::Ocr => {
            input = Some(image(&o, &mut out)?);
            out.insert(
                "level".into(),
                J::from(one_of(
                    "level",
                    o.s("level")?,
                    &["lines", "words"],
                    "lines",
                )?),
            );
            let languages = o.strings("languages")?.unwrap_or_default();
            if let Some(l) = languages.iter().find(|l| *l != "en") {
                return Err(unsupported(&format!(
                    "language {:?} is not installed",
                    l.chars().take(35).collect::<String>()
                )));
            }
            out.insert("languages".into(), json!(["en"]));
        }
        Capability::VisionDetect | Capability::VisionLabels => {
            input = Some(image(&o, &mut out)?);
            let detect = cap == Capability::VisionDetect;
            let threshold = unit_interval(
                "threshold",
                o.d("threshold")?,
                if detect { DETECT_THRESHOLD } else { 0.2 },
            )?;
            let max = if detect { 100 } else { 20 };
            let max_results = o.u("max_results")?.unwrap_or(if detect { 50 } else { 5 });
            if !(1..=max).contains(&max_results) {
                return Err(invalid(&format!("max_results must be within 1..{max}")));
            }
            out.insert("threshold".into(), json!(threshold));
            out.insert("max_results".into(), json!(max_results));
        }
        Capability::RemoveBackground => {
            input = Some(image(&o, &mut out)?);
            out.insert(
                "output".into(),
                J::from(one_of(
                    "output",
                    o.s("output")?,
                    &["cutout", "mask", "both"],
                    "cutout",
                )?),
            );
            out.insert("crop".into(), J::from(o.b("crop")?.unwrap_or(false)));
        }
        Capability::Segment => {
            input = Some(image(&o, &mut out)?);
            let boxes = o.tuples::<4>("boxes")?;
            let points = o.tuples::<2>("points")?;
            let background = o.tuples::<2>("background")?;
            if boxes.iter().any(|[x, y, w, h]| *x < 0 || *y < 0 || *w <= 0 || *h <= 0)
                || points.iter().chain(&background).any(|[x, y]| *x < 0 || *y < 0)
            {
                return Err(invalid("prompts must be inside the image"));
            }
            if boxes.is_empty() && points.is_empty() {
                return Err(invalid("segmentation needs a box or a point"));
            }
            if points.is_empty() && !background.is_empty() {
                return Err(invalid("background points need a foreground point"));
            }
            for (key, list) in [("boxes", json!(boxes)), ("points", json!(points))] {
                if list.as_array().is_some_and(|a| !a.is_empty()) {
                    out.insert(key.into(), list);
                }
            }
            if !background.is_empty() {
                out.insert("background".into(), json!(background));
            }
        }
        Capability::Embeddings => {
            out.insert(
                "kind".into(),
                J::from(one_of(
                    "kind",
                    o.s("kind")?,
                    &["document", "query"],
                    "document",
                )?),
            );
            out.insert(
                "output".into(),
                J::from(one_of(
                    "output",
                    o.s("output")?,
                    &["inline", "fd"],
                    "inline",
                )?),
            );
        }
        Capability::Text | Capability::Chat => {}
        Capability::Speech => {
            if let Some(voice) = o.s("voice")? {
                if voice.is_empty()
                    || voice.len() > 128
                    || !voice
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b"_.-".contains(&b))
                {
                    return Err(invalid("voice must be a voice id"));
                }
                out.insert("voice".into(), J::from(voice));
            }
            let rate = o.d("rate")?.unwrap_or(1.0);
            if !(rate.is_finite() && (0.5..=2.0).contains(&rate)) {
                return Err(invalid("rate must be within 0.5..2.0"));
            }
            out.insert("rate".into(), json!(rate));
        }
        Capability::Transcription => {
            let format = one_of("format", o.s("format")?, &["wav", "s16le"], "wav")?;
            let (rate, channels) = (o.u("sample_rate")?, o.u("channels")?);
            input = Some(if format == "wav" {
                if rate.is_some() || channels.is_some() {
                    return Err(invalid("sample_rate and channels are for raw s16le"));
                }
                InputSpec::Wav
            } else {
                let (Some(rate), Some(channels)) = (rate, channels) else {
                    return Err(invalid("s16le needs sample_rate and channels"));
                };
                if !AUDIO_RATES.contains(&rate) {
                    return Err(unsupported("sample_rate is not supported"));
                }
                if !(1..=2).contains(&channels) {
                    return Err(unsupported("channels must be 1 or 2"));
                }
                InputSpec::Pcm { rate, channels }
            });
            out.insert(
                "language".into(),
                J::from(one_of("language", o.s("language")?, &["en", "auto"], "en")?),
            );
            out.insert(
                "timestamps".into(),
                J::from(o.b("timestamps")?.unwrap_or(false)),
            );
            out.insert("max_seconds".into(), json!(max_audio_seconds(class)));
        }
        Capability::Translation => {
            let source = o.s("source")?.unwrap_or_else(|| "en".into());
            if !language_tag_ok(&source) {
                return Err(invalid("source must be a BCP 47 language tag"));
            }
            out.insert("source".into(), J::from(source));
        }
    }
    Ok(Parsed {
        token,
        timeout_ms,
        keep_warm_seconds,
        parent_window,
        options: out,
        input,
    })
}

/// The most input bytes the broker will hold for this request, checked
/// before any copy.
pub fn max_input_bytes(spec: &InputSpec) -> u64 {
    match spec {
        InputSpec::EncodedImage => MAX_ENCODED_IMAGE,
        InputSpec::RawImage { .. } => MAX_RAW_IMAGE,
        InputSpec::Wav | InputSpec::Pcm { .. } => MAX_AUDIO,
    }
}

/// Checks the size of the (sealed) input and describes it for the Job.
///
/// # Errors
/// `InvalidInput` or `TooLarge`.
pub fn input(spec: &InputSpec, bytes: u64, class: Class) -> Result<Input, Failure> {
    if bytes == 0 {
        return Err(invalid("input is empty"));
    }
    if bytes > max_input_bytes(spec) {
        return Err(too_large("input over the size limit"));
    }
    let mut input = Input {
        format: String::new(),
        bytes,
        width: None,
        height: None,
        stride: None,
        channels: None,
    };
    match *spec {
        InputSpec::EncodedImage => input.format = "encoded".into(),
        InputSpec::RawImage {
            format,
            width,
            height,
            stride,
        } => {
            if bytes < u64::from(stride) * u64::from(height) {
                return Err(invalid("input is shorter than stride * height"));
            }
            input.format = format.into();
            input.width = Some(width);
            input.height = Some(height);
            input.stride = Some(stride);
        }
        InputSpec::Wav => input.format = "wav".into(),
        InputSpec::Pcm { rate, channels } => {
            let frame = u64::from(channels) * 2;
            if !bytes.is_multiple_of(frame) {
                return Err(invalid("PCM length is not a whole number of frames"));
            }
            if bytes / frame / u64::from(rate) > max_audio_seconds(class) {
                return Err(too_large("audio over max_seconds"));
            }
            input.format = "s16le".into();
            input.stride = Some(rate);
            input.channels = Some(channels);
        }
    }
    Ok(input)
}

/// Checks text inputs (embeddings, speech, translation).
///
/// # Errors
/// `InvalidInput`, `TooLarge` or `Unsupported`.
pub fn texts(
    cap: Capability,
    texts: &[String],
    target: Option<&str>,
    parsed: &Parsed,
) -> Result<(), Failure> {
    let total: usize = texts.iter().map(String::len).sum();
    match cap {
        Capability::Embeddings => {
            if texts.is_empty() {
                return Err(invalid("no texts"));
            }
            if texts.len() > 256 {
                return Err(too_large("more than max_texts"));
            }
            if texts.iter().any(|t| t.len() > 8192) {
                return Err(too_large("a text is over max_text_bytes"));
            }
            if total > 524_288 {
                return Err(too_large("texts over max_total_bytes"));
            }
            if parsed.options.get("output").and_then(J::as_str) == Some("inline")
                && texts.len() > 64
            {
                return Err(too_large("more than max_inline_texts; use output=fd"));
            }
        }
        Capability::Chat => {
            let [body] = texts else {
                return Err(invalid("one chat request is required"));
            };
            enzimos_ai_ipc::chat_body(body)?;
        }
        Capability::Text => {
            if texts.len() != 1 || texts[0].trim().is_empty() {
                return Err(invalid("one nonempty text is required"));
            }
            if total > enzimos_ai_ipc::MAX_TRANSFORM_BYTES {
                return Err(too_large("text over max_text_bytes"));
            }
        }
        Capability::Speech => {
            if total == 0 || texts.iter().all(|t| t.trim().is_empty()) {
                return Err(invalid("no text"));
            }
            if total > 4096 {
                return Err(too_large("text over max_text_bytes"));
            }
        }
        Capability::Translation => {
            if texts.is_empty() {
                return Err(invalid("no texts"));
            }
            if texts.len() > 128 {
                return Err(too_large("more than max_segments"));
            }
            if total > 65_536 {
                return Err(too_large("texts over max_total_bytes"));
            }
            if !target.is_some_and(language_tag_ok) {
                return Err(invalid("target must be a BCP 47 language tag"));
            }
        }
        _ => {}
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use enzimos_ai_ipc::ErrorName;

    fn opts(pairs: &[(&str, Value<'_>)]) -> HashMap<String, OwnedValue> {
        pairs
            .iter()
            .map(|(k, v)| {
                (
                    (*k).to_owned(),
                    OwnedValue::try_from(v.try_clone().expect("clone")).expect("owned"),
                )
            })
            .collect()
    }

    fn err(r: Result<Parsed, Failure>) -> ErrorName {
        r.expect_err("should fail").error
    }

    #[test]
    fn defaults_are_filled() {
        let p = parse(Capability::Ocr, &HashMap::new(), Class::App).expect("ok");
        assert_eq!(p.timeout_ms, 30_000, "default timeout");
        assert_eq!(p.options["level"], "lines", "level");
        assert_eq!(p.input, Some(InputSpec::EncodedImage), "encoded");
    }

    #[test]
    fn unknown_option_and_wrong_type_are_unsupported() {
        let r = parse(
            Capability::Ocr,
            &opts(&[("colour", Value::from("x"))]),
            Class::App,
        );
        assert_eq!(err(r), ErrorName::Unsupported, "unknown key");
        let r = parse(
            Capability::Ocr,
            &opts(&[("timeout_ms", Value::from(5i32))]),
            Class::App,
        );
        assert_eq!(err(r), ErrorName::Unsupported, "wrong type");
        let r = parse(
            Capability::Ocr,
            &opts(&[("languages", Value::from(vec!["de"]))]),
            Class::App,
        );
        assert_eq!(err(r), ErrorName::Unsupported, "language");
        let r = parse(
            Capability::Embeddings,
            &opts(&[("level", Value::from("words"))]),
            Class::App,
        );
        assert_eq!(err(r), ErrorName::Unsupported, "other capability's key");
    }

    #[test]
    fn raw_image_bounds() {
        let raw = |w: u32, h: u32, s: u32| {
            opts(&[
                ("format", Value::from("bgra8")),
                ("width", Value::from(w)),
                ("height", Value::from(h)),
                ("stride", Value::from(s)),
            ])
        };
        let p = parse(Capability::Ocr, &raw(100, 50, 400), Class::App).expect("ok");
        let spec = p.input.expect("spec");
        assert!(input(&spec, 20_000, Class::App).is_ok(), "exact size");
        assert_eq!(
            input(&spec, 19_999, Class::App).expect_err("short").error,
            ErrorName::InvalidInput,
            "short"
        );
        assert_eq!(
            err(parse(Capability::Ocr, &raw(100, 50, 399), Class::App)),
            ErrorName::InvalidInput,
            "stride"
        );
        assert_eq!(
            err(parse(Capability::Ocr, &raw(16_385, 1, 70_000), Class::App)),
            ErrorName::TooLarge,
            "side"
        );
        assert_eq!(
            err(parse(
                Capability::Ocr,
                &raw(10_000, 10_000, 40_000),
                Class::App
            )),
            ErrorName::TooLarge,
            "pixels"
        );
        assert_eq!(
            err(parse(
                Capability::Ocr,
                &raw(4000, 4000, u32::MAX),
                Class::App
            )),
            ErrorName::TooLarge,
            "stride*height"
        );
        assert_eq!(
            err(parse(Capability::Ocr, &raw(0, 1, 4), Class::App)),
            ErrorName::InvalidInput,
            "empty"
        );
    }

    #[test]
    fn region_and_tokens() {
        let r = parse(
            Capability::Ocr,
            &opts(&[("region", Value::from((0i32, 0i32, -1i32, 5i32)))]),
            Class::App,
        );
        assert_eq!(err(r), ErrorName::InvalidInput, "negative region");
        let r = parse(
            Capability::Ocr,
            &opts(&[("handle_token", Value::from("a/b"))]),
            Class::App,
        );
        assert_eq!(err(r), ErrorName::InvalidInput, "token");
        let p = parse(
            Capability::Ocr,
            &opts(&[
                ("handle_token", Value::from("t_1")),
                ("timeout_ms", Value::from(999_999u32)),
            ]),
            Class::App,
        )
        .expect("ok");
        assert_eq!(p.timeout_ms, 120_000, "clamped");
        assert_eq!(p.token.as_deref(), Some("t_1"), "token");
    }

    #[test]
    fn audio_and_texts() {
        let pcm = opts(&[
            ("format", Value::from("s16le")),
            ("sample_rate", Value::from(16_000u32)),
            ("channels", Value::from(1u32)),
        ]);
        let p = parse(Capability::Transcription, &pcm, Class::App).expect("ok");
        let spec = p.input.expect("spec");
        assert_eq!(
            input(&spec, 16_000 * 2 * 121, Class::App)
                .expect_err("long")
                .error,
            ErrorName::TooLarge,
            "app limit"
        );
        assert!(
            input(&spec, 16_000 * 2 * 121, Class::Shell).is_ok(),
            "shell limit"
        );
        assert_eq!(
            input(&spec, 3, Class::App).expect_err("odd").error,
            ErrorName::InvalidInput,
            "frames"
        );
        let e = parse(Capability::Embeddings, &HashMap::new(), Class::App).expect("ok");
        let many: Vec<String> = (0..65).map(|i| i.to_string()).collect();
        assert_eq!(
            texts(Capability::Embeddings, &many, None, &e)
                .expect_err("inline")
                .error,
            ErrorName::TooLarge,
            "inline"
        );
        let t = parse(Capability::Translation, &HashMap::new(), Class::App).expect("ok");
        assert!(
            texts(Capability::Translation, &["hi".into()], Some("de"), &t).is_ok(),
            "pair"
        );
        assert_eq!(
            texts(Capability::Translation, &["hi".into()], Some("d!"), &t)
                .expect_err("tag")
                .error,
            ErrorName::InvalidInput,
            "tag"
        );
    }
}
