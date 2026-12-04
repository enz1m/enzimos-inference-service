// SPDX-License-Identifier: MIT
//! Model profiles: what files a profile needs and how a job runs on it.
use crate::{
    intake::{self, Limits},
    runtime::{self, Ctx},
};
use enzimos_ai_ipc::{Capability, ErrorName, Failure, Job};
use image::RgbaImage;
use ort::environment::Environment;
use serde_json::{Map, Value};
use std::{collections::HashMap, os::fd::OwnedFd};

pub mod detect;
pub mod embed;
pub mod labels;
pub mod matte;
pub mod ocr;
pub mod segment;
pub mod translate;
pub mod tts;

/// A profile: the `Load.profile` id, the capability it serves and the
/// file roles it needs.
#[derive(Debug)]
pub struct Spec {
    /// Profile id.
    pub id: &'static str,
    /// Capability served.
    pub capability: Capability,
    /// Required `ModelFile.role`s, each exactly once.
    pub roles: &'static [&'static str],
}

/// Every profile this host implements.
pub const PROFILES: &[Spec] = &[
    Spec {
        id: "ocr-ppocr-v5",
        capability: Capability::Ocr,
        roles: &["det", "rec", "dict"],
    },
    Spec {
        id: "embed-bert-cls",
        capability: Capability::Embeddings,
        roles: &["model", "vocab"],
    },
    Spec {
        id: "detect-dfine",
        capability: Capability::VisionDetect,
        roles: &["model", "config"],
    },
    Spec {
        id: "labels-imagenet",
        capability: Capability::VisionLabels,
        roles: &["model", "config"],
    },
    Spec {
        id: "matte-isnet",
        capability: Capability::RemoveBackground,
        roles: &["model"],
    },
    Spec {
        id: "matte-u2net",
        capability: Capability::RemoveBackground,
        roles: &["model"],
    },
    Spec {
        id: "segment-sam",
        capability: Capability::Segment,
        roles: &["encoder", "decoder"],
    },
    Spec {
        id: "tts-piper",
        capability: Capability::Speech,
        roles: &["model", "config", "lexicon"],
    },
    Spec {
        id: "translate-marian",
        capability: Capability::Translation,
        roles: &["encoder", "decoder", "tokenizer", "config"],
    },
];

/// Looks up a profile.
pub fn spec(id: &str) -> Option<&'static Spec> {
    PROFILES.iter().find(|s| s.id == id)
}

/// A job's successful output: the result dictionary and the descriptors its
/// `h` keys index.
#[derive(Debug, Default)]
pub struct Output {
    /// Result keys per the XML.
    pub result: Map<String, Value>,
    /// Attached descriptors.
    pub fds: Vec<OwnedFd>,
}

/// A loaded model.
pub trait Model {
    /// The capability it serves.
    fn capability(&self) -> Capability;
    /// Runs one job. `input` is frame fd 0 when present.
    ///
    /// # Errors
    /// Per API.md error names.
    fn run(&mut self, job: &Job, input: Option<OwnedFd>, ctx: &Ctx) -> Result<Output, Failure>;
}

/// Builds the model for a profile from verified file bytes.
///
/// # Errors
/// The files do not form a valid model for the profile.
pub fn load(
    env: &Environment,
    spec: &Spec,
    model: &str,
    files: &HashMap<String, Vec<u8>>,
    digests: &HashMap<String, String>,
    threads: usize,
) -> Result<Box<dyn Model>, Failure> {
    let file = |role: &str| -> Result<&[u8], Failure> {
        files
            .get(role)
            .map(Vec::as_slice)
            .ok_or_else(|| Failure::new(ErrorName::InvalidInput, "model file missing"))
    };
    Ok(match spec.id {
        "ocr-ppocr-v5" => Box::new(ocr::Ocr::load(
            env,
            model,
            file("det")?,
            file("rec")?,
            file("dict")?,
            threads,
        )?),
        "embed-bert-cls" => Box::new(embed::Embed::load(
            env,
            model,
            // Vectors are comparable only within one exact weights file.
            &format!(
                "{model}:{}",
                digests
                    .get("model")
                    .map_or("", |d| d.get(..12).unwrap_or(d))
            ),
            file("model")?,
            file("vocab")?,
            threads,
        )?),
        "detect-dfine" => Box::new(detect::Detect::load(
            env,
            model,
            file("model")?,
            file("config")?,
            threads,
        )?),
        "labels-imagenet" => Box::new(labels::Labels::load(
            env,
            model,
            file("model")?,
            file("config")?,
            threads,
        )?),
        "matte-isnet" => Box::new(matte::Matte::load(
            env,
            model,
            file("model")?,
            matte::Kind::IsNet,
            threads,
        )?),
        "matte-u2net" => Box::new(matte::Matte::load(
            env,
            model,
            file("model")?,
            matte::Kind::U2Net,
            threads,
        )?),
        "segment-sam" => Box::new(segment::Segment::load(
            env,
            model,
            file("encoder")?,
            file("decoder")?,
            threads,
        )?),
        "tts-piper" => Box::new(tts::Piper::load(
            env,
            model,
            file("model")?,
            file("config")?,
            file("lexicon")?,
            threads,
        )?),
        "translate-marian" => Box::new(translate::Translate::load(
            env,
            model,
            file("encoder")?,
            file("decoder")?,
            file("tokenizer")?,
            file("config")?,
            threads,
        )?),
        _ => {
            return Err(Failure::new(
                ErrorName::Unsupported,
                "unknown model profile",
            ));
        }
    })
}

/// Reads and decodes the image input of an image job: the whole image and
/// the `region` frame.
///
/// # Errors
/// Missing input or a decode failure.
pub fn image_full(
    job: &Job,
    input: Option<OwnedFd>,
) -> Result<(RgbaImage, intake::Frame), Failure> {
    let limits = Limits::default();
    let (Some(meta), Some(fd)) = (job.input.as_ref(), input) else {
        return Err(Failure::new(ErrorName::InvalidInput, "image input missing"));
    };
    let max = if meta.format == "encoded" {
        limits.max_encoded_bytes
    } else {
        limits.max_raw_bytes
    };
    let bytes = runtime::read_fd(&fd, max)?;
    intake::decode_full(&bytes, meta, &job.options, &limits)
}

/// Reads and decodes the image input, cropped to `region`.
///
/// # Errors
/// Missing input or a decode failure.
pub fn image_input(job: &Job, input: Option<OwnedFd>) -> Result<RgbaImage, Failure> {
    let (image, frame) = image_full(job, input)?;
    Ok(frame.crop(&image))
}

/// Moves every `box` in a result from region to whole-image pixels.
pub fn offset_boxes(value: &mut Value, frame: &intake::Frame) {
    match value {
        Value::Object(map) => {
            for (k, v) in map.iter_mut() {
                if k == "box"
                    && let Some(b) = v.as_array_mut()
                    && b.len() == 4
                {
                    for (i, d) in [(0, frame.x), (1, frame.y)] {
                        if let Some(n) = b[i].as_i64() {
                            b[i] = Value::from(n + i64::from(d));
                        }
                    }
                } else {
                    offset_boxes(v, frame);
                }
            }
        }
        Value::Array(items) => items.iter_mut().for_each(|v| offset_boxes(v, frame)),
        _ => {}
    }
}

/// Rejects option keys a profile does not know. The broker already does
/// this; the worker repeats it so a new key never silently does nothing.
///
/// # Errors
/// `Unsupported` naming no user content.
pub fn known_options(job: &Job, known: &[&str]) -> Result<(), Failure> {
    // Common options the broker may leave in place; their values were
    // validated there and lifted into `Job`/`Input` fields.
    const COMMON: [&str; 9] = [
        "region",
        "format",
        "width",
        "height",
        "stride",
        "handle_token",
        "parent_window",
        "timeout_ms",
        "keep_warm_seconds",
    ];
    for key in job.options.keys() {
        if !known.contains(&key.as_str()) && !COMMON.contains(&key.as_str()) {
            return Err(Failure::new(ErrorName::Unsupported, "unknown option"));
        }
    }
    Ok(())
}

/// A float option within a range.
///
/// # Errors
/// Wrong type or out of range.
pub fn opt_f64(job: &Job, key: &str, default: f64, min: f64, max: f64) -> Result<f64, Failure> {
    match job.options.get(key) {
        None => Ok(default),
        Some(v) => v
            .as_f64()
            .filter(|x| (min..=max).contains(x))
            .ok_or_else(|| Failure::new(ErrorName::InvalidInput, "option out of range")),
    }
}

/// An unsigned option within a range.
///
/// # Errors
/// Wrong type or out of range.
pub fn opt_u64(job: &Job, key: &str, default: u64, min: u64, max: u64) -> Result<u64, Failure> {
    match job.options.get(key) {
        None => Ok(default),
        Some(v) => v
            .as_u64()
            .filter(|x| (min..=max).contains(x))
            .ok_or_else(|| Failure::new(ErrorName::InvalidInput, "option out of range")),
    }
}

/// A string option from a fixed set.
///
/// # Errors
/// Wrong type or unknown value.
pub fn opt_str<'a>(
    job: &'a Job,
    key: &str,
    default: &'a str,
    allowed: &[&str],
) -> Result<&'a str, Failure> {
    match job.options.get(key) {
        None => Ok(default),
        Some(v) => v
            .as_str()
            .filter(|s| allowed.contains(s))
            .ok_or_else(|| Failure::new(ErrorName::Unsupported, "option value")),
    }
}

/// `id2label` from a Hugging Face `config.json`, indexed by class id.
///
/// # Errors
/// Malformed config.
pub fn id2label(config: &[u8]) -> Result<Vec<String>, Failure> {
    let bad = || Failure::new(ErrorName::InvalidInput, "model config");
    let v: Value = serde_json::from_slice(config).map_err(|_| bad())?;
    let map = v
        .get("id2label")
        .and_then(Value::as_object)
        .ok_or_else(bad)?;
    let mut labels = vec![String::new(); map.len()];
    for (k, name) in map {
        let i: usize = k.parse().map_err(|_| bad())?;
        let slot = labels.get_mut(i).ok_or_else(bad)?;
        *slot = name.as_str().ok_or_else(bad)?.to_owned();
    }
    if labels.iter().any(String::is_empty) {
        return Err(bad());
    }
    Ok(labels)
}

/// Converts an RGB image to a normalized NCHW float tensor of `w`×`h`
/// (`(x/255 - mean) / std` per channel, RGB order).
pub fn nchw(image: &image::RgbImage, mean: [f32; 3], std: [f32; 3]) -> Vec<f32> {
    let (w, h) = (image.width() as usize, image.height() as usize);
    let plane = w * h;
    let mut out = vec![0f32; 3 * plane];
    for (i, px) in image.pixels().enumerate() {
        for c in 0..3 {
            out[c * plane + i] = (f32::from(px[c]) / 255.0 - mean[c]) / std[c];
        }
    }
    out
}

/// Resizes to exactly `w`×`h`: box-filter thumbnailing when shrinking,
/// bilinear when growing.
pub fn resize_rgb(image: &image::RgbImage, w: u32, h: u32) -> image::RgbImage {
    if w <= image.width() && h <= image.height() {
        image::imageops::thumbnail(image, w, h)
    } else {
        image::imageops::resize(image, w, h, image::imageops::FilterType::Triangle)
    }
}

/// ImageNet normalization.
pub const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
/// ImageNet normalization.
pub const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

/// A JSON box `[x, y, w, h]`.
pub fn json_box(x: i64, y: i64, w: i64, h: i64) -> Value {
    Value::from(vec![x, y, w, h])
}
