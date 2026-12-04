// SPDX-License-Identifier: MIT
//! Whole-image ImageNet-1k labels from a timm classifier.
use super::{
    IMAGENET_MEAN, IMAGENET_STD, Model, Output, id2label, known_options, opt_f64, opt_u64,
};
use crate::runtime::Session;
use crate::{
    intake,
    runtime::{self, Ctx, fail},
};
use enzimos_ai_ipc::{Capability, ErrorName, Failure, Job};
use ort::environment::Environment;
use serde_json::{Map, Value, json};
use std::os::fd::OwnedFd;

/// timm `mobilenetv4_conv_medium.e500_r256_in1k`: shortest edge 269
/// (bicubic), center crop 256.
const RESIZE: u32 = 269;
const CROP: u32 = 256;

/// Loaded classifier.
pub struct Labels {
    model: String,
    session: Session,
    labels: Vec<String>,
}

impl Labels {
    /// Loads the classifier and its `id2label` config.
    ///
    /// # Errors
    /// Invalid model or config.
    pub fn load(
        env: &Environment,
        model: &str,
        onnx: &[u8],
        config: &[u8],
        threads: usize,
    ) -> Result<Self, Failure> {
        let session = runtime::session(env, onnx, threads)?;
        if session.inputs().len() != 1 || session.outputs().len() != 1 {
            return Err(Failure::new(
                ErrorName::InvalidInput,
                "unexpected classifier signature",
            ));
        }
        Ok(Self {
            model: model.to_owned(),
            session,
            labels: id2label(config)?,
        })
    }
}

impl Model for Labels {
    fn capability(&self) -> Capability {
        Capability::VisionLabels
    }

    fn run(&mut self, job: &Job, input: Option<OwnedFd>, ctx: &Ctx) -> Result<Output, Failure> {
        known_options(job, &["threshold", "max_results"])?;
        let threshold = opt_f64(job, "threshold", 0.2, 0.0, 1.0)? as f32;
        let max_results = opt_u64(job, "max_results", 5, 1, 20)? as usize;
        let image = intake::to_rgb(&super::image_input(job, input)?);
        let (w, h) = (image.width() as f32, image.height() as f32);
        let scale = RESIZE as f32 / w.min(h);
        let (rw, rh) = (
            ((w * scale).round() as u32).max(CROP),
            ((h * scale).round() as u32).max(CROP),
        );
        let resized = if rw < image.width() {
            // Shrink by area averaging first, then a bicubic pass to size.
            let half = image::imageops::thumbnail(&image, rw * 2, rh * 2);
            image::imageops::resize(&half, rw, rh, image::imageops::FilterType::CatmullRom)
        } else {
            image::imageops::resize(&image, rw, rh, image::imageops::FilterType::CatmullRom)
        };
        let crop =
            image::imageops::crop_imm(&resized, (rw - CROP) / 2, (rh - CROP) / 2, CROP, CROP)
                .to_image();
        let data = super::nchw(&crop, IMAGENET_MEAN, IMAGENET_STD);
        let tensor = runtime::tensor_f32(&[1, 3, CROP as usize, CROP as usize], data)?;
        let logits = ctx
            .run(&mut self.session, ort::inputs![tensor])?
            .into_iter()
            .next()
            .ok_or_else(|| fail("classifier output"))?;
        if logits.data.len() != self.labels.len() {
            return Err(fail("classifier and labels disagree"));
        }
        let max = logits.data.iter().copied().fold(f32::MIN, f32::max);
        let exp: Vec<f32> = logits.data.iter().map(|x| (x - max).exp()).collect();
        let sum: f32 = exp.iter().sum();
        let mut ranked: Vec<(usize, f32)> = exp.iter().map(|e| e / sum).enumerate().collect();
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let labels: Vec<Value> = ranked
            .into_iter()
            .take(max_results)
            .filter(|&(_, p)| p >= threshold)
            .map(|(i, p)| {
                json!({
                    // "tabby, tabby cat" → "tabby": the first synonym.
                    "label": self.labels[i].split(',').next().unwrap_or("").trim(),
                    "label_id": i.to_string(),
                    "confidence": (f64::from(p) * 1000.0).round() / 1000.0,
                })
            })
            .collect();
        let mut result = Map::new();
        result.insert("labels".into(), labels.into());
        result.insert("vocabulary".into(), "imagenet-1k".into());
        result.insert("model".into(), self.model.clone().into());
        Ok(Output {
            result,
            fds: Vec::new(),
        })
    }
}
