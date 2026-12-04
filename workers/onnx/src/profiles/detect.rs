// SPDX-License-Identifier: MIT
//! COCO-80 object detection with D-FINE (RT-DETR family, no NMS needed).
use super::{Model, Output, id2label, json_box, known_options, opt_f64, opt_u64};
use crate::runtime::Session;
use crate::{
    intake,
    runtime::{self, Ctx, fail},
};
use enzimos_ai_ipc::{Capability, ErrorName, Failure, Job};
use ort::environment::Environment;
use serde_json::{Map, Value, json};
use std::os::fd::OwnedFd;

const SIZE: u32 = 640;

/// Loaded detector.
pub struct Detect {
    model: String,
    session: Session,
    labels: Vec<String>,
}

impl Detect {
    /// Loads the detector and its `id2label` config.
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
        let outputs: Vec<&str> = session.outputs().iter().map(|o| o.name()).collect();
        if session.inputs().len() != 1 || outputs != ["logits", "pred_boxes"] {
            return Err(Failure::new(
                ErrorName::InvalidInput,
                "unexpected detector signature",
            ));
        }
        Ok(Self {
            model: model.to_owned(),
            session,
            labels: id2label(config)?,
        })
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

impl Model for Detect {
    fn capability(&self) -> Capability {
        Capability::VisionDetect
    }

    fn run(&mut self, job: &Job, input: Option<OwnedFd>, ctx: &Ctx) -> Result<Output, Failure> {
        known_options(job, &["threshold", "max_results"])?;
        let threshold = opt_f64(job, "threshold", 0.5, 0.0, 1.0)? as f32;
        let max_results = opt_u64(job, "max_results", 50, 1, 100)? as usize;
        let (whole, frame) = super::image_full(job, input)?;
        let image = intake::to_rgb(&frame.crop(&whole));
        drop(whole);
        let (w, h) = (image.width() as f32, image.height() as f32);
        // Stretched to 640x640, rescaled to 0..1, no mean/std (RTDetrImageProcessor).
        let resized = super::resize_rgb(&image, SIZE, SIZE);
        let data = super::nchw(&resized, [0.0; 3], [1.0; 3]);
        let tensor = runtime::tensor_f32(&[1, 3, SIZE as usize, SIZE as usize], data)?;
        let mut out = ctx
            .run(&mut self.session, ort::inputs![tensor])?
            .into_iter();
        let (Some(logits), Some(boxes)) = (out.next(), out.next()) else {
            return Err(fail("detector outputs"));
        };
        let classes = self.labels.len();
        if logits.shape.len() != 3
            || logits.shape[2] != classes as i64
            || boxes.shape.last() != Some(&4)
        {
            return Err(fail("detector and labels disagree"));
        }
        let queries = logits.shape[1] as usize;
        let mut scored: Vec<(f32, usize, usize)> = logits.data[..queries * classes]
            .iter()
            .enumerate()
            .filter_map(|(i, &l)| {
                let p = sigmoid(l);
                (p >= threshold).then_some((p, i / classes, i % classes))
            })
            .collect();
        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(max_results);
        let objects: Vec<Value> = scored
            .into_iter()
            .map(|(p, q, c)| {
                let b = &boxes.data[q * 4..q * 4 + 4];
                let (cx, cy, bw, bh) = (b[0] * w, b[1] * h, b[2] * w, b[3] * h);
                let x0 = (cx - bw / 2.0).clamp(0.0, w);
                let y0 = (cy - bh / 2.0).clamp(0.0, h);
                let x1 = (cx + bw / 2.0).clamp(0.0, w);
                let y1 = (cy + bh / 2.0).clamp(0.0, h);
                json!({
                    "label": self.labels[c],
                    "label_id": c.to_string(),
                    "confidence": (f64::from(p) * 1000.0).round() / 1000.0,
                    "box": json_box(
                        x0.round() as i64,
                        y0.round() as i64,
                        (x1 - x0).round() as i64,
                        (y1 - y0).round() as i64,
                    ),
                })
            })
            .collect();
        let mut objects = Value::from(objects);
        super::offset_boxes(&mut objects, &frame);
        let mut result = Map::new();
        result.insert("objects".into(), objects);
        result.insert("vocabulary".into(), "coco-80".into());
        result.insert("width".into(), frame.image_w.into());
        result.insert("height".into(), frame.image_h.into());
        result.insert("model".into(), self.model.clone().into());
        Ok(Output {
            result,
            fds: Vec::new(),
        })
    }
}
