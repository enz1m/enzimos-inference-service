// SPDX-License-Identifier: MIT
//! Promptable segmentation (Segment Anything with the MobileSAM image
//! encoder): an object mask from box or point prompts.
//!
//! The encoder turns the image, scaled so its longer side is 1024 and padded
//! to 1024², into an embedding; the decoder turns the embedding and a prompt
//! into mask logits. The last embedding is kept, so further prompts on the
//! same image only run the small decoder.
use super::{Model, Output, json_box, known_options};
use crate::runtime::{self, Ctx, Session, fail};
use enzimos_ai_ipc::{Capability, ErrorName, Failure, Job};
use image::{GrayImage, ImageEncoder, RgbaImage};
use ort::environment::Environment;
use serde_json::{Map, Value};
use std::hash::{Hash, Hasher};
use std::os::fd::OwnedFd;

/// Encoder input side.
const SIDE: u32 = 1024;
/// Low-resolution mask side the decoder accepts as a previous mask.
const MASK_SIDE: usize = 256;
/// Segment Anything pixel normalization, in 0..255 units.
const MEAN: [f32; 3] = [123.675, 116.28, 103.53];
const STD: [f32; 3] = [58.395, 57.12, 57.375];
/// Most prompts of each kind in one request.
pub const MAX_PROMPTS: usize = 16;

/// Loaded segmentation model.
pub struct Segment {
    model: String,
    encoder: Session,
    decoder: Session,
    /// Image identity and its embedding.
    cached: Option<(u64, Vec<f32>)>,
}

/// One prompt in image pixels.
#[derive(Debug, Clone, PartialEq)]
pub enum Prompt {
    /// Box corners.
    Box([f32; 4]),
    /// Foreground and background points.
    Points(Vec<[f32; 2]>, Vec<[f32; 2]>),
}

impl Segment {
    /// Loads both graphs.
    ///
    /// # Errors
    /// Invalid model files.
    pub fn load(
        env: &Environment,
        model: &str,
        encoder: &[u8],
        decoder: &[u8],
        threads: usize,
    ) -> Result<Self, Failure> {
        let encoder = runtime::session_with(env, encoder, threads, true)?;
        let decoder = runtime::session(env, decoder, threads)?;
        if encoder.inputs().len() != 1 || decoder.inputs().len() != 6 {
            return Err(Failure::new(
                ErrorName::InvalidInput,
                "unexpected segmentation signature",
            ));
        }
        Ok(Self {
            model: model.to_owned(),
            encoder,
            decoder,
            cached: None,
        })
    }

    fn embedding(&mut self, image: &RgbaImage, ctx: &Ctx) -> Result<Vec<f32>, Failure> {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        image.dimensions().hash(&mut hasher);
        image.as_raw().hash(&mut hasher);
        let key = hasher.finish();
        if let Some((cached, embedding)) = &self.cached
            && *cached == key
        {
            return Ok(embedding.clone());
        }
        let (w, h) = scaled(image.width(), image.height());
        let rgb = crate::intake::to_rgb(image);
        let resized = super::resize_rgb(&rgb, w, h);
        drop(rgb);
        let plane = (SIDE * SIDE) as usize;
        let mut data = vec![0f32; 3 * plane];
        for (x, y, px) in resized.enumerate_pixels() {
            let i = (y * SIDE + x) as usize;
            for c in 0..3 {
                data[c * plane + i] = (f32::from(px[c]) - MEAN[c]) / STD[c];
            }
        }
        let tensor = runtime::tensor_f32(&[1, 3, SIDE as usize, SIDE as usize], data)?;
        let out = ctx
            .run(&mut self.encoder, ort::inputs![tensor])?
            .into_iter()
            .next()
            .ok_or_else(|| fail("segmentation embedding"))?;
        if out.shape.len() != 4 || out.shape[0] != 1 {
            return Err(fail("unexpected embedding shape"));
        }
        self.cached = Some((key, out.data.clone()));
        Ok(out.data)
    }

    /// Mask logits at the scaled image size for one prompt.
    fn decode(
        &mut self,
        embedding: &[f32],
        prompt: &Prompt,
        scale: f32,
        scaled: (u32, u32),
        ctx: &Ctx,
    ) -> Result<Vec<f32>, Failure> {
        let (mut coords, mut labels) = (Vec::new(), Vec::new());
        match prompt {
            Prompt::Box([x0, y0, x1, y1]) => {
                coords.extend([x0 * scale, y0 * scale, x1 * scale, y1 * scale]);
                labels.extend([2.0, 3.0]);
            }
            Prompt::Points(fg, bg) => {
                for (points, label) in [(fg, 1.0), (bg, 0.0)] {
                    for [x, y] in points {
                        coords.extend([x * scale, y * scale]);
                        labels.push(label);
                    }
                }
                // Without a box the decoder expects a padding point.
                coords.extend([0.0, 0.0]);
                labels.push(-1.0);
            }
        }
        let n = labels.len();
        let embedding_side = 64;
        let outputs = ctx.run(
            &mut self.decoder,
            ort::inputs![
                "image_embeddings" => runtime::tensor_f32(&[1, 256, embedding_side, embedding_side], embedding.to_vec())?,
                "point_coords" => runtime::tensor_f32(&[1, n, 2], coords)?,
                "point_labels" => runtime::tensor_f32(&[1, n], labels)?,
                "mask_input" => runtime::tensor_f32(&[1, 1, MASK_SIDE, MASK_SIDE], vec![0.0; MASK_SIDE * MASK_SIDE])?,
                "has_mask_input" => runtime::tensor_f32(&[1], vec![0.0])?,
                "orig_im_size" => runtime::tensor_f32(&[2], vec![scaled.1 as f32, scaled.0 as f32])?,
            ],
        )?;
        let masks = outputs
            .into_iter()
            .next()
            .ok_or_else(|| fail("segmentation mask"))?;
        if masks.data.len() != (scaled.0 * scaled.1) as usize {
            return Err(fail("unexpected mask shape"));
        }
        Ok(masks.data)
    }
}

/// The image size with its longer side scaled to [`SIDE`].
fn scaled(width: u32, height: u32) -> (u32, u32) {
    let scale = SIDE as f32 / width.max(height).max(1) as f32;
    (
        ((width as f32 * scale).round() as u32).clamp(1, SIDE),
        ((height as f32 * scale).round() as u32).clamp(1, SIDE),
    )
}

fn pairs(value: &Value, width: usize) -> Result<Vec<Vec<f64>>, Failure> {
    let bad = || Failure::new(ErrorName::InvalidInput, "prompt");
    let list = value.as_array().ok_or_else(bad)?;
    if list.len() > MAX_PROMPTS {
        return Err(Failure::new(ErrorName::TooLarge, "too many prompts"));
    }
    list.iter()
        .map(|item| {
            let item = item
                .as_array()
                .filter(|a| a.len() == width)
                .ok_or_else(bad)?;
            item.iter()
                .map(|v| v.as_f64().filter(|x| x.is_finite()).ok_or_else(bad))
                .collect()
        })
        .collect()
}

/// Reads `boxes` (x, y, width, height) and `points`/`background` (x, y) in
/// image pixels. Each box is one prompt; the points together are one more.
///
/// # Errors
/// Malformed prompts, prompts outside the image, or none at all.
pub fn prompts(job: &Job, width: u32, height: u32) -> Result<Vec<Prompt>, Failure> {
    let (w, h) = (f64::from(width), f64::from(height));
    let outside = || Failure::new(ErrorName::InvalidInput, "prompt outside the image");
    let mut out = Vec::new();
    if let Some(boxes) = job.options.get("boxes") {
        for b in pairs(boxes, 4)? {
            let (x, y, bw, bh) = (b[0], b[1], b[2], b[3]);
            if x < 0.0 || y < 0.0 || bw <= 0.0 || bh <= 0.0 || x + bw > w || y + bh > h {
                return Err(outside());
            }
            out.push(Prompt::Box([
                x as f32,
                y as f32,
                (x + bw) as f32,
                (y + bh) as f32,
            ]));
        }
    }
    let point = |p: Vec<f64>| -> Result<[f32; 2], Failure> {
        if p[0] < 0.0 || p[1] < 0.0 || p[0] >= w || p[1] >= h {
            return Err(outside());
        }
        Ok([p[0] as f32, p[1] as f32])
    };
    let fg = match job.options.get("points") {
        Some(v) => pairs(v, 2)?
            .into_iter()
            .map(point)
            .collect::<Result<Vec<_>, _>>()?,
        None => Vec::new(),
    };
    let bg = match job.options.get("background") {
        Some(v) => pairs(v, 2)?
            .into_iter()
            .map(point)
            .collect::<Result<Vec<_>, _>>()?,
        None => Vec::new(),
    };
    if !fg.is_empty() {
        out.push(Prompt::Points(fg, bg));
    } else if !bg.is_empty() {
        return Err(Failure::new(
            ErrorName::InvalidInput,
            "background points need a foreground point",
        ));
    }
    if out.is_empty() {
        return Err(Failure::new(ErrorName::InvalidInput, "no prompt"));
    }
    Ok(out)
}

/// Combines mask logits into one soft 8-bit mask: a pixel belongs to the
/// result if any prompt selects it.
pub fn union(logits: &[Vec<f32>], len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| {
            let best = logits
                .iter()
                .map(|l| l[i])
                .fold(f32::NEG_INFINITY, f32::max);
            let p = 1.0 / (1.0 + (-best).exp());
            (p * 255.0).round().clamp(0.0, 255.0) as u8
        })
        .collect()
}

impl Model for Segment {
    fn capability(&self) -> Capability {
        Capability::Segment
    }

    fn run(&mut self, job: &Job, input: Option<OwnedFd>, ctx: &Ctx) -> Result<Output, Failure> {
        known_options(job, &["boxes", "points", "background"])?;
        if job.options.contains_key("region") {
            return Err(Failure::new(ErrorName::Unsupported, "region"));
        }
        let (image, _) = super::image_full(job, input)?;
        let (w, h) = image.dimensions();
        let prompts = prompts(job, w, h)?;
        let embedding = self.embedding(&image, ctx)?;
        drop(image);
        ctx.check()?;
        let small = scaled(w, h);
        let scale = small.0 as f32 / w as f32;
        let mut logits = Vec::with_capacity(prompts.len());
        for prompt in &prompts {
            logits.push(self.decode(&embedding, prompt, scale, small, ctx)?);
            ctx.check()?;
        }
        let soft = GrayImage::from_raw(
            small.0,
            small.1,
            union(&logits, (small.0 * small.1) as usize),
        )
        .ok_or_else(|| fail("mask"))?;
        drop(logits);
        let mask = image::imageops::resize(&soft, w, h, image::imageops::FilterType::Triangle);
        let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0u32, 0u32);
        for (x, y, p) in mask.enumerate_pixels() {
            if p[0] >= 128 {
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x + 1);
                y1 = y1.max(y + 1);
            }
        }
        let bbox = if x1 > x0 && y1 > y0 {
            json_box(
                i64::from(x0),
                i64::from(y0),
                i64::from(x1 - x0),
                i64::from(y1 - y0),
            )
        } else {
            json_box(0, 0, 0, 0)
        };
        let mut bytes = Vec::new();
        image::codecs::png::PngEncoder::new_with_quality(
            &mut bytes,
            image::codecs::png::CompressionType::Fast,
            image::codecs::png::FilterType::Adaptive,
        )
        .write_image(mask.as_raw(), w, h, image::ExtendedColorType::L8)
        .map_err(|_| fail("PNG encoding"))?;
        let mut result = Map::new();
        result.insert("mask".into(), Value::from(0));
        result.insert("box".into(), bbox);
        result.insert("width".into(), Value::from(w));
        result.insert("height".into(), Value::from(h));
        result.insert("model".into(), Value::from(self.model.clone()));
        Ok(Output {
            result,
            fds: vec![runtime::sealed_memfd("mask", &bytes)?],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn job(options: Value) -> Job {
        let mut job: Job = serde_json::from_value(json!({
            "id": 1, "capability": "image.segment",
            "caller": {"kind": "native", "id": "example"},
            "priority": "interactive", "options": {}, "texts": [],
            "timeout_ms": 1000, "keep_warm_seconds": 0
        }))
        .expect("job");
        job.options = options.as_object().cloned().unwrap_or_default();
        job
    }

    #[test]
    fn boxes_and_points_become_prompts_inside_the_image() {
        let p = prompts(
            &job(
                json!({"boxes": [[10, 20, 30, 40]], "points": [[5, 5]], "background": [[50, 60]]}),
            ),
            100,
            100,
        )
        .expect("prompts");
        assert_eq!(
            p,
            vec![
                Prompt::Box([10.0, 20.0, 40.0, 60.0]),
                Prompt::Points(vec![[5.0, 5.0]], vec![[50.0, 60.0]]),
            ]
        );
        for bad in [
            json!({}),
            json!({"boxes": [[90, 0, 20, 10]]}),
            json!({"points": [[100, 0]]}),
            json!({"background": [[1, 1]]}),
            json!({"boxes": [[1, 2, 3]]}),
        ] {
            assert!(prompts(&job(bad.clone()), 100, 100).is_err(), "{bad}");
        }
        let many: Vec<Value> = (0..=MAX_PROMPTS).map(|_| json!([1, 1, 2, 2])).collect();
        assert_eq!(
            prompts(&job(json!({ "boxes": many })), 100, 100)
                .expect_err("too many")
                .error,
            ErrorName::TooLarge
        );
    }

    #[test]
    fn union_keeps_whatever_any_prompt_selects_with_soft_edges() {
        let a = vec![-10.0, 10.0, 0.0, -10.0];
        let b = vec![-10.0, -10.0, -10.0, 10.0];
        assert_eq!(union(&[a, b], 4), vec![0, 255, 128, 255]);
        assert_eq!(scaled(4000, 3000), (1024, 768));
        assert_eq!(scaled(10, 20), (512, 1024));
    }
}
