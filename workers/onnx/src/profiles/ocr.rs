// SPDX-License-Identifier: MIT
//! PP-OCRv5 text detection (DB) and recognition (CTC), with reading order.
//!
//! Pre- and post-processing follow PaddleOCR's `DetResizeForTest`,
//! `DBPostProcess`, `RecResizeImg` and `CTCLabelDecode`, including its
//! habit of applying ImageNet means to BGR channels.
use super::{Model, Output, json_box, known_options, opt_str};
use crate::runtime::Session;
use crate::{
    intake,
    runtime::{self, Ctx, fail},
};
use enzimos_ai_ipc::{Capability, ErrorName, Failure, Job};
use image::{Rgb, RgbImage};
use ort::environment::Environment;
use serde_json::{Map, Value, json};
use std::os::fd::OwnedFd;

/// Longest side fed to the detector. Screenshots up to 1080p run at full
/// resolution; larger photos are scaled down.
const DET_MAX_SIDE: f32 = 1920.0;
/// Detector pixel budget after rounding the input to multiples of 32. Memory grows with area.
const DET_MAX_PIXELS: f32 = 1920.0 * 1088.0;
/// Shortest side fed to the detector (PaddleX `limit_side_len` 64, `min`).
const DET_MIN_SIDE: f32 = 64.0;
const DET_THRESH: f32 = 0.3;
const BOX_THRESH: f32 = 0.6;
const UNCLIP_RATIO: f32 = 1.5;
const MAX_CANDIDATES: usize = 1000;
const REC_HEIGHT: u32 = 48;
const REC_MIN_WIDTH: u32 = 320;
const REC_MAX_WIDTH: u32 = 3200;
const REC_BATCH: usize = 6;
const REC_DROP_SCORE: f32 = 0.5;
const SINGLE_CHAR_SCORE: f32 = 0.8;
const TWO_CHAR_SCORE: f32 = 0.6;
const DUPLICATE_IOU: f32 = 0.6;

/// Loaded OCR model.
pub struct Ocr {
    model: String,
    det: Session,
    rec: Session,
    /// Index 0 is the CTC blank; the last entry is the space.
    chars: Vec<String>,
}

/// Parses `PostProcess.character_dict` from a PaddleX `inference.yml`.
///
/// # Errors
/// No dictionary, or an entry that is not a single YAML scalar.
pub fn parse_dict(yaml: &[u8]) -> Result<Vec<String>, Failure> {
    let bad = || Failure::new(ErrorName::InvalidInput, "OCR dictionary");
    let text = std::str::from_utf8(yaml).map_err(|_| bad())?;
    let mut lines = text.lines().skip_while(|l| l.trim() != "character_dict:");
    lines.next().ok_or_else(bad)?;
    let mut out = Vec::new();
    for line in lines {
        let Some(item) = line.strip_prefix("  - ") else {
            break;
        };
        let value = if let Some(q) = item.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')) {
            q.replace("''", "'")
        } else if let Some(q) = item.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
            unescape_double(q).ok_or_else(bad)?
        } else {
            item.to_owned()
        };
        if value.is_empty() {
            return Err(bad());
        }
        out.push(value);
    }
    if out.is_empty() {
        return Err(bad());
    }
    Ok(out)
}

fn unescape_double(s: &str) -> Option<String> {
    let mut out = String::new();
    let mut it = s.chars();
    while let Some(c) = it.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match it.next()? {
            '\\' => out.push('\\'),
            '"' => out.push('"'),
            'n' => out.push('\n'),
            't' => out.push('\t'),
            'u' => {
                let hex: String = it.by_ref().take(4).collect();
                out.push(char::from_u32(u32::from_str_radix(&hex, 16).ok()?)?);
            }
            _ => return None,
        }
    }
    Some(out)
}

impl Ocr {
    /// Loads both sessions.
    ///
    /// # Errors
    /// Invalid model or dictionary.
    pub fn load(
        env: &Environment,
        model: &str,
        det: &[u8],
        rec: &[u8],
        dict: &[u8],
        threads: usize,
    ) -> Result<Self, Failure> {
        let mut chars = vec![String::new()];
        chars.extend(parse_dict(dict)?);
        chars.push(" ".into());
        Ok(Self {
            model: model.to_owned(),
            // Variable image sizes would let a large detector arena stay resident across requests.
            det: runtime::session_with(env, det, threads, true)?,
            rec: runtime::session(env, rec, threads)?,
            chars,
        })
    }
}

impl Model for Ocr {
    fn capability(&self) -> Capability {
        Capability::Ocr
    }

    fn run(&mut self, job: &Job, input: Option<OwnedFd>, ctx: &Ctx) -> Result<Output, Failure> {
        known_options(job, &["level", "languages"])?;
        let words = opt_str(job, "level", "lines", &["lines", "words"])? == "words";
        if let Some(langs) = job.options.get("languages") {
            let ok = langs
                .as_array()
                .is_some_and(|a| a.iter().all(|l| l.as_str() == Some("en")));
            if !ok {
                return Err(Failure::new(ErrorName::Unsupported, "language"));
            }
        }
        let (whole, frame) = super::image_full(job, input)?;
        let image = intake::to_rgb(&frame.crop(&whole));
        drop(whole);
        let boxes = self.detect(&image, ctx)?;
        ctx.check()?;
        let lines = self.recognize(&image, &boxes, ctx)?;
        let (text, blocks) = layout(denoise(lines));
        let mut out_lines = Vec::new();
        for (b, block) in blocks.iter().enumerate() {
            for line in block {
                let mut l = Map::new();
                l.insert("text".into(), line.text.clone().into());
                l.insert("box".into(), line.bbox.json());
                l.insert("confidence".into(), json!(round3(line.confidence)));
                l.insert("block".into(), json!(b));
                if words {
                    let w: Vec<Value> = line
                        .words
                        .iter()
                        .map(|w| {
                            json!({
                                "text": w.text,
                                "box": w.bbox.json(),
                                "confidence": round3(w.confidence),
                            })
                        })
                        .collect();
                    l.insert("words".into(), w.into());
                }
                out_lines.push(Value::Object(l));
            }
        }
        let mut lines = Value::from(out_lines);
        super::offset_boxes(&mut lines, &frame);
        let mut result = Map::new();
        result.insert("text".into(), text.into());
        result.insert("width".into(), frame.image_w.into());
        result.insert("height".into(), frame.image_h.into());
        result.insert("lines".into(), lines);
        result.insert("language".into(), "en".into());
        result.insert("model".into(), self.model.clone().into());
        Ok(Output {
            result,
            fds: Vec::new(),
        })
    }
}

fn round3(x: f32) -> f64 {
    (f64::from(x) * 1000.0).round() / 1000.0
}

/// An oriented rectangle in image coordinates. `w` runs along `angle`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RotRect {
    /// Center x.
    pub cx: f32,
    /// Center y.
    pub cy: f32,
    /// Extent along the text direction.
    pub w: f32,
    /// Extent across it.
    pub h: f32,
    /// Radians, in (-π/4, π/4].
    pub angle: f32,
}

impl RotRect {
    fn axes(&self) -> ((f32, f32), (f32, f32)) {
        let (s, c) = self.angle.sin_cos();
        ((c, s), (-s, c))
    }
    /// Maps a point in rectangle coordinates (`u` in 0..w, `v` in 0..h) to
    /// the image.
    fn map(&self, u: f32, v: f32) -> (f32, f32) {
        let (e1, e2) = self.axes();
        let (du, dv) = (u - self.w / 2.0, v - self.h / 2.0);
        (
            self.cx + du * e1.0 + dv * e2.0,
            self.cy + du * e1.1 + dv * e2.1,
        )
    }
    /// The axis-aligned box of the sub-rectangle `u0..u1` × `0..h`.
    fn span_bbox(&self, u0: f32, u1: f32, width: u32, height: u32) -> BBox {
        let pts = [
            self.map(u0, 0.0),
            self.map(u1, 0.0),
            self.map(u1, self.h),
            self.map(u0, self.h),
        ];
        BBox::of(&pts, width, height)
    }
}

/// An axis-aligned box in image pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BBox {
    /// Left.
    pub x0: i64,
    /// Top.
    pub y0: i64,
    /// Right (exclusive).
    pub x1: i64,
    /// Bottom (exclusive).
    pub y1: i64,
}

impl BBox {
    fn of(points: &[(f32, f32)], width: u32, height: u32) -> Self {
        let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
        for &(x, y) in points {
            x0 = x0.min(x);
            y0 = y0.min(y);
            x1 = x1.max(x);
            y1 = y1.max(y);
        }
        let clamp = |v: f32, max: u32| (v.round() as i64).clamp(0, i64::from(max));
        Self {
            x0: clamp(x0, width),
            y0: clamp(y0, height),
            x1: clamp(x1, width),
            y1: clamp(y1, height),
        }
    }
    fn json(&self) -> Value {
        json_box(self.x0, self.y0, self.x1 - self.x0, self.y1 - self.y0)
    }
    fn h(&self) -> i64 {
        self.y1 - self.y0
    }
    fn union(&self, o: &Self) -> Self {
        Self {
            x0: self.x0.min(o.x0),
            y0: self.y0.min(o.y0),
            x1: self.x1.max(o.x1),
            y1: self.y1.max(o.y1),
        }
    }
}

/// Convex hull (Andrew's monotone chain), counter-clockwise.
fn hull(mut pts: Vec<(f32, f32)>) -> Vec<(f32, f32)> {
    pts.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    pts.dedup();
    if pts.len() < 3 {
        return pts;
    }
    let cross = |o: (f32, f32), a: (f32, f32), b: (f32, f32)| {
        (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0)
    };
    let mut lower: Vec<(f32, f32)> = Vec::new();
    for &p in &pts {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0.0 {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper: Vec<(f32, f32)> = Vec::new();
    for &p in pts.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0.0 {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

/// Minimum-area enclosing rectangle of a point set (rotating calipers over
/// the hull edges), normalized so `w >= h` runs along the text direction
/// when the shape is wider than tall.
pub fn min_area_rect(points: Vec<(f32, f32)>) -> RotRect {
    let h = hull(points);
    let mut best: Option<(f32, RotRect)> = None;
    let n = h.len();
    for i in 0..n.max(1) {
        let (a, b) = (h[i % n.max(1)], h[(i + 1) % n.max(1)]);
        let mut ang = (b.1 - a.1).atan2(b.0 - a.0);
        if n < 2 {
            ang = 0.0;
        }
        let (s, c) = ang.sin_cos();
        let (mut umin, mut umax, mut vmin, mut vmax) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
        for &(x, y) in &h {
            let u = x * c + y * s;
            let v = -x * s + y * c;
            umin = umin.min(u);
            umax = umax.max(u);
            vmin = vmin.min(v);
            vmax = vmax.max(v);
        }
        let area = (umax - umin) * (vmax - vmin);
        if best.as_ref().is_none_or(|(a, _)| area < *a) {
            let (uc, vc) = ((umin + umax) / 2.0, (vmin + vmax) / 2.0);
            let rect = RotRect {
                cx: uc * c - vc * s,
                cy: uc * s + vc * c,
                w: umax - umin,
                h: vmax - vmin,
                angle: ang,
            };
            best = Some((area, rect));
        }
    }
    let mut r = best.map(|(_, r)| r).unwrap_or(RotRect {
        cx: 0.0,
        cy: 0.0,
        w: 0.0,
        h: 0.0,
        angle: 0.0,
    });
    // Normalize the angle into (-π/4, π/4], swapping extents as needed.
    use std::f32::consts::{FRAC_PI_2, FRAC_PI_4, PI};
    let mut a = r.angle;
    while a > PI / 2.0 {
        a -= PI;
    }
    while a <= -PI / 2.0 {
        a += PI;
    }
    if a > FRAC_PI_4 {
        a -= FRAC_PI_2;
        std::mem::swap(&mut r.w, &mut r.h);
    } else if a <= -FRAC_PI_4 {
        a += FRAC_PI_2;
        std::mem::swap(&mut r.w, &mut r.h);
    }
    r.angle = a;
    r
}

/// DB post-processing: probability map → oriented text boxes in map pixels.
pub fn db_boxes(prob: &[f32], w: usize, h: usize) -> Vec<RotRect> {
    let mut label = vec![0u32; w * h];
    let mut out = Vec::new();
    let mut next = 0u32;
    let mut stack = Vec::new();
    for start in 0..w * h {
        if prob[start] <= DET_THRESH || label[start] != 0 {
            continue;
        }
        next += 1;
        label[start] = next;
        stack.push(start);
        let mut points = Vec::new();
        let mut sum = 0f32;
        while let Some(i) = stack.pop() {
            let (x, y) = (i % w, i / w);
            sum += prob[i];
            // Pixel corners, so a one-pixel-high run still has area.
            points.extend([
                (x as f32, y as f32),
                (x as f32 + 1.0, y as f32),
                (x as f32, y as f32 + 1.0),
                (x as f32 + 1.0, y as f32 + 1.0),
            ]);
            for (dx, dy) in [
                (-1i64, -1i64),
                (0, -1),
                (1, -1),
                (-1, 0),
                (1, 0),
                (-1, 1),
                (0, 1),
                (1, 1),
            ] {
                let (nx, ny) = (x as i64 + dx, y as i64 + dy);
                if nx < 0 || ny < 0 || nx >= w as i64 || ny >= h as i64 {
                    continue;
                }
                let j = ny as usize * w + nx as usize;
                if label[j] == 0 && prob[j] > DET_THRESH {
                    label[j] = next;
                    stack.push(j);
                }
            }
        }
        let pixels = points.len() / 4;
        if pixels < 4 {
            continue;
        }
        let score = sum / pixels as f32;
        if score < BOX_THRESH {
            continue;
        }
        let rect = min_area_rect(points);
        if rect.w.min(rect.h) < 3.0 {
            continue;
        }
        // Unclip: offset the polygon outward by area * ratio / perimeter.
        let d = rect.w * rect.h * UNCLIP_RATIO / (2.0 * (rect.w + rect.h));
        let grown = RotRect {
            w: rect.w + 2.0 * d,
            h: rect.h + 2.0 * d,
            ..rect
        };
        if grown.w.min(grown.h) < 5.0 {
            continue;
        }
        out.push((score, grown));
        if out.len() >= MAX_CANDIDATES {
            break;
        }
    }
    out.into_iter().map(|(_, r)| r).collect()
}

/// Samples the rotated rectangle into an upright crop (bilinear).
fn crop(image: &RgbImage, r: &RotRect) -> RgbImage {
    let cw = r.w.round().max(1.0) as u32;
    let ch = r.h.round().max(1.0) as u32;
    let mut out = RgbImage::new(cw, ch);
    let (iw, ih) = (image.width() as i64, image.height() as i64);
    let get = |x: i64, y: i64| -> [f32; 3] {
        let p = image.get_pixel(x.clamp(0, iw - 1) as u32, y.clamp(0, ih - 1) as u32);
        [f32::from(p[0]), f32::from(p[1]), f32::from(p[2])]
    };
    for v in 0..ch {
        for u in 0..cw {
            let (x, y) = r.map(u as f32 + 0.5, v as f32 + 0.5);
            let (x, y) = (x - 0.5, y - 0.5);
            let (x0, y0) = (x.floor(), y.floor());
            let (fx, fy) = (x - x0, y - y0);
            let (x0, y0) = (x0 as i64, y0 as i64);
            let (a, b, c, d) = (
                get(x0, y0),
                get(x0 + 1, y0),
                get(x0, y0 + 1),
                get(x0 + 1, y0 + 1),
            );
            let mut px = [0u8; 3];
            for k in 0..3 {
                let top = a[k] * (1.0 - fx) + b[k] * fx;
                let bot = c[k] * (1.0 - fx) + d[k] * fx;
                px[k] = (top * (1.0 - fy) + bot * fy).round().clamp(0.0, 255.0) as u8;
            }
            out.put_pixel(u, v, Rgb(px));
        }
    }
    out
}

/// A recognized word.
#[derive(Debug, Clone)]
pub struct Word {
    text: String,
    bbox: BBox,
    confidence: f32,
}

/// A recognized line.
#[derive(Debug, Clone)]
pub struct Line {
    text: String,
    bbox: BBox,
    confidence: f32,
    words: Vec<Word>,
    /// Line height across the text direction, in pixels.
    height: f32,
}

impl Ocr {
    fn detect(&mut self, image: &RgbImage, ctx: &Ctx) -> Result<Vec<RotRect>, Failure> {
        let (w, h) = (image.width() as f32, image.height() as f32);
        let (rw, rh) = detector_size(image.width(), image.height());
        let resized = super::resize_rgb(image, rw, rh);
        // PaddleOCR feeds BGR with the ImageNet means in B, G, R order.
        let bgr = swap_rb(&resized);
        let data = super::nchw(&bgr, super::IMAGENET_MEAN, super::IMAGENET_STD);
        drop(bgr);
        let tensor = runtime::tensor_f32(&[1, 3, rh as usize, rw as usize], data)?;
        let outputs = ctx.run(&mut self.det, ort::inputs![tensor])?;
        let runtime::Tensor { shape, data: prob } = outputs
            .into_iter()
            .next()
            .ok_or_else(|| fail("detector output"))?;
        if shape.len() != 4 || shape[2] != i64::from(rh) || shape[3] != i64::from(rw) {
            return Err(fail("unexpected detector output shape"));
        }
        let (sx, sy) = (w / rw as f32, h / rh as f32);
        Ok(db_boxes(&prob, rw as usize, rh as usize)
            .into_iter()
            .map(|r| {
                // Scale back to image pixels. Non-uniform scaling of a rotated
                // rectangle is approximated per axis, which is exact for the
                // small aspect changes rounding to 32 introduces.
                let (s, c) = r.angle.sin_cos();
                let sw = ((c * sx).powi(2) + (s * sy).powi(2)).sqrt();
                let sh = ((s * sx).powi(2) + (c * sy).powi(2)).sqrt();
                RotRect {
                    cx: r.cx * sx,
                    cy: r.cy * sy,
                    w: r.w * sw,
                    h: r.h * sh,
                    angle: (s * sy).atan2(c * sx),
                }
            })
            .collect())
    }

    fn recognize(
        &mut self,
        image: &RgbImage,
        boxes: &[RotRect],
        ctx: &Ctx,
    ) -> Result<Vec<Line>, Failure> {
        // Crops, rotated upright; tall crops are read as rotated text.
        let mut crops: Vec<(RotRect, RgbImage)> = boxes
            .iter()
            .map(|r| {
                let mut r = *r;
                if r.h >= r.w * 1.5 {
                    r = RotRect {
                        w: r.h,
                        h: r.w,
                        angle: r.angle + std::f32::consts::FRAC_PI_2,
                        ..r
                    };
                }
                (r, crop(image, &r))
            })
            .collect();
        crops.sort_by(|a, b| {
            let ra = a.1.width() as f32 / a.1.height() as f32;
            let rb = b.1.width() as f32 / b.1.height() as f32;
            ra.partial_cmp(&rb).unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut lines = Vec::new();
        for batch in crops.chunks(REC_BATCH) {
            ctx.check()?;
            let max_ratio = batch
                .iter()
                .map(|(_, c)| c.width() as f32 / c.height() as f32)
                .fold(REC_MIN_WIDTH as f32 / REC_HEIGHT as f32, f32::max);
            let width = ((REC_HEIGHT as f32 * max_ratio).ceil() as u32).min(REC_MAX_WIDTH);
            let plane = (REC_HEIGHT * width) as usize;
            let mut data = vec![0f32; batch.len() * 3 * plane];
            let mut used = Vec::with_capacity(batch.len());
            for (n, (_, c)) in batch.iter().enumerate() {
                let rw = ((REC_HEIGHT as f32 * c.width() as f32 / c.height() as f32).ceil() as u32)
                    .clamp(1, width);
                used.push(rw);
                let resized = image::imageops::resize(
                    c,
                    rw,
                    REC_HEIGHT,
                    image::imageops::FilterType::Triangle,
                );
                for (x, y, px) in resized.enumerate_pixels() {
                    let i = (y * width + x) as usize;
                    // BGR, (x/255 - 0.5) / 0.5.
                    for (ch, value) in [px[2], px[1], px[0]].into_iter().enumerate() {
                        data[n * 3 * plane + ch * plane + i] = f32::from(value) / 127.5 - 1.0;
                    }
                }
            }
            let tensor =
                runtime::tensor_f32(&[batch.len(), 3, REC_HEIGHT as usize, width as usize], data)?;
            let outputs = ctx.run(&mut self.rec, ort::inputs![tensor])?;
            let runtime::Tensor { shape, data: probs } = outputs
                .into_iter()
                .next()
                .ok_or_else(|| fail("recognizer output"))?;
            if shape.len() != 3 || shape[0] != batch.len() as i64 {
                return Err(fail("unexpected recognizer output shape"));
            }
            let (t, c) = (shape[1] as usize, shape[2] as usize);
            if c != self.chars.len() {
                return Err(fail("recognizer and dictionary disagree"));
            }
            for (n, (rect, _)) in batch.iter().enumerate() {
                let seq = &probs[n * t * c..(n + 1) * t * c];
                let decoded = ctc_decode(seq, t, c);
                // Timestep → crop u coordinate.
                let px_per_step = width as f32 / t as f32;
                let to_u = |step: f32| step * px_per_step * rect.w / used[n] as f32;
                if let Some(line) = self.build_line(&decoded, rect, image, to_u) {
                    lines.push(line);
                }
            }
        }
        Ok(lines)
    }

    fn build_line(
        &self,
        decoded: &[(usize, usize, f32)],
        rect: &RotRect,
        image: &RgbImage,
        to_u: impl Fn(f32) -> f32,
    ) -> Option<Line> {
        let text: String = decoded
            .iter()
            .map(|&(_, k, _)| self.chars[k].as_str())
            .collect();
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return None;
        }
        let confidence = decoded.iter().map(|d| d.2).sum::<f32>() / decoded.len() as f32;
        if confidence < REC_DROP_SCORE {
            return None;
        }
        let (iw, ih) = (image.width(), image.height());
        // Words: runs of non-space characters.
        let mut words = Vec::new();
        let mut run: Vec<&(usize, usize, f32)> = Vec::new();
        let flush = |run: &mut Vec<&(usize, usize, f32)>, words: &mut Vec<Word>| {
            if run.is_empty() {
                return;
            }
            let text: String = run.iter().map(|d| self.chars[d.1].as_str()).collect();
            let u0 = to_u(run[0].0 as f32).clamp(0.0, rect.w);
            let u1 = to_u(run[run.len() - 1].0 as f32 + 1.0).clamp(0.0, rect.w);
            let confidence = run.iter().map(|d| d.2).sum::<f32>() / run.len() as f32;
            words.push(Word {
                text,
                bbox: rect.span_bbox(u0, u1.max(u0 + 1.0), iw, ih),
                confidence,
            });
            run.clear();
        };
        for d in decoded {
            if self.chars[d.1] == " " {
                flush(&mut run, &mut words);
            } else {
                run.push(d);
            }
        }
        flush(&mut run, &mut words);
        Some(Line {
            text: trimmed.to_owned(),
            bbox: rect.span_bbox(0.0, rect.w, iw, ih),
            confidence,
            words,
            height: rect.h,
        })
    }
}

/// The detector's input size: within [`DET_MAX_SIDE`] and
/// [`DET_MAX_PIXELS`], at least [`DET_MIN_SIDE`], in multiples of 32.
fn detector_size(width: u32, height: u32) -> (u32, u32) {
    let (w, h) = (width as f32, height as f32);
    let mut ratio = (DET_MAX_SIDE / w.max(h))
        .min((DET_MAX_PIXELS / (w * h)).sqrt())
        .min(1.0);
    if w.min(h) * ratio < DET_MIN_SIDE {
        ratio = DET_MIN_SIDE / w.min(h);
    }
    let round32 = |v: f32| (((v / 32.0).round() as u32).max(1) * 32).min(4000);
    (round32(w * ratio), round32(h * ratio))
}

fn swap_rb(image: &RgbImage) -> RgbImage {
    let mut out = image.clone();
    for px in out.pixels_mut() {
        px.0.swap(0, 2);
    }
    out
}

/// Greedy CTC decoding: (timestep, class, probability) of each emitted
/// character.
pub fn ctc_decode(seq: &[f32], t: usize, c: usize) -> Vec<(usize, usize, f32)> {
    let mut out = Vec::new();
    let mut prev = 0usize;
    for step in 0..t {
        let row = &seq[step * c..(step + 1) * c];
        let (k, p) =
            row.iter().enumerate().fold(
                (0, f32::MIN),
                |acc, (i, &v)| if v > acc.1 { (i, v) } else { acc },
            );
        if k != 0 && k != prev {
            out.push((step, k, p));
        }
        prev = k;
    }
    out
}

fn denoise(mut lines: Vec<Line>) -> Vec<Line> {
    lines.retain(|line| {
        let alnum = line.text.chars().filter(|c| c.is_alphanumeric()).count();
        match alnum {
            0 | 1 => line.confidence >= SINGLE_CHAR_SCORE,
            2 => line.confidence >= TWO_CHAR_SCORE,
            _ => true,
        }
    });
    lines.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
    let mut kept: Vec<Line> = Vec::with_capacity(lines.len());
    for line in lines {
        if let Some(duplicate) = kept
            .iter_mut()
            .find(|other| iou(&other.bbox, &line.bbox) >= DUPLICATE_IOU)
        {
            duplicate.bbox.x0 = duplicate.bbox.x0.min(line.bbox.x0);
            duplicate.bbox.y0 = duplicate.bbox.y0.min(line.bbox.y0);
            duplicate.bbox.x1 = duplicate.bbox.x1.max(line.bbox.x1);
            duplicate.bbox.y1 = duplicate.bbox.y1.max(line.bbox.y1);
        } else {
            kept.push(line);
        }
    }
    kept
}

fn iou(a: &BBox, b: &BBox) -> f32 {
    let area = |r: &BBox| ((r.x1 - r.x0).max(0) * (r.y1 - r.y0).max(0)) as f32;
    let inter = BBox {
        x0: a.x0.max(b.x0),
        y0: a.y0.max(b.y0),
        x1: a.x1.min(b.x1),
        y1: a.y1.min(b.y1),
    };
    let i = area(&inter);
    let union = area(a) + area(b) - i;
    if union > 0.0 { i / union } else { 0.0 }
}

/// Groups lines into blocks and orders them for reading; returns the text
/// (lines joined by `\n`, blocks by `\n\n`) and the ordered blocks.
pub fn layout(mut lines: Vec<Line>) -> (String, Vec<Vec<Line>>) {
    // Join fragments on the same row that sit close together, left to right
    // so that each fragment extends a row at its right end. A fragment with a
    // higher top (a capital or ascender) must not start a row of its own.
    lines.sort_by_key(|l| (l.bbox.x0, l.bbox.y0));
    let mut rows: Vec<Line> = Vec::new();
    for line in lines {
        let h = line.height.max(1.0);
        let joined = rows
            .iter_mut()
            .filter_map(|r| {
                let overlap = (r.bbox.y1.min(line.bbox.y1) - r.bbox.y0.max(line.bbox.y0)) as f32;
                let min_h = r.bbox.h().min(line.bbox.h()).max(1) as f32;
                let gap = (line.bbox.x0 - r.bbox.x1) as f32;
                // Detector boxes are padded, so neighbours on a row can
                // overlap a little; a fragment mostly inside another is not
                // its neighbour.
                let min_w = (r.bbox.x1 - r.bbox.x0)
                    .min(line.bbox.x1 - line.bbox.x0)
                    .max(1) as f32;
                (overlap > 0.6 * min_h && gap < 1.2 * h && -gap < 0.5 * min_w)
                    .then_some((gap.abs(), r))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, r)| r);
        match joined {
            Some(r) => {
                let n = r.words.len().max(1) as f32;
                let m = line.words.len().max(1) as f32;
                r.confidence = (r.confidence * n + line.confidence * m) / (n + m);
                r.height = r.height.max(line.height);
                r.bbox = r.bbox.union(&line.bbox);
                r.text = format!("{} {}", r.text, line.text);
                r.words.extend(line.words);
            }
            None => rows.push(line),
        }
    }
    rows.sort_by_key(|r| (r.bbox.y0, r.bbox.x0));
    // Chain rows into paragraphs: the next row starts just below and
    // overlaps horizontally with similar height.
    let mut blocks: Vec<Vec<Line>> = Vec::new();
    for row in rows {
        let h = row.height.max(1.0);
        let target = blocks
            .iter_mut()
            .filter_map(|b| {
                let last = b.last()?;
                let gap = (row.bbox.y0 - last.bbox.y1) as f32;
                let overlap = row.bbox.x1.min(last.bbox.x1) - row.bbox.x0.max(last.bbox.x0);
                let ratio = row.height.max(last.height) / row.height.min(last.height).max(1.0);
                (gap > -0.4 * h && gap < 1.0 * h && overlap > 0 && ratio < 1.6).then_some((gap, b))
            })
            .min_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        match target {
            Some((_, b)) => b.push(row),
            None => blocks.push(vec![row]),
        }
    }
    let boxes: Vec<BBox> = blocks
        .iter()
        .map(|b| {
            b.iter()
                .skip(1)
                .fold(b[0].bbox, |acc, l| acc.union(&l.bbox))
        })
        .collect();
    let mut order = Vec::new();
    xy_cut((0..blocks.len()).collect(), &boxes, &mut order);
    let mut slots: Vec<Option<Vec<Line>>> = blocks.into_iter().map(Some).collect();
    let ordered: Vec<Vec<Line>> = order.into_iter().filter_map(|i| slots[i].take()).collect();
    let text = ordered
        .iter()
        .map(|b| {
            b.iter()
                .map(|l| l.text.as_str())
                .collect::<Vec<_>>()
                .join("\n")
        })
        .collect::<Vec<_>>()
        .join("\n\n");
    (text, ordered)
}

/// Recursive XY-cut: split by horizontal gaps (top to bottom) first, then
/// by vertical gaps (left to right).
fn xy_cut(items: Vec<usize>, boxes: &[BBox], out: &mut Vec<usize>) {
    if items.len() <= 1 {
        out.extend(items);
        return;
    }
    for horizontal in [true, false] {
        let span = |i: usize| {
            let b = boxes[i];
            if horizontal {
                (b.y0, b.y1)
            } else {
                (b.x0, b.x1)
            }
        };
        let mut sorted = items.clone();
        sorted.sort_by_key(|&i| span(i));
        let mut groups: Vec<Vec<usize>> = Vec::new();
        let mut end = i64::MIN;
        for i in sorted {
            let (s, e) = span(i);
            if groups.is_empty() || s >= end {
                groups.push(vec![i]);
            } else if let Some(g) = groups.last_mut() {
                g.push(i);
            }
            end = end.max(e);
        }
        if groups.len() > 1 {
            for g in groups {
                xy_cut(g, boxes, out);
            }
            return;
        }
    }
    let mut rest = items;
    rest.sort_by_key(|&i| (boxes[i].y0, boxes[i].x0));
    out.extend(rest);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detector_input_area_is_bounded() {
        assert_eq!(detector_size(1920, 1080), (1920, 1088));
        assert_eq!(detector_size(1280, 800), (1280, 800));
        for (w, h) in [
            (1600, 1200),
            (1546, 1213),
            (3000, 2000),
            (4032, 3024),
            (3024, 4032),
            (8000, 8000),
        ] {
            let (rw, rh) = detector_size(w, h);
            assert!(rw * rh <= 1920 * 1088 + 32 * 1920, "{w}x{h} -> {rw}x{rh}");
            assert!(rw * rh >= 1_800_000, "{w}x{h} -> {rw}x{rh}");
        }
        assert_eq!(detector_size(2000, 20).1, 64);
    }

    #[test]
    fn dict_parsing() {
        let yaml = b"PostProcess:\n  name: CTCLabelDecode\n  character_dict:\n  - '0'\n  - A\n  - ''''\n  - \"\\u00e9\"\nOther: 1\n";
        assert_eq!(
            parse_dict(yaml).expect("dict"),
            vec!["0", "A", "'", "\u{e9}"]
        );
        assert!(parse_dict(b"nothing").is_err());
    }

    #[test]
    fn min_rect_of_rotated_points() {
        let r = min_area_rect(vec![(0.0, 0.0), (10.0, 0.0), (10.0, 2.0), (0.0, 2.0)]);
        assert!(
            (r.w - 10.0).abs() < 1e-3 && (r.h - 2.0).abs() < 1e-3,
            "{r:?}"
        );
        assert!(r.angle.abs() < 1e-3);
        // A 20 x 4 box rotated by 30 degrees.
        let (s, c) = 30f32.to_radians().sin_cos();
        let pts: Vec<_> = [(0.0, 0.0), (20.0, 0.0), (20.0, 4.0), (0.0, 4.0)]
            .iter()
            .map(|&(x, y): &(f32, f32)| (x * c - y * s + 50.0, x * s + y * c + 50.0))
            .collect();
        let r = min_area_rect(pts);
        assert!(
            (r.w - 20.0).abs() < 1e-2 && (r.h - 4.0).abs() < 1e-2,
            "{r:?}"
        );
        assert!((r.angle - 30f32.to_radians()).abs() < 1e-3, "{r:?}");
    }

    #[test]
    fn db_finds_two_lines() {
        let (w, h) = (64, 32);
        let mut prob = vec![0f32; w * h];
        for y in 4..10 {
            for x in 4..40 {
                prob[y * w + x] = 0.9;
            }
        }
        for y in 20..26 {
            for x in 10..60 {
                prob[y * w + x] = 0.8;
            }
        }
        let boxes = db_boxes(&prob, w, h);
        assert_eq!(boxes.len(), 2, "{boxes:?}");
        assert!(boxes.iter().all(|b| b.w > b.h));
    }

    #[test]
    fn ctc_collapses_repeats_and_blanks() {
        // classes: 0 blank, 1 'a', 2 'b'
        let seq = [
            0.1, 0.8, 0.1, //
            0.1, 0.8, 0.1, //
            0.9, 0.05, 0.05, //
            0.1, 0.7, 0.2, //
            0.1, 0.1, 0.8,
        ];
        let d = ctc_decode(&seq, 5, 3);
        assert_eq!(d.iter().map(|x| x.1).collect::<Vec<_>>(), vec![1, 1, 2]);
    }

    fn line(text: &str, x0: i64, y0: i64, x1: i64, y1: i64) -> Line {
        Line {
            text: text.into(),
            bbox: BBox { x0, y0, x1, y1 },
            confidence: 0.9,
            words: Vec::new(),
            height: (y1 - y0) as f32,
        }
    }

    #[test]
    fn short_low_confidence_lines_and_duplicates_are_dropped() {
        let scored = |text: &str, confidence: f32, x0, y0, x1, y1| Line {
            confidence,
            ..line(text, x0, y0, x1, y1)
        };
        let lines = vec![
            scored("2", 0.63, 600, 500, 630, 530),
            scored("e  o", 0.51, 0, 300, 380, 530),
            scored("5", 0.95, 10, 10, 30, 40),
            scored("OK", 0.7, 100, 10, 140, 40),
            scored("EXIT", 0.55, 200, 10, 260, 40),
            scored("PLATE OF DIPS", 0.88, 1000, 200, 1300, 260),
            scored("PLATEOF DIPS", 0.7, 1005, 205, 1290, 262),
            scored("ICED COFFEE", 0.66, 1000, 250, 1250, 310),
        ];
        let result = denoise(lines);
        let mut text: Vec<_> = result.iter().map(|line| line.text.as_str()).collect();
        text.sort();
        assert_eq!(text, ["5", "EXIT", "ICED COFFEE", "OK", "PLATE OF DIPS"]);
        let merged = result.iter().find(|line| line.text == "PLATE OF DIPS");
        assert_eq!(merged.map(|line| line.bbox.y1), Some(262));
    }

    #[test]
    fn two_columns_read_column_by_column() {
        let lines = vec![
            line("left one", 0, 0, 100, 20),
            line("right one", 300, 0, 400, 20),
            line("left two", 0, 25, 90, 45),
            line("right two", 300, 25, 390, 45),
            line("footer", 0, 200, 400, 220),
        ];
        let (text, blocks) = layout(lines);
        assert_eq!(blocks.len(), 3);
        assert_eq!(text, "left one\nleft two\n\nright one\nright two\n\nfooter");
    }

    #[test]
    fn same_row_fragments_join() {
        let (text, _) = layout(vec![
            line("Name:", 0, 0, 50, 20),
            line("John", 60, 1, 100, 21),
        ]);
        assert_eq!(text, "Name: John");
    }

    #[test]
    fn higher_fragment_joins_a_row_built_from_pieces() {
        // A sign photo: "Sale" starts higher than "Garden", and "Center"
        // only reaches "Sale" once it has joined "Garden".
        let heights = [195.0, 194.0, 192.0, 280.0, 245.0];
        let lines = [
            line("Sale", 2691, 1128, 3211, 1324),
            line("Garden", 935, 1129, 1793, 1323),
            line("Center", 1839, 1129, 2649, 1328),
            line("daily 9 to 6", 1569, 1509, 2970, 1829),
            line("Open", 924, 1552, 1579, 1805),
        ];
        // Heights across the text, as the detector measures them.
        let lines = lines
            .into_iter()
            .zip(heights)
            .map(|(line, height)| Line { height, ..line })
            .collect();
        let (text, blocks) = layout(lines);
        assert_eq!(text, "Garden Center Sale\nOpen daily 9 to 6");
        assert_eq!(blocks.len(), 1);
    }

    #[test]
    fn padded_neighbours_on_a_row_join() {
        // Boxes from a cropped terminal: each row's fragments overlap by
        // about half a line height.
        let (text, blocks) = layout(vec![
            line("w screenshot tool can read text.", 0, 206, 332, 226),
            line("Choose an area,", 322, 206, 478, 227),
            line("rag", 0, 229, 35, 247),
            line("across the words you need", 28, 227, 468, 247),
            line("hing runs on this device.", 0, 247, 461, 268),
        ]);
        assert_eq!(blocks.len(), 1);
        assert_eq!(
            text,
            "w screenshot tool can read text. Choose an area,\nrag across the words you need\nhing runs on this device."
        );
    }

    #[test]
    fn taller_fragment_on_the_right_keeps_word_order() {
        // "Sale" has a capital and an ascender, so its box starts higher.
        let (text, blocks) = layout(vec![
            line("Garden Center", 100, 104, 640, 160),
            line("Sale", 670, 96, 860, 160),
            line("Open", 100, 200, 300, 264),
            line("daily 9 to 6", 330, 204, 760, 264),
        ]);
        assert_eq!(text, "Garden Center Sale\nOpen daily 9 to 6");
        assert_eq!(blocks.len(), 1);
    }
}
