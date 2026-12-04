// SPDX-License-Identifier: MIT
//! Salient-subject matting for background removal (IS-Net general use or
//! U²-Net-p, preprocessed like rembg): a full-size alpha matte, an RGBA
//! cutout and the subject box.
use super::{IMAGENET_MEAN, IMAGENET_STD, Model, Output, json_box, known_options, opt_str};
use crate::runtime::Session;
use crate::runtime::{self, Ctx, fail};
use enzimos_ai_ipc::{Capability, ErrorName, Failure, Job};
use image::{GrayImage, ImageEncoder, RgbaImage};
use ort::environment::Environment;
use serde_json::{Map, Value};
use std::os::fd::OwnedFd;

/// Matting model family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// IS-Net (DIS) general use: 1024², mean-only normalization.
    IsNet,
    /// U²-Net-p: 320², ImageNet normalization.
    U2Net,
}

impl Kind {
    fn size(self) -> u32 {
        match self {
            Self::IsNet => 1024,
            Self::U2Net => 320,
        }
    }
}

/// Loaded matting model.
pub struct Matte {
    model: String,
    kind: Kind,
    session: Session,
}

impl Matte {
    /// Loads the model.
    ///
    /// # Errors
    /// Invalid model.
    pub fn load(
        env: &Environment,
        model: &str,
        onnx: &[u8],
        kind: Kind,
        threads: usize,
    ) -> Result<Self, Failure> {
        let mut session = runtime::session_with(env, onnx, threads, true)?;
        if session.inputs().len() != 1 || session.outputs().is_empty() {
            return Err(Failure::new(
                ErrorName::InvalidInput,
                "unexpected matting signature",
            ));
        }
        session.keep_first_output();
        Ok(Self {
            model: model.to_owned(),
            kind,
            session,
        })
    }

    /// The matte at model resolution, 0..1.
    fn matte(&mut self, image: &RgbaImage, ctx: &Ctx) -> Result<Vec<f32>, Failure> {
        let size = self.kind.size();
        let rgb = crate::intake::to_rgb(image);
        let resized = super::resize_rgb(&rgb, size, size);
        drop(rgb);
        // rembg: divide by the image maximum, then subtract the ImageNet
        // mean; U²-Net also divides by the ImageNet std.
        let std = match self.kind {
            Kind::IsNet => [1.0; 3],
            Kind::U2Net => IMAGENET_STD,
        };
        let max = resized
            .pixels()
            .flat_map(|p| p.0)
            .max()
            .unwrap_or(255)
            .max(1);
        let scale = 255.0 / f32::from(max);
        let mut data = super::nchw(&resized, [0.0; 3], [1.0; 3]);
        let plane = (size * size) as usize;
        for (i, v) in data.iter_mut().enumerate() {
            let c = i / plane;
            *v = (*v * scale - IMAGENET_MEAN[c]) / std[c];
        }
        let tensor = runtime::tensor_f32(&[1, 3, size as usize, size as usize], data)?;
        let out = ctx
            .run(&mut self.session, ort::inputs![tensor])?
            .into_iter()
            .next()
            .ok_or_else(|| fail("matting output"))?;
        if out.data.len() != (size * size) as usize {
            return Err(fail("unexpected matting output shape"));
        }
        // Both output a probability map; rembg stretches it to 0..1.
        let (lo, hi) = out
            .data
            .iter()
            .fold((f32::MAX, f32::MIN), |(lo, hi), &x| (lo.min(x), hi.max(x)));
        let span = (hi - lo).max(1e-6);
        Ok(out.data.iter().map(|&x| (x - lo) / span).collect())
    }
}

fn png(encode: impl FnOnce(&mut Vec<u8>) -> image::ImageResult<()>) -> Result<Vec<u8>, Failure> {
    let mut out = Vec::new();
    encode(&mut out).map_err(|_| fail("PNG encoding"))?;
    Ok(out)
}

fn encoder(out: &mut Vec<u8>) -> image::codecs::png::PngEncoder<&mut Vec<u8>> {
    image::codecs::png::PngEncoder::new_with_quality(
        out,
        image::codecs::png::CompressionType::Fast,
        image::codecs::png::FilterType::Adaptive,
    )
}

impl Model for Matte {
    fn capability(&self) -> Capability {
        Capability::RemoveBackground
    }

    fn run(&mut self, job: &Job, input: Option<OwnedFd>, ctx: &Ctx) -> Result<Output, Failure> {
        known_options(job, &["output", "crop"])?;
        let output = opt_str(job, "output", "cutout", &["cutout", "mask", "both"])?;
        let crop = match job.options.get("crop") {
            None => false,
            Some(v) => v
                .as_bool()
                .ok_or_else(|| Failure::new(ErrorName::InvalidInput, "crop must be b"))?,
        };
        // The matte is computed on the region; outputs cover the whole
        // image, transparent outside the region.
        let (image, frame) = super::image_full(job, input)?;
        let (w, h) = (image.width(), image.height());
        let small = self.matte(&frame.crop(&image), ctx)?;
        ctx.check()?;
        let size = self.kind.size();
        let small = GrayImage::from_raw(
            size,
            size,
            small
                .iter()
                .map(|&a| (a * 255.0).round().clamp(0.0, 255.0) as u8)
                .collect(),
        )
        .ok_or_else(|| fail("matte"))?;
        let region_mask = image::imageops::resize(
            &small,
            frame.w,
            frame.h,
            image::imageops::FilterType::Triangle,
        );
        let mask = if (frame.w, frame.h) == (w, h) {
            region_mask
        } else {
            let mut full = GrayImage::new(w, h);
            image::imageops::replace(
                &mut full,
                &region_mask,
                i64::from(frame.x),
                i64::from(frame.y),
            );
            full
        };
        let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0u32, 0u32);
        for (x, y, p) in mask.enumerate_pixels() {
            if p[0] >= 128 {
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x + 1);
                y1 = y1.max(y + 1);
            }
        }
        let found = x1 > x0 && y1 > y0;
        let bbox = if found {
            json_box(
                i64::from(x0),
                i64::from(y0),
                i64::from(x1 - x0),
                i64::from(y1 - y0),
            )
        } else {
            json_box(0, 0, 0, 0)
        };
        let mut result = Map::new();
        let mut fds = Vec::new();
        if output == "cutout" || output == "both" {
            let mut cut = image;
            for (px, a) in cut.pixels_mut().zip(mask.pixels()) {
                px[3] = ((u16::from(px[3]) * u16::from(a[0])) / 255) as u8;
            }
            let cut = if crop && found {
                image::imageops::crop_imm(&cut, x0, y0, x1 - x0, y1 - y0).to_image()
            } else {
                cut
            };
            let bytes = png(|out| {
                encoder(out).write_image(
                    cut.as_raw(),
                    cut.width(),
                    cut.height(),
                    image::ExtendedColorType::Rgba8,
                )
            })?;
            result.insert("cutout".into(), Value::from(fds.len()));
            fds.push(runtime::sealed_memfd("cutout", &bytes)?);
        }
        if output == "mask" || output == "both" {
            let bytes = png(|out| {
                encoder(out).write_image(mask.as_raw(), w, h, image::ExtendedColorType::L8)
            })?;
            result.insert("mask".into(), Value::from(fds.len()));
            fds.push(runtime::sealed_memfd("mask", &bytes)?);
        }
        result.insert("box".into(), bbox);
        result.insert("width".into(), w.into());
        result.insert("height".into(), h.into());
        result.insert("model".into(), self.model.clone().into());
        Ok(Output { result, fds })
    }
}
