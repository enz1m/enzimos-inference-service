// SPDX-License-Identifier: MIT
//! Bounded decoding of job inputs. Runs only inside the confined worker.
//!
//! Images: PNG, JPEG and WebP through the `image` crate, or raw RGBA/BGRA.
//! The header is parsed and its dimensions checked against [`Limits`]
//! before any pixel buffer is allocated. Audio: PCM WAV through a minimal
//! RIFF parser with the same up-front checks.
use enzimos_ai_ipc::{ErrorName, Failure, Input};
use image::{DynamicImage, ImageDecoder, ImageFormat, ImageReader, RgbImage, RgbaImage};
use serde_json::{Map, Value};
use std::io::Cursor;

/// Input limits from API.md "Limits".
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    /// Encoded image bytes.
    pub max_encoded_bytes: u64,
    /// Raw image bytes (`stride * height`).
    pub max_raw_bytes: u64,
    /// Decoded pixels.
    pub max_pixels: u64,
    /// Longest side.
    pub max_side: u32,
    /// Audio length.
    pub max_audio_seconds: u32,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_encoded_bytes: 32 << 20,
            max_raw_bytes: 160 << 20,
            max_pixels: 40_000_000,
            max_side: 16_384,
            max_audio_seconds: 600,
        }
    }
}

fn invalid(message: impl Into<String>) -> Failure {
    Failure::new(ErrorName::InvalidInput, message)
}
fn too_large(message: impl Into<String>) -> Failure {
    Failure::new(ErrorName::TooLarge, message)
}

/// Checks decoded dimensions.
///
/// # Errors
/// `InvalidInput` for an empty image, `TooLarge` over a limit.
pub fn check_dimensions(width: u32, height: u32, limits: &Limits) -> Result<(), Failure> {
    if width == 0 || height == 0 {
        return Err(invalid("empty image"));
    }
    if width > limits.max_side || height > limits.max_side {
        return Err(too_large("image side over max_side"));
    }
    if u64::from(width) * u64::from(height) > limits.max_pixels {
        return Err(too_large("image over max_pixels"));
    }
    Ok(())
}

/// Where a `region` sits in the whole (oriented) image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Frame {
    /// Region left edge in image pixels.
    pub x: u32,
    /// Region top edge in image pixels.
    pub y: u32,
    /// Region width.
    pub w: u32,
    /// Region height.
    pub h: u32,
    /// Whole image width.
    pub image_w: u32,
    /// Whole image height.
    pub image_h: u32,
}

impl Frame {
    /// The region cut out of the whole image.
    pub fn crop(&self, image: &RgbaImage) -> RgbaImage {
        if (self.x, self.y, self.w, self.h) == (0, 0, image.width(), image.height()) {
            return image.clone();
        }
        image::imageops::crop_imm(image, self.x, self.y, self.w, self.h).to_image()
    }
}

/// Decodes an image job input into the whole RGBA8 image (EXIF orientation
/// applied) and the `region` frame within it.
///
/// # Errors
/// `InvalidInput`, `TooLarge` or `Unsupported` per API.md.
pub fn decode_full(
    bytes: &[u8],
    input: &Input,
    options: &Map<String, Value>,
    limits: &Limits,
) -> Result<(RgbaImage, Frame), Failure> {
    let image = match input.format.as_str() {
        "encoded" => decode_encoded(bytes, limits)?,
        "rgba8" | "bgra8" => decode_raw(bytes, input, limits)?,
        _ => return Err(Failure::new(ErrorName::Unsupported, "unknown image format")),
    };
    let frame = region(&image, options)?;
    Ok((image, frame))
}

/// Decodes an image job input into RGBA8, applying EXIF orientation and the
/// `region` option.
///
/// # Errors
/// `InvalidInput`, `TooLarge` or `Unsupported` per API.md.
pub fn decode_image(
    bytes: &[u8],
    input: &Input,
    options: &Map<String, Value>,
    limits: &Limits,
) -> Result<RgbaImage, Failure> {
    let (image, frame) = decode_full(bytes, input, options, limits)?;
    Ok(frame.crop(&image))
}

fn decode_encoded(bytes: &[u8], limits: &Limits) -> Result<RgbaImage, Failure> {
    if bytes.len() as u64 > limits.max_encoded_bytes {
        return Err(too_large("encoded image over max_encoded_bytes"));
    }
    let reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|_| invalid("unreadable image"))?;
    match reader.format() {
        Some(ImageFormat::Png | ImageFormat::Jpeg | ImageFormat::WebP) => {}
        Some(_) => return Err(Failure::new(ErrorName::Unsupported, "image format")),
        None => return Err(invalid("not an image")),
    }
    let mut reader = reader;
    let mut header_limits = image::Limits::default();
    header_limits.max_image_width = Some(limits.max_side);
    header_limits.max_image_height = Some(limits.max_side);
    reader.limits(header_limits);
    let mut decoder = reader.into_decoder().map_err(|e| match e {
        image::ImageError::Limits(_) => too_large("image over decoder limits"),
        _ => invalid("bad image header"),
    })?;
    let (width, height) = decoder.dimensions();
    check_dimensions(width, height, limits)?;
    // Allow the RGBA8 result plus one same-size intermediate (16-bit or
    // palette expansion), and refuse anything the decoder thinks is larger.
    let mut decoder_limits = image::Limits::default();
    decoder_limits.max_image_width = Some(limits.max_side);
    decoder_limits.max_image_height = Some(limits.max_side);
    decoder_limits.max_alloc = Some(u64::from(width) * u64::from(height) * 16 + (16 << 20));
    decoder
        .set_limits(decoder_limits)
        .map_err(|_| too_large("image over decoder limits"))?;
    let orientation = decoder
        .orientation()
        .unwrap_or(image::metadata::Orientation::NoTransforms);
    let mut image = DynamicImage::from_decoder(decoder).map_err(|e| match e {
        image::ImageError::Limits(_) => too_large("image over decoder limits"),
        _ => invalid("undecodable image"),
    })?;
    image.apply_orientation(orientation);
    Ok(image.into_rgba8())
}

fn decode_raw(bytes: &[u8], input: &Input, limits: &Limits) -> Result<RgbaImage, Failure> {
    let (Some(width), Some(height), Some(stride)) = (input.width, input.height, input.stride)
    else {
        return Err(invalid("raw image needs width, height and stride"));
    };
    check_dimensions(width, height, limits)?;
    let row = u64::from(width) * 4;
    if u64::from(stride) < row {
        return Err(invalid("stride below width*4"));
    }
    let need = u64::from(stride) * u64::from(height);
    if need > limits.max_raw_bytes {
        return Err(too_large("raw image over limit"));
    }
    if (bytes.len() as u64) < need {
        return Err(invalid("raw image shorter than stride*height"));
    }
    let bgra = input.format == "bgra8";
    let mut out = Vec::with_capacity((row * u64::from(height)) as usize);
    for y in 0..height as usize {
        let start = y * stride as usize;
        let line = &bytes[start..start + row as usize];
        if bgra {
            for px in line.chunks_exact(4) {
                out.extend_from_slice(&[px[2], px[1], px[0], px[3]]);
            }
        } else {
            out.extend_from_slice(line);
        }
    }
    RgbaImage::from_raw(width, height, out).ok_or_else(|| invalid("raw image"))
}

/// Resolves the `region` option (`[x, y, w, h]` in image pixels).
fn region(image: &RgbaImage, options: &Map<String, Value>) -> Result<Frame, Failure> {
    let whole = Frame {
        x: 0,
        y: 0,
        w: image.width(),
        h: image.height(),
        image_w: image.width(),
        image_h: image.height(),
    };
    let Some(region) = options.get("region") else {
        return Ok(whole);
    };
    let r = region
        .as_array()
        .filter(|a| a.len() == 4)
        .and_then(|a| a.iter().map(Value::as_i64).collect::<Option<Vec<_>>>())
        .ok_or_else(|| invalid("region must be (iiii)"))?;
    let (x, y, w, h) = (r[0], r[1], r[2], r[3]);
    let (iw, ih) = (i64::from(image.width()), i64::from(image.height()));
    if x < 0 || y < 0 || w <= 0 || h <= 0 || x + w > iw || y + h > ih {
        return Err(invalid("region outside the image"));
    }
    Ok(Frame {
        x: x as u32,
        y: y as u32,
        w: w as u32,
        h: h as u32,
        ..whole
    })
}

/// Drops alpha (composited over white so transparent screenshots read
/// like they display).
pub fn to_rgb(image: &RgbaImage) -> RgbImage {
    let mut out = RgbImage::new(image.width(), image.height());
    for (dst, src) in out.pixels_mut().zip(image.pixels()) {
        let a = u16::from(src[3]);
        let blend = |c: u8| ((u16::from(c) * a + 255 * (255 - a)) / 255) as u8;
        dst.0 = [blend(src[0]), blend(src[1]), blend(src[2])];
    }
    out
}

/// Decoded PCM audio.
#[derive(Debug, Clone, PartialEq)]
pub struct Audio {
    /// Samples per second.
    pub sample_rate: u32,
    /// Mono samples (stereo is averaged).
    pub samples: Vec<i16>,
}

const WAV_RATES: [u32; 7] = [8000, 16000, 22050, 24000, 32000, 44100, 48000];

/// Parses a PCM s16le WAV (mono or stereo) with the rates API.md accepts.
///
/// # Errors
/// `InvalidInput` for malformed files, `Unsupported` for other encodings,
/// `TooLarge` when longer than `max_audio_seconds`.
pub fn decode_wav(bytes: &[u8], limits: &Limits) -> Result<Audio, Failure> {
    let u32_at = |b: &[u8], at: usize| -> Option<u32> {
        b.get(at..at + 4)
            .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    };
    let u16_at = |b: &[u8], at: usize| -> Option<u16> {
        b.get(at..at + 2).map(|s| u16::from_le_bytes([s[0], s[1]]))
    };
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(invalid("not a WAV file"));
    }
    let mut at = 12usize;
    let mut format: Option<(u16, u16, u32, u16)> = None;
    while at + 8 <= bytes.len() {
        let id = &bytes[at..at + 4];
        let len = u32_at(bytes, at + 4).ok_or_else(|| invalid("chunk"))? as usize;
        let body = at + 8;
        let end = body
            .checked_add(len)
            .filter(|&e| e <= bytes.len())
            .ok_or_else(|| invalid("chunk past end of file"))?;
        match id {
            b"fmt " => {
                if len < 16 {
                    return Err(invalid("short fmt chunk"));
                }
                let tag = u16_at(bytes, body).ok_or_else(|| invalid("fmt"))?;
                let channels = u16_at(bytes, body + 2).ok_or_else(|| invalid("fmt"))?;
                let rate = u32_at(bytes, body + 4).ok_or_else(|| invalid("fmt"))?;
                let bits = u16_at(bytes, body + 14).ok_or_else(|| invalid("fmt"))?;
                format = Some((tag, channels, rate, bits));
            }
            b"data" => {
                let (tag, channels, rate, bits) =
                    format.ok_or_else(|| invalid("data before fmt"))?;
                // 1 = PCM, 0xFFFE = WAVE_FORMAT_EXTENSIBLE (assumed PCM).
                if !(tag == 1 || tag == 0xFFFE) || bits != 16 {
                    return Err(Failure::new(ErrorName::Unsupported, "only PCM s16le WAV"));
                }
                if !(channels == 1 || channels == 2) || !WAV_RATES.contains(&rate) {
                    return Err(Failure::new(
                        ErrorName::Unsupported,
                        "WAV rate or channel count",
                    ));
                }
                let frame = 2 * usize::from(channels);
                let frames = len / frame;
                if frames as u64 > u64::from(rate) * u64::from(limits.max_audio_seconds) {
                    return Err(too_large("audio longer than the limit"));
                }
                let data = &bytes[body..body + frames * frame];
                let samples = if channels == 1 {
                    data.chunks_exact(2)
                        .map(|s| i16::from_le_bytes([s[0], s[1]]))
                        .collect()
                } else {
                    data.chunks_exact(4)
                        .map(|s| {
                            let l = i32::from(i16::from_le_bytes([s[0], s[1]]));
                            let r = i32::from(i16::from_le_bytes([s[2], s[3]]));
                            ((l + r) / 2) as i16
                        })
                        .collect()
                };
                return Ok(Audio {
                    sample_rate: rate,
                    samples,
                });
            }
            _ => {}
        }
        // Chunks are word-aligned.
        at = end + (len & 1);
    }
    Err(invalid("WAV without data chunk"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input(format: &str) -> Input {
        Input {
            format: format.into(),
            bytes: 0,
            width: None,
            height: None,
            stride: None,
            channels: None,
        }
    }

    /// A PNG whose IHDR claims 60000 x 60000 must be refused from the header,
    /// before the decoder allocates 14 GB.
    #[test]
    fn huge_png_header_is_refused_before_allocation() {
        let mut png = Vec::new();
        png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(b"IHDR");
        ihdr.extend_from_slice(&60_000u32.to_be_bytes());
        ihdr.extend_from_slice(&60_000u32.to_be_bytes());
        ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
        png.extend_from_slice(&13u32.to_be_bytes());
        png.extend_from_slice(&ihdr);
        png.extend_from_slice(&crc32(&ihdr).to_be_bytes());
        let err = decode_image(&png, &input("encoded"), &Map::new(), &Limits::default())
            .expect_err("refused");
        assert_eq!(err.error, ErrorName::TooLarge, "{err:?}");
    }

    /// Within max_side but over max_pixels (16000 x 16000 = 256 MP).
    #[test]
    fn pixel_limit_is_checked() {
        assert_eq!(
            check_dimensions(16_000, 16_000, &Limits::default())
                .expect_err("over")
                .error,
            ErrorName::TooLarge
        );
        assert!(check_dimensions(8000, 5000, &Limits::default()).is_ok());
    }

    #[test]
    fn raw_bounds() {
        let mut i = input("bgra8");
        i.width = Some(2);
        i.height = Some(2);
        i.stride = Some(7);
        assert_eq!(
            decode_image(&[0; 16], &i, &Map::new(), &Limits::default())
                .expect_err("stride")
                .error,
            ErrorName::InvalidInput
        );
        i.stride = Some(8);
        assert_eq!(
            decode_image(&[0; 15], &i, &Map::new(), &Limits::default())
                .expect_err("short")
                .error,
            ErrorName::InvalidInput
        );
        let px: Vec<u8> = (0..16).collect();
        let img = decode_image(&px, &i, &Map::new(), &Limits::default()).expect("ok");
        assert_eq!(img.get_pixel(0, 0).0, [2, 1, 0, 3]);
        assert_eq!(img.get_pixel(1, 1).0, [14, 13, 12, 15]);
    }

    #[test]
    fn region_crop() {
        let mut i = input("rgba8");
        i.width = Some(4);
        i.height = Some(4);
        i.stride = Some(16);
        let px: Vec<u8> = (0..64).collect();
        let mut o = Map::new();
        o.insert("region".into(), serde_json::json!([1, 2, 2, 2]));
        let img = decode_image(&px, &i, &o, &Limits::default()).expect("ok");
        assert_eq!((img.width(), img.height()), (2, 2));
        assert_eq!(img.get_pixel(0, 0).0, [36, 37, 38, 39]);
        o.insert("region".into(), serde_json::json!([3, 3, 2, 2]));
        assert!(decode_image(&px, &i, &o, &Limits::default()).is_err());
    }

    #[test]
    fn wav_parse_and_bounds() {
        let mut wav = Vec::new();
        let data: Vec<u8> = [1i16, -1, 300, -300]
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16000u32.to_le_bytes());
        wav.extend_from_slice(&(16000u32 * 4).to_le_bytes());
        wav.extend_from_slice(&4u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&(data.len() as u32).to_le_bytes());
        wav.extend_from_slice(&data);
        let audio = decode_wav(&wav, &Limits::default()).expect("wav");
        assert_eq!(audio.sample_rate, 16000);
        assert_eq!(audio.samples, vec![0, 0]);
        // A data chunk claiming more bytes than present.
        let mut bad = wav.clone();
        let n = bad.len();
        bad.truncate(n - 2);
        assert!(decode_wav(&bad, &Limits::default()).is_err());
        let short = Limits {
            max_audio_seconds: 0,
            ..Limits::default()
        };
        assert_eq!(
            decode_wav(&wav, &short).expect_err("long").error,
            ErrorName::TooLarge
        );
    }

    fn crc32(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &b in data {
            crc ^= u32::from(b);
            for _ in 0..8 {
                crc = if crc & 1 != 0 {
                    (crc >> 1) ^ 0xEDB8_8320
                } else {
                    crc >> 1
                };
            }
        }
        !crc
    }
}
