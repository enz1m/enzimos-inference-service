// SPDX-License-Identifier: MIT
//! The image intake path a confined worker runs on caller bytes: format
//! sniffing, header bounds, decoding, EXIF orientation, raw layouts and
//! region cropping.
#![no_main]
use enzimos_ai_ipc::Input;
use enzimos_ai_onnx::intake::{Limits, decode_image};
use libfuzzer_sys::fuzz_target;
use serde_json::{Map, json};

fuzz_target!(|data: &[u8]| {
    // Small limits keep each run fast while exercising the same checks.
    let limits = Limits {
        max_pixels: 4_000_000,
        max_side: 4096,
        max_raw_bytes: 16 << 20,
        ..Limits::default()
    };
    let (selector, bytes) = data.split_first().map_or((0, data), |(s, b)| (*s, b));
    let mut options = Map::new();
    if selector & 0x80 != 0 {
        options.insert("region".into(), json!([selector & 7, (selector >> 3) & 3, 3, 2]));
    }
    let input = match selector & 3 {
        0 | 1 => Input {
            format: "encoded".into(),
            bytes: bytes.len() as u64,
            width: None,
            height: None,
            stride: None,
            channels: None,
        },
        n => {
            let w = u32::from(bytes.first().copied().unwrap_or(1));
            let h = u32::from(bytes.get(1).copied().unwrap_or(1));
            Input {
                format: if n == 2 { "rgba8" } else { "bgra8" }.into(),
                bytes: bytes.len() as u64,
                width: Some(w),
                height: Some(h),
                stride: Some(w * 4 + u32::from(selector >> 4 & 3)),
                channels: None,
            }
        }
    };
    if let Ok(image) = decode_image(bytes, &input, &options, &limits) {
        assert!(u64::from(image.width()) * u64::from(image.height()) <= limits.max_pixels);
    }
});
