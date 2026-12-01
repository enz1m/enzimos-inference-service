// SPDX-License-Identifier: MIT
//! WAV intake: RIFF chunk walking and PCM bounds.
#![no_main]
use enzimos_ai_onnx::intake::{Limits, decode_wav};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let limits = Limits {
        max_audio_seconds: 30,
        ..Limits::default()
    };
    if let Ok(audio) = decode_wav(data, &limits) {
        assert!(audio.samples.len() <= audio.sample_rate as usize * 30);
    }
});
