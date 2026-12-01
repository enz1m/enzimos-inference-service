// SPDX-License-Identifier: MIT
//! `transcription` jobs on the existing whisper.cpp / sherpa-onnx batch path.
//!
//! The speech runtimes already run as confined children of the supervisor
//! (`Supervisor::transcribe`), which also enforces their input shape:
//! 16 kHz mono 16-bit WAV, at most 60 s. Other rates fail with
//! `Unsupported` until a confined resampling worker exists; inference only
//! checks sizes and the fixed raw-PCM options, it never decodes audio.
use super::{Scheduler, lock, progress, until_cancelled};
use enzimos_ai_ipc::{ErrorName, Failure, Frame, Job, Message, Phase};
use serde_json::{Map, Value};
use std::{future::Future, os::fd::OwnedFd, pin::Pin, sync::Arc};
use tokio::sync::{mpsc, watch};

/// The existing path's largest input (60 s of 16 kHz mono s16le plus header).
pub const MAX_AUDIO_BYTES: u64 = 2 * 1024 * 1024;

/// A running transcription.
pub type Pending = Pin<Box<dyn Future<Output = Result<Map<String, Value>, Failure>> + Send>>;

/// Bridges to `Supervisor::transcribe`; installed by the service binary.
#[derive(Clone)]
pub struct Transcriber {
    /// The speech model the user chose, if any.
    pub model: Arc<dyn Fn() -> Option<String> + Send + Sync>,
    /// Transcribes a 16 kHz mono WAV in `language` (`en` or `auto`).
    pub run: Arc<dyn Fn(Vec<u8>, String) -> Pending + Send + Sync>,
}

fn unsupported(m: &str) -> Failure {
    Failure::new(ErrorName::Unsupported, m)
}

/// A 44-byte header for 16 kHz mono s16le PCM.
pub fn wav_header(pcm_bytes: u32) -> [u8; 44] {
    let mut h = [0u8; 44];
    h[..4].copy_from_slice(b"RIFF");
    h[4..8].copy_from_slice(&(36 + pcm_bytes).to_le_bytes());
    h[8..16].copy_from_slice(b"WAVEfmt ");
    h[16..20].copy_from_slice(&16u32.to_le_bytes());
    h[20..22].copy_from_slice(&1u16.to_le_bytes());
    h[22..24].copy_from_slice(&1u16.to_le_bytes());
    h[24..28].copy_from_slice(&16_000u32.to_le_bytes());
    h[28..32].copy_from_slice(&32_000u32.to_le_bytes());
    h[32..34].copy_from_slice(&2u16.to_le_bytes());
    h[34..36].copy_from_slice(&16u16.to_le_bytes());
    h[36..40].copy_from_slice(b"data");
    h[40..44].copy_from_slice(&pcm_bytes.to_le_bytes());
    h
}

/// Checks the options and reads the audio into the WAV the existing path takes.
///
/// # Errors
/// `Unsupported` for options this path cannot honour, `TooLarge`, `InvalidInput`.
pub fn prepare(job: &Job, fds: Vec<OwnedFd>) -> Result<(Vec<u8>, String), Failure> {
    let opt = |k: &str| job.options.get(k);
    if opt("timestamps").and_then(Value::as_bool) == Some(true) {
        return Err(unsupported("timestamps are not available on this model"));
    }
    let language = opt("language")
        .and_then(Value::as_str)
        .unwrap_or("en")
        .to_owned();
    if !matches!(language.as_str(), "en" | "auto") {
        return Err(unsupported("language"));
    }
    let input = job
        .input
        .as_ref()
        .ok_or_else(|| Failure::new(ErrorName::InvalidInput, "audio metadata missing"))?;
    let raw = match input.format.as_str() {
        "wav" => false,
        "s16le" => {
            if input.stride != Some(16_000) || input.channels != Some(1) {
                return Err(unsupported("16 kHz mono audio required by this model"));
            }
            true
        }
        _ => return Err(unsupported("format")),
    };
    let fd = fds
        .into_iter()
        .next()
        .ok_or_else(|| Failure::new(ErrorName::InvalidInput, "audio descriptor missing"))?;
    let file = std::fs::File::from(fd);
    let len = file
        .metadata()
        .map_err(|_| Failure::new(ErrorName::InvalidInput, "audio descriptor"))?
        .len();
    if len > MAX_AUDIO_BYTES {
        return Err(Failure::new(ErrorName::TooLarge, "at most 60 s of audio"));
    }
    if len == 0 || len != input.bytes || (raw && !len.is_multiple_of(2)) {
        return Err(Failure::new(
            ErrorName::InvalidInput,
            "audio size does not match its format",
        ));
    }
    if raw && len > 60 * 32_000 {
        return Err(Failure::new(ErrorName::TooLarge, "at most 60 s of audio"));
    }
    let mut body = Vec::with_capacity(len as usize + 44);
    if raw {
        body.extend_from_slice(&wav_header(len as u32));
    }
    // The whole file from offset 0, whatever the descriptor's position.
    let start = body.len();
    body.resize(start + len as usize, 0);
    std::os::unix::fs::FileExt::read_exact_at(&file, &mut body[start..], 0)
        .map_err(|_| Failure::new(ErrorName::InvalidInput, "audio descriptor"))?;
    Ok((body, language))
}

impl Scheduler {
    /// Installs the bridge to the existing speech path.
    pub fn set_transcriber(&self, transcriber: Transcriber) {
        *lock(&self.transcriber) = Some(transcriber);
    }

    /// The speech model when the existing path can serve `transcription`.
    pub(super) fn transcription_model(&self) -> Option<String> {
        lock(&self.transcriber).as_ref().and_then(|t| (t.model)())
    }

    pub(super) async fn transcribe(
        &self,
        job: Job,
        fds: Vec<OwnedFd>,
        cancel: &mut watch::Receiver<bool>,
        out: &mpsc::UnboundedSender<Frame>,
        transcriber: Transcriber,
    ) -> Result<(), Failure> {
        let id = job.id;
        if lock(&self.inner)
            .services
            .choices
            .disabled
            .contains("transcription")
        {
            return Err(Failure::new(ErrorName::Disabled, "service disabled"));
        }
        if (transcriber.model)().is_none() {
            return Err(Failure::new(ErrorName::NotInstalled, "no speech model"));
        }
        let (wav, language) = prepare(&job, fds)?;
        progress(out, id, Phase::Queued);
        progress(out, id, Phase::Running);
        let timeout = std::time::Duration::from_millis(u64::from(job.timeout_ms))
            .clamp(std::time::Duration::from_secs(1), super::MAX_JOB);
        // Dropping the future on cancel or timeout kills the runtime child
        // and removes its scratch audio (the supervisor's guards).
        let result = tokio::select! {
            r = (transcriber.run)(wav, language) => r?,
            () = until_cancelled(cancel) => return Err(Failure::new(ErrorName::Cancelled, "cancelled")),
            () = tokio::time::sleep(timeout) => return Err(Failure::internal("timeout")),
        };
        let _ = out.send(Frame::new(Message::Done { id, result }));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use enzimos_ai_ipc::{Caller, Capability, Input, Priority};
    use serde_json::json;

    fn job(options: Value, format: &str, bytes: u64, rate: Option<u32>) -> Job {
        Job {
            id: 1,
            capability: Capability::Transcription,
            caller: Caller::system("shell"),
            priority: Priority::Interactive,
            options: options.as_object().cloned().unwrap_or_default(),
            texts: Vec::new(),
            target: None,
            input: Some(Input {
                format: format.into(),
                bytes,
                width: None,
                height: None,
                stride: rate,
                channels: rate.map(|_| 1),
            }),
            timeout_ms: 1000,
            keep_warm_seconds: 0,
        }
    }

    fn memfd(bytes: &[u8]) -> OwnedFd {
        let file = tempfile::tempfile().unwrap();
        std::io::Write::write_all(&mut &file, bytes).unwrap();
        file.into()
    }

    #[test]
    fn raw_pcm_gets_a_header_and_options_are_strict() {
        let (wav, lang) = prepare(
            &job(json!({}), "s16le", 4, Some(16_000)),
            vec![memfd(&[1, 0, 2, 0])],
        )
        .unwrap();
        assert_eq!(lang, "en");
        assert_eq!(&wav[..4], b"RIFF");
        assert_eq!(&wav[40..44], &4u32.to_le_bytes());
        assert_eq!(&wav[44..], &[1, 0, 2, 0]);
        for bad in [
            job(json!({}), "s16le", 4, Some(48_000)),
            job(json!({"timestamps": true}), "wav", 4, None),
            job(json!({"language": "de"}), "wav", 4, None),
            job(json!({}), "mp3", 4, None),
        ] {
            let e = prepare(&bad, vec![memfd(&[1, 0, 2, 0])]).unwrap_err();
            assert_eq!(e.error, ErrorName::Unsupported);
        }
        let odd = prepare(
            &job(json!({}), "s16le", 3, Some(16_000)),
            vec![memfd(&[1, 0, 2])],
        )
        .unwrap_err();
        assert_eq!(odd.error, ErrorName::InvalidInput);
        let big = vec![0u8; MAX_AUDIO_BYTES as usize + 1];
        let e = prepare(
            &job(json!({}), "wav", big.len() as u64, None),
            vec![memfd(&big)],
        )
        .unwrap_err();
        assert_eq!(e.error, ErrorName::TooLarge);
        let e = prepare(&job(json!({}), "wav", 4, None), Vec::new()).unwrap_err();
        assert_eq!(e.error, ErrorName::InvalidInput);
    }
}
