// SPDX-License-Identifier: MIT
//! Piper speech streamed into a pipe.
mod common;
use common::*;
use enzimos_ai_ipc::{Capability, ErrorName, Message};

const MODEL: &str = "piper-en-us-ljspeech-medium";

fn speak(w: &mut Worker, id: u64, text: &str) -> (Message, Vec<i16>, u128, Option<u128>) {
    let (read, write) = rustix::pipe::pipe().expect("pipe");
    let mut j = job(id, Capability::Speech);
    j.texts = vec![text.into()];
    let started = std::time::Instant::now();
    let reader = std::thread::spawn(move || {
        let mut pcm = Vec::new();
        let mut first = None;
        let mut buf = [0u8; 8192];
        loop {
            let n = rustix::io::read(&read, &mut buf).expect("read");
            if n == 0 {
                break;
            }
            first.get_or_insert_with(|| started.elapsed().as_millis());
            pcm.extend_from_slice(&buf[..n]);
        }
        (pcm, first)
    });
    let (m, _, ms) = run(w, j, vec![write]);
    let (pcm, first) = reader.join().expect("reader");
    let samples = pcm
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]))
        .collect();
    (m, samples, ms, first)
}

#[test]
fn speaks_two_sentences() {
    let Some(mut w) = spawn(MODEL) else { return };
    eprintln!("loaded in {} ms, rss {} KiB", w.load_ms, w.rss_kib);
    let (m, pcm, ms, first) = speak(&mut w, 1, "Hello from enzimOS. The total is $42.50 today.");
    let r = done(m);
    eprintln!("speech: {ms} ms total, first audio {first:?} ms, result {r:?}");
    assert_eq!(r["sample_rate"], 24000);
    assert_eq!(r["model"], MODEL);
    let duration = r["duration_ms"].as_u64().expect("duration");
    assert_eq!(duration, pcm.len() as u64 * 1000 / 24000);
    assert!((2000..9000).contains(&duration), "{duration} ms");
    let rms = (pcm.iter().map(|&s| f64::from(s).powi(2)).sum::<f64>() / pcm.len() as f64).sqrt();
    assert!(rms > 500.0, "audible: rms {rms}");
    // Listening aid: ENZIMOS_AI_TTS_WAV=out.wav [ENZIMOS_AI_TTS_TEXT=...].
    if let Ok(path) = std::env::var("ENZIMOS_AI_TTS_WAV") {
        let text = std::env::var("ENZIMOS_AI_TTS_TEXT").unwrap_or_default();
        let pcm = if text.is_empty() {
            pcm
        } else {
            let (m, pcm, _, _) = speak(&mut w, 9, &text);
            done(m);
            pcm
        };
        write_wav(&path, &pcm);
    }
}

#[test]
fn closed_reader_cancels() {
    let Some(mut w) = spawn(MODEL) else { return };
    let (read, write) = rustix::pipe::pipe().expect("pipe");
    drop(read);
    let mut j = job(1, Capability::Speech);
    j.texts = vec!["This sentence goes nowhere.".into()];
    match run(&mut w, j, vec![write]).0 {
        Message::Failed { failure, .. } => assert_eq!(failure.error, ErrorName::Cancelled),
        other => panic!("{other:?}"),
    }
    // The worker keeps serving.
    let (m, pcm, _, _) = speak(&mut w, 2, "Still here.");
    done(m);
    assert!(!pcm.is_empty());
}

fn write_wav(path: &str, pcm: &[i16]) {
    let data: Vec<u8> = pcm.iter().flat_map(|s| s.to_le_bytes()).collect();
    let mut wav = Vec::new();
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&24000u32.to_le_bytes());
    wav.extend_from_slice(&48000u32.to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&(data.len() as u32).to_le_bytes());
    wav.extend_from_slice(&data);
    std::fs::write(path, wav).expect("wav");
}
