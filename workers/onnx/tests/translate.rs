// SPDX-License-Identifier: MIT
//! Opus-MT translation through the worker protocol. Expected token ids come
//! from Hugging Face `tokenizers` on the same pinned `tokenizer.json`.
mod common;
use common::*;
use enzimos_ai_ipc::{Capability, ErrorName, Message};
use enzimos_ai_onnx::profiles::translate::Unigram;

#[test]
fn tokenizer_matches_hugging_face() {
    let Ok(json) = std::fs::read(models_dir().join("opus-mt-de-en/tokenizer.json")) else {
        eprintln!("skipped: tokenizer missing");
        return;
    };
    let t = Unigram::new(&json).expect("tokenizer");
    assert_eq!(
        t.encode("Bitte speichern Sie Ihre Änderungen, bevor Sie das Fenster schließen."),
        vec![1199, 7932, 42, 289, 2928, 2, 2373, 42, 44, 4676, 4445, 3]
    );
    assert_eq!(
        t.encode("The weather is lovely today, so we are going for a walk in the park."),
        vec![
            36, 2770, 19, 12488, 950, 2, 88, 95, 48, 751, 23, 14, 2570, 5, 4, 4138, 3
        ]
    );
}

#[test]
fn german_to_english_keeps_lines_and_order() {
    let Some(mut w) = spawn("opus-mt-de-en") else {
        return;
    };
    eprintln!("loaded in {} ms, rss {} KiB", w.load_ms, w.rss_kib);
    let mut j = job(1, Capability::Translation);
    j.texts = vec![
        "Bitte speichern Sie Ihre Änderungen, bevor Sie das Fenster schließen.".into(),
        "Der Garten ist heute geöffnet.\nMorgen ist er geschlossen.".into(),
    ];
    j.target = Some("en".into());
    j.options.insert("source".into(), "de".into());
    let (m, _, ms) = run(&mut w, j, Vec::new());
    eprintln!("translated in {ms} ms");
    let r = done(m);
    let out: Vec<&str> = r["translations"]
        .as_array()
        .expect("translations")
        .iter()
        .map(|v| v.as_str().expect("text"))
        .collect();
    assert_eq!(
        out[0],
        "Please save your changes before closing the window."
    );
    let lines: Vec<&str> = out[1].lines().collect();
    assert_eq!(lines.len(), 2, "{}", out[1]);
    assert!(lines[0].to_lowercase().contains("garden"), "{}", out[1]);
    assert!(lines[1].to_lowercase().contains("closed"), "{}", out[1]);
    assert_eq!(r["source"], "de");
    assert_eq!(r["target"], "en");
    assert_eq!(r["model"], "opus-mt-de-en");

    let mut j = job(2, Capability::Translation);
    j.target = Some("en".into());
    j.options.insert("style".into(), "formal".into());
    j.texts = vec!["Hallo".into()];
    match run(&mut w, j, Vec::new()).0 {
        Message::Failed { failure, .. } => assert_eq!(failure.error, ErrorName::Unsupported),
        other => panic!("unexpected {other:?}"),
    }
}

#[test]
fn oversized_sentence_returns_an_error_instead_of_a_partial_translation() {
    let Some(mut w) = spawn("opus-mt-de-en") else {
        return;
    };
    let mut j = job(1, Capability::Translation);
    j.target = Some("en".into());
    j.options.insert("source".into(), "de".into());
    j.texts = vec![format!("{} Ende.", "und ".repeat(255))];
    match run(&mut w, j, Vec::new()).0 {
        Message::Failed { failure, .. } => assert_eq!(failure.error, ErrorName::TooLarge),
        other => panic!("expected TooLarge, got {other:?}"),
    }
}
