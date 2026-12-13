// SPDX-License-Identifier: MIT
//! Opus-MT translation through the worker protocol. Expected token ids come
//! from Hugging Face `tokenizers` on the same pinned `tokenizer.json`.
mod common;
use common::*;
use enzimos_ai_ipc::{Capability, ErrorName, Message};
use enzimos_ai_onnx::profiles::translate::Unigram;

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
