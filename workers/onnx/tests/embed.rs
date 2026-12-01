// SPDX-License-Identifier: MIT
//! Embeddings against a reference computed with Hugging Face `tokenizers`
//! and ONNX Runtime 1.29 (Python) on the same pinned model.
mod common;
use common::*;
use enzimos_ai_ipc::Capability;
use enzimos_ai_onnx::profiles::embed::WordPiece;
use serde_json::Value;

const MODEL: &str = "bge-small-en-v1.5";

fn reference() -> Value {
    serde_json::from_slice(&fixture("embed-reference.json")).expect("json")
}

fn floats(v: &Value) -> Vec<f32> {
    v.as_array()
        .expect("array")
        .iter()
        .map(|x| x.as_f64().expect("f64") as f32)
        .collect()
}

fn cos(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[test]
fn tokenizer_matches_hugging_face() {
    let Ok(vocab) = std::fs::read(models_dir().join(MODEL).join("vocab.txt")) else {
        eprintln!("skipped: vocab missing");
        return;
    };
    let tok = WordPiece::new(&vocab).expect("vocab");
    let r = reference();
    for (text, ids) in r["texts"]
        .as_array()
        .expect("texts")
        .iter()
        .zip(r["ids"].as_array().expect("ids"))
    {
        let want: Vec<i64> = ids
            .as_array()
            .expect("ids")
            .iter()
            .map(|v| v.as_i64().expect("id"))
            .collect();
        assert_eq!(
            tok.encode(text.as_str().expect("text"), 512).0,
            want,
            "{text}"
        );
    }
}

#[test]
fn vectors_match_reference_and_rank_sensibly() {
    let Some(mut w) = spawn(MODEL) else { return };
    eprintln!("loaded in {} ms, rss {} KiB", w.load_ms, w.rss_kib);
    let r = reference();
    let texts: Vec<String> = r["texts"]
        .as_array()
        .expect("texts")
        .iter()
        .map(|t| t.as_str().expect("s").to_owned())
        .collect();
    let mut j = job(1, Capability::Embeddings);
    j.texts = texts.clone();
    let (m, _, ms) = run(&mut w, j, Vec::new());
    eprintln!("embed {} texts: {ms} ms", texts.len());
    let res = done(m);
    assert_eq!(res["dimensions"], 384);
    assert_eq!(res["count"], texts.len());
    assert!(
        res["space"]
            .as_str()
            .expect("space")
            .starts_with("bge-small-en-v1.5:828e1496d7fa")
    );
    let got: Vec<Vec<f32>> = res["vectors"]
        .as_array()
        .expect("vectors")
        .iter()
        .map(floats)
        .collect();
    for (g, want) in got.iter().zip(r["vectors"].as_array().expect("ref")) {
        let c = cos(g, &floats(want));
        assert!(c > 0.9999, "cosine to reference {c}");
    }
    assert!(cos(&got[0], &got[1]) > cos(&got[0], &got[2]) + 0.2);

    // Query kind adds the retrieval instruction.
    let mut j = job(2, Capability::Embeddings);
    j.texts = vec![r["query"].as_str().expect("q").to_owned()];
    j.options.insert("kind".into(), "query".into());
    let q = done(run(&mut w, j, Vec::new()).0);
    let qv = floats(&q["vectors"][0]);
    assert!(cos(&qv, &floats(&r["query_vector"])) > 0.9999);
    assert!(cos(&qv, &got[0]) > cos(&qv, &got[2]));

    // Descriptor output: count * dims little-endian f32 in a sealed memfd.
    let mut j = job(3, Capability::Embeddings);
    j.texts = texts.clone();
    j.options.insert("output".into(), "fd".into());
    let (m, fds, _) = run(&mut w, j, Vec::new());
    let res = done(m);
    assert_eq!(res["vectors_fd"], 0);
    let seals = rustix::fs::fcntl_get_seals(&fds[0]).expect("seals");
    assert!(seals.contains(rustix::fs::SealFlags::WRITE | rustix::fs::SealFlags::SEAL));
    let bytes = read_all(&fds[0]);
    assert_eq!(bytes.len(), texts.len() * 384 * 4);
    let first: Vec<f32> = bytes[..384 * 4]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert!(cos(&first, &got[0]) > 0.99999);

    // Unknown option fails instead of being ignored.
    let mut j = job(4, Capability::Embeddings);
    j.texts = vec!["x".into()];
    j.options.insert("pooling".into(), "mean".into());
    match run(&mut w, j, Vec::new()).0 {
        enzimos_ai_ipc::Message::Failed { failure, .. } => {
            assert_eq!(failure.error, enzimos_ai_ipc::ErrorName::Unsupported);
        }
        other => panic!("{other:?}"),
    }
}
