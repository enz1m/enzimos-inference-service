// SPDX-License-Identifier: MIT
//! Sentence embeddings from a BERT-family encoder with CLS pooling
//! (bge-small-en-v1.5), with an uncased WordPiece tokenizer equivalent to
//! Hugging Face's `BertTokenizer` for English text.
use super::{Model, Output, known_options, opt_str};
use crate::runtime::Session;
use crate::runtime::{self, Ctx, fail};
use enzimos_ai_ipc::{Capability, ErrorName, Failure, Job};
use ort::environment::Environment;
use serde_json::{Map, Value};
use std::{collections::HashMap, os::fd::OwnedFd};
use unicode_normalization::UnicodeNormalization;

const MAX_TOKENS: usize = 512;
const MAX_TEXTS: usize = 256;
const MAX_TEXT_BYTES: usize = 8 << 10;
const MAX_INLINE: usize = 64;
/// Tokens per batch (padded length × batch size).
const BATCH_TOKENS: usize = 8192;
const MAX_BATCH: usize = 32;
/// bge v1.5's instruction for short queries against passages.
const QUERY_PREFIX: &str = "Represent this sentence for searching relevant passages: ";

/// Uncased WordPiece tokenizer.
pub struct WordPiece {
    vocab: HashMap<String, i64>,
    unk: i64,
    cls: i64,
    sep: i64,
}

fn is_control(c: char) -> bool {
    if matches!(c, '\t' | '\n' | '\r') {
        return false;
    }
    c.is_control()
        || matches!(c as u32,
            0xAD | 0x600..=0x605 | 0x61C | 0x6DD | 0x70F | 0x180E | 0x200B..=0x200F
            | 0x202A..=0x202E | 0x2060..=0x2064 | 0x2066..=0x206F | 0xFEFF | 0xFFF9..=0xFFFB
            | 0xE000..=0xF8FF)
}

fn is_punctuation(c: char) -> bool {
    c.is_ascii_punctuation()
        || matches!(c as u32,
            0xA1 | 0xA7 | 0xAB | 0xB6 | 0xB7 | 0xBB | 0xBF | 0x37E | 0x387
            | 0x2010..=0x2027 | 0x2030..=0x2043 | 0x2045..=0x2051 | 0x2053..=0x205E
            | 0x2E00..=0x2E4F | 0x3001..=0x3003 | 0x3008..=0x3011 | 0x3014..=0x301F
            | 0xFE10..=0xFE19 | 0xFE30..=0xFE52 | 0xFE54..=0xFE61 | 0xFF01..=0xFF03
            | 0xFF05..=0xFF0A | 0xFF0C..=0xFF0F | 0xFF1A | 0xFF1B | 0xFF1F | 0xFF20
            | 0xFF3B..=0xFF3D | 0xFF3F | 0xFF5B | 0xFF5D | 0xFF5F..=0xFF65)
}

fn is_cjk(c: char) -> bool {
    matches!(c as u32,
        0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0x20000..=0x2A6DF | 0x2A700..=0x2B73F
        | 0x2B740..=0x2B81F | 0x2B820..=0x2CEAF | 0xF900..=0xFAFF | 0x2F800..=0x2FA1F)
}

impl WordPiece {
    /// Parses a `vocab.txt` (one token per line, id = line number).
    ///
    /// # Errors
    /// Not UTF-8, or the special tokens are missing.
    pub fn new(vocab: &[u8]) -> Result<Self, Failure> {
        let bad = || Failure::new(ErrorName::InvalidInput, "tokenizer vocabulary");
        let text = std::str::from_utf8(vocab).map_err(|_| bad())?;
        let vocab: HashMap<String, i64> = text
            .lines()
            .enumerate()
            .map(|(i, t)| (t.to_owned(), i as i64))
            .collect();
        let id = |t: &str| vocab.get(t).copied().ok_or_else(bad);
        Ok(Self {
            unk: id("[UNK]")?,
            cls: id("[CLS]")?,
            sep: id("[SEP]")?,
            vocab,
        })
    }

    fn basic(text: &str) -> Vec<String> {
        let mut spaced = String::with_capacity(text.len() + 16);
        for c in text.chars() {
            if c == '\0' || c == '\u{FFFD}' || is_control(c) {
                continue;
            }
            if c.is_whitespace() {
                spaced.push(' ');
            } else if is_cjk(c) {
                spaced.push(' ');
                spaced.push(c);
                spaced.push(' ');
            } else {
                spaced.push(c);
            }
        }
        let mut words = Vec::new();
        for token in spaced.split(' ').filter(|t| !t.is_empty()) {
            let lowered: String = token
                .to_lowercase()
                .nfd()
                .filter(|c| !unicode_normalization::char::is_combining_mark(*c))
                .collect();
            let mut current = String::new();
            for c in lowered.chars() {
                if is_punctuation(c) {
                    if !current.is_empty() {
                        words.push(std::mem::take(&mut current));
                    }
                    words.push(c.to_string());
                } else {
                    current.push(c);
                }
            }
            if !current.is_empty() {
                words.push(current);
            }
        }
        words
    }

    /// Token ids with `[CLS]`/`[SEP]`, truncated to `max` tokens; the flag
    /// says whether truncation happened.
    pub fn encode(&self, text: &str, max: usize) -> (Vec<i64>, bool) {
        let mut ids = vec![self.cls];
        let mut truncated = false;
        'words: for word in Self::basic(text) {
            let chars: Vec<char> = word.chars().collect();
            let mut pieces = Vec::new();
            if chars.len() > 100 {
                pieces.push(self.unk);
            } else {
                let mut start = 0;
                while start < chars.len() {
                    let mut end = chars.len();
                    let mut found = None;
                    while start < end {
                        let mut piece: String = chars[start..end].iter().collect();
                        if start > 0 {
                            piece.insert_str(0, "##");
                        }
                        if let Some(&id) = self.vocab.get(&piece) {
                            found = Some(id);
                            break;
                        }
                        end -= 1;
                    }
                    match found {
                        Some(id) => {
                            pieces.push(id);
                            start = end;
                        }
                        None => {
                            pieces = vec![self.unk];
                            break;
                        }
                    }
                }
            }
            for id in pieces {
                if ids.len() + 1 >= max {
                    truncated = true;
                    break 'words;
                }
                ids.push(id);
            }
        }
        ids.push(self.sep);
        (ids, truncated)
    }
}

/// Loaded embedding model.
pub struct Embed {
    model: String,
    space: String,
    session: Session,
    tokenizer: WordPiece,
    inputs: Vec<String>,
}

impl Embed {
    /// Loads the encoder and vocabulary. `space` is the opaque vector-space id.
    ///
    /// # Errors
    /// Invalid model or vocabulary.
    pub fn load(
        env: &Environment,
        model: &str,
        space: &str,
        onnx: &[u8],
        vocab: &[u8],
        threads: usize,
    ) -> Result<Self, Failure> {
        let session = runtime::session(env, onnx, threads)?;
        let inputs: Vec<String> = session
            .inputs()
            .iter()
            .map(|i| i.name().to_owned())
            .collect();
        for name in &inputs {
            if !["input_ids", "attention_mask", "token_type_ids"].contains(&name.as_str()) {
                return Err(Failure::new(
                    ErrorName::InvalidInput,
                    "unexpected encoder input",
                ));
            }
        }
        Ok(Self {
            model: model.to_owned(),
            space: space.to_owned(),
            session,
            tokenizer: WordPiece::new(vocab)?,
            inputs,
        })
    }

    fn embed_batch(&mut self, batch: &[&Vec<i64>], ctx: &Ctx) -> Result<Vec<Vec<f32>>, Failure> {
        let len = batch.iter().map(|t| t.len()).max().unwrap_or(0);
        let n = batch.len();
        let mut ids = vec![0i64; n * len];
        let mut mask = vec![0i64; n * len];
        for (b, t) in batch.iter().enumerate() {
            ids[b * len..b * len + t.len()].copy_from_slice(t);
            mask[b * len..b * len + t.len()].fill(1);
        }
        let mut values: Vec<(String, ort::value::DynValue)> = Vec::new();
        for name in &self.inputs {
            let data = match name.as_str() {
                "input_ids" => ids.clone(),
                "attention_mask" => mask.clone(),
                _ => vec![0i64; n * len],
            };
            values.push((
                name.clone(),
                runtime::tensor_i64(&[n, len], data)?.into_dyn(),
            ));
        }
        let outputs = ctx.run(&mut self.session, values)?;
        let hidden = outputs
            .into_iter()
            .next()
            .ok_or_else(|| fail("encoder output"))?;
        if hidden.shape.len() != 3 || hidden.shape[0] != n as i64 || hidden.shape[1] != len as i64 {
            return Err(fail("unexpected encoder output shape"));
        }
        let dim = hidden.shape[2] as usize;
        Ok((0..n)
            .map(|b| {
                let cls = &hidden.data[b * len * dim..b * len * dim + dim];
                let norm = cls.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
                cls.iter().map(|x| x / norm).collect()
            })
            .collect())
    }
}

impl Model for Embed {
    fn capability(&self) -> Capability {
        Capability::Embeddings
    }

    fn run(&mut self, job: &Job, _input: Option<OwnedFd>, ctx: &Ctx) -> Result<Output, Failure> {
        known_options(job, &["kind", "output"])?;
        let query = opt_str(job, "kind", "document", &["document", "query"])? == "query";
        let to_fd = opt_str(job, "output", "inline", &["inline", "fd"])? == "fd";
        if job.texts.is_empty() {
            return Err(Failure::new(ErrorName::InvalidInput, "no texts"));
        }
        if job.texts.len() > MAX_TEXTS || (!to_fd && job.texts.len() > MAX_INLINE) {
            return Err(Failure::new(ErrorName::TooLarge, "too many texts"));
        }
        if job.texts.iter().any(|t| t.len() > MAX_TEXT_BYTES) {
            return Err(Failure::new(
                ErrorName::TooLarge,
                "text over max_text_bytes",
            ));
        }
        let encoded: Vec<(Vec<i64>, bool)> = job
            .texts
            .iter()
            .map(|t| {
                if query {
                    self.tokenizer
                        .encode(&format!("{QUERY_PREFIX}{t}"), MAX_TOKENS)
                } else {
                    self.tokenizer.encode(t, MAX_TOKENS)
                }
            })
            .collect();
        // Batch by similar length to limit padding.
        let mut order: Vec<usize> = (0..encoded.len()).collect();
        order.sort_by_key(|&i| encoded[i].0.len());
        let mut vectors: Vec<Vec<f32>> = vec![Vec::new(); encoded.len()];
        let mut start = 0;
        while start < order.len() {
            let mut end = start + 1;
            while end < order.len()
                && end - start < MAX_BATCH
                && encoded[order[end]].0.len() * (end - start + 1) <= BATCH_TOKENS
            {
                end += 1;
            }
            let batch: Vec<&Vec<i64>> = order[start..end].iter().map(|&i| &encoded[i].0).collect();
            for (k, v) in self.embed_batch(&batch, ctx)?.into_iter().enumerate() {
                vectors[order[start + k]] = v;
            }
            start = end;
        }
        let dims = vectors.first().map_or(0, Vec::len);
        let mut result = Map::new();
        result.insert("space".into(), self.space.clone().into());
        result.insert("dimensions".into(), dims.into());
        result.insert("count".into(), vectors.len().into());
        result.insert(
            "truncated".into(),
            encoded
                .iter()
                .map(|e| Value::Bool(e.1))
                .collect::<Vec<_>>()
                .into(),
        );
        result.insert("model".into(), self.model.clone().into());
        let mut fds = Vec::new();
        if to_fd {
            let bytes: Vec<u8> = vectors
                .iter()
                .flatten()
                .flat_map(|x| x.to_le_bytes())
                .collect();
            fds.push(runtime::sealed_memfd("embeddings", &bytes)?);
            result.insert("vectors_fd".into(), 0.into());
        } else {
            result.insert(
                "vectors".into(),
                vectors
                    .iter()
                    .map(|v| v.iter().map(|&x| f64::from(x)).collect::<Vec<_>>())
                    .collect::<Vec<_>>()
                    .into(),
            );
        }
        Ok(Output { result, fds })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tok() -> WordPiece {
        let vocab = "[PAD]\n[UNK]\n[CLS]\n[SEP]\nhello\n,\nworld\n!\nun\n##aff\n##able\ncafe\n";
        WordPiece::new(vocab.as_bytes()).expect("vocab")
    }

    #[test]
    fn basic_wordpiece() {
        let t = tok();
        assert_eq!(t.encode("Hello, World!", 512).0, vec![2, 4, 5, 6, 7, 3]);
        assert_eq!(t.encode("unaffable", 512).0, vec![2, 8, 9, 10, 3]);
        // Accents stripped, unknown word, control character dropped.
        assert_eq!(t.encode("Café\u{200B} xyz", 512).0, vec![2, 11, 1, 3]);
        let (ids, truncated) = t.encode("hello hello hello hello", 4);
        assert_eq!(ids, vec![2, 4, 4, 3]);
        assert!(truncated);
    }
}
