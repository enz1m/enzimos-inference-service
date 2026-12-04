// SPDX-License-Identifier: MIT
//! Text translation with a Marian encoder-decoder (Opus-MT exported to
//! ONNX): a SentencePiece Unigram tokenizer read from `tokenizer.json`, one
//! encoder pass per sentence and greedy decoding with the merged decoder's
//! key/value cache.
use super::{Model, Output, known_options};
use crate::runtime::Session;
use crate::runtime::{self, Ctx, fail};
use enzimos_ai_ipc::{Capability, ErrorName, Failure, Job};
use ort::environment::Environment;
use serde_json::{Map, Value};
use std::{collections::HashMap, os::fd::OwnedFd};
use unicode_normalization::UnicodeNormalization;

/// SentencePiece's word boundary marker.
const SPACE: char = '\u{2581}';
/// Maximum source tokens per sentence, including the end marker.
const MAX_SOURCE_TOKENS: usize = 256;
const MAX_TEXTS: usize = 128;
const MAX_TOTAL_BYTES: usize = 64 << 10;

/// A SentencePiece Unigram model: the most likely segmentation of each
/// word under the piece log-probabilities.
pub struct Unigram {
    pieces: HashMap<String, (i64, f64)>,
    tokens: Vec<String>,
    unk: i64,
    max_chars: usize,
}

impl Unigram {
    /// Reads the `model` of a Hugging Face `tokenizer.json` of type `Unigram`.
    ///
    /// # Errors
    /// Not a Unigram tokenizer.
    pub fn new(json: &[u8]) -> Result<Self, Failure> {
        let bad = || Failure::new(ErrorName::InvalidInput, "tokenizer");
        let v: Value = serde_json::from_slice(json).map_err(|_| bad())?;
        let model = v.get("model").ok_or_else(bad)?;
        if model.get("type").and_then(Value::as_str) != Some("Unigram") {
            return Err(bad());
        }
        let vocab = model
            .get("vocab")
            .and_then(Value::as_array)
            .ok_or_else(bad)?;
        let mut pieces = HashMap::with_capacity(vocab.len());
        let mut tokens = Vec::with_capacity(vocab.len());
        let mut max_chars = 1;
        for (id, entry) in vocab.iter().enumerate() {
            let piece = entry.get(0).and_then(Value::as_str).ok_or_else(bad)?;
            let score = entry.get(1).and_then(Value::as_f64).ok_or_else(bad)?;
            max_chars = max_chars.max(piece.chars().count());
            pieces.insert(piece.to_owned(), (id as i64, score));
            tokens.push(piece.to_owned());
        }
        let unk = model
            .get("unk_id")
            .and_then(Value::as_i64)
            .filter(|&u| u >= 0 && (u as usize) < tokens.len())
            .ok_or_else(bad)?;
        Ok(Self {
            pieces,
            tokens,
            unk,
            max_chars: max_chars.min(32),
        })
    }

    /// The id of a piece.
    pub fn id(&self, piece: &str) -> Option<i64> {
        self.pieces.get(piece).map(|p| p.0)
    }

    /// Piece ids for `text`, without the end marker.
    pub fn encode(&self, text: &str) -> Vec<i64> {
        let normalized: String = text.nfkc().collect();
        let mut ids = Vec::new();
        for word in normalized.split_whitespace() {
            let word = format!("{SPACE}{word}");
            self.viterbi(&word, &mut ids);
        }
        ids
    }

    fn viterbi(&self, word: &str, ids: &mut Vec<i64>) {
        let chars: Vec<(usize, char)> = word.char_indices().collect();
        let n = chars.len();
        let offset = |i: usize| chars.get(i).map_or(word.len(), |c| c.0);
        // best[i]: score of the best segmentation of the first i characters,
        // and where its last piece starts (with its id, or None for unknown).
        let mut best: Vec<(f64, usize, Option<i64>)> = vec![(f64::NEG_INFINITY, 0, None); n + 1];
        best[0].0 = 0.0;
        let unknown = self.pieces.values().map(|p| p.1).fold(0.0_f64, f64::min) - 10.0;
        for start in 0..n {
            let base = best[start].0;
            if base == f64::NEG_INFINITY {
                continue;
            }
            let mut matched = false;
            for end in start + 1..=n.min(start + self.max_chars) {
                if let Some(&(id, score)) = self.pieces.get(&word[offset(start)..offset(end)]) {
                    matched |= end == start + 1;
                    if base + score > best[end].0 {
                        best[end] = (base + score, start, Some(id));
                    }
                }
            }
            if !matched && base + unknown > best[start + 1].0 {
                best[start + 1] = (base + unknown, start, None);
            }
        }
        let mut out = Vec::new();
        let mut at = n;
        while at > 0 {
            let (_, start, id) = best[at];
            out.push(id.unwrap_or(self.unk));
            at = start;
        }
        // Consecutive unknown characters become one unknown piece.
        out.reverse();
        out.dedup_by(|a, b| *a == self.unk && *b == self.unk);
        ids.extend(out);
    }

    /// Text for generated piece ids, skipping special pieces.
    pub fn decode(&self, ids: &[i64], skip: &[i64]) -> String {
        let mut text = String::new();
        for &id in ids {
            if skip.contains(&id) || id == self.unk {
                continue;
            }
            if let Some(piece) = usize::try_from(id).ok().and_then(|i| self.tokens.get(i)) {
                text.push_str(piece);
            }
        }
        text.replace(SPACE, " ").trim().to_owned()
    }
}

/// Splits a paragraph into sentences at `.`, `!`, `?` or `…` followed by a
/// space; the model translates one sentence at a time.
pub fn sentences(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut chars = text.char_indices().peekable();
    while let Some((i, c)) = chars.next() {
        if matches!(c, '.' | '!' | '?' | '…' | '。')
            && chars.peek().is_some_and(|(_, next)| next.is_whitespace())
        {
            let end = i + c.len_utf8();
            let s = text[start..end].trim();
            if !s.is_empty() {
                out.push(s);
            }
            start = end;
        }
    }
    let s = text[start..].trim();
    if !s.is_empty() {
        out.push(s);
    }
    out
}

#[derive(Debug, Clone, Copy)]
struct Config {
    layers: usize,
    heads: usize,
    head_dim: usize,
    pad: i64,
    eos: i64,
    start: i64,
    max_length: usize,
}

impl Config {
    fn parse(json: &[u8]) -> Result<Self, Failure> {
        let bad = || Failure::new(ErrorName::InvalidInput, "model config");
        let v: Value = serde_json::from_slice(json).map_err(|_| bad())?;
        let n = |key: &str| v.get(key).and_then(Value::as_u64).ok_or_else(bad);
        if v.get("model_type").and_then(Value::as_str) != Some("marian") {
            return Err(bad());
        }
        let heads = n("decoder_attention_heads")? as usize;
        let d_model = n("d_model")? as usize;
        if heads == 0 || !d_model.is_multiple_of(heads) {
            return Err(bad());
        }
        Ok(Self {
            layers: n("decoder_layers")? as usize,
            heads,
            head_dim: d_model / heads,
            pad: n("pad_token_id")? as i64,
            eos: n("eos_token_id")? as i64,
            start: n("decoder_start_token_id")? as i64,
            max_length: (n("max_length").unwrap_or(512) as usize).min(512),
        })
    }
}

/// A loaded translation model for one language direction.
pub struct Translate {
    model: String,
    encoder: Session,
    decoder: Session,
    outputs: Vec<String>,
    tokenizer: Unigram,
    config: Config,
}

impl Translate {
    /// Builds the sessions.
    ///
    /// # Errors
    /// The files are not a Marian encoder, merged decoder, Unigram
    /// tokenizer and config.
    pub fn load(
        env: &Environment,
        model: &str,
        encoder: &[u8],
        decoder: &[u8],
        tokenizer: &[u8],
        config: &[u8],
        threads: usize,
    ) -> Result<Self, Failure> {
        let config = Config::parse(config)?;
        let tokenizer = Unigram::new(tokenizer)?;
        let encoder = runtime::session(env, encoder, threads)?;
        let decoder = runtime::session(env, decoder, threads)?;
        let has = |s: &Session, name: &str| s.inputs().iter().any(|i| i.name() == name);
        if !has(&encoder, "input_ids")
            || !has(&decoder, "use_cache_branch")
            || !has(&decoder, "encoder_hidden_states")
            || !has(&decoder, "past_key_values.0.decoder.key")
        {
            return Err(Failure::new(
                ErrorName::InvalidInput,
                "unexpected translation model inputs",
            ));
        }
        let outputs = decoder
            .outputs()
            .iter()
            .map(|o| o.name().to_owned())
            .collect::<Vec<_>>();
        if outputs.first().map(String::as_str) != Some("logits") {
            return Err(Failure::new(
                ErrorName::InvalidInput,
                "unexpected translation model outputs",
            ));
        }
        Ok(Self {
            model: model.to_owned(),
            encoder,
            decoder,
            outputs,
            tokenizer,
            config,
        })
    }

    /// Translates one sentence.
    ///
    /// # Errors
    /// The sentence exceeds the source token budget, the job is stopped, or the runtime fails.
    pub fn sentence(&mut self, text: &str, ctx: &Ctx) -> Result<String, Failure> {
        let c = self.config;
        let mut ids = self.tokenizer.encode(text);
        if ids.len() >= MAX_SOURCE_TOKENS {
            return Err(Failure::new(
                ErrorName::TooLarge,
                format!(
                    "translation sentence exceeds {} source tokens",
                    MAX_SOURCE_TOKENS - 1
                ),
            ));
        }
        ids.push(c.eos);
        let len = ids.len();
        let mask = vec![1i64; len];
        let encoded = ctx.run(
            &mut self.encoder,
            ort::inputs![
                "input_ids" => runtime::tensor_i64(&[1, len], ids)?,
                "attention_mask" => runtime::tensor_i64(&[1, len], mask.clone())?,
            ],
        )?;
        let hidden = encoded
            .into_iter()
            .next()
            .ok_or_else(|| fail("encoder output"))?;
        let mut past: HashMap<String, runtime::Tensor> = HashMap::new();
        let empty = || runtime::Tensor {
            shape: vec![1, c.heads as i64, 0, c.head_dim as i64],
            data: Vec::new(),
        };
        for layer in 0..c.layers {
            for kind in [
                "decoder.key",
                "decoder.value",
                "encoder.key",
                "encoder.value",
            ] {
                past.insert(format!("past_key_values.{layer}.{kind}"), empty());
            }
        }
        let mut out: Vec<i64> = Vec::new();
        let mut last = c.start;
        let limit = (len * 2 + 16).min(c.max_length);
        for step in 0..limit {
            let mut inputs: Vec<(String, ort::value::DynValue)> = vec![
                (
                    "input_ids".into(),
                    runtime::tensor_i64(&[1, 1], vec![last])?.into_dyn(),
                ),
                (
                    "encoder_attention_mask".into(),
                    runtime::tensor_i64(&[1, len], mask.clone())?.into_dyn(),
                ),
                (
                    "encoder_hidden_states".into(),
                    tensor(&hidden.shape, hidden.data.clone())?,
                ),
                (
                    "use_cache_branch".into(),
                    ort::value::Tensor::from_array(([1usize], vec![step > 0]))
                        .map_err(|e| fail(e.to_string()))?
                        .into_dyn(),
                ),
            ];
            for (name, value) in &past {
                inputs.push((name.clone(), tensor(&value.shape, value.data.clone())?));
            }
            let results = ctx.run(&mut self.decoder, inputs)?;
            let mut results = results.into_iter();
            let logits = results.next().ok_or_else(|| fail("decoder output"))?;
            let vocab = logits.shape.last().copied().unwrap_or(0) as usize;
            let row = logits
                .data
                .get(logits.data.len().saturating_sub(vocab)..)
                .ok_or_else(|| fail("decoder output shape"))?;
            let next = row
                .iter()
                .enumerate()
                .filter(|&(i, _)| i as i64 != c.pad)
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i as i64)
                .ok_or_else(|| fail("empty logits"))?;
            for (name, value) in self.outputs[1..].iter().zip(results) {
                let key = name.replacen("present", "past_key_values", 1);
                // The encoder keys and values are computed once, on the first step.
                if step == 0 || key.contains(".decoder.") {
                    past.insert(key, value);
                }
            }
            if next == c.eos {
                break;
            }
            out.push(next);
            last = next;
        }
        Ok(self.tokenizer.decode(&out, &[c.pad, c.eos]))
    }

    /// Translates a text, keeping its line breaks.
    ///
    /// # Errors
    /// Stopped or a runtime failure.
    pub fn text(&mut self, text: &str, ctx: &Ctx) -> Result<String, Failure> {
        let mut lines = Vec::new();
        for line in text.split('\n') {
            let mut parts = Vec::new();
            for sentence in sentences(line) {
                ctx.check()?;
                parts.push(self.sentence(sentence, ctx)?);
            }
            lines.push(parts.join(" "));
        }
        Ok(lines.join("\n"))
    }
}

fn tensor(shape: &[i64], data: Vec<f32>) -> Result<ort::value::DynValue, Failure> {
    let shape: Vec<usize> = shape.iter().map(|&d| d.max(0) as usize).collect();
    Ok(runtime::tensor_f32(&shape, data)?.into_dyn())
}

impl Model for Translate {
    fn capability(&self) -> Capability {
        Capability::Translation
    }

    fn run(&mut self, job: &Job, _input: Option<OwnedFd>, ctx: &Ctx) -> Result<Output, Failure> {
        known_options(job, &["source"])?;
        if job.texts.is_empty() {
            return Err(Failure::new(ErrorName::InvalidInput, "no texts"));
        }
        if job.texts.len() > MAX_TEXTS
            || job.texts.iter().map(String::len).sum::<usize>() > MAX_TOTAL_BYTES
        {
            return Err(Failure::new(ErrorName::TooLarge, "texts over the limit"));
        }
        let mut translations = Vec::with_capacity(job.texts.len());
        for text in &job.texts {
            translations.push(Value::from(self.text(text, ctx)?));
        }
        let mut result = Map::new();
        result.insert("translations".into(), Value::Array(translations));
        result.insert(
            "source".into(),
            job.options
                .get("source")
                .cloned()
                .unwrap_or_else(|| Value::from("en")),
        );
        result.insert(
            "target".into(),
            Value::from(job.target.clone().unwrap_or_default()),
        );
        result.insert("model".into(), Value::from(self.model.clone()));
        Ok(Output {
            result,
            fds: Vec::new(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tokenizer() -> Unigram {
        let json = serde_json::json!({"model": {"type": "Unigram", "unk_id": 1, "vocab": [
            ["</s>", 0.0], ["<unk>", 0.0], ["\u{2581}", -2.0], ["\u{2581}the", -1.0],
            ["\u{2581}gar", -3.0], ["den", -3.0], ["\u{2581}garden", -4.0], ["s", -2.0],
            ["\u{2581}g", -5.0], ["a", -5.0], ["r", -5.0], ["d", -5.0], ["e", -5.0], ["n", -5.0]
        ]}});
        Unigram::new(json.to_string().as_bytes()).expect("tokenizer")
    }

    #[test]
    fn unigram_prefers_the_likeliest_segmentation() {
        let t = tokenizer();
        // "▁garden" (-4) beats "▁gar" + "den" (-6).
        assert_eq!(t.encode("the  gardens"), vec![3, 6, 7]);
        // Unknown characters collapse into one unknown piece.
        assert_eq!(t.encode("the ¤¤"), vec![3, 2, 1]);
        assert_eq!(t.decode(&[3, 6, 7, 0], &[0]), "the gardens");
    }

    #[test]
    fn sentences_split_at_terminal_punctuation() {
        assert_eq!(
            sentences("It opens at 9.30 today. Is it late? Yes!"),
            vec!["It opens at 9.30 today.", "Is it late?", "Yes!"]
        );
        assert!(sentences("   ").is_empty());
    }
}
