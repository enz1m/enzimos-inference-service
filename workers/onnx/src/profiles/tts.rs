// SPDX-License-Identifier: MIT
//! English speech synthesis with a Piper (VITS) voice.
//!
//! Piper voices are trained on eSpeak NG phonemes. eSpeak NG is GPL-3.0, so
//! this host does not use it: words are looked up in CMUdict (BSD-style) and
//! its ARPAbet is mapped to the IPA symbols eSpeak's `en` voice emits
//! (non-rhotic, stress marks before the vowel). Unknown words are split into
//! known parts or spelled out. Audio is resampled from the voice rate to
//! 24 kHz and streamed as s16le into the pipe the caller holds, sentence by
//! sentence.
use super::{Model, Output, known_options, opt_f64};
use crate::runtime::{self, Ctx, fail};
use enzimos_ai_ipc::{Capability, ErrorName, Failure, Job};
use ort::{environment::Environment, session::Session};
use serde_json::{Map, Value};
use std::{collections::HashMap, os::fd::OwnedFd};

const OUT_RATE: u32 = 24_000;
const MAX_TEXT_BYTES: usize = 4 << 10;
/// API.md: at most 10 minutes of audio.
const MAX_SAMPLES: usize = OUT_RATE as usize * 600;

/// Loaded Piper voice.
pub struct Piper {
    model: String,
    session: Session,
    ids: HashMap<char, Vec<i64>>,
    rate: u32,
    noise_scale: f32,
    length_scale: f32,
    noise_w: f32,
    lexicon: HashMap<String, Vec<String>>,
    inputs: Vec<String>,
}

/// Parses CMUdict (`word PH1 PH2 # comment`), keeping the first
/// pronunciation of each word.
pub fn parse_lexicon(bytes: &[u8]) -> Result<HashMap<String, Vec<String>>, Failure> {
    let text =
        std::str::from_utf8(bytes).map_err(|_| Failure::new(ErrorName::InvalidInput, "lexicon"))?;
    let mut map = HashMap::with_capacity(140_000);
    for line in text.lines() {
        let line = line.split('#').next().unwrap_or("");
        let mut parts = line.split_whitespace();
        let Some(word) = parts.next() else { continue };
        if word.ends_with(')') {
            continue; // alternate pronunciation "word(2)"
        }
        let phones: Vec<String> = parts.map(str::to_owned).collect();
        if !phones.is_empty() {
            map.entry(word.to_owned()).or_insert(phones);
        }
    }
    if map.len() < 1000 {
        return Err(Failure::new(ErrorName::InvalidInput, "lexicon too small"));
    }
    Ok(map)
}

impl Piper {
    /// Loads the voice, its config and the lexicon.
    ///
    /// # Errors
    /// Invalid model, config or lexicon.
    pub fn load(
        env: &Environment,
        model: &str,
        onnx: &[u8],
        config: &[u8],
        lexicon: &[u8],
        threads: usize,
    ) -> Result<Self, Failure> {
        let bad = || Failure::new(ErrorName::InvalidInput, "voice config");
        let c: Value = serde_json::from_slice(config).map_err(|_| bad())?;
        if c["num_speakers"].as_u64().unwrap_or(1) != 1 {
            return Err(Failure::new(ErrorName::Unsupported, "multi-speaker voices"));
        }
        let mut ids = HashMap::new();
        for (k, v) in c["phoneme_id_map"].as_object().ok_or_else(bad)? {
            let mut chars = k.chars();
            let (Some(ch), None) = (chars.next(), chars.next()) else {
                return Err(bad());
            };
            let list: Vec<i64> = v
                .as_array()
                .ok_or_else(bad)?
                .iter()
                .map(|x| x.as_i64().ok_or_else(bad))
                .collect::<Result<_, _>>()?;
            ids.insert(ch, list);
        }
        for needed in ['_', '^', '$', ' '] {
            if !ids.contains_key(&needed) {
                return Err(bad());
            }
        }
        let inf = &c["inference"];
        let session = runtime::session(env, onnx, threads)?;
        let inputs: Vec<String> = session
            .inputs()
            .iter()
            .map(|i| i.name().to_owned())
            .collect();
        if !inputs.iter().any(|i| i == "input") || !inputs.iter().any(|i| i == "scales") {
            return Err(Failure::new(
                ErrorName::InvalidInput,
                "unexpected voice signature",
            ));
        }
        Ok(Self {
            model: model.to_owned(),
            session,
            ids,
            rate: c["audio"]["sample_rate"].as_u64().ok_or_else(bad)? as u32,
            noise_scale: inf["noise_scale"].as_f64().unwrap_or(0.667) as f32,
            length_scale: inf["length_scale"].as_f64().unwrap_or(1.0) as f32,
            noise_w: inf["noise_w"].as_f64().unwrap_or(0.8) as f32,
            lexicon: parse_lexicon(lexicon)?,
            inputs,
        })
    }

    /// The phoneme string for one sentence.
    pub fn phonemize(&self, sentence: &str) -> String {
        phonemize(&self.lexicon, sentence)
    }

    fn synthesize(&mut self, phonemes: &str, rate: f32, ctx: &Ctx) -> Result<Vec<f32>, Failure> {
        let mut seq = self.ids[&'^'].clone();
        seq.extend(&self.ids[&'_']);
        for ch in phonemes.chars() {
            if let Some(id) = self.ids.get(&ch) {
                seq.extend(id);
                seq.extend(&self.ids[&'_']);
            }
        }
        seq.extend(&self.ids[&'$']);
        let n = seq.len();
        let mut values: Vec<(String, ort::value::DynValue)> = Vec::new();
        for name in &self.inputs {
            let v = match name.as_str() {
                "input" => runtime::tensor_i64(&[1, n], seq.clone())?.into_dyn(),
                "input_lengths" => runtime::tensor_i64(&[1], vec![n as i64])?.into_dyn(),
                "scales" => runtime::tensor_f32(
                    &[3],
                    vec![self.noise_scale, self.length_scale / rate, self.noise_w],
                )?
                .into_dyn(),
                _ => return Err(fail("unexpected voice input")),
            };
            values.push((name.clone(), v));
        }
        let out = ctx
            .run(&mut self.session, values)?
            .into_iter()
            .next()
            .ok_or_else(|| fail("voice output"))?;
        Ok(out.data)
    }
}

const FUNCTION_WORDS: &[&str] = &[
    "a", "an", "the", "is", "are", "was", "were", "am", "of", "to", "in", "on", "at", "and", "or",
    "but", "for", "with", "as", "by", "it", "its", "be", "been", "has", "have", "had", "do",
    "does", "from", "that", "than", "this", "there", "their", "they", "he", "she", "we", "you",
    "your", "his", "her", "our", "my", "me", "him", "them", "us", "will", "would", "can", "could",
    "should", "shall", "may", "might", "must", "not", "so", "if", "into", "onto",
];

/// Maps one ARPAbet phone (with stress digit) to eSpeak `en` IPA.
fn ipa(phone: &str, next: Option<&str>, r_drops: bool, word_end: bool) -> (String, Option<char>) {
    let (base, stress) = match phone.chars().last() {
        Some(d @ '0'..='2') => (&phone[..phone.len() - 1], Some(d)),
        _ => (phone, None),
    };
    let mark = match stress {
        Some('1') => Some('ˈ'),
        Some('2') => Some('ˌ'),
        _ => None,
    };
    // Non-rhotic: a vowel followed by R that is not before a vowel takes
    // the centring or long form and the R disappears.
    let r_follows = r_drops;
    let s = match base {
        "AA" if r_follows => "ɑː",
        "AO" if r_follows => "ɔː",
        "IY" | "IH" if r_follows => "ɪə",
        "EH" | "EY" | "AE" if r_follows => "eə",
        "UH" | "UW" if r_follows => "ʊə",
        "AY" if r_follows => "aɪə",
        "AW" if r_follows => "aʊə",
        "OW" if r_follows => "ɔː",
        // CMUdict merges LOT and PALM (AA) and THOUGHT and CLOTH (AO);
        // eSpeak `en` keeps them apart. LOT and CLOTH are the common cases.
        "AA" if next.is_none() || matches!(next, Some("L" | "M")) => "ɑː",
        "AA" => "ɒ",
        "AO" if matches!(next, Some("G" | "NG" | "F" | "TH" | "S" | "SH")) => "ɒ",
        "AE" => "a",
        "AH" if stress == Some('0') => "ə",
        "AH" => "ʌ",
        "AO" => "ɔː",
        "AW" => "aʊ",
        "AY" => "aɪ",
        "EH" => "ɛ",
        "ER" if stress == Some('0') => "ə",
        "ER" => "ɜː",
        "EY" => "eɪ",
        "IH" => "ɪ",
        "IY" if stress == Some('0') && word_end => "i",
        "IY" => "iː",
        "OW" => "əʊ",
        "OY" => "ɔɪ",
        "UH" => "ʊ",
        "UW" => "uː",
        "B" => "b",
        "CH" => "tʃ",
        "D" => "d",
        "DH" => "ð",
        "F" => "f",
        "G" => "ɡ",
        "HH" => "h",
        "JH" => "dʒ",
        "K" => "k",
        "L" => "l",
        "M" => "m",
        "N" => "n",
        "NG" => "ŋ",
        "P" => "p",
        "R" => "ɹ",
        "S" => "s",
        "SH" => "ʃ",
        "T" => "t",
        "TH" => "θ",
        "V" => "v",
        "W" => "w",
        "Y" => "j",
        "Z" => "z",
        "ZH" => "ʒ",
        _ => "",
    };
    (s.to_owned(), mark)
}

fn is_vowel(phone: &str) -> bool {
    phone.ends_with(['0', '1', '2'])
}

/// ARPAbet word → IPA.
fn word_ipa(phones: &[String], function_word: bool) -> String {
    let mut out = String::new();
    let mut i = 0;
    while i < phones.len() {
        let p = phones[i].as_str();
        let next = phones.get(i + 1).map(String::as_str);
        let after = phones.get(i + 2).map(String::as_str);
        let word_end = i + 1 == phones.len();
        // R after a vowel and not before one is dropped (handled by `ipa`).
        let r_drops = is_vowel(p) && next == Some("R") && !after.is_some_and(is_vowel);
        let (s, mark) = ipa(p, next, r_drops, word_end);
        if let Some(m) = mark
            && !function_word
        {
            out.push(m);
        }
        out.push_str(&s);
        i += if r_drops { 2 } else { 1 };
    }
    out
}

fn small(n: u64) -> &'static str {
    [
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
        "thirteen",
        "fourteen",
        "fifteen",
        "sixteen",
        "seventeen",
        "eighteen",
        "nineteen",
    ][n as usize]
}

fn tens(n: u64) -> &'static str {
    [
        "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    ][n as usize]
}

/// Cardinal number words, up to 999 trillion.
pub fn number_words(n: u64) -> String {
    fn below_thousand(n: u64, out: &mut Vec<String>) {
        if n >= 100 {
            out.push(small(n / 100).into());
            out.push("hundred".into());
        }
        let r = n % 100;
        if r == 0 {
            return;
        }
        if n >= 100 {
            out.push("and".into());
        }
        if r < 20 {
            out.push(small(r).into());
        } else {
            out.push(tens(r / 10).into());
            if !r.is_multiple_of(10) {
                out.push(small(r % 10).into());
            }
        }
    }
    if n == 0 {
        return "zero".into();
    }
    let mut out = Vec::new();
    for (scale, name) in [
        (1_000_000_000_000u64, "trillion"),
        (1_000_000_000, "billion"),
        (1_000_000, "million"),
        (1_000, "thousand"),
    ] {
        if n >= scale {
            below_thousand((n / scale) % 1000, &mut out);
            out.push(name.into());
        }
    }
    below_thousand(n % 1000, &mut out);
    out.join(" ")
}

fn year_words(n: u64) -> String {
    let (hi, lo) = (n / 100, n % 100);
    if lo == 0 {
        return format!("{} hundred", number_words(hi));
    }
    if (2000..2010).contains(&n) {
        return number_words(n);
    }
    let lo = if lo < 10 {
        format!("oh {}", small(lo))
    } else {
        number_words(lo)
    };
    format!("{} {lo}", number_words(hi))
}

/// Expands digits, currency and a few symbols into words.
pub fn normalize(text: &str) -> String {
    let mut out = String::with_capacity(text.len() * 2);
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        let dollar = c == '$' && chars.get(i + 1).is_some_and(char::is_ascii_digit);
        if c.is_ascii_digit() || dollar {
            let start = if dollar { i + 1 } else { i };
            let mut j = start;
            let mut int = String::new();
            while j < chars.len()
                && (chars[j].is_ascii_digit()
                    || (chars[j] == ',' && chars.get(j + 1).is_some_and(char::is_ascii_digit)))
            {
                if chars[j] != ',' {
                    int.push(chars[j]);
                }
                j += 1;
            }
            let mut frac = String::new();
            if chars.get(j) == Some(&'.') && chars.get(j + 1).is_some_and(char::is_ascii_digit) {
                j += 1;
                while j < chars.len() && chars[j].is_ascii_digit() {
                    frac.push(chars[j]);
                    j += 1;
                }
            }
            let value: u64 = int.parse().unwrap_or(0);
            let words = if int.len() > 15 {
                int.chars()
                    .map(|d| small(u64::from(d as u8 - b'0')))
                    .collect::<Vec<_>>()
                    .join(" ")
            } else if dollar {
                let mut w = format!(
                    "{} {}",
                    number_words(value),
                    if value == 1 { "dollar" } else { "dollars" }
                );
                if !frac.is_empty() {
                    let cents: u64 = format!("{frac:0<2}")[..2].parse().unwrap_or(0);
                    if cents > 0 {
                        w.push_str(&format!(
                            " and {} {}",
                            number_words(cents),
                            if cents == 1 { "cent" } else { "cents" }
                        ));
                    }
                }
                w
            } else if frac.is_empty()
                && int.len() == 4
                && (1100..2100).contains(&value)
                && !chars.get(j).is_some_and(|c| *c == '%')
            {
                year_words(value)
            } else {
                let mut w = number_words(value);
                if !frac.is_empty() {
                    w.push_str(" point");
                    for d in frac.chars() {
                        w.push(' ');
                        w.push_str(small(u64::from(d as u8 - b'0')));
                    }
                }
                w
            };
            out.push(' ');
            out.push_str(&words);
            out.push(' ');
            i = j;
            continue;
        }
        match c {
            '%' => out.push_str(" percent "),
            '&' => out.push_str(" and "),
            '+' => out.push_str(" plus "),
            '@' => out.push_str(" at "),
            '=' => out.push_str(" equals "),
            _ => out.push(c),
        }
        i += 1;
    }
    out
}

/// Splits text into sentences at `.`, `!`, `?`, `;` and line breaks.
pub fn sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let chars: Vec<char> = text.chars().collect();
    for (i, &c) in chars.iter().enumerate() {
        cur.push(c);
        let end = matches!(c, '!' | '?' | ';' | '\n')
            || (c == '.' && chars.get(i + 1).is_none_or(|n| n.is_whitespace()));
        if end {
            if !cur.trim().is_empty() {
                out.push(cur.trim().to_owned());
            }
            cur.clear();
        }
    }
    if !cur.trim().is_empty() {
        out.push(cur.trim().to_owned());
    }
    out
}

fn lookup(lexicon: &HashMap<String, Vec<String>>, word: &str) -> Vec<String> {
    if let Some(p) = lexicon.get(word) {
        return p.clone();
    }
    // Possessive or plural of a known word.
    for (suffix, extra) in [("'s", "Z"), ("s", "Z")] {
        if let Some(stem) = word.strip_suffix(suffix)
            && stem.len() > 1
            && let Some(p) = lexicon.get(stem)
        {
            let mut p = p.clone();
            p.push(extra.into());
            return p;
        }
    }
    // Greedy split into known parts of at least three letters.
    let chars: Vec<char> = word.chars().collect();
    let mut parts = Vec::new();
    let mut start = 0;
    'outer: while start < chars.len() {
        for end in (start + 3..=chars.len()).rev() {
            let piece: String = chars[start..end].iter().collect();
            if let Some(p) = lexicon.get(&piece) {
                parts.extend(p.iter().cloned());
                start = end;
                continue 'outer;
            }
        }
        parts.clear();
        break;
    }
    if !parts.is_empty() {
        return parts;
    }
    // Spell it out.
    chars
        .iter()
        .filter_map(|c| lexicon.get(&c.to_string()))
        .flatten()
        .cloned()
        .collect()
}

/// Text → eSpeak-style IPA with word spaces and kept punctuation.
pub fn phonemize(lexicon: &HashMap<String, Vec<String>>, sentence: &str) -> String {
    let text = normalize(sentence).to_lowercase();
    let mut out = String::new();
    let mut word = String::new();
    let flush = |word: &mut String, out: &mut String| {
        let w = word.trim_matches('\'');
        if !w.is_empty() {
            if !out.is_empty() && !out.ends_with(' ') {
                out.push(' ');
            }
            let phones = lookup(lexicon, w);
            out.push_str(&word_ipa(&phones, FUNCTION_WORDS.contains(&w)));
        }
        word.clear();
    };
    for c in text.chars() {
        if c.is_alphanumeric() || c == '\'' {
            word.push(c);
        } else {
            flush(&mut word, &mut out);
            match c {
                ',' | '.' | '!' | '?' | ';' | ':' => out.push(c),
                '-' | '—' | '–' | '(' | ')' => out.push(','),
                _ => {}
            }
        }
    }
    flush(&mut word, &mut out);
    out.trim().to_owned()
}

/// Resamples by cubic (Catmull-Rom) interpolation.
pub fn resample(input: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || input.is_empty() {
        return input.to_vec();
    }
    let n = (input.len() as u64 * u64::from(to) / u64::from(from)) as usize;
    let step = f64::from(from) / f64::from(to);
    let at = |i: i64| input[i.clamp(0, input.len() as i64 - 1) as usize];
    (0..n)
        .map(|k| {
            let x = k as f64 * step;
            let i = x.floor() as i64;
            let t = (x - x.floor()) as f32;
            let (p0, p1, p2, p3) = (at(i - 1), at(i), at(i + 1), at(i + 2));
            0.5 * (2.0 * p1
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t * t
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t * t * t)
        })
        .collect()
}

/// Writes all of `bytes` to a non-blocking pipe, waiting while it is full
/// and stopping on cancel, timeout or a closed reader.
fn write_pipe(fd: &OwnedFd, bytes: &[u8], ctx: &Ctx) -> Result<(), Failure> {
    use rustix::event::{PollFd, PollFlags, poll};
    let mut done = 0;
    while done < bytes.len() {
        match rustix::io::write(fd, &bytes[done..]) {
            Ok(n) => done += n,
            Err(rustix::io::Errno::AGAIN) => {
                ctx.check()?;
                let mut fds = [PollFd::new(fd, PollFlags::OUT)];
                let timeout = rustix::event::Timespec {
                    tv_sec: 0,
                    tv_nsec: 100_000_000,
                };
                let _ = poll(&mut fds, Some(&timeout));
            }
            Err(rustix::io::Errno::INTR) => {}
            // The caller closed the read end: API.md says that cancels.
            Err(rustix::io::Errno::PIPE) => {
                return Err(Failure::new(ErrorName::Cancelled, "audio reader closed"));
            }
            Err(_) => return Err(fail("audio pipe write failed")),
        }
    }
    Ok(())
}

impl Model for Piper {
    fn capability(&self) -> Capability {
        Capability::Speech
    }

    fn run(&mut self, job: &Job, output: Option<OwnedFd>, ctx: &Ctx) -> Result<Output, Failure> {
        known_options(job, &["voice", "rate"])?;
        let rate = opt_f64(job, "rate", 1.0, 0.5, 2.0)? as f32;
        if let Some(v) = job.options.get("voice")
            && v.as_str() != Some(self.model.as_str())
        {
            return Err(Failure::new(ErrorName::Unsupported, "voice"));
        }
        let [text] = job.texts.as_slice() else {
            return Err(Failure::new(ErrorName::InvalidInput, "one text expected"));
        };
        if text.len() > MAX_TEXT_BYTES {
            return Err(Failure::new(
                ErrorName::TooLarge,
                "text over max_text_bytes",
            ));
        }
        let Some(pipe) = output else {
            return Err(Failure::new(ErrorName::InvalidInput, "audio pipe missing"));
        };
        let stat = rustix::fs::fstat(&pipe).map_err(|_| fail("fstat pipe"))?;
        if rustix::fs::FileType::from_raw_mode(stat.st_mode) != rustix::fs::FileType::Fifo {
            return Err(Failure::new(
                ErrorName::InvalidInput,
                "audio output must be a pipe",
            ));
        }
        let flags = rustix::fs::fcntl_getfl(&pipe).map_err(|_| fail("pipe flags"))?;
        rustix::fs::fcntl_setfl(&pipe, flags | rustix::fs::OFlags::NONBLOCK)
            .map_err(|_| fail("pipe flags"))?;
        let mut samples = 0usize;
        for sentence in sentences(text) {
            ctx.check()?;
            let phonemes = self.phonemize(&sentence);
            if phonemes.chars().all(|c| !c.is_alphabetic()) {
                continue;
            }
            let audio = self.synthesize(&phonemes, rate, ctx)?;
            let audio = resample(&audio, self.rate, OUT_RATE);
            // A short pause between sentences, like Piper's sentence silence.
            let pause = (OUT_RATE / 5) as usize;
            if samples + audio.len() + pause > MAX_SAMPLES {
                return Err(Failure::new(ErrorName::TooLarge, "audio over 10 minutes"));
            }
            let mut pcm: Vec<u8> = Vec::with_capacity((audio.len() + pause) * 2);
            for s in &audio {
                pcm.extend(((s.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes());
            }
            pcm.resize(pcm.len() + pause * 2, 0);
            write_pipe(&pipe, &pcm, ctx)?;
            samples += audio.len() + pause;
        }
        drop(pipe);
        let mut result = Map::new();
        result.insert("sample_rate".into(), OUT_RATE.into());
        result.insert(
            "duration_ms".into(),
            ((samples as u64 * 1000) / u64::from(OUT_RATE)).into(),
        );
        result.insert("voice".into(), self.model.clone().into());
        result.insert("model".into(), self.model.clone().into());
        Ok(Output {
            result,
            fds: Vec::new(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lex() -> HashMap<String, Vec<String>> {
        let text = "hello HH AH0 L OW1\nworld W ER1 L D\ncar K AA1 R\nthe DH AH0\nwater W AO1 T ER0\nhappy HH AE1 P IY0\nvery V EH1 R IY0\nfox F AA1 K S\ndog D AO1 G\n";
        let mut s = String::from(text);
        for i in 0..1000 {
            s.push_str(&format!("filler{i} F IH1 L ER0\n"));
        }
        parse_lexicon(s.as_bytes()).expect("lexicon")
    }

    #[test]
    fn espeak_style_ipa() {
        let l = lex();
        assert_eq!(phonemize(&l, "Hello, world."), "həlˈəʊ, wˈɜːld.");
        assert_eq!(phonemize(&l, "the car"), "ðə kˈɑː");
        assert_eq!(phonemize(&l, "water"), "wˈɔːtə");
        assert_eq!(phonemize(&l, "happy"), "hˈapi");
        // R before a vowel stays.
        assert_eq!(phonemize(&l, "very"), "vˈɛɹi");
        assert_eq!(phonemize(&l, "fox dog"), "fˈɒks dˈɒɡ");
    }

    #[test]
    fn numbers_and_currency() {
        assert_eq!(number_words(42), "forty two");
        assert_eq!(number_words(1_205), "one thousand two hundred and five");
        assert_eq!(
            normalize("$42.50").trim(),
            "forty two dollars and fifty cents"
        );
        assert_eq!(normalize("in 1999").trim(), "in  nineteen ninety nine");
        assert_eq!(normalize("3.14").trim(), "three point one four");
        assert_eq!(normalize("50%").trim(), "fifty  percent");
    }

    #[test]
    fn sentence_split() {
        assert_eq!(
            sentences("It costs 4.5 euros. Really? Yes!\nNext"),
            vec!["It costs 4.5 euros.", "Really?", "Yes!", "Next"]
        );
    }

    #[test]
    fn resample_length_and_dc() {
        let x = vec![0.5f32; 22_050];
        let y = resample(&x, 22_050, 24_000);
        assert_eq!(y.len(), 24_000);
        assert!(y.iter().all(|v| (v - 0.5).abs() < 1e-6));
    }
}
