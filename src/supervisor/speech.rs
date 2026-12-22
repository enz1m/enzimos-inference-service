//! Which speech runtime runs a model, with which arguments, and how its
//! transcript is read: whisper.cpp's `whisper-cli` for whisper models,
//! sherpa-onnx's `sherpa-onnx-offline` for Parakeet TDT and Moonshine folders.

use super::*;
use std::io::{Read as _, Seek as _, Write as _};

/// The languages Parakeet TDT 0.6B v3 transcribes (it detects which itself).
const PARAKEET_LANGUAGES: [&str; 25] = [
    "bg", "cs", "da", "de", "el", "en", "es", "et", "fi", "fr", "hr", "hu", "it", "lt", "lv", "mt",
    "nl", "pl", "pt", "ro", "ru", "sk", "sl", "sv", "uk",
];

/// How a model is run, decided before the job is admitted.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Plan {
    /// whisper-cli writes `<scratch>/transcript.json`.
    Whisper {
        cli: String,
        language: String,
        use_gpu: bool,
    },
    /// sherpa-onnx-offline prints one JSON result line on standard output.
    Sherpa {
        cli: String,
        architecture: &'static str,
    },
}

const DEFAULT_VULKAN_WHISPER_CLI: &str = "/usr/lib/enzimos-inference/speech-vulkan/whisper-cli";

pub(super) fn vulkan_cli(config: &Value) -> Option<String> {
    config["speech"]["vulkan_cli"]
        .as_str()
        .filter(|c| Path::new(c).is_file())
        .map(str::to_owned)
        .or_else(|| {
            Path::new(DEFAULT_VULKAN_WHISPER_CLI)
                .is_file()
                .then(|| DEFAULT_VULKAN_WHISPER_CLI.to_owned())
        })
}

impl Plan {
    /// The plan for `model` asked for `language` (`auto` or an ISO 639 code).
    ///
    /// # Errors
    /// The model's runtime is not installed, its architecture is unknown, or
    /// it cannot transcribe the language.
    pub(super) fn new(config: &Value, model: &str, language: &str) -> Result<Self, Failure> {
        Self::new_with_gpu(config, model, language, false)
    }

    pub(super) fn new_with_gpu(
        config: &Value,
        model: &str,
        language: &str,
        prefer_gpu: bool,
    ) -> Result<Self, Failure> {
        let item = &config["models"][model];
        let runtime = |key: &str| {
            config["speech"][key]
                .as_str()
                .filter(|c| Path::new(c).is_file())
                .map(str::to_owned)
                .ok_or_else(|| bad("speech runtime absent"))
        };
        match item.get("architecture").and_then(Value::as_str) {
            None | Some("whisper") => {
                if prefer_gpu && let Some(cli) = vulkan_cli(config) {
                    return Ok(Self::Whisper {
                        cli,
                        language: language.to_owned(),
                        use_gpu: true,
                    });
                }
                Ok(Self::Whisper {
                    cli: runtime("cli")?,
                    language: language.to_owned(),
                    use_gpu: false,
                })
            }
            Some("parakeet-tdt") => {
                if language != "auto" && !PARAKEET_LANGUAGES.contains(&language) {
                    return Err(bad(format!(
                        "Parakeet does not transcribe language '{language}'; it detects one of {}",
                        PARAKEET_LANGUAGES.join(", ")
                    )));
                }
                Ok(Self::Sherpa {
                    cli: runtime("onnx")?,
                    architecture: "parakeet-tdt",
                })
            }
            Some("moonshine") => {
                if !["auto", "en"].contains(&language) {
                    return Err(bad(format!(
                        "Moonshine transcribes English only, not language '{language}'"
                    )));
                }
                Ok(Self::Sherpa {
                    cli: runtime("onnx")?,
                    architecture: "moonshine",
                })
            }
            Some(_) => Err(bad("unsupported speech model architecture")),
        }
    }

    pub(super) fn uses_gpu(&self) -> bool {
        matches!(self, Self::Whisper { use_gpu: true, .. })
    }

    pub(super) fn cli(&self) -> &str {
        match self {
            Self::Whisper { cli, .. } | Self::Sherpa { cli, .. } => cli,
        }
    }

    pub(super) fn input(&self, audio: &[u8], scratch: &Path) -> std::io::Result<(PathBuf, Stdio)> {
        match self {
            Self::Whisper { .. } => pcm_input(audio),
            Self::Sherpa { .. } => {
                let wav = scratch.join("audio.wav");
                std::fs::write(&wav, audio)?;
                Ok((wav, Stdio::null()))
            }
        }
    }

    /// The command line for transcribing `wav` with `item` on `threads`
    /// threads, its temporary files in `scratch`.
    pub(super) fn args(
        &self,
        item: &Value,
        wav: &Path,
        scratch: &Path,
        threads: usize,
    ) -> Vec<String> {
        let path = item["path"].as_str().unwrap_or_default();
        match self {
            Self::Whisper {
                cli,
                language,
                use_gpu,
            } => {
                let mut args = vec![
                    cli.clone(),
                    "-m".into(),
                    path.into(),
                    "-f".into(),
                    wav.to_string_lossy().into_owned(),
                    "-t".into(),
                    threads.to_string(),
                ];
                if !use_gpu {
                    args.push("-ng".into());
                }
                args.extend([
                    "-l".into(),
                    language.clone(),
                    "-oj".into(),
                    "-of".into(),
                    scratch.join("transcript").to_string_lossy().into_owned(),
                ]);
                args
            }
            Self::Sherpa { cli, architecture } => {
                let file = |role: &str| {
                    Path::new(path)
                        .join(item["files"][role]["name"].as_str().unwrap_or_default())
                        .to_string_lossy()
                        .into_owned()
                };
                let mut args = vec![cli.clone(), format!("--tokens={}", file("tokens"))];
                if *architecture == "moonshine" {
                    for (flag, role) in [
                        ("moonshine-preprocessor", "preprocessor"),
                        ("moonshine-encoder", "encoder"),
                        ("moonshine-uncached-decoder", "uncached_decoder"),
                        ("moonshine-cached-decoder", "cached_decoder"),
                    ] {
                        args.push(format!("--{flag}={}", file(role)));
                    }
                } else {
                    for role in ["encoder", "decoder", "joiner"] {
                        args.push(format!("--{role}={}", file(role)));
                    }
                    args.push("--model-type=nemo_transducer".into());
                }
                args.extend([
                    format!("--num-threads={threads}"),
                    "--provider=cpu".into(),
                    "--debug=0".into(),
                    wav.to_string_lossy().into_owned(),
                ]);
                args
            }
        }
    }

    /// Where the runtime's standard output goes: a file for sherpa-onnx,
    /// which prints its result there; nowhere for whisper-cli.
    pub(super) fn output(&self, scratch: &Path) -> Option<PathBuf> {
        matches!(self, Self::Sherpa { .. }).then(|| scratch.join("output.txt"))
    }

    /// The transcript the runtime left in `scratch`.
    pub(super) fn transcript(&self, scratch: &Path) -> Option<String> {
        match self {
            Self::Whisper { .. } => {
                let raw = std::fs::read(scratch.join("transcript.json")).ok()?;
                let value: Value = serde_json::from_slice(&raw).ok()?;
                Some(
                    value["transcription"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .filter_map(|x| x["text"].as_str())
                        .collect::<String>(),
                )
            }
            Self::Sherpa { .. } => {
                let mut raw = Vec::new();
                std::fs::File::open(scratch.join("output.txt"))
                    .ok()?
                    .take(1 << 20)
                    .read_to_end(&mut raw)
                    .ok()?;
                sherpa_text(&String::from_utf8_lossy(&raw))
            }
        }
    }
}

pub(super) fn pcm_input(audio: &[u8]) -> std::io::Result<(PathBuf, Stdio)> {
    use rustix::fs::{MemfdFlags, SealFlags, fcntl_add_seals, memfd_create};
    let mut file = std::fs::File::from(memfd_create(
        "whisper-audio",
        MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING,
    )?);
    file.write_all(audio)?;
    file.rewind()?;
    fcntl_add_seals(
        &file,
        SealFlags::WRITE | SealFlags::GROW | SealFlags::SHRINK | SealFlags::SEAL,
    )?;
    Ok((PathBuf::from("/proc/self/fd/0"), Stdio::from(file)))
}

/// The text of sherpa-onnx-offline's result: its last JSON line's `text`.
pub(super) fn sherpa_text(output: &str) -> Option<String> {
    output
        .lines()
        .rev()
        .filter(|line| line.trim_start().starts_with('{'))
        .find_map(|line| serde_json::from_str::<Value>(line).ok())
        .and_then(|value| value["text"].as_str().map(str::to_owned))
}
