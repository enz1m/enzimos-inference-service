// SPDX-License-Identifier: MIT
//! enzimos-inference-models list | catalog | add PATH [--id ID] [--sha256 HEX] [--default] [--system]
//!     | fetch ID [--default] | default ID | remove ID
//!
//! Manages the account's model registry (`~/.config/enzimos/inference.json`):
//! a model is added from a file or folder the user chose (a MiniCPM or other
//! GGUF, a whisper.cpp speech model, or a sherpa-onnx Parakeet TDT or Moonshine
//! folder), checked, kept read-only under `~/.local/share/enzimos/models` and
//! registered by its digest. `--system` registers a model the system installed
//! (root-owned, such as /usr/share/enzimos/models) where it is, without a copy.
//! Downloads from the signed catalog are verified before registration. `--default` and `default` choose the text
//! model the service answers with, or the speech model dictation uses. The
//! running service is restarted to pick the change up.
use enzimos_inference_service::models::{self, catalog, streaming};
use std::io::{self, Write as _};
use std::os::unix::fs::OpenOptionsExt as _;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;

const USAGE: &str = "usage: enzimos-inference-models setup | list | catalog | refresh-catalog | fetch-projectors | add PATH [--id ID] [--sha256 HEX] [--default] [--system] | fetch ID [--default] | default ID | remove ID | catalog-v2 refresh | catalog-v2 install ID [--allow-metered] | catalog-v2 remove ID | catalog-v2 discard-unfinished | catalog-v2 recommended";

fn home(var: &str, fallback: &str) -> Option<PathBuf> {
    std::env::var_os(var)
        .map(PathBuf::from)
        .filter(|path| path.is_absolute())
        .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(fallback)))
}

/// Continues a partial `file` where the server allows it. `StorageFull` when
/// curl could not write it.
/// `part` is what the whole download has before this file, and its full size.
fn download(url: &str, file: &std::path::Path, bytes: u64, part: (u64, u64)) -> io::Result<()> {
    const WRITE_ERROR: i32 = 23;
    const NO_RANGES: i32 = 33;
    let mut status = curl(url, file, bytes, part)?;
    if status.code() == Some(NO_RANGES) {
        std::fs::remove_file(file)?;
        status = curl(url, file, bytes, part)?;
    }
    if status.success() {
        let _ = writeln!(io::stdout(), "verifying");
        return Ok(());
    }
    let kind = if status.code() == Some(WRITE_ERROR) {
        io::ErrorKind::StorageFull
    } else {
        io::ErrorKind::Other
    };
    Err(io::Error::new(
        kind,
        format!("the download failed ({status})"),
    ))
}

/// Runs curl and reports how much of `file` is there.
fn curl(
    url: &str,
    file: &std::path::Path,
    bytes: u64,
    (before, total): (u64, u64),
) -> io::Result<std::process::ExitStatus> {
    let mut curl = catalog::curl()
        .args([
            "--speed-limit",
            "1024",
            "--speed-time",
            "45",
            "--max-filesize",
            &bytes.to_string(),
            "--continue-at",
            "-",
            "--output",
        ])
        .arg(file)
        .arg(url)
        .spawn()
        .map_err(|error| io::Error::new(error.kind(), format!("curl: {error}")))?;
    let mut previous = None;
    loop {
        if let Some(status) = curl.try_wait()? {
            return Ok(status);
        }
        if let Ok(meta) = file.metadata() {
            let done = before + meta.len().min(bytes);
            if previous != Some(done) {
                let _ = writeln!(std::io::stdout(), "progress\t{done}\t{total}");
                previous = Some(done);
            }
        }
        std::thread::sleep(Duration::from_millis(500));
    }
}

fn registry_lock(config_dir: &std::path::Path) -> Result<std::fs::File, String> {
    std::fs::create_dir_all(config_dir).map_err(|error| error.to_string())?;
    let lock = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .open(config_dir.join("inference-models.lock"))
        .map_err(|error| error.to_string())?;
    lock.try_lock()
        .map_err(|_| "another model change is in progress")?;
    Ok(lock)
}

fn unmetered() -> bool {
    let output = |args: &[&str]| {
        std::process::Command::new("/usr/bin/busctl")
            .args([
                "--system",
                "--timeout=5s",
                "get-property",
                "org.freedesktop.NetworkManager",
                "/org/freedesktop/NetworkManager",
                "org.freedesktop.NetworkManager",
            ])
            .args(args)
            .output()
            .ok()
            .filter(|output| output.status.success())
            .map(|output| output.stdout)
    };
    output(&["State"])
        .is_some_and(|state| matches!(state.as_slice(), b"u 50\n" | b"u 60\n" | b"u 70\n"))
        && output(&["Metered"])
            .is_some_and(|metered| matches!(metered.as_slice(), b"u 2\n" | b"u 4\n"))
}

fn report(result: Result<(), String>) -> ExitCode {
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("enzimos-inference-models: {error}");
            ExitCode::FAILURE
        }
    }
}

fn flags(default: bool, removable: bool) -> &'static str {
    match (default, removable) {
        (true, true) => "default,removable",
        (true, false) => "default",
        (false, true) => "removable",
        (false, false) => "-",
    }
}

fn has_legacy_models(registry: &serde_json::Value) -> bool {
    registry["models"].as_object().is_some_and(|models| {
        models.values().any(|model| {
            model["path"]
                .as_str()
                .is_some_and(|path| std::path::Path::new(path).exists())
        })
    })
}

fn sync_catalog_timer(
    config_dir: &std::path::Path,
    data_home: &std::path::Path,
) -> Result<(), String> {
    let legacy = match std::fs::read(config_dir.join("inference.json")) {
        Ok(raw) => has_legacy_models(&serde_json::from_slice(&raw).map_err(|e| e.to_string())?),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => false,
        Err(error) => return Err(error.to_string()),
    };
    let v2 = models::catalog_v2::Store::for_user()?.registry()?;
    let streaming = data_home.join("enzimos/streaming-speech");
    let installed = legacy
        || !v2.models.is_empty()
        || streaming::ASSETS
            .iter()
            .any(|(id, _, _)| streaming::status(&streaming, id).0);
    set_catalog_timer(std::path::Path::new("/usr/bin/systemctl"), installed)
}

fn set_catalog_timer(systemctl: &std::path::Path, installed: bool) -> Result<(), String> {
    let status = std::process::Command::new(systemctl)
        .args([
            "--user",
            "--no-block",
            if installed { "start" } else { "stop" },
            "enzimos-model-catalog.timer",
        ])
        .status()
        .map_err(|error| format!("could not update catalog timer: {error}"))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("could not update catalog timer ({status})"))
    }
}

/// Reschedules the catalog timer after a model change. A failure leaves the
/// change in place and is retried at the next model change or sign-in.
fn reschedule_catalog(config_dir: &std::path::Path, data_home: &std::path::Path) {
    if let Err(error) = sync_catalog_timer(config_dir, data_home) {
        warn(&format!(
            "catalog refresh not rescheduled ({error}); retrying at the next model change or sign-in"
        ));
    }
}

/// Writes a warning to stderr and to the journal, since callers such as
/// Settings discard the tool's stderr when the command itself succeeds.
fn warn(message: &str) {
    eprintln!("enzimos-inference-models: {message}");
    let entry = format!(
        "PRIORITY=4\nSYSLOG_IDENTIFIER=enzimos-inference-models\nMESSAGE={}\n",
        message.replace('\n', " ")
    );
    if let Ok(socket) = std::os::unix::net::UnixDatagram::unbound() {
        let _ = socket.send_to(entry.as_bytes(), "/run/systemd/journal/socket");
    }
}

fn recent(file: &std::fs::Metadata, interval: Duration) -> bool {
    file.modified()
        .and_then(|time| time.elapsed().map_err(std::io::Error::other))
        .is_ok_and(|age| age < interval)
}

fn catalogs_recent(state: &std::path::Path) -> bool {
    ["model-catalog.json", models::catalog_v2::install::CACHE]
        .iter()
        .all(|name| {
            state
                .join(name)
                .metadata()
                .is_ok_and(|metadata| recent(&metadata, Duration::from_secs(86_400)))
        })
}

#[test]
fn fetching_service_models_first_does_not_delay_the_chat_catalog() {
    let dir = tempfile::tempdir().unwrap();
    let state = dir.path();
    std::fs::write(state.join(models::catalog_v2::install::CACHE), []).unwrap();
    assert!(!catalogs_recent(state));
    std::fs::write(state.join("model-catalog.json"), []).unwrap();
    assert!(catalogs_recent(state));
}

fn refresh_catalog_on_browse(state: &std::path::Path) -> std::io::Result<()> {
    if catalogs_recent(state) {
        return Ok(());
    }

    std::fs::create_dir_all(state)?;
    let lease = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .open(state.join("catalog-browse.lock"))?;
    if lease.try_lock().is_err() {
        return Ok(());
    }
    let metadata = lease.metadata()?;
    if metadata.len() != 0 && recent(&metadata, Duration::from_secs(300)) {
        return Ok(());
    }
    if std::process::Command::new("/usr/bin/systemctl")
        .args([
            "--user",
            "--no-block",
            "start",
            "enzimos-model-catalog.service",
        ])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()?
        .success()
    {
        lease.set_len(1)?;
        lease.set_modified(std::time::SystemTime::now())?;
    }
    Ok(())
}

fn main() -> ExitCode {
    let mut raw = std::env::args_os().skip(1);
    let first = raw
        .next()
        .and_then(|arg| arg.into_string().ok())
        .unwrap_or_default();
    let source = (first == "add")
        .then(|| raw.next())
        .flatten()
        .map(PathBuf::from);
    let remaining: Result<Vec<_>, _> = raw.map(std::ffi::OsString::into_string).collect();
    let Ok(remaining) = remaining else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    let args = [first].into_iter().chain(remaining).collect::<Vec<_>>();
    let (Some(config_home), Some(data_home)) = (
        home("XDG_CONFIG_HOME", ".config"),
        home("XDG_DATA_HOME", ".local/share"),
    ) else {
        eprintln!("enzimos-inference-models: no home directory");
        return ExitCode::FAILURE;
    };
    let config_dir = config_home.join("enzimos");
    if args == ["sync-catalog-timer"] {
        // Runs when the session starts. A recent download can still be continued.
        let age = Duration::from_secs(7 * 24 * 60 * 60);
        if let Ok(store) = enzimos_inference_service::models::catalog_v2::Store::for_user() {
            store.discard_unfinished(age);
        }
        catalog::discard_unfinished(&data_home.join("enzimos/models"), age);
        return report(sync_catalog_timer(&config_dir, &data_home));
    }
    let Some(state_home) = home("XDG_STATE_HOME", ".local/state") else {
        return report(Err("no state directory".into()));
    };
    let cache = state_home.join("enzimos-inference/model-catalog.json");
    let catalog = catalog::Source::default();
    #[cfg(feature = "catalog-fixture")]
    let (origin, keyring, signer) = (
        std::env::var("ENZIMOS_FIXTURE_CATALOG_ORIGIN").ok(),
        std::env::var_os("ENZIMOS_FIXTURE_CATALOG_KEYRING").map(PathBuf::from),
        std::env::var("ENZIMOS_FIXTURE_CATALOG_SIGNER").ok(),
    );
    #[cfg(feature = "catalog-fixture")]
    let (catalog, fixture) = match (origin.as_deref(), keyring.as_deref(), signer.as_deref()) {
        (Some(origin), Some(keyring), Some(signer)) => {
            (catalog::Source::fixture(origin, keyring, signer), true)
        }
        _ => (catalog, false),
    };
    #[cfg(not(feature = "catalog-fixture"))]
    let fixture = false;

    if args == ["refresh-catalog"] {
        return if fixture || unmetered() {
            // The refresh has a short time limit, so larger downloads run beside it.
            let _ = std::process::Command::new("/usr/bin/systemd-run")
                .args(["--user", "--quiet", "--collect", "--no-block"])
                .args(["--unit=enzimos-model-projectors", "--property=UMask=0077"])
                .args(["/usr/bin/enzimos-inference-models", "fetch-projectors"])
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status();
            report(catalog.refresh(&cache))
        } else {
            ExitCode::SUCCESS
        };
    }
    if args == ["fetch-projectors"] {
        return report(fetch_projectors(&config_dir));
    }
    if args.first().map(String::as_str) == Some("catalog-v2") {
        let result = catalog_v2_command(&args[1..], &state_home, fixture || unmetered());
        // Listing changes nothing, and Settings repeats it while open.
        if result.is_ok() && args[1..] != ["recommended"] {
            reschedule_catalog(&config_dir, &data_home);
        }
        return report(result);
    }
    if args == ["setup"] {
        let runtime_dir = std::env::var_os("XDG_RUNTIME_DIR")
            .map(PathBuf::from)
            .filter(|path| path.is_absolute())
            .ok_or_else(|| "no absolute XDG_RUNTIME_DIR".to_owned());
        return match runtime_dir.and_then(|dir| models::setup(&config_dir, &dir)) {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) => {
                eprintln!("enzimos-inference-models: {error}");
                ExitCode::FAILURE
            }
        };
    }
    let _lock = if matches!(
        args.first().map(String::as_str),
        Some("add" | "fetch" | "default" | "remove" | "discard-partial")
    ) {
        match registry_lock(&config_dir) {
            Ok(lock) => Some(lock),
            Err(error) => {
                eprintln!("enzimos-inference-models: {error}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        None
    };
    let path = config_dir.join("inference.json");
    let store = data_home.join("enzimos/models");
    let streaming_store = data_home.join("enzimos/streaming-speech");
    if args == ["discard-partial"] {
        catalog::discard_unfinished(&store, Duration::ZERO);
        return report(discard_scratch(&store));
    }
    if let Some(id) = args.get(1)
        && streaming::ASSETS.iter().any(|(asset, _, _)| *asset == id)
    {
        let (installed, removable) = streaming::status(&streaming_store, id);
        let result = match args.first().map(String::as_str) {
            Some("fetch") if args.len() == 2 => {
                if installed {
                    return ExitCode::SUCCESS;
                }
                (|| {
                    let offers = catalog.offers(&cache)?;
                    let offer = offers
                        .iter()
                        .find(|offer| &offer.id == id && offer.kind == catalog::Kind::Streaming)
                        .filter(|offer| offer.available(&serde_json::Value::Null))
                        .ok_or("streaming speech asset or runtime unavailable")?;
                    std::fs::create_dir_all(&store).map_err(|error| error.to_string())?;
                    discard_scratch(&store)?;
                    streaming::fetch(
                        &streaming_store,
                        &store.join(".catalog-download"),
                        offer,
                        |_, path| {
                            catalog::download_to(&store, offer, path, |url, file, bytes| {
                                download(url, file, bytes, (0, bytes))
                            })
                        },
                    )
                })()
            }
            Some("remove") if args.len() == 2 && removable => {
                std::fs::remove_dir_all(streaming_store.join(id)).map_err(|error| error.to_string())
            }
            _ => Err("invalid streaming speech asset operation".into()),
        };
        if result.is_ok() {
            let _ = std::process::Command::new("/usr/bin/systemctl")
                .args([
                    "--user",
                    "--no-block",
                    "restart",
                    "enzimos-streaming-speech.service",
                ])
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status();
            reschedule_catalog(&config_dir, &data_home);
        }
        return report(result);
    }
    let mut config = match std::fs::read(&path) {
        Ok(raw) => match serde_json::from_slice(&raw) {
            Ok(config) => config,
            Err(_) => {
                eprintln!(
                    "enzimos-inference-models: {} is not valid JSON",
                    path.display()
                );
                return ExitCode::FAILURE;
            }
        },
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            models::fresh_config(std::path::Path::new(models::RUNTIMES))
        }
        Err(error) => {
            eprintln!("enzimos-inference-models: cannot read registry: {error}");
            return ExitCode::FAILURE;
        }
    };
    models::adopt_runtimes(&mut config, std::path::Path::new(models::RUNTIMES));
    let (mut removed, mut projector) = (None, None);
    let result = match args.first().map(String::as_str) {
        Some("list") if args.len() == 1 => {
            let mut out = std::io::stdout();
            for (name, item) in config["models"].as_object().into_iter().flatten() {
                let default = if config["default_model"] == *name
                    || config["default_speech_model"] == *name
                {
                    " (default)"
                } else {
                    ""
                };
                let _ = writeln!(
                    out,
                    "{name}\t{}\t{}{default}",
                    item["kind"].as_str().unwrap_or("llm"),
                    item["path"].as_str().unwrap_or_default()
                );
            }
            return ExitCode::SUCCESS;
        }
        Some("add") if source.is_some() => {
            let mut id = None;
            let mut sha = None;
            let mut default = false;
            let mut system = false;
            let mut rest = args[1..].iter();
            let mut bad = false;
            while let Some(flag) = rest.next() {
                match flag.as_str() {
                    "--id" => id = rest.next().cloned(),
                    "--sha256" => sha = rest.next().cloned(),
                    "--default" => default = true,
                    "--system" => system = true,
                    _ => bad = true,
                }
            }
            if bad {
                eprintln!("{USAGE}");
                return ExitCode::from(2);
            }
            let Some(source) = source.as_deref() else {
                return ExitCode::from(2);
            };
            if !system {
                let budget = home("XDG_STATE_HOME", ".local/state")
                    .and_then(|dir| {
                        std::fs::read(dir.join("enzimos-inference/preferences.json")).ok()
                    })
                    .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
                    .and_then(|prefs| prefs["memory_mib"].as_f64())
                    .filter(|mib| {
                        (enzimos_inference_service::policy::MIN_MEMORY_MIB as f64
                            ..=enzimos_inference_service::policy::MAX_MEMORY_MIB as f64)
                            .contains(mib)
                    })
                    .unwrap_or_else(|| enzimos_inference_service::policy::memory_mib(&config));
                if let Err(error) = models::check_import(&config, source, budget) {
                    eprintln!("enzimos-inference-models: {error}");
                    return ExitCode::FAILURE;
                }
            }
            models::add(
                &mut config,
                if system {
                    models::Keep::Installed { owner: 0 }
                } else {
                    models::Keep::Copy(&store)
                },
                source,
                id.as_deref(),
                sha.as_deref(),
                default,
            )
            .map(|alias| format!("added {alias}"))
        }
        Some("catalog") if args.len() == 1 => {
            // Optional models supplement the signed catalogue. Alone they
            // have neither a recommended chat model nor Voice Typing.
            let offers = catalog.offers(&cache).or_else(|error| {
                if fixture || !unmetered() {
                    return Err(error);
                }
                catalog.refresh(&cache)?;
                catalog.offers(&cache)
            });
            let mut offers = match offers {
                Ok(offers) => offers,
                Err(error) => return report(Err(error)),
            };
            if !fixture && let Some(state) = cache.parent() {
                let _ = refresh_catalog_on_browse(state);
            }
            let mut out = std::io::stdout();
            if !fixture {
                catalog::include_optional(&mut offers, &config);
            }
            for offer in &offers {
                let (bundled_or_downloaded, streaming_removable) =
                    streaming::status(&streaming_store, &offer.id);
                let added = bundled_or_downloaded || config["models"].get(&offer.id).is_some();
                let state = if added {
                    "added"
                } else if offer.available(&config) {
                    "available"
                } else {
                    "requires-runtime"
                };
                let _ = writeln!(
                    out,
                    "{}\t{}\t{} MB\t{}\t{state}\t{}\t{}",
                    offer.id,
                    offer.title,
                    (offer.bytes + projector_bytes(offer)).div_ceil(1_000_000),
                    offer.description,
                    match offer.kind {
                        catalog::Kind::Speech => "speech",
                        catalog::Kind::Streaming => "streaming",
                        _ => "text",
                    },
                    flags(
                        offer.default,
                        streaming_removable
                            || config["models"][&offer.id]["catalog_download"] == true
                    ),
                );
            }
            for (id, item) in config["models"].as_object().into_iter().flatten() {
                if offers.iter().any(|offer| &offer.id == id) {
                    continue;
                }
                let title = item["title"].as_str().unwrap_or(id);
                let size = item["path"]
                    .as_str()
                    .and_then(|path| std::fs::metadata(path).ok())
                    .filter(|metadata| metadata.is_file())
                    .map_or_else(
                        || "—".to_owned(),
                        |metadata| format!("{} MB", metadata.len().div_ceil(1_000_000)),
                    );
                let kind = if item["kind"] == "speech" {
                    "speech"
                } else {
                    "text"
                };
                let default =
                    config["default_model"] == *id || config["default_speech_model"] == *id;
                let _ = writeln!(
                    out,
                    "{id}\t{title}\t{size}\t—\tadded\t{kind}\t{}",
                    flags(default, item["catalog_download"] == true)
                );
            }
            for (id, title, _) in streaming::ASSETS {
                let (installed, removable) = streaming::status(&streaming_store, id);
                if installed && !offers.iter().any(|offer| offer.id == id) {
                    let _ = writeln!(
                        out,
                        "{id}\t{title}\t—\t—\tadded\tstreaming\t{}",
                        flags(false, removable)
                    );
                }
            }
            return ExitCode::SUCCESS;
        }
        Some("fetch") if (2..=3).contains(&args.len()) => {
            let default = match args.get(2).map(String::as_str) {
                None => false,
                Some("--default") => true,
                Some(_) => {
                    eprintln!("{USAGE}");
                    return ExitCode::from(2);
                }
            };
            fetch(&mut config, &store, &catalog, &cache, &args[1], default)
        }
        Some("default") if args.len() == 2 => {
            models::set_default(&mut config, &args[1]).map(|()| format!("default {}", args[1]))
        }
        Some("remove") if args.len() == 2 => {
            let item = &config["models"][&args[1]];
            projector = models::projector(item).map(|(_, path)| path);
            removed = item["path"].as_str().map(PathBuf::from).filter(|path| {
                let Some(digest) = item["sha256"]
                    .as_str()
                    .filter(|digest| enzimos_inference_service::policy::hex64(digest))
                else {
                    return false;
                };
                item["catalog_download"] == true
                    && path.parent() == Some(store.as_path())
                    && (path.file_name().and_then(|name| name.to_str()) == Some(digest)
                        || (path.file_stem().and_then(|name| name.to_str()) == Some(digest)
                            && path.extension().is_some_and(|extension| {
                                extension == "gguf" || extension == "bin"
                            })))
            });
            models::remove(&mut config, &args[1]).map(|()| format!("removed {}", args[1]))
        }
        _ => {
            eprintln!("{USAGE}");
            return ExitCode::from(2);
        }
    };
    match result.and_then(|message| models::save(&config, &path).map(|()| message)) {
        Ok(message) => {
            if let Some(path) = removed
                && config["models"].as_object().is_none_or(|items| {
                    items
                        .values()
                        .all(|item| item["path"].as_str().map(std::path::Path::new) != Some(&path))
                })
            {
                let result = std::fs::symlink_metadata(&path).and_then(|metadata| {
                    if metadata.is_dir() {
                        use std::os::unix::fs::PermissionsExt as _;
                        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o700))?;
                        std::fs::remove_dir_all(&path)
                    } else {
                        std::fs::remove_file(&path)
                    }
                });
                if let Err(error) = result
                    && error.kind() != std::io::ErrorKind::NotFound
                {
                    eprintln!("enzimos-inference-models: could not reclaim model storage: {error}");
                }
                if let Some(projector) = projector {
                    let _ = std::fs::remove_file(projector);
                }
            }
            let _ = writeln!(std::io::stdout(), "{message}");
            // Restart so inference reparses the registry.
            let _ = std::process::Command::new("systemctl")
                .args(["--user", "restart", "enzimos-inference.service"])
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status();
            reschedule_catalog(&config_dir, &data_home);
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("enzimos-inference-models: {error}");
            ExitCode::FAILURE
        }
    }
}

/// Completes models that were downloaded before their projector was offered.
fn fetch_projectors(config_dir: &std::path::Path) -> Result<(), String> {
    let raw = match std::fs::read(config_dir.join("inference.json")) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        raw => raw.map_err(|error| error.to_string())?,
    };
    let config: serde_json::Value = serde_json::from_slice(&raw).map_err(|e| e.to_string())?;
    for item in config["models"]
        .as_object()
        .into_iter()
        .flatten()
        .map(|(_, item)| item)
    {
        if item["catalog_download"] == true {
            models::fetch_projector(item, |url, file, bytes| {
                download(url, file, bytes, (0, bytes))
            })?;
        }
    }
    Ok(())
}

fn projector_bytes(offer: &catalog::Offer) -> u64 {
    catalog::projector(&offer.sha256).map_or(0, |projector| projector.bytes)
}

/// The model answers text without its projector, so a failure is only reported.
fn complete(item: &serde_json::Value, before: u64) {
    let result = models::fetch_projector(item, |url, file, bytes| {
        download(url, file, bytes, (before, before + bytes))
    });
    if let Err(error) = result {
        warn(&format!("the model cannot read pictures yet: {error}"));
    }
}

fn fetch(
    config: &mut serde_json::Value,
    store: &std::path::Path,
    catalog: &catalog::Source<'_>,
    cache: &std::path::Path,
    id: &str,
    default: bool,
) -> Result<String, String> {
    if config["models"].get(id).is_some() {
        if default {
            models::set_default(config, id)?;
        }
        complete(&config["models"][id], 0);
        return Ok(format!("added {id}"));
    }
    let offers = if catalog::package_offer(id) {
        let mut offers = Vec::new();
        catalog::include_optional(&mut offers, config);
        offers
    } else {
        catalog.offers(cache)?
    };
    let offer = offers
        .iter()
        .find(|offer| offer.id == id)
        .filter(|offer| offer.available(config))
        .ok_or_else(|| "the selected model or its runtime is unavailable".to_owned())?;
    std::fs::create_dir_all(store).map_err(|error| error.to_string())?;
    let scratch = store.join(".catalog-download");
    discard_scratch(store)?;
    let total = offer.bytes + projector_bytes(offer);
    let alias = models::fetch(config, store, &scratch, offer, default, |_, path| {
        catalog::download_to(store, offer, path, |url, file, bytes| {
            download(url, file, bytes, (0, total))
        })
    })?;
    complete(&config["models"][&alias], offer.bytes);
    Ok(format!("added {alias}"))
}

fn discard_scratch(store: &std::path::Path) -> Result<(), String> {
    match std::fs::remove_dir_all(store.join(".catalog-download")) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.to_string()),
    }
}

/// `catalog-v2 refresh | install ID | remove ID | discard-unfinished | recommended`. Runs outside the inference
/// sandbox (inference has no network and a read-only home): inference starts
/// it in a transient unit for `Control.InstallModel` / `RemoveModel`.
/// `install` prints `progress DONE TOTAL` lines (bytes) on stdout.
/// `recommended` lists the suggested default for each capability.
fn catalog_v2_command(
    args: &[String],
    state_home: &std::path::Path,
    may_download: bool,
) -> Result<(), String> {
    use enzimos_inference_service::models::catalog_v2;
    #[cfg(feature = "catalog-fixture")]
    let fixture = (
        std::env::var("ENZIMOS_FIXTURE_CATALOG_V2_ORIGIN").ok(),
        std::env::var_os("ENZIMOS_FIXTURE_CATALOG_V2_KEYRING").map(PathBuf::from),
        std::env::var("ENZIMOS_FIXTURE_CATALOG_V2_SIGNER").ok(),
    );
    #[cfg(feature = "catalog-fixture")]
    let signers: Vec<&str> = fixture.2.as_deref().into_iter().collect();
    #[cfg(feature = "catalog-fixture")]
    let source = match (&fixture.0, &fixture.1) {
        (Some(origin), Some(keyring)) => catalog_v2::Source::fixture(origin, keyring, &signers),
        _ => catalog_v2::Source::default(),
    };
    #[cfg(not(feature = "catalog-fixture"))]
    let source = catalog_v2::Source::default();
    let cache = state_home
        .join("enzimos-inference")
        .join(catalog_v2::install::CACHE);
    let now = catalog_v2::now();
    let store = catalog_v2::Store::for_user()?;
    match args {
        [cmd] if cmd == "refresh" => {
            if !may_download {
                return Ok(());
            }
            let verified = source.refresh(&cache, now).map_err(|e| e.to_string())?;
            store.apply_revocations(&verified).map(|_| ())
        }
        [cmd, id, rest @ ..]
            if cmd == "install" && (rest.is_empty() || rest == ["--allow-metered"]) =>
        {
            if rest.is_empty() && !may_download {
                return Err("metered network: downloads need allow_metered".into());
            }
            let verified = match source.open(&cache, now) {
                Ok(v) if !v.expired => v,
                _ => source.refresh(&cache, now).map_err(|e| e.to_string())?,
            };
            let total: u64 = verified
                .offer(id, CLIENT_VERSION)
                .map_or(0, catalog_v2::Offer::bytes);
            let mut done = 0u64;
            let mut out = std::io::stdout();
            let _ = writeln!(out, "progress 0 {total}");
            store
                .install(&verified, id, CLIENT_VERSION, |file, dest| {
                    catalog_v2::install::curl_download(file, dest)?;
                    done += file.bytes;
                    let _ = writeln!(out, "progress {done} {total}");
                    let _ = out.flush();
                    Ok(())
                })
                .map(|_| ())
        }
        [cmd, id] if cmd == "remove" => store.remove(id),
        [cmd] if cmd == "discard-unfinished" => {
            store.discard_unfinished(std::time::Duration::ZERO);
            Ok(())
        }
        [cmd] if cmd == "recommended" => {
            let verified = match source.open(&cache, now) {
                Ok(v) if !v.expired || !may_download => v,
                Ok(_) => source.refresh(&cache, now).map_err(|e| e.to_string())?,
                Err(_) if may_download => source.refresh(&cache, now).map_err(|e| e.to_string())?,
                Err(e) => return Err(e.to_string()),
            };
            let registry = store.registry()?;
            let mut out = std::io::stdout();
            out.write_all(recommended(&verified, &registry).as_bytes())
                .map_err(|e| e.to_string())
        }
        _ => Err(USAGE.into()),
    }
}

/// One line per capability an offer is the suggested default for:
/// `ID<TAB>CAPABILITY<TAB>BYTES<TAB>STATE<TAB>TITLE`. STATE is `installed`
/// when any installed bundle already serves the capability, else `available`.
fn recommended(
    verified: &enzimos_inference_service::models::catalog_v2::Verified,
    registry: &enzimos_inference_service::models::catalog_v2::install::Registry,
) -> String {
    use std::fmt::Write as _;
    let mut lines = String::new();
    for offer in verified.offers(CLIENT_VERSION) {
        for capability in offer
            .default_for
            .iter()
            .filter(|capability| offer.capabilities.contains(capability))
        {
            let served = registry
                .models
                .values()
                .any(|model| model.capabilities.contains(capability));
            let title: String = offer.title.chars().filter(|c| !c.is_control()).collect();
            let _ = writeln!(
                lines,
                "{}\t{capability}\t{}\t{}\t{title}",
                offer.id,
                offer.bytes(),
                if served { "installed" } else { "available" },
            );
        }
    }
    lines
}

/// The client version compared with offers' `min_client`.
const CLIENT_VERSION: &str = env!("CARGO_PKG_VERSION");
