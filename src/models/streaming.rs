// SPDX-License-Identifier: MIT
//! Verified assets for the isolated streaming speech worker.

use super::{catalog, verify_weight};
use std::{
    fs::{self, File},
    io::{self, BufReader, Read},
    path::Path,
};

/// The installed worker and the legacy package model directory.
pub const BUNDLED: &str = "/usr/lib/enzimos-inference/streaming-speech";
const MIGRATED: &str = "/var/lib/enzimos-streaming-speech";

/// The two assets consumed by the streaming worker.
pub const ASSETS: [(&str, &str, &[&str]); 2] = [
    (
        "kroko-en-streaming",
        "Kroko English",
        &["encoder.onnx", "decoder.onnx", "joiner.onnx", "tokens.txt"],
    ),
    (
        "silero-vad",
        "Silero Voice Activity Detector",
        &["silero_vad.onnx"],
    ),
];

/// Returns whether an asset is installed, and whether it is a user download.
#[must_use]
pub fn status(store: &Path, id: &str) -> (bool, bool) {
    let Some((_, _, files)) = ASSETS.iter().find(|(name, _, _)| *name == id) else {
        return (false, false);
    };
    let has_files = |dir: &Path| files.iter().all(|name| dir.join(name).is_file());
    let downloaded = has_files(&store.join(id));
    (
        downloaded || has_files(Path::new(MIGRATED)) || has_files(Path::new(BUNDLED)),
        downloaded,
    )
}

/// Installs a validated streaming asset atomically after downloading it.
///
/// # Errors
/// Download, verification, format, or publication fails.
pub fn fetch(
    store: &Path,
    scratch: &Path,
    offer: &catalog::Offer,
    download: impl FnOnce(&str, &Path) -> Result<(), String>,
) -> Result<(), String> {
    fs::create_dir_all(store).map_err(|e| e.to_string())?;
    fs::create_dir(scratch).map_err(|e| e.to_string())?;
    let result = (|| {
        let downloaded = scratch.join("artifact");
        download(&offer.url, &downloaded)?;
        verify_weight(offer, &downloaded)?;
        let staged = tempfile::tempdir_in(scratch).map_err(|e| e.to_string())?;
        match &offer.runtime {
            catalog::Runtime::Kroko if offer.id == ASSETS[0].0 => {
                unpack(&downloaded, staged.path())
                    .map_err(|e| format!("invalid Kroko bundle: {e}"))?;
            }
            catalog::Runtime::SileroVad if offer.id == ASSETS[1].0 => {
                fs::rename(&downloaded, staged.path().join("silero_vad.onnx"))
                    .map_err(|e| e.to_string())?;
            }
            _ => return Err("unknown streaming speech asset".into()),
        }
        fs::rename(staged.path(), store.join(&offer.id)).map_err(|e| e.to_string())?;
        Ok(())
    })();
    let _ = fs::remove_dir_all(scratch);
    result
}

fn size(reader: &mut impl Read, limit: u32) -> io::Result<u64> {
    let mut bytes = [0; 4];
    reader.read_exact(&mut bytes)?;
    let bytes = u32::from_le_bytes(bytes);
    if bytes == 0 || bytes > limit {
        return Err(io::ErrorKind::InvalidData.into());
    }
    Ok(u64::from(bytes))
}

fn unpack(bundle: &Path, dest: &Path) -> io::Result<()> {
    let mut reader = BufReader::new(File::open(bundle)?);
    let length = size(&mut reader, 4096)?;
    let mut header = Vec::new();
    (&mut reader).take(length).read_to_end(&mut header)?;
    let header: serde_json::Value = serde_json::from_slice(&header)?;
    if header["id"] != "2e232c7e-a977-400e-ac93-0918a77ac9a4"
        || header["free"] != true
        || header["type"] != "zipformer2"
        || header["language"]["iso"] != "EN"
    {
        return Err(io::ErrorKind::InvalidData.into());
    }
    for (name, limit) in ASSETS[0]
        .2
        .iter()
        .zip([160_000_000, 1_000_000, 1_000_000, 100_000])
    {
        let length = size(&mut reader, limit)?;
        let mut file = File::create(dest.join(name))?;
        if io::copy(&mut (&mut reader).take(length), &mut file)? != length {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        file.sync_all()?;
    }
    if reader.read(&mut [0])? != 0 {
        return Err(io::ErrorKind::InvalidData.into());
    }
    Ok(())
}
