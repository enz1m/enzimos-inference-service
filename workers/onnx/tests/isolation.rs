// SPDX-License-Identifier: MIT
//! Confinement with the real runtime, load refusals, hostile inputs,
//! cancellation, timeouts and crash isolation.
mod common;
use common::*;
use enzimos_ai_ipc::{Capability, ErrorName, Frame, Message, ModelFile};
use std::process::Command;

fn failure(m: Message) -> enzimos_ai_ipc::Failure {
    match m {
        Message::Failed { failure, .. } => failure,
        other => panic!("expected Failed, got {other:?}"),
    }
}

/// The worker confines itself, runs ORT's thread pool under the filter, and
/// then cannot open files, make sockets, exec or signal its parent.
#[test]
fn self_test_under_real_runtime() {
    let (Some(ort), Ok(_)) = (
        ort_path(),
        std::fs::metadata(models_dir().join("pp-ocrv5-mobile-en/det.onnx")),
    ) else {
        eprintln!("skipped: runtime or model missing");
        return;
    };
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_enzimos-ai-onnx"));
    cmd.arg("--self-test")
        .arg(models_dir().join("pp-ocrv5-mobile-en/det.onnx"))
        .env("ORT_DYLIB_PATH", &ort);
    if let Some(dir) = std::path::Path::new(&ort)
        .parent()
        .filter(|d| !d.starts_with("/usr"))
    {
        cmd.env("LD_LIBRARY_PATH", dir);
    }
    let out = cmd.output().expect("self-test");
    let text = String::from_utf8_lossy(&out.stdout);
    eprintln!("{text}{}", String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success());
    for line in [
        "landlock=Full",
        "inference with 2 threads: ok",
        "open /etc/passwd: denied",
        "open model path again: denied",
        "list /: denied",
        "write /tmp: denied",
        "socket inet: denied",
        "socket unix: denied",
        "exec /bin/true: denied",
        "signal parent: denied",
        "memfd output: ok",
    ] {
        assert!(text.contains(line), "missing {line:?}");
    }
}

fn load_raw(profile: &str, files: Vec<(String, std::fs::File, String)>) -> Option<Message> {
    let ort = ort_path()?;
    let (mut child, mut chan) = start(&ort);
    let mut fds = Vec::new();
    let mut list = Vec::new();
    for (role, f, sha) in files {
        list.push(ModelFile {
            role,
            fd: fds.len() as u32,
            sha256: sha,
        });
        fds.push(f.into());
    }
    chan.send(Frame::with_fds(
        Message::Load {
            model: "m".into(),
            profile: profile.into(),
            files: list,
            threads: 1,
        },
        fds,
    ))
    .expect("load");
    let reply = chan.recv().expect("reply").message;
    // A failed load ends the worker.
    let status = child.wait().expect("wait");
    assert!(!status.success());
    Some(reply)
}

#[test]
fn load_refusals() {
    let dir = models_dir().join("pp-ocrv5-mobile-en");
    let open = |f: &str| std::fs::File::open(dir.join(f)).ok();
    let (Some(det), Some(rec), Some(dict)) = (open("det.onnx"), open("rec.onnx"), open("rec.yml"))
    else {
        eprintln!("skipped: model missing");
        return;
    };
    let sha = |role: &str| {
        manifest()
            .into_iter()
            .find(|e| e.model == "pp-ocrv5-mobile-en" && e.role == role)
            .expect("row")
            .sha256
    };
    // Wrong hash for rec.
    let Some(m) = load_raw(
        "ocr-ppocr-v5",
        vec![
            ("det".into(), det.try_clone().expect("dup"), sha("det")),
            ("rec".into(), rec.try_clone().expect("dup"), sha("det")),
            ("dict".into(), dict.try_clone().expect("dup"), sha("dict")),
        ],
    ) else {
        return;
    };
    let f = failure(m);
    assert_eq!(
        (f.error, f.message.as_str()),
        (ErrorName::InvalidInput, "model-hash-mismatch")
    );
    // Unknown profile.
    let f = failure(load_raw("ocr-tesseract", vec![]).expect("ran"));
    assert_eq!(f.error, ErrorName::Unsupported);
    // Missing role.
    let f = failure(load_raw("ocr-ppocr-v5", vec![("det".into(), det, sha("det"))]).expect("ran"));
    assert_eq!(f.error, ErrorName::InvalidInput);
}

#[test]
fn hostile_inputs_fail_cleanly_and_the_worker_survives() {
    let Some(mut w) = spawn("pp-ocrv5-mobile-en") else {
        return;
    };
    let page = fixture("ocr-page.png");
    // Truncated PNG, garbage, a decompression bomb header, a GIF, and a raw
    // image whose stride does not cover its width.
    let mut ihdr = Vec::from(&b"IHDR"[..]);
    ihdr.extend_from_slice(&16_000u32.to_be_bytes());
    ihdr.extend_from_slice(&16_000u32.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    let mut bomb = Vec::from(&b"\x89PNG\r\n\x1a\n\0\0\0\r"[..]);
    bomb.extend_from_slice(&ihdr);
    bomb.extend_from_slice(&crc32(&ihdr).to_be_bytes());
    // A first IDAT (a zlib stream of zeros) so the header parse completes:
    // the pixels would need 768 MB, the compressed data is a few bytes.
    let idat = [
        &b"IDAT"[..],
        &[0x78, 0x9c, 0x63, 0x00, 0x00, 0x00, 0x01, 0x00, 0x01],
    ]
    .concat();
    bomb.extend_from_slice(&((idat.len() - 4) as u32).to_be_bytes());
    bomb.extend_from_slice(&idat);
    bomb.extend_from_slice(&crc32(&idat).to_be_bytes());
    let cases: Vec<(Vec<u8>, ErrorName)> = vec![
        (page[..page.len() / 2].to_vec(), ErrorName::InvalidInput),
        (b"not an image at all".to_vec(), ErrorName::InvalidInput),
        (bomb, ErrorName::TooLarge),
        (
            b"GIF89a\x01\x00\x01\x00\x00\x00\x00;".to_vec(),
            ErrorName::Unsupported,
        ),
    ];
    for (i, (bytes, want)) in cases.into_iter().enumerate() {
        let mut j = job(i as u64 + 1, Capability::Ocr);
        j.input = Some(encoded_input(&bytes));
        let f = failure(run(&mut w, j, vec![sealed(&bytes)]).0);
        assert_eq!(f.error, want, "case {i}: {f:?}");
    }
    let mut j = job(10, Capability::Ocr);
    j.input = Some(enzimos_ai_ipc::Input {
        format: "rgba8".into(),
        bytes: 64,
        width: Some(4),
        height: Some(4),
        stride: Some(12),
        channels: None,
    });
    assert_eq!(
        failure(run(&mut w, j, vec![sealed(&[0; 64])]).0).error,
        ErrorName::InvalidInput
    );
    // Wrong capability for this worker.
    let j = job(11, Capability::Embeddings);
    assert_eq!(
        failure(run(&mut w, j, vec![]).0).error,
        ErrorName::Unsupported
    );
    // Still serving.
    let mut j = job(12, Capability::Ocr);
    j.input = Some(encoded_input(&page));
    let r = done(run(&mut w, j, vec![sealed(&page)]).0);
    assert!(
        r["text"]
            .as_str()
            .expect("text")
            .starts_with("Quarterly Garden Report")
    );
}

#[test]
fn cancel_and_timeout() {
    let Some(mut w) = spawn("isnet-general-use") else {
        return;
    };
    let disc = fixture("matte-disc.png");
    let mut j = job(1, Capability::RemoveBackground);
    j.input = Some(encoded_input(&disc));
    w.chan
        .send(Frame::with_fds(
            Message::Run(j.clone()),
            vec![sealed(&disc)],
        ))
        .expect("run");
    std::thread::sleep(std::time::Duration::from_millis(300));
    let started = std::time::Instant::now();
    w.chan
        .send(Frame::new(Message::Cancel { id: 1 }))
        .expect("cancel");
    let reply = loop {
        match w.chan.recv().expect("reply").message {
            Message::Progress { .. } => {}
            m => break m,
        }
    };
    let f = failure(reply);
    eprintln!(
        "cancel acknowledged in {} ms",
        started.elapsed().as_millis()
    );
    assert_eq!(f.error, ErrorName::Cancelled);
    assert!(started.elapsed().as_millis() < 1500);
    // Timeout.
    j.id = 2;
    j.timeout_ms = 200;
    let f = failure(run(&mut w, j.clone(), vec![sealed(&disc)]).0);
    assert_eq!(
        (f.error, f.reason.as_deref()),
        (ErrorName::Internal, Some("timeout"))
    );
    // Next job runs normally.
    j.id = 3;
    j.timeout_ms = 60_000;
    done(run(&mut w, j, vec![sealed(&disc)]).0);
}

/// A worker that dies (here: SIGKILL, as the OOM killer would) only ends
/// its own socket; a fresh worker serves the next request.
#[test]
fn crash_is_contained_to_the_worker() {
    let Some(mut w) = spawn("u2netp") else { return };
    rustix::process::kill_process(
        rustix::process::Pid::from_child(&w.child),
        rustix::process::Signal::KILL,
    )
    .expect("kill");
    assert!(matches!(w.chan.recv(), Err(enzimos_ai_ipc::Error::Closed)));
    let Some(mut w2) = spawn("u2netp") else {
        return;
    };
    let disc = fixture("matte-disc.png");
    let mut j = job(1, Capability::RemoveBackground);
    j.input = Some(encoded_input(&disc));
    done(run(&mut w2, j, vec![sealed(&disc)]).0);
}

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}
