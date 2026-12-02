// SPDX-License-Identifier: MIT
//! Load time, first and warm result time and peak memory per profile.
//! Run on demand with the worker in its own memory-accounting scope.
//!
//! ```sh
//! ENZIMOS_AI_TEST_WRAPPER="systemd-run --user --scope --quiet -p MemoryAccounting=yes" \
//!   cargo test --release -p enzimos-ai-onnx --test measure -- --ignored --nocapture --test-threads=1
//! ```
//!
//! Prints one JSON line per profile. `memory_peak_kib` is the scope's
//! cgroup `memory.peak` when the wrapper puts the worker in its own scope.
mod common;
use common::*;
use enzimos_ai_ipc::{Capability, Job};
use std::{os::fd::OwnedFd, time::Instant};

fn cgroup_peak(pid: u32) -> Option<u64> {
    let cg = std::fs::read_to_string(format!("/proc/{pid}/cgroup")).ok()?;
    let path = cg.lines().find_map(|l| l.strip_prefix("0::"))?;
    let peak = std::fs::read_to_string(format!("/sys/fs/cgroup{path}/memory.peak")).ok()?;
    Some(peak.trim().parse::<u64>().ok()? / 1024)
}

fn hwm(pid: u32) -> Option<u64> {
    let s = std::fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
    s.lines()
        .find_map(|l| l.strip_prefix("VmHWM:"))?
        .trim()
        .trim_end_matches(" kB")
        .parse()
        .ok()
}

fn measure(model: &str, case: &str, make: &dyn Fn(u64) -> (Job, Vec<OwnedFd>)) {
    let Some(mut w) = spawn(model) else { return };
    let pid = w.child.id();
    let (j, fds) = make(1);
    let t = Instant::now();
    done(run(&mut w, j, fds).0);
    let first = t.elapsed().as_millis();
    let mut warm = Vec::new();
    for id in 2..5 {
        let (j, fds) = make(id);
        let t = Instant::now();
        done(run(&mut w, j, fds).0);
        warm.push(t.elapsed().as_millis());
    }
    warm.sort_unstable();
    println!(
        "{}",
        serde_json::json!({
            "model": model,
            "case": case,
            "load_ms": w.load_ms,
            "loaded_rss_kib": w.rss_kib,
            "first_ms": first,
            "warm_median_ms": warm[1],
            "vm_hwm_kib": hwm(pid),
            "memory_peak_kib": cgroup_peak(pid),
        })
    );
}

fn image(cap: Capability, bytes: Vec<u8>) -> impl Fn(u64) -> (Job, Vec<OwnedFd>) {
    move |id| {
        let mut j = job(id, cap);
        j.input = Some(encoded_input(&bytes));
        (j, vec![sealed(&bytes)])
    }
}

/// The OCR page tiled on white at `w`×`h` (1920×1080: a screenshot).
fn tiled(w: u32, h: u32) -> Vec<u8> {
    let page = image::load_from_memory(&fixture("ocr-page.png"))
        .expect("png")
        .into_rgb8();
    let mut canvas = image::RgbImage::from_pixel(w, h, image::Rgb([255, 255, 255]));
    for y in (0..h).step_by(540) {
        for x in (0..w).step_by(960) {
            image::imageops::overlay(&mut canvas, &page, i64::from(x), i64::from(y));
        }
    }
    let mut out = Vec::new();
    canvas
        .write_to(&mut std::io::Cursor::new(&mut out), image::ImageFormat::Png)
        .expect("png");
    out
}

/// A photo fixture upscaled to 4000×3000 (12 MP) JPEG.
fn big_photo(name: &str) -> Vec<u8> {
    photo(name, 4000, 3000)
}

/// A photo fixture resized to `w`×`h` JPEG.
fn photo(name: &str, w: u32, h: u32) -> Vec<u8> {
    let img = image::load_from_memory(&fixture(name)).expect("jpeg");
    let big = img.resize_exact(w, h, image::imageops::FilterType::Triangle);
    let mut out = Vec::new();
    big.write_to(
        &mut std::io::Cursor::new(&mut out),
        image::ImageFormat::Jpeg,
    )
    .expect("jpeg");
    out
}

#[test]
#[ignore = "measurement, run on demand"]
fn measure_profiles() {
    let only = std::env::var("ENZIMOS_AI_MEASURE_ONLY").unwrap_or_default();
    let want = |m: &str| only.is_empty() || only.split(',').any(|o| o == m);
    if want("ocr") {
        measure(
            "pp-ocrv5-mobile-en",
            "1920x1080 screenshot, 36 lines",
            &image(Capability::Ocr, tiled(1920, 1080)),
        );
        measure(
            "pp-ocrv5-mobile-en",
            "4000x3000 page tiles",
            &image(Capability::Ocr, tiled(4000, 3000)),
        );
        for (w, h) in [(1600, 1200), (4032, 3024), (3024, 4032)] {
            measure(
                "pp-ocrv5-mobile-en",
                &format!("{w}x{h} photo"),
                &image(Capability::Ocr, photo("photo-tabby.jpg", w, h)),
            );
        }
    }
    if !want("rest") {
        return;
    }
    let texts: Vec<String> = (0..32)
        .map(|i| {
            format!("Sentence number {i} talks about gardens, weather and the price of tomatoes.")
        })
        .collect();
    measure("bge-small-en-v1.5", "32 sentences", &move |id| {
        let mut j = job(id, Capability::Embeddings);
        j.texts = texts.clone();
        (j, Vec::new())
    });
    measure("bge-small-en-v1.5", "1 query", &|id| {
        let mut j = job(id, Capability::Embeddings);
        j.texts = vec!["where is the cat resting?".into()];
        j.options.insert("kind".into(), "query".into());
        (j, Vec::new())
    });
    measure(
        "d-fine-s-coco",
        "480x360 photo",
        &image(Capability::VisionDetect, fixture("photo-dog-cat.jpg")),
    );
    measure(
        "mobilenetv4-conv-medium-in1k",
        "480x360 photo",
        &image(Capability::VisionLabels, fixture("photo-dog-cat.jpg")),
    );
    measure(
        "isnet-general-use",
        "400x480 photo",
        &image(Capability::RemoveBackground, fixture("photo-tabby.jpg")),
    );
    measure(
        "isnet-general-use",
        "4000x3000 photo",
        &image(Capability::RemoveBackground, big_photo("photo-tabby.jpg")),
    );
    measure(
        "u2netp",
        "400x480 photo",
        &image(Capability::RemoveBackground, fixture("photo-tabby.jpg")),
    );
    measure("piper-en-us-ljspeech-medium", "15-word sentence", &|id| {
        let (read, write) = rustix::pipe::pipe().expect("pipe");
        std::thread::spawn(move || {
            let mut buf = [0u8; 65536];
            while rustix::io::read(&read, &mut buf)
                .map(|n| n > 0)
                .unwrap_or(false)
            {}
        });
        let mut j = job(id, Capability::Speech);
        j.texts = vec![
            "Please remember to water the garden before you leave for work on Monday morning."
                .into(),
        ];
        (j, vec![write])
    });
    for (model, source, target, text) in [
        (
            "opus-mt-de-en",
            "de",
            "en",
            "Bitte speichern Sie Ihre Änderungen, bevor Sie das Fenster schließen. Der Garten ist heute von neun bis sechs Uhr geöffnet.",
        ),
        (
            "opus-mt-en-de",
            "en",
            "de",
            "Please save your changes before you close the window. The garden is open today from nine to six.",
        ),
    ] {
        measure(model, "two sentences", &|id| {
            let mut j = job(id, Capability::Translation);
            j.texts = vec![text.into()];
            j.target = Some(target.into());
            j.options.insert("source".into(), source.into());
            (j, Vec::new())
        });
    }
}
