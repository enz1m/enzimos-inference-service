// SPDX-License-Identifier: MIT
//! Detection, labels, background removal and object selection on CC0
//! photos and synthetic images.
mod common;
use common::*;
use enzimos_ai_ipc::Capability;
use serde_json::{Map, Value};

fn image_job(
    id: u64,
    cap: Capability,
    bytes: &[u8],
) -> (enzimos_ai_ipc::Job, Vec<std::os::fd::OwnedFd>) {
    let mut j = job(id, cap);
    j.input = Some(encoded_input(bytes));
    (j, vec![sealed(bytes)])
}

fn ibox(v: &Value) -> [i64; 4] {
    let a: Vec<i64> = v
        .as_array()
        .expect("box")
        .iter()
        .map(|x| x.as_i64().expect("int"))
        .collect();
    [a[0], a[1], a[2], a[3]]
}

#[test]
fn detects_animals() {
    let Some(mut w) = spawn("d-fine-s-coco") else {
        return;
    };
    eprintln!("loaded in {} ms, rss {} KiB", w.load_ms, w.rss_kib);
    let photo = fixture("photo-tabby.jpg");
    let (j, fds) = image_job(1, Capability::VisionDetect, &photo);
    let (m, _, ms) = run(&mut w, j, fds);
    let r = done(m);
    eprintln!("detect tabby: {ms} ms {}", r["objects"]);
    assert_eq!(r["vocabulary"], "coco-80");
    assert_eq!(
        (r["width"].as_u64(), r["height"].as_u64()),
        (Some(400), Some(480))
    );
    let top = &r["objects"][0];
    assert_eq!(top["label"], "cat");
    assert_eq!(top["label_id"], "15");
    assert!(top["confidence"].as_f64().expect("c") > 0.8, "{top}");
    let b = ibox(&top["box"]);
    // The cat fills the lower two thirds of the frame.
    assert!(b[0] < 30 && b[1] < 30 && b[2] > 340 && b[3] > 400, "{b:?}");

    let photo = fixture("photo-dog-cat.jpg");
    let (mut j, fds) = image_job(2, Capability::VisionDetect, &photo);
    j.options.insert("threshold".into(), 0.5.into());
    let r = done(run(&mut w, j, fds).0);
    eprintln!("detect dog+cat: {}", r["objects"]);
    let objects = r["objects"].as_array().expect("objects");
    assert_eq!(objects.len(), 1, "one confident object");
    assert_eq!(objects[0]["label"], "dog");
    let dog = ibox(&objects[0]["box"]);
    assert!(
        (175..=200).contains(&dog[0]) && (50..=70).contains(&dog[1]),
        "{dog:?}"
    );
}

#[test]
fn labels_a_tabby() {
    let Some(mut w) = spawn("mobilenetv4-conv-medium-in1k") else {
        return;
    };
    eprintln!("loaded in {} ms, rss {} KiB", w.load_ms, w.rss_kib);
    let photo = fixture("photo-tabby.jpg");
    let (mut j, fds) = image_job(1, Capability::VisionLabels, &photo);
    j.options.insert("threshold".into(), 0.05.into());
    let (m, _, ms) = run(&mut w, j, fds);
    let r = done(m);
    eprintln!("labels: {ms} ms {}", r["labels"]);
    assert_eq!(r["vocabulary"], "imagenet-1k");
    let top = &r["labels"][0];
    assert!(
        ["tabby", "tiger cat", "Egyptian cat"].contains(&top["label"].as_str().expect("label")),
        "{top}"
    );
}

fn png_decode(bytes: &[u8]) -> image::DynamicImage {
    image::load_from_memory_with_format(bytes, image::ImageFormat::Png).expect("png")
}

fn matte_disc(model: &str) {
    let Some(mut w) = spawn(model) else { return };
    eprintln!("{model}: loaded in {} ms, rss {} KiB", w.load_ms, w.rss_kib);
    let disc = fixture("matte-disc.png");
    let (mut j, fds) = image_job(1, Capability::RemoveBackground, &disc);
    j.options.insert("output".into(), "both".into());
    let (m, out, ms) = run(&mut w, j, fds);
    let r = done(m);
    eprintln!("{model}: matte {ms} ms box {}", r["box"]);
    let (ci, mi) = (
        r["cutout"].as_u64().expect("cutout") as usize,
        r["mask"].as_u64().expect("mask") as usize,
    );
    let mask = png_decode(&read_all(&out[mi])).into_luma8();
    let cutout = png_decode(&read_all(&out[ci])).into_rgba8();
    assert_eq!(mask.dimensions(), (480, 320));
    assert_eq!(cutout.dimensions(), (480, 320));
    // IoU of the thresholded matte with the drawn disc (center 240,160, r 70).
    let (mut inter, mut union) = (0u32, 0u32);
    for (x, y, p) in mask.enumerate_pixels() {
        let inside = (x as f32 - 240.0).powi(2) + (y as f32 - 160.0).powi(2) <= 70f32.powi(2);
        let fg = p[0] >= 128;
        inter += u32::from(inside && fg);
        union += u32::from(inside || fg);
    }
    let iou = inter as f32 / union as f32;
    assert!(iou > 0.85, "{model}: IoU {iou}");
    assert!(
        cutout.get_pixel(5, 5)[3] < 30,
        "background stays transparent"
    );
    assert!(cutout.get_pixel(240, 160)[3] > 220, "subject stays opaque");
    let b = ibox(&r["box"]);
    assert!(
        (160..=180).contains(&b[0]) && (130..=150).contains(&b[2]),
        "{b:?}"
    );

    let (mut j, fds) = image_job(2, Capability::RemoveBackground, &disc);
    j.options.insert("crop".into(), true.into());
    let (m, out, _) = run(&mut w, j, fds);
    let r: Map<String, Value> = done(m);
    assert!(r.get("mask").is_none());
    let cut = png_decode(&read_all(&out[0]));
    assert_eq!(cut.width() as i64, b[2]);
}

#[test]
fn isnet_matte() {
    matte_disc("isnet-general-use");
}

#[test]
fn u2netp_matte() {
    matte_disc("u2netp");
}

/// Share of the mask inside `b`, and the mask's area over the box area.
fn mask_fit(mask: &image::GrayImage, b: [u32; 4]) -> (f32, f32) {
    let (mut inside, mut total) = (0u32, 0u32);
    for (x, y, p) in mask.enumerate_pixels() {
        if p[0] >= 128 {
            total += 1;
            inside += u32::from(x >= b[0] && y >= b[1] && x < b[0] + b[2] && y < b[1] + b[3]);
        }
    }
    (
        inside as f32 / total.max(1) as f32,
        total as f32 / (b[2] * b[3]) as f32,
    )
}

#[test]
fn segments_overlapping_animals_by_box_and_point() {
    let Some(mut w) = spawn("mobilesam-vit-t") else {
        return;
    };
    eprintln!("loaded in {} ms, rss {} KiB", w.load_ms, w.rss_kib);
    let photo = fixture("photo-dog-cat.jpg");
    let dog = [186u32, 54, 84, 180];
    let cat = [245u32, 101, 55, 166];
    let mut masks = Vec::new();
    for (id, b) in [(1, dog), (2, cat)] {
        let (mut j, fds) = image_job(id, Capability::Segment, &photo);
        j.options.insert("boxes".into(), serde_json::json!([b]));
        let (m, out, ms) = run(&mut w, j, fds);
        let r = done(m);
        eprintln!("segment {b:?}: {ms} ms box {}", r["box"]);
        let mask = png_decode(&read_all(&out[0])).into_luma8();
        assert_eq!(mask.dimensions(), (480, 360));
        let (inside, fill) = mask_fit(&mask, b);
        // The object stays in its box and covers a plausible part of it.
        assert!(
            inside > 0.9 && (0.2..0.9).contains(&fill),
            "{b:?}: {inside} {fill}"
        );
        masks.push(mask);
    }
    let overlap = masks[0]
        .pixels()
        .zip(masks[1].pixels())
        .filter(|(a, b)| a[0] >= 128 && b[0] >= 128)
        .count();
    assert!(
        overlap < 400,
        "the dog and the cat are told apart: {overlap}"
    );
    // A tap on the dog's body selects the dog.
    let (mut j, fds) = image_job(3, Capability::Segment, &photo);
    j.options
        .insert("points".into(), serde_json::json!([[225, 110]]));
    let (m, out, ms) = run(&mut w, j, fds);
    done(m);
    let mask = png_decode(&read_all(&out[0])).into_luma8();
    let (inside, _) = mask_fit(&mask, dog);
    eprintln!("segment point: {ms} ms, {inside} inside the dog box");
    assert!(inside > 0.85, "{inside}");
}
