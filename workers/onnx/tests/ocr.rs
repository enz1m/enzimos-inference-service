// SPDX-License-Identifier: MIT
//! OCR golden tests on synthetic fixtures.
mod common;
use common::*;
use enzimos_ai_ipc::Capability;
use serde_json::Value;

const MODEL: &str = "pp-ocrv5-mobile-en";

fn ocr(w: &mut Worker, id: u64, png: &[u8], words: bool) -> serde_json::Map<String, Value> {
    let mut j = job(id, Capability::Ocr);
    j.input = Some(encoded_input(png));
    if words {
        j.options.insert("level".into(), "words".into());
    }
    let (m, _, ms) = run(w, j, vec![sealed(png)]);
    eprintln!("ocr job {id}: {ms} ms");
    done(m)
}

#[test]
fn page_text_lines_and_reading_order() {
    let Some(mut w) = spawn(MODEL) else { return };
    eprintln!("loaded in {} ms, rss {} KiB", w.load_ms, w.rss_kib);
    let png = fixture("ocr-page.png");
    let r = ocr(&mut w, 1, &png, true);
    let text = r["text"].as_str().expect("text");
    let expected = String::from_utf8(fixture("ocr-page.txt")).expect("utf8");
    eprintln!("{text}");
    assert_eq!(
        text.trim(),
        expected.trim(),
        "reading order or recognition differs"
    );
    assert_eq!(r["width"], 900);
    assert_eq!(r["height"], 520);
    assert_eq!(r["language"], "en");
    assert_eq!(r["model"], MODEL);
    let lines = r["lines"].as_array().expect("lines");
    let first = &lines[0];
    assert_eq!(first["text"], "Quarterly Garden Report");
    let b: Vec<i64> = first["box"]
        .as_array()
        .expect("box")
        .iter()
        .map(|v| v.as_i64().expect("int"))
        .collect();
    // Drawn at (40, 30), bold 34 px.
    assert!(
        (30..=50).contains(&b[0]) && (25..=45).contains(&b[1]),
        "{b:?}"
    );
    assert!(b[2] > 300 && b[3] > 25 && b[3] < 60, "{b:?}");
    let words = first["words"].as_array().expect("words");
    assert_eq!(words.len(), 3);
    assert_eq!(words[1]["text"], "Garden");
    let wb: Vec<i64> = words[1]["box"]
        .as_array()
        .expect("box")
        .iter()
        .map(|v| v.as_i64().expect("int"))
        .collect();
    assert!(
        wb[0] > b[0] + 100 && wb[0] + wb[2] < b[0] + b[2] - 60,
        "{wb:?} in {b:?}"
    );
    // Blocks: heading, left column, right column, total, footer.
    let blocks: Vec<u64> = lines
        .iter()
        .map(|l| l["block"].as_u64().expect("block"))
        .collect();
    assert_eq!(blocks, vec![0, 1, 1, 1, 2, 2, 2, 3, 4]);
    assert!(
        lines
            .iter()
            .all(|l| l["confidence"].as_f64().expect("conf") > 0.8)
    );
}

#[test]
fn rotated_text_and_region() {
    let Some(mut w) = spawn(MODEL) else { return };
    let png = fixture("ocr-rotated.png");
    let r = ocr(&mut w, 1, &png, false);
    assert_eq!(r["text"], "Rotated label reads fine");
    // Region outside the text: nothing found; sizes stay the whole image's.
    let mut j = job(2, Capability::Ocr);
    j.input = Some(encoded_input(&png));
    j.options
        .insert("region".into(), serde_json::json!([0, 0, 40, 40]));
    let r = done(run(&mut w, j, vec![sealed(&png)]).0);
    assert_eq!(r["text"], "");
    assert_eq!(
        (r["width"].as_u64(), r["height"].as_u64()),
        (Some(640), Some(360))
    );
}

#[test]
fn region_boxes_are_in_image_pixels() {
    let Some(mut w) = spawn(MODEL) else { return };
    let png = fixture("ocr-page.png");
    let mut j = job(1, Capability::Ocr);
    j.input = Some(encoded_input(&png));
    // The right column only.
    j.options
        .insert("region".into(), serde_json::json!([460, 95, 420, 110]));
    let r = done(run(&mut w, j, vec![sealed(&png)]).0);
    assert_eq!(
        r["text"],
        "Carrots need deeper\nsoil and more water\nbefore next spring."
    );
    assert_eq!(
        (r["width"].as_u64(), r["height"].as_u64()),
        (Some(900), Some(520))
    );
    let b = r["lines"][0]["box"].as_array().expect("box").clone();
    // Drawn at (480, 110) in the page, not at (20, 15) in the region.
    assert!((470..=490).contains(&b[0].as_i64().expect("x")), "{b:?}");
    assert!((105..=118).contains(&b[1].as_i64().expect("y")), "{b:?}");
}

#[test]
fn phone_photo_of_a_page_reads_the_same_text() {
    let Some(mut w) = spawn(MODEL) else { return };
    // The page filling a 12 MP 4:3 frame, as a phone photographs it.
    let page = image::load_from_memory(&fixture("ocr-page.png"))
        .expect("png")
        .resize_exact(4032, 2330, image::imageops::FilterType::Triangle)
        .into_rgb8();
    let mut photo = image::RgbImage::from_pixel(4032, 3024, image::Rgb([255, 255, 255]));
    image::imageops::overlay(&mut photo, &page, 0, 347);
    let mut jpeg = Vec::new();
    photo
        .write_to(
            &mut std::io::Cursor::new(&mut jpeg),
            image::ImageFormat::Jpeg,
        )
        .expect("jpeg");
    let r = ocr(&mut w, 1, &jpeg, false);
    let expected = String::from_utf8(fixture("ocr-page.txt")).expect("utf8");
    assert_eq!(r["text"].as_str().expect("text").trim(), expected.trim());
    assert_eq!(
        (r["width"].as_u64(), r["height"].as_u64()),
        (Some(4032), Some(3024))
    );
}
