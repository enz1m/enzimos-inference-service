// SPDX-License-Identifier: MIT
//! Catalog v2 tests. Signatures come from disposable Ed25519 keys made per
//! test process in temporary GnuPG homes; their agents are stopped when each
//! home is dropped.

use super::install::{Store, inventory};
use super::*;
use serde_json::{Value, json};
use std::path::PathBuf;
use std::process::Output;
use std::sync::OnceLock;

const TEST_ORIGIN: &str = "https://ai.example.test";
const NOW: &str = "2026-12-01T00:00:00Z";

/// A throwaway GnuPG home.
pub(crate) struct Gpg {
    pub(crate) home: tempfile::TempDir,
}

impl Gpg {
    pub(crate) fn new() -> Self {
        let home = tempfile::tempdir().unwrap();
        std::fs::set_permissions(
            home.path(),
            std::os::unix::fs::PermissionsExt::from_mode(0o700),
        )
        .unwrap();
        Self { home }
    }

    pub(crate) fn run(&self, args: &[&str], input: Option<&[u8]>) -> Output {
        use std::io::Write as _;
        let mut child = Command::new("gpg")
            .arg("--homedir")
            .arg(self.home.path())
            .args([
                "--batch",
                "--quiet",
                "--pinentry-mode",
                "loopback",
                "--passphrase",
                "",
            ])
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let mut stdin = child.stdin.take().unwrap();
        stdin.write_all(input.unwrap_or_default()).unwrap();
        drop(stdin);
        let output = child.wait_with_output().unwrap();
        assert!(
            output.status.success(),
            "gpg {args:?}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        output
    }
}

impl Drop for Gpg {
    fn drop(&mut self) {
        for args in [
            ["--kill", "gpg-agent"].as_slice(),
            ["--remove-socketdir"].as_slice(),
        ] {
            let _ = Command::new("gpgconf")
                .arg("--homedir")
                .arg(self.home.path())
                .args(args)
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
        }
    }
}

pub(crate) struct Key {
    pub(crate) fingerprint: String,
    pub(crate) public: Vec<u8>,
    pub(crate) secret: Vec<u8>,
}

fn make_key(name: &str) -> Key {
    let gpg = Gpg::new();
    gpg.run(
        &["--quick-generate-key", name, "ed25519", "sign", "2d"],
        None,
    );
    let listing =
        String::from_utf8(gpg.run(&["--with-colons", "--list-keys"], None).stdout).unwrap();
    let fingerprint = listing
        .lines()
        .find_map(|l| l.strip_prefix("fpr:"))
        .and_then(|l| l.split(':').nth(8))
        .unwrap()
        .to_owned();
    Key {
        public: gpg.run(&["--export", &fingerprint], None).stdout,
        secret: gpg
            .run(&["--export-secret-keys", &fingerprint], None)
            .stdout,
        fingerprint,
    }
}

/// The trusted disposable key and an untrusted one.
pub(crate) fn keys() -> &'static [Key; 2] {
    static KEYS: OnceLock<[Key; 2]> = OnceLock::new();
    KEYS.get_or_init(|| {
        [
            make_key("enzimOS catalog v2 TEST KEY (disposable)"),
            make_key("Untrusted TEST KEY"),
        ]
    })
}

pub(crate) fn sign(key: &Key, document: &[u8]) -> Vec<u8> {
    let gpg = Gpg::new();
    gpg.run(&["--import"], Some(&key.secret));
    gpg.run(
        &[
            "--digest-algo",
            "SHA256",
            "--local-user",
            &key.fingerprint,
            "--detach-sign",
            "--output",
            "-",
        ],
        Some(document),
    )
    .stdout
}

/// Trust material on disk for [`Source::fixture`].
struct Trust {
    dir: tempfile::TempDir,
    keyring: PathBuf,
    signers: Vec<&'static str>,
}

impl Trust {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let keyring = dir.path().join("keyring.gpg");
        std::fs::write(&keyring, &keys()[0].public).unwrap();
        Self {
            dir,
            keyring,
            signers: vec![keys()[0].fingerprint.as_str()],
        }
    }

    fn source(&self) -> Source<'_> {
        Source::fixture(TEST_ORIGIN, &self.keyring, &self.signers)
    }
}

fn at(s: &str) -> u64 {
    parse_utc(s).unwrap()
}

fn sha(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn offer(id: &str, files: &[(&str, &str, &[u8])]) -> Value {
    json!({
        "id": id,
        "revision": 1,
        "title": "Test model",
        "description": "A model for tests",
        "capabilities": ["ocr"],
        "profile": "ocr-test",
        "runtime": {"engine": "onnxruntime", "min_version": "1.20", "max_opset": 17},
        "languages": ["en"],
        "scripts": ["Latn"],
        "files": files.iter().map(|(role, name, bytes)| json!({
            "role": role,
            "url": format!("{TEST_ORIGIN}/v2/models/{id}/{name}"),
            "bytes": bytes.len(),
            "sha256": sha(bytes),
        })).collect::<Vec<_>>(),
        "license": "Apache-2.0",
        "license_url": "https://www.apache.org/licenses/LICENSE-2.0",
        "attribution": "Test authors",
        "memory": {"resident_mib": 40, "peak_mib": 120, "threads": 2},
        "quality": "standard",
        "qualification": [{"device": "reference-2c", "status": "qualified", "peak_mib": 110}],
        "default_for": ["ocr"],
    })
}

fn catalog(sequence: u64, offers: Value, revoked: Value) -> Value {
    json!({
        "schema": 2,
        "sequence": sequence,
        "generated": "2026-11-30T00:00:00Z",
        "expires": "2027-01-30T00:00:00Z",
        "offers": offers,
        "revoked": revoked,
    })
}

const DET: &[u8] = b"detector weights";
const REC: &[u8] = b"recognizer weights";

fn simple(sequence: u64) -> Value {
    catalog(
        sequence,
        json!([offer(
            "ocr-test",
            &[("det", "det.onnx", DET), ("rec", "rec.onnx", REC)]
        )]),
        json!([]),
    )
}

fn signed(value: &Value) -> (Vec<u8>, Vec<u8>) {
    let document = serde_json::to_vec_pretty(value).unwrap();
    let signature = sign(&keys()[0], &document);
    (document, signature)
}

fn verify(trust: &Trust, value: &Value, now: &str) -> Result<Verified, Error> {
    let (document, signature) = signed(value);
    trust.source().verify(&document, &signature, at(now))
}

#[test]
fn a_good_signature_verifies() {
    let trust = Trust::new();
    let verified = verify(&trust, &simple(1), NOW).unwrap();
    assert!(!verified.expired, "fresh catalog");
    let offers: Vec<_> = verified.offers(CLIENT).collect();
    assert_eq!(offers.len(), 1, "one offer");
    assert_eq!(
        offers[0].bytes(),
        (DET.len() + REC.len()) as u64,
        "bundle size"
    );
    assert_eq!(offers[0].files[1].name(), "rec.onnx", "file name from URL");
    assert_eq!(
        offers[0].digest(),
        bundle_digest([
            ("rec", "rec.onnx", sha(REC).as_str()),
            ("det", "det.onnx", sha(DET).as_str())
        ]),
        "digest is order independent"
    );
}

/// The production trust anchor: the keyring the package installs at
/// [`KEYRING`] and the pinned [`SIGNERS`].
fn production() -> Source<'static> {
    Source {
        origin: ORIGIN,
        keyring: Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/deploy/keys/ai-catalog-v2.gpg"
        )),
        signers: SIGNERS,
    }
}

const PRODUCTION: &[u8] = include_bytes!("testdata/production-1.json");
const PRODUCTION_SIG: &[u8] = include_bytes!("testdata/production-1.json.sig");

#[test]
fn the_shipped_keyring_verifies_the_production_catalog() {
    let verified = production()
        .verify(PRODUCTION, PRODUCTION_SIG, at("2026-12-02T00:00:00Z"))
        .unwrap();
    assert_eq!(verified.catalog.sequence, 1);
    assert!(!verified.expired);
    assert_eq!(verified.offers(CLIENT).count(), 7, "all seven offers");

    // Once expired, it still verifies for its revocations, but a refresh
    // refuses it.
    let late = at("2026-12-31T07:55:00Z");
    assert!(
        production()
            .verify(PRODUCTION, PRODUCTION_SIG, late)
            .unwrap()
            .expired
    );
    let dir = tempfile::tempdir().unwrap();
    let cache = dir.path().join("catalog-v2.json");
    let refreshed = production().refresh_with(&cache, late, |name, _| {
        Ok(match name {
            "catalog.json" => PRODUCTION.to_vec(),
            _ => PRODUCTION_SIG.to_vec(),
        })
    });
    assert_eq!(refreshed.err(), Some(Error::Expired));
    assert!(!cache.exists(), "nothing cached");

    // Another key's signature over the same document is refused.
    let other = sign(&keys()[0], PRODUCTION);
    assert_eq!(
        production()
            .verify(PRODUCTION, &other, at("2026-12-02T00:00:00Z"))
            .err(),
        Some(Error::Signature)
    );
}

#[test]
fn bad_signatures_are_refused() {
    let trust = Trust::new();
    let source = trust.source();
    let (document, signature) = signed(&simple(1));
    let untrusted = sign(&keys()[1], &document);
    assert_eq!(
        source.verify(&document, &untrusted, at(NOW)).unwrap_err(),
        Error::Signature
    );
    let mut tampered = document.clone();
    let at_digit = tampered.iter().position(|b| *b == b'1').unwrap();
    tampered[at_digit] = b'2';
    assert_eq!(
        source.verify(&tampered, &signature, at(NOW)).unwrap_err(),
        Error::Signature
    );
    assert_eq!(
        source.verify(&document, b"", at(NOW)).unwrap_err(),
        Error::Signature
    );
    // Two signatures, one trusted: refused.
    let mut both = signature.clone();
    both.extend_from_slice(&untrusted);
    assert_eq!(
        source.verify(&document, &both, at(NOW)).unwrap_err(),
        Error::Signature
    );
    // A trusted key that is not in the signer list.
    let other = Source::fixture(
        TEST_ORIGIN,
        &trust.keyring,
        &["0000000000000000000000000000000000000000"],
    );
    assert_eq!(
        other.verify(&document, &signature, at(NOW)).unwrap_err(),
        Error::Signature
    );
    // Production trusts no key until the v2 key ships.
    assert_eq!(
        Source::default()
            .verify(&document, &signature, at(NOW))
            .unwrap_err(),
        Error::Signature
    );
}

#[test]
fn expiry_and_validity_are_enforced() {
    let trust = Trust::new();
    let expired = verify(&trust, &simple(1), "2027-01-30T00:00:00Z").unwrap();
    assert!(expired.expired, "past expires");
    assert_eq!(
        expired.offers(CLIENT).count(),
        0,
        "expired catalogs offer nothing"
    );
    assert_eq!(
        verify(&trust, &simple(1), "2026-11-28T00:00:00Z").unwrap_err(),
        Error::NotYetValid
    );
    let mut long = simple(1);
    long["expires"] = json!("2027-06-01T00:00:00Z");
    assert!(
        matches!(verify(&trust, &long, NOW), Err(Error::Invalid(_))),
        "validity too long"
    );
    let mut reversed = simple(1);
    reversed["expires"] = json!("2026-11-01T00:00:00Z");
    assert!(
        matches!(verify(&trust, &reversed, NOW), Err(Error::Invalid(_))),
        "expires first"
    );

    let cache = trust.dir.path().join("state/model-catalog-v2.json");
    let source = trust.source();
    let (document, signature) = signed(&simple(1));
    let fetch = |name: &str, _: u64| -> Result<Vec<u8>, String> {
        Ok(if name.ends_with(".sig") {
            signature.clone()
        } else {
            document.clone()
        })
    };
    assert_eq!(
        source
            .refresh_with(&cache, at("2027-02-01T00:00:00Z"), fetch)
            .unwrap_err(),
        Error::Expired
    );
    assert!(!cache.exists(), "an expired catalog is not cached");
    source.refresh_with(&cache, at(NOW), fetch).unwrap();
    // The cache still opens after expiry so revocations apply, without offers.
    let later = source.open(&cache, at("2027-02-01T00:00:00Z")).unwrap();
    assert!(
        later.expired && later.offers(CLIENT).next().is_none(),
        "expired cache"
    );
}

#[test]
fn sequence_rollback_is_refused() {
    let trust = Trust::new();
    let source = trust.source();
    let cache = trust.dir.path().join("state/model-catalog-v2.json");
    let serve = |value: &Value| {
        let (document, signature) = signed(value);
        move |name: &str, _: u64| -> Result<Vec<u8>, String> {
            Ok(if name.ends_with(".sig") {
                signature.clone()
            } else {
                document.clone()
            })
        }
    };
    let five = serve(&simple(5));
    assert_eq!(
        source
            .refresh_with(&cache, at(NOW), &five)
            .unwrap()
            .catalog
            .sequence,
        5
    );
    let saved = std::fs::read(&cache).unwrap();
    assert_eq!(
        source
            .refresh_with(&cache, at(NOW), serve(&simple(4)))
            .unwrap_err(),
        Error::Rollback
    );
    let mut changed = simple(5);
    changed["offers"] = json!([]);
    assert_eq!(
        source
            .refresh_with(&cache, at(NOW), serve(&changed))
            .unwrap_err(),
        Error::Rollback
    );
    assert_eq!(
        std::fs::read(&cache).unwrap(),
        saved,
        "the cache is unchanged"
    );
    source.refresh_with(&cache, at(NOW), &five).unwrap();
    source
        .refresh_with(&cache, at(NOW), serve(&simple(6)))
        .unwrap();
    assert_eq!(source.open(&cache, at(NOW)).unwrap().catalog.sequence, 6);
    // Restoring the older cache file is caught by the high-water mark.
    std::fs::write(&cache, &saved).unwrap();
    assert_eq!(source.open(&cache, at(NOW)).unwrap_err(), Error::Rollback);
    // And a fresh fetch of the old snapshot too.
    assert_eq!(
        source.refresh_with(&cache, at(NOW), &five).unwrap_err(),
        Error::Rollback
    );
}

#[test]
fn unknown_fields_are_tolerated_and_unknown_values_hidden() {
    let trust = Trust::new();
    let mut value = simple(1);
    value["future_top_level"] = json!({"anything": [1, 2]});
    value["offers"][0]["future_offer_field"] = json!("x");
    value["offers"][0]["files"][0]["future_file_field"] = json!(1);
    value["offers"][0]["runtime"]["future_abi"] = json!("y");
    value["offers"][0]["memory"]["future"] = json!(true);
    value["offers"][0]["qualification"][0]["future"] = json!(null);
    let mut unknown_capability = offer("hologram", &[("model", "m.onnx", DET)]);
    unknown_capability["capabilities"] = json!(["hologram.render"]);
    unknown_capability["default_for"] = json!([]);
    let mut unknown_engine = offer("quantum", &[("model", "m.onnx", DET)]);
    unknown_engine["runtime"] = json!({"engine": "quantum-runtime"});
    let mut newer = offer("newer", &[("model", "m.onnx", DET)]);
    newer["min_client"] = json!("99.0.0");
    let mut current = offer("current", &[("model", "m.onnx", REC)]);
    current["min_client"] = json!(CLIENT);
    current["default_for"] = json!([]);
    for extra in [unknown_capability, unknown_engine, newer, current] {
        value["offers"].as_array_mut().unwrap().push(extra);
    }
    value["revoked"] = json!([{"id": "old", "reason": "test", "future": 1}]);
    let verified = verify(&trust, &value, NOW).unwrap();
    let ids: Vec<_> = verified.offers(CLIENT).map(|o| o.id.as_str()).collect();
    assert_eq!(
        ids,
        ["ocr-test", "current"],
        "unknown values hide only their offer"
    );
}

#[test]
fn required_fields_are_strict() {
    let trust = Trust::new();
    type Edit = (&'static str, fn(&mut Value));
    let cases: [Edit; 11] = [
        ("missing license_url", |v| {
            v["offers"][0]
                .as_object_mut()
                .unwrap()
                .remove("license_url");
        }),
        ("missing files", |v| {
            v["offers"][0].as_object_mut().unwrap().remove("files");
        }),
        ("missing expires", |v| {
            v.as_object_mut().unwrap().remove("expires");
        }),
        ("missing revoked", |v| {
            v.as_object_mut().unwrap().remove("revoked");
        }),
        ("schema 3", |v| {
            v["schema"] = json!(3);
        }),
        ("bad digest", |v| {
            v["offers"][0]["files"][0]["sha256"] = json!("ABC");
        }),
        ("foreign URL", |v| {
            v["offers"][0]["files"][0]["url"] =
                json!("https://evil.example/v2/models/ocr-test/det.onnx");
        }),
        ("path traversal", |v| {
            v["offers"][0]["files"][0]["url"] =
                json!(format!("{TEST_ORIGIN}/v2/models/ocr-test/../x"));
        }),
        ("duplicate role", |v| {
            v["offers"][0]["files"][1]["role"] = json!("det");
        }),
        ("http license", |v| {
            v["offers"][0]["license_url"] = json!("http://example.test/l");
        }),
        ("duplicate offer", |v| {
            let first = v["offers"][0].clone();
            v["offers"].as_array_mut().unwrap().push(first);
        }),
    ];
    for (what, edit) in cases {
        let mut value = simple(1);
        edit(&mut value);
        assert!(
            matches!(verify(&trust, &value, NOW), Err(Error::Invalid(_))),
            "{what} must be refused"
        );
    }
}

fn store(dir: &Path) -> Store {
    Store::new(
        dir.join("data/enzimos/models"),
        dir.join("config/enzimos/ai-models.json"),
    )
}

/// Serves the files of [`simple`], or other bytes for chosen names.
fn server<'a>(
    bad: &'a [(&'a str, &'a [u8])],
) -> impl FnMut(&File, &Path) -> Result<(), String> + 'a {
    move |file: &File, dest: &Path| {
        let normal = if file.name() == "det.onnx" { DET } else { REC };
        let bytes = bad
            .iter()
            .find(|(name, _)| *name == file.name())
            .map_or(normal, |(_, b)| *b);
        std::fs::write(dest, bytes).map_err(|e| e.to_string())
    }
}

fn entries(dir: &Path) -> Vec<String> {
    let mut names: Vec<_> = std::fs::read_dir(dir)
        .map(|d| {
            d.map(|e| e.unwrap().file_name().into_string().unwrap())
                .collect()
        })
        .unwrap_or_default();
    names.sort();
    names
}

#[test]
fn install_is_transactional() {
    use std::os::unix::fs::PermissionsExt as _;
    let trust = Trust::new();
    let store = store(trust.dir.path());
    let verified = verify(&trust, &simple(3), NOW).unwrap();
    let installed = store
        .install(&verified, "ocr-test", CLIENT, server(&[]))
        .unwrap();
    let digest = verified.catalog.offers[0].digest();
    assert_eq!(installed.digest, digest);
    assert_eq!(
        installed.path,
        trust.dir.path().join("data/enzimos/models").join(&digest)
    );
    assert_eq!(installed.catalog_sequence, 3);
    installed.verify().unwrap();
    assert_eq!(std::fs::read(installed.file("rec").unwrap()).unwrap(), REC);
    let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode(&installed.path), 0o555, "read-only folder");
    assert_eq!(
        mode(&installed.file("det").unwrap()),
        0o444,
        "read-only file"
    );
    assert_eq!(
        store.registry().unwrap().models["ocr-test"],
        installed,
        "registered"
    );
    // Installing again reuses the verified copy without downloading.
    store
        .install(&verified, "ocr-test", CLIENT, |_, _| {
            Err("no download expected".into())
        })
        .unwrap();

    let inv = inventory(Some(&verified), &store.registry().unwrap(), CLIENT);
    assert_eq!(inv["ocr"].installed.len(), 1, "installed for ocr");
    assert_eq!(inv["ocr"].default_offer.as_deref(), Some("ocr-test"));
    assert!(inv["embeddings"].installed.is_empty() && inv["embeddings"].offers.is_empty());

    store.remove("ocr-test").unwrap();
    assert!(!installed.path.exists(), "removal reclaims the folder");
    assert!(store.registry().unwrap().models.is_empty());
}

#[test]
fn a_hash_mismatch_rolls_back() {
    let trust = Trust::new();
    let store = store(trust.dir.path());
    let root = trust.dir.path().join("data/enzimos/models");
    let first = verify(&trust, &simple(1), NOW).unwrap();
    let installed = store
        .install(&first, "ocr-test", CLIENT, server(&[]))
        .unwrap();
    let before_registry =
        std::fs::read(trust.dir.path().join("config/enzimos/ai-models.json")).unwrap();
    let before_store = entries(&root);

    // Revision 2 with new recognizer bytes; the server returns wrong bytes
    // of the right size for the second file, then a short file.
    let new_rec: &[u8] = b"recognizer weights v2";
    let mut update = catalog(
        2,
        json!([offer(
            "ocr-test",
            &[("det", "det.onnx", DET), ("rec", "rec.onnx", new_rec)]
        )]),
        json!([]),
    );
    update["offers"][0]["revision"] = json!(2);
    let second = verify(&trust, &update, NOW).unwrap();
    let wrong: &[u8] = b"recognizer weightsXv2";
    assert_eq!(wrong.len(), new_rec.len());
    for bad in [wrong, &new_rec[1..]] {
        let error = store
            .install(&second, "ocr-test", CLIENT, server(&[("rec.onnx", bad)]))
            .unwrap_err();
        assert!(error.starts_with("rec.onnx:"), "{error}");
        assert_eq!(
            entries(&root),
            before_store,
            "no staging or new folder is left"
        );
        assert_eq!(
            std::fs::read(trust.dir.path().join("config/enzimos/ai-models.json")).unwrap(),
            before_registry,
            "the registry is unchanged"
        );
        installed.verify().unwrap();
    }
    // A download that fails outright also rolls back.
    store
        .install(&second, "ocr-test", CLIENT, |_, _| {
            Err("network down".into())
        })
        .unwrap_err();
    assert_eq!(entries(&root), before_store);

    // The good update replaces revision 1 and reclaims its folder.
    let good = [("rec.onnx", new_rec)];
    let updated = store
        .install(&second, "ocr-test", CLIENT, server(&good))
        .unwrap();
    assert_eq!(updated.revision, 2);
    assert!(!installed.path.exists(), "the old revision is reclaimed");
    assert_eq!(entries(&root), [updated.digest]);
}

#[test]
fn revocation_disables_without_deleting() {
    let trust = Trust::new();
    let store = store(trust.dir.path());
    let first = verify(&trust, &simple(1), NOW).unwrap();
    let installed = store
        .install(&first, "ocr-test", CLIENT, server(&[]))
        .unwrap();

    // A revocation of another digest leaves this bundle alone.
    let mut other = simple(2);
    other["revoked"] =
        json!([{"id": "ocr-test", "digest": "0".repeat(64), "reason": "older build"}]);
    let other = verify(&trust, &other, NOW).unwrap();
    assert_eq!(other.offers(CLIENT).count(), 1);
    assert!(store.apply_revocations(&other).unwrap().is_empty());

    let mut revoking = simple(3);
    revoking["revoked"] =
        json!([{"id": "ocr-test", "digest": installed.digest, "reason": "license problem"}]);
    let revoking = verify(&trust, &revoking, NOW).unwrap();
    assert_eq!(
        revoking.offers(CLIENT).count(),
        0,
        "revoked offers are hidden"
    );
    let inv = inventory(Some(&revoking), &store.registry().unwrap(), CLIENT);
    assert_eq!(
        inv["ocr"].installed[0].revoked.as_deref(),
        Some("license problem")
    );
    assert!(
        store
            .install(&revoking, "ocr-test", CLIENT, server(&[]))
            .is_err(),
        "a revoked offer cannot be installed"
    );
    assert_eq!(store.apply_revocations(&revoking).unwrap(), ["ocr-test"]);
    let registry = store.registry().unwrap();
    assert!(!registry.models["ocr-test"].usable(), "disabled");
    assert!(
        installed.path.is_dir(),
        "files stay until the user removes them"
    );
    // Revoking every revision (no digest) also works on an expired cache.
    let mut all = simple(4);
    all["revoked"] = json!([{"id": "ocr-test", "reason": "withdrawn"}]);
    let expired = verify(&trust, &all, "2027-03-01T00:00:00Z").unwrap();
    assert!(expired.expired);
    let mut unmarked = registry;
    unmarked.models.get_mut("ocr-test").unwrap().revoked = None;
    let inv = inventory(Some(&expired), &unmarked, CLIENT);
    assert_eq!(
        inv["ocr"].installed[0].revoked.as_deref(),
        Some("withdrawn"),
        "an expired catalog's revocations still apply"
    );
}

#[test]
fn the_builder_signs_a_catalog_the_client_accepts() {
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("deploy/catalog-v2/build-catalog.py");
    let trust = Trust::new();
    let work = trust.dir.path().join("build");
    std::fs::create_dir(&work).unwrap();
    std::fs::write(work.join("det.onnx"), DET).unwrap();
    std::fs::write(work.join("rec.onnx"), REC).unwrap();
    let mut input = offer("ocr-test", &[]);
    input["files"] = json!([
        {"role": "det", "path": work.join("det.onnx")},
        {"role": "rec", "path": work.join("rec.onnx"), "name": "rec.onnx"},
    ]);
    std::fs::write(
        work.join("offers.in.json"),
        serde_json::to_vec(&json!({"offers": [input], "revoked": []})).unwrap(),
    )
    .unwrap();
    let gpg = Gpg::new();
    gpg.run(&["--import"], Some(&keys()[0].secret));
    let out = work.join("site");
    let status = Command::new("python3")
        .arg("-I")
        .arg(&script)
        .arg("--input")
        .arg(work.join("offers.in.json"))
        .arg("--output")
        .arg(&out)
        .args([
            "--origin",
            TEST_ORIGIN,
            "--sequence",
            "7",
            "--now",
            NOW,
            "--valid-days",
            "30",
        ])
        .arg("--gnupg-home")
        .arg(gpg.home.path())
        .args(["--signer", &keys()[0].fingerprint])
        .status()
        .unwrap();
    assert!(status.success(), "builder failed");
    let document = std::fs::read(out.join("v2/catalog.json")).unwrap();
    let signature = std::fs::read(out.join("v2/catalog.json.sig")).unwrap();
    let source = trust.source();
    let verified = source.verify(&document, &signature, at(NOW)).unwrap();
    assert_eq!(verified.catalog.sequence, 7);
    assert_eq!(verified.catalog.expires, "2026-12-31T00:00:00Z");
    let built = &verified.catalog.offers[0];
    assert_eq!(built.files[0].sha256, sha(DET));
    assert_eq!(
        built.files[1].url,
        format!("{TEST_ORIGIN}/v2/models/ocr-test/rec.onnx")
    );
    assert_eq!(
        std::fs::read(out.join("v2/models/ocr-test/det.onnx")).unwrap(),
        DET,
        "the builder stages the files at their URLs"
    );

    // It refuses the production archive key.
    let refused = Command::new("python3")
        .arg("-I")
        .arg(&script)
        .arg("--input")
        .arg(work.join("offers.in.json"))
        .arg("--output")
        .arg(work.join("refused"))
        .args(["--sequence", "8"])
        .arg("--gnupg-home")
        .arg(gpg.home.path())
        .args(["--signer", "66CEB56F3018F39D2491A3B24C558611AFC55399"])
        .stderr(Stdio::null())
        .status()
        .unwrap();
    assert!(!refused.success(), "production key refused");
}

/// Checks a staged site built by `build-catalog.py` against real model
/// files: `ENZIMOS_V2_SITE` (the output folder), `ENZIMOS_V2_KEYRING`,
/// `ENZIMOS_V2_SIGNER` and `ENZIMOS_V2_FILES` (a folder holding the pinned
/// files under any names). Installs every offer into a temporary store.
#[test]
#[ignore = "needs a staged site and the model files"]
fn staged_catalog_installs_from_local_files() {
    let var = |name| std::env::var(name).unwrap_or_else(|_| panic!("{name} is not set"));
    let site = PathBuf::from(var("ENZIMOS_V2_SITE"));
    let keyring = PathBuf::from(var("ENZIMOS_V2_KEYRING"));
    let signer = var("ENZIMOS_V2_SIGNER");
    let files: std::collections::BTreeMap<String, PathBuf> =
        std::fs::read_dir(var("ENZIMOS_V2_FILES"))
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.is_file())
            .map(|p| (crate::policy::file_sha256(&p).unwrap(), p))
            .collect();
    let signers = [signer.as_str()];
    let source = Source::fixture(ORIGIN, &keyring, &signers);
    let document = std::fs::read(site.join("v2/catalog.json")).unwrap();
    let signature = std::fs::read(site.join("v2/catalog.json.sig")).unwrap();
    let verified = source.verify(&document, &signature, now()).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let store = store(dir.path());
    for offer in verified.offers(CLIENT) {
        let installed = store
            .install(&verified, &offer.id, CLIENT, |file, dest| {
                std::fs::copy(&files[&file.sha256], dest)
                    .map(drop)
                    .map_err(|e| e.to_string())
            })
            .unwrap();
        installed.verify().unwrap();
        println!("{}\t{}\t{}", offer.id, offer.bytes(), installed.digest);
    }
    let inv = inventory(Some(&verified), &store.registry().unwrap(), CLIENT);
    for (capability, models) in &inv {
        println!(
            "{capability}\tinstalled={}\toffers={}\tdefault={:?}",
            models.installed.len(),
            models.offers.len(),
            models.default_offer
        );
    }
}
