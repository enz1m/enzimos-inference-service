// SPDX-License-Identifier: MIT
//! Randomized fuzzing of the untrusted-input paths that run in the broker:
//! option dictionaries, size checks, descriptor classification and result
//! conversion. Deterministic per seed, no external crates.
//!
//!   cargo test -p enzimos-ai-broker --test fuzz_intake            # short
//!   FUZZ_ITERS=5000000 FUZZ_SEED=7 cargo test --release -p enzimos-ai-broker --test fuzz_intake
#![allow(missing_docs, reason = "tests")]
use enzimos_ai_broker::{intake, options, values};
use enzimos_ai_ipc::{Capability, ErrorName};
use std::collections::HashMap;
use std::os::fd::{AsFd, OwnedFd};
use zbus::zvariant::{OwnedValue, Structure, Value};

/// xorshift64*
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n.max(1)
    }
    fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[usize::try_from(self.below(items.len() as u64)).unwrap_or(0)]
    }
    fn chance(&mut self, percent: u64) -> bool {
        self.below(100) < percent
    }
    fn u32(&mut self) -> u32 {
        match self.below(6) {
            0 => 0,
            1 => u32::MAX,
            2 => u32::try_from(self.below(20)).unwrap_or(0),
            3 => 16_384 + u32::try_from(self.below(3)).unwrap_or(0) - 1,
            _ => u32::try_from(self.below(1 << 31)).unwrap_or(0),
        }
    }
    fn string(&mut self) -> String {
        const WORDS: [&str; 24] = [
            "",
            "en",
            "de",
            "auto",
            "lines",
            "words",
            "encoded",
            "rgba8",
            "bgra8",
            "wav",
            "s16le",
            "cutout",
            "mask",
            "both",
            "inline",
            "fd",
            "query",
            "document",
            "wayland:abc",
            "x11:1",
            "t_1",
            "a/b",
            "\u{1F600}",
            "en-US-x-private",
        ];
        if self.chance(80) {
            (*self.pick(&WORDS)).to_owned()
        } else {
            let len = self.below(80);
            (0..len)
                .map(|_| {
                    char::from_u32(u32::try_from(self.below(0x2FF)).unwrap_or(65)).unwrap_or('a')
                })
                .collect()
        }
    }
    fn value(&mut self, depth: u32) -> Value<'static> {
        match self.below(if depth > 1 { 8 } else { 9 }) {
            0 => Value::from(self.string()),
            1 => Value::from(self.u32()),
            2 => Value::from(i32::try_from(self.below(1 << 31)).unwrap_or(0) - (1 << 30)),
            3 => Value::from(match self.below(5) {
                0 => f64::NAN,
                1 => f64::INFINITY,
                2 => -0.5,
                _ => f64::from(u32::try_from(self.below(300)).unwrap_or(0)) / 100.0,
            }),
            4 => Value::from(self.chance(50)),
            5 => Value::from(
                (0..self.below(20))
                    .map(|_| self.string())
                    .collect::<Vec<_>>(),
            ),
            6 => {
                let mut r = [0i32; 4];
                for x in &mut r {
                    *x = i32::try_from(self.below(40_000)).unwrap_or(0) - 100;
                }
                Value::from(Structure::from((r[0], r[1], r[2], r[3])))
            }
            7 => Value::from(u64::from(self.u32()) << 8),
            _ => Value::Value(Box::new(self.value(depth + 1))),
        }
    }
}

const KEYS: [&str; 26] = [
    "handle_token",
    "timeout_ms",
    "keep_warm_seconds",
    "parent_window",
    "format",
    "width",
    "height",
    "stride",
    "region",
    "level",
    "languages",
    "threshold",
    "max_results",
    "output",
    "crop",
    "kind",
    "voice",
    "rate",
    "sample_rate",
    "channels",
    "language",
    "timestamps",
    "source",
    "colour",
    "",
    "x",
];

fn iterations() -> u64 {
    std::env::var("FUZZ_ITERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(30_000)
}

fn seed() -> u64 {
    std::env::var("FUZZ_SEED")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0x5EED_1234_ABCD_0001)
}

#[test]
fn options_and_sizes_never_panic_and_keep_invariants() {
    let mut rng = Rng(seed());
    let (mut ok, mut refused) = (0u64, 0u64);
    for _ in 0..iterations() {
        let cap = *rng.pick(&Capability::ALL);
        let class = if rng.chance(50) {
            options::Class::App
        } else {
            options::Class::Shell
        };
        let mut map = HashMap::new();
        for _ in 0..rng.below(8) {
            let key = (*rng.pick(&KEYS)).to_owned();
            if let Ok(v) = OwnedValue::try_from(rng.value(0)) {
                map.insert(key, v);
            }
        }
        match options::parse(cap, &map, class) {
            Ok(p) => {
                ok += 1;
                let (_, max) = options::timeouts(cap);
                assert!(
                    p.timeout_ms > 0 && p.timeout_ms <= max,
                    "timeout {}",
                    p.timeout_ms
                );
                assert!(p.keep_warm_seconds <= 300, "keep warm");
                assert!(
                    p.token.as_ref().is_none_or(|t| (1..=64).contains(&t.len())),
                    "token"
                );
                if let Some(spec) = &p.input {
                    let bytes = rng.next() >> rng.below(64);
                    if let Ok(input) = options::input(spec, bytes, class) {
                        assert!(input.bytes <= options::max_input_bytes(spec), "bounded");
                        if let (Some(s), Some(h)) = (input.stride, input.height) {
                            assert!(u64::from(s) * u64::from(h) <= bytes, "stride*height");
                            assert!(
                                u64::from(s) * u64::from(h) <= options::MAX_RAW_IMAGE,
                                "raw max"
                            );
                        }
                    }
                }
                let texts: Vec<String> = (0..rng.below(300)).map(|_| rng.string()).collect();
                let target = rng.chance(80).then(|| rng.string());
                let _ = options::texts(cap, &texts, target.as_deref(), &p);
            }
            Err(f) => {
                refused += 1;
                assert!(
                    matches!(
                        f.error,
                        ErrorName::Unsupported | ErrorName::InvalidInput | ErrorName::TooLarge
                    ),
                    "unexpected {:?}",
                    f.error
                );
            }
        }
    }
    eprintln!("fuzz options: {ok} accepted, {refused} refused");
    assert!(ok > 0 && refused > 0, "both paths exercised");
}

fn random_fd(rng: &mut Rng) -> OwnedFd {
    use rustix::fs::{MemfdFlags, Mode, OFlags, SealFlags};
    match rng.below(7) {
        0 | 1 => {
            let fd = rustix::fs::memfd_create("f", MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING)
                .expect("memfd");
            let len = usize::try_from(rng.below(4096)).unwrap_or(0);
            rustix::io::write(&fd, &vec![7u8; len]).expect("write");
            let all = [
                SealFlags::WRITE,
                SealFlags::GROW,
                SealFlags::SHRINK,
                SealFlags::SEAL,
            ];
            let mut seals = SealFlags::empty();
            for s in all {
                if rng.chance(70) {
                    seals |= s;
                }
            }
            let _ = rustix::fs::fcntl_add_seals(&fd, seals);
            fd
        }
        2 => rustix::fs::open("/", OFlags::RDONLY | OFlags::DIRECTORY, Mode::empty()).expect("dir"),
        3 => rustix::fs::open("/dev/null", OFlags::RDONLY, Mode::empty()).expect("null"),
        4 => rustix::pipe::pipe().expect("pipe").0,
        5 => rustix::fs::open("/proc/self/status", OFlags::PATH, Mode::empty()).expect("path"),
        _ => OwnedFd::from(std::os::unix::net::UnixStream::pair().expect("pair").0),
    }
}

#[test]
fn descriptor_classification_never_accepts_unsafe_kinds() {
    use rustix::fs::SealFlags;
    let mut rng = Rng(seed() ^ 0xF00D);
    for _ in 0..(iterations() / 10).max(500) {
        let fd = random_fd(&mut rng);
        if let Ok(kind) = intake::classify(fd.as_fd()) {
            let st = rustix::fs::fstat(&fd).expect("stat");
            assert_eq!(
                rustix::fs::FileType::from_raw_mode(st.st_mode),
                rustix::fs::FileType::RegularFile,
                "regular"
            );
            if let intake::Kind::Sealed { .. } = kind {
                let seals = rustix::fs::fcntl_get_seals(&fd).expect("seals");
                assert!(
                    seals.contains(SealFlags::WRITE | SealFlags::GROW | SealFlags::SHRINK),
                    "sealed"
                );
            }
        }
    }
}

fn random_json(rng: &mut Rng, depth: u32) -> serde_json::Value {
    use serde_json::{Value as J, json};
    match rng.below(if depth > 3 { 5 } else { 7 }) {
        0 => J::Null,
        1 => J::from(rng.chance(50)),
        2 => match rng.below(4) {
            0 => json!(-1),
            1 => json!(u64::MAX),
            2 => json!(1.5),
            _ => json!(rng.below(10)),
        },
        3 => J::from(rng.string()),
        4 => json!([rng.below(5), 2, 3, 4]),
        5 => J::Array(
            (0..rng.below(5))
                .map(|_| random_json(rng, depth + 1))
                .collect(),
        ),
        _ => {
            let keys = [
                "text",
                "box",
                "lines",
                "words",
                "cutout",
                "mask",
                "vectors",
                "x",
                "confidence",
                "width",
            ];
            J::Object(
                (0..rng.below(6))
                    .map(|_| ((*rng.pick(&keys)).to_owned(), random_json(rng, depth + 1)))
                    .collect(),
            )
        }
    }
}

#[test]
fn result_conversion_never_panics_and_uses_each_descriptor_once() {
    let mut rng = Rng(seed() ^ 0xBEEF);
    let schemas = [
        values::OCR,
        values::CUTOUT,
        values::EMBEDDINGS,
        values::DETECT,
        values::MEMORY_POLICY,
    ];
    for _ in 0..(iterations() / 5).max(1000) {
        let fds: Vec<OwnedFd> = (0..rng.below(3))
            .map(|_| rustix::fs::memfd_create("r", rustix::fs::MemfdFlags::CLOEXEC).expect("memfd"))
            .collect();
        let n = fds.len();
        let mut pool = values::FdPool::new(fds);
        let serde_json::Value::Object(map) = random_json(&mut rng, 0) else {
            continue;
        };
        let schema = *rng.pick(&schemas);
        let out = values::dict(&map, schema, &mut pool);
        let fd_values = out
            .values()
            .filter(|v| matches!(&***v, Value::Fd(_)))
            .count();
        assert!(fd_values <= n, "no descriptor invented");
    }
}
