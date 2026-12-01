// SPDX-License-Identifier: MIT
//! Confines a child copy of this test binary and checks what it can still do.
//! Runs without the libtest harness so the child is single-threaded when it
//! calls `confine`.
#![allow(unsafe_code, reason = "mmap with PROT_EXEC has no safe wrapper")]

use enzimos_ai_confine::{Enforcement, Policy, confine};
use std::{io::Read, path::PathBuf, process::Command};

const CHILD: &str = "ENZIMOS_AI_CONFINE_TEST_CHILD";

fn main() {
    match std::env::var_os(CHILD) {
        Some(dir) => child(PathBuf::from(dir)),
        None => parent(),
    }
}

fn parent() {
    let dir = std::env::temp_dir().join(format!("enzimos-ai-confine-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("tempdir");
    std::fs::write(dir.join("allowed.txt"), b"model bytes").expect("write");
    let out = Command::new(std::env::current_exe().expect("exe"))
        .env(CHILD, &dir)
        .output()
        .expect("spawn child");
    let _ = std::fs::remove_file(dir.join("allowed.txt"));
    let _ = std::fs::remove_dir(&dir);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    print!("{stdout}");
    assert!(out.status.success(), "child failed: {stderr}");
    for line in [
        "landlock=Full",
        "read allowed: ok",
        "open /etc/passwd: denied",
        "write allowed dir: denied",
        "socket inet: denied",
        "socket unix: denied",
        "spawn /bin/true: denied",
        "thread: ok",
        "memfd: ok",
        "exec mapping: denied",
        "signal parent: denied",
    ] {
        assert!(
            stdout.contains(line),
            "missing {line:?} in child output:\n{stdout}\n{stderr}"
        );
    }
    println!("confined: ok");
}

fn report(what: &str, ok: bool) {
    println!("{what}: {}", if ok { "ok" } else { "denied" });
}

fn child(dir: PathBuf) {
    // Opened before confinement, read after: the pattern workers use.
    let report_ = confine(&Policy {
        read_paths: vec![dir.clone()],
        ..Policy::default()
    })
    .expect("confine");
    println!(
        "landlock={:?} abi={} scoped={}",
        report_.landlock, report_.landlock_abi, report_.scoped
    );
    assert_eq!(report_.landlock, Enforcement::Full);

    let mut s = String::new();
    report(
        "read allowed",
        std::fs::File::open(dir.join("allowed.txt"))
            .and_then(|mut f| f.read_to_string(&mut s))
            .is_ok(),
    );
    report(
        "open /etc/passwd",
        std::fs::File::open("/etc/passwd").is_ok(),
    );
    report(
        "write allowed dir",
        std::fs::write(dir.join("new.txt"), b"x").is_ok(),
    );
    use rustix::net::{AddressFamily, SocketType, socket};
    report(
        "socket inet",
        socket(AddressFamily::INET, SocketType::STREAM, None).is_ok(),
    );
    report(
        "socket unix",
        socket(AddressFamily::UNIX, SocketType::STREAM, None).is_ok(),
    );
    report(
        "spawn /bin/true",
        Command::new("/bin/true").status().is_ok(),
    );
    report(
        "thread",
        std::thread::spawn(|| 40 + 2)
            .join()
            .map(|v| v == 42)
            .unwrap_or(false),
    );
    report(
        "memfd",
        rustix::fs::memfd_create("t", rustix::fs::MemfdFlags::CLOEXEC).is_ok(),
    );
    use rustix::mm::{MapFlags, ProtFlags, mmap_anonymous};
    // SAFETY: an anonymous mapping that is never dereferenced.
    let exec = unsafe {
        mmap_anonymous(
            std::ptr::null_mut(),
            4096,
            ProtFlags::READ | ProtFlags::EXEC,
            MapFlags::PRIVATE,
        )
    };
    report("exec mapping", exec.is_ok());
    let parent = rustix::process::getppid().expect("parent");
    report(
        "signal parent",
        rustix::process::test_kill_process(parent).is_ok(),
    );
}
