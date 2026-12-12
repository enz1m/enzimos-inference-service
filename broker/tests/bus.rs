// SPDX-License-Identifier: MIT
//! Broker integration tests on a private session bus with a fake inference.
//!
//! Run inside a private test session (dbus-daemon 1.16 supplies ProcessFD):
//!   tools/test-session/run -- cargo test -p enzimos-ai-broker --test bus
//! Outside one (no TS_ROOT) the tests print "skipped" and pass.
#![allow(missing_docs, reason = "tests")]
mod fake_inference;

use enzimos_ai_broker::{Config, RoleTable, identity::Role};
use fake_inference::Fake;
use futures_lite::StreamExt;
use std::collections::HashMap;
use std::os::fd::{AsFd, OwnedFd};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use zbus::zvariant::{OwnedObjectPath, OwnedValue, Value};
use zbus::{Connection, MatchRule, MessageStream, message::Type};

const OBJ: &str = "/org/enzimos/AI1";

fn session() -> Option<PathBuf> {
    match std::env::var_os("TS_ROOT") {
        Some(r) => Some(PathBuf::from(r)),
        None => {
            eprintln!("skipped: run under tools/test-session/run");
            None
        }
    }
}

fn memfd(bytes: &[u8], seal: bool) -> OwnedFd {
    use rustix::fs::{MemfdFlags, SealFlags};
    let fd = rustix::fs::memfd_create("t", MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING)
        .expect("memfd");
    rustix::io::write(&fd, bytes).expect("write");
    if seal {
        rustix::fs::fcntl_add_seals(&fd, SealFlags::WRITE | SealFlags::GROW | SealFlags::SHRINK)
            .expect("seal");
    }
    fd
}

struct Env {
    _dir: tempfile::TempDir,
    dir: PathBuf,
    fake: Fake,
    name: String,
    client: Connection,
    _broker: enzimos_ai_broker::Broker,
}

async fn setup(root: &std::path::Path, edit: impl FnOnce(&mut Config, &std::path::Path)) -> Env {
    let tmp = tempfile::Builder::new()
        .prefix("b")
        .tempdir_in(root)
        .expect("tmp");
    let dir = tmp.path().to_path_buf();
    let sock = dir.join("ai.sock");
    let fake = Fake::spawn(&sock);
    let mut config = Config {
        inference_socket: sock,
        channel_dir: dir.join("ch"),
        disabled_flag: dir.join("disabled"),
        proc_root: "/proc".into(),
        roles: RoleTable::default(),
        linger: Duration::from_secs(2),
        grants_file: Some(dir.join("grants.json")),
        consent_follow_up: Duration::ZERO,
    };
    edit(&mut config, &dir);
    let bus = Connection::session().await.expect("bus");
    let broker = enzimos_ai_broker::start(config, bus.clone(), false)
        .await
        .expect("broker");
    let name = bus.unique_name().expect("name").to_string();
    Env {
        _dir: tmp,
        dir,
        fake,
        name,
        client: Connection::session().await.expect("client"),
        _broker: broker,
    }
}

type Opts<'a> = HashMap<&'a str, Value<'a>>;

async fn signals(conn: &Connection) -> MessageStream {
    let rule = MatchRule::builder()
        .msg_type(Type::Signal)
        .interface("org.enzimos.AI1.Request")
        .expect("iface")
        .path_namespace("/org/enzimos/AI1/request")
        .expect("ns")
        .build();
    MessageStream::for_match_rule(rule, conn, Some(64))
        .await
        .expect("stream")
}

async fn call_work(
    conn: &Connection,
    dest: Option<&str>,
    iface: &str,
    method: &str,
    fd: &OwnedFd,
    opts: &Opts<'_>,
) -> zbus::Result<OwnedObjectPath> {
    let reply = conn
        .call_method(
            dest,
            OBJ,
            Some(iface),
            method,
            &(zbus::zvariant::Fd::from(fd.as_fd()), opts),
        )
        .await?;
    reply.body().deserialize::<OwnedObjectPath>()
}

async fn ocr(env: &Env, fd: &OwnedFd, opts: &Opts<'_>) -> zbus::Result<OwnedObjectPath> {
    call_work(
        &env.client,
        Some(&env.name),
        "org.enzimos.AI1.OCR",
        "Recognize",
        fd,
        opts,
    )
    .await
}

/// Waits for the Response on `path`, collecting Progress phases.
async fn response(
    stream: &mut MessageStream,
    path: &str,
) -> (u32, HashMap<String, OwnedValue>, Vec<String>) {
    let mut phases = Vec::new();
    let wait = async {
        while let Some(Ok(m)) = stream.next().await {
            let h = m.header();
            if h.path().map(|p| p.as_str()) != Some(path) {
                continue;
            }
            match h.member().map(|m| m.as_str()) {
                Some("Progress") => {
                    let (phase, _): (String, f64) = m.body().deserialize().expect("progress");
                    phases.push(phase);
                }
                Some("Response") => {
                    let (code, results): (u32, HashMap<String, OwnedValue>) =
                        m.body().deserialize().expect("response");
                    return (code, results);
                }
                _ => {}
            }
        }
        panic!("stream ended");
    };
    let (code, results) = tokio::time::timeout(Duration::from_secs(20), wait)
        .await
        .expect("response in time");
    (code, results, phases)
}

fn error_name(e: &zbus::Error) -> String {
    match e {
        zbus::Error::MethodError(name, _, _) => name.to_string(),
        other => format!("{other:?}"),
    }
}

fn s(v: &OwnedValue) -> String {
    String::try_from(v.try_clone().expect("clone")).expect("string")
}

async fn eventually(mut f: impl FnMut() -> bool) -> bool {
    for _ in 0..100 {
        if f() {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    false
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ocr_happy_path_with_sealed_memfd_and_regular_file() {
    let Some(root) = session() else { return };
    let env = setup(&root, |_, _| {}).await;
    let mut stream = signals(&env.client).await;
    let fd = memfd(b"\x89PNG image bytes", true);
    let mut o = Opts::new();
    o.insert("handle_token", Value::from("t1"));
    o.insert("level", Value::from("words"));
    let path = ocr(&env, &fd, &o).await.expect("submitted");
    let me = env
        .client
        .unique_name()
        .expect("me")
        .trim_start_matches(':')
        .replace('.', "_");
    assert_eq!(
        path.as_str(),
        format!("/org/enzimos/AI1/request/{me}/t1"),
        "predicted path"
    );
    let (code, results, phases) = response(&mut stream, path.as_str()).await;
    assert_eq!(code, 0, "success: {results:?}");
    assert_eq!(s(&results["text"]), "fake:16", "result text");
    assert_eq!(
        results["lines"].value_signature().to_string(),
        "aa{sv}",
        "typed lines"
    );
    assert!(
        phases.contains(&"running".to_owned()),
        "progress {phases:?}"
    );
    let job = env.fake.jobs().pop().expect("job");
    assert_eq!(
        job.caller.kind,
        enzimos_ai_ipc::CallerKind::Native,
        "native"
    );
    assert_eq!(job.options["level"], "words", "normalized options");
    assert_eq!(job.input.as_ref().map(|i| i.bytes), Some(16), "bytes");
    let reply = env
        .client
        .call_method(
            Some(&*env.name),
            path.as_str(),
            Some("org.enzimos.AI1.Request"),
            "GetResult",
            &(),
        )
        .await
        .expect("GetResult");
    let (code, _): (u32, HashMap<String, OwnedValue>) = reply.body().deserialize().expect("body");
    assert_eq!(code, 0, "GetResult");

    let file = tempfile::NamedTempFile::new_in(&env.dir).expect("file");
    std::fs::write(file.path(), b"png-ish").expect("write");
    let f = OwnedFd::from(std::fs::File::open(file.path()).expect("open"));
    let path = ocr(&env, &f, &Opts::new()).await.expect("file submitted");
    let (code, results, _) = response(&mut stream, path.as_str()).await;
    assert_eq!(
        (code, s(&results["text"])),
        (0, "fake:7".to_owned()),
        "snapshot"
    );
    tokio::time::sleep(Duration::from_millis(2500)).await;
    let gone = env
        .client
        .call_method(
            Some(&*env.name),
            path.as_str(),
            Some("org.enzimos.AI1.Request"),
            "GetResult",
            &(),
        )
        .await;
    assert!(gone.is_err(), "object removed");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn refusals_before_a_request_exists() {
    let Some(root) = session() else { return };
    let env = setup(&root, |_, _| {}).await;
    let fd = memfd(b"img", true);
    let mut o = Opts::new();
    o.insert("colour", Value::from("red"));
    let e = ocr(&env, &fd, &o).await.expect_err("unknown option");
    assert_eq!(
        error_name(&e),
        "org.enzimos.AI1.Error.Unsupported",
        "unknown option"
    );
    let unsealed = memfd(b"img", false);
    let e = ocr(&env, &unsealed, &Opts::new())
        .await
        .expect_err("unsealed");
    assert_eq!(
        error_name(&e),
        "org.enzimos.AI1.Error.InvalidInput",
        "unsealed memfd"
    );
    let (r, _w) = rustix::pipe::pipe().expect("pipe");
    let e = ocr(&env, &r, &Opts::new()).await.expect_err("pipe");
    assert_eq!(error_name(&e), "org.enzimos.AI1.Error.InvalidInput", "pipe");
    // Control is refused on the public bus.
    let e = env
        .client
        .call_method(
            Some(&*env.name),
            OBJ,
            Some("org.enzimos.AI1.Control"),
            "ListServices",
            &(),
        )
        .await
        .expect_err("control");
    assert_eq!(
        error_name(&e),
        "org.enzimos.AI1.Error.Denied",
        "control on bus"
    );
    std::fs::write(env.dir.join("disabled"), b"").expect("flag");
    let e = ocr(&env, &fd, &Opts::new()).await.expect_err("disabled");
    assert_eq!(error_name(&e), "org.enzimos.AI1.Error.Disabled", "disabled");
    std::fs::remove_file(env.dir.join("disabled")).expect("rm");
    let reply = env
        .client
        .call_method(
            Some(&*env.name),
            OBJ,
            Some("org.enzimos.AI1.Capabilities"),
            "GetCapabilities",
            &(Opts::new(),),
        )
        .await
        .expect("caps");
    let caps: HashMap<String, HashMap<String, OwnedValue>> =
        reply.body().deserialize().expect("caps");
    assert_eq!(s(&caps["ocr"]["state"]), "ready", "ocr ready");
    assert_eq!(s(&caps["speech"]["state"]), "unavailable", "speech unknown");
    assert!(caps["ocr"].contains_key("limits"), "limits");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancel_is_idempotent_and_reaches_inference() {
    let Some(root) = session() else { return };
    let env = setup(&root, |_, _| {}).await;
    let mut stream = signals(&env.client).await;
    let fd = memfd(b"SLOW", true);
    let path = ocr(&env, &fd, &Opts::new()).await.expect("submitted");
    assert!(
        eventually(|| !env.fake.jobs().is_empty()).await,
        "job reached inference"
    );
    let busy = env
        .client
        .call_method(
            Some(&*env.name),
            path.as_str(),
            Some("org.enzimos.AI1.Request"),
            "GetResult",
            &(),
        )
        .await
        .expect_err("running");
    assert_eq!(
        error_name(&busy),
        "org.enzimos.AI1.Error.Busy",
        "GetResult while running"
    );
    // Another connection may not touch it.
    let other = Connection::session().await.expect("other");
    let e = other
        .call_method(
            Some(&*env.name),
            path.as_str(),
            Some("org.enzimos.AI1.Request"),
            "Cancel",
            &(),
        )
        .await
        .expect_err("foreign cancel");
    assert_eq!(error_name(&e), "org.enzimos.AI1.Error.Denied", "owner only");
    for _ in 0..2 {
        env.client
            .call_method(
                Some(&*env.name),
                path.as_str(),
                Some("org.enzimos.AI1.Request"),
                "Cancel",
                &(),
            )
            .await
            .expect("cancel");
    }
    let (code, _, _) = response(&mut stream, path.as_str()).await;
    assert_eq!(code, 1, "cancelled");
    let id = env.fake.jobs()[0].id;
    assert!(
        eventually(|| env.fake.cancels().contains(&id)).await,
        "inference saw Cancel"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn quota_is_busy_and_inference_down_is_busy() {
    let Some(root) = session() else { return };
    let env = setup(&root, |_, _| {}).await;
    let fd = memfd(b"SLOW", true);
    let a = ocr(&env, &fd, &Opts::new()).await.expect("first");
    let b = ocr(&env, &fd, &Opts::new()).await.expect("second (queued)");
    let e = ocr(&env, &fd, &Opts::new()).await.expect_err("third");
    assert_eq!(
        error_name(&e),
        "org.enzimos.AI1.Error.Busy",
        "per-app quota"
    );
    if let zbus::Error::MethodError(_, Some(m), _) = &e {
        assert!(m.starts_with("retry_after_ms="), "retry hint {m}");
    }
    for p in [a, b] {
        env.client
            .call_method(
                Some(&*env.name),
                p.as_str(),
                Some("org.enzimos.AI1.Request"),
                "Cancel",
                &(),
            )
            .await
            .expect("cancel");
    }

    let env = setup(&root, |c, d| c.inference_socket = d.join("missing.sock")).await;
    let mut stream = signals(&env.client).await;
    let path = ocr(&env, &memfd(b"x", true), &Opts::new())
        .await
        .expect("submitted");
    let (code, results, _) = response(&mut stream, path.as_str()).await;
    assert_eq!(
        (code, s(&results["error"])),
        (2, "Busy".to_owned()),
        "inference down"
    );
    assert!(results.contains_key("retry_after_ms"), "retry");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn leaving_the_bus_cancels() {
    let Some(root) = session() else { return };
    let env = setup(&root, |_, _| {}).await;
    let leaver = Connection::session().await.expect("leaver");
    let fd = memfd(b"SLOW", true);
    let path = call_work(
        &leaver,
        Some(&env.name),
        "org.enzimos.AI1.OCR",
        "Recognize",
        &fd,
        &Opts::new(),
    )
    .await
    .expect("submitted");
    assert!(
        eventually(|| !env.fake.jobs().is_empty()).await,
        "job reached inference"
    );
    let id = env.fake.jobs()[0].id;
    drop(leaver);
    assert!(
        eventually(|| env.fake.cancels().contains(&id)).await,
        "cancelled on NameOwnerChanged"
    );
    let e = env
        .client
        .call_method(
            Some(&*env.name),
            path.as_str(),
            Some("org.enzimos.AI1.Request"),
            "GetResult",
            &(),
        )
        .await
        .expect_err("removed");
    assert!(
        error_name(&e).contains("UnknownObject") || error_name(&e).contains("UnknownMethod"),
        "{e}"
    );
}

/// Child mode for `caller_exit_cancels`: submit a slow request and exit.
#[test]
fn child_helper() {
    let Ok(dest) = std::env::var("ENZIMOS_AI_TEST_CHILD") else {
        return;
    };
    let rt = tokio::runtime::Runtime::new().expect("rt");
    rt.block_on(async {
        let conn = Connection::session().await.expect("bus");
        let fd = memfd(b"SLOW", true);
        call_work(
            &conn,
            Some(&dest),
            "org.enzimos.AI1.OCR",
            "Recognize",
            &fd,
            &Opts::new(),
        )
        .await
        .expect("submitted");
        tokio::time::sleep(Duration::from_millis(300)).await;
        std::process::exit(0);
    });
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn caller_exit_cancels() {
    let Some(root) = session() else { return };
    let env = setup(&root, |_, _| {}).await;
    let status = tokio::process::Command::new(std::env::current_exe().expect("exe"))
        .args(["--exact", "child_helper", "--nocapture"])
        .env("ENZIMOS_AI_TEST_CHILD", &env.name)
        .status()
        .await
        .expect("child");
    assert!(status.success(), "child ran");
    assert!(
        eventually(|| !env.fake.jobs().is_empty()).await,
        "child's job reached inference"
    );
    let id = env.fake.jobs()[0].id;
    assert!(
        eventually(|| env.fake.cancels().contains(&id)).await,
        "cancelled after exit"
    );
}

fn trusted_roles() -> RoleTable {
    let me = std::env::current_exe().expect("exe");
    RoleTable {
        roles: vec![(Role::Settings, me.clone())],
        launchers: vec![(me, vec![Role::Shell])],
    }
}

async fn p2p(stream: tokio::net::UnixStream) -> Connection {
    zbus::connection::Builder::unix_stream(stream)
        .p2p()
        .build()
        .await
        .expect("p2p")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn trusted_channels_verified_connect_and_issuer() {
    let Some(root) = session() else { return };
    let env = setup(&root, |c, _| c.roles = trusted_roles()).await;

    // Verified connect: this test binary is the "settings" executable.
    let stream = tokio::net::UnixStream::connect(env.dir.join("ch/trusted.sock"))
        .await
        .expect("connect");
    let settings = p2p(stream).await;
    let reply = settings
        .call_method(
            None::<&str>,
            OBJ,
            Some("org.enzimos.AI1.Control"),
            "ListServices",
            &(),
        )
        .await
        .expect("ListServices");
    let services: Vec<HashMap<String, OwnedValue>> = reply.body().deserialize().expect("services");
    assert_eq!(s(&services[0]["id"]), "ocr", "forwarded");
    settings
        .call_method(
            None::<&str>,
            OBJ,
            Some("org.enzimos.AI1.Control"),
            "SetRuntime",
            &("ocr", "cpu"),
        )
        .await
        .expect("settings may write");
    let rule = MatchRule::builder()
        .msg_type(Type::Signal)
        .interface("org.enzimos.AI1.Control.Job")
        .expect("i")
        .build();
    let mut jobs = MessageStream::for_match_rule(rule, &settings, Some(16))
        .await
        .expect("stream");
    let reply = settings
        .call_method(
            None::<&str>,
            OBJ,
            Some("org.enzimos.AI1.Control"),
            "Benchmark",
            &("ocr", "cpu", Opts::new()),
        )
        .await
        .expect("Benchmark");
    let job: OwnedObjectPath = reply.body().deserialize().expect("job");
    assert!(
        job.as_str().starts_with("/org/enzimos/AI1/job/"),
        "job path"
    );
    let finished = tokio::time::timeout(Duration::from_secs(10), async {
        while let Some(Ok(m)) = jobs.next().await {
            if m.header().member().map(|m| m.as_str()) == Some("Finished") {
                let (code, r): (u32, HashMap<String, OwnedValue>) =
                    m.body().deserialize().expect("body");
                return (code, r);
            }
        }
        panic!("ended")
    })
    .await
    .expect("finished");
    assert_eq!(finished.0, 0, "benchmark ok");
    assert!(finished.1.contains_key("throughput"), "result");
    let mut stream = signals(&settings).await;
    let path = call_work(
        &settings,
        None,
        "org.enzimos.AI1.OCR",
        "Recognize",
        &memfd(b"img", true),
        &Opts::new(),
    )
    .await
    .expect("ocr on channel");
    assert!(
        path.as_str().starts_with("/org/enzimos/AI1/request/p2p/"),
        "p2p path"
    );
    let (code, _, _) = response(&mut stream, path.as_str()).await;
    assert_eq!(code, 0, "ocr");
    assert_eq!(
        env.fake.jobs().last().expect("job").caller.id,
        "settings",
        "attributed to role"
    );

    // Issuer: the launcher (this binary) may issue "shell" only.
    let issued = issue(&env.dir, "shell").expect("issued");
    let shell = p2p(issued).await;
    shell
        .call_method(
            None::<&str>,
            OBJ,
            Some("org.enzimos.AI1.Control"),
            "GetMemoryPolicy",
            &(),
        )
        .await
        .expect("shell may read");
    let e = shell
        .call_method(
            None::<&str>,
            OBJ,
            Some("org.enzimos.AI1.Control"),
            "SetRuntime",
            &("ocr", "cpu"),
        )
        .await
        .expect_err("shell may not write");
    assert_eq!(error_name(&e), "org.enzimos.AI1.Error.Denied", "read-only");
    assert!(
        issue(&env.dir, "settings").is_none(),
        "not issuable by this launcher"
    );
}

/// Asks issuer.sock for a role; returns the issued channel.
fn issue(dir: &std::path::Path, role: &str) -> Option<tokio::net::UnixStream> {
    use rustix::net::{RecvAncillaryBuffer, RecvAncillaryMessage, RecvFlags};
    use std::io::Write;
    let mut s =
        std::os::unix::net::UnixStream::connect(dir.join("ch/issuer.sock")).expect("connect");
    s.write_all(format!("{role}\n").as_bytes()).expect("write");
    let mut buf = [0u8; 16];
    let mut space = [std::mem::MaybeUninit::<u8>::uninit(); rustix::cmsg_space!(ScmRights(1))];
    let mut control = RecvAncillaryBuffer::new(&mut space);
    let r = rustix::net::recvmsg(
        &s,
        &mut [std::io::IoSliceMut::new(&mut buf)],
        &mut control,
        RecvFlags::CMSG_CLOEXEC,
    )
    .expect("recv");
    let mut fd = None;
    for m in control.drain() {
        if let RecvAncillaryMessage::ScmRights(mut rights) = m {
            fd = rights.next();
        }
    }
    if &buf[..r.bytes] != b"OK\n" {
        return None;
    }
    let stream = std::os::unix::net::UnixStream::from(fd?);
    stream.set_nonblocking(true).expect("nonblocking");
    Some(tokio::net::UnixStream::from_std(stream).expect("tokio"))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn trusted_connect_from_an_unlisted_executable_is_closed() {
    let Some(root) = session() else { return };
    let env = setup(&root, |c, _| {
        c.roles = RoleTable {
            roles: vec![(Role::Settings, "/usr/bin/true".into())],
            launchers: Vec::new(),
        };
    })
    .await;
    let stream = tokio::net::UnixStream::connect(env.dir.join("ch/trusted.sock"))
        .await
        .expect("connect");
    let r = tokio::time::timeout(
        Duration::from_secs(5),
        zbus::connection::Builder::unix_stream(stream).p2p().build(),
    )
    .await
    .expect("closed promptly");
    assert!(r.is_err(), "refused");
    assert!(issue(&env.dir, "shell").is_none(), "no launchers");
}

/// A fake Shell Access dialog on the private bus.
struct FakeAccess {
    answer: Arc<Mutex<u32>>,
    seen: Arc<Mutex<Vec<(String, String, String)>>>,
    /// Check the always-allow choice when answering.
    always: Arc<Mutex<bool>>,
    /// How long the person takes to answer.
    delay: Arc<Mutex<Duration>>,
}

#[zbus::interface(name = "org.freedesktop.impl.portal.Access")]
impl FakeAccess {
    #[allow(clippy::too_many_arguments, reason = "the portal signature")]
    async fn access_dialog(
        &self,
        _handle: zbus::zvariant::ObjectPath<'_>,
        app_id: &str,
        parent_window: &str,
        title: &str,
        _subtitle: &str,
        _body: &str,
        options: HashMap<String, OwnedValue>,
    ) -> (u32, HashMap<String, OwnedValue>) {
        self.seen
            .lock()
            .expect("seen")
            .push((app_id.into(), parent_window.into(), title.into()));
        let delay = *self.delay.lock().expect("delay");
        tokio::time::sleep(delay).await;
        let offered = options
            .get("choices")
            .and_then(|value| value.try_clone().ok())
            .and_then(|value| {
                Vec::<(String, String, Vec<(String, String)>, String)>::try_from(value).ok()
            })
            .is_some_and(|choices| choices.iter().any(|choice| choice.0 == "always"));
        let mut results = HashMap::new();
        if offered {
            let value = if *self.always.lock().expect("always") {
                "true"
            } else {
                "false"
            };
            let choices = vec![("always".to_owned(), value.to_owned())];
            results.insert(
                "choices".to_owned(),
                OwnedValue::try_from(Value::from(choices)).expect("choices"),
            );
        }
        (*self.answer.lock().expect("answer"), results)
    }
}

async fn complete(env: &Env) -> zbus::Result<(OwnedObjectPath, zbus::zvariant::OwnedFd)> {
    let reply = env.client.call_method(
        Some(env.name.as_str()),
        OBJ,
        Some("org.enzimos.AI1.Chat"),
        "Complete",
        &(r#"{"messages":[{"role":"user","content":"Hello"}]}"#, Opts::new()),
    ).await?;
    reply.body().deserialize()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn flatpak_caller_is_asked_and_denial_fails() {
    let Some(root) = session() else { return };
    // Fixture /proc: this process looks like a Flatpak's bus proxy.
    let procdir = tempfile::Builder::new()
        .prefix("p")
        .tempdir_in(&root)
        .expect("proc");
    let p = procdir.path();
    let pid = std::process::id().to_string();
    std::fs::create_dir_all(p.join("host")).expect("host");
    std::fs::create_dir_all(p.join("sandbox")).expect("sandbox");
    std::fs::create_dir_all(p.join("self")).expect("self");
    std::fs::create_dir_all(p.join(&pid)).expect("pid");
    std::os::unix::fs::symlink(p.join("host"), p.join("self/root")).expect("self root");
    std::os::unix::fs::symlink(p.join("sandbox"), p.join(&pid).join("root")).expect("root");
    std::fs::copy("/proc/self/status", p.join(&pid).join("status")).expect("status");
    std::fs::write(p.join(&pid).join("environ"), b"HOME=/h\0").expect("environ");
    std::os::unix::fs::symlink(
        std::env::current_exe().expect("exe"),
        p.join(&pid).join("exe"),
    )
    .expect("exe");
    std::fs::write(
        p.join("sandbox/.flatpak-info"),
        "[Application]\nname=org.example.Fixture\n",
    )
    .expect("info");
    let proc_root = p.to_path_buf();

    let answer = Arc::new(Mutex::new(0u32));
    let seen = Arc::new(Mutex::new(Vec::new()));
    let always = Arc::new(Mutex::new(false));
    let delay = Arc::new(Mutex::new(Duration::ZERO));
    let _portal = zbus::connection::Builder::session()
        .expect("builder")
        .name("org.freedesktop.impl.portal.desktop.enzui")
        .expect("name")
        .serve_at(
            "/org/freedesktop/portal/desktop",
            FakeAccess {
                answer: Arc::clone(&answer),
                seen: Arc::clone(&seen),
                always: Arc::clone(&always),
                delay: Arc::clone(&delay),
            },
        )
        .expect("serve")
        .build()
        .await
        .expect("portal");

    let env = setup(&root, |c, _| {
        c.proc_root = proc_root;
        c.roles = trusted_roles();
    })
    .await;
    let mut stream = signals(&env.client).await;
    let mut o = Opts::new();
    o.insert("parent_window", Value::from("wayland:abc"));
    let fd = memfd(b"img", true);
    let path = ocr(&env, &fd, &o).await.expect("submitted");
    let (code, _, phases) = response(&mut stream, path.as_str()).await;
    assert_eq!(code, 0, "allowed once");
    assert!(
        phases.contains(&"consent".to_owned()),
        "consent phase {phases:?}"
    );
    let job = env.fake.jobs().pop().expect("job");
    assert_eq!(
        job.caller.kind,
        enzimos_ai_ipc::CallerKind::Flatpak,
        "flatpak"
    );
    assert_eq!(job.caller.id, "org.example.Fixture", "verified id");
    {
        let seen = seen.lock().expect("seen");
        assert_eq!(seen[0].0, "org.example.Fixture", "dialog app id");
        assert_eq!(seen[0].1, "wayland:abc", "parent");
        assert!(seen[0].2.contains("on-device AI"), "fixed wording");
    }

    let (path, output) = complete(&env).await.expect("chat submitted");
    let (code, results, phases) = response(&mut stream, path.as_str()).await;
    assert_eq!(code, 0);
    assert_eq!(s(&results["model"]), "fake-chat");
    assert!(phases.iter().any(|phase| phase == "consent"));
    let mut pipe = std::fs::File::from(OwnedFd::from(output));
    let mut payload = String::new();
    std::io::Read::read_to_string(&mut pipe, &mut payload).expect("chat stream");
    assert_eq!(payload.trim_end(), r#"{"choices":[{"delta":{"content":"hello"}}]}"#);

    let other = Connection::session().await.expect("other client");
    let error = other.call_method(
        Some(env.name.as_str()),
        path.as_str(),
        Some("org.enzimos.AI1.Request"),
        "GetResult",
        &(),
    ).await.expect_err("result is caller-owned");
    assert_eq!(error_name(&error), "org.enzimos.AI1.Error.Denied");

    *answer.lock().expect("answer") = 1;
    let jobs_before = env.fake.jobs().len();
    let path = ocr(&env, &fd, &Opts::new()).await.expect("submitted");
    let (code, results, _) = response(&mut stream, path.as_str()).await;
    assert_eq!(
        (code, s(&results["error"])),
        (2, "Denied".to_owned()),
        "denied"
    );
    assert_eq!(
        env.fake.jobs().len(),
        jobs_before,
        "nothing reached inference"
    );

    let (path, output) = complete(&env).await.expect("chat submitted");
    let (code, results, _) = response(&mut stream, path.as_str()).await;
    assert_eq!((code, s(&results["error"])), (2, "Denied".into()));
    let pipe = std::fs::File::from(OwnedFd::from(output));
    assert_eq!(std::io::Read::bytes(pipe).next().transpose().unwrap(), None);
    assert_eq!(env.fake.jobs().len(), jobs_before);

    let flag = env.dir.join("disabled");
    std::fs::write(&flag, b"").expect("disable local AI");
    let error = complete(&env).await.expect_err("system switch gates chat");
    assert_eq!(error_name(&error), "org.enzimos.AI1.Error.Disabled");
    std::fs::remove_file(flag).expect("re-enable fixture");

    // Settings revokes the app: its running request is cancelled.
    *answer.lock().expect("answer") = 0;
    let slow = memfd(b"SLOW", true);
    let path = ocr(&env, &slow, &Opts::new()).await.expect("submitted");
    assert!(
        eventually(|| env.fake.jobs().len() > jobs_before).await,
        "running"
    );
    let sock = tokio::net::UnixStream::connect(env.dir.join("ch/trusted.sock"))
        .await
        .expect("connect");
    let settings = p2p(sock).await;
    settings
        .call_method(
            None::<&str>,
            OBJ,
            Some("org.enzimos.AI1.Control"),
            "RevokeGrant",
            &("org.example.Fixture", ""),
        )
        .await
        .expect("revoke");
    let (code, _, _) = response(&mut stream, path.as_str()).await;
    assert_eq!(code, 1, "revoked work is cancelled");
    let reply = settings
        .call_method(
            None::<&str>,
            OBJ,
            Some("org.enzimos.AI1.Control"),
            "ListGrants",
            &(),
        )
        .await
        .expect("grants");
    let grants: Vec<HashMap<String, OwnedValue>> = reply.body().deserialize().expect("grants");
    assert!(
        grants.is_empty(),
        "an Allow without the choice is not remembered"
    );

    // The request's time limit starts after the person answers.
    *delay.lock().expect("delay") = Duration::from_secs(3);
    let mut o = Opts::new();
    o.insert("timeout_ms", Value::from(300u32));
    let path = ocr(&env, &fd, &o).await.expect("submitted");
    let (code, results, _) = response(&mut stream, path.as_str()).await;
    assert_eq!(code, 0, "a slow answer is not a timeout: {results:?}");
    *delay.lock().expect("delay") = Duration::ZERO;

    // Always allow is remembered, listed and saved until Settings revokes it.
    *always.lock().expect("always") = true;
    let path = ocr(&env, &fd, &Opts::new()).await.expect("submitted");
    assert_eq!(response(&mut stream, path.as_str()).await.0, 0);
    let asked = seen.lock().expect("seen").len();
    let path = ocr(&env, &fd, &Opts::new()).await.expect("submitted");
    assert_eq!(response(&mut stream, path.as_str()).await.0, 0);
    assert_eq!(seen.lock().expect("seen").len(), asked, "not asked again");
    let reply = settings
        .call_method(
            None::<&str>,
            OBJ,
            Some("org.enzimos.AI1.Control"),
            "ListGrants",
            &(),
        )
        .await
        .expect("grants");
    let grants: Vec<HashMap<String, OwnedValue>> = reply.body().deserialize().expect("grants");
    assert_eq!(grants.len(), 1);
    assert_eq!(s(&grants[0]["app_id"]), "org.example.Fixture");
    assert_eq!(s(&grants[0]["capability"]), "ocr");
    let saved = std::fs::read_to_string(env.dir.join("grants.json")).expect("saved");
    assert!(saved.contains("org.example.Fixture"), "{saved}");
    settings
        .call_method(
            None::<&str>,
            OBJ,
            Some("org.enzimos.AI1.Control"),
            "RevokeGrant",
            &("org.example.Fixture", "ocr"),
        )
        .await
        .expect("revoke");
    let saved = std::fs::read_to_string(env.dir.join("grants.json")).expect("saved");
    assert!(!saved.contains("org.example.Fixture"), "{saved}");
    *always.lock().expect("always") = false;
    *answer.lock().expect("answer") = 1;
    let path = ocr(&env, &fd, &Opts::new()).await.expect("submitted");
    let (code, results, _) = response(&mut stream, path.as_str()).await;
    assert_eq!(
        (code, s(&results["error"])),
        (2, "Denied".into()),
        "asked again"
    );
    assert_eq!(seen.lock().expect("seen").len(), asked + 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn timeout_and_worker_crash_are_internal() {
    let Some(root) = session() else { return };
    let env = setup(&root, |_, _| {}).await;
    let mut stream = signals(&env.client).await;
    let path = ocr(&env, &memfd(b"CRASH", true), &Opts::new())
        .await
        .expect("submitted");
    let (code, results, _) = response(&mut stream, path.as_str()).await;
    assert_eq!(
        (code, s(&results["error"]), s(&results["reason"])),
        (2, "Internal".to_owned(), "worker-crashed".to_owned()),
        "crash"
    );
    let mut o = Opts::new();
    o.insert("timeout_ms", Value::from(300u32));
    let path = ocr(&env, &memfd(b"SLOW", true), &o)
        .await
        .expect("submitted");
    let (code, results, _) = response(&mut stream, path.as_str()).await;
    assert_eq!(
        (code, s(&results["reason"])),
        (2, "timeout".to_owned()),
        "broker deadline"
    );
    let id = env.fake.jobs().last().expect("job").id;
    assert!(
        eventually(|| env.fake.cancels().contains(&id)).await,
        "inference told to stop"
    );
    env.client
        .call_method(
            Some(&*env.name),
            OBJ,
            Some("org.enzimos.AI1.Capabilities"),
            "KeepWarm",
            &("ocr", 9999u32),
        )
        .await
        .expect("keep warm");
    assert!(
        eventually(|| env
            .fake
            .log
            .lock()
            .expect("log")
            .keep_warm
            .contains(&("ocr".to_owned(), 300)))
        .await,
        "clamped hint"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn other_capabilities_forward_and_map_descriptors() {
    let Some(root) = session() else { return };
    let env = setup(&root, |_, _| {}).await;
    let mut stream = signals(&env.client).await;
    // Background removal: the fake returns a sealed memfd as "cutout".
    let path = call_work(
        &env.client,
        Some(&env.name),
        "org.enzimos.AI1.Image",
        "RemoveBackground",
        &memfd(b"img", true),
        &Opts::new(),
    )
    .await
    .expect("submitted");
    let (code, results, _) = response(&mut stream, path.as_str()).await;
    assert_eq!(code, 0, "{results:?}");
    let Value::Fd(cutout) = &*results["cutout"] else {
        panic!("not an fd")
    };
    let cutout = cutout.as_fd().try_clone_to_owned().expect("dup");
    let mut buf = [0u8; 16];
    let n = rustix::io::pread(&cutout, &mut buf, 0).expect("read");
    assert!(buf[..n].starts_with(b"\x89PNG"), "cutout bytes");
    // Object selection: prompts are validated, then forwarded.
    let segment = |opts: Opts<'static>| {
        let env = &env;
        async move {
            call_work(
                &env.client,
                Some(&env.name),
                "org.enzimos.AI1.Image",
                "Segment",
                &memfd(b"img", true),
                &opts,
            )
            .await
        }
    };
    let e = segment(Opts::new()).await.expect_err("no prompt");
    assert_eq!(error_name(&e), "org.enzimos.AI1.Error.InvalidInput");
    let mut o = Opts::new();
    o.insert("boxes", Value::from(vec![(1i32, 2i32, 0i32, 4i32)]));
    let e = segment(o).await.expect_err("empty box");
    assert_eq!(error_name(&e), "org.enzimos.AI1.Error.InvalidInput");
    let mut o = Opts::new();
    o.insert("region", Value::from((0i32, 0i32, 2i32, 2i32)));
    o.insert("points", Value::from(vec![(1i32, 1i32)]));
    let e = segment(o).await.expect_err("no region");
    assert_eq!(error_name(&e), "org.enzimos.AI1.Error.Unsupported");
    let mut o = Opts::new();
    o.insert("boxes", Value::from(vec![(1i32, 2i32, 3i32, 4i32)]));
    let path = segment(o).await.expect("submitted");
    let (code, results, _) = response(&mut stream, path.as_str()).await;
    assert_eq!(code, 0, "{results:?}");
    assert!(matches!(&*results["mask"], Value::Fd(_)), "mask fd");
    assert_eq!(
        <(i32, i32, i32, i32)>::try_from(results["box"].try_clone().expect("clone")).expect("box"),
        (1, 2, 3, 4)
    );
    let reply = env
        .client
        .call_method(
            Some(&*env.name),
            OBJ,
            Some("org.enzimos.AI1.Embeddings"),
            "EmbedText",
            &(vec!["a", "b"], Opts::new()),
        )
        .await
        .expect("embed");
    let path: OwnedObjectPath = reply.body().deserialize().expect("path");
    let (code, results, _) = response(&mut stream, path.as_str()).await;
    assert_eq!(code, 0, "embed");
    assert_eq!(
        results["vectors"].value_signature().to_string(),
        "aad",
        "vectors"
    );
    // Speech returns a pipe that the worker side writes.
    let reply = env
        .client
        .call_method(
            Some(&*env.name),
            OBJ,
            Some("org.enzimos.AI1.Speech"),
            "Synthesize",
            &("Hello.", Opts::new()),
        )
        .await
        .expect("speak");
    let (path, pcm): (OwnedObjectPath, zbus::zvariant::OwnedFd) =
        reply.body().deserialize().expect("body");
    let (code, _, _) = response(&mut stream, path.as_str()).await;
    assert_eq!(code, 0, "speech");
    let pcm: OwnedFd = pcm.into();
    let n = rustix::io::read(&pcm, &mut [0u8; 128]).expect("pcm");
    assert_eq!(n, 64, "pcm bytes");
    let mut o = Opts::new();
    o.insert("format", Value::from("bgra8"));
    o.insert("width", Value::from(10u32));
    o.insert("height", Value::from(10u32));
    o.insert("stride", Value::from(40u32));
    let e = ocr(&env, &memfd(&[0u8; 399], true), &o)
        .await
        .expect_err("short");
    assert_eq!(
        error_name(&e),
        "org.enzimos.AI1.Error.InvalidInput",
        "stride*height"
    );
    assert!(
        ocr(&env, &memfd(&[0u8; 400], true), &o).await.is_ok(),
        "exact"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn inference_restart_fails_in_flight_work_and_reconnects() {
    let Some(root) = session() else { return };
    let env = setup(&root, |_, _| {}).await;
    let mut stream = signals(&env.client).await;
    let path = ocr(&env, &memfd(b"SLOW", true), &Opts::new())
        .await
        .expect("submitted");
    assert!(eventually(|| !env.fake.jobs().is_empty()).await, "running");
    env.fake.kill_connections();
    let (code, results, _) = response(&mut stream, path.as_str()).await;
    assert_eq!(
        (code, s(&results["error"])),
        (2, "Internal".to_owned()),
        "lost"
    );
    let path = ocr(&env, &memfd(b"img", true), &Opts::new())
        .await
        .expect("submitted");
    let (code, _, _) = response(&mut stream, path.as_str()).await;
    assert_eq!(code, 0, "reconnected");
}

#[tokio::test]
async fn idle_connection_recovers_without_a_job() {
    let dir = tempfile::tempdir().unwrap();
    let socket = dir.path().join("inference.sock");
    let fake = Fake::spawn(&socket);
    let client = enzimos_ai_broker::inference::Inference::new(socket);
    let mut changes = client.subscribe_changed();
    let task = tokio::spawn(Arc::clone(&client).maintain());
    tokio::time::timeout(Duration::from_secs(10), async {
        changes.recv().await.unwrap();
        fake.kill_connections();
        changes.recv().await.unwrap();
        changes.recv().await.unwrap();
        assert!(client.connected().await);
    })
    .await
    .unwrap();
    task.abort();
}
