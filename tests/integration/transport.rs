// SPDX-License-Identifier: MIT
//! The supervisor over its real socket, with a fake native runtime.
use enzimos_inference_service::policy::server_command;
use enzimos_inference_service::supervisor::{Supervisor, bind};
use serde_json::{Value, json};
use std::{
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::UnixStream,
};

fn fake_engine() -> PathBuf {
    let exe = std::env::current_exe().unwrap();
    exe.parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("examples/fake_engine")
}

fn config(dir: &Path) -> Value {
    let model = dir.join("model.gguf");
    std::fs::write(&model, b"weights").unwrap();
    let sha = enzimos_inference_service::policy::file_sha256(&model).unwrap();
    json!({"schema": 1, "default_model": "m", "idle_seconds": 3600,
           "runtimes": {"cpu": {"server": fake_engine(), "environment": {"FAKE_LOG": dir.join("requests.log")}}},
           "models": {"m": {"path": model, "sha256": sha}}})
}

struct Running {
    socket: PathBuf,
    _dir: tempfile::TempDir,
}

async fn start(edit: impl FnOnce(&mut Value, &Path)) -> Running {
    let dir = tempfile::tempdir().unwrap();
    std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
    let mut config = config(dir.path());
    edit(&mut config, dir.path());
    let socket = dir.path().join("run/service.sock");
    let listener = bind(&socket).unwrap();
    let supervisor = Supervisor::new(config, socket.parent().unwrap(), None).unwrap();
    tokio::spawn(supervisor.clone().serve(listener));
    tokio::spawn(supervisor.monitor());
    Running { socket, _dir: dir }
}

async fn send(socket: &Path, raw: String) -> String {
    let mut stream = UnixStream::connect(socket).await.unwrap();
    stream.write_all(raw.as_bytes()).await.unwrap();
    let mut out = String::new();
    stream.read_to_string(&mut out).await.unwrap();
    out
}
fn post(path: &str, body: &Value) -> String {
    let data = body.to_string();
    format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{data}",
        data.len()
    )
}
async fn status(socket: &Path) -> Value {
    let out = send(socket, "GET /status HTTP/1.1\r\n\r\n".into()).await;
    serde_json::from_str(out.split("\r\n\r\n").nth(1).unwrap()).unwrap()
}
fn logged(dir: &Path) -> Vec<Value> {
    std::fs::read_to_string(dir.join("requests.log"))
        .unwrap_or_default()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

#[tokio::test(flavor = "current_thread")]
async fn health_does_not_load_and_streaming_applies_model_policy() {
    let run = start(|_, _| {}).await;
    assert!(status(&run.socket).await["loaded_model"].is_null());
    let out = send(
        &run.socket,
        post(
            "/v1/chat/completions",
            &json!({"messages": [{"role": "user", "content": "hi"}], "stream": true}),
        ),
    )
    .await;
    assert!(
        out.starts_with("HTTP/1.1 200 OK") && out.contains("\"two\""),
        "{out}"
    );
    let body = &logged(run._dir.path())[0];
    assert_eq!(
        (
            body["max_tokens"].as_u64(),
            body["cache_prompt"].as_bool(),
            body["model"].as_str()
        ),
        (Some(2048), Some(false), Some("m"))
    );
    assert_eq!(status(&run.socket).await["loaded_model"], "m");
    let prefetch = send(
        &run.socket,
        post("/v1/models/warmup", &json!({"model": "m"})),
    )
    .await;
    assert!(prefetch.contains("\"warmed\":false"), "{prefetch}");
    assert_eq!(logged(run._dir.path()).len(), 1);
    let refused = send(
        &run.socket,
        post(
            "/v1/chat/completions",
            &json!({"messages": [], "max_tokens": 4096}),
        ),
    )
    .await;
    assert!(refused.starts_with("HTTP/1.1 400") && refused.contains("output limit"));
    let dup = send(
        &run.socket,
        "GET /status HTTP/1.1\r\nA: 1\r\na: 2\r\n\r\n".into(),
    )
    .await;
    assert!(dup.starts_with("HTTP/1.1 400"));
}

#[tokio::test(flavor = "current_thread")]
async fn a_server_keeps_the_chat_ready_beside_short_requests_when_memory_allows() {
    let turns = [
        (Some("a"), "guidance"),
        (Some("checks"), "short check"),
        (Some("checks"), "other check"),
        (None, "one request"),
        (Some("a"), "guidance"),
        (Some("checks"), "short check"),
    ];
    for (server, expected) in [
        (true, [false, false, true, false, true, false]),
        (false, [false, false, true, false, false, false]),
    ] {
        let run = start(|config, _| config["keep_prompts"] = json!(server)).await;
        for (conversation, system) in turns {
            let mut body = json!({"messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": "hello"},
            ]});
            if let Some(id) = conversation {
                body["conversation_id"] = json!(id);
            }
            if conversation == Some("a") {
                body["public_prefix"] = json!(true);
            }
            send(&run.socket, post("/v1/chat/completions", &body)).await;
        }
        let requests = logged(run._dir.path());
        let reused = requests.iter().map(|b| b["cache_prompt"] == true);
        assert_eq!(reused.collect::<Vec<_>>(), expected);
        let places = requests.iter().map(|b| b["id_slot"].as_u64());
        let expected = [0, 1, 1, 1, 0, 1].map(|place| server.then_some(place));
        assert_eq!(places.collect::<Vec<_>>(), expected);
    }

    let dir = tempfile::tempdir().unwrap();
    let mut config = config(dir.path());
    let model = std::fs::File::create(dir.path().join("model.gguf")).unwrap();
    model.set_len(1050 << 20).unwrap();
    config["context"] = json!(8192);
    for (server, limit, places, context) in [
        (true, 3072, "2", "10240"),
        (true, 1900, "1", "8192"),
        (false, 3072, "1", "8192"),
    ] {
        config["keep_prompts"] = json!(server);
        config["memory_mib"] = json!(limit);
        let args = server_command(&config, "m", "cpu", Path::new("/s"), None, 4).unwrap();
        for (name, expected) in [("--parallel", places), ("--ctx-size", context)] {
            let at = args.iter().position(|arg| arg == name).unwrap();
            assert_eq!(args[at + 1], expected, "{limit}");
        }
    }
}

#[tokio::test(flavor = "current_thread")]
async fn prompt_cache_shares_only_the_static_prefix_between_conversations() {
    let run = start(|_, _| {}).await;
    for (conversation, system, prompt) in [
        (Some("a"), "shared guidance", "private A"),
        (Some("a"), "shared guidance", "follow-up A"),
        (Some("b"), "shared guidance", "private B"),
        (Some("d"), "shared guidance", "needs another tool"),
        (Some("c"), "different guidance", "rejected by native"),
        (Some("c"), "different guidance", "private C"),
        (None, "different guidance", "unspecified conversation"),
    ] {
        let mut body = json!({
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "tools": [{"type": "function", "function": {"name": "lookup"}}],
        });
        if conversation == Some("d") {
            let extra = json!({"type": "function", "function": {"name": "extra"}});
            body["tools"].as_array_mut().unwrap().push(extra);
        }
        if system == "shared guidance" {
            body["public_prefix"] = json!(1);
        }
        if let Some(id) = conversation {
            body["conversation_id"] = json!(id);
        }
        send(&run.socket, post("/v1/chat/completions", &body)).await;
    }
    let requests = logged(run._dir.path());
    let flags = requests
        .iter()
        .map(|b| b["cache_prompt"].as_bool().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(
        flags,
        [false, true, true, true, true, true, false, false, false]
    );
    let prefix = &requests[2];
    assert_eq!(prefix["max_tokens"], 1);
    assert_eq!(prefix["add_generation_prompt"], false);
    assert_eq!(prefix["messages"][0], requests[1]["messages"][0]);
    assert_eq!(
        prefix["messages"][1],
        json!({"role": "user", "content": ""})
    );
    assert_eq!(prefix["tools"], requests[1]["tools"]);
    assert_eq!(requests[3]["messages"][1]["content"], "private B");
    assert_eq!(&requests[4], prefix);
    assert_eq!(requests[5]["tools"].as_array().unwrap().len(), 2);
    assert!(
        requests.iter().all(
            |body| body.get("conversation_id").is_none() && body.get("public_prefix").is_none()
        )
    );
}

#[tokio::test(flavor = "current_thread")]
async fn partial_idle_catalog_is_reusable_only_before_private_input() {
    let run = start(|_, _| {}).await;
    let system = json!({"role":"system","content":"Shared guidance"});
    let tool = json!({"type":"function","function":{"name":"lookup"}});
    let warm = send(
        &run.socket,
        post(
            "/v1/models/warmup",
            &json!({"model":"m","prefix":{
                "messages":[system,{"role":"user","content":""}], "tools":[tool],
                "chat_template_kwargs":{"enable_thinking":false}
            }}),
        ),
    )
    .await;
    assert!(warm.contains("\"prefix_cached\":true"), "{warm}");
    for (id, extra) in [("one", "more"), ("two", "different")] {
        let reply = send(
            &run.socket,
            post(
                "/v1/chat/completions",
                &json!({
                    "conversation_id":id,"messages":[system,{"role":"user","content":"private"}],
                    "tools":[tool,{"type":"function","function":{"name":extra}}]
                }),
            ),
        )
        .await;
        assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
    }
    let requests = logged(run._dir.path());
    assert_eq!(requests.len(), 3);
    assert_eq!(requests[0]["messages"][1]["content"], "");
    assert_eq!(requests[1]["cache_prompt"], true);
    assert_eq!(requests[2]["cache_prompt"], false);
}

fn wav(seconds: u32, rate: u32, channels: u16) -> Vec<u8> {
    let data = vec![0u8; (seconds * rate * u32::from(channels) * 2) as usize];
    let mut out = b"RIFF".to_vec();
    out.extend((36 + data.len() as u32).to_le_bytes());
    out.extend(b"WAVEfmt ");
    out.extend(16u32.to_le_bytes());
    out.extend(1u16.to_le_bytes());
    out.extend(channels.to_le_bytes());
    out.extend(rate.to_le_bytes());
    out.extend((rate * u32::from(channels) * 2).to_le_bytes());
    out.extend((channels * 2).to_le_bytes());
    out.extend(16u16.to_le_bytes());
    out.extend(b"data");
    out.extend((data.len() as u32).to_le_bytes());
    out.extend(data);
    out
}

#[tokio::test(flavor = "current_thread")]
async fn local_speech_is_bounded_and_transcribed() {
    use base64::Engine as _;
    let run = start(|c, dir| {
        // A scripted whisper-cli: writes the JSON transcript named by -of.
        let cli = dir.join("whisper-cli");
        std::fs::write(&cli, "#!/bin/sh\nwhile [ $# -gt 0 ]; do [ \"$1\" = -of ] && out=$2; shift; done\nprintf '{\"transcription\":[{\"text\":\" hello\"},{\"text\":\" world \"}]}' > \"$out.json\"\n").unwrap();
        std::fs::set_permissions(&cli, std::fs::Permissions::from_mode(0o755)).unwrap();
        let model = dir.join("speech.bin");
        std::fs::write(&model, b"speech").unwrap();
        c["models"]["voice"] = json!({"path": model, "kind": "speech", "sha256": enzimos_inference_service::policy::file_sha256(&model).unwrap()});
        c["speech"] = json!({"cli": cli});
    })
    .await;
    let encode = |a: &[u8]| base64::engine::general_purpose::STANDARD.encode(a);
    let ok = send(
        &run.socket,
        post(
            "/v1/audio/transcriptions",
            &json!({"model": "voice", "wav_base64": encode(&wav(1, 16000, 1))}),
        ),
    )
    .await;
    assert!(
        ok.starts_with("HTTP/1.1 200") && ok.contains("\"text\":\"hello world\""),
        "{ok}"
    );
    let valid = wav(1, 16000, 1);
    let mut padded = valid.clone();
    padded.extend(b"JUNK\x01\x00\x00\x00x\x00");
    let size = (padded.len() - 8) as u32;
    padded[4..8].copy_from_slice(&size.to_le_bytes());
    assert!(enzimos_inference_service::supervisor::wav_shape(&padded).is_ok());
    let mut truncated = valid[..44].to_vec();
    truncated[4..8].copy_from_slice(&36u32.to_le_bytes());
    let mut misaligned = valid.clone();
    misaligned[40..44].copy_from_slice(&31_999u32.to_le_bytes());
    for (audio, model) in [
        (truncated, "voice"),
        (misaligned, "voice"),
        (wav(1, 44100, 1), "voice"),
        (wav(1, 16000, 2), "voice"),
        (wav(61, 16000, 1), "voice"),
        (wav(1, 16000, 1), "m"),
    ] {
        let refused = send(
            &run.socket,
            post(
                "/v1/audio/transcriptions",
                &json!({"model": model, "wav_base64": encode(&audio)}),
            ),
        )
        .await;
        assert!(refused.starts_with("HTTP/1.1 400"), "{refused}");
    }
}
