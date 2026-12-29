// SPDX-License-Identifier: MIT
//! One replaceable, public desktop seed. Never serialize a conversation slot.
use super::*;
use std::{
    fs,
    os::unix::fs::{DirBuilderExt, MetadataExt},
};

const MAX_BYTES: u64 = 64 * 1024 * 1024;

pub(super) struct Snapshot {
    dir: PathBuf,
    key: String,
}

impl Snapshot {
    pub(super) fn configure(
        config: &Value,
        model: &str,
        args: &mut Vec<String>,
        uid: u32,
    ) -> Option<Self> {
        // The seed of a model with a larger cache would not fit MAX_BYTES.
        if policy::max_concurrent(config) != 1
            || policy::model_limits(config, model)?.kv_bytes_per_token > 32 * 1024
        {
            return None;
        }
        let weights = config["models"][model]["sha256"]
            .as_str()
            .filter(|digest| policy::hex64(digest))?;
        let file = Path::new(config["models"][model]["path"].as_str()?);
        let server = Path::new(args.first()?);
        let runtime = server.parent()?;
        if !matches!(
            runtime.to_str()?,
            "/usr/lib/enzimos-inference/cpu" | "/usr/lib/enzimos-inference/vulkan"
        ) {
            return None;
        }
        let dir = PathBuf::from(std::env::var_os("STATE_DIRECTORY")?).join("assistant-prefix");
        if !dir.is_absolute() {
            return None;
        }
        let _ = fs::DirBuilder::new().mode(0o700).create(&dir);
        let info = dir.symlink_metadata().ok()?;
        if !info.is_dir() || info.uid() != uid || info.mode() & 0o077 != 0 {
            return None;
        }
        let key = policy::fingerprint(&json!([
            weights,
            policy::file_identity(file)?,
            args,
            policy::file_identity(server)?,
            policy::file_identity(&runtime.join("libllama.so"))?,
            policy::file_identity(&runtime.join("libllama-server-impl.so"))?
        ]));
        args.extend(["--slot-save-path".into(), dir.to_str()?.into()]);
        Some(Self { dir, key })
    }

    /// The prefix holds the system text and tools of a request and an empty user
    /// message, so a wrong mark could never save a conversation.
    fn for_prefix(&self, prefix: &Value) -> Self {
        Self {
            dir: self.dir.clone(),
            key: policy::fingerprint(&json!([self.key, prefix])),
        }
    }

    fn digest(&self, name: &str) -> Option<String> {
        let path = self.dir.join(name);
        let info = path.symlink_metadata().ok()?;
        if !info.is_file() || !(1..=MAX_BYTES).contains(&info.len()) {
            return None;
        }
        policy::file_sha256(&path).ok()
    }

    async fn operation(&self, socket: &Path, action: &str, name: &str) -> Option<Value> {
        tokio::time::timeout(
            Duration::from_secs(2),
            crate::calibrate::native_request(
                socket,
                &format!("/slots/0?action={action}"),
                &json!({"filename":name}),
            ),
        )
        .await
        .ok()?
        .ok()
    }

    pub(super) async fn restore(&self, socket: &Path) -> Option<()> {
        let receipt = self.dir.join("receipt");
        let meta = receipt.symlink_metadata().ok()?;
        if !meta.is_file() || meta.len() != 129 {
            return None;
        }
        let text = fs::read_to_string(receipt).ok()?;
        let (key, digest) = text.split_once(' ')?;
        if self.key != key || self.digest("seed.bin")? != digest {
            return None;
        }
        let result = self.operation(socket, "restore", "seed.bin").await?;
        (result["n_restored"].as_u64()? > 0).then_some(())
    }

    async fn save(&self, socket: &Path) -> Option<()> {
        let temporary = self.dir.join("pending.bin");
        let _ = fs::remove_file(&temporary);
        let result = self.operation(socket, "save", "pending.bin").await?;
        if result["n_saved"].as_u64()? == 0 {
            return None;
        }
        let Some(digest) = self.digest("pending.bin") else {
            let _ = fs::remove_file(&temporary);
            return None;
        };
        fs::rename(temporary, self.dir.join("seed.bin")).ok()?;
        let mut file = tempfile::NamedTempFile::new_in(&self.dir).ok()?;
        std::io::Write::write_all(&mut file, format!("{} {digest}", self.key).as_bytes()).ok()?;
        file.persist(self.dir.join("receipt")).ok()?;
        Some(())
    }
}

impl Engine {
    /// Prepares the shared prompt of a fresh worker before its first chat.
    /// Any other chat gives up the snapshot handle.
    pub(super) async fn seed_first_chat(&mut self, socket: &Path, prefix: Option<&Value>) -> bool {
        match prefix {
            Some(prefix) if self.snapshot.is_some() => self.seed(socket, prefix, true).await,
            _ => {
                self.snapshot = None;
                false
            }
        }
    }

    /// Cancelled work keeps the snapshot handle, so the next chat can finish it.
    pub(super) async fn seed(&mut self, socket: &Path, prefix: &Value, public: bool) -> bool {
        let snapshot = self
            .snapshot
            .as_ref()
            .filter(|_| public)
            .map(|snapshot| snapshot.for_prefix(prefix));
        let ready = seed_slot(socket, prefix, snapshot).await;
        self.snapshot = None;
        ready
    }
}

// Only a worker without a private turn can supply a snapshot handle.
async fn seed_slot(socket: &Path, prefix: &Value, snapshot: Option<Snapshot>) -> bool {
    if let Some(cache) = &snapshot
        && cache.restore(socket).await.is_some()
    {
        return true;
    }
    let ok = crate::calibrate::native_request(socket, "/v1/chat/completions", prefix)
        .await
        .is_ok();
    if ok && let Some(cache) = snapshot {
        let _ = cache.save(socket).await;
    }
    ok
}

#[cfg(test)]
mod tests {
    use super::*;
    fn seed() -> Value {
        let request = json!({"model": "lfm3-vl-2b", "messages": [
            {"role": "system", "content": "Local date: Tuesday, 2026-12-29."},
            {"role": "user", "content": "private"},
        ], "tools": []});
        static_prefix("/v1/chat/completions", request.as_object().unwrap()).unwrap()
    }

    #[tokio::test]
    async fn save_restore_and_reject_invalid_snapshots() {
        let tmp = tempfile::tempdir().unwrap();
        let cache = Snapshot {
            dir: tmp.path().into(),
            key: "a".repeat(64),
        };
        let socket = tmp.path().join("test.sock");
        let listener = UnixListener::bind(&socket).unwrap();
        let path = tmp.path().to_owned();
        let server = tokio::spawn(async move {
            for (action, reply) in [
                ("prefill", "{}"),
                ("save", r#"{"n_saved":1652}"#),
                ("restore", r#"{"n_restored":1652}"#),
            ] {
                let (mut client, _) = listener.accept().await.unwrap();
                let request = if action == "prefill" {
                    http::post("/v1/chat/completions", "localhost", &[], &seed())
                } else {
                    http::post(
                        &format!("/slots/0?action={action}"),
                        "localhost",
                        &[],
                        &json!({"filename": if action == "save" { "pending.bin" } else { "seed.bin" }}),
                    )
                };
                let mut buf = vec![0; request.len()];
                client.read_exact(&mut buf).await.unwrap();
                assert_eq!(buf, request);
                if action == "save" {
                    fs::write(path.join("pending.bin"), b"fixture").unwrap();
                }
                client
                    .write_all(
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{reply}",
                            reply.len()
                        )
                        .as_bytes(),
                    )
                    .await
                    .unwrap();
            }
            listener
        });
        let mut engine = Engine {
            snapshot: Some(Snapshot {
                dir: cache.dir.clone(),
                key: cache.key.clone(),
            }),
            ..Engine::default()
        };
        assert!(!seed().to_string().contains("private"));
        assert!(engine.seed_first_chat(&socket, Some(&seed())).await);
        assert!(engine.snapshot.is_none());
        let mut tomorrow = seed();
        tomorrow["messages"][0]["content"] = json!(
            tomorrow["messages"][0]["content"]
                .as_str()
                .unwrap()
                .replace("Tuesday, 2026-12-29", "Wednesday, 2026-12-30")
        );
        let next = cache.for_prefix(&tomorrow);
        let cache = cache.for_prefix(&seed());
        assert_ne!(next.key, cache.key);
        cache.restore(&socket).await.unwrap();
        let listener = server.await.unwrap();
        let other = Snapshot {
            dir: cache.dir.clone(),
            key: "b".repeat(64),
        };
        assert!(other.restore(&socket).await.is_none());
        fs::write(tmp.path().join("seed.bin"), b"changed").unwrap();
        assert!(cache.restore(&socket).await.is_none());
        assert!(
            tokio::time::timeout(Duration::from_millis(10), listener.accept())
                .await
                .is_err()
        );
    }
}
