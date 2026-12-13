// SPDX-License-Identifier: MIT
//! One replaceable, public desktop seed. Never serialize a conversation slot.
use super::*;
use sha2::{Digest, Sha256};
use std::{
    fs,
    os::unix::fs::{DirBuilderExt, MetadataExt},
};

const MODEL: &str = "56dac2e192ff0d9ab8507f4f1aeb4aed0463449bbbefaac79497f041c95f21eb";
// SHA-256 of static_prefix from the stock desktop catalog, with the local
// date replaced by DATE. Catalog changes deliberately require a fresh review.
const STOCK: &str = "27437fbea06bf0f94f8da7bb074480c532f49788bc14c057907cf3596ae8806b";

pub(super) fn stock(seed: &Value) -> bool {
    let Some(text) = seed["messages"][0]["content"].as_str() else {
        return false;
    };
    let Some((before, rest)) = text.split_once("Local date: ") else {
        return false;
    };
    let Some((date, after)) = rest.split_once(". ") else {
        return false;
    };
    let Some((day, ymd)) = date.split_once(", ") else {
        return false;
    };
    if !matches!(
        day,
        "Monday" | "Tuesday" | "Wednesday" | "Thursday" | "Friday" | "Saturday" | "Sunday"
    ) || ymd.len() != 10
        || !ymd.bytes().enumerate().all(|(i, b)| {
            if i == 4 || i == 7 {
                b == b'-'
            } else {
                b.is_ascii_digit()
            }
        })
    {
        return false;
    }
    let mut normalized = seed.clone();
    normalized["messages"][0]["content"] = json!(format!("{before}Local date: DATE. {after}"));
    format!("{:x}", Sha256::digest(normalized.to_string())) == STOCK
}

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
        if config["models"][model]["sha256"] != MODEL {
            return None;
        }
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
            MODEL,
            STOCK,
            args,
            policy::file_identity(server)?,
            policy::file_identity(&runtime.join("libllama.so"))?,
            policy::file_identity(&runtime.join("libllama-server-impl.so"))?
        ]));
        args.extend(["--slot-save-path".into(), dir.to_str()?.into()]);
        Some(Self { dir, key })
    }

    fn digest(&self, name: &str) -> Option<String> {
        let path = self.dir.join(name);
        let info = path.symlink_metadata().ok()?;
        if !info.is_file() || !(1..=64 * 1024 * 1024).contains(&info.len()) {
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
        let digest = self.digest("pending.bin")?;
        fs::rename(temporary, self.dir.join("seed.bin")).ok()?;
        let mut file = tempfile::NamedTempFile::new_in(&self.dir).ok()?;
        std::io::Write::write_all(&mut file, format!("{} {digest}", self.key).as_bytes()).ok()?;
        file.persist(self.dir.join("receipt")).ok()?;
        Some(())
    }
}

impl Engine {
    // Take the capability before the first request. Even cancellation or a
    // failed prefill cannot make a later private slot eligible for saving.
    pub(super) async fn seed(&mut self, socket: &Path, prefix: &Value) -> bool {
        let snapshot = self.snapshot.take().filter(|_| stock(prefix));
        if let Some(cache) = &snapshot
            && cache.restore(socket).await.is_some()
        {
            return true;
        }
        let ok = tokio::time::timeout(
            Duration::from_secs(40),
            crate::calibrate::native_request(socket, "/v1/chat/completions", prefix),
        )
        .await
        .is_ok_and(|r| r.is_ok());
        if ok && let Some(cache) = snapshot {
            let _ = cache.save(socket).await;
        }
        ok
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn seed() -> Value {
        let mut request: Value =
            serde_json::from_str(include_str!("../../tests/fixtures/desktop-seed.json")).unwrap();
        request["model"] = json!("lfm3-vl-2b");
        static_prefix("/v1/chat/completions", request.as_object().unwrap()).unwrap()
    }

    #[test]
    fn only_known_empty_desktop_prompt_can_be_persisted() {
        let mut prompt = seed();
        assert!(stock(&prompt));
        let content = prompt["messages"][0]["content"].as_str().unwrap();
        prompt["messages"][0]["content"] =
            json!(content.replace("Sunday, 2026-12-13", "Monday, 2026-12-14"));
        assert!(stock(&prompt));
        for path in [
            "/messages/1/content",
            "/messages/0/content",
            "/tools/0/function/description",
            "/model",
        ] {
            let mut custom = prompt.clone();
            *custom.pointer_mut(path).unwrap() = json!("private");
            assert!(!stock(&custom));
        }
        let text = prompt["messages"][0]["content"].as_str().unwrap();
        prompt["messages"][0]["content"] =
            json!(text.replace("Monday, 2026-12-14", "Monday, secret"));
        assert!(!stock(&prompt));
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
                ("save", r#"{"n_saved":1652}"#),
                ("restore", r#"{"n_restored":1652}"#),
            ] {
                let (mut client, _) = listener.accept().await.unwrap();
                let mut buf = vec![0; 4096];
                let n = client.read(&mut buf).await.unwrap();
                assert!(buf[..n].starts_with(format!("POST /slots/0?action={action} ").as_bytes()));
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
        cache.save(&socket).await.unwrap();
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
