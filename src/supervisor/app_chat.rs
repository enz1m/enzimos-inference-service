// SPDX-License-Identifier: MIT
use super::writing_tools::open_stream;
use enzimos_ai_ipc::{ErrorName, Failure, MAX_CHAT_STREAM_BYTES};
use http_body_util::BodyExt as _;
use serde_json::{Value, json};
use tokio::io::AsyncWriteExt as _;
use tokio::net::unix::pipe::Sender;

/// Streams only completion choices. Worker IDs, counters and diagnostics stay
/// private. The pipe bounds buffering and applies backpressure to the worker.
pub(crate) async fn stream(
    path: std::path::PathBuf,
    body: Value,
    mut output: Sender,
) -> Result<(), Failure> {
    let bad_reply = || Failure::internal("worker-crashed");
    let (mut body, _connection) = open_stream(path, body).await?;
    let mut line = Vec::new();
    let mut bytes_read = 0;
    let mut bytes_written = 0;
    let mut finished = false;
    while let Some(frame) = body.frame().await {
        let Ok(bytes) = frame.map_err(|_| bad_reply())?.into_data() else {
            continue;
        };
        bytes_read += bytes.len();
        if bytes_read > MAX_CHAT_STREAM_BYTES {
            return Err(Failure::new(
                ErrorName::TooLarge,
                "chat response exceeds byte limit",
            ));
        }
        for piece in bytes.split_inclusive(|&byte| byte == b'\n') {
            line.extend_from_slice(piece);
            if piece.last() != Some(&b'\n') {
                continue;
            }
            if let Some(data) = line.strip_prefix(b"data:") {
                let data = data.trim_ascii();
                if data == b"[DONE]" {
                    return if finished { Ok(()) } else { Err(bad_reply()) };
                }
                let event: Value = serde_json::from_slice(data).map_err(|_| bad_reply())?;
                if event.get("error").is_some() {
                    return Err(bad_reply());
                }
                let choice = &event["choices"][0];
                if let Some(delta) = choice["delta"].as_object() {
                    let reason = choice["finish_reason"].as_str();
                    if reason == Some("length") {
                        return Err(Failure::new(
                            ErrorName::TooLarge,
                            "local model reached its output limit",
                        ));
                    }
                    finished |= matches!(reason, Some("stop" | "tool_calls"));
                    let delta: serde_json::Map<String, Value> = delta
                        .iter()
                        .filter(|(key, _)| {
                            matches!(key.as_str(), "content" | "reasoning_content" | "tool_calls")
                        })
                        .map(|(key, value)| (key.clone(), value.clone()))
                        .collect();
                    let payload = json!({"choices":[{"delta":delta,"finish_reason":reason}]});
                    let payload = format!("{payload}\n");
                    bytes_written += payload.len();
                    if bytes_written > MAX_CHAT_STREAM_BYTES {
                        return Err(Failure::new(
                            ErrorName::TooLarge,
                            "chat response exceeds byte limit",
                        ));
                    }
                    output
                        .write_all(payload.as_bytes())
                        .await
                        .map_err(|_| Failure::new(ErrorName::Cancelled, "chat stream closed"))?;
                }
            }
            line.clear();
        }
    }
    Err(bad_reply())
}
