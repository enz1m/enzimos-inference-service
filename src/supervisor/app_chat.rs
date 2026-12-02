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

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::AsyncReadExt as _;
    use tokio::net::UnixListener;

    async fn relay(response: &'static str) -> (Result<(), Failure>, String) {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("engine");
        let listener = UnixListener::bind(&path).unwrap();
        let engine = tokio::spawn(async move {
            let (mut client, _) = listener.accept().await.unwrap();
            let mut input = [0; 1024];
            let _ = client.read(&mut input).await.unwrap();
            let header = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\n\r\n",
                response.len()
            );
            client.write_all(header.as_bytes()).await.unwrap();
            for chunk in response.as_bytes().chunks(11) {
                if client.write_all(chunk).await.is_err() {
                    break;
                }
            }
        });
        let (sender, mut reader) = tokio::net::unix::pipe::pipe().unwrap();
        let result = stream(path, json!({}), sender).await;
        let mut output = String::new();
        reader.read_to_string(&mut output).await.unwrap();
        engine.await.unwrap();
        (result, output)
    }

    #[tokio::test]
    async fn relays_tool_deltas_and_requires_a_complete_reply() {
        let (result, output) = relay(concat!(
            "data: {\"id\":\"private-worker-id\",\"choices\":[{\"delta\":{\"content\":\"Reading.\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"function\":{\"name\":\"read_tab\",\"arguments\":\"{}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
            "data: [DONE]\n\n",
        )).await;
        result.unwrap();
        assert!(!output.contains("private-worker-id"));
        let events: Vec<Value> = output
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(events[0]["choices"][0]["delta"]["content"], "Reading.");
        assert_eq!(
            events[1]["choices"][0]["delta"]["tool_calls"][0]["function"]["name"],
            "read_tab"
        );

        let (truncated, _) =
            relay("data: {\"choices\":[{\"delta\":{\"content\":\"Only a fragment\"}}]}\n").await;
        assert!(truncated.is_err());
    }
}
