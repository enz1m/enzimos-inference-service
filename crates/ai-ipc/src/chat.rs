// SPDX-License-Identifier: MIT
//! Input contract for isolated app chat.

use crate::{ErrorName, Failure};
use serde::Deserialize;
use serde_json::{Value, json};

/// Maximum bytes in the request, including the tool schemas.
pub const MAX_CHAT_BYTES: usize = 96 * 1024;
/// Maximum bytes in a streamed reply.
pub const MAX_CHAT_STREAM_BYTES: usize = 1024 * 1024;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Chat {
    messages: Vec<ChatMessage>,
    #[serde(default)]
    tools: Vec<Tool>,
    #[serde(default = "output_limit")]
    max_tokens: u32,
    #[serde(default)]
    reasoning_effort: Option<String>,
}

#[derive(Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
struct ChatMessage {
    role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    tool_calls: Vec<Call>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_call_id: Option<String>,
}

#[derive(Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
struct Call {
    id: String,
    #[serde(rename = "type")]
    kind: String,
    function: FunctionCall,
}

#[derive(Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
struct FunctionCall {
    name: String,
    arguments: String,
}

#[derive(Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
struct Tool {
    #[serde(rename = "type")]
    kind: String,
    function: Function,
}

#[derive(Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
struct Function {
    name: String,
    #[serde(default)]
    description: String,
    parameters: Value,
}

fn output_limit() -> u32 {
    512
}

fn name_ok(name: &str) -> bool {
    (1..=64).contains(&name.len())
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
}

fn local_schema(value: &Value) -> bool {
    match value {
        Value::Array(values) => values.iter().all(local_schema),
        Value::Object(fields) => fields.iter().all(|(key, value)| match key.as_str() {
            "$ref" | "$dynamicRef" | "$recursiveRef" => value
                .as_str()
                .is_some_and(|reference| reference.starts_with('#')),
            "$id" => false,
            _ => local_schema(value),
        }),
        _ => true,
    }
}

fn message_ok(m: &ChatMessage) -> bool {
    match m.role.as_str() {
        "system" | "user" => {
            m.content.is_some() && m.tool_calls.is_empty() && m.tool_call_id.is_none()
        }
        "assistant" => {
            m.tool_call_id.is_none()
                && (m.content.is_some() || !m.tool_calls.is_empty())
                && m.tool_calls.len() <= 16
                && m.tool_calls
                    .iter()
                    .all(|c| c.kind == "function" && name_ok(&c.id) && name_ok(&c.function.name))
        }
        "tool" => {
            m.content.is_some()
                && m.tool_calls.is_empty()
                && m.tool_call_id.as_deref().is_some_and(name_ok)
        }
        _ => false,
    }
}

/// Validates an app chat request and builds the local worker payload.
///
/// # Errors
/// Returns a typed failure for size, shape or output limit violations.
pub fn chat_body(raw: &str) -> Result<Value, Failure> {
    if raw.len() > MAX_CHAT_BYTES {
        return Err(Failure::new(
            ErrorName::TooLarge,
            "chat request exceeds byte limit",
        ));
    }
    let invalid = || Failure::new(ErrorName::InvalidInput, "invalid chat messages or tools");
    let chat: Chat = serde_json::from_str(raw).map_err(|_| invalid())?;
    let effort = match chat.reasoning_effort.as_deref() {
        None => None,
        Some(level @ ("instant" | "low" | "medium" | "high")) => Some(level),
        Some(_) => return Err(invalid()),
    };
    let max_allowed = if matches!(effort, Some("low" | "medium" | "high")) {
        4096
    } else {
        output_limit()
    };
    if !(1..=64).contains(&chat.messages.len())
        || chat.tools.len() > 32
        || !(1..=max_allowed).contains(&chat.max_tokens)
        || !chat.messages.iter().all(message_ok)
        || !chat.tools.iter().all(|t| {
            t.kind == "function"
                && name_ok(&t.function.name)
                && t.function.parameters.is_object()
                && local_schema(&t.function.parameters)
        })
    {
        return Err(invalid());
    }
    let mut body = json!({
        "messages": chat.messages,
        "max_tokens": chat.max_tokens,
        "stream": true,
    });
    if !chat.tools.is_empty() {
        body["tools"] = json!(chat.tools);
    }
    if let Some(level) = effort {
        body["reasoning_effort"] = json!(level);
    }
    Ok(body)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_accepts_text_and_function_history_but_refuses_runtime_controls() {
        let baseline = json!({
            "messages": [
                {"role":"user","content":"What is in this tab?"},
                {"role":"assistant","content":null,"tool_calls":[
                    {"id":"call_1","type":"function","function":{"name":"read_tab","arguments":"{}"}}
                ]},
                {"role":"tool","content":"The tab is empty.","tool_call_id":"call_1"}
            ],
            "tools": [{"type":"function","function":{"name":"read_tab","parameters":{"type":"object"}}}]
        });
        let normalized = chat_body(&baseline.to_string()).unwrap();
        assert_eq!(normalized["stream"], true);
        assert_eq!(normalized["tools"][0]["function"]["name"], "read_tab");
        assert_eq!(normalized["messages"][2]["tool_call_id"], "call_1");

        for key in ["model", "slot_id", "cache_prompt", "stream", "logprobs"] {
            let mut request = baseline.clone();
            request[key] = json!(true);
            assert!(chat_body(&request.to_string()).is_err());
        }
        let mut remote_schema = baseline.clone();
        remote_schema["tools"][0]["function"]["parameters"] =
            json!({"properties":{"tab":{"$ref":"file:///etc/hostname"}}});
        assert!(chat_body(&remote_schema.to_string()).is_err());
        remote_schema["tools"][0]["function"]["parameters"] = json!({
            "properties":{"tab":{"$ref":"#/$defs/tab"}},
            "$defs":{"tab":{"type":"string"}}
        });
        assert!(chat_body(&remote_schema.to_string()).is_ok());
        let mut request = baseline;
        request["messages"][0]["content"] =
            json!([{"type":"image_url","image_url":{"url":"file:///etc/hostname"}}]);
        assert!(chat_body(&request.to_string()).is_err());
        assert_eq!(
            chat_body(&"x".repeat(MAX_CHAT_BYTES + 1))
                .unwrap_err()
                .error,
            ErrorName::TooLarge
        );
    }
}
