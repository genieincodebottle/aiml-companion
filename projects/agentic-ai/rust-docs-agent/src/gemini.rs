//! The Gemini REST client, kept small and explicit.
//!
//! JSON shapes this module relies on (checked against the public Gemini API docs at
//! https://ai.google.dev/gemini-api/docs, which redirects to aistudio.google.com/docs,
//! and the API reference pages for generateContent and embeddings):
//!
//! generateContent  POST https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent
//!   header  x-goog-api-key: <key>        (the key is never put in the URL)
//!   request {
//!     "systemInstruction": {"parts": [{"text": "..."}]},
//!     "contents": [{"role": "user" | "model", "parts": [...]}],
//!     "tools": [{"functionDeclarations": [{"name", "description",
//!                 "parameters": {"type": "OBJECT", "properties": {...}, "required": [...]}}]}],
//!     "toolConfig": {"functionCallingConfig": {"mode": "AUTO"}},
//!     "generationConfig": {"maxOutputTokens": 2048}
//!   }
//!   response {
//!     "candidates": [{"content": {"role": "model", "parts": [
//!         {"text": "..."} | {"functionCall": {"name": "...", "args": {...}, "id": "..."?}}
//!     ]}, "finishReason": "STOP"}],
//!     "usageMetadata": {"promptTokenCount", "candidatesTokenCount", "totalTokenCount"},
//!     "promptFeedback": {"blockReason": "..."}      (only when the prompt was blocked)
//!   }
//!   A tool result goes back as a "user" turn with parts
//!     {"functionResponse": {"name": "...", "id": "..."?, "response": {"output": "..."}}}
//!   The model's own turn is stored and sent back exactly as received, so any
//!   `thoughtSignature` field that Gemini 3 models attach to parts is preserved.
//!
//! embedding  POST .../v1beta/models/gemini-embedding-001:batchEmbedContents
//!   request  {"requests": [{"model": "models/gemini-embedding-001",
//!             "content": {"parts": [{"text": "..."}]},
//!             "taskType": "RETRIEVAL_DOCUMENT" | "RETRIEVAL_QUERY",
//!             "outputDimensionality": 768}]}
//!   response {"embeddings": [{"values": [0.1, ...]}]}
//!   Only the full 3072 dimensions come back normalized, so shorter vectors are
//!   normalized here.
//!
//! These shapes were written from the documentation and are tested against hand-written
//! JSON fixtures in tests/fixtures. No live Gemini call has been made while building
//! this project.

use std::time::Duration;

use serde_json::{Value, json};
use thiserror::Error;

use crate::embed::normalize;

pub const DEFAULT_MODEL: &str = "gemini-3.6-flash";
pub const EMBED_MODEL: &str = "gemini-embedding-001";
pub const EMBED_DIMS: usize = 768;
const BASE_URL: &str = "https://generativelanguage.googleapis.com/v1beta";

/// Tries per request: the first attempt plus three retries.
pub const MAX_ATTEMPTS: u32 = 4;

#[derive(Debug, Error)]
pub enum GeminiError {
    #[error(
        "GEMINI_API_KEY is not set. Put it in your environment or a .env file (see .env.example), or run with --offline"
    )]
    MissingKey,
    #[error("Gemini returned HTTP {status}: {body}")]
    Http { status: u16, body: String },
    #[error("could not reach Gemini: {0}")]
    Transport(String),
    #[error("Gemini blocked the request: {0}")]
    Blocked(String),
    #[error("unexpected Gemini response: {0}")]
    BadResponse(String),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EmbedTask {
    Document,
    Query,
}

impl EmbedTask {
    fn as_str(self) -> &'static str {
        match self {
            EmbedTask::Document => "RETRIEVAL_DOCUMENT",
            EmbedTask::Query => "RETRIEVAL_QUERY",
        }
    }
}

/// The two things the agent needs from a model provider. The real client talks HTTP;
/// tests use a fake that returns hand-written JSON.
pub trait LlmClient {
    /// Send a generateContent request body, get the raw response JSON back.
    fn generate(&self, request: &Value) -> Result<Value, GeminiError>;
    /// Embed texts (normalized vectors, `EMBED_DIMS` long).
    fn embed(&self, texts: &[String], task: EmbedTask) -> Result<Vec<Vec<f32>>, GeminiError>;
}

#[derive(Debug, Clone, PartialEq)]
pub struct FunctionCall {
    pub id: Option<String>,
    pub name: String,
    pub args: Value,
}

/// One model turn, parsed.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelTurn {
    /// The model's content object, to be sent back unchanged in the next request.
    pub content: Value,
    pub calls: Vec<FunctionCall>,
    pub text: String,
    pub total_tokens: u32,
}

pub fn build_generate_request(system: &str, contents: &[Value], tools: &Value) -> Value {
    json!({
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": contents,
        "tools": tools,
        "toolConfig": {"functionCallingConfig": {"mode": "AUTO"}},
        "generationConfig": {"maxOutputTokens": 2048},
    })
}

/// A user turn part that hands a tool result back to the model.
pub fn function_response_part(call: &FunctionCall, output: &str) -> Value {
    let mut response = json!({
        "name": call.name,
        "response": {"output": output},
    });
    if let Some(id) = &call.id {
        response["id"] = json!(id);
    }
    json!({"functionResponse": response})
}

pub fn parse_generate_response(response: &Value) -> Result<ModelTurn, GeminiError> {
    if let Some(reason) = response["promptFeedback"]["blockReason"].as_str() {
        return Err(GeminiError::Blocked(reason.to_string()));
    }
    let candidate = response["candidates"]
        .get(0)
        .ok_or_else(|| GeminiError::BadResponse("no candidates in the response".into()))?;
    let parts = candidate["content"]["parts"]
        .as_array()
        .filter(|p| !p.is_empty())
        .ok_or_else(|| {
            let reason = candidate["finishReason"].as_str().unwrap_or("unknown");
            GeminiError::BadResponse(format!(
                "the model returned no content (finishReason {reason})"
            ))
        })?;

    let mut calls = Vec::new();
    let mut text = String::new();
    for part in parts {
        if let Some(fc) = part.get("functionCall") {
            let name = fc["name"]
                .as_str()
                .ok_or_else(|| GeminiError::BadResponse("functionCall without a name".into()))?;
            calls.push(FunctionCall {
                id: fc["id"].as_str().map(str::to_string),
                name: name.to_string(),
                args: fc.get("args").cloned().unwrap_or_else(|| json!({})),
            });
        } else if let Some(t) = part["text"].as_str()
            && part["thought"] != json!(true)
        {
            text.push_str(t);
        }
    }

    let mut content = candidate["content"].clone();
    content["role"] = json!("model");
    Ok(ModelTurn {
        content,
        calls,
        text,
        total_tokens: response["usageMetadata"]["totalTokenCount"]
            .as_u64()
            .unwrap_or(0) as u32,
    })
}

pub fn build_embed_request(texts: &[String], task: EmbedTask) -> Value {
    let requests: Vec<Value> = texts
        .iter()
        .map(|t| {
            json!({
                "model": format!("models/{EMBED_MODEL}"),
                "content": {"parts": [{"text": t}]},
                "taskType": task.as_str(),
                "outputDimensionality": EMBED_DIMS,
            })
        })
        .collect();
    json!({"requests": requests})
}

pub fn parse_embed_response(response: &Value) -> Result<Vec<Vec<f32>>, GeminiError> {
    let list = response["embeddings"]
        .as_array()
        .ok_or_else(|| GeminiError::BadResponse("no embeddings in the response".into()))?;
    list.iter()
        .map(|e| {
            let values = e["values"]
                .as_array()
                .ok_or_else(|| GeminiError::BadResponse("embedding without values".into()))?;
            let mut v: Vec<f32> = values
                .iter()
                .filter_map(|x| x.as_f64().map(|f| f as f32))
                .collect();
            normalize(&mut v);
            Ok(v)
        })
        .collect()
}

/// 429 (rate limit) and 5xx (server trouble) are worth retrying. Other errors are not.
pub fn is_retryable(status: u16) -> bool {
    status == 429 || (500..=599).contains(&status)
}

/// Wait before retry number `attempt` (0 is the first retry): 0.5s, 1s, 2s, ...
pub fn backoff_delay(attempt: u32) -> Duration {
    Duration::from_millis(500 * 2u64.pow(attempt.min(6)))
}

/// Call `send` until it succeeds, fails with a non-retryable status, or runs out of
/// attempts. `send` returns the HTTP status and body, or a transport error message.
/// `sleep` is a parameter so tests do not actually wait.
pub fn retry_loop(
    mut send: impl FnMut() -> Result<(u16, String), String>,
    sleep: impl Fn(Duration),
) -> Result<String, GeminiError> {
    let mut last = GeminiError::Transport("no attempt was made".into());
    for attempt in 0..MAX_ATTEMPTS {
        match send() {
            Ok((status, body)) if (200..300).contains(&status) => return Ok(body),
            Ok((status, body)) => {
                let body: String = body.chars().take(300).collect();
                last = GeminiError::Http { status, body };
                if !is_retryable(status) {
                    return Err(last);
                }
            }
            Err(message) => last = GeminiError::Transport(message),
        }
        if attempt + 1 < MAX_ATTEMPTS {
            sleep(backoff_delay(attempt));
        }
    }
    Err(last)
}

/// The real client.
pub struct GeminiHttp {
    agent: ureq::Agent,
    key: String,
    pub model: String,
}

impl GeminiHttp {
    pub fn new(key: &str, model: &str) -> Self {
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(60)))
            // Return 4xx and 5xx as normal responses so the retry loop can read them.
            .http_status_as_error(false)
            .build()
            .into();
        Self {
            agent,
            key: key.to_string(),
            model: model.to_string(),
        }
    }

    fn post(&self, path: &str, body: &Value) -> Result<Value, GeminiError> {
        let url = format!("{BASE_URL}/{path}");
        let payload = body.to_string();
        let text = retry_loop(
            || {
                let mut response = self
                    .agent
                    .post(&url)
                    .header("x-goog-api-key", &self.key)
                    .header("content-type", "application/json")
                    .send(payload.as_str())
                    .map_err(|e| e.to_string())?;
                let status = response.status().as_u16();
                let body = response
                    .body_mut()
                    .read_to_string()
                    .map_err(|e| e.to_string())?;
                Ok((status, body))
            },
            std::thread::sleep,
        )?;
        serde_json::from_str(&text).map_err(|e| GeminiError::BadResponse(e.to_string()))
    }
}

impl LlmClient for GeminiHttp {
    fn generate(&self, request: &Value) -> Result<Value, GeminiError> {
        self.post(&format!("models/{}:generateContent", self.model), request)
    }

    fn embed(&self, texts: &[String], task: EmbedTask) -> Result<Vec<Vec<f32>>, GeminiError> {
        let body = build_embed_request(texts, task);
        let response = self.post(&format!("models/{EMBED_MODEL}:batchEmbedContents"), &body)?;
        parse_embed_response(&response)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};

    fn fixture(name: &str) -> Value {
        let path = format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
    }

    #[test]
    fn request_has_the_documented_shape() {
        let contents = vec![json!({"role": "user", "parts": [{"text": "hi"}]})];
        let tools = json!([{"functionDeclarations": [{"name": "search_docs"}]}]);
        let req = build_generate_request("be brief", &contents, &tools);
        assert_eq!(req["systemInstruction"]["parts"][0]["text"], "be brief");
        assert_eq!(req["contents"][0]["role"], "user");
        assert_eq!(
            req["tools"][0]["functionDeclarations"][0]["name"],
            "search_docs"
        );
        assert_eq!(req["toolConfig"]["functionCallingConfig"]["mode"], "AUTO");
    }

    #[test]
    fn parses_a_function_call_response_and_keeps_the_signature() {
        let turn = parse_generate_response(&fixture("generate_function_call.json")).unwrap();
        assert_eq!(turn.calls.len(), 1);
        assert_eq!(turn.calls[0].name, "search_docs");
        assert_eq!(turn.calls[0].args["query"], "borrow of moved value");
        assert_eq!(turn.calls[0].id.as_deref(), Some("call-1"));
        assert_eq!(turn.total_tokens, 412);
        assert_eq!(turn.content["role"], "model");
        assert_eq!(turn.content["parts"][0]["thoughtSignature"], "sig-abc");
    }

    #[test]
    fn parses_a_text_response() {
        let turn = parse_generate_response(&fixture("generate_text.json")).unwrap();
        assert!(turn.calls.is_empty());
        assert_eq!(
            turn.text,
            "Borrow the value instead of moving it. [ownership-moves#moves]"
        );
    }

    #[test]
    fn a_blocked_prompt_and_an_empty_candidate_are_errors() {
        let blocked = parse_generate_response(&fixture("generate_blocked.json"));
        assert!(matches!(blocked, Err(GeminiError::Blocked(r)) if r == "SAFETY"));
        let empty =
            parse_generate_response(&json!({"candidates": [{"finishReason": "MAX_TOKENS"}]}));
        assert!(matches!(empty, Err(GeminiError::BadResponse(m)) if m.contains("MAX_TOKENS")));
    }

    #[test]
    fn function_response_part_echoes_name_and_id() {
        let call = FunctionCall {
            id: Some("call-1".into()),
            name: "read_section".into(),
            args: json!({}),
        };
        let part = function_response_part(&call, "text");
        assert_eq!(part["functionResponse"]["name"], "read_section");
        assert_eq!(part["functionResponse"]["id"], "call-1");
        assert_eq!(part["functionResponse"]["response"]["output"], "text");
    }

    #[test]
    fn embed_request_and_response_round_trip() {
        let req = build_embed_request(&["a".to_string(), "b".to_string()], EmbedTask::Query);
        assert_eq!(req["requests"].as_array().unwrap().len(), 2);
        assert_eq!(req["requests"][0]["taskType"], "RETRIEVAL_QUERY");
        assert_eq!(req["requests"][0]["model"], "models/gemini-embedding-001");
        assert_eq!(req["requests"][0]["outputDimensionality"], 768);
        let vectors = parse_embed_response(&fixture("embed_batch.json")).unwrap();
        assert_eq!(vectors.len(), 2);
        let norm: f32 = vectors[0].iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5, "vectors are normalized");
    }

    #[test]
    fn only_429_and_5xx_are_retried() {
        assert!(is_retryable(429) && is_retryable(500) && is_retryable(503));
        assert!(!is_retryable(400) && !is_retryable(401) && !is_retryable(404));
        assert_eq!(backoff_delay(0), Duration::from_millis(500));
        assert_eq!(backoff_delay(2), Duration::from_millis(2000));
    }

    #[test]
    fn retry_loop_recovers_after_429_and_503() {
        let script = RefCell::new(vec![
            (429, "slow down"),
            (503, "busy"),
            (200, "{\"ok\":true}"),
        ]);
        let sleeps = Cell::new(0);
        let body = retry_loop(
            || {
                let (status, body) = script.borrow_mut().remove(0);
                Ok((status, body.to_string()))
            },
            |_| sleeps.set(sleeps.get() + 1),
        )
        .unwrap();
        assert_eq!(body, "{\"ok\":true}");
        assert_eq!(sleeps.get(), 2);
    }

    #[test]
    fn retry_loop_gives_up_and_does_not_retry_a_400() {
        let calls = Cell::new(0);
        let err = retry_loop(
            || {
                calls.set(calls.get() + 1);
                Ok((429, "limit".to_string()))
            },
            |_| {},
        )
        .unwrap_err();
        assert!(matches!(err, GeminiError::Http { status: 429, .. }));
        assert_eq!(calls.get(), MAX_ATTEMPTS);

        let calls = Cell::new(0);
        let err = retry_loop(
            || {
                calls.set(calls.get() + 1);
                Ok((400, "bad request".to_string()))
            },
            |_| {},
        )
        .unwrap_err();
        assert!(matches!(err, GeminiError::Http { status: 400, .. }));
        assert_eq!(calls.get(), 1);
    }
}
