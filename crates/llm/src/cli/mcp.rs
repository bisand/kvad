//! `kvad mcp`: the service as a Model Context Protocol server, so Claude
//! Code and the Claude app can hand Kvad a recording and read back what was
//! said, by whom.
//!
//! JSON-RPC, one message a line, on stdin and stdout. Everything else this
//! program says goes to stderr, which is where the client logs it: a stray
//! line on stdout would end the session.
//!
//! One tool, `transcribe`, which is `kvad transcribe FILE` as plain text.
//! The recording goes to the service and nothing is kept there, as with the
//! command.

use super::models;
use crate::Args;
use kvad::client::Remote;
use serde_json::{json, Value};
use std::io::{BufRead, Write};

type Res<T> = Result<T, Box<dyn std::error::Error>>;

/// The Whisper asked for when none is named: Norwegian and English, and
/// fast enough for an hour's meeting.
const WHISPER: &str = "NbAiLab/nb-whisper-small";

/// Answer a client on stdin and stdout until it hangs up.
pub fn serve(remote: &Remote) -> Res<()> {
    let mut stdout = std::io::stdout().lock();
    for line in std::io::stdin().lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        if let Some(reply) = answer(remote, &line) {
            writeln!(stdout, "{reply}")?;
            stdout.flush()?;
        }
    }
    Ok(())
}

/// The reply to one message, or none for a notification.
fn answer(remote: &Remote, line: &str) -> Option<Value> {
    let message: Value = match serde_json::from_str(line) {
        Ok(m) => m,
        Err(e) => return Some(error(Value::Null, -32700, &format!("not JSON: {e}"))),
    };
    // A notification has no id, and wants no answer.
    let id = message.get("id")?.clone();
    let result = match message["method"].as_str().unwrap_or("") {
        "initialize" => json!({
            // Whatever the client speaks: the two messages here are the same in every version.
            "protocolVersion": message["params"]["protocolVersion"].as_str().unwrap_or("2025-06-18"),
            "capabilities": { "tools": {} },
            "serverInfo": { "name": "kvad", "version": env!("CARGO_PKG_VERSION") },
        }),
        "ping" => json!({}),
        "tools/list" => json!({ "tools": [tool()] }),
        "tools/call" => call(remote, &message["params"]),
        other => return Some(error(id, -32601, &format!("kvad has no method `{other}`"))),
    };
    Some(json!({ "jsonrpc": "2.0", "id": id, "result": result }))
}

fn tool() -> Value {
    json!({
        "name": "transcribe",
        "description": "Write down what is said in a recording (a meeting, an interview, a voice memo) with a Whisper \
                        on this machine's Kvad service. Takes WAV, MP3, M4A, FLAC, OGG or a video's sound. Returns \
                        plain text; with speakers, each turn is a paragraph after its speaker, A: …, B: …. An hour \
                        of audio takes minutes. Neither the recording nor the text is kept by Kvad.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "file": { "type": "string", "description": "the recording's absolute path" },
                "speakers": { "type": "boolean", "description": "say who says what, for up to eight people; use it for meetings (default false)" },
                "language": { "type": "string", "description": "the language spoken, as a code such as no, nn or en (default: guessed)" },
                "model": { "type": "string", "description": format!("the Whisper, a Hub repo (default {WHISPER}; NbAiLab/nb-whisper-large is slower and better)") },
            },
            "required": ["file"],
        },
    })
}

fn call(remote: &Remote, params: &Value) -> Value {
    let text = match params["name"].as_str() {
        Some("transcribe") => transcribe(remote, &params["arguments"]),
        other => Err(format!("kvad has no tool `{}`", other.unwrap_or("")).into()),
    };
    match text {
        Ok(text) => json!({ "content": [{ "type": "text", "text": text }] }),
        Err(e) => json!({ "content": [{ "type": "text", "text": e.to_string() }], "isError": true }),
    }
}

fn transcribe(remote: &Remote, arguments: &Value) -> Res<String> {
    let file = arguments["file"].as_str().ok_or("`file`, the recording's path, is missing")?;
    // A client starts this program wherever it likes, so a relative path means nothing here.
    if !std::path::Path::new(file).is_absolute() {
        return Err(format!("`{file}` is not an absolute path").into());
    }
    let mut args = Args::default();
    args.command = "transcribe".into();
    args.model = Some(arguments["model"].as_str().unwrap_or(WHISPER).into());
    args.language = arguments["language"].as_str().map(Into::into);
    args.speakers = arguments["speakers"].as_bool().unwrap_or(false);
    models::transcript(remote, &args, file, kvad::speech::Format::Text)
}

fn error(id: Value, code: i64, message: &str) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": message } })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Nothing listens here, and nothing below should get as far as asking.
    fn nowhere() -> Remote {
        Remote::new("http://127.0.0.1:9", kvad::client::Why::Flag).unwrap()
    }

    #[test]
    fn speaks_the_protocol() {
        let r = nowhere();
        let init = answer(&r, r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26"}}"#).unwrap();
        assert_eq!(init["id"], 1);
        assert_eq!(init["result"]["protocolVersion"], "2025-03-26");
        assert_eq!(init["result"]["serverInfo"]["name"], "kvad");

        assert!(answer(&r, r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#).is_none());

        let tools = answer(&r, r#"{"jsonrpc":"2.0","id":"a","method":"tools/list"}"#).unwrap();
        assert_eq!(tools["id"], "a");
        assert_eq!(tools["result"]["tools"][0]["name"], "transcribe");

        let unknown = answer(&r, r#"{"jsonrpc":"2.0","id":2,"method":"resources/list"}"#).unwrap();
        assert_eq!(unknown["error"]["code"], -32601);
        assert_eq!(answer(&r, "{").unwrap()["error"]["code"], -32700);
    }

    #[test]
    fn a_bad_call_is_a_tool_error_not_a_crash() {
        let r = nowhere();
        for (arguments, says) in [
            (r#"{"name":"transcribe","arguments":{}}"#, "missing"),
            (r#"{"name":"transcribe","arguments":{"file":"møte.m4a"}}"#, "absolute"),
            (r#"{"name":"transcribe","arguments":{"file":"/no/such/recording.m4a"}}"#, "No such file"),
            (r#"{"name":"summarise","arguments":{}}"#, "no tool"),
        ] {
            let reply = answer(&r, &format!(r#"{{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{arguments}}}"#)).unwrap();
            assert_eq!(reply["result"]["isError"], true, "{arguments}");
            let text = reply["result"]["content"][0]["text"].as_str().unwrap();
            assert!(text.contains(says), "{arguments}: {text}");
        }
    }
}
