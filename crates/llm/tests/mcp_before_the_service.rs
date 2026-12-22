//! `kvad mcp` started before the service, as at login: it stays up, and says
//! what is wrong when asked. It used to exit, and its client did not retry.

use std::io::Write;
use std::net::TcpListener;
use std::process::{Command, Output, Stdio};

/// `kvad` with a home of its own, whose service address nothing answers on.
fn kvad(name: &str, command: &str, input: &str) -> Output {
    let home = std::env::temp_dir().join(format!("kvad-{name}-{}", std::process::id()));
    std::fs::create_dir_all(home.join("kvad")).unwrap();
    let free = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap();
    std::fs::write(home.join("kvad/kvad.toml"), format!("[server]\nbind = \"{free}\"\n")).unwrap();
    std::fs::write(home.join("a.wav"), b"").unwrap();

    let mut child = Command::new(env!("CARGO_BIN_EXE_kvad"))
        .arg(command)
        .env("HOME", &home)
        .env("XDG_CONFIG_HOME", &home)
        .env_remove("KVAD_URL")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    // A command that exits without reading closes the pipe; the output says so better.
    let _ = child.stdin.take().unwrap().write_all(input.replace("HOME", home.to_str().unwrap()).as_bytes());
    let output = child.wait_with_output().unwrap();
    std::fs::remove_dir_all(&home).unwrap();
    output
}

#[test]
fn mcp_starts_with_no_service_and_the_call_says_so() {
    let output = kvad(
        "mcp-early",
        "mcp",
        "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{}}\n\
         {\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"transcribe\",\"arguments\":{\"file\":\"HOME/a.wav\"}}}\n",
    );
    let said = String::from_utf8_lossy(&output.stdout);
    let replies: Vec<serde_json::Value> = said.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    assert_eq!(replies[0]["result"]["serverInfo"]["name"], "kvad");
    assert_eq!(replies[1]["result"]["isError"], true);
    let text = replies[1]["result"]["content"][0]["text"].as_str().unwrap();
    assert!(text.contains("nothing is answering"), "{text}");
}

/// The others still say at once that there is no server.
#[test]
fn a_one_off_command_still_refuses() {
    let output = kvad("ps-early", "ps", "");
    assert_eq!(output.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&output.stderr).contains("none to ask"));
}
