//! Making an image or a video against a scripted server: an image's steps
//! and preview as they come, a video's changes to its end, then each file
//! fetched by its id.

use kvad_phone_core::api::Server;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::sync::atomic::AtomicBool;

/// A server that answers each connection from `answers`, in order, with a
/// status line, a content type and a body, and hands back what was asked.
fn fake(answers: Vec<(&'static str, &'static str, Vec<u8>)>) -> (String, std::thread::JoinHandle<Vec<String>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    let served = std::thread::spawn(move || {
        let mut asked = Vec::new();
        for (status, kind, body) in answers {
            let (mut stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let (mut first, mut length) = (String::new(), 0);
            reader.read_line(&mut first).unwrap();
            loop {
                let mut h = String::new();
                reader.read_line(&mut h).unwrap();
                if let Some(v) = h.to_ascii_lowercase().strip_prefix("content-length:") {
                    length = v.trim().parse().unwrap();
                }
                if h.trim().is_empty() {
                    break;
                }
            }
            let mut sent = vec![0; length];
            reader.read_exact(&mut sent).unwrap();
            asked.push(format!("{} {}", first.trim(), String::from_utf8_lossy(&sent)));
            let head = format!("HTTP/1.1 {status}\r\ncontent-type: {kind}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n", body.len());
            stream.write_all(head.as_bytes()).unwrap();
            stream.write_all(&body).unwrap();
        }
        asked
    });
    (addr, served)
}

#[test]
fn an_image_is_its_steps_then_its_file() {
    let stream = concat!(
        "event: image_generation.step\ndata: {\"type\":\"image_generation.step\",\"index\":0,\"step\":1,\"total\":2}\n\n",
        "event: image_generation.partial_image\ndata: {\"type\":\"image_generation.partial_image\",\"b64_json\":\"cHJldmlldw==\"}\n\n",
        "event: image_generation.step\ndata: {\"type\":\"image_generation.step\",\"index\":0,\"step\":2,\"total\":2}\n\n",
        "event: image_generation.completed\ndata: {\"type\":\"image_generation.completed\",\"url\":\"/api/images/7\",\"kvad\":{\"id\":7}}\n\n",
    );
    let png = b"\x89PNG not really".to_vec();
    let (addr, served) = fake(vec![("200 OK", "text/event-stream", stream.into()), ("200 OK", "image/png", png.clone())]);
    let server = Server::new(&addr, None).unwrap();

    let (mut steps, mut previews) = (Vec::new(), Vec::new());
    let id = server.paint("a/model", "a lighthouse", "832x1216", &AtomicBool::new(false), |s, t| steps.push((s, t)), |p| previews.push(p.to_string()));
    assert_eq!(id, Ok(Some(7)));
    assert_eq!(steps, [(1, 2), (2, 2)]);
    assert_eq!(previews, ["cHJldmlldw=="]);

    let dir = std::env::temp_dir().join(format!("kvad-phone-images-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("7.png");
    server.image_to(7, &file).unwrap();
    assert_eq!(std::fs::read(&file).unwrap(), png);
    assert!(!dir.join("7.part").exists());
    std::fs::remove_dir_all(&dir).unwrap();

    let asked = served.join().unwrap();
    assert!(asked[0].starts_with("POST /v1/images/generations "), "{}", asked[0]);
    let body: serde_json::Value = serde_json::from_str(asked[0].split_once("HTTP/1.1 ").unwrap().1).unwrap();
    assert_eq!((body["prompt"].as_str(), body["size"].as_str(), body["stream"].as_bool()), (Some("a lighthouse"), Some("832x1216"), Some(true)));
    assert!(asked[1].starts_with("GET /api/images/7 "), "{}", asked[1]);
}

#[test]
fn a_refusal_is_the_servers_sentence() {
    let (addr, served) = fake(vec![("400 Bad Request", "application/json", br#"{"error":"size is too large"}"#.to_vec())]);
    let server = Server::new(&addr, None).unwrap();
    let id = server.paint("a/model", "x", "9999x9999", &AtomicBool::new(false), |_, _| {}, |_| {});
    assert_eq!(id, Err("size is too large".into()));
    served.join().unwrap();
}

#[test]
fn a_video_is_followed_to_its_end_and_fetched() {
    let video = |status: &str, progress: u32, preview: &str| {
        format!(r#"{{"id":"video_7","status":"{status}","progress":{progress},"kvad":{{"id":7,"preview_url":{preview}}}}}"#)
    };
    let events = format!(
        "event: video.updated\ndata: {}\n\nevent: video.updated\ndata: {}\n\nevent: video.completed\ndata: {}\n\n",
        video("queued", 0, "null"),
        video("in_progress", 40, r#""/v1/videos/video_7/content?variant=preview&at=400""#),
        video("completed", 100, "null"),
    );
    let mp4 = b"\0\0\0\x18ftypmp42 not really".to_vec();
    let (addr, served) = fake(vec![
        ("200 OK", "application/json", video("queued", 0, "null").into_bytes()),
        ("200 OK", "text/event-stream", events.into_bytes()),
        ("200 OK", "video/mp4", mp4.clone()),
    ]);
    let server = Server::new(&addr, None).unwrap();

    let queued = server.film("a/model", "waves on rocks", "768x512").unwrap();
    assert_eq!(queued["kvad"]["id"], 7);
    let mut seen = Vec::new();
    server.follow(7, &AtomicBool::new(false), |v| seen.push(v.map(|v| (v["status"].as_str().unwrap().to_string(), v["kvad"]["preview_url"].is_string())))).unwrap();
    assert_eq!(seen, [Some(("queued".into(), false)), Some(("in_progress".into(), true)), Some(("completed".into(), false))]);

    let dir = std::env::temp_dir().join(format!("kvad-phone-videos-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("7.mp4");
    server.video_to(7, false, &file).unwrap();
    assert_eq!(std::fs::read(&file).unwrap(), mp4);
    std::fs::remove_dir_all(&dir).unwrap();

    let asked = served.join().unwrap();
    assert!(asked[0].starts_with("POST /v1/videos "), "{}", asked[0]);
    let body: serde_json::Value = serde_json::from_str(asked[0].split_once("HTTP/1.1 ").unwrap().1).unwrap();
    assert_eq!((body["prompt"].as_str(), body["size"].as_str()), (Some("waves on rocks"), Some("768x512")));
    assert!(asked[1].starts_with("GET /v1/videos/video_7/events "), "{}", asked[1]);
    assert!(asked[2].starts_with("GET /v1/videos/video_7/content "), "{}", asked[2]);
}

#[test]
fn a_deleted_video_ends_the_following() {
    let (addr, served) = fake(vec![("200 OK", "text/event-stream", b"event: video.deleted\ndata: {\"id\":\"video_7\",\"deleted\":true}\n\n".to_vec())]);
    let server = Server::new(&addr, None).unwrap();
    let mut seen = Vec::new();
    server.follow(7, &AtomicBool::new(false), |v| seen.push(v.is_some())).unwrap();
    assert_eq!(seen, [false]);
    served.join().unwrap();
}
