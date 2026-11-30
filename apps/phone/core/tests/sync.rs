//! Takes made the same on the phone and on a real kvad-serve
//! (`speak::sync`). Needs a server with no accounts, whose takes it
//! fetches and whose own it leaves, so it is ignored unless one is named:
//!
//! ```text
//! KVAD_TAKES_URL=http://127.0.0.1:5899 cargo test --test sync -- --ignored
//! ```

use kvad_phone_core::api::Server;
use kvad_phone_core::session::Emit;
use kvad_phone_core::speak::Speak;
use serde_json::{json, Value};
use std::sync::{mpsc, Arc};
use std::time::Duration;

fn speak() -> (Speak, mpsc::Receiver<Value>) {
    let (tx, rx) = mpsc::channel();
    let tx = std::sync::Mutex::new(tx);
    let emit: Emit = Arc::new(move |v| {
        let _ = tx.lock().unwrap().send(v);
    });
    (Speak::new(emit), rx)
}

fn wav(seconds: u32) -> Vec<u8> {
    let n = 16_000 * seconds;
    let mut w = Vec::new();
    w.extend_from_slice(b"RIFF");
    w.extend_from_slice(&(36 + 2 * n).to_le_bytes());
    w.extend_from_slice(b"WAVEfmt ");
    w.extend_from_slice(&[16, 0, 0, 0, 1, 0, 1, 0]);
    w.extend_from_slice(&16_000u32.to_le_bytes());
    w.extend_from_slice(&32_000u32.to_le_bytes());
    w.extend_from_slice(&[2, 0, 16, 0]);
    w.extend_from_slice(b"data");
    w.extend_from_slice(&(2 * n).to_le_bytes());
    w.extend((0..n).flat_map(|i| (((i % 100) as i16 - 50) * 100).to_le_bytes()));
    w
}

#[test]
#[ignore]
fn takes_go_both_ways_and_deletes_follow() {
    let url = std::env::var("KVAD_TAKES_URL").expect("KVAD_TAKES_URL names the server");
    let server = Server::new(&url, None).unwrap();
    let dir = std::env::temp_dir().join(format!("kvad-sync-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (s, rx) = speak();
    let sync = || {
        s.takes(Some(server.clone()), dir.to_str().unwrap());
        // The list as it is, then the list again if the sync changed it.
        let mut last = rx.recv_timeout(Duration::from_secs(5)).unwrap();
        while let Ok(e) = rx.recv_timeout(Duration::from_secs(3)) {
            assert!(e.get("takes_sync_failed").is_none(), "{e}");
            last = e;
        }
        last["takes"]["takes"].as_array().cloned().unwrap()
    };

    // One take here, one on the server only.
    let here = "1700000000000";
    std::fs::write(dir.join(format!("{here}.wav")), wav(2)).unwrap();
    std::fs::write(dir.join(format!("{here}.json")), json!({ "id": here, "started": 1700000000, "seconds": 2.0, "model": "m", "language": "no", "text": "Fra telefonen.", "how": "live", "server": "x", "updated": 5 }).to_string()).unwrap();
    let there = "1700000100000";
    server.put_take(there, &json!({ "started": 1700000100, "seconds": 1.0, "text": "From the web.", "how": "file", "updated": 6 })).unwrap();
    let audio = dir.join("upload.wav");
    std::fs::write(&audio, wav(1)).unwrap();
    server.put_take_audio(there, &audio).unwrap();
    std::fs::remove_file(&audio).unwrap();

    let list = sync();
    let ids: Vec<&str> = list.iter().map(|t| t["id"].as_str().unwrap()).collect();
    let (a, b) = (ids.iter().position(|&i| i == there), ids.iter().position(|&i| i == here));
    assert!(a.is_some() && a < b, "both, newest first: {list:?}");
    assert_eq!(list[a.unwrap()]["text"], "From the web.");
    assert_eq!(std::fs::read(dir.join(format!("{there}.wav"))).unwrap(), wav(1), "the recording came with it");
    let up = server.take(here).unwrap();
    assert_eq!((up["text"].as_str(), up["audio"].as_str(), up["bytes"].as_u64()), (Some("Fra telefonen."), Some("wav"), Some(wav(2).len() as u64)));

    // Changed on the web, later: the phone takes the change.
    server.put_take(there, &json!({ "text": "Changed on the web.", "updated": 60 })).unwrap();
    let list = sync();
    assert_eq!(list.iter().find(|t| t["id"] == there).unwrap()["text"], "Changed on the web.");

    // Deleted on the web: gone here. Deleted here: gone there.
    server.delete_take(there).unwrap();
    let list = sync();
    assert!(list.iter().all(|t| t["id"] != there), "{list:?}");
    assert!(!dir.join(format!("{there}.wav")).exists());
    s.delete(Some(server.clone()), dir.to_str().unwrap(), here);
    std::thread::sleep(Duration::from_secs(2));
    assert!(server.take(here).is_err(), "deleted on the server too");
    assert!(!dir.join(format!("{here}.deleted")).exists(), "and the note of it gone");
    let _ = std::fs::remove_dir_all(&dir);
}
