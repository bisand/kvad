//! Takes: what somebody said into a microphone or sent as a recording, kept
//! with what was written of it, so that the web page and the phone see the
//! same ones.
//!
//! A take is a row and, once it has been sent, its recording, a file in
//! `takes/` in the data directory as images are. The client names a take,
//! by the millisecond it began, which is what the phone already names its
//! files by: `PUT /api/takes/{id}` makes it or changes what is written of
//! it, and `PUT /api/takes/{id}/audio` sends the recording, as its bytes.
//! The two are apart so that a retranscription sends the text alone, and a
//! long recording is streamed to its file rather than held in memory.
//!
//! `updated` is the client's clock at its last change. The phone keeps a
//! copy of every take, and compares the two by it: whichever is later is
//! the take (apps/phone/core/src/speak.rs, *Sync*).

use crate::api::{blocking, Fail};
use crate::auth::{Identity, State};
use crate::db::Db;
use axum::body::Body;
use axum::extract::{DefaultBodyLimit, Path, State as St};
use axum::http::{header, HeaderMap};
use axum::response::Response;
use axum::routing::get;
use axum::{Json, Router};
use rusqlite::{params, OptionalExtension, Row};
use serde_json::{json, Value};
use std::io::Write;
use std::path::{Path as FsPath, PathBuf};

type Res<T> = Result<T, Box<dyn std::error::Error>>;

pub fn routes() -> Router<State> {
    Router::new()
        .route("/api/takes", get(listed))
        .route("/api/takes/{id}", get(one).put(put_meta).delete(remove))
        // Streamed to its file, and held to `MAX_AUDIO` as it comes.
        .route("/api/takes/{id}/audio", get(audio).put(put_audio).layer(DefaultBodyLimit::disable()))
}

/// The longest recording a take may have: 2 GiB, a little over 18 hours of
/// the phone's 16 kHz WAV.
const MAX_AUDIO: u64 = 2 << 30;

/// How much of the text a listing carries.
const PREVIEW: usize = 200;

pub fn dir() -> PathBuf {
    kvad::weights::data_dir().join("takes")
}

const COLUMNS: &str = "id, key, started, seconds, model, language, text, how, server, pauses, segments, audio, bytes, updated";

/// A take as the API has it: `id` is the client's key, not the row.
fn take_from(r: &Row<'_>, whole: bool) -> rusqlite::Result<(i64, Value)> {
    let json_of = |i| r.get::<_, Option<String>>(i).map(|j| j.and_then(|j| serde_json::from_str::<Value>(&j).ok()));
    let text: String = r.get(6)?;
    let audio: Option<String> = r.get(11)?;
    let mut v = json!({
        "id": r.get::<_, String>(1)?,
        "started": r.get::<_, i64>(2)?,
        "seconds": r.get::<_, f64>(3)?,
        "model": r.get::<_, String>(4)?,
        "language": r.get::<_, String>(5)?,
        "how": r.get::<_, String>(7)?,
        "server": r.get::<_, String>(8)?,
        "audio": audio,
        "bytes": r.get::<_, i64>(12)?,
        "updated": r.get::<_, i64>(13)?,
    });
    if whole {
        v["text"] = text.into();
        v["pauses"] = json_of(9)?.unwrap_or(Value::Null);
        v["segments"] = json_of(10)?.unwrap_or(Value::Null);
    } else {
        let cut: String = text.chars().take(PREVIEW).collect();
        v["preview"] = cut.into();
    }
    Ok((r.get(0)?, v))
}

/// A take's key is digits, which is what the phone names files by, and so
/// nothing in it can be anything else.
fn key_of(id: &str) -> Result<String, Fail> {
    match !id.is_empty() && id.len() <= 20 && id.bytes().all(|b| b.is_ascii_digit()) {
        true => Ok(id.to_string()),
        false => Err(Fail::bad(format!("a take's id is the millisecond it began, in digits, not {id:?}"))),
    }
}

pub fn list(db: &Db, owner: Option<i64>) -> Res<Vec<Value>> {
    db.with(|c| {
        let mut q = c.prepare(&format!("SELECT {COLUMNS} FROM takes WHERE owner IS ?1 ORDER BY started DESC, key DESC"))?;
        let rows = q.query_map([owner], |r| take_from(r, false).map(|t| t.1))?.collect();
        rows
    })
}

/// Take `key` of `owner`'s, whole, with its row's id.
pub fn get_one(db: &Db, owner: Option<i64>, key: &str) -> Res<Option<(i64, Value)>> {
    db.with(|c| c.query_row(&format!("SELECT {COLUMNS} FROM takes WHERE owner IS ?1 AND key = ?2"), params![owner, key], |r| take_from(r, true)).optional())
}

/// Make take `key`, or change it: what `meta` holds of its fields, and the
/// rest as they were. A new take needs `started`.
pub fn put(db: &Db, owner: Option<i64>, key: &str, meta: &Value) -> Result<Value, Fail> {
    let text = |k: &str| meta[k].as_str().map(str::to_string);
    let json_of = |k: &str| match &meta[k] {
        Value::Null => None,
        v => Some(v.to_string()),
    };
    let updated = meta["updated"].as_i64().unwrap_or_else(now_ms);
    let found = db
        .with(|c| {
            let id: Option<i64> = c.query_row("SELECT id FROM takes WHERE owner IS ?1 AND key = ?2", params![owner, key], |r| r.get(0)).optional()?;
            match id {
                Some(id) => {
                    c.execute(
                        "UPDATE takes SET started = COALESCE(?2, started), seconds = COALESCE(?3, seconds), \
                         model = COALESCE(?4, model), language = COALESCE(?5, language), text = COALESCE(?6, text), \
                         how = COALESCE(?7, how), server = COALESCE(?8, server), pauses = COALESCE(?9, pauses), \
                         segments = COALESCE(?10, segments), updated = ?11 WHERE id = ?1",
                        params![id, meta["started"].as_i64(), meta["seconds"].as_f64(), text("model"), text("language"), text("text"), text("how"), text("server"), json_of("pauses"), json_of("segments"), updated],
                    )?;
                    Ok(true)
                }
                None => match meta["started"].as_i64() {
                    Some(started) => {
                        c.execute(
                            "INSERT INTO takes (owner, key, started, seconds, model, language, text, how, server, pauses, segments, updated) \
                             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
                            params![
                                owner,
                                key,
                                started,
                                meta["seconds"].as_f64().unwrap_or(0.0),
                                text("model").unwrap_or_default(),
                                text("language").unwrap_or_default(),
                                text("text").unwrap_or_default(),
                                text("how").unwrap_or_default(),
                                text("server").unwrap_or_default(),
                                json_of("pauses"),
                                json_of("segments"),
                                updated
                            ],
                        )?;
                        Ok(true)
                    }
                    None => Ok(false),
                },
            }
        })
        .map_err(|e| Fail::internal(e.to_string()))?;
    if !found {
        return Err(Fail::bad("a new take needs `started`, the second it began"));
    }
    get_one(db, owner, key).map_err(|e| Fail::internal(e.to_string()))?.map(|t| t.1).ok_or_else(|| Fail::internal("the take was kept and then was not there"))
}

/// Forget a take, row and recording. `false` when `owner` has no such take.
pub fn delete(db: &Db, dir: &FsPath, owner: Option<i64>, key: &str) -> Res<bool> {
    let Some((id, take)) = get_one(db, owner, key)? else { return Ok(false) };
    db.with(|c| c.execute("DELETE FROM takes WHERE id = ?1", [id]))?;
    if let Some(ext) = take["audio"].as_str() {
        match std::fs::remove_file(dir.join(format!("{id}.{ext}"))) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e.into()),
            _ => {}
        }
    }
    Ok(true)
}

/// What a recording sent as `content_type` is kept as, and served as again.
fn extension(content_type: &str) -> &'static str {
    match content_type.split(';').next().unwrap_or("").trim().to_ascii_lowercase().as_str() {
        "audio/wav" | "audio/x-wav" | "audio/wave" | "audio/vnd.wave" => "wav",
        "audio/mpeg" | "audio/mp3" => "mp3",
        "audio/mp4" | "audio/x-m4a" | "audio/m4a" | "audio/aac" => "m4a",
        "audio/ogg" | "audio/opus" => "ogg",
        "audio/webm" => "webm",
        "audio/flac" | "audio/x-flac" => "flac",
        "video/mp4" => "mp4",
        "video/quicktime" => "mov",
        "video/webm" => "webm",
        _ => "bin",
    }
}

fn content_type(ext: &str) -> &'static str {
    match ext {
        "wav" => "audio/wav",
        "mp3" => "audio/mpeg",
        "m4a" => "audio/mp4",
        "ogg" => "audio/ogg",
        "webm" => "audio/webm",
        "flac" => "audio/flac",
        "mp4" => "video/mp4",
        "mov" => "video/quicktime",
        _ => "application/octet-stream",
    }
}

fn now_ms() -> i64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis() as i64).unwrap_or(0)
}

// ---------------------------------------------------------------------------
// Routes
// ---------------------------------------------------------------------------

async fn listed(who: Identity, St(state): St<State>) -> Result<Json<Vec<Value>>, Fail> {
    let db = state.db.clone();
    blocking(move || list(&db, who.id)).await.map(Json)
}

async fn found(who: &Identity, state: &State, id: &str) -> Result<(i64, Value), Fail> {
    let key = key_of(id)?;
    let (db, owner) = (state.db.clone(), who.id);
    let k = key.clone();
    blocking(move || get_one(&db, owner, &k)).await?.ok_or_else(|| Fail::missing(format!("there is no take {key}")))
}

async fn one(who: Identity, St(state): St<State>, Path(id): Path<String>) -> Result<Json<Value>, Fail> {
    found(&who, &state, &id).await.map(|t| Json(t.1))
}

async fn put_meta(who: Identity, St(state): St<State>, Path(id): Path<String>, Json(meta): Json<Value>) -> Result<Json<Value>, Fail> {
    let key = key_of(&id)?;
    if !meta.is_object() {
        return Err(Fail::bad("a take is a JSON object"));
    }
    let db = state.db.clone();
    match tokio::task::spawn_blocking(move || put(&db, who.id, &key, &meta)).await {
        Ok(r) => r.map(Json),
        Err(e) => Err(Fail::internal(format!("a background task failed: {e}"))),
    }
}

async fn remove(who: Identity, St(state): St<State>, Path(id): Path<String>) -> Result<Json<Value>, Fail> {
    let key = key_of(&id)?;
    let db = state.db.clone();
    let k = key.clone();
    match blocking(move || delete(&db, &dir(), who.id, &k)).await? {
        true => Ok(Json(json!({ "deleted": key }))),
        false => Err(Fail::missing(format!("there is no take {key}"))),
    }
}

/// The recording, as its bytes, to a take that exists: written aside and
/// renamed into place, replacing any it had.
async fn put_audio(who: Identity, St(state): St<State>, Path(id): Path<String>, headers: HeaderMap, body: Body) -> Result<Json<Value>, Fail> {
    use tokio_stream::StreamExt;
    let (row, take) = found(&who, &state, &id).await?;
    let ext = extension(headers.get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()).unwrap_or(""));
    let dir = dir();
    std::fs::create_dir_all(&dir).map_err(|e| Fail::internal(format!("could not create {}: {e}", dir.display())))?;
    let aside = dir.join(format!("{row}.part"));
    let mut file = std::fs::File::create(&aside).map_err(|e| Fail::internal(format!("could not write {}: {e}", aside.display())))?;
    let mut stream = body.into_data_stream();
    let mut bytes = 0u64;
    let failed = loop {
        match stream.next().await {
            None => break None,
            Some(Err(e)) => break Some(Fail::bad(format!("the recording broke off: {e}"))),
            Some(Ok(chunk)) => {
                bytes += chunk.len() as u64;
                if bytes > MAX_AUDIO {
                    break Some(Fail(axum::http::StatusCode::PAYLOAD_TOO_LARGE, "a take's recording is at most 2 GiB".into(), None));
                }
                // shortcut: a blocking write on the runtime, a chunk at a time; a local disk keeps up.
                if let Err(e) = file.write_all(&chunk) {
                    break Some(Fail::internal(format!("could not write {}: {e}", aside.display())));
                }
            }
        }
    };
    if let Some(fail) = failed {
        let _ = std::fs::remove_file(&aside);
        return Err(fail);
    }
    drop(file);
    let path = dir.join(format!("{row}.{ext}"));
    std::fs::rename(&aside, &path).map_err(|e| Fail::internal(format!("could not write {}: {e}", path.display())))?;
    if let Some(old) = take["audio"].as_str().filter(|&old| old != ext) {
        let _ = std::fs::remove_file(dir.join(format!("{row}.{old}")));
    }
    let db = state.db.clone();
    let key = take["id"].as_str().unwrap_or_default().to_string();
    blocking(move || {
        db.with(|c| c.execute("UPDATE takes SET audio = ?2, bytes = ?3 WHERE id = ?1", params![row, ext, bytes as i64]))?;
        Ok(get_one(&db, who.id, &key)?.map(|t| t.1).unwrap_or(Value::Null))
    })
    .await
    .map(Json)
}

/// The recording, answering Range, so that a player can seek in an hour.
async fn audio(who: Identity, St(state): St<State>, Path(id): Path<String>, headers: HeaderMap) -> Result<Response, Fail> {
    let (row, take) = found(&who, &state, &id).await?;
    let Some(ext) = take["audio"].as_str() else { return Err(Fail::missing(format!("take {id} has no recording here"))) };
    crate::videos::ranged(dir().join(format!("{row}.{ext}")), content_type(ext), "private, no-cache", &headers)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_take_is_made_changed_listed_and_kept_apart_per_owner() {
        let db = Db::in_memory().unwrap();
        db.with(|c| c.execute("INSERT INTO users (id, name, role) VALUES (1, 'a', 'user'), (2, 'b', 'user')", [])).unwrap();
        assert!(put(&db, Some(1), "100", &json!({ "text": "no start" })).is_err(), "a new take needs `started`");
        let t = put(&db, Some(1), "100", &json!({ "started": 5, "text": "Hei.", "how": "live", "updated": 7 })).unwrap();
        assert_eq!((t["id"].as_str(), t["text"].as_str(), t["updated"].as_i64()), (Some("100"), Some("Hei."), Some(7)));
        let t = put(&db, Some(1), "100", &json!({ "text": "Hei du.", "segments": [{ "start": 0.0, "end": 1.0, "text": "Hei du." }], "updated": 9 })).unwrap();
        assert_eq!((t["text"].as_str(), t["how"].as_str(), t["started"].as_i64()), (Some("Hei du."), Some("live"), Some(5)), "what is not sent stays");
        assert_eq!(t["segments"][0]["text"], "Hei du.");
        put(&db, Some(1), "200", &json!({ "started": 6 })).unwrap();
        let mine = list(&db, Some(1)).unwrap();
        assert_eq!(mine.iter().map(|t| t["id"].as_str().unwrap()).collect::<Vec<_>>(), ["200", "100"], "newest first");
        assert_eq!(mine[1]["preview"], "Hei du.");
        assert!(mine[1].get("text").is_none(), "a listing carries a preview, not the text");
        assert!(list(&db, Some(2)).unwrap().is_empty());
        assert!(get_one(&db, Some(2), "100").unwrap().is_none(), "another account's take is not found");
        put(&db, Some(2), "100", &json!({ "started": 1 })).unwrap();
        assert_eq!(get_one(&db, Some(1), "100").unwrap().unwrap().1["text"], "Hei du.", "the same key is another take for another owner");
        let scratch = std::env::temp_dir().join(format!("kvad-takes-{}", std::process::id()));
        assert!(delete(&db, &scratch, Some(1), "100").unwrap());
        assert!(!delete(&db, &scratch, Some(1), "100").unwrap());
        assert!(get_one(&db, Some(2), "100").unwrap().is_some());
    }

    #[test]
    fn a_key_is_digits() {
        assert!(key_of("1764512345678").is_ok());
        for bad in ["", "../1", "12a", "1.wav", &"9".repeat(21)] {
            assert!(key_of(bad).is_err(), "{bad}");
        }
    }
}
