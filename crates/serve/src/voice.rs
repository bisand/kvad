//! `/v1/audio/speech`: a text in, a recording of it out, from a
//! text-to-speech model ([`kvad::voice`]).
//!
//! OpenAI's shape, as the other `/v1` routes are: JSON with `model`,
//! `input`, `voice`, `response_format`, `speed` and `instructions`, and the
//! sound itself as the answer. What differs is refused by name rather than
//! passed over:
//!
//! - `voice` names one of OpenAI's voices, and VoxCPM2 has no named voices.
//!   It is described in words in `instructions`, or taken from a recording in
//!   `reference`. `default`, or none, lets the model choose.
//! - `response_format` is `wav` or `pcm`. OpenAI's default, mp3, and opus,
//!   aac and flac each need an encoder, which this server does not have. So
//!   the default here is `wav`.
//! - `speed` is 1: the model has no such knob. A description can ask for a
//!   slow or a fast voice.
//!
//! Kvad's own: `reference`, a recording of the voice to speak in, and
//! `reference_text`, what is said in it; `seed`, `steps` and `guidance_scale`.
//! The answer's `x-kvad-seed` is the seed that made it, and `x-kvad-finished`
//! is `false` for a recording the model never ended by itself.
//!
//! Nothing is kept: neither the text, nor the reference, nor the sound.

use crate::api::Fail;
use crate::auth::{Identity, State};
use crate::scheduler::{Entry, Kind, Said};
use axum::extract::{DefaultBodyLimit, State as St};
use axum::http::header;
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use kvad::voice::{Clip, VoiceRequest};

/// The largest request: a minute of 48 kHz stereo WAV, as base64, is 15 MB.
const MAX_BODY: usize = 32 << 20;

/// What OpenAI's `pcm` is: 16-bit little-endian mono at this rate.
const PCM_RATE: usize = 24_000;

pub fn routes() -> Router<State> {
    Router::new().route("/v1/audio/speech", post(speech)).layer(DefaultBodyLimit::max(MAX_BODY))
}

#[derive(Debug, Default, serde::Deserialize)]
#[serde(default)]
pub struct Ask {
    model: Option<String>,
    input: String,
    voice: Option<serde_json::Value>,
    instructions: Option<String>,
    response_format: Option<String>,
    speed: Option<f64>,
    stream_format: Option<String>,
    /// A `data:` URL, as a picture is sent.
    reference: Option<String>,
    reference_text: Option<String>,
    seed: Option<u64>,
    steps: Option<usize>,
    guidance_scale: Option<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Format {
    Wav,
    Pcm,
}

impl Ask {
    /// The format, or why this cannot be answered. The words themselves are
    /// checked by [`VoiceRequest::resolved`].
    fn format(&self) -> Result<Format, Fail> {
        if let Some(v) = self.voice.as_ref().filter(|v| !v.is_null()) {
            if !matches!(v.as_str().map(str::trim), Some("" | "default")) {
                return Err(Fail::bad(format!(
                    "voice {v}: this server's models have no named voices. Describe one in `instructions`, or send a recording of one as `reference`"
                )));
            }
        }
        if let Some(s) = self.speed.filter(|&s| s != 1.0) {
            return Err(Fail::bad(format!("speed {s}: the model has none to set; ask for a slow or a fast voice in `instructions`")));
        }
        if let Some(f) = self.stream_format.as_deref().filter(|&f| f != "audio") {
            return Err(Fail::bad(format!("stream_format {f}: the recording is sent whole, as audio")));
        }
        if self.reference_text.is_some() && self.reference.is_none() {
            return Err(Fail::bad("reference_text is what is said in `reference`, and there is none"));
        }
        match self.response_format.as_deref().unwrap_or("wav") {
            "wav" => Ok(Format::Wav),
            "pcm" => Ok(Format::Pcm),
            f @ ("mp3" | "opus" | "aac" | "flac") => {
                Err(Fail::bad(format!("response_format {f} needs an encoder this server does not have; ask for wav or pcm")))
            }
            f => Err(Fail::bad(format!("response_format is wav or pcm, not {f}"))),
        }
    }
}

pub async fn speech(who: Identity, St(state): St<State>, Json(ask): Json<Ask>) -> Result<Response, Fail> {
    let format = ask.format()?;
    let clip = match &ask.reference {
        None => None,
        Some(url) => {
            let bytes = crate::videos::data_url(url.trim(), "reference")?;
            let samples = crate::speech::samples(String::new(), bytes, "reference").await?;
            Some(Clip { samples, transcript: ask.reference_text.clone() })
        }
    };
    let request = VoiceRequest {
        text: ask.input,
        description: ask.instructions,
        clip,
        seed: ask.seed,
        steps: ask.steps,
        guidance: ask.guidance_scale,
    };
    // Before a model is found, which may mean loaded.
    request.resolved().map_err(|e| Fail::bad(e.to_string()))?;
    let resident = crate::openai::resident_for(&state, ask.model.as_deref(), Kind::Voice).await?;
    let (_, mut said) = state.engine.speak(who.id, Entry::Request, &resident.key, request)?;
    let spoken = loop {
        match said.recv().await {
            Some(Said::Progress) => continue,
            Some(Said::Done(s)) => break *s,
            Some(Said::Refused(why)) => return Err(Fail::bad(why)),
            Some(Said::Failed(why)) => return Err(Fail::internal(why)),
            None => return Err(Fail::internal("the engine stopped before it answered")),
        }
    };
    let (kind, bytes) = match format {
        Format::Wav => ("audio/wav", spoken.audio.wav()),
        Format::Pcm => ("audio/pcm", pcm(&spoken.audio)),
    };
    let headers = [("x-kvad-seed", spoken.seed.to_string()), ("x-kvad-finished", spoken.finished.to_string())];
    Ok(([(header::CONTENT_TYPE, kind)], headers, bytes).into_response())
}

/// OpenAI's `pcm`, which says neither its rate nor its width, so it is
/// theirs.
fn pcm(audio: &kvad::video::Audio) -> Vec<u8> {
    let samples = kvad::speech::audio::resample(&audio.samples, audio.rate as usize, PCM_RATE);
    // A WAV is those bytes after a header of 44.
    kvad::video::Audio { rate: PCM_RATE as u32, channels: 1, samples }.wav().split_off(44)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_request_openai_would_take_is_answered_or_refused_by_name() {
        let read = |v: serde_json::Value| serde_json::from_value::<Ask>(v).unwrap().format();
        let why = |v| read(v).unwrap_err().1;
        assert_eq!(read(json!({ "input": "Hei." })).unwrap(), Format::Wav);
        assert_eq!(read(json!({ "input": "Hei.", "voice": "default", "response_format": "pcm", "speed": 1.0 })).unwrap(), Format::Pcm);
        assert!(why(json!({ "input": "Hei.", "voice": "alloy" })).contains("instructions"));
        assert!(why(json!({ "input": "Hei.", "voice": { "id": "voice_1" } })).contains("reference"));
        assert!(why(json!({ "input": "Hei.", "response_format": "mp3" })).contains("wav or pcm"));
        assert!(why(json!({ "input": "Hei.", "speed": 1.5 })).contains("speed"));
        assert!(why(json!({ "input": "Hei.", "stream_format": "sse" })).contains("whole"));
        assert!(why(json!({ "input": "Hei.", "reference_text": "Ha." })).contains("reference"));
    }

    #[test]
    fn pcm_is_openais_rate_and_width() {
        let audio = kvad::video::Audio { rate: 48_000, channels: 1, samples: vec![0.5; 48_000] };
        let bytes = pcm(&audio);
        assert_eq!(bytes.len(), 2 * PCM_RATE);
        let middle = i16::from_le_bytes([bytes[24_000], bytes[24_001]]);
        assert!((middle as f32 / 32768.0 - 0.5).abs() < 0.01, "{middle}");
    }
}
