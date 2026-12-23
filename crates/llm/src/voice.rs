//! Text to speech: what is asked for, how it is laid out for the model, and
//! what comes back.
//!
//! The one model so far is VoxCPM2 (`openbmb/VoxCPM2`), and its network is in
//! `kvad-gpu` (`voice.rs` there) for the reason an image model's is: it ends
//! in a stack of convolutions, and it is some 200 transformer blocks a frame
//! of sound. What is here needs no tensor: the request and its rules, the
//! prompt, and the [`Speaker`] trait the service holds one by. It is a peer
//! of [`crate::image`] and [`crate::speech`], not a mode of either;
//! `docs/voice-plan.md` has the reasons and the numbers.
//!
//! # A voice
//!
//! VoxCPM2 has no list of voices. It is given one of three things:
//!
//! - **nothing**, and picks a voice itself, a new one for every seed;
//! - **a description** in words, which it was trained to read in parentheses
//!   before the text. The same description gives a voice of the same kind,
//!   not the same person, from one text to the next;
//! - **a clip** of somebody speaking, and speaks as they do. With the clip's
//!   transcript it goes on from the clip as if it were its own last
//!   sentence, which is the closest it gets.
//!
//! So a character who must sound the same in every line is described once,
//! and the best clip that makes is the reference for all the others.

use crate::video::Audio;
use crate::weights::{fetch_file, Watcher};
use std::path::PathBuf;
use tokenizers::Tokenizer;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

/// What a VoxCPM2 is called where an image model's diffusers pipeline would
/// be, as [`crate::speech::PIPELINE`] is for a Whisper: the reference's class.
pub const PIPELINE: &str = "VoxCPM2Model";

/// What `config.json` calls it, under `architecture`: it has no `model_type`.
pub const ARCHITECTURE: &str = "voxcpm2";

/// The model a command speaks with when none is named.
pub const DEFAULT_MODEL: &str = "openbmb/VoxCPM2";

/// The rate a clip is heard at, which is [`crate::speech::audio`]'s too.
pub const CLIP_RATE: usize = 16_000;

/// The most characters one request may say, which is OpenAI's limit.
pub const MAX_TEXT: usize = 4096;

/// The longest reference clip, in seconds. The model was given clips of a
/// few seconds up to half a minute, and every second is 25 rows of prompt.
pub const MAX_CLIP_SECS: usize = 60;

/// The diffusion steps a frame takes, and how hard they are pushed towards
/// the text, when the request does not say: the reference's own.
pub const STEPS: usize = 10;
pub const GUIDANCE: f32 = 2.0;

/// Whether a `config.json` is a VoxCPM2's.
pub fn is_voice_config(config: &serde_json::Value) -> bool {
    config.get("architecture").and_then(|a| a.as_str()) == Some(ARCHITECTURE)
}

/// Whether `repo` is one, asking the disk only.
pub fn is_voice(repo: &str) -> bool {
    crate::weights::local_file(repo, "config.json")
        .and_then(|c| crate::weights::read_json(&c).ok())
        .is_some_and(|c| is_voice_config(&c))
}

/// Whether `repo` is one, fetching its `config.json` when the disk does not
/// have it, as [`crate::speech::is_whisper_fetching`] does and for its
/// reason. Asked after a Whisper and a language model's own signs are not
/// found, it fetches a file that load would have fetched.
pub fn is_voice_fetching(repo: &str, watch: &Watcher) -> bool {
    if is_voice(repo) {
        return true;
    }
    let other = crate::weights::local_dir(repo).is_some() || crate::gguf::split(repo).is_some() || crate::checkpoint::split(repo).is_some() || !repo.contains('/');
    !other && fetch_file(repo, "config.json", watch).ok().and_then(|c| crate::weights::read_json(&c).ok()).is_some_and(|c| is_voice_config(&c))
}

/// Pull `repo` if it is one: whether it was.
pub fn pull(repo: &str, watch: &Watcher) -> Res<bool> {
    match is_voice_fetching(repo, watch) {
        true => Files::fetch(repo, watch).map(|_| true),
        false => Ok(false),
    }
}

/// The files a VoxCPM2 is loaded from.
pub struct Files {
    pub config: PathBuf,
    pub tokenizer: PathBuf,
    pub weights: PathBuf,
    /// The audio VAE, a PyTorch pickle; `kvad-gpu` says how it is read.
    pub vae: PathBuf,
}

impl Files {
    /// From the cache where they are there, and the Hub where they are not.
    pub fn fetch(repo: &str, watch: &Watcher) -> Res<Files> {
        let get = |name: &str| fetch_file(repo, name, watch);
        Ok(Files { config: get("config.json")?, tokenizer: get("tokenizer.json")?, vae: get("audiovae.pth")?, weights: get("model.safetensors")? })
    }

    /// The same, from this machine only; `None` when one is not here.
    pub fn local(repo: &str) -> Option<Files> {
        let get = |name: &str| crate::weights::local_file(repo, name);
        Some(Files { config: get("config.json")?, tokenizer: get("tokenizer.json")?, vae: get("audiovae.pth")?, weights: get("model.safetensors")? })
    }
}

/// Somebody speaking: what a voice is taken from.
#[derive(Clone, PartialEq)]
pub struct Clip {
    /// Mono at [`CLIP_RATE`], as [`crate::speech::audio::load`] gives it.
    pub samples: Vec<f32>,
    /// What is said in it, word for word.
    pub transcript: Option<String>,
}

impl std::fmt::Debug for Clip {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Clip({:.1} s, {:?})", self.samples.len() as f64 / CLIP_RATE as f64, self.transcript)
    }
}

/// What a caller asks a [`Speaker`] for.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct VoiceRequest {
    pub text: String,
    /// The voice, or with a clip the manner, in words.
    pub description: Option<String>,
    pub clip: Option<Clip>,
    /// The same seed and request give the same recording.
    pub seed: Option<u64>,
    pub steps: Option<usize>,
    pub guidance: Option<f32>,
}

/// A [`VoiceRequest`] with every blank filled and checked.
#[derive(Debug, Clone, PartialEq)]
pub struct Resolved {
    /// The text as the model reads it: its description before it in
    /// parentheses, and every run of white space one space.
    pub text: String,
    pub clip: Option<Clip>,
    pub seed: u64,
    pub steps: usize,
    pub guidance: f32,
}

impl VoiceRequest {
    /// Fill the blanks, and refuse what cannot be said.
    pub fn resolved(&self) -> Res<Resolved> {
        let spaced = |s: &str| s.split_whitespace().collect::<Vec<_>>().join(" ");
        let text = spaced(&self.text);
        if text.is_empty() {
            return Err("there is no text to say".into());
        }
        let n = self.text.chars().count();
        if n > MAX_TEXT {
            return Err(format!("the text is {n} characters, and one request says at most {MAX_TEXT}; send it in parts").into());
        }
        let description = self.description.as_deref().map(spaced).filter(|d| !d.is_empty());
        if description.as_ref().is_some_and(|d| d.chars().count() > MAX_TEXT) {
            return Err(format!("the description of the voice is over {MAX_TEXT} characters").into());
        }
        let clip = match &self.clip {
            None => None,
            Some(c) => {
                let secs = c.samples.len() as f64 / CLIP_RATE as f64;
                if c.samples.iter().all(|s| s.abs() < 1e-4) {
                    return Err("the reference clip is empty or silent".into());
                }
                if secs > MAX_CLIP_SECS as f64 {
                    return Err(format!("the reference clip is {secs:.0} s, and at most {MAX_CLIP_SECS} s is taken; a few seconds of clear speech is enough").into());
                }
                let transcript = c.transcript.as_deref().map(spaced).filter(|t| !t.is_empty());
                if transcript.as_ref().is_some_and(|t| t.chars().count() > MAX_TEXT) {
                    return Err(format!("the clip's transcript is over {MAX_TEXT} characters").into());
                }
                Some(Clip { samples: c.samples.clone(), transcript })
            }
        };
        // The model's own limit: going on from a transcript, it reads the
        // description as words to be said.
        if description.is_some() && clip.as_ref().is_some_and(|c| c.transcript.is_some()) {
            return Err("a clip with its transcript is continued as it is, so it takes no description of the voice; leave out one of the two".into());
        }
        let steps = self.steps.unwrap_or(STEPS);
        if !(1..=100).contains(&steps) {
            return Err(format!("steps must be between 1 and 100, not {steps}").into());
        }
        let guidance = self.guidance.unwrap_or(GUIDANCE);
        if !(guidance.is_finite() && (0.0..=10.0).contains(&guidance)) {
            return Err(format!("guidance must be between 0 and 10, not {guidance}").into());
        }
        // Below 2³², as an image's is, to survive a browser's doubles.
        let seed = self.seed.unwrap_or_else(|| {
            let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH);
            now.map_or(0, |d| d.as_nanos() as u64 % (1 << 32))
        });
        let text = match description {
            Some(d) => format!("({d}){text}"),
            None => text,
        };
        Ok(Resolved { text, clip, seed, steps, guidance })
    }
}

/// The tokens that mark where sound begins and ends in a prompt.
const AUDIO_START: u32 = 101;
const REF_START: u32 = 103;
const REF_END: u32 = 104;

/// A stretch of a prompt, in the order the model reads them.
#[derive(Debug, Clone, PartialEq)]
pub enum Part {
    /// Text and marks, by token id.
    Tokens(Vec<u32>),
    /// The clip, as a voice to speak in.
    Reference,
    /// The clip again, as what has just been said.
    Said,
}

/// A request as the model reads it.
#[derive(Debug, Clone, PartialEq)]
pub struct Prompt {
    pub parts: Vec<Part>,
    /// Tokens of the text to be said, its description with it: what the
    /// length of the answer is judged by.
    pub tokens: usize,
}

/// `text`'s tokens, with no begin-of-text before them.
///
/// The reference takes a Chinese token of several characters apart into its
/// characters, which is how the model was trained.
pub fn encode(tok: &Tokenizer, text: &str) -> Res<Vec<u32>> {
    let enc = tok.encode(text, false).map_err(|e| e.to_string())?;
    let mut ids = Vec::with_capacity(enc.len());
    for (&id, token) in enc.get_ids().iter().zip(enc.get_tokens()) {
        let word = token.replace('▁', "");
        match word.chars().count() > 1 && word.chars().all(|c| ('\u{4e00}'..='\u{9fff}').contains(&c)) {
            false => ids.push(id),
            true => {
                for c in word.chars() {
                    ids.push(tok.token_to_id(&c.to_string()).ok_or_else(|| format!("the tokenizer has no token for `{c}`"))?);
                }
            }
        }
    }
    Ok(ids)
}

impl Prompt {
    pub fn new(tok: &Tokenizer, req: &Resolved) -> Res<Prompt> {
        let tokens = encode(tok, &req.text)?.len();
        let transcript = req.clip.as_ref().and_then(|c| c.transcript.as_deref());
        // The transcript and the text are one string, tokenized as one.
        let mut text = encode(tok, &format!("{}{}", transcript.unwrap_or(""), req.text))?;
        text.push(AUDIO_START);
        let mut parts = Vec::new();
        if req.clip.is_some() {
            parts.extend([Part::Tokens(vec![REF_START]), Part::Reference]);
            text.insert(0, REF_END);
        }
        parts.push(Part::Tokens(text));
        if transcript.is_some() {
            parts.push(Part::Said);
        }
        Ok(Prompt { parts, tokens })
    }
}

/// How far a recording has come.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Progress {
    /// Seconds of sound made so far. How many there will be is the model's
    /// to say, as it goes.
    pub seconds: f64,
}

/// A finished recording, and how it was made.
#[derive(Debug, Clone)]
pub struct Spoken {
    pub audio: Audio,
    /// The one that made it, chosen here where the request had none.
    pub seed: u64,
    /// Whether the model stopped of itself. One that did not was cut at
    /// several times the length its text should need, and has most likely
    /// lost the thread.
    pub finished: bool,
    pub secs: f64,
}

/// A loaded text-to-speech model. `Send` because it lives on the engine's
/// thread, as a [`crate::image::Painter`] does.
pub trait Speaker: Send {
    /// Say one request. `on_frame` is called as the sound grows; returning
    /// `false` stops it, which then fails with "cancelled".
    fn speak(&mut self, req: &VoiceRequest, on_frame: &mut dyn FnMut(Progress) -> bool) -> Res<Spoken>;

    /// One line for a person: architecture, size, where it runs.
    fn summary(&self) -> String;
    fn params(&self) -> usize;
    /// Bytes the weights take where they live, for memory accounting.
    fn weight_bytes(&self) -> usize;
    /// `metal bf16`: where and how it runs.
    fn backend(&self) -> String;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clip(transcript: Option<&str>) -> Clip {
        Clip { samples: vec![0.1; CLIP_RATE], transcript: transcript.map(str::to_string) }
    }

    #[test]
    fn a_request_is_filled_in_or_refused() {
        let ask = |text: &str| VoiceRequest { text: text.into(), ..Default::default() };
        let r = VoiceRequest { description: Some(" a gruff\nwoman ".into()), seed: Some(7), ..ask("Båten  er\nferdig.") }.resolved().unwrap();
        assert_eq!((r.text.as_str(), r.seed, r.steps), ("(a gruff woman)Båten er ferdig.", 7, STEPS));

        let why = |r: VoiceRequest| r.resolved().unwrap_err().to_string();
        assert!(why(ask(" \n")).contains("no text"));
        assert!(why(ask(&"å".repeat(MAX_TEXT + 1))).contains("4096"));
        assert!(why(VoiceRequest { steps: Some(0), ..ask("a") }).contains("steps"));
        assert!(why(VoiceRequest { guidance: Some(f32::NAN), ..ask("a") }).contains("guidance"));
        let silent = Clip { samples: vec![0.0; 100], transcript: None };
        assert!(why(VoiceRequest { clip: Some(silent), ..ask("a") }).contains("silent"));
        let long = Clip { samples: vec![0.1; CLIP_RATE * (MAX_CLIP_SECS + 1)], transcript: None };
        assert!(why(VoiceRequest { clip: Some(long), ..ask("a") }).contains("at most 60 s"));
        let both = VoiceRequest { description: Some("glad".into()), clip: Some(clip(Some("Hei."))), ..ask("a") };
        assert!(why(both.clone()).contains("transcript"));
        // Without the transcript the description is the manner, and stands.
        assert!(VoiceRequest { clip: Some(clip(None)), ..both }.resolved().is_ok());
    }

    /// The three layouts, by VoxCPM2's own tokenizer: passed over where the
    /// model is not in the cache.
    #[test]
    fn a_prompt_is_laid_out_as_the_reference_does() {
        let Some(files) = Files::local(DEFAULT_MODEL) else {
            eprintln!("{DEFAULT_MODEL} is not in the cache");
            return;
        };
        let tok = Tokenizer::from_file(files.tokenizer).unwrap();
        let prompt = |clip: Option<Clip>| {
            let r = VoiceRequest { text: "Kom, Åsa.".into(), clip, ..Default::default() }.resolved().unwrap();
            Prompt::new(&tok, &r).unwrap()
        };
        let words = encode(&tok, "Kom, Åsa.").unwrap();
        let framed = |before: &[u32], words: &[u32]| Part::Tokens([before, words, &[AUDIO_START]].concat());
        assert_eq!(prompt(None).parts, [framed(&[], &words)]);
        assert_eq!(prompt(Some(clip(None))).parts, [Part::Tokens(vec![REF_START]), Part::Reference, framed(&[REF_END], &words)]);
        let went_on = encode(&tok, "Hei.Kom, Åsa.").unwrap();
        let p = prompt(Some(clip(Some("Hei."))));
        assert_eq!(p.parts, [Part::Tokens(vec![REF_START]), Part::Reference, framed(&[REF_END], &went_on), Part::Said]);
        assert_eq!(p.tokens, words.len());
        // One token a character, where the tokenizer has the pair as one.
        let id = |s: &str| tok.token_to_id(s).unwrap();
        assert!(tok.token_to_id("你好").is_some());
        assert!(encode(&tok, "你好").unwrap().ends_with(&[id("你"), id("好")]));
    }
}
