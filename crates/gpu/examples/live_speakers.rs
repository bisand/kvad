//! What telling speakers apart costs a live transcription, and how well it
//! does: `docs/live-speakers.md`'s numbers.
//!
//!     cargo run --release -p kvad-gpu --example live_speakers -- \
//!         NbAiLab/nb-whisper-small meeting.wav meeting.rttm [gpu-q8] [--words=meeting.json]
//!
//! 1. **Nemotron's stream alone**, on the CPU, fed a second at a time as
//!    fast as it goes, at each stream size (chunk and look-ahead in 80 ms
//!    steps): the time a second of audio costs, and DER against the
//!    reference RTTM beside the offline pass's.
//! 2. **Beside live Whisper**: the recording played in at real time, a
//!    `Live` update once a second on `BACKEND`, run twice: Whisper alone,
//!    then with the stream hearing the same second on another thread at the
//!    same time, as the server runs them. Each update's wall time, and the
//!    stream's, both ways.
//! 3. **The labels** of that second run (`speakers::Labels`): how long after
//!    a word settled its label came, and with `--words` (`dialogue.py`'s
//!    JSON), the word diarization error rate against the reference's words.
//!
//! `KVAD_THREADS` sets the stream's threads, `NEMOTRON=q8` its precision
//! on the CPU, `NEMOTRON=gpu-f16` (or `gpu-f32`, `gpu-q8`) its blocks on the GPU,
//! and `--alone` stops after the first part.
use kvad::quant::Precision;
use kvad::speech::mel::SAMPLE_RATE;
use kvad::speech::nemotron::{self, Nemotron};
use kvad::speech::score::{self, Protocol, Spoken};
use kvad::speech::speakers::Labels;
use kvad::speech::{audio, Live, Request, Transcriber};
use kvad::weights::Watcher;
use std::time::{Duration, Instant};

type Res<T> = Result<T, Box<dyn std::error::Error>>;

fn load(repo: &str, backend: &str) -> Res<Transcriber> {
    let p = backend.strip_prefix("gpu-").ok_or("a gpu-PRECISION backend")?;
    let (dtype, quant) = match kvad_gpu::model::parse_dtype(p) {
        Some(dt) => (dt, None),
        None => (candle_core::DType::F32, kvad_gpu::model::parse_quant(p).ok_or("gpu-f32, gpu-f16, gpu-bf16, gpu-q8 or gpu-q4")?),
    };
    let device = kvad_gpu::model::pick_device(None)?;
    Transcriber::load_with(repo, &mut |_| {}, &Watcher::none(), &mut |config, files, progress| {
        Ok(Box::new(kvad_gpu::speech::GpuWhisper::load(repo, config, &files.weights, device.clone(), dtype, quant, progress)?))
    })
}

fn spread(mut v: Vec<f64>) -> String {
    if v.is_empty() {
        return "-".into();
    }
    v.sort_by(f64::total_cmp);
    let at = |q: f64| v[((v.len() - 1) as f64 * q).round() as usize];
    format!("{:.0}/{:.0}/{:.0}/{:.0}", at(0.0), at(0.5), at(0.9), at(1.0))
}

fn der(reference: &[score::Turn], probs: &[f32], speakers: usize) -> String {
    let hyp = nemotron::turns(probs, speakers, 0.5);
    let (full, fair) = (score::der(reference, &hyp, Protocol::FULL), score::der(reference, &hyp, Protocol::FAIR));
    format!("DER full {:.1}  fair {:.1}  (confusion {:.1} s)", 100.0 * full.rate(), 100.0 * fair.rate(), full.confusion)
}

fn main() -> Res<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let words_file = args.iter().find_map(|a| a.strip_prefix("--words=")).map(str::to_string);
    let pos: Vec<&String> = args.iter().filter(|a| !a.starts_with("--")).collect();
    let [repo, wav, rttm, rest @ ..] = &pos[..] else {
        return Err("live_speakers WHISPER WAV RTTM [BACKEND] [--words=JSON]".into());
    };
    let backend = rest.first().map(|s| s.as_str()).unwrap_or("gpu-q8");
    let samples = audio::from_wav(&std::fs::read(wav)?)?;
    let reference = score::rttm(&std::fs::read_to_string(rttm)?)?;
    let seconds = samples.len() as f64 / SAMPLE_RATE as f64;
    let asked = std::env::var("NEMOTRON").unwrap_or_default();
    let missing = "Nemotron is not in the cache: kvad pull nvidia/Nemotron-3-Diarization";
    let model = match asked.strip_prefix("gpu-") {
        Some("q8") => kvad_gpu::diarize::cached(candle_core::DType::F32, Some(candle_core::quantized::GgmlDType::Q8_0)).ok_or(missing)??,
        Some(p) => kvad_gpu::diarize::cached(kvad_gpu::model::parse_dtype(p).ok_or("gpu-f32, gpu-f16, gpu-bf16 or gpu-q8")?, None).ok_or(missing)??,
        None => Nemotron::cached(nemotron::REPO, Precision::parse(&asked).unwrap_or(Precision::F32)).ok_or(missing)??,
    };
    let s = model.config.speakers;
    println!("{wav}: {seconds:.1} s, {} reference turns; {}", reference.len(), model.summary());

    // 1. The stream alone.
    let t0 = Instant::now();
    let offline = model.diarize(&samples, &mut |_, _| {});
    println!("\noffline: {:.3} s of work a second of audio   {}", t0.elapsed().as_secs_f64() / seconds, der(&reference, &offline, s));
    println!("\nstream alone, a second pushed at a time (ms a push: min/median/p90/max):");
    let c = &model.config;
    let sizes = [(6, 7, c.stream_fifo, c.stream_update), (13, 7, c.stream_fifo, c.stream_update), (25, 7, c.stream_fifo, c.stream_update), (13, 7, 40, 40), (25, 7, 40, 40), (13, 7, 0, 13)];
    for (chunk, right, fifo, update) in sizes {
        let mut stream = model.stream_sized(chunk, right, fifo, update);
        let (mut probs, mut walls) = (Vec::new(), Vec::new());
        let t0 = Instant::now();
        for second in samples.chunks(SAMPLE_RATE) {
            let t = Instant::now();
            probs.extend(stream.run(&model, second));
            walls.push(1000.0 * t.elapsed().as_secs_f64());
        }
        probs.extend(stream.end(&model));
        let latency = (chunk + right) as f64 * 0.08;
        println!(
            "  chunk {chunk:2} + {right} ({latency:.2} s), FIFO {fifo:3}  {}   {:.3} s/s   {}",
            spread(walls),
            t0.elapsed().as_secs_f64() / seconds,
            der(&reference, &probs, s)
        );
    }

    if args.iter().any(|a| a == "--alone") {
        return Ok(());
    }
    // 2 and 3. Beside live Whisper, played in at real time.
    let tr = load(repo, backend)?;
    println!("\n{}", tr.summary());
    let request = Request { language: Some("no".into()), words: true, ..Request::default() };
    let mut labelled: Vec<(String, kvad::speech::align::Word)> = Vec::new();
    for with in [false, true] {
        let mut live = Live::new(&tr, &request)?;
        let mut labels = Labels::new(&model);
        let (mut whisper, mut stream, mut delays) = (Vec::new(), Vec::new(), Vec::new());
        let mut settled_at: Vec<f64> = Vec::new();
        let mut text = String::new();
        let start = Instant::now();
        let mut pushed = 0;
        for tick in 1.. {
            std::thread::sleep(Duration::from_secs_f64((tick as f64 - start.elapsed().as_secs_f64()).max(0.0)));
            let have = ((start.elapsed().as_secs_f64() * SAMPLE_RATE as f64) as usize).min(samples.len());
            let piece = &samples[pushed..have];
            pushed = have;
            live.push(piece);
            let ended = have == samples.len();
            let (u, d) = std::thread::scope(|sc| {
                let heard = with.then(|| {
                    sc.spawn(|| {
                        let t = Instant::now();
                        labels.hear(&model, piece);
                        1000.0 * t.elapsed().as_secs_f64()
                    })
                });
                let t = Instant::now();
                let u = if ended { live.finish(&tr) } else { live.update(&tr) };
                whisper.push(1000.0 * t.elapsed().as_secs_f64());
                (u, heard.map(|h| h.join().unwrap()))
            });
            let u = u?;
            stream.extend(d);
            text.push_str(&u.settled);
            let now = start.elapsed().as_secs_f64();
            settled_at.extend(u.words.iter().map(|_| now));
            if with {
                labels.settled(u.words);
                let got = labels.labelled(ended);
                delays.extend(got.iter().enumerate().map(|(i, _)| 1000.0 * (now - settled_at[labelled.len() + i])));
                labelled.extend(got);
            }
            if ended {
                break;
            }
        }
        println!(
            "\n{}: Whisper update ms {}   stream ms {}   covered {:.1} of {seconds:.1} s at the end",
            if with { "with the stream" } else { "Whisper alone" },
            spread(whisper),
            spread(stream),
            labels.covered()
        );
        if with {
            let same = delays.iter().filter(|&&d| d < 1.0).count();
            println!("  {} words labelled; {} at the update that settled them; label after settling, ms {}", labelled.len(), same, spread(delays));
        } else {
            println!("  {text}");
        }
    }
    let mut runs: Vec<(String, String)> = Vec::new();
    for (who, w) in &labelled {
        match runs.last_mut() {
            Some((p, t)) if p == who => t.push_str(&w.word),
            _ => runs.push((who.clone(), w.word.clone())),
        }
    }
    println!();
    for (who, t) in &runs {
        println!("  {who}:{t}");
    }
    if let Some(path) = words_file {
        let v = kvad::weights::read_json(std::path::Path::new(&path))?;
        let spoken = |who: &str, text: &str| score::words(text).into_iter().map(|word| Spoken { speaker: who.to_string(), word }).collect::<Vec<_>>();
        let reference: Vec<Spoken> = v.as_array().ok_or("a JSON list of turns")?.iter().flat_map(|e| spoken(e["speaker"].as_str().unwrap_or(""), e["text"].as_str().unwrap_or(""))).collect();
        let hypothesis: Vec<Spoken> = labelled.iter().flat_map(|(who, w)| spoken(who, &w.word)).collect();
        let (r, h): (Vec<&str>, Vec<&str>) = (reference.iter().map(|w| w.word.as_str()).collect(), hypothesis.iter().map(|w| w.word.as_str()).collect());
        println!(
            "\nWER {:.1}   WDER {:.1}   cpWER {:.1}   ({} reference words)",
            100.0 * score::align(&r, &h).0 as f64 / r.len() as f64,
            100.0 * score::wder(&reference, &hypothesis).unwrap_or(f64::NAN),
            100.0 * score::cpwer(&reference, &hypothesis).0 as f64 / r.len() as f64,
            r.len()
        );
    }
    Ok(())
}
