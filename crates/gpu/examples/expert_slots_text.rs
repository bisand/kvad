//! A streamed mixture reading one text a token at a time: what a token costs,
//! and how well it was predicted.
//!
//! `expert_slots` times random weights. This takes a real model, and gives
//! both ways of running its experts the same tokens, where two greedy replies
//! part at the first near tie and then time different routing.
//!
//!     KVAD_EXPERT_CACHE=12 [KVAD_GPU_EXPERT_SLOTS=0] cargo run --release -p kvad-gpu \
//!       --example expert_slots_text -- Qwen/Qwen3-30B-A3B [q8|q4] [LOGITS]
//!
//! Needs the model and its CPU cache file. `LOGITS` gets every step's logits
//! as f32s, to compare two runs by.
use candle_core::{DType, Device};
use std::io::Write;
use std::time::Instant;

const PROMPT: usize = 128;
const STEPS: usize = 384;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let repo = argv.first().ok_or("expert_slots_text REPO [q8|q4] [LOGITS]")?;
    let quant = kvad_gpu::model::parse_quant(argv.get(1).map_or("q8", |q| q)).flatten().ok_or("q8 or q4")?;
    let mut dump = argv.get(2).map(std::fs::File::create).transpose()?.map(std::io::BufWriter::new);
    let (id, dev) = (kvad::weights::model_id(repo), Device::new_metal(0)?);
    let mut llm = kvad::runtime::Llm::load_custom(repo, &mut |_| {}, &kvad::weights::Watcher::none(), &mut |files, spec, progress| {
        kvad_gpu::model::session_at(&id, &files.weights, spec, DType::BF16, Some(quant), dev.clone(), true, progress)
    })?;
    let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../README.md"))?;
    let ids = llm.encode(&text)?;
    let ids = ids.get(..PROMPT + STEPS + 1).ok_or("the README is too short")?;

    let mut logits = llm.session.forward(&ids[..PROMPT])?;
    let (mut ms, mut nll, mut top) = (Vec::new(), 0.0f64, 0usize);
    for &next in &ids[PROMPT..PROMPT + STEPS] {
        let most = logits.iter().copied().fold(f32::MIN, f32::max);
        let total: f64 = logits.iter().map(|&x| ((x - most) as f64).exp()).sum();
        nll += total.ln() - (logits[next as usize] - most) as f64;
        top += (logits[next as usize] == most) as usize;
        if let Some(out) = &mut dump {
            for x in &logits {
                out.write_all(&x.to_le_bytes())?;
            }
        }
        let t = Instant::now();
        logits = llm.session.forward(&[next])?;
        ms.push(t.elapsed().as_secs_f64() * 1e3);
    }
    let mean = ms.iter().sum::<f64>() / STEPS as f64;
    ms.sort_by(f64::total_cmp);
    println!(
        "{:.2} tok/s, median {:.1} ms a token; {:.4} nats a token, {top} of {STEPS} predicted",
        1e3 / mean, ms[STEPS / 2], nll / STEPS as f64,
    );
    Ok(())
}
