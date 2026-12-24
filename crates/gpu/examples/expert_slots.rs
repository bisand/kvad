//! What a decode token of a streamed mixture costs, experts on the CPU or run
//! by the GPU from the expert cache's slots (`kvad_gpu`'s `slots`).
//!
//! A checkpoint of random weights with Qwen3-30B-A3B's layers, fewer of them,
//! so that it needs no download and a layer costs what the real one's does.
//! Routing over random weights is even, where a real model's is skewed: the
//! hit rate is about the share of the experts the cache holds, so choose that
//! with `KVAD_EXPERT_CACHE` (gigabytes; needed, for a model this small) rather than read it as a prediction.
//!
//!     KVAD_EXPERT_CACHE=8 [KVAD_GPU_EXPERT_SLOTS=0] \
//!       cargo run --release -p kvad-gpu --example expert_slots -- DIR [q8|q4] [all]
//!
//! `DIR` gets the checkpoint, 1.2 GB a layer, the first time. The cache file
//! made from it goes where every other does; `KVAD_QUANT_CACHE` moves that.
use candle_core::{DType, Device};
use kvad::quant::Precision;
use kvad::serde_json;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

const LAYERS: usize = 4;
const E: usize = 2048;
const WIDTH: usize = 768;
const EXPERTS: usize = 128;
const HEADS: usize = 32;
const KV: usize = 4;
const HD: usize = 128;
const VOCAB: usize = 32000;

fn main() -> Res<()> {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let dir = PathBuf::from(argv.first().ok_or("expert_slots DIR [q8|q4] [all]")?);
    let (quant, precision) = match argv.get(1).map(String::as_str) {
        None | Some("q8") => ("q8", Precision::Q8),
        Some("q4") => ("q4", Precision::Q4),
        Some(other) => return Err(format!("no such precision: {other}").into()),
    };
    // Everything on the device, for what is left to gain.
    let host = argv.get(2).map(String::as_str) != Some("all");
    let weights = dir.join("model.safetensors");
    if !weights.exists() {
        std::fs::create_dir_all(&dir)?;
        write(&dir)?;
    }
    let (spec, files, repo) = (kvad::model::Spec::from_json(&dir.join("config.json"))?, [weights], "test/expert-slots");
    let cache = kvad::qcache::path_for(repo, precision);
    if kvad::qcache::Mapped::open(&cache, repo, &files, &spec, precision).ok().flatten().is_none() {
        let ckpt = kvad::weights::Checkpoint::open(&files)?;
        let mut live = kvad::qcache::Live::new(&ckpt, precision);
        std::fs::create_dir_all(cache.parent().ok_or("a cache file has a directory")?)?;
        live.record_to(&cache)?;
        spec.arch.load_from(&live, spec.clone(), &kvad::model::Shard::whole(&spec))?;
        live.finish(repo, &files, &spec)?;
    }
    let quantised = kvad_gpu::model::parse_quant(quant).flatten();
    let mut session =
        kvad_gpu::model::session_at(repo, &files, &spec, DType::F32, quantised, Device::new_metal(0)?, host, &mut |_| {})?;

    let mut v = 7u32;
    let mut token = || {
        v = v.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (v >> 8) % VOCAB as u32
    };
    for _ in 0..600 {
        session.forward(&[token()])?;
    }
    let mut ms = Vec::new();
    // Many short windows: on a machine that is not quiet, the fastest tenth
    // is what repeats from run to run.
    for _ in 0..60 {
        let t = Instant::now();
        for _ in 0..20 {
            session.forward(&[token()])?;
        }
        ms.push(t.elapsed().as_secs_f64() * 50.0);
    }
    ms.sort_by(f64::total_cmp);
    println!(
        "{quant}: {:.2} ms a token, {:.0} us a layer; fastest tenth {:.2} ms, {:.0} us",
        ms[30], ms[30] * 1000.0 / LAYERS as f64, ms[6], ms[6] * 1000.0 / LAYERS as f64,
    );
    Ok(())
}

/// The checkpoint: f16 noise, norms of one.
fn write(dir: &Path) -> Res<()> {
    let config = serde_json::json!({
        "model_type": "qwen3_moe", "num_hidden_layers": LAYERS, "num_attention_heads": HEADS, "num_key_value_heads": KV,
        "hidden_size": E, "head_dim": HD, "intermediate_size": 6144, "moe_intermediate_size": WIDTH, "num_experts": EXPERTS,
        "num_experts_per_tok": 8, "norm_topk_prob": true, "decoder_sparse_step": 1, "mlp_only_layers": [], "vocab_size": VOCAB,
        "max_position_embeddings": 4096, "rms_norm_eps": 1e-6, "rope_theta": 1e6, "tie_word_embeddings": true,
    });
    let mut tensors: Vec<(String, Vec<usize>)> =
        vec![("model.embed_tokens.weight".into(), vec![VOCAB, E]), ("model.norm.weight".into(), vec![E])];
    for l in 0..LAYERS {
        let mut add = |name: &str, shape: &[usize]| tensors.push((format!("model.layers.{l}.{name}.weight"), shape.to_vec()));
        add("input_layernorm", &[E]);
        add("post_attention_layernorm", &[E]);
        add("self_attn.q_proj", &[HEADS * HD, E]);
        add("self_attn.k_proj", &[KV * HD, E]);
        add("self_attn.v_proj", &[KV * HD, E]);
        add("self_attn.o_proj", &[E, HEADS * HD]);
        add("self_attn.q_norm", &[HD]);
        add("self_attn.k_norm", &[HD]);
        add("mlp.gate", &[EXPERTS, E]);
        for x in 0..EXPERTS {
            add(&format!("mlp.experts.{x}.gate_proj"), &[WIDTH, E]);
            add(&format!("mlp.experts.{x}.up_proj"), &[WIDTH, E]);
            add(&format!("mlp.experts.{x}.down_proj"), &[E, WIDTH]);
        }
    }
    let (mut header, mut at) = (serde_json::Map::new(), 0usize);
    for (name, shape) in &tensors {
        let bytes = 2 * shape.iter().product::<usize>();
        header.insert(name.clone(), serde_json::json!({"dtype": "F16", "shape": shape, "data_offsets": [at, at + bytes]}));
        at += bytes;
    }
    let mut header = serde_json::to_vec(&header)?;
    header.resize(header.len().next_multiple_of(8), b' ');
    // Under another name until it is whole: a run cut short must not leave
    // something the next one takes for a checkpoint.
    let part = dir.join("model.part");
    let mut out = std::io::BufWriter::with_capacity(8 << 20, std::fs::File::create(&part)?);
    out.write_all(&(header.len() as u64).to_le_bytes())?;
    out.write_all(&header)?;
    let mut v = 0x9e37_79b9_7f4a_7c15u64;
    for (_, shape) in &tensors {
        let n: usize = shape.iter().product();
        for _ in 0..n.div_ceil(4) {
            v ^= v << 13;
            v ^= v >> 7;
            v ^= v << 17;
            // Four f16s of either sign, 0.008 to 0.03; or four ones.
            let noise = if shape.len() == 1 { 0x3c00_3c00_3c00_3c00 } else { v & 0x87ff_87ff_87ff_87ff | 0x2000_2000_2000_2000 };
            out.write_all(&noise.to_le_bytes())?;
        }
    }
    out.flush()?;
    std::fs::write(dir.join("config.json"), config.to_string())?;
    std::fs::rename(&part, dir.join("model.safetensors"))?;
    Ok(())
}
