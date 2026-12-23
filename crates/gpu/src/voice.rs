//! VoxCPM2: text to speech on the GPU.
//!
//! `kvad::voice` is what is asked and how it is laid out for the model;
//! this is the network. It is a language model that writes sound, and four
//! transformers of one design take part in every 160 ms of it, a *patch*:
//!
//! 1. The **language model**, 28 blocks, reads the prompt and every patch so
//!    far. Its output is rounded to a grid of nineteen steps a number
//!    ([`Voice::round`]).
//! 2. The **residual model**, 8 blocks, reads that beside each patch's
//!    embedding, and so sees what the rounding took away. It has no
//!    positions of its own: the first model's outputs carry them.
//! 3. The **diffusion transformer**, 12 blocks, turns noise into the next
//!    patch, 4 latents of 64 numbers, under the two models' last outputs
//!    and with the patch before it to join on to. It runs twice a step, with
//!    those outputs and without them, in one batch of two.
//! 4. The **encoder**, 12 blocks, reads the finished patch and makes the row
//!    the first two models read next.
//!
//! A small head on the language model's output says when the text is over.
//! Then the **audio VAE** ([`vae`]) makes 48 kHz sound of the latents.
//!
//! # Precision
//!
//! `docs/voice-plan.md` has the measurements. The VAE is always f32.
//!
//! # The weights
//!
//! The four transformers are safetensors. The VAE is a PyTorch pickle, and a
//! pickle is a program: Python's own reader runs what it says to run. It is
//! read here by `candle_core::pickle`, which has no Python and calls nothing:
//! it walks the pickle's stack machine building names, shapes and offsets as
//! plain data, and keeps those entries that are a tensor and no others.

mod vae;

use crate::common::{linear, KvCache, Loader, Proj, Reader, Stored};
use crate::ffn::Ffn;
use crate::fused;
use crate::image::nn::{noise, stream, timestep_embedding, Ctx, Linear};
use crate::qcache::Vault;
use candle_core::quantized::GgmlDType;
use candle_core::{DType, Device, Tensor};
use kvad::voice::{Files, Part, Progress, Prompt, Resolved, Speaker, Spoken, VoiceRequest};
use kvad::weights::Watcher;
use tokenizers::Tokenizer;
use vae::Vae;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

const EPS: f32 = 1e-5;
/// Width of a head in all four transformers.
const HEAD: usize = 128;
const HEADS: usize = 16;
const KV_HEADS: usize = 2;
/// The language models' width and their MLPs', then the other two's.
const LM: (usize, usize) = (2048, 6144);
const DIT: (usize, usize) = (1024, 4096);
const VOCAB: usize = 73448;
/// Latents in a patch, and numbers in a latent.
const PATCH: usize = 4;
const LATENT: usize = 64;
/// The rounding: its width, and the steps each side of zero.
const GRID: (usize, f64) = (512, 9.0);
/// Rows the model was trained to hold: prompt and patches together.
const MAX_ROWS: usize = 8192;
/// Patches a second.
const PATCH_RATE: f64 = 6.25;
/// The longest answer, in patches, and the most a token of text may take
/// before the model is taken to have lost the thread: the reference's.
const MAX_PATCHES: usize = 4096;
const PATCHES_PER_TOKEN: usize = 6;
/// How often a text that ran away is begun again, as the reference does.
const TRIES: u64 = 4;
/// The patches the model must make before it may stop.
const MIN_PATCHES: usize = 2;
/// How many patches of a continued clip the decoder is given to join on to.
const JOIN: usize = 3;

/// One of the four transformers: pre-norm blocks of grouped-query attention
/// and a gated MLP, as Llama's are.
struct Stack {
    layers: Vec<Layer>,
    norm: Tensor,
    /// Cosines and sines, `[rows, HEAD / 2]`. For the residual model, which
    /// has no positions, a turn of nothing: ones and zeros.
    cos: Tensor,
    sin: Tensor,
    dtype: DType,
}

struct Layer {
    norm1: Tensor,
    /// Queries, keys and values as one matrix.
    qkv: Proj,
    o: Proj,
    norm2: Tensor,
    mlp: Ffn,
}

impl Stack {
    fn load(cx: &Ctx<'_>, r: &Reader<'_>, (d, ffn): (usize, usize), layers: usize, rows: usize, stretch: Option<&[f64]>) -> Res<Stack> {
        let ld = &cx.ld;
        let (q, kv) = (HEADS * HEAD, KV_HEADS * HEAD);
        let layers = (0..layers)
            .map(|i| {
                let l = r.pp(format!("layers.{i}"));
                let attn = l.pp("self_attn");
                Ok(Layer {
                    norm1: cx.get(&l, d, "input_layernorm.weight")?,
                    qkv: ld.proj_cat(&attn, &[("q_proj.weight", q), ("k_proj.weight", kv), ("v_proj.weight", kv)], d, Stored::OutIn)?,
                    o: ld.proj(&attn, "o_proj.weight", d, q, Stored::OutIn)?,
                    norm2: cx.get(&l, d, "post_attention_layernorm.weight")?,
                    mlp: Ffn::load(ld, &l.pp("mlp"), d, ffn)?,
                })
            })
            .collect::<Res<Vec<_>>>()?;
        let half = HEAD / 2;
        let angle = |p: usize, i: usize| stretch.map_or(0.0, |by| p as f64 / by[i] / 10000f64.powf(i as f64 / half as f64));
        let table = |f: fn(f64) -> f64| -> Res<Tensor> {
            let t: Vec<f32> = (0..rows).flat_map(|p| (0..half).map(move |i| f(angle(p, i)) as f32)).collect();
            Ok(Tensor::from_vec(t, (rows, half), &Device::Cpu)?.to_dtype(cx.dtype)?.to_device(cx.device())?)
        };
        Ok(Stack { layers, norm: cx.get(r, d, "norm.weight")?, cos: table(f64::cos)?, sin: table(f64::sin)?, dtype: cx.dtype })
    }

    fn cache(&self) -> Vec<KvCache> {
        self.layers.iter().map(|_| KvCache::new(2)).collect()
    }

    /// `x`, `[rows, d]`, after the rows in `cache`, each row reading itself
    /// and those before it.
    fn ahead(&self, x: &Tensor, cache: &mut [KvCache]) -> candle_core::Result<Tensor> {
        let (m, pos) = (x.dim(0)?, cache[0].len());
        let device = x.device();
        let mask = match m > 1 {
            true => Some(crate::common::causal_mask(m, pos, device, self.dtype)?),
            false => None,
        };
        let (cos, sin) = self.turn(pos, m)?;
        self.run(x, |i, qkv, heads| {
            let (q, k, v) = crate::model::split(qkv, heads, &cos, &sin, &mut cache[i], true, self.dtype, device)?;
            let y = crate::model::attention(&q, &k, &v, mask.as_ref(), 1.0 / (HEAD as f64).sqrt())?;
            y.transpose(1, 2)?.contiguous()?.reshape((m, HEADS * HEAD))
        })
    }

    /// `x`, `[batch, rows, d]`, every row of a batch reading every other.
    fn around(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let (b, m, d) = x.dims3()?;
        let (cos, sin) = self.turn(0, m)?;
        let (cos, sin) = (Tensor::cat(&vec![cos; b], 0)?, Tensor::cat(&vec![sin; b], 0)?);
        let y = self.run(&x.reshape((b * m, d))?, |_, qkv, heads| {
            // The turn is a row's own business, so a batch is turned as one
            // long run of rows whose positions begin again.
            let (q, k, v) = fused::heads(qkv, heads, &cos, &sin)?;
            let apart = |t: &Tensor, h: usize| t.reshape((h, b, m, HEAD))?.transpose(0, 1)?.contiguous();
            let (q, k, v) = (apart(&q, HEADS)?, apart(&k, KV_HEADS)?, apart(&v, KV_HEADS)?);
            let y = attend(&q, &k, &v)?;
            y.transpose(1, 2)?.contiguous()?.reshape((b * m, HEADS * HEAD))
        })?;
        y.reshape((b, m, d))
    }

    fn turn(&self, pos: usize, m: usize) -> candle_core::Result<(Tensor, Tensor)> {
        Ok((self.cos.narrow(0, pos, m)?.contiguous()?, self.sin.narrow(0, pos, m)?.contiguous()?))
    }

    /// The blocks and the norm after them, over flat rows; `attention` is
    /// given a block's number and its merged projection.
    fn run(&self, x: &Tensor, mut attention: impl FnMut(usize, &Tensor, &fused::Heads) -> candle_core::Result<Tensor>) -> candle_core::Result<Tensor> {
        let heads = fused::Heads { n_head: HEADS, n_kv: KV_HEADS, head_dim: HEAD, bias: None, q_norm: None, k_norm: None, eps: EPS };
        let mut x = x.contiguous()?;
        let mut h = crate::grad::rms_norm(&x, &self.layers[0].norm1, EPS)?;
        for (i, l) in self.layers.iter().enumerate() {
            let y = attention(i, &l.qkv.forward(&h)?, &heads)?;
            let (n, sum) = fused::add_rms_norm(&x, &linear(&y, &l.o, None)?, &l.norm2, EPS)?;
            let next = self.layers.get(i + 1).map_or(&self.norm, |l| &l.norm1);
            (h, x) = fused::add_rms_norm(&sum, &l.mlp.forward(&n)?, next, EPS)?;
        }
        Ok(h)
    }

    fn params(&self) -> usize {
        self.layers.iter().map(|l| l.qkv.params() + l.o.params() + l.mlp.params() + l.norm1.elem_count() + l.norm2.elem_count()).sum()
    }

    fn bytes(&self) -> usize {
        self.layers.iter().map(|l| l.qkv.bytes() + l.o.bytes() + l.mlp.bytes()).sum()
    }
}

/// Attention with no mask over a batch, the keys and values with fewer
/// heads than the queries.
fn attend(q: &Tensor, k: &Tensor, v: &Tensor) -> candle_core::Result<Tensor> {
    let scale = 1.0 / (HEAD as f64).sqrt();
    if q.device().is_metal() {
        return candle_nn::ops::sdpa(q, k, v, None, false, scale as f32, 1.0);
    }
    let (b, h, m, _) = q.dims4()?;
    let n = k.dim(1)?;
    // Each key's queries, `HEADS / KV_HEADS` heads of them, as one run.
    let q = q.reshape((b, n, h / n * m, HEAD))?;
    let scores = (q.matmul(&k.transpose(2, 3)?.contiguous()?)? * scale)?;
    crate::grad::softmax_last_dim(&scores)?.matmul(v)?.reshape((b, h, m, HEAD))
}

/// VoxCPM2, loaded.
pub struct Voice {
    tok: Tokenizer,
    device: Device,
    dtype: DType,
    label: String,
    embed: Tensor,
    lm: Stack,
    residual: Stack,
    encoder: Stack,
    encoder_in: Linear,
    encoder_first: Tensor,
    encoder_out: Linear,
    dit: Stack,
    dit_in: Linear,
    dit_cond: Linear,
    dit_out: Linear,
    dit_lm: Linear,
    dit_residual: Linear,
    time: [Linear; 2],
    /// The reference's second timestep, which it always gives zero.
    delta: Tensor,
    grid_in: Linear,
    grid_out: Linear,
    fusion: Linear,
    stop: [Linear; 2],
    vae: Vae,
}

/// A recording under way.
struct Speech {
    lm: Vec<KvCache>,
    residual: Vec<KvCache>,
    /// Both models' last outputs, `[1, 2048]`.
    lm_last: Tensor,
    residual_last: Tensor,
    /// The patch before the next one, `[1, 4, 64]`.
    before: Tensor,
}

/// The dtype the matrices are dense in when they are not quantised.
const DENSE: DType = DType::BF16;

/// A VoxCPM2 from `repo` on this machine's GPU: its matrices at `quant`, or
/// dense in [`DENSE`] without one.
pub fn load(repo: &str, quant: Option<GgmlDType>, progress: &mut dyn FnMut(&str), watch: &Watcher) -> Res<Box<dyn Speaker>> {
    let device = crate::model::pick_device(None)?;
    if !device.is_metal() && !device.is_cuda() {
        return Err("text to speech runs on a GPU, and this machine has none that candle can use".into());
    }
    let files = Files::fetch(repo, watch)?;
    Ok(Box::new(Voice::load(repo, &files, device, DENSE, quant, progress)?))
}

/// What [`load`] will hold in weights, from the sizes of the files: the
/// checkpoint is two bytes a number and a header, and the VAE four.
pub fn weight_bytes(files: &Files, quant: Option<GgmlDType>) -> Option<u64> {
    let size = |p: &std::path::Path| std::fs::metadata(p).ok().map(|m| m.len());
    let numbers = size(&files.weights)? / 2;
    let embed = (VOCAB * LM.0) as u64;
    let lm = match quant {
        // The embedding stays dense, in f16 (see `Voice::load`).
        Some(gd) => (numbers - embed) / gd.block_size() as u64 * gd.type_size() as u64 + embed * 2,
        None => numbers * DENSE.size_in_bytes() as u64,
    };
    Some(lm + size(&files.vae)?)
}

impl Voice {
    fn load(repo: &str, files: &Files, device: Device, dtype: DType, quant: Option<GgmlDType>, progress: &mut dyn FnMut(&str)) -> Res<Voice> {
        let config = kvad::weights::read_json(&files.config)?;
        let stretch = check(&config)?;
        let tok = Tokenizer::from_file(&files.tokenizer).map_err(|e| e.to_string())?;
        // Around blocks the arithmetic is f32, which is what they take.
        let dt = if quant.is_some() { DType::F32 } else { dtype };
        let label = crate::common::label(&device, dt, quant);
        progress(&format!("onto the GPU: {label}"));
        let paths = [files.weights.clone()];
        let mut vault = Vault::open_as(repo, &paths, kvad::serde_json::json!({ "component": "voxcpm2" }), quant, progress);
        let voice = {
            // The two language models read a row at a time, and their
            // blocks want the kernels for that; the other two never do.
            let one = Ctx { ld: Loader::new(quant, device.clone(), &vault), dtype: dt };
            let many = Ctx { ld: Loader::new(quant, device.clone(), &vault).accelerated(), dtype: dt };
            // Small layers, dense whatever the rest are.
            let dense = Ctx { ld: Loader::new(None, device.clone(), &vault), dtype: dt };
            let r = crate::image::open(&paths, dt)?;
            let (d, w) = (LM.0, DIT.0);
            let linear = |r: &Reader<'_>, name: &str, inp: usize, out: usize, bias: bool| Linear::load(&dense, r, name, inp, out, bias);
            let (enc, est) = (r.pp("feat_encoder"), r.pp("feat_decoder.estimator"));
            let count = |v: &kvad::serde_json::Value| v.as_u64().map(|n| n as usize).ok_or("config.json gives no number of layers");
            let narrow = if quant.is_some() { DType::F16 } else { dt };
            let time = |name: &str| -> Res<[Linear; 2]> {
                let t = est.pp(name);
                Ok([linear(&t, "linear_1", w, w, true)?, linear(&t, "linear_2", w, w, true)?])
            };
            let at_zero = timestep_embedding(&[0.0], w, false, 1.0, &device)?.to_dtype(dt)?;
            let voice = Voice {
                embed: r.get((VOCAB, d), "base_lm.embed_tokens.weight")?.to_dtype(narrow)?.to_device(&device)?,
                lm: Stack::load(&one, &r.pp("base_lm"), LM, count(&config["lm_config"]["num_hidden_layers"])?, MAX_ROWS, Some(&stretch))?,
                residual: Stack::load(&one, &r.pp("residual_lm"), LM, count(&config["residual_lm_num_layers"])?, MAX_ROWS, None)?,
                encoder: Stack::load(&many, &enc.pp("encoder"), DIT, count(&config["encoder_config"]["num_layers"])?, 1 + PATCH, Some(&stretch))?,
                encoder_in: linear(&enc, "in_proj", LATENT, w, true)?,
                encoder_first: dense.get(&enc, (1, 1, 1, w), "special_token")?.reshape((1, 1, w))?,
                encoder_out: linear(&r, "enc_to_lm_proj", w, d, true)?,
                dit: Stack::load(&many, &est.pp("decoder"), DIT, count(&config["dit_config"]["num_layers"])?, 3 + 2 * PATCH, Some(&stretch))?,
                dit_in: linear(&est, "in_proj", LATENT, w, true)?,
                dit_cond: linear(&est, "cond_proj", LATENT, w, true)?,
                dit_out: linear(&est, "out_proj", w, LATENT, true)?,
                dit_lm: linear(&r, "lm_to_dit_proj", d, w, true)?,
                dit_residual: linear(&r, "res_to_dit_proj", d, w, true)?,
                time: time("time_mlp")?,
                delta: two(&time("delta_time_mlp")?, &at_zero)?,
                grid_in: linear(&r, "fsq_layer.in_proj", d, GRID.0, true)?,
                grid_out: linear(&r, "fsq_layer.out_proj", GRID.0, d, true)?,
                fusion: linear(&r, "fusion_concat_proj", 2 * d, d, true)?,
                stop: [linear(&r, "stop_proj", d, d, true)?, linear(&r, "stop_head", d, 2, false)?],
                vae: Vae::load(&files.vae, &device)?,
                tok,
                device: device.clone(),
                dtype: dt,
                label,
            };
            let left = crate::common::unread(&paths, &r.seen(), &r.skipped())?;
            if !left.is_empty() {
                return Err(crate::common::unread_error("voxcpm2", &left).into());
            }
            voice
        };
        vault.finish(progress);
        crate::common::settle(&device)?;
        Ok(voice)
    }

    /// To the nearest of the grid's steps, and back up.
    fn round(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let g = (self.grid_in.forward(x)?.tanh()? * GRID.1)?.round()?;
        self.grid_out.forward(&(g / GRID.1)?)
    }

    /// Patches, `[n, 4, 64]`, as the rows the language models read, `[n, 2048]`.
    fn embed_patches(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let n = x.dim(0)?;
        let first = self.encoder_first.broadcast_as((n, 1, DIT.0))?;
        let rows = Tensor::cat(&[&first, &self.encoder_in.forward(&x.to_dtype(self.dtype)?)?], 1)?;
        self.encoder_out.forward(&self.encoder.around(&rows)?.narrow(1, 0, 1)?.squeeze(1)?.contiguous()?)
    }

    /// The prompt through both language models. Also every row of each
    /// one's output, for the tests to look at.
    fn read(&self, prompt: &Prompt, reference: Option<&Tensor>, said: Option<&Tensor>) -> Res<(Speech, [Tensor; 2])> {
        let (mut rows, mut is_sound) = (Vec::new(), Vec::new());
        for part in &prompt.parts {
            let clip = |c: Option<&Tensor>| c.cloned().ok_or("a prompt with a clip, and no clip");
            let sound = match part {
                Part::Tokens(ids) => {
                    let ids = Tensor::new(ids.as_slice(), &self.device)?;
                    rows.push(self.embed.index_select(&ids, 0)?.to_dtype(self.dtype)?);
                    is_sound.resize(is_sound.len() + ids.dim(0)?, 0f32);
                    continue;
                }
                Part::Reference => clip(reference)?,
                Part::Said => clip(said)?,
            };
            rows.push(self.embed_patches(&sound)?);
            is_sound.resize(is_sound.len() + sound.dim(0)?, 1f32);
        }
        let n = is_sound.len();
        if n + MIN_PATCHES >= MAX_ROWS {
            return Err(kvad::image::Refused(format!("the text and the clip are {n} rows of prompt, and the model holds {MAX_ROWS}")).into());
        }
        let rows = Tensor::cat(&rows, 0)?.contiguous()?;
        let sound = Tensor::from_vec(is_sound, (n, 1), &self.device)?.to_dtype(self.dtype)?;
        let (mut lm, mut residual) = (self.lm.cache(), self.residual.cache());
        let out = self.lm.ahead(&rows, &mut lm)?;
        // A row of text goes on as it is, and a row of sound rounded.
        let text = sound.affine(-1.0, 1.0)?;
        let out = (self.round(&out)?.broadcast_mul(&sound)? + out.broadcast_mul(&text)?)?;
        let seen = self.residual.ahead(&self.fusion.forward(&Tensor::cat(&[&out, &rows.broadcast_mul(&sound)?], 1)?)?, &mut residual)?;
        let last = |t: &Tensor| t.narrow(0, n - 1, 1)?.contiguous();
        let before = match said {
            Some(s) => s.narrow(0, s.dim(0)? - 1, 1)?.contiguous()?.to_dtype(self.dtype)?,
            None => Tensor::zeros((1, PATCH, LATENT), self.dtype, &self.device)?,
        };
        Ok((Speech { lm, residual, lm_last: last(&out)?, residual_last: last(&seen)?, before }, [out, seen]))
    }

    /// The next patch, `[1, 4, 64]`, out of `noise`: Euler's method down a
    /// path from noise at time 1 to sound at time 0.
    fn draw(&self, s: &Speech, noise: &Tensor, steps: usize, guidance: f64) -> Res<Tensor> {
        let mu = Tensor::cat(&[&self.dit_lm.forward(&s.lm_last)?, &self.dit_residual.forward(&s.residual_last)?], 0)?.unsqueeze(0)?;
        let mu = Tensor::cat(&[&mu, &mu.zeros_like()?], 0)?;
        let cond = self.dit_cond.forward(&s.before)?;
        let cond = Tensor::cat(&[&cond, &cond], 0)?;
        let times = schedule(steps);
        // The first moves of a long schedule stand still, as in the
        // reference: at the very start the network's answer is worst.
        let still = ((steps + 1) as f64 * 0.04) as usize;
        let still = still.max(1);
        let mut x = noise.to_dtype(self.dtype)?;
        for w in times.windows(2).skip(still) {
            let (t, dt) = (w[0], w[0] - w[1]);
            let time = timestep_embedding(&[t * 1000.0], DIT.0, false, 1.0, &self.device)?.to_dtype(self.dtype)?;
            let time = (two(&self.time, &time)? + &self.delta)?.broadcast_as((2, DIT.0))?.unsqueeze(1)?;
            let now = self.dit_in.forward(&x)?;
            let rows = Tensor::cat(&[&mu, &time, &cond, &Tensor::cat(&[&now, &now], 0)?], 1)?;
            let y = self.dit.around(&rows)?.narrow(1, 3 + PATCH, PATCH)?.contiguous()?;
            // The guidance in f32: it takes the difference of two answers
            // that are nearly the same.
            let y = self.dit_out.forward(&y)?.to_dtype(DType::F32)?;
            let (with, without) = (y.narrow(0, 0, 1)?, y.narrow(0, 1, 1)?);
            // The answer without the text, scaled to lie as near as it can
            // to the one with it ("CFG-zero*"), and past the one with it.
            let scale = ((&with * &without)?.sum_all()? / (without.sqr()?.sum_all()? + 1e-8)?)?;
            let without = without.broadcast_mul(&scale)?;
            let v = (&without + ((with - &without)? * guidance)?)?;
            x = (x - (v * dt)?.to_dtype(self.dtype)?)?;
        }
        Ok(x)
    }

    /// The stop head's two scores for the language model's last output: go
    /// on, and stop.
    fn stop(&self, s: &Speech) -> candle_core::Result<Tensor> {
        self.stop[1].forward(&self.stop[0].forward(&s.lm_last)?.silu()?)
    }

    /// Give `patch` to both language models, as what was just said.
    fn hear(&self, s: &mut Speech, patch: &Tensor) -> candle_core::Result<()> {
        let row = self.embed_patches(patch)?;
        s.lm_last = self.round(&self.lm.ahead(&row, &mut s.lm)?)?;
        s.residual_last = self.residual.ahead(&self.fusion.forward(&Tensor::cat(&[&s.lm_last, &row], 1)?)?, &mut s.residual)?;
        s.before = patch.clone();
        Ok(())
    }

    /// One attempt at the whole text: its patches, and whether the model
    /// ended it.
    fn attempt(&self, req: &Resolved, mut s: Speech, most: usize, attempt: u64, on_frame: &mut dyn FnMut(Progress) -> bool) -> Res<(Vec<Tensor>, bool)> {
        let mut made = Vec::new();
        while made.len() < most {
            let (patch, over) = crate::common::pooled(|| -> Res<_> {
                let draw = attempt * MAX_PATCHES as u64 + made.len() as u64;
                // Drawn channels first, as the latents are laid out in the
                // reference, so that its noise would fit here.
                let z = noise(stream(req.seed, draw), &[1, LATENT, PATCH], &self.device, DType::F32)?.transpose(1, 2)?.contiguous()?;
                let patch = self.draw(&s, &z, req.steps, req.guidance as f64)?;
                let stop = self.stop(&s)?.to_dtype(DType::F32)?;
                self.hear(&mut s, &patch)?;
                let stop = stop.flatten_all()?.to_vec1::<f32>()?;
                crate::common::report_failures(&self.device)?;
                if !stop.iter().all(|v| v.is_finite()) {
                    return Err("the model's numbers went to nothing (NaN)".into());
                }
                Ok((patch, stop[1] > stop[0]))
            })?;
            made.push(patch);
            if !on_frame(Progress { seconds: made.len() as f64 / PATCH_RATE }) {
                return Err("cancelled".into());
            }
            if over && made.len() > MIN_PATCHES + 1 {
                return Ok((made, true));
            }
        }
        Ok((made, false))
    }

    fn params_of_linears(&self) -> impl Iterator<Item = &Linear> {
        [
            &self.encoder_in, &self.encoder_out, &self.dit_in, &self.dit_cond, &self.dit_out, &self.dit_lm, &self.dit_residual, &self.grid_in,
            &self.grid_out, &self.fusion,
        ]
        .into_iter()
        .chain(&self.time)
        .chain(&self.stop)
    }
}

/// Two layers and a SiLU between them.
fn two(l: &[Linear; 2], x: &Tensor) -> candle_core::Result<Tensor> {
    l[1].forward(&l[0].forward(x)?.silu()?)
}

/// The times a patch is drawn at, from 1 to 0: closer together at the noisy
/// end ("sway sampling").
fn schedule(steps: usize) -> Vec<f64> {
    (0..=steps)
        .map(|i| {
            let t = 1.0 - i as f64 / steps as f64;
            t + (std::f64::consts::FRAC_PI_2 * t).cos() - 1.0 + t
        })
        .collect()
}

/// Refuse a config whose shape is not the one written here, and hand back
/// what each frequency of the rotations is divided by ("longrope").
fn check(config: &kvad::serde_json::Value) -> Res<Vec<f64>> {
    if !kvad::voice::is_voice_config(config) {
        return Err("this is not a VoxCPM2: its config.json gives another architecture".into());
    }
    let lm = &config["lm_config"];
    for (what, got, want) in [
        ("lm_config.hidden_size", &lm["hidden_size"], LM.0),
        ("lm_config.intermediate_size", &lm["intermediate_size"], LM.1),
        ("lm_config.num_attention_heads", &lm["num_attention_heads"], HEADS),
        ("lm_config.num_key_value_heads", &lm["num_key_value_heads"], KV_HEADS),
        ("lm_config.vocab_size", &lm["vocab_size"], VOCAB),
        ("encoder_config.hidden_dim", &config["encoder_config"]["hidden_dim"], DIT.0),
        ("dit_config.hidden_dim", &config["dit_config"]["hidden_dim"], DIT.0),
        ("patch_size", &config["patch_size"], PATCH),
        ("feat_dim", &config["feat_dim"], LATENT),
        ("scalar_quantization_latent_dim", &config["scalar_quantization_latent_dim"], GRID.0),
    ] {
        if got.as_u64() != Some(want as u64) {
            return Err(format!("a VoxCPM2 with {what} {got}, where this build runs {want}").into());
        }
    }
    let factors = |name: &str| -> Option<Vec<f64>> { lm["rope_scaling"][name].as_array()?.iter().map(|v| v.as_f64()).collect() };
    if lm["use_mup"].as_bool() != Some(false) || lm["rope_theta"].as_f64() != Some(10000.0) || config["residual_lm_no_rope"].as_bool() != Some(true) {
        return Err("a VoxCPM2 whose language model is scaled or rotated in a way this build does not run".into());
    }
    // One set for prompts up to the length it was trained at and one past
    // it, and the released checkpoint's are the same.
    match (factors("short_factor"), factors("long_factor")) {
        (Some(short), Some(long)) if short == long && short.len() == HEAD / 2 => Ok(short),
        _ => Err("a VoxCPM2 with rotations this build does not run".into()),
    }
}

impl Speaker for Voice {
    fn speak(&mut self, req: &VoiceRequest, on_frame: &mut dyn FnMut(Progress) -> bool) -> Res<Spoken> {
        let start = std::time::Instant::now();
        let req = req.resolved().map_err(|e| kvad::image::Refused(e.to_string()))?;
        let prompt = Prompt::new(&self.tok, &req)?;
        // A clip is made whole patches with silence after it as a voice to
        // speak in, and before it as what was just said, so that the text
        // follows straight on.
        let clip = |lead: bool| -> Res<Option<Tensor>> {
            let Some(c) = &req.clip else { return Ok(None) };
            Ok(Some(crate::common::pooled(|| self.vae.encode(&c.samples, lead))?))
        };
        let reference = clip(false)?;
        let said = match req.clip.as_ref().is_some_and(|c| c.transcript.is_some()) {
            true => clip(true)?,
            false => None,
        };
        let most = (prompt.tokens * PATCHES_PER_TOKEN + 10).min(MAX_PATCHES);
        let runaway = prompt.tokens * PATCHES_PER_TOKEN;
        let mut kept = None;
        for attempt in 0..TRIES {
            let (s, _) = crate::common::pooled(|| self.read(&prompt, reference.as_ref(), said.as_ref()))?;
            let room = MAX_ROWS - s.lm[0].len();
            let (made, over) = self.attempt(&req, s, most.min(room), attempt, on_frame)?;
            let good = over && made.len() < runaway;
            kept = Some((made, good));
            if good {
                break;
            }
        }
        let (made, finished) = kept.ok_or("nothing was said")?;
        // The decoder joins on to the end of the clip, which is then cut off.
        let join = said.map(|s| {
            let n = s.dim(0)?.min(JOIN);
            s.narrow(0, s.dim(0)? - n, n)
        });
        let join = join.transpose()?;
        let skip = join.as_ref().map_or(0, |j| j.dims()[0]) * PATCH * vae::HOP;
        let latents = join.into_iter().map(Ok).chain(made.iter().map(|p| p.to_dtype(DType::F32))).collect::<candle_core::Result<Vec<_>>>()?;
        let mut samples = self.vae.decode(&Tensor::cat(&latents, 0)?)?;
        samples.drain(..skip);
        if !samples.iter().all(|s| s.is_finite()) {
            return Err("the decoder's numbers went to nothing (NaN)".into());
        }
        let audio = kvad::video::Audio { rate: vae::RATE as u32, channels: 1, samples };
        Ok(Spoken { audio, seed: req.seed, finished, secs: start.elapsed().as_secs_f64() })
    }

    fn summary(&self) -> String {
        format!("VoxCPM2, text to speech: {:.2}B parameters, {}", self.params() as f64 / 1e9, self.label)
    }

    fn params(&self) -> usize {
        let stacks = [&self.lm, &self.residual, &self.encoder, &self.dit];
        self.embed.elem_count() + stacks.iter().map(|s| s.params()).sum::<usize>() + self.params_of_linears().map(Linear::params).sum::<usize>() + self.vae.params()
    }

    fn weight_bytes(&self) -> usize {
        let stacks = [&self.lm, &self.residual, &self.encoder, &self.dit];
        self.embed.elem_count() * self.embed.dtype().size_in_bytes()
            + stacks.iter().map(|s| s.bytes()).sum::<usize>()
            + self.params_of_linears().map(Linear::bytes).sum::<usize>()
            + self.vae.params() * 4
    }

    fn backend(&self) -> String {
        self.label.clone()
    }
}

#[cfg(test)]
mod tests;
