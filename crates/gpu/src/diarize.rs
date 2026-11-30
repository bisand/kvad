//! Nemotron-3-Diarization's encoder on the GPU: the 31 blocks of
//! `kvad::speech::nemotron`, in candle, behind its [`Encoder`].
//!
//! Only the blocks move. The spectrogram, the 1024 → 512 embedding, the
//! speaker cache and the head stay on the host, where they are a few
//! hundredths of the work; a run is one upload of the steps and one
//! readback of what they became.
//!
//! The blocks are Whisper's encoder's ([`crate::speech`]'s norms and MLP)
//! with three differences, each as the CPU has it: no bias on the query,
//! key and value; rotary positions on the query and key, restarting at 0
//! every run, `rotate_half` style (`grad::rope`, not `rope_i`); and a run
//! near the end of a recording whose last rows are past it, so its keys
//! are the first `keys` rows only.
//!
//! The residual stream and the norms are f32 whatever the matrices are,
//! as in Whisper's; the matrices are f16 dense, or blocks at q8 with f32
//! between them.

use crate::common::{Loader, Reader};
use crate::image::nn::{Ctx, Linear};
use crate::qcache::Vault;
use crate::speech::{Mlp, Norm};
use candle_core::quantized::GgmlDType;
use candle_core::{DType, Device, Tensor};
use kvad::speech::nemotron::{Config, Encoder, Nemotron, REPO};
use std::path::PathBuf;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

struct Block {
    ln1: Norm,
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    ln2: Norm,
    mlp: Mlp,
}

pub struct GpuNemotron {
    device: Device,
    /// What the arithmetic between the norms is in.
    dtype: DType,
    label: String,
    d: usize,
    heads: usize,
    ln_in: Norm,
    blocks: Vec<Block>,
    ln_out: Norm,
    /// `[longest, head_dim / 2]` each, in `dtype`: the rotary angles of
    /// every position a run can hold.
    cos: Tensor,
    sin: Tensor,
}

/// Nemotron from the cache, its blocks on this machine's GPU at `quant`
/// (or dense in `dtype`): `None` when it is not in the cache. With no
/// Metal, the CPU's: candle's CPU is slower than kvad's own.
///
/// shortcut: the CPU model is loaded whole too, its blocks' 400 MB at f32 idle beside the GPU's; load the CPU side without them when memory matters.
pub fn cached(dtype: DType, quant: Option<GgmlDType>) -> Option<Res<Nemotron>> {
    let cpu = kvad::speech::nemotron::Nemotron::cached(REPO, kvad::quant::Precision::F32)?;
    let weights = kvad::weights::local_file(REPO, "model.safetensors")?;
    Some((|| {
        let cpu = cpu?;
        let device = crate::model::pick_device(None)?;
        if !device.is_metal() {
            return Ok(cpu);
        }
        let gpu = GpuNemotron::load(REPO, &cpu.config, &[weights], device, dtype, quant, &mut |_| {})?;
        Ok(cpu.on(Box::new(gpu)))
    })())
}

impl GpuNemotron {
    pub fn load(repo: &str, c: &Config, paths: &[PathBuf], device: Device, dtype: DType, quant: Option<GgmlDType>, progress: &mut dyn FnMut(&str)) -> Res<GpuNemotron> {
        crate::common::check_block(quant, &[("hidden_size", c.d), ("intermediate_size", c.ffn)])?;
        let dt = if quant.is_some() { DType::F32 } else { dtype };
        let label = crate::common::label(&device, dt, quant);
        let shape = kvad::serde_json::json!({ "component": "nemotron-encoder", "d": c.d, "layers": c.layers });
        let mut vault = Vault::open_as(&format!("{repo}/encoder"), paths, shape, quant, progress);
        let model = {
            // Every projection reads hundreds of rows: the matrix units'.
            let cx = Ctx { ld: Loader::new(quant, device.clone(), &vault).accelerated(), dtype: dt };
            let (r, exact) = (crate::image::open(paths, dt)?, crate::image::open(paths, DType::F32)?);
            let (t, t32) = (r.pp("model.audio_tower"), exact.pp("model.audio_tower"));
            let norm = |r: &Reader<'_>, name: &str| Norm::load(&device, r, name, c.d);
            let blocks = (0..c.layers)
                .map(|i| {
                    let (l, l32) = (t.pp(format!("layers.{i}")), t32.pp(format!("layers.{i}")));
                    let a = l.pp("self_attn");
                    Ok(Block {
                        ln1: norm(&l32, "layer_norm1")?,
                        q: Linear::load(&cx, &a, "q_proj", c.d, c.d, false)?,
                        k: Linear::load(&cx, &a, "k_proj", c.d, c.d, false)?,
                        v: Linear::load(&cx, &a, "v_proj", c.d, c.d, false)?,
                        o: Linear::load(&cx, &a, "o_proj", c.d, c.d, true)?,
                        ln2: norm(&l32, "layer_norm2")?,
                        mlp: Mlp::load(&cx, &l.pp("mlp"), c.d, c.ffn)?,
                    })
                })
                .collect::<Res<Vec<_>>>()?;
            let (cos, sin) = rope(c, &device, dt)?;
            GpuNemotron { ln_in: norm(&t32, "input_layer_norm")?, ln_out: norm(&t32, "layer_norm")?, blocks, cos, sin, d: c.d, heads: c.heads, dtype: dt, label, device: device.clone() }
        };
        vault.finish(progress);
        crate::common::settle(&device)?;
        Ok(model)
    }

    fn run(&self, x: &[f32], keys: usize) -> Res<Vec<f32>> {
        let (d, heads, dt) = (self.d, self.heads, self.dtype);
        let n = x.len() / d;
        let hd = d / heads;
        let (cos, sin) = (self.cos.narrow(0, 0, n)?, self.sin.narrow(0, 0, n)?);
        let split = |t: Tensor| t.reshape((1, n, heads, hd))?.transpose(1, 2)?.contiguous();
        let scale = 1.0 / (hd as f64).sqrt();
        let mut x = self.ln_in.forward(&Tensor::from_slice(x, (1, n, d), &self.device)?, DType::F32)?;
        for b in &self.blocks {
            let h = b.ln1.forward(&x, dt)?;
            let q = crate::grad::rope(&split(b.q.forward_in(&h, dt)?)?, &cos, &sin)?;
            let k = crate::grad::rope(&split(b.k.forward_in(&h, dt)?)?, &cos, &sin)?.narrow(2, 0, keys)?.contiguous()?;
            let v = split(b.v.forward_in(&h, dt)?)?.narrow(2, 0, keys)?.contiguous()?;
            let a = match self.device.is_metal() {
                true => candle_nn::ops::sdpa(&q, &k, &v, None, false, scale as f32, 1.0)?,
                false => crate::image::nn::written_out(&q, &k, &v, scale)?,
            };
            let a = a.transpose(1, 2)?.contiguous()?.reshape((1, n, d))?;
            x = (x + b.o.forward_in(&a, DType::F32)?)?;
            x = (&x + b.mlp.forward(&b.ln2.forward(&x, dt)?, dt)?)?;
        }
        let out = self.ln_out.forward(&x, DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        crate::common::report_failures(&self.device)?;
        Ok(out)
    }
}

impl Encoder for GpuNemotron {
    fn encode(&self, x: &[f32], keys: usize) -> Res<Vec<f32>> {
        crate::common::pooled(|| self.run(x, keys))
    }

    fn label(&self) -> String {
        self.label.clone()
    }
}

/// The rotary table the CPU's `rope` makes, positions `0..longest`: the
/// angle an f32 product, as transformers rounds it.
fn rope(c: &Config, device: &Device, dt: DType) -> Res<(Tensor, Tensor)> {
    let (hd, longest) = (c.d / c.heads, c.cache + c.stream_fifo.max(c.fifo) + 2 * (c.chunk + c.right));
    let half = hd / 2;
    let inv: Vec<f32> = (0..half).map(|j| 1.0 / c.rope_theta.powf((2 * j) as f32 / hd as f32)).collect();
    let angles: Vec<f32> = (0..longest).flat_map(|i| inv.iter().map(move |f| i as f32 * f)).collect();
    let table = |f: fn(f64) -> f64| -> Res<Tensor> {
        let v: Vec<f32> = angles.iter().map(|&a| f(a as f64) as f32).collect();
        Ok(Tensor::from_vec(v, (longest, half), device)?.to_dtype(dt)?)
    };
    Ok((table(f64::cos)?, table(f64::sin)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The GPU's blocks against the CPU's on the same steps: a full run, and
    /// one whose last rows are past the recording. From the cache only;
    /// passed over where the model or Metal is not there.
    #[test]
    fn the_gpu_encoder_agrees_with_the_cpu() {
        let Some(Ok(cpu)) = Nemotron::cached(REPO, kvad::quant::Precision::F32) else { return };
        let Ok(device) = crate::model::pick_device(None) else { return };
        if !device.is_metal() {
            return;
        }
        let weights = kvad::weights::local_file(REPO, "model.safetensors").unwrap();
        let c = cpu.config.clone();
        // Steps from a made-up second of sound, as the stream would embed them.
        let audio: Vec<f32> = (0..16_000 * 30).map(|t| ((t as f32 * 0.031).sin() * (t as f32 * 0.0007).sin()) * 0.3).collect();
        let (features, _) = kvad::speech::nemotron::features(&audio, c.n_mels);
        let steps = cpu.embed(&features);
        let n = 548.min(steps.len() / c.d);
        let x = &steps[..n * c.d];
        for (dtype, quant, most) in [(DType::F32, None, 2e-3), (DType::F16, None, 5e-2), (DType::F32, Some(GgmlDType::Q8_0), 5e-2)] {
            let gpu = GpuNemotron::load(REPO, &c, &[weights.clone()], device.clone(), dtype, quant, &mut |_| {}).unwrap();
            for keys in [n, n - 30] {
                let ours = gpu.encode(x, keys).unwrap();
                let theirs = cpu.encode(x, keys);
                let big = theirs.iter().fold(0f32, |m, v| m.max(v.abs()));
                let gap = ours.iter().zip(&theirs).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
                eprintln!("{}: {keys} keys of {n}: {gap:.2e} of {big:.1}", gpu.label);
                assert!(gap < most * big, "{}: {gap} of {big}", gpu.label);
            }
        }
    }
}
