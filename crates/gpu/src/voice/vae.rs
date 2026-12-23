//! VoxCPM2's audio VAE: 16 kHz sound to latents, and latents to 48 kHz.
//!
//! A latent is 64 numbers for 40 ms. Both halves are stacks of convolutions
//! over time, the encoder's halving time and doubling channels and the
//! decoder's the other way about, with residual units between them: snake
//! (`x + sin²(αx)/α`, an activation that can hold a pitch), a depthwise
//! convolution over seven samples, snake, and a mix of the channels.
//!
//! Every one of them is *causal*: a sample is made from what is at or before
//! it. So sound can be made a stretch at a time, given enough of what came
//! before, and be the same numbers as in one piece; [`BEFORE`] says how much
//! is enough. That bounds the memory: one piece of a minute would hold tens
//! of gigabytes.

use candle_core::{Device, Tensor};
use std::cell::RefCell;
use std::collections::HashSet;
use std::path::Path;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

/// Samples a second out, and samples in a latent out and in.
pub(super) const RATE: usize = 48_000;
pub(super) const HOP: usize = 1920;
const HOP_IN: usize = 640;

const DOWN: [usize; 4] = [2, 5, 8, 8];
const UP: [usize; 6] = [8, 6, 5, 2, 2, 2];
const WIDE_IN: usize = 128;
const WIDE_OUT: usize = 2048;
/// The row of the decoder's rate tables for 48 kHz.
const RATE_ROW: usize = 3;

/// Latents before a stretch that its samples depend on. The decoder's first
/// convolution looks back 6; in the first block, eight samples a latent, the
/// three units look back 6·(1+3+9) = 78 samples, 9.75 latents, and in the
/// next, 48 a latent, 1.6; the rest under 1 together, and each upsampling
/// one sample of its own. The encoder's come to 14.
const BEFORE: usize = 20;
/// Latents made at once, besides those: 2.6 s of sound.
const STRETCH: usize = 64;

/// The tensors of the pickle, by name, and which were asked for.
struct Weights<'a> {
    file: candle_core::pickle::PthTensors,
    device: &'a Device,
    seen: RefCell<HashSet<String>>,
}

impl Weights<'_> {
    fn get(&self, shape: &[usize], name: &str) -> Res<Tensor> {
        self.seen.borrow_mut().insert(name.to_string());
        let t = self.file.get(name)?.ok_or_else(|| format!("the audio VAE has no `{name}`"))?;
        if t.dims() != shape {
            return Err(format!("the audio VAE's `{name}` is {:?}, not {shape:?}", t.dims()).into());
        }
        Ok(t.to_dtype(candle_core::DType::F32)?)
    }

    /// A weight stored as directions and lengths ("weight norm"): `g · v / ‖v‖`,
    /// the length over all axes but the first. On the host.
    fn normed(&self, shape: [usize; 3], name: &str) -> Res<Tensor> {
        let v = self.get(&shape, &format!("{name}.weight_v"))?;
        let g = self.get(&[shape[0], 1, 1], &format!("{name}.weight_g"))?;
        let norm = v.sqr()?.sum_keepdim((1, 2))?.sqrt()?;
        Ok(v.broadcast_mul(&g.broadcast_div(&norm)?)?)
    }

    fn bias(&self, channels: usize, name: &str) -> Res<Tensor> {
        Ok(self.get(&[channels], &format!("{name}.bias"))?.reshape((1, channels, 1))?.to_device(self.device)?)
    }
}

/// A causal convolution, `[out, in, k]`: its padding is all in front.
struct Conv {
    w: Tensor,
    b: Tensor,
    stride: usize,
}

impl Conv {
    fn load(s: &Weights<'_>, name: &str, inp: usize, out: usize, k: usize, stride: usize) -> Res<Conv> {
        Ok(Conv { w: s.normed([out, inp, k], name)?.to_device(s.device)?, b: s.bias(out, name)?, stride })
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let x = x.pad_with_zeros(2, self.w.dim(2)? - self.stride, 0)?;
        x.conv1d(&self.w, 0, self.stride, 1, 1)?.broadcast_add(&self.b)
    }
}

/// A causal convolution of seven samples, `dilation` apart, each channel by
/// a filter of its own.
///
/// Written as its seven products. candle's `groups` runs one convolution a
/// channel, which is 2048 of them.
struct Depthwise {
    taps: Vec<Tensor>,
    b: Tensor,
    dilation: usize,
}

impl Depthwise {
    fn load(s: &Weights<'_>, name: &str, channels: usize, dilation: usize) -> Res<Depthwise> {
        let w = s.normed([channels, 1, 7], name)?;
        let taps = (0..7).map(|i| w.narrow(2, i, 1)?.reshape((1, channels, 1))?.force_contiguous()?.to_device(s.device));
        Ok(Depthwise { taps: taps.collect::<candle_core::Result<_>>()?, b: s.bias(channels, name)?, dilation })
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let n = x.dim(2)?;
        let x = x.pad_with_zeros(2, 6 * self.dilation, 0)?;
        let mut y = self.b.clone();
        for (i, w) in self.taps.iter().enumerate() {
            y = x.narrow(2, i * self.dilation, n)?.broadcast_mul(w)?.broadcast_add(&y)?;
        }
        Ok(y)
    }
}

struct Snake(Tensor);

impl Snake {
    fn load(s: &Weights<'_>, name: &str, channels: usize) -> Res<Snake> {
        Ok(Snake(s.get(&[1, channels, 1], &format!("{name}.alpha"))?.to_device(s.device)?))
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        x + x.broadcast_mul(&self.0)?.sin()?.sqr()?.broadcast_div(&(&self.0 + 1e-9)?)?
    }
}

struct Unit {
    snake1: Snake,
    over_time: Depthwise,
    snake2: Snake,
    mix: Conv,
}

impl Unit {
    fn load(s: &Weights<'_>, name: &str, c: usize, dilation: usize) -> Res<Unit> {
        let at = |i: usize| format!("{name}.block.{i}");
        Ok(Unit {
            snake1: Snake::load(s, &at(0), c)?,
            over_time: Depthwise::load(s, &at(1), c, dilation)?,
            snake2: Snake::load(s, &at(2), c)?,
            mix: Conv::load(s, &at(3), c, c, 1, 1)?,
        })
    }

    /// Three of them, reaching further each.
    fn three(s: &Weights<'_>, name: &str, first: usize, c: usize) -> Res<Vec<Unit>> {
        [1, 3, 9].iter().enumerate().map(|(i, &d)| Unit::load(s, &format!("{name}.block.{}", first + i), c, d)).collect()
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let y = self.over_time.forward(&self.snake1.forward(x)?)?;
        x + self.mix.forward(&self.snake2.forward(&y)?)?
    }
}

struct Down {
    units: Vec<Unit>,
    snake: Snake,
    conv: Conv,
}

struct Up {
    /// What the output's rate does to the channels: times one, plus the other.
    rate: (Tensor, Tensor),
    snake: Snake,
    /// `[in, out, 2·stride]`.
    w: Tensor,
    b: Tensor,
    stride: usize,
    units: Vec<Unit>,
}

pub(super) struct Vae {
    device: Device,
    enter: Conv,
    down: Vec<Down>,
    to_latent: Conv,
    from_latent: (Depthwise, Conv),
    up: Vec<Up>,
    snake: Snake,
    leave: Conv,
    params: usize,
}

impl Vae {
    pub(super) fn load(path: &Path, device: &Device) -> Res<Vae> {
        let file = candle_core::pickle::PthTensors::new(path, Some("state_dict")).map_err(|e| format!("{}: {e}", path.display()))?;
        let s = Weights { file, device, seen: RefCell::default() };
        let enter = Conv::load(&s, "encoder.block.0", 1, WIDE_IN, 7, 1)?;
        let mut c = WIDE_IN;
        let mut down = Vec::new();
        for (i, &stride) in DOWN.iter().enumerate() {
            let name = format!("encoder.block.{}", i + 1);
            down.push(Down {
                units: Unit::three(&s, &name, 0, c)?,
                snake: Snake::load(&s, &format!("{name}.block.3"), c)?,
                conv: Conv::load(&s, &format!("{name}.block.4"), c, 2 * c, 2 * stride, stride)?,
            });
            c *= 2;
        }
        let to_latent = Conv::load(&s, "encoder.fc_mu", c, super::LATENT, 3, 1)?;
        let from_latent = (Depthwise::load(&s, "decoder.model.0", super::LATENT, 1)?, Conv::load(&s, "decoder.model.1", super::LATENT, WIDE_OUT, 1, 1)?);
        let mut c = WIDE_OUT;
        let mut up = Vec::new();
        for (i, &stride) in UP.iter().enumerate() {
            let name = format!("decoder.model.{}", i + 2);
            let rate = |what: &str| -> Res<Tensor> {
                let t = s.get(&[4, c], &format!("decoder.sr_cond_model.{}.{what}_embed.weight", i + 2))?;
                Ok(t.narrow(0, RATE_ROW, 1)?.reshape((1, c, 1))?.force_contiguous()?.to_device(device)?)
            };
            up.push(Up {
                rate: (rate("scale")?, rate("bias")?),
                snake: Snake::load(&s, &format!("{name}.block.0"), c)?,
                w: s.normed([c, c / 2, 2 * stride], &format!("{name}.block.1"))?.to_device(device)?,
                b: s.bias(c / 2, &format!("{name}.block.1"))?,
                stride,
                units: Unit::three(&s, &name, 2, c / 2)?,
            });
            c /= 2;
        }
        let last = 2 + UP.len();
        let snake = Snake::load(&s, &format!("decoder.model.{last}"), c)?;
        let leave = Conv::load(&s, &format!("decoder.model.{}", last + 1), c, 1, 7, 1)?;

        // The spread of the latents is for training; the bins' edges are
        // integers, which the reader passes over, and `RATE_ROW` is them.
        let seen = s.seen.borrow();
        let mut left: Vec<&String> = s.file.tensor_infos().keys().filter(|n| !seen.contains(*n) && !n.starts_with("encoder.fc_logvar.")).collect();
        left.sort();
        if !left.is_empty() {
            return Err(format!("the audio VAE holds {} tensor(s) that are never read, the first `{}`", left.len(), left[0]).into());
        }
        let params = seen.iter().filter_map(|n| s.file.tensor_infos().get(n)).map(|t| t.layout.shape().elem_count()).sum();
        drop(seen);
        Ok(Vae { device: device.clone(), enter, down, to_latent, from_latent, up, snake, leave, params })
    }

    pub(super) fn params(&self) -> usize {
        self.params
    }

    /// 16 kHz sound as patches, `[n, 4, 64]`, made whole ones with silence
    /// before it (`lead`) or after.
    pub(super) fn encode(&self, samples: &[f32], lead: bool) -> Res<Tensor> {
        let whole = samples.len().next_multiple_of(super::PATCH * HOP_IN);
        let mut x = vec![0f32; whole];
        let at = if lead { whole - samples.len() } else { 0 };
        x[at..at + samples.len()].copy_from_slice(samples);
        let made = stretches(whole / HOP_IN, |from, first, to| {
            let x = Tensor::from_slice(&x[from * HOP_IN..to * HOP_IN], (1, 1, (to - from) * HOP_IN), &self.device)?;
            let mut x = self.enter.forward(&x)?;
            for d in &self.down {
                for u in &d.units {
                    x = u.forward(&x)?;
                }
                x = d.conv.forward(&d.snake.forward(&x)?)?;
                crate::common::settle(&self.device)?;
            }
            self.to_latent.forward(&x)?.narrow(2, first - from, to - first)
        })?;
        let latents = Tensor::cat(&made, 2)?.squeeze(0)?.t()?.contiguous()?;
        Ok(latents.reshape(((), super::PATCH, super::LATENT))?)
    }

    /// Patches, `[n, 4, 64]`, as 48 kHz sound.
    pub(super) fn decode(&self, patches: &Tensor) -> Res<Vec<f32>> {
        let n = patches.dim(0)? * super::PATCH;
        let z = patches.reshape((1, n, super::LATENT))?.transpose(1, 2)?.contiguous()?;
        let made = stretches(n, |from, first, to| {
            let mut x = self.from_latent.1.forward(&self.from_latent.0.forward(&z.narrow(2, from, to - from)?.contiguous()?)?)?;
            for u in &self.up {
                x = x.broadcast_mul(&u.rate.0)?.broadcast_add(&u.rate.1)?;
                let len = x.dim(2)? * u.stride;
                // Twice the stride long, so each sample reaches into the
                // next one's; what reaches past the last is cut off.
                let y = u.snake.forward(&x)?.conv_transpose1d(&u.w, 0, 0, u.stride, 1, 1)?;
                x = y.narrow(2, 0, len)?.broadcast_add(&u.b)?;
                for unit in &u.units {
                    x = unit.forward(&x)?;
                }
                // Lets go of what the block made on the way.
                crate::common::settle(&self.device)?;
            }
            let y = self.leave.forward(&self.snake.forward(&x)?)?.tanh()?;
            y.narrow(2, (first - from) * HOP, (to - first) * HOP)?.flatten_all()?.to_vec1::<f32>()
        })?;
        Ok(made.concat())
    }
}

/// `n` latents a stretch at a time: `work` is given where to begin reading,
/// where what it hands back begins, and where both end.
fn stretches<T>(n: usize, mut work: impl FnMut(usize, usize, usize) -> candle_core::Result<T>) -> candle_core::Result<Vec<T>> {
    (0..n)
        .step_by(STRETCH)
        .map(|first| crate::common::pooled(|| work(first.saturating_sub(BEFORE), first, (first + STRETCH).min(n))))
        .collect()
}
