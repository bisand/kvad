//! Qwen3.5, Qwen3.8 and Qwen3-Next on the GPU: a state per layer, not a cache.
//!
//! Read this next to [`kvad::model::qwen3_5`], which explains what a gated
//! delta net is and why three layers in four have one. The arithmetic is the
//! same; what changes is that the recurrence is written with whole-tensor
//! operations instead of a loop over heads.
//!
//! ```text
//!     S <- S · e^g ;  δ = (v − Sᵀk)·β ;  S <- S + k⊗δ ;  y = Sᵀq
//! ```
//!
//! `S` is `[v_heads, key_dim, value_dim]`, and each token's depends on the
//! last one's. A decode step is the lines above. A prompt is read a chunk at a
//! time, every layer over all of it, and the recurrence with it: written out,
//! the `δ`s of a run of tokens are one triangular system, and
//! [`delta_rule`] solves that with matrix products instead of a loop.
//!
//! The convolution keeps its window as the last `kernel − 1` rows of its
//! input: see [`causal_conv`].

use crate::common::{
    causal_mask, check_block, embedding, label, linear, report_failures, unread, unread_error, Embed, KvCache, kv_store, Loader, Proj, Reader,
    Stored,
};
use crate::ffn::{Ffn, Hosted, Mlp, Moe};
use crate::qcache::Vault;
use candle_core::quantized::GgmlDType;
use candle_core::{DType, Device, Tensor};
use candle_nn::{ops, VarBuilder};
use kvad::model::ffn::{Layout, Router};
use kvad::model::qwen3_5::{Delta, Family, Kind, Streams};
use kvad::model::{Session, Spec};

type Res<T> = Result<T, Box<dyn std::error::Error>>;

/// How a checkpoint spells the delta net's input projections. The mirror of
/// [`kvad::model::qwen3_5`]'s: Qwen3.5 writes four matrices in head order,
/// Qwen3-Next writes two with the heads interleaved.
enum Inputs {
    Split { qkv: Proj, z: Proj, b: Proj, a: Proj },
    Fused { qkvz: Proj, ba: Proj },
}

impl Inputs {
    fn load(ld: &Loader, vb: &Reader<'_>, e: usize, d: &Delta, family: Family) -> Res<Self> {
        let p = |name: &str, out: usize| ld.proj(vb, name, out, e, Stored::OutIn);
        Ok(match family {
            Family::Qwen35 | Family::Exp => Inputs::Split {
                qkv: p("in_proj_qkv.weight", d.conv_dim)?,
                z: p("in_proj_z.weight", d.value_dim)?,
                b: p("in_proj_b.weight", d.n_v_head)?,
                a: p("in_proj_a.weight", d.n_v_head)?,
            },
            Family::Next => Inputs::Fused {
                qkvz: p("in_proj_qkvz.weight", d.key_dim * 2 + d.value_dim * 2)?,
                ba: p("in_proj_ba.weight", d.n_v_head * 2)?,
            },
        })
    }

    /// `(qkv, z, b, a)` for `m` tokens: the convolution's input as
    /// `[m, conv_dim]`, the output gate as `[m, v_heads, v_head]`, and the
    /// write strength and decay as `[m, v_heads]` in f32.
    ///
    /// Qwen3-Next's two matrices are laid out one *key* head at a time, which
    /// is a `[m, n_k_head, stride]` view and four `narrow`s — the reshape the
    /// split spelling has to do by hand falls out of the layout here.
    fn project(&self, h: &Tensor, d: &Delta) -> Res<(Tensor, Tensor, Tensor, Tensor)> {
        let (nv, kh, vh, group) = (d.n_v_head, d.k_head, d.v_head, d.group());
        let m = h.dim(0)?;
        Ok(match self {
            Inputs::Split { qkv, z, b, a } => (
                qkv.forward(h)?,
                z.forward(h)?.reshape((m, nv, vh))?,
                b.forward(h)?.to_dtype(DType::F32)?,
                a.forward(h)?.to_dtype(DType::F32)?,
            ),
            Inputs::Fused { qkvz, ba } => {
                let wide = group * vh;
                let all = qkvz.forward(h)?.reshape((m, d.n_k_head, 2 * kh + 2 * wide))?;
                let part = |at: usize, n: usize| all.narrow(2, at, n)?.contiguous()?.reshape((m, ()));
                let qkv = Tensor::cat(&[part(0, kh)?, part(kh, kh)?, part(2 * kh, wide)?], 1)?;
                let z = part(2 * kh + wide, wide)?.reshape((m, nv, vh))?;

                let all = ba.forward(h)?.reshape((m, d.n_k_head, 2 * group))?;
                let part = |at: usize| all.narrow(2, at, group)?.contiguous()?.reshape((m, nv));
                (qkv, z, part(0)?.to_dtype(DType::F32)?, part(group)?.to_dtype(DType::F32)?)
            }
        })
    }

    fn params(&self) -> usize {
        match self {
            Inputs::Split { qkv, z, b, a } => {
                qkv.params() + z.params() + b.params() + a.params()
            }
            Inputs::Fused { qkvz, ba } => qkvz.params() + ba.params(),
        }
    }

    fn bytes(&self) -> usize {
        match self {
            Inputs::Split { qkv, z, b, a } => qkv.bytes() + z.bytes() + b.bytes() + a.bytes(),
            Inputs::Fused { qkvz, ba } => qkvz.bytes() + ba.bytes(),
        }
    }
}

struct DeltaNet {
    inputs: Inputs,
    /// `[kernel, conv_dim]`, one filter per channel.
    conv: Tensor,
    dt_bias: Tensor,
    /// `-exp(A_log)`, folded once at load: the decay is always used this way
    /// and the exponential does not depend on the token.
    neg_a: Tensor,
    norm: Tensor,
    out: Proj,
}

struct Attn {
    q: Proj,
    k: Proj,
    v: Proj,
    o: Proj,
    q_norm: Tensor,
    k_norm: Tensor,
    indexer: Option<Indexer>,
}

/// Qwen3.8-Flash-Next's block selection; see
/// [`kvad::model::qwen3_5::Streams`] for what it computes.
struct Indexer {
    qk: Proj,
    q_norm: Tensor,
    k_norm: Tensor,
}

/// One hyper-connection: the CPU engine's `Hyper`, as six kernels.
struct Hyper {
    /// `[hc, e]`, with the one folded in.
    norm: Tensor,
    down: Proj,
    up: Proj,
    inject: Option<Proj>,
}

impl Hyper {
    fn load(ld: &Loader, vb: &Reader<'_>, hc: usize, e: usize, low: usize, combine: bool, device: &Device) -> Res<Self> {
        let p = |name: &str, out: usize, inp: usize| ld.proj(vb, name, out, inp, Stored::OutIn);
        Ok(Hyper {
            norm: (vb.get(hc * e, "hc_norm.weight")?.to_dtype(DType::F32)? + 1.0)?.reshape((hc, e))?.to_device(device)?,
            down: p("input_mix_weight_down.weight", low, hc * e)?,
            up: p("input_mix_weight_up.weight", hc * e, low)?,
            inject: if combine { Some(p("block_inject_weight.weight", hc, hc * e)?) } else { None },
        })
    }

    /// `(in, share)`: the sublayer's input `[m, e]`, and each stream's share
    /// of its output, `[m, hc, 1]` (`None` for the last one).
    fn mix(&self, x: &Tensor, eps: f32) -> Res<(Tensor, Option<Tensor>)> {
        let (hc, e) = self.norm.dims2()?;
        let m = x.dim(0)?;
        let n = group_norm(&x.reshape((m, hc, e))?, &self.norm, eps)?;
        let flat = n.reshape((m, hc * e))?;
        let low = ops::silu(&(self.down.forward(&flat)? / hc as f64)?)?;
        let w = ops::sigmoid(&self.up.forward(&low)?)?.reshape((m, hc, e))?;
        let mixed = (w.mul(&n)?.sum(1)? / hc as f64)?;
        let share = match &self.inject {
            None => None,
            Some(p) => Some((ops::sigmoid(&(p.forward(&flat)? / hc as f64)?)? * 2.0)?.reshape((m, hc, 1))?),
        };
        Ok((mixed, share))
    }

    fn params(&self) -> usize {
        self.norm.elem_count() + self.down.params() + self.up.params() + self.inject.as_ref().map_or(0, Proj::params)
    }

    fn bytes(&self) -> usize {
        self.down.bytes() + self.up.bytes() + self.inject.as_ref().map_or(0, Proj::bytes)
    }
}

/// RMSNorm of each of `m` tokens' streams, `x` `[m, hc, e]`, each stream with
/// its own row of `w`; in f32 whatever the activations are.
fn group_norm(x: &Tensor, w: &Tensor, eps: f32) -> candle_core::Result<Tensor> {
    let dtype = x.dtype();
    let x = x.to_dtype(DType::F32)?;
    let r = (x.sqr()?.mean_keepdim(2)? + eps as f64)?.sqrt()?;
    x.broadcast_div(&r)?.broadcast_mul(&w.to_dtype(DType::F32)?)?.to_dtype(dtype)
}

/// `x + share · y` on every stream: `x` `[m, hc × e]`, `y` `[m, e]`,
/// `share` `[m, hc, 1]`.
fn inject(x: &Tensor, y: &Tensor, share: &Tensor) -> candle_core::Result<Tensor> {
    let (m, hc, _) = share.dims3()?;
    let e = y.dim(1)?;
    x.reshape((m, hc, e))?.add(&y.unsqueeze(1)?.broadcast_mul(share)?)?.reshape((m, hc * e))
}

/// A depthwise causal convolution over `m` new rows `[m, channels]`, and the
/// window for the next ones.
///
/// `window` holds the `(kernel − 1) × dilation` rows before these, oldest
/// first, and `filter` is `[kernel, channels]`, its last tap the current row's.
/// So tap `j` of every output is one run of `m` rows, `j × dilation` down.
fn causal_conv(window: &Tensor, new: &Tensor, filter: &Tensor, dilation: usize) -> candle_core::Result<(Tensor, Tensor)> {
    let m = new.dim(0)?;
    let full = Tensor::cat(&[window, new], 0)?;
    let tap = |j: usize| full.narrow(0, j * dilation, m)?.broadcast_mul(&filter.narrow(0, j, 1)?);
    let mut out = tap(0)?;
    for j in 1..filter.dim(0)? {
        out = (out + tap(j)?)?;
    }
    // A copy: a view would keep the whole chunk's input alive.
    let next = full.narrow(0, m, window.dim(0)?)?.force_contiguous()?;
    Ok((out, next))
}

/// Per-layer embeddings; see the CPU engine's `Ple`. The table stays in
/// the checkpoint and its rows are gathered on the host, sixteen of them a
/// token; everything after the gather runs here.
struct Ple {
    table: kvad::weights::Table,
    heads: Vec<(u64, u64)>,
    mult: Vec<u64>,
    key: Proj,
    value: Proj,
    /// `[hc, e]` each, with the one folded in.
    norm_key: Tensor,
    norm_query: Tensor,
    norm_conv: Tensor,
    /// `[kernel, hc × e]`.
    conv: Tensor,
}

/// An n-gram layer's state: the last tokens, nearest first, and the
/// convolution's window `[(kernel − 1) × ngram, hc × e]`, oldest first.
struct PleState {
    history: Vec<u32>,
    window: Tensor,
}

impl Ple {
    #[allow(clippy::too_many_arguments)]
    fn load(
        ld: &Loader,
        vb: &Reader<'_>,
        paths: &[std::path::PathBuf],
        layer: &str,
        st: &Streams,
        nth: usize,
        e: usize,
        device: &Device,
    ) -> Res<Self> {
        let hc = st.hc;
        let table = kvad::weights::Table::open(paths, &format!("{layer}.ple.ple_embedding.ngram_embedding"))?;
        // The table is read in place, and the hash's int64 buffers are
        // derived rather than read: see `Streams::heads`.
        vb.skip_under("ple_embedding.");
        let heads = st.heads(nth);
        if table.cols * heads.len() != st.ple_dim {
            return Err(format!("the n-gram table is {} wide; {} heads want {}", table.cols, heads.len(), st.ple_dim).into());
        }
        let norm = |name: &str| -> Res<Tensor> {
            Ok((vb.get(hc * e, name)?.to_dtype(DType::F32)? + 1.0)?.reshape((hc, e))?.to_device(device)?)
        };
        Ok(Ple {
            table,
            mult: st.multipliers(nth),
            heads,
            key: ld.proj(vb, "key_proj.weight", hc * e, st.ple_dim, Stored::OutIn)?,
            value: ld.proj(vb, "value_proj.weight", e, st.ple_dim, Stored::OutIn)?,
            norm_key: norm("norm_key.weight")?,
            norm_query: norm("norm_query.weight")?,
            norm_conv: norm("norm_conv.weight")?,
            conv: vb.conv(hc * e, st.ple_kernel, "conv1d.weight")?.to_dtype(DType::F32)?.t()?.contiguous()?.to_device(device)?,
        })
    }

    /// What this layer adds to the streams `x` `[m, hc × e]` for `tokens`.
    fn step(&self, st: &Streams, x: &Tensor, tokens: &[u32], state: &mut PleState, eps: f32) -> Res<Tensor> {
        let (hc, e) = self.norm_key.dims2()?;
        let m = tokens.len();
        let width = self.table.cols;
        let mut emb = vec![0.0f32; m * st.ple_dim];
        for (&token, emb) in tokens.iter().zip(emb.chunks_mut(st.ple_dim)) {
            let before = st.before(&state.history);
            state.history.rotate_right(1);
            state.history[0] = token;
            for (row, out) in st.rows(&self.heads, &self.mult, token, &before).into_iter().zip(emb.chunks_mut(width)) {
                self.table.row_into(row as usize, out);
            }
        }
        let dtype = x.dtype();
        let emb = Tensor::from_vec(emb, (m, st.ple_dim), x.device())?.to_dtype(dtype)?;

        let key = group_norm(&self.key.forward(&emb)?.reshape((m, hc, e))?, &self.norm_key, eps)?;
        let value = self.value.forward(&emb)?.unsqueeze(1)?;
        let query = group_norm(&x.reshape((m, hc, e))?, &self.norm_query, eps)?;
        // The gate's signed square root, in f32: `sign(g)·√max(|g|, 1e-6)`.
        let g = (key.to_dtype(DType::F32)?.mul(&query.to_dtype(DType::F32)?)?.sum_keepdim(2)? / (e as f64).sqrt())?;
        let root = g.abs()?.clamp(1e-6, f64::INFINITY)?.sqrt()?.mul(&g.sign()?)?;
        let gated = value.to_dtype(DType::F32)?.broadcast_mul(&ops::sigmoid(&root)?)?; // [m, hc, e]
        let normed = group_norm(&gated, &self.norm_conv, eps)?.reshape((m, hc * e))?;

        let (conved, window) = causal_conv(&state.window, &normed, &self.conv, st.ngram)?;
        state.window = window;
        let out = (gated.reshape((m, hc * e))? + ops::silu(&conved)?)?;
        Ok(out.to_dtype(dtype)?)
    }

    fn params(&self) -> usize {
        self.table.rows * self.table.cols
            + self.key.params()
            + self.value.params()
            + 3 * self.norm_key.elem_count()
            + self.conv.elem_count()
    }
}

impl Indexer {
    /// Which cached positions each of the `m` queries from `pos` on reads, in
    /// order: `None` if every one reads all it can see, which is every query
    /// that sees `budget + ratio − 1` tokens or fewer, and which needs
    /// nothing read back.
    #[allow(clippy::too_many_arguments)]
    fn select(
        &self,
        h: &Tensor,
        keys: &Tensor,
        (heads, dim, budget, ratio): (usize, usize, usize, usize),
        cos: &Tensor,
        sin: &Tensor,
        rope_dim: usize,
        pos: usize,
        eps: f32,
    ) -> Res<Option<Vec<Vec<u32>>>> {
        let m = h.dim(0)?;
        let (blocks, keep) = ((pos + m) / ratio, budget / ratio);
        if blocks <= keep {
            return Ok(None);
        }
        let rope = |t: &Tensor, cos: &Tensor, sin: &Tensor| -> candle_core::Result<Tensor> {
            let rot = crate::grad::rope(&t.narrow(3, 0, rope_dim)?.contiguous()?, cos, sin)?;
            match rope_dim == dim {
                true => Ok(rot),
                false => Tensor::cat(&[rot, t.narrow(3, rope_dim, dim - rope_dim)?.contiguous()?], 3),
            }
        };
        let q = linear(h, &self.qk, None)?.narrow(1, 0, heads * dim)?.contiguous()?.reshape((m, heads, dim))?.to_dtype(DType::F32)?;
        let q = crate::grad::rms_norm(&q, &self.q_norm.to_dtype(DType::F32)?, eps)?;
        let q = rope(
            &q.transpose(0, 1)?.contiguous()?.unsqueeze(0)?,
            &cos.narrow(0, pos, m)?.contiguous()?.to_dtype(DType::F32)?,
            &sin.narrow(0, pos, m)?.contiguous()?.to_dtype(DType::F32)?,
        )?
        .reshape((heads * m, dim))?;

        let pooled = keys.narrow(0, 0, blocks * ratio)?.to_dtype(DType::F32)?.reshape((blocks, ratio, dim))?.mean(1)?;
        let k = crate::grad::rms_norm(&pooled.contiguous()?, &self.k_norm.to_dtype(DType::F32)?, eps)?;
        let starts: Vec<u32> = (0..blocks).map(|b| (b * ratio) as u32).collect();
        let starts = Tensor::from_vec(starts, blocks, keys.device())?;
        let k = rope(
            &k.reshape((1, 1, blocks, dim))?,
            &cos.index_select(&starts, 0)?.to_dtype(DType::F32)?,
            &sin.index_select(&starts, 0)?.to_dtype(DType::F32)?,
        )?
        .reshape((blocks, dim))?;
        let scores = q.matmul(&k.t()?)?.relu()?.reshape((heads, m, blocks))?.sum(0)?.to_vec2::<f32>()?;

        // A block is there for a query once all of it is in the past, so the
        // rows of one pass choose from different numbers of them.
        let picks = scores.iter().enumerate().map(|(i, scores)| {
            let n = pos + i + 1;
            let blocks = n / ratio;
            let mut order: Vec<usize> = (0..blocks).collect();
            if blocks > keep {
                order.select_nth_unstable_by(keep - 1, |&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
                order.truncate(keep);
                order.sort_unstable();
            }
            let chosen = order.iter().flat_map(|&b| (b * ratio) as u32..((b + 1) * ratio) as u32);
            chosen.chain((blocks * ratio) as u32..n as u32).collect()
        });
        Ok(Some(picks.collect()))
    }
}

/// How many tokens [`delta_rule`] takes at once: its triangles are this
/// squared, for every value head.
const SOLVE: usize = 64;

/// The masks [`delta_rule`] needs, `[SOLVE, SOLVE]` each.
struct Triangles {
    /// The identity.
    one: Tensor,
    /// 1 on the diagonal and below it.
    lower: Tensor,
    /// What is below the diagonal, taken apart by the step that solves it:
    /// the lower left quarter of every `2w × 2w` block down the diagonal, for
    /// `w` = 1, 2, 4 and on.
    levels: Vec<Tensor>,
}

impl Triangles {
    fn new(device: &Device) -> candle_core::Result<Self> {
        let mask = |keep: &dyn Fn(usize, usize) -> bool| {
            let m: Vec<f32> = (0..SOLVE * SOLVE).map(|i| f32::from(u8::from(keep(i / SOLVE, i % SOLVE)))).collect();
            Tensor::from_vec(m, (SOLVE, SOLVE), device)
        };
        Ok(Triangles {
            one: mask(&|t, j| t == j)?,
            lower: mask(&|t, j| j <= t)?,
            levels: (0..SOLVE.ilog2())
                .map(|l| mask(&|t, j| t >> (l + 1) == j >> (l + 1) && t >> l == (j >> l) + 1))
                .collect::<candle_core::Result<_>>()?,
        })
    }
}

/// A delta net's recurrence over `m` tokens, `m` at most [`SOLVE`], as matrix
/// products: `(y, S)`, the answers `[v_heads, m, value_dim]` and the state
/// after the last.
///
/// `s` is `[v_heads, key_dim, value_dim]`; `q`, `k` and `v` are
/// `[v_heads, m, ·]`, `beta` and the log of the decay `g` are `[v_heads, m]`;
/// all in f32. One token at a time it is
///
/// ```text
///     S <- S · e^g ;  δ = (v − Sᵀk)·β ;  S <- S + k⊗δ ;  y = Sᵀq
/// ```
///
/// so after token `t` the state is what it started as and every write since,
/// each decayed by the tokens after it. With `G` the running sum of `g`:
///
/// ```text
///     S_t = e^G_t · S_0 + Σ_{j ≤ t} e^(G_t − G_j) · k_j ⊗ δ_j
/// ```
///
/// Put that in `δ_t`'s own line and the `δ`s are the only unknowns, each
/// depending on the ones before it: `(I + L) δ = β (v − e^G · k S_0)`, with
/// `L_tj = β_t · e^(G_t − G_j) · (k_t · k_j)` below the diagonal. Nothing in it
/// is as large as the state, and the system is solved by doubling. Where `X`
/// inverts each `w × w` block on the diagonal, `X − X C X` inverts each
/// `2w × 2w` one, `C` being the quarters of `L` between them: six steps for
/// 64 tokens. A key is a unit vector and `β` and `e^g` are at most 1, so each
/// write only ever shrinks what it reads, and no number in `X` exceeds 1.
fn delta_rule(s: &Tensor, q: &Tensor, k: &Tensor, v: &Tensor, beta: &Tensor, g: &Tensor, tri: &Triangles) -> candle_core::Result<(Tensor, Tensor)> {
    let (nv, m, _) = k.dims3()?;
    let cut = |t: &Tensor| t.narrow(0, 0, m)?.narrow(1, 0, m)?.contiguous();
    let lower = cut(&tri.lower)?;
    // `e^-100` is 0 in f32, and a sum of infinities is not a number.
    let sum = g.clamp(-100.0, 0.0)?.matmul(&lower.t()?.contiguous()?)?;
    let faded = sum.exp()?.reshape((nv, m, 1))?;
    // Above the diagonal the difference is positive and can overflow, and is
    // masked out below: hence the clamp.
    let decay = sum.reshape((nv, m, 1))?.broadcast_sub(&sum.reshape((nv, 1, m))?)?.clamp(f64::NEG_INFINITY, 0.0)?.exp()?;
    let beta = beta.reshape((nv, m, 1))?;
    let kt = k.transpose(1, 2)?;

    let mut delta = (v - k.matmul(s)?.broadcast_mul(&faded)?)?.broadcast_mul(&beta)?;
    if m > 1 {
        let l = k.matmul(&kt)?.mul(&decay)?.broadcast_mul(&beta)?;
        // `X` starts as the identity, so the first step needs no product.
        let mut x = cut(&tri.one)?.broadcast_sub(&l.broadcast_mul(&cut(&tri.levels[0])?)?)?;
        for (level, mask) in tri.levels.iter().enumerate().skip(1) {
            if m > 1 << level {
                x = (&x - x.matmul(&l.broadcast_mul(&cut(mask)?)?)?.matmul(&x)?)?;
            }
        }
        delta = x.matmul(&delta)?;
    }

    let reads = q.matmul(&kt)?.mul(&decay)?.broadcast_mul(&lower)?;
    let y = (q.matmul(s)?.broadcast_mul(&faded)? + reads.matmul(&delta)?)?;
    let writes = k.broadcast_mul(&decay.narrow(1, m - 1, 1)?.transpose(1, 2)?)?;
    let s = (s.broadcast_mul(&faded.narrow(1, m - 1, 1)?)? + writes.transpose(1, 2)?.matmul(&delta)?)?;
    Ok((y, s))
}

enum Mixer {
    Linear(Box<DeltaNet>),
    Full(Box<Attn>),
}

enum Residual {
    Plain { attn_norm: Tensor, mlp_norm: Tensor },
    Hyper { attn: Hyper, mlp: Hyper, ple: Option<Box<Ple>> },
}

struct Block {
    residual: Residual,
    mixer: Mixer,
    mlp: Mlp,
}

/// What one linear layer carries between tokens.
struct State {
    /// `[kernel - 1, conv_dim]`
    conv: Tensor,
    /// `[v_heads, key_head, value_head]`
    s: Tensor,
}

pub struct GpuQwen35 {
    spec: Spec,
    delta: Delta,
    kinds: Vec<Kind>,
    device: Device,
    dtype: DType,
    quant: Option<GgmlDType>,
    embed: Embed,
    head: Proj,
    tied: bool,
    blocks: Vec<Block>,
    final_norm: Tensor,
    cos: Tensor,
    sin: Tensor,
    rope_dim: usize,
    /// Per full-attention layer, `[1, n_kv, seq, head_dim]`.
    kv: Vec<KvCache>,
    /// Per linear layer.
    state: Vec<Option<State>>,
    pos: usize,
    /// Qwen3.8-Flash-Next's additions, and the hyper-connection in front of
    /// the output head; `final_norm` is unused when this is set.
    streams: Option<(Streams, Hyper)>,
    /// Per n-gram layer.
    ple: Vec<Option<PleState>>,
    /// Per attention layer with an indexer: every raw index key, `[seq, dim]`.
    index_keys: Vec<Option<Tensor>>,
    triangles: Triangles,
}

impl GpuQwen35 {
    pub fn load(
        paths: &[std::path::PathBuf],
        spec: Spec,
        dtype: DType,
        quant: Option<GgmlDType>,
        device: Device,
        cache: &Vault,
    ) -> Res<Self> {
        let delta = Delta::read(&spec.config)?;
        let kinds = kvad::model::qwen3_5::layer_kinds(&spec.config, spec.n_layer)?;
        let family = Family::of(&spec);
        // The same two questions the CPU loader asks, asked the same way, so
        // the two backends cannot disagree about which layers route.
        let routed = match Router::count(&spec.config) {
            None => None,
            Some(_) => Some((Router::read(&spec.config)?, Layout::read(&spec.config))),
        };
        let expert = spec.config.num(&["moe_intermediate_size"]).unwrap_or(spec.intermediate);
        let load_dtype = if quant.is_some() { DType::F32 } else { dtype };
        let compute = load_dtype;
        let (e, hd) = (spec.n_embd, spec.head_dim);
        let (qd, kvd) = (spec.n_head * hd, spec.kv_dim());

        let mut widths = vec![
            ("hidden size", e),
            ("MLP width", spec.intermediate),
            ("attention output", qd),
            ("KV width", kvd),
            ("linear key width", delta.key_dim),
            ("linear value width", delta.value_dim),
        ];
        if let Some((_, layout)) = &routed {
            // An expert is far narrower than a dense layer — 512 against 5120
            // on Qwen3-Next — and it is the expert's width the quantiser's
            // block size has to divide.
            widths.push(("expert width", expert));
            let shared = layout.shared.width(expert);
            if shared > 0 {
                widths.push(("shared expert width", shared));
            }
        }
        check_block(quant, &widths)?;

        let load_dev = Device::Cpu;
        // SAFETY: candle memory-maps the checkpoints; they are read-only cache
        // entries that nothing else writes while we hold them.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(paths, load_dtype, &load_dev)? };
        let vb = Reader::new(vb);
        // Qwen3.5 is one level deeper than every other family — its text
        // model is part of a multimodal wrapper — and Qwen3-Next is not.
        let model = match family.prefix() {
            "" => vb.pp("model"),
            _ => vb.pp("model").pp("language_model"),
        };

        let to_dev = |t: Tensor| -> Res<Tensor> { Ok(t.to_device(&device)?) };
        // This family's plain RMSNorm scales by `1 + w`: the stored vector is
        // an offset from one, initialised to zeros, which is Gemma's
        // convention and not the one `ops::rms_norm` implements. Folding the
        // one in at load keeps the hot path the ordinary kernel — and matches
        // what the CPU loader does, so the two cannot drift apart.
        //
        // `linear_attn.norm` is deliberately not read this way: the gated norm
        // in the same checkpoint scales by `w` itself.
        let offset = |t: Tensor| -> Res<Tensor> { Ok((t + 1.0)?.to_device(&device)?) };
        let ld = Loader::new(quant, device.clone(), cache);
        let load_t = |vb: &Reader<'_>, name: &str, out: usize, inp: usize| -> Res<Proj> {
            ld.proj(vb, name, out, inp, Stored::OutIn)
        };

        let streams = Streams::read(&spec.config, &spec)?;
        let low = spec.config.num(&["hc_lowrank"]).unwrap_or(0);

        let mut blocks = Vec::with_capacity(spec.n_layer);
        for (i, kind) in kinds.iter().enumerate() {
            let l = model.pp(format!("layers.{i}"));
            let mlp = l.pp("mlp");
            let indexer = |sa: &Reader<'_>| -> Res<Option<Indexer>> {
                let Some((heads, dim, _, _)) = streams.as_ref().and_then(|s| s.indexer) else { return Ok(None) };
                let ix = sa.pp("indexer");
                Ok(Some(Indexer {
                    qk: load_t(&ix, "index_qk_proj.weight", (heads + 1) * dim, e)?,
                    q_norm: offset(ix.get(dim, "q_layernorm.weight")?)?,
                    k_norm: offset(ix.get(dim, "k_layernorm.weight")?)?,
                }))
            };
            let mixer = match kind {
                Kind::Full => {
                    let sa = l.pp("self_attn");
                    Mixer::Full(Box::new(Attn {
                        // Twice the queries: the second half of each head is
                        // the output gate.
                        q: load_t(&sa, "q_proj.weight", qd * 2, e)?,
                        k: load_t(&sa, "k_proj.weight", kvd, e)?,
                        v: load_t(&sa, "v_proj.weight", kvd, e)?,
                        o: load_t(&sa, "o_proj.weight", e, qd)?,
                        q_norm: offset(sa.get(hd, "q_norm.weight")?)?,
                        k_norm: offset(sa.get(hd, "k_norm.weight")?)?,
                        indexer: indexer(&sa)?,
                    }))
                }
                Kind::Linear => {
                    let la = l.pp("linear_attn");
                    let a_log = la.get(delta.n_v_head, "A_log")?;
                    Mixer::Linear(Box::new(DeltaNet {
                        inputs: Inputs::load(&ld, &la, e, &delta, family)?,
                        conv: to_dev(
                            la.conv(delta.conv_dim, delta.conv, "conv1d.weight")?
                                .to_dtype(compute)?
                                .t()?
                                .contiguous()?,
                        )?,
                        dt_bias: to_dev(la.get(delta.n_v_head, "dt_bias")?.to_dtype(DType::F32)?)?,
                        neg_a: to_dev(a_log.to_dtype(DType::F32)?.exp()?.neg()?)?,
                        norm: to_dev(la.get(delta.v_head, "norm.weight")?)?,
                        out: load_t(&la, "out_proj.weight", e, delta.value_dim)?,
                    }))
                }
            };
            let residual = match &streams {
                None => Residual::Plain {
                    attn_norm: offset(l.get(e, "input_layernorm.weight")?)?,
                    mlp_norm: offset(l.get(e, "post_attention_layernorm.weight")?)?,
                },
                Some(st) => Residual::Hyper {
                    attn: Hyper::load(&ld, &l.pp("attn_hyper_connection"), st.hc, e, low, true, &device)?,
                    mlp: Hyper::load(&ld, &l.pp("mlp_hyper_connection"), st.hc, e, low, true, &device)?,
                    ple: match st.ple_layers.iter().position(|&x| x == i) {
                        None => None,
                        Some(nth) => Some(Box::new(Ple::load(&ld, &l.pp("ple"), paths, &format!("model.{}layers.{i}", family.prefix()), st, nth, e, &device)?)),
                    },
                },
            };
            blocks.push(Block {
                residual,
                mixer,
                mlp: match &routed {
                    Some((router, layout)) if layout.is_moe(i, router.n_experts) => match ld.hosted() {
                        // The CPU engine's name for it: no `model.`, and the
                        // family's own prefix.
                        Some(src) => {
                            let prefix = format!("{}layers.{i}.mlp", family.prefix());
                            Mlp::Hosted(Box::new(Hosted::load(src, &ld, &mlp, &prefix, e, expert, router, layout.shared)?))
                        }
                        None => Mlp::Moe(Box::new(Moe::load(&ld, &mlp, e, expert, router, layout.shared)?)),
                    },
                    _ => Mlp::Dense(Ffn::load(&ld, &mlp, e, spec.intermediate)?),
                },
            });
        }

        // The parts this does not run. Named rather than ignored, so the check
        // below can tell a decision from an omission. Both families ship a
        // multi-token-prediction head; the vision tower is Qwen3.5's alone.
        vb.skip_under("mtp.");
        if family != Family::Next {
            vb.skip_under("model.visual.");
        }

        let (embed, head, tied) = embedding(&ld, &vb, &model, "embed_tokens.weight", &spec)?;
        let (final_norm, streams) = match streams {
            None => (offset(model.get(e, "norm.weight")?)?, None),
            Some(st) => {
                let last = Hyper::load(&ld, &model.pp("hyper_connection_mixer"), st.hc, e, low, false, &device)?;
                (Tensor::zeros(0, compute, &device)?, Some((st, last)))
            }
        };

        let left = unread(paths, &vb.seen(), &vb.skipped())?;
        if !left.is_empty() {
            return Err(unread_error(spec.arch.id(), &left).into());
        }

        // Partial RoPE: only the first `rope_dim` of each head rotates.
        let rope_dim = kvad::model::qwen3_5::rope_dim(&spec);
        let half = rope_dim / 2;
        let inv: Vec<f32> = (0..half)
            .map(|i| 1.0 / spec.rope_theta.powf(2.0 * i as f32 / rope_dim as f32))
            .collect();
        let inv = Tensor::from_vec(inv, (1, half), &device)?;
        let positions: Vec<f32> = (0..spec.n_ctx).map(|p| p as f32).collect();
        let positions = Tensor::from_vec(positions, (spec.n_ctx, 1), &device)?;
        let angles = positions.matmul(&inv)?;
        let cos = angles.cos()?.to_dtype(compute)?;
        let sin = angles.sin()?.to_dtype(compute)?;

        let triangles = Triangles::new(&device)?;
        crate::model::settled(&device)?;

        Ok(GpuQwen35 {
            kv: (0..spec.n_layer).map(|_| KvCache::new(2).stored_as(kv_store(&device, quant))).collect(),
            state: (0..spec.n_layer).map(|_| None).collect(),
            blocks,
            embed,
            head,
            tied,
            final_norm,
            cos,
            sin,
            rope_dim,
            delta,
            kinds,
            device,
            dtype: compute,
            quant,
            pos: 0,
            ple: (0..spec.n_layer).map(|_| None).collect(),
            index_keys: (0..spec.n_layer).map(|_| None).collect(),
            streams,
            spec,
            triangles,
        })
    }

    pub fn device_label(&self) -> String {
        label(&self.device, self.dtype, self.quant)
    }
}

impl GpuQwen35 {
    /// `x / ‖x‖` along the last axis, which the delta rule wants on its
    /// queries and keys so that `Sᵀk` reads the state rather than rescaling it.
    fn l2(x: &Tensor) -> candle_core::Result<Tensor> {
        let norm = x.sqr()?.sum_keepdim(x.rank() - 1)?.sqrt()?.clamp(1e-6, f64::INFINITY)?;
        x.broadcast_div(&norm)
    }

    /// `m` tokens through a gated delta net.
    fn linear_step(&self, net: &DeltaNet, h: &Tensor, layer: usize) -> Res<(Tensor, State)> {
        let d = &self.delta;
        let (nv, kh, vh) = (d.n_v_head, d.k_head, d.v_head);
        let m = h.dim(0)?;

        let (qkv, z, b, a) = net.inputs.project(h, d)?;
        let state = self.state[layer].as_ref().ok_or("linear layer has no state")?;
        let (conved, conv) = causal_conv(&state.conv, &qkv, &net.conv, 1)?;
        let conved = ops::silu(&conved)?.to_dtype(DType::F32)?;

        // Query and key heads are shared: `group` value heads read each one.
        // Everything the rule wants is `[v_heads, m, ·]`.
        let spread = |at: usize| -> candle_core::Result<Tensor> {
            let t = conved.narrow(1, at, d.key_dim)?.contiguous()?.reshape((m, d.n_k_head, 1, kh))?;
            Self::l2(&t)?.expand((m, d.n_k_head, d.group(), kh))?.reshape((m, nv, kh))?.transpose(0, 1)?.contiguous()
        };
        let q = (spread(0)? * (1.0 / (kh as f64).sqrt()))?;
        let k = spread(d.key_dim)?;
        let v = conved.narrow(1, 2 * d.key_dim, d.value_dim)?.contiguous()?.reshape((m, nv, vh))?.transpose(0, 1)?.contiguous()?;

        // `softplus`, and then the decay. Both in f32 whatever the activations
        // are: the reference is explicit that `A` becomes `-inf` in fp16.
        let beta = ops::sigmoid(&b)?.t()?.contiguous()?;
        let sp = (a.broadcast_add(&net.dt_bias)?.exp()? + 1.0)?.log()?;
        let g = sp.broadcast_mul(&net.neg_a)?.t()?.contiguous()?;

        let mut s = state.s.to_dtype(DType::F32)?;
        let mut outs = Vec::with_capacity(m.div_ceil(SOLVE));
        for at in (0..m).step_by(SOLVE) {
            let part = |t: &Tensor| t.narrow(1, at, SOLVE.min(m - at))?.contiguous();
            let (y, after) = delta_rule(&s, &part(&q)?, &part(&k)?, &part(&v)?, &part(&beta)?, &part(&g)?, &self.triangles)?;
            s = after;
            outs.push(y);
        }
        let out = Tensor::cat(&outs, 1)?.transpose(0, 1)?.contiguous()?.to_dtype(self.dtype)?; // [m, nv, vh]

        // The gated norm scales by `w` itself — not by `1 + w`, which is what
        // every *other* norm in this architecture does.
        let out = crate::grad::rms_norm(&out, &net.norm, self.spec.eps)?;
        let gate = match d.sigmoid_gate {
            true => ops::sigmoid(&z)?,
            false => ops::silu(&z)?,
        };
        let out = net.out.forward(&out.mul(&gate)?.reshape((m, d.value_dim))?)?;
        Ok((out, State { conv, s: s.to_dtype(self.dtype)? }))
    }

    /// `m` tokens through a full-attention layer. `mask` is the causal one, and
    /// `None` for one token, which has nothing ahead of it to hide.
    fn full_step(&self, attn: &Attn, h: &Tensor, mask: Option<&Tensor>, cache: &mut KvCache, index_keys: &mut Option<Tensor>) -> Res<Tensor> {
        let spec = &self.spec;
        let (hd, nh, nkv) = (spec.head_dim, spec.n_head, spec.n_kv_head);
        let (pos, m) = (self.pos, h.dim(0)?);

        // `q_proj` is twice as wide as the queries: per head, the query then
        // its output gate.
        let qg = linear(h, &attn.q, None)?.reshape((m, nh, hd * 2))?;
        let q = qg.narrow(2, 0, hd)?.contiguous()?;
        let gate = qg.narrow(2, hd, hd)?.contiguous()?.reshape((m, nh * hd))?;

        let q = crate::grad::rms_norm(&q, &attn.q_norm, spec.eps)?.reshape((1, m, nh, hd))?;
        let k = linear(h, &attn.k, None)?.reshape((1, m, nkv, hd))?;
        let k = crate::grad::rms_norm(&k.contiguous()?, &attn.k_norm, spec.eps)?;
        let v = linear(h, &attn.v, None)?.reshape((1, m, nkv, hd))?;

        // Partial RoPE: the first `rope_dim` of each head rotates, the rest
        // carries no position at all.
        let cos = self.cos.narrow(0, pos, m)?.contiguous()?;
        let sin = self.sin.narrow(0, pos, m)?.contiguous()?;
        let part = |t: &Tensor| -> candle_core::Result<Tensor> {
            let t = t.transpose(1, 2)?.contiguous()?;
            let rot = t.narrow(3, 0, self.rope_dim)?.contiguous()?;
            let rot = crate::grad::rope(&rot, &cos, &sin)?;
            match self.rope_dim == hd {
                true => Ok(rot),
                false => {
                    let pass = t.narrow(3, self.rope_dim, hd - self.rope_dim)?.contiguous()?;
                    Tensor::cat(&[rot, pass], 3)?.contiguous()
                }
            }
        };
        let q = part(&q)?;
        let k = part(&k)?;
        let v = v.transpose(1, 2)?.contiguous()?;

        let (k, v) = cache.push(&k, &v)?;

        // Qwen3.8-Flash-Next: keep these tokens' index keys, and let each
        // attend only to the positions the indexer picks for it once there are
        // more than its budget.
        let index = self.streams.as_ref().and_then(|(s, _)| s.indexer);
        let chosen = match (&attn.indexer, index) {
            (Some(ix), Some(shape)) => {
                let (heads, dim) = (shape.0, shape.1);
                let key = linear(h, &ix.qk, None)?.narrow(1, heads * dim, dim)?.contiguous()?;
                let keys = match index_keys.take() {
                    None => key,
                    Some(past) => Tensor::cat(&[&past, &key], 0)?,
                };
                let chosen = ix.select(h, &keys, shape, &self.cos, &self.sin, self.rope_dim, pos, spec.eps)?;
                *index_keys = Some(keys);
                chosen
            }
            _ => None,
        };

        // `attention` folds the query heads onto their KV head rather than
        // copying the KV head out per query head, and takes the fused kernel
        // where it is trustworthy.
        let scale = 1.0 / (hd as f64).sqrt();
        let out = match chosen {
            None => crate::model::attention(&q, &k, &v, mask, scale)?,
            // One token gathers what it reads, and is spared the rest.
            Some(rows) if m == 1 => {
                let at = Tensor::from_slice(&rows[0], rows[0].len(), &self.device)?;
                let (k, v) = (k.contiguous()?.index_select(&at, 2)?, v.contiguous()?.index_select(&at, 2)?);
                crate::model::attention(&q, &k, &v, None, scale)?
            }
            // Several read different positions, so each has a row of a mask.
            Some(rows) => {
                let total = pos + m;
                let mut mask = vec![f32::NEG_INFINITY; m * total];
                for (row, seen) in mask.chunks_mut(total).zip(&rows) {
                    seen.iter().for_each(|&j| row[j as usize] = 0.0);
                }
                let mask = Tensor::from_vec(mask, (1, 1, m, total), &self.device)?;
                crate::model::attention_picked(&q, &k, &v, &mask, scale)?
            }
        };
        let out = out.transpose(1, 2)?.reshape((m, nh * hd))?;

        // The gate, which is what `attn_output_gate` names.
        let out = out.mul(&ops::sigmoid(&gate)?)?;
        Ok(linear(&out, &attn.o, None)?)
    }
}

impl GpuQwen35 {
    /// Run `tokens` in one pass and return logits for the last one: every
    /// layer takes all of them before the next layer takes any.
    fn run(&mut self, tokens: &[u32]) -> Res<Vec<f32>> {
        let spec = self.spec.clone();
        let m = tokens.len();
        let ids = Tensor::from_slice(tokens, m, &self.device)?;
        let mut x = self.embed.rows(&ids)?.to_dtype(self.dtype)?;

        let mask = (m > 1).then(|| causal_mask(m, self.pos, &self.device, self.dtype)).transpose()?;

        // Every stream starts as the embedding.
        if let Some((st, _)) = &self.streams {
            x = x.repeat((1, st.hc))?;
        }

        for l in 0..self.blocks.len() {
            let (h, share) = match &self.blocks[l].residual {
                Residual::Plain { attn_norm, .. } => (crate::grad::rms_norm(&x, attn_norm, spec.eps)?, None),
                Residual::Hyper { attn, ple, .. } => {
                    if let (Some(ple), Some((st, _))) = (ple, &self.streams) {
                        let state = self.ple[l].as_mut().ok_or("n-gram layer has no state")?;
                        x = (&x + ple.step(st, &x, tokens, state, spec.eps)?)?;
                    }
                    attn.mix(&x, spec.eps)?
                }
            };
            let mixed = match &self.blocks[l].mixer {
                Mixer::Full(attn) => {
                    // Lent out for the step: `full_step` reads the rest
                    // of `self` while it writes this.
                    let mut cache = std::mem::replace(&mut self.kv[l], KvCache::new(2));
                    let mut keys = self.index_keys[l].take();
                    let out = self.full_step(attn, &h, mask.as_ref(), &mut cache, &mut keys);
                    self.kv[l] = cache;
                    self.index_keys[l] = keys;
                    out?
                }
                Mixer::Linear(net) => {
                    let (out, state) = self.linear_step(net, &h, l)?;
                    self.state[l] = Some(state);
                    out
                }
            };
            x = match &share {
                None => (x + mixed)?,
                Some(share) => inject(&x, &mixed, share)?,
            };

            let b = &self.blocks[l];
            let (h, share) = match &b.residual {
                Residual::Plain { mlp_norm, .. } => (crate::grad::rms_norm(&x, mlp_norm, spec.eps)?, None),
                Residual::Hyper { mlp, .. } => mlp.mix(&x, spec.eps)?,
            };
            let out = b.mlp.forward(&h, m, spec.n_embd)?;
            x = match &share {
                None => (x + out)?,
                Some(share) => inject(&x, &out, share)?,
            };
        }
        self.pos += m;

        let x = x.narrow(0, m - 1, 1)?;
        let h = match &self.streams {
            None => crate::grad::rms_norm(&x, &self.final_norm, spec.eps)?,
            Some((_, last)) => last.mix(&x, spec.eps)?.0,
        };
        let logits = self.head.forward(&h)?.to_dtype(DType::F32)?;
        let logits = logits.flatten_all()?.to_vec1::<f32>()?;
        report_failures(&self.device)?;
        Ok(logits)
    }

    /// Start every layer's state from nothing.
    fn reset_state(&mut self) -> Res<()> {
        let d = &self.delta;
        for l in 0..self.blocks.len() {
            self.kv[l].truncate(0);
            self.index_keys[l] = None;
            self.ple[l] = match (&self.blocks[l].residual, &self.streams) {
                (Residual::Hyper { ple: Some(_), .. }, Some((st, _))) => Some(PleState {
                    history: vec![st.eos; st.ngram - 1],
                    window: Tensor::zeros((st.ple_window(), st.hc * self.spec.n_embd), DType::F32, &self.device)?,
                }),
                _ => None,
            };
            self.state[l] = match self.kinds[l] {
                Kind::Full => None,
                Kind::Linear => Some(State {
                    conv: Tensor::zeros(
                        (d.conv - 1, d.conv_dim),
                        self.dtype,
                        &self.device,
                    )?,
                    s: Tensor::zeros(
                        (d.n_v_head, d.k_head, d.v_head),
                        self.dtype,
                        &self.device,
                    )?,
                }),
            };
        }
        self.pos = 0;
        Ok(())
    }

    fn params(&self) -> usize {
        let n = |t: &Tensor| t.elem_count();
        let blocks: usize = self
            .blocks
            .iter()
            .map(|b| {
                let mixer = match &b.mixer {
                    Mixer::Full(a) => {
                        a.q.params()
                            + a.k.params()
                            + a.v.params()
                            + a.o.params()
                            + n(&a.q_norm)
                            + n(&a.k_norm)
                            + a.indexer.as_ref().map_or(0, |i| i.qk.params() + n(&i.q_norm) + n(&i.k_norm))
                    }
                    Mixer::Linear(d) => {
                        d.inputs.params()
                            + n(&d.conv)
                            + n(&d.dt_bias)
                            + n(&d.neg_a)
                            + n(&d.norm)
                            + d.out.params()
                    }
                };
                let residual = match &b.residual {
                    Residual::Plain { attn_norm, mlp_norm } => n(attn_norm) + n(mlp_norm),
                    Residual::Hyper { attn, mlp, ple } => attn.params() + mlp.params() + ple.as_ref().map_or(0, |p| p.params()),
                };
                mixer + b.mlp.params() + residual
            })
            .sum::<usize>()
            + self.streams.as_ref().map_or(0, |(_, h)| h.params());
        let head = match self.spec.tie_embeddings {
            true => 0,
            false => self.head.params(),
        };
        blocks + self.embed.params() + head + n(&self.final_norm)
    }

    fn memory_bytes(&self) -> usize {
        let per = |t: &Tensor| t.elem_count() * t.dtype().size_in_bytes();
        let blocks: usize = self
            .blocks
            .iter()
            .map(|b| {
                let mixer = match &b.mixer {
                    Mixer::Full(a) => {
                        a.q.bytes() + a.k.bytes() + a.v.bytes() + a.o.bytes() + a.indexer.as_ref().map_or(0, |i| i.qk.bytes())
                    }
                    Mixer::Linear(d) => d.inputs.bytes() + per(&d.conv) + d.out.bytes(),
                };
                // The n-gram table is not here: it stays in the checkpoint.
                let residual = match &b.residual {
                    Residual::Plain { .. } => 0,
                    Residual::Hyper { attn, mlp, ple } => {
                        attn.bytes() + mlp.bytes() + ple.as_ref().map_or(0, |p| p.key.bytes() + p.value.bytes())
                    }
                };
                mixer + b.mlp.bytes() + residual
            })
            .sum::<usize>()
            + self.streams.as_ref().map_or(0, |(_, h)| h.bytes());
        let head = if self.tied { 0 } else { self.head.bytes() };
        blocks + self.embed.bytes() + head
    }
}

impl Session for GpuQwen35 {
    fn spec(&self) -> &Spec {
        &self.spec
    }

    fn forward(&mut self, tokens: &[u32]) -> Res<Vec<f32>> {
        if self.pos == 0 {
            self.reset_state()?;
        }
        let mut logits = Vec::new();
        let mut left = tokens;
        while !left.is_empty() {
            let (part, rest) = left.split_at(crate::model::next_pass(left.len()));
            // A pool a call, so a pool a token: see `pooled`.
            logits = crate::common::pooled(|| self.run(part))?;
            left = rest;
        }
        Ok(logits)
    }

    /// As `forward` cuts, which is as the Llama family's does.
    fn prefill_pass(&self, left: usize) -> usize {
        crate::model::next_pass(left)
    }

    fn cached(&self) -> usize {
        self.pos
    }

    /// Rewind, or say that it could not.
    ///
    /// This is the first backend here that ever answers anything but `len`.
    /// Three layers in four hold a recurrent state that has already absorbed
    /// the tokens being dropped, and no subtraction takes them back out — so
    /// a partial rewind clears everything and reports `0`, and the caller
    /// re-prefills from the start. See
    /// [`kvad::model::KvCache::truncate`], which is where this engine's
    /// answer to that is recorded, and the CPU side of the same decision.
    fn truncate(&mut self, len: usize) -> Res<usize> {
        if len >= self.pos {
            return Ok(self.pos);
        }
        self.reset_state()?;
        Ok(0)
    }

    fn label(&self) -> String {
        self.device_label()
    }

    fn param_count(&self) -> usize {
        self.params()
    }

    fn kv_number_bytes(&self) -> usize {
        self.kv.first().map_or(self.dtype.size_in_bytes(), |c| c.number_bytes(self.dtype))
    }

    /// Read off a state when there is one, and otherwise what `reset_state`
    /// will make: the compute dtype.
    fn state_number_bytes(&self) -> usize {
        let held = self.state.iter().flatten().next();
        held.map_or(self.dtype.size_in_bytes(), |s| s.s.dtype().size_in_bytes())
    }

    fn weight_bytes(&self) -> usize {
        self.memory_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kvad::model::{Json, Transformer};
    use kvad::serde_json;
    use std::collections::HashMap;

    /// A model small enough to build from random numbers, with both kinds of
    /// layer and every width a multiple of 32 so the quantisers will take it.
    ///
    /// `Next` is the same mixer with its inputs fused one key head at a time,
    /// a mixture instead of an MLP, and its decoder where every Llama keeps
    /// one. `Exp` has the mixture, four streams, an n-gram layer and an
    /// indexer that is over its budget from the tenth token. `tag` because
    /// these tests run in parallel and would otherwise delete each other's
    /// checkpoints.
    fn tiny_of(family: Family, tag: &str) -> (Spec, std::path::PathBuf) {
        let (next, exp) = (family == Family::Next, family == Family::Exp);
        let (e, hd, nh, nkv) = (64usize, 32usize, 4usize, 2usize);
        let (nk, nv, kh, vh, conv) = (2usize, 4usize, 32usize, 32usize, 4usize);
        // Five, so that the fourth, the one that attends, is not the last:
        // what it gives every token but the final one would go unread.
        let (n_layer, vocab, inter) = (5usize, 64usize, 128usize);
        let (n_experts, top_k, expert, shared) = (8usize, 2usize, 32usize, 32usize);
        let (key_dim, value_dim) = (nk * kh, nv * vh);
        let conv_dim = key_dim * 2 + value_dim;
        let kinds: Vec<&str> = (0..n_layer)
            .map(|i| if (i + 1) % 4 == 0 { "full_attention" } else { "linear_attention" })
            .collect();

        let mut config = match next {
            true => serde_json::json!({
                "model_type": "qwen3_next",
                "num_hidden_layers": n_layer,
                "num_attention_heads": nh,
                "num_key_value_heads": nkv,
                "head_dim": hd,
                "hidden_size": e,
                "intermediate_size": inter,
                "vocab_size": vocab,
                "max_position_embeddings": 256,
                "rms_norm_eps": 1e-6,
                "rope_theta": 1000000.0,
                "partial_rotary_factor": 0.5,
                "tie_word_embeddings": false,
                "full_attention_interval": 4,
                "linear_num_key_heads": nk,
                "linear_num_value_heads": nv,
                "linear_key_head_dim": kh,
                "linear_value_head_dim": vh,
                "linear_conv_kernel_dim": conv,
                "num_experts": n_experts,
                "num_experts_per_tok": top_k,
                "moe_intermediate_size": expert,
                "shared_expert_intermediate_size": shared,
                "norm_topk_prob": true,
                "decoder_sparse_step": 1,
                "mlp_only_layers": [],
            }),
            false => serde_json::json!({
                "model_type": "qwen3_5",
                "text_config": {
                    "num_hidden_layers": n_layer,
                    "num_attention_heads": nh,
                    "num_key_value_heads": nkv,
                    "head_dim": hd,
                    "hidden_size": e,
                    "intermediate_size": inter,
                    "vocab_size": vocab,
                    "max_position_embeddings": 256,
                    "rms_norm_eps": 1e-6,
                    "tie_word_embeddings": false,
                    "layer_types": kinds,
                    "linear_num_key_heads": nk,
                    "linear_num_value_heads": nv,
                    "linear_key_head_dim": kh,
                    "linear_value_head_dim": vh,
                    "linear_conv_kernel_dim": conv,
                    "rope_parameters": {
                        "rope_type": "default",
                        "rope_theta": 1000000.0,
                        "partial_rotary_factor": 0.5,
                    },
                },
            }),
        };
        let (hc, low, ple_dim, index_heads, index_dim) = (4usize, 32usize, 64usize, 2usize, 32usize);
        if exp {
            config["model_type"] = "qwen4_moe".into();
            let more = serde_json::json!({
                "num_experts": n_experts,
                "num_experts_per_tok": top_k,
                "moe_intermediate_size": expert,
                "shared_expert_intermediate_size": shared,
                "norm_topk_prob": true,
                "hc_count": hc,
                "hc_lowrank": low,
                "ple_layer_ids": [2],
                "ple_embed_dim": ple_dim,
                "ngram_vocab_size_base": 50,
                "eos_token_id": 5,
                "indexer_n_heads": index_heads,
                "indexer_kv_heads": 1,
                "indexer_head_dim": index_dim,
                "indexer_budget": 8,
                "indexer_compress_ratio": 2,
            });
            config["text_config"].as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        }
        let spec = Spec::from_config(Json::new(config)).unwrap();

        let d = Device::Cpu;
        let rand = |r: usize, c: usize| Tensor::randn(0f32, 0.05f32, (r, c), &d).unwrap();
        let vec1 = |n: usize| Tensor::randn(0f32, 0.05f32, n, &d).unwrap();
        let root = match next {
            true => "model",
            false => "model.language_model",
        };

        let mut t: HashMap<String, Tensor> = HashMap::new();
        t.insert(format!("{root}.embed_tokens.weight"), rand(vocab, e));
        t.insert("lm_head.weight".into(), rand(vocab, e));
        let hyper = |t: &mut HashMap<String, Tensor>, p: String, combine: bool| {
            t.insert(format!("{p}.hc_norm.weight"), vec1(hc * e));
            t.insert(format!("{p}.input_mix_weight_down.weight"), rand(low, hc * e));
            t.insert(format!("{p}.input_mix_weight_up.weight"), rand(hc * e, low));
            if combine {
                t.insert(format!("{p}.block_inject_weight.weight"), rand(hc, hc * e));
            }
        };
        match exp {
            true => hyper(&mut t, format!("{root}.hyper_connection_mixer"), false),
            false => _ = t.insert(format!("{root}.norm.weight"), vec1(e)),
        }
        for (i, kind) in kinds.iter().enumerate() {
            let p = format!("{root}.layers.{i}");
            match exp {
                true => {
                    hyper(&mut t, format!("{p}.attn_hyper_connection"), true);
                    hyper(&mut t, format!("{p}.mlp_hyper_connection"), true);
                }
                false => {
                    t.insert(format!("{p}.input_layernorm.weight"), vec1(e));
                    t.insert(format!("{p}.post_attention_layernorm.weight"), vec1(e));
                }
            }
            if exp && i == 1 {
                let st = Streams::read(&spec.config, &spec).unwrap().unwrap();
                let (heads, ple) = (st.heads(0), format!("{p}.ple"));
                let rows = heads.iter().map(|h| h.0 as usize).sum();
                let table = Tensor::randn(0f32, 1f32, (rows, ple_dim / heads.len()), &d).unwrap();
                t.insert(format!("{ple}.ple_embedding.ngram_embedding.weight"), table);
                t.insert(format!("{ple}.key_proj.weight"), rand(hc * e, ple_dim));
                t.insert(format!("{ple}.value_proj.weight"), rand(e, ple_dim));
                t.insert(format!("{ple}.conv1d.weight"), Tensor::randn(0f32, 0.5f32, (hc * e, st.ple_kernel), &d).unwrap());
                for norm in ["norm_key", "norm_query", "norm_conv"] {
                    t.insert(format!("{ple}.{norm}.weight"), vec1(hc * e));
                }
            }
            match next || exp {
                false => {
                    t.insert(format!("{p}.mlp.gate_proj.weight"), rand(inter, e));
                    t.insert(format!("{p}.mlp.up_proj.weight"), rand(inter, e));
                    t.insert(format!("{p}.mlp.down_proj.weight"), rand(e, inter));
                }
                true => {
                    t.insert(format!("{p}.mlp.gate.weight"), rand(n_experts, e));
                    for x in 0..n_experts {
                        let m = format!("{p}.mlp.experts.{x}");
                        t.insert(format!("{m}.gate_proj.weight"), rand(expert, e));
                        t.insert(format!("{m}.up_proj.weight"), rand(expert, e));
                        t.insert(format!("{m}.down_proj.weight"), rand(e, expert));
                    }
                    let m = format!("{p}.mlp.shared_expert");
                    t.insert(format!("{m}.gate_proj.weight"), rand(shared, e));
                    t.insert(format!("{m}.up_proj.weight"), rand(shared, e));
                    t.insert(format!("{m}.down_proj.weight"), rand(e, shared));
                    t.insert(format!("{p}.mlp.shared_expert_gate.weight"), rand(1, e));
                }
            }
            match *kind {
                "full_attention" => {
                    let q = format!("{p}.self_attn");
                    t.insert(format!("{q}.q_proj.weight"), rand(nh * hd * 2, e));
                    t.insert(format!("{q}.k_proj.weight"), rand(nkv * hd, e));
                    t.insert(format!("{q}.v_proj.weight"), rand(nkv * hd, e));
                    t.insert(format!("{q}.o_proj.weight"), rand(e, nh * hd));
                    t.insert(format!("{q}.q_norm.weight"), vec1(hd));
                    t.insert(format!("{q}.k_norm.weight"), vec1(hd));
                    if exp {
                        t.insert(format!("{q}.indexer.index_qk_proj.weight"), rand((index_heads + 1) * index_dim, e));
                        t.insert(format!("{q}.indexer.q_layernorm.weight"), vec1(index_dim));
                        t.insert(format!("{q}.indexer.k_layernorm.weight"), vec1(index_dim));
                    }
                }
                _ => {
                    let q = format!("{p}.linear_attn");
                    match next {
                        true => {
                            t.insert(
                                format!("{q}.in_proj_qkvz.weight"),
                                rand(key_dim * 2 + value_dim * 2, e),
                            );
                            t.insert(format!("{q}.in_proj_ba.weight"), rand(nv * 2, e));
                        }
                        false => {
                            t.insert(format!("{q}.in_proj_qkv.weight"), rand(conv_dim, e));
                            t.insert(format!("{q}.in_proj_z.weight"), rand(value_dim, e));
                            t.insert(format!("{q}.in_proj_b.weight"), rand(nv, e));
                            t.insert(format!("{q}.in_proj_a.weight"), rand(nv, e));
                        }
                    }
                    t.insert(format!("{q}.conv1d.weight"), rand(conv_dim, conv));
                    // A state that fades by a twentieth a token, as a
                    // trained one does, and not by half.
                    t.insert(format!("{q}.dt_bias"), (vec1(nv) - 3.0).unwrap());
                    t.insert(format!("{q}.A_log"), vec1(nv));
                    t.insert(format!("{q}.norm.weight"), Tensor::ones(vh, DType::F32, &d).unwrap());
                    t.insert(format!("{q}.out_proj.weight"), rand(e, value_dim));
                }
            }
        }

        let path = std::env::temp_dir()
            .join(format!("gpu-q35-{}-{tag}.safetensors", std::process::id()));
        candle_core::safetensors::save(&t, &path).unwrap();
        (spec, path)
    }

    fn tiny(tag: &str) -> (Spec, std::path::PathBuf) {
        tiny_of(Family::Qwen35, tag)
    }

    /// The same widths, run against the CPU engine on every device there is.
    fn both_backends_agree(spec: &Spec, path: &std::path::Path, what: &str) {
        let tokens = [3u32, 17, 8, 31, 4, 5, 9, 61, 22, 40, 2, 33, 12, 7];
        let mut cache = kvad::model::KvCache::new(spec);
        let ckpt = kvad::weights::Checkpoint::open(std::slice::from_ref(&path.to_path_buf()))
            .unwrap();
        let src = kvad::qcache::Live::new(&ckpt, kvad::quant::Precision::F32);
        let ours = kvad::model::qwen3_5::Model::load(&src, spec.clone())
            .unwrap()
            .forward_batch(&tokens, &mut cache);

        let devices = match Device::new_metal(0) {
            Ok(gpu) => vec![("cpu device", Device::Cpu), ("metal", gpu)],
            Err(_) => vec![("cpu device", Device::Cpu)],
        };
        for (where_, dev) in devices {
            let mut gpu = GpuQwen35::load(
                std::slice::from_ref(&path.to_path_buf()),
                spec.clone(),
                DType::F32,
                None,
                dev,
                &Vault::off(),
            )
            .unwrap();
            let theirs = gpu.forward(&tokens).unwrap();
            assert_eq!(theirs.len(), ours.len(), "on {where_}");
            let worst = theirs.iter().zip(&ours).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(worst < 1e-3, "{what} on {where_} differs from the CPU engine by {worst}");
        }
    }

    /// The gated delta net on this backend against the hand-written one.
    ///
    /// Both in f32, so what is left is the order the sums happen in. The two
    /// implementations share the layer layout and nothing else: the
    /// recurrence is a loop over heads there and six broadcasts here, and a
    /// disagreement means one of them is running a different model.
    #[test]
    fn the_hybrid_agrees_with_the_cpu_engine() {
        let (spec, path) = tiny("agree");
        both_backends_agree(&spec, &path, "the hybrid");
        std::fs::remove_file(&path).unwrap();
    }

    /// Qwen3-Next's spelling of the same mixer, with a mixture behind it.
    ///
    /// The fused input projections are four `narrow`s here and a loop of
    /// `copy_from_slice` on the CPU, and the router runs on the host in both —
    /// so a disagreement is in the deinterleaving, which is the one thing this
    /// family adds that is easy to get silently backwards.
    #[test]
    fn the_next_spelling_agrees_with_the_cpu_engine() {
        let (spec, path) = tiny_of(Family::Next, "next");
        both_backends_agree(&spec, &path, "Qwen3-Next");
        std::fs::remove_file(&path).unwrap();
    }

    /// Qwen4's streams, n-grams and block selection, over a prompt long
    /// enough to be past the indexer's budget.
    #[test]
    fn qwen4_agrees_with_the_cpu_engine() {
        let (spec, path) = tiny_of(Family::Exp, "exp");
        both_backends_agree(&spec, &path, "Qwen4");
        std::fs::remove_file(&path).unwrap();
    }

    /// How a prompt is cut into passes is nobody's business but the clock's.
    ///
    /// A token at a time is the recurrence as it is written, one query with
    /// nothing to mask and the indexer's picks gathered; a pass of several is
    /// [`delta_rule`]'s triangles, a causal mask or one row of a mask a
    /// query, and rows grouped by expert. The cuts are the widths where one of
    /// those changes hands: Metal's attention kernel takes 32s and no
    /// other width, and a solve is 64 tokens. Then one more token, which reads
    /// what the passes left behind.
    #[test]
    fn a_prompt_reads_the_same_however_it_is_cut() {
        let tokens: Vec<u32> = (0..151u32).map(|i| (i * i * 7 + i * 13 + 3) % 64).collect();
        assert!(tokens[..150].contains(&5), "no EOS for an n-gram to stop at");
        let (last, prompt) = tokens.split_last().unwrap();
        let mut devices = vec![Device::Cpu];
        if let Ok(m) = Device::new_metal(0) {
            devices.push(m);
        }
        for family in [Family::Qwen35, Family::Next, Family::Exp] {
            let (spec, path) = tiny_of(family, &format!("cut-{family:?}"));
            for dev in &devices {
                let mut gpu =
                    GpuQwen35::load(std::slice::from_ref(&path), spec.clone(), DType::F32, None, dev.clone(), &Vault::off()).unwrap();
                let mut read = |cuts: &[usize]| {
                    assert_eq!(cuts.iter().sum::<usize>(), prompt.len());
                    gpu.reset_state().unwrap();
                    let (mut at, mut logits) = (0, Vec::new());
                    for &m in cuts {
                        logits = gpu.run(&prompt[at..at + m]).unwrap();
                        at += m;
                    }
                    (logits, gpu.run(&[*last]).unwrap())
                };
                let want = read(&[1; 150]);
                for cuts in [&[150][..], &[22, 128], &[64, 64, 22], &[1, 2, 3, 31, 32, 33, 48], &[7, 1, 65, 77]] {
                    let got = read(cuts);
                    let off = relative(&got.0, &want.0).max(relative(&got.1, &want.1));
                    assert!(off < 2e-5, "{family:?} on {dev:?} read as {cuts:?} is {off:e} from a token at a time");
                }
                gpu.truncate(0).unwrap();
                let off = relative(&gpu.forward(prompt).unwrap(), &want.0);
                assert!(off < 2e-5, "{family:?} on {dev:?} as `forward` cuts it is {off:e} from a token at a time");
            }
            std::fs::remove_file(&path).unwrap();
        }
    }

    /// The triangles against the loop they replace, in f64 arithmetic written
    /// out: at widths on and between the powers of two, and with the decays a
    /// solve could go wrong on — none at all, and one that forgets everything.
    #[test]
    fn the_delta_rule_solved_is_the_delta_rule() {
        let (nv, kh, vh) = (3usize, 8usize, 5usize);
        let mut devices = vec![Device::Cpu];
        if let Ok(m) = Device::new_metal(0) {
            devices.push(m);
        }
        for dev in &devices {
            let tri = Triangles::new(dev).unwrap();
            for m in [1usize, 2, 3, 8, 31, 33, 63, 64] {
                for forget in [0.0f32, -0.05, f32::NEG_INFINITY] {
                    let rand = |shape: &[usize]| Tensor::randn(0f32, 1f32, shape, dev).unwrap();
                    let s = rand(&[nv, kh, vh]);
                    let k = GpuQwen35::l2(&rand(&[nv, m, kh])).unwrap();
                    let (q, v) = (rand(&[nv, m, kh]), rand(&[nv, m, vh]));
                    let beta = ops::sigmoid(&(rand(&[nv, m]) * 4.0).unwrap()).unwrap();
                    // Every third token of them, and the rest keep it all.
                    let g: Vec<f32> = (0..nv * m).map(|i| if i % 3 == 1 { forget } else { 0.0 }).collect();
                    let g = Tensor::from_vec(g, (nv, m), dev).unwrap();
                    let (y, after) = delta_rule(&s, &q, &k, &v, &beta, &g, &tri).unwrap();

                    let flat = |t: &Tensor| -> Vec<f64> {
                        t.flatten_all().unwrap().to_vec1::<f32>().unwrap().into_iter().map(f64::from).collect()
                    };
                    let (mut want_s, mut want_y) = (flat(&s), vec![0.0; nv * m * vh]);
                    let (q, k, v, beta, g) = (flat(&q), flat(&k), flat(&v), flat(&beta), flat(&g));
                    for h in 0..nv {
                        for t in 0..m {
                            let (row, s) = (h * m + t, &mut want_s[h * kh * vh..(h + 1) * kh * vh]);
                            s.iter_mut().for_each(|x| *x *= g[row].exp());
                            for c in 0..vh {
                                let held: f64 = (0..kh).map(|i| s[i * vh + c] * k[row * kh + i]).sum();
                                let delta = (v[row * vh + c] - held) * beta[row];
                                (0..kh).for_each(|i| s[i * vh + c] += k[row * kh + i] * delta);
                                want_y[row * vh + c] = (0..kh).map(|i| s[i * vh + c] * q[row * kh + i]).sum();
                            }
                        }
                    }
                    for (got, want, what) in [(flat(&y), want_y, "y"), (flat(&after), want_s, "S")] {
                        let worst = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
                        assert!(worst < 3e-5, "{what} on {dev:?}, {m} tokens, forgetting {forget}: off by {worst:e}");
                    }
                }
            }
        }
    }

    /// The refusal, on the backend that is the first to need it.
    #[test]
    fn a_partial_rewind_is_refused_and_says_zero() {
        let (spec, path) = tiny("rewind");
        let mut gpu = GpuQwen35::load(
            std::slice::from_ref(&path),
            spec.clone(),
            DType::F32,
            None,
            Device::Cpu,
            &Vault::off(),
        )
        .unwrap();
        gpu.forward(&[1, 2, 3, 4, 5]).unwrap();
        assert_eq!(gpu.cached(), 5);

        // Asking for everything held is not a rewind, so it is not refused.
        assert_eq!(gpu.truncate(5).unwrap(), 5);
        // Asking for less is, and there is no subtraction that does it.
        assert_eq!(gpu.truncate(3).unwrap(), 0);
        assert_eq!(gpu.cached(), 0);
        std::fs::remove_file(&path).unwrap();
    }

    /// The recurrent state is as wide as admission charges for it before
    /// the model loads, and as big: the bytes the linear layers hold after a
    /// step, against the spec's layout at that width with no positions.
    /// Pinned as well, so the rule and the session cannot go wrong together:
    /// f32 and q8 keep it in f32, bf16 in bf16, the attention cache aside.
    #[test]
    fn the_state_is_as_wide_as_admission_charges() {
        let mut devices = vec![Device::Cpu];
        if let Ok(m) = Device::new_metal(0) {
            devices.push(m);
        }
        for family in [Family::Qwen35, Family::Next] {
            let (spec, path) = tiny_of(family, &format!("state-width-{family:?}"));
            for dev in &devices {
                for (dtype, quant, pinned) in
                    [(DType::F32, None, 4), (DType::BF16, None, 2), (DType::F32, Some(GgmlDType::Q8_0), 4)]
                {
                    // candle has no bf16 matmul on the CPU, so no step to
                    // take there.
                    if dtype == DType::BF16 && dev.is_cpu() {
                        continue;
                    }
                    let what = format!("{} {dtype:?} {quant:?} on {dev:?}", spec.arch);
                    let mut gpu =
                        GpuQwen35::load(std::slice::from_ref(&path), spec.clone(), dtype, quant, dev.clone(), &Vault::off())
                            .unwrap();
                    gpu.forward(&[1, 2, 3]).unwrap();
                    let charged = crate::model::state_number_bytes(dtype, quant);
                    assert_eq!(gpu.state_number_bytes(), charged, "{what}: kept, against charged");
                    assert_eq!(charged, pinned, "{what}");
                    let held: usize = gpu
                        .state
                        .iter()
                        .flatten()
                        .map(|st| [&st.conv, &st.s].iter().map(|t| t.elem_count() * t.dtype().size_in_bytes()).sum::<usize>())
                        .sum();
                    assert!(held > 0, "{what}: no state");
                    assert_eq!(held, spec.cache.bytes_as(spec.n_layer, 0, 0, charged), "{what}: held, against charged");
                }
            }
            std::fs::remove_file(&path).unwrap();
        }
    }

    /// Qwen3.5's full-attention cache is f16 at q8 on Metal, as the Llama
    /// family's is: see `model::tests::check_kv_width`.
    #[test]
    fn the_cache_is_as_wide_as_admission_charges() {
        let (spec, path) = tiny_of(Family::Qwen35, "kv-width");
        crate::model::tests::check_kv_width(spec.arch, 2, &|dtype, quant, dev| {
            Box::new(GpuQwen35::load(std::slice::from_ref(&path), spec.clone(), dtype, quant, dev, &Vault::off()).unwrap())
        });
        std::fs::remove_file(&path).unwrap();
    }

    // -----------------------------------------------------------------------
    // Qwen3.8-Flash-Next, against transformers
    // -----------------------------------------------------------------------

    /// The fixture `scripts/qwen4-exp-fixtures.py` writes: a tiny random
    /// `qwen4_exp` with its experts packed, and transformers' logits at each
    /// position of a 24-token prompt. See `crates/llm/tests/qwen4_exp.rs`.
    fn qwen4() -> (Spec, Vec<std::path::PathBuf>, Vec<u32>, Vec<f32>) {
        let dir = std::path::PathBuf::from(std::env::var("KVAD_QWEN4_FIXTURES").expect("KVAD_QWEN4_FIXTURES"));
        let spec = Spec::from_json(&dir.join("config.json")).unwrap();
        let r = kvad::weights::Checkpoint::open(&[dir.join("reference.safetensors")]).unwrap();
        let tokens = r.read_words("tokens").unwrap().unwrap().1.chunks(2).map(|w| w[0]).collect();
        (spec, vec![dir.join("model.safetensors")], tokens, r.get("logits").unwrap().data)
    }

    /// `‖got − want‖ / ‖want‖` over every position's logits.
    fn relative(got: &[f32], want: &[f32]) -> f32 {
        let d: f32 = got.iter().zip(want).map(|(a, b)| (a - b) * (a - b)).sum();
        (d / want.iter().map(|b| b * b).sum::<f32>()).sqrt()
    }

    /// Every position, a token at a time and in one pass, in f32 on the host
    /// and on Metal.
    #[test]
    #[ignore = "needs KVAD_QWEN4_FIXTURES from scripts/qwen4-exp-fixtures.py"]
    fn qwen4_exp_agrees_with_transformers() {
        let (spec, paths, tokens, want) = qwen4();
        let vocab = spec.vocab_size;
        let devices = match Device::new_metal(0) {
            Ok(gpu) => vec![("cpu device", Device::Cpu), ("metal", gpu)],
            Err(_) => vec![("cpu device", Device::Cpu)],
        };
        for (where_, dev) in devices {
            let mut gpu = GpuQwen35::load(&paths, spec.clone(), DType::F32, None, dev, &Vault::off()).unwrap();
            for (i, &t) in tokens.iter().enumerate() {
                let got = gpu.forward(&[t]).unwrap();
                let want = &want[i * vocab..(i + 1) * vocab];
                let worst = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                let scale = want.iter().map(|x| x.abs()).fold(1f32, f32::max);
                assert!(worst < 1e-3 * scale, "{where_}, position {i}: off by {worst} (scale {scale})");
            }
            // And again with everything up to each position read in one pass.
            for i in 0..tokens.len() {
                gpu.reset_state().unwrap();
                let got = gpu.run(&tokens[..=i]).unwrap();
                let want = &want[i * vocab..(i + 1) * vocab];
                let worst = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                let scale = want.iter().map(|x| x.abs()).fold(1f32, f32::max);
                assert!(worst < 1e-3 * scale, "{where_}, position {i} in one pass: off by {worst} (scale {scale})");
            }
        }
    }

    /// Qwen3-Next, whose shared expert is gated, with its routed experts run
    /// from the cache's slots: each layer gives what the CPU engine does from
    /// the same q8 file, to within what their kernels round.
    #[test]
    fn a_mixture_run_from_the_caches_slots_agrees_with_the_cpu_engine() {
        use kvad::qcache::Source;
        let Ok(dev) = Device::new_metal(0) else { return };
        let (spec, path) = tiny_of(Family::Next, "slots");
        let files = [path.clone()];
        let load = |slots: bool| {
            let mapped = crate::model::tests::slotted(&spec, &files, kvad::quant::Precision::Q8, &dev, 4);
            let resident = mapped.experts().unwrap();
            if !slots {
                // The same file and cache size, in memory of the cache's own.
                let plain = kvad::qcache::Mapped::open(
                    &path.with_extension("Q8.nq"), "test/slots", &files, &spec, kvad::quant::Precision::Q8).unwrap().unwrap();
                assert!(plain.hold_experts(4, 2).unwrap());
                let resident = plain.experts().unwrap();
                let vault = Vault::hosting(Box::new(plain));
                return (GpuQwen35::load(&files, spec.clone(), DType::F32, Some(GgmlDType::Q8_0), dev.clone(), &vault).unwrap(), resident);
            }
            let vault = Vault::hosting(Box::new(mapped));
            (GpuQwen35::load(&files, spec.clone(), DType::F32, Some(GgmlDType::Q8_0), dev.clone(), &vault).unwrap(), resident)
        };
        let ((ours, resident), (theirs, _)) = (load(true), load(false));
        // Layer by layer on one input, not whole models: these weights are
        // random, and where two experts nearly tie a rounding picks the other
        // one, which moved the logits by up to 61% in a quarter of the tokens.
        for (l, (a, b)) in ours.blocks.iter().zip(&theirs.blocks).enumerate() {
            for i in 0..8 {
                let h: Vec<f32> = (0..64).map(|j| (((i * 64 + j) * 37 % 101) as f32 / 50.0 - 1.0) * 0.5).collect();
                let h = Tensor::from_vec(h, (1, 64), &dev).unwrap();
                let run = |mlp: &Mlp| mlp.forward(&h, 1, 64).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
                let off = relative(&run(&a.mlp), &run(&b.mlp));
                assert!(off < 0.05, "layer {l}, row {i}: {:.2}% off", off * 100.0);
            }
        }
        assert!(resident.stats().1 > 0, "nothing was read into the slots");
        assert_eq!(resident.fallbacks(), 0, "experts ran from the mapping");
        let _ = std::fs::remove_file(path.with_extension("Q8.nq"));
        std::fs::remove_file(&path).unwrap();
    }

    /// q8 the way the published model has to run: the experts left on the
    /// host and read through the CPU engine's cache file, everything else on
    /// the device. Not equal to f32, but near it.
    #[test]
    #[ignore = "needs KVAD_QWEN4_FIXTURES from scripts/qwen4-exp-fixtures.py"]
    fn qwen4_exp_at_q8_with_its_experts_on_the_host() {
        let (spec, paths, tokens, want) = qwen4();
        let vocab = spec.vocab_size;
        let file = std::env::temp_dir().join(format!("kvad-qwen4-{}.kvq", std::process::id()));
        let ckpt = kvad::weights::Checkpoint::open(&paths).unwrap();
        let mut live = kvad::qcache::Live::new(&ckpt, kvad::quant::Precision::Q8);
        live.record_to(&file).unwrap();
        kvad::model::qwen3_5::Model::load(&live, spec.clone()).unwrap();
        live.finish("test/qwen4", &paths, &spec).unwrap().expect("a cache file");
        let mapped = kvad::qcache::Mapped::open(&file, "test/qwen4", &paths, &spec, kvad::quant::Precision::Q8)
            .unwrap()
            .expect("the file just written");
        let vault = Vault::hosting(Box::new(mapped));

        let dev = Device::new_metal(0).unwrap_or(Device::Cpu);
        let mut gpu = GpuQwen35::load(&paths, spec.clone(), DType::F32, Some(GgmlDType::Q8_0), dev, &vault).unwrap();
        let got: Vec<f32> = tokens.iter().flat_map(|&t| gpu.forward(&[t]).unwrap()).collect();
        let _ = std::fs::remove_file(&file);
        // Measured: 12.9% hosted, 9.5% with everything on the device, 13.5%
        // on the CPU engine — random weights make a model q8 rounds badly —
        // and 76% with every packed expert read as expert 0, the bug this was
        // written next to.
        let off = relative(&got, &want);
        assert!(off < 0.25, "q8 with hosted experts is {:.1}% off transformers", off * 100.0);
        let _ = vocab;
    }
}
