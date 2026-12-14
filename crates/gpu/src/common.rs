//! The vocabulary every architecture on this backend shares.
//!
//! Not a grab bag: each of these is a decision that must come out the same way
//! whichever block is being built. A projection has two layouts and one
//! `forward`; an embedding table is dense or quantised and is read by row
//! either way; and every checkpoint is read through a [`Reader`], which is what
//! makes [`unread`] able to say what a loader never asked for.
//!
//! That last one is the reason this file exists rather than each architecture
//! keeping its own copy. The bug it guards against — Qwen3's per-head norms
//! going unread while the model ran at full speed — is a bug about a *loader*,
//! and a second loader is a second chance to make it.

use crate::qcache::Vault;
use candle_core::quantized::{GgmlDType, QMatMul, QStorage, QTensor};
use candle_core::{DType, Device, Module, Tensor};
use candle_nn::VarBuilder;
use kvad::model::Spec;
use std::cell::RefCell;
use std::collections::HashSet;
use std::rc::Rc;
use std::sync::Arc;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

/// One projection matrix, dense or quantised.
///
/// The two want opposite layouts. A dense matmul is cheapest if the weight is
/// pre-transposed to `[in, out]`, so the forward pass is a plain `x @ w`.
/// `QMatMul` instead keeps HuggingFace's `[out, in]` and transposes inside its
/// kernel. Hiding that behind one `forward` keeps the block code identical
/// either way.
///
/// `Blocks` is a third way to hold a quantised matrix, for the M5's matrix
/// units: the raw GGML blocks, Q8_0 or a GGUF's k-quants, which `mpp`'s
/// kernel reads itself. It is what [`Loader::accelerated`] gives, and only
/// the image and video pipelines ask for it; `mpp` says why a language model
/// cannot.
/// candle's product with a quantised matrix, which records no backward; or,
/// for an `x` that is being differentiated, the same product with one
/// ([`crate::grad::Frozen`]).
fn quant(q: &QMatMul, x: &Tensor) -> candle_core::Result<Tensor> {
    match q {
        QMatMul::QTensor(t) if x.track_op() => x.apply_op1(crate::grad::Frozen(t.clone())),
        _ => q.forward(x),
    }
}

pub(crate) enum Proj {
    Dense(Tensor),
    Quant(QMatMul),
    #[cfg(target_os = "macos")]
    Blocks(crate::mpp::Blocks),
    /// LittleBit factors, one per part of a merged projection
    /// ([`Loader::proj_cat`]), their outputs side by side.
    #[cfg(target_os = "macos")]
    LittleBit(Vec<crate::littlebit::LittleBit>),
}

impl Proj {    pub(crate) fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        // A matrix that is not being trained owes `backward` its input's
        // gradient and no more: the product is made out of its sight, on
        // whatever kernel takes it, and attached (`grad::attach`).
        if let Proj::Dense(w) = self {
            if x.track_op() && !w.track_op() {
                let w = w.clone();
                return crate::grad::attach(x, self.forward(&x.detach())?, move |x, g| crate::grad::back_through(&w, x, g));
            }
        }
        match self {
            // On the M5's matrix units when it is f16 or bf16 and more than
            // a few rows; `mpp::dense` says which, and declines the rest.
            #[cfg(target_os = "macos")]
            Proj::Dense(w) => match crate::mpp::dense(x, w)? {
                Some(y) => Ok(y),
                None => x.matmul(w),
            },
            #[cfg(not(target_os = "macos"))]
            Proj::Dense(w) => x.matmul(w),
            // candle 0.11's Metal kernel for a quantised matrix-matrix product
            // reads its input from the start of the buffer whatever the
            // tensor's own start offset is: it builds a fresh contiguous
            // layout for the input and passes *that* layout's offset, which is
            // always zero. The one-row kernel honours the offset, so a decode
            // step never shows it. A `narrow` along the rows — the image half
            // of Qwen-Image's joint attention, which starts where the text
            // ends — is contiguous, so `contiguous()` does not copy it, and the
            // product silently used the text's rows for the first patches. It
            // drew noise at full speed. `copy()` is no cure either: it copies
            // the whole buffer and keeps the offset. `force_contiguous` lays
            // the rows out afresh, at zero.
            // candle's quantised kernels take f32 only: on Metal, anything
            // else trips an assertion. A GGUF's K-quants can meet bf16, in
            // LTX-2.5's DiT, so the input is widened, which also lays it out
            // afresh. The answer is f32, as a Q8_0 matrix's on the M5's
            // matrix units is.
            Proj::Quant(q) if x.dtype() != candle_core::DType::F32 => quant(q, &x.to_dtype(candle_core::DType::F32)?),
            Proj::Quant(q) if x.layout().start_offset() != 0 => quant(q, &x.force_contiguous()?),
            Proj::Quant(q) => quant(q, x),
            // Casts to f16 on the way in, which lays the rows out afresh:
            // the offset bug above cannot reach it.
            #[cfg(target_os = "macos")]
            Proj::Blocks(q) => q.forward(x),
            #[cfg(target_os = "macos")]
            Proj::LittleBit(parts) => {
                let ys = parts.iter().map(|p| p.forward(x)).collect::<candle_core::Result<Vec<_>>>()?;
                Tensor::cat(&ys, candle_core::D::Minus1)
            }
        }
    }

    pub(crate) fn bytes(&self) -> usize {
        match self {
            Proj::Dense(t) => t.elem_count() * t.dtype().size_in_bytes(),
            Proj::Quant(q) => match q {
                QMatMul::QTensor(t) => t.storage_size_in_bytes(),
                _ => 0,
            },
            #[cfg(target_os = "macos")]
            Proj::Blocks(q) => q.bytes(),
            #[cfg(target_os = "macos")]
            Proj::LittleBit(parts) => parts.iter().map(|p| p.bytes()).sum(),
        }
    }

    pub(crate) fn params(&self) -> usize {
        match self {
            Proj::Dense(t) => t.elem_count(),
            Proj::Quant(q) => match q {
                QMatMul::QTensor(t) => t.shape().elem_count(),
                _ => 0,
            },
            #[cfg(target_os = "macos")]
            Proj::Blocks(q) => q.params(),
            #[cfg(target_os = "macos")]
            Proj::LittleBit(parts) => parts.iter().map(|p| p.params()).sum(),
        }
    }
}

/// The token embedding table, `[vocab, n_embd]`, read one row per token.
///
/// This was the last dense tensor in a quantised model, and on a small model
/// it is not a small one: Qwen2.5-0.5B's is 136M of its 494M parameters, 272 MB
/// in bf16 against 797 MB for everything else put together.
///
/// Quantising it needs an operation the rest of the engine never wanted —
/// *gather rows and dequantise only those*. A `QTensor` is blocks, not a
/// matrix, so row `t` is a range of blocks that has to be decoded on its own;
/// candle has a kernel for exactly this (`QTensor::embedding`, GGML's
/// `get_rows`), which is what makes this three lines rather than a Metal
/// shader.
///
/// The bigger win is not the compression. When a model ties its embeddings —
/// and small ones nearly always do — the lookup table and the output head are
/// the *same matrix*, but they were stored twice because a dense lookup and a
/// quantised matmul want different things. Quantise the lookup and they want
/// the same thing, so one `Arc<QTensor>` serves both.
pub(crate) enum Embed {
    Dense(Tensor),
    Quant(Arc<QTensor>),
}

impl Embed {    /// Row `ids[i]` of the table, per element of `ids`.
    pub(crate) fn rows(&self, ids: &Tensor) -> candle_core::Result<Tensor> {
        match self {
            Embed::Dense(t) => t.index_select(ids, 0),
            Embed::Quant(q) => q.embedding(ids),
        }
    }

    pub(crate) fn bytes(&self) -> usize {
        match self {
            Embed::Dense(t) => t.elem_count() * t.dtype().size_in_bytes(),
            Embed::Quant(q) => q.storage_size_in_bytes(),
        }
    }

    pub(crate) fn params(&self) -> usize {
        match self {
            Embed::Dense(t) => t.elem_count(),
            Embed::Quant(q) => q.shape().elem_count(),
        }
    }
}

/// `KVAD_GPU_DENSE_EMBED=1` restores the dense bf16 lookup table, for
/// measuring what quantising it is worth.
pub(crate) fn dense_embedding() -> bool {
    matches!(std::env::var("KVAD_GPU_DENSE_EMBED").as_deref(), Ok("1") | Ok("true"))
}

// ---------------------------------------------------------------------------
// Turning a stored matrix into one of the two layouts above
// ---------------------------------------------------------------------------

/// Which way round the checkpoint wrote a matrix.
///
/// HuggingFace's `nn.Linear` stores `[out, in]`; GPT-2's `Conv1D` stores
/// `[in, out]`. Both end up in the same two destinations — a dense matmul
/// wants `[in, out]`, `QMatMul` wants `[out, in]` — so exactly one of the two
/// transposes, and which one is the *only* thing these two spellings disagree
/// about. Saying that once here is worth more than saying it twice: the GPT-2
/// loader had a paragraph explaining that its transpose was the opposite of
/// every other loader's, which is a comment that exists because the code was
/// two copies of one rule.
#[derive(Clone, Copy)]
pub(crate) enum Stored {
    OutIn,
    InOut,
}

/// Where the weights come from, and what is done to them on the way in.
///
/// One of these per load, carrying the three answers every matrix needs — the
/// quantisation, the device, and the cache — so that an architecture's loader
/// asks for `q_proj.weight` and says nothing about any of them.
pub(crate) struct Loader<'v> {
    pub(crate) quant: Option<GgmlDType>,
    pub(crate) device: Device,
    vault: &'v Vault,
    /// Projections as [`Proj::Blocks`], for the M5's matrix units: the Q8_0
    /// ones this load quantises, and a GGUF's own Q8_0, Q4_K, Q5_K and Q6_K.
    #[cfg(target_os = "macos")]
    m5: bool,
}

impl<'v> Loader<'v> {
    pub(crate) fn new(quant: Option<GgmlDType>, device: Device, vault: &'v Vault) -> Self {
        Loader {
            quant,
            device,
            vault,
            #[cfg(target_os = "macos")]
            m5: false,
        }
    }

    /// Where this load's mixture layers run from, if they run on the host.
    pub(crate) fn hosted(&self) -> Option<&'v dyn kvad::qcache::Source> {
        self.vault.hosted()
    }

    /// The same load, with its Q8_0 projections on the M5's matrix units
    /// where this machine has them, and as before where it does not.
    ///
    /// Only for a model with no decode step: a [`Proj::Blocks`] has no
    /// one-row kernel behind it. `mpp` says why it cannot also keep one.
    pub(crate) fn accelerated(self) -> Self {
        #[cfg(target_os = "macos")]
        return Loader { m5: crate::mpp::available(&self.device), ..self };
        #[cfg(not(target_os = "macos"))]
        self
    }

    /// Whether this load's own Q8_0 goes to the M5's matrix units.
    #[cfg(target_os = "macos")]
    fn blocks(&self) -> bool {
        self.m5 && self.quant == Some(GgmlDType::Q8_0)
    }

    /// A matrix the checkpoint holds in blocks already, a GGUF's, on the
    /// device as its maker quantised it, whatever this load's own
    /// quantisation: it is never quantised twice.
    fn stored(&self, vb: &Reader<'_>, name: &str, out: usize, inp: usize, stored: Stored) -> Res<Option<Proj>> {
        let Some((gd, bytes)) = vb.blocks(name, &[out, inp])? else { return Ok(None) };
        if let Stored::InOut = stored {
            return Err(format!("{}: blocks for a matrix stored [in, out], which no GGUF writes", vb.full(name)).into());
        }
        #[cfg(target_os = "macos")]
        if self.m5 && crate::mpp::reads(gd, inp) {
            return Ok(Some(Proj::Blocks(crate::mpp::Blocks::new(gd, &bytes, out, inp, &self.device)?)));
        }
        let q = QTensor::new(QStorage::from_data(std::borrow::Cow::Borrowed(&bytes), &self.device, gd)?, (out, inp))?;
        Ok(Some(Proj::Quant(QMatMul::from_qtensor(q)?)))
    }

    /// One projection matrix, in whichever layout this load will use it.
    pub(crate) fn proj(
        &self,
        vb: &Reader<'_>,
        name: &str,
        out: usize,
        inp: usize,
        stored: Stored,
    ) -> Res<Proj> {
        if let Some(p) = self.stored(vb, name, out, inp, stored)? {
            return Ok(p);
        }
        #[cfg(target_os = "macos")]
        if let Some(p) = self.littlebit(vb, &[(name, out)], inp)? {
            return Ok(p);
        }
        let Some(_) = self.quant else {
            // Transposed on the host and moved once, never transposed on the
            // device. `.t()?.contiguous()?` allocates a second buffer the
            // size of the first, and doing that on the GPU means the source
            // and the copy are both device-resident until the source drops —
            // a peak of two full models. Qwen2.5-Coder-7B in bf16 is 15.2 GB,
            // so that peak was 30.4 GB, and the command buffer died of
            // `kIOGPUCommandBufferCallbackErrorOutOfMemory` on a machine with
            // 41 GB free. Nobody was reading command buffer status, so the
            // failed copy left its destination zeroed: the output head came
            // out all zeros, every logit was 0.0, argmax returned token 0 and
            // the server answered `!!!!!!!!` with HTTP 200.
            //
            // The quantised path never had this problem, and the comment in
            // `GpuLlama::load` says why in as many words — it reads to the
            // host and hands the device one finished tensor at a time. This
            // is the dense path doing the same.
            let w = match stored {
                Stored::OutIn => vb.get((out, inp), name)?.t()?.contiguous()?,
                Stored::InOut => vb.get((inp, out), name)?,
            };
            return Ok(Proj::Dense(w.to_device(&self.device)?));
        };
        #[cfg(target_os = "macos")]
        if self.blocks() {
            let full = vb.full(name);
            if let Some(b) = self.vault.blocks(&full, (out, inp)) {
                vb.record(name);
                return Ok(Proj::Blocks(crate::mpp::Blocks::new(GgmlDType::Q8_0, &b, out, inp, &self.device)?));
            }
            let blocks = self.quantize(vb, name, out, inp, stored)?.data()?.into_owned();
            return Ok(Proj::Blocks(crate::mpp::Blocks::new(GgmlDType::Q8_0, &blocks, out, inp, &self.device)?));
        }
        Ok(Proj::Quant(QMatMul::from_qtensor(self.quantized(vb, name, out, inp, stored)?)?))
    }

    /// Expert `x`'s projection out of a packed stack of them, such as
    /// Qwen3.8-Flash-Next's `experts.gate_up_proj`.
    ///
    /// The slice has no name in the checkpoint, so the cache files it under
    /// the stack's with the expert's number after it. The stack itself is
    /// read only on a miss: Qwen4-35B-A3B's are 60 GB in bf16, and reading
    /// and quantising them again took 160 s on every load.
    pub(crate) fn proj_of(&self, stack: &Stack<'_, '_>, x: usize) -> Res<Proj> {
        let shape @ (out, inp) = (stack.shape.1, stack.shape.2);
        let Some(gd) = self.quant else {
            return Ok(Proj::Dense(stack.expert(x)?.t()?.contiguous()?.to_device(&self.device)?));
        };
        let name = format!("{}.{x}", stack.vb.full(stack.name));
        if let Some(q) = self.vault.get(&name, shape, &self.device) {
            return Ok(Proj::Quant(QMatMul::from_qtensor(q)?));
        }
        // `force_contiguous`, not `contiguous`: one expert's slice of the
        // stack is already contiguous, at an offset, and `contiguous` hands
        // it back as it is. `QTensor::quantize` reads the storage from its
        // start and ignores the offset, so every expert came out as expert
        // 0: 76% off transformers in q8 on the fixture, against 10% with
        // this.
        let cpu = QTensor::quantize(&stack.expert(x)?.to_dtype(DType::F32)?.force_contiguous()?, gd)?;
        self.vault.put(&name, shape, &cpu.data()?);
        let q = match self.device.is_cpu() {
            true => cpu,
            false => QTensor::new(QStorage::from_data(cpu.data()?, &self.device, gd)?, (out, inp))?,
        };
        Ok(Proj::Quant(QMatMul::from_qtensor(q)?))
    }

    /// Projections that read the same input, as one: `parts` are each one's
    /// name and output width, and the merged projection returns their
    /// outputs side by side, in that order.
    ///
    /// A decode step's matrix-vector products are shorter than they are
    /// wide, and the short ones use the memory worst: Qwen2.5-1.5B's key and
    /// value projections are 256 rows each. One product for Q, K and V and
    /// one for gate and up measured 0.28 ms a token faster than five, before
    /// counting the four dispatches it saves.
    ///
    /// The rows are joined on the host, before anything reaches the device:
    /// a quantised row is its own blocks, so one matrix's bytes after
    /// another's are the blocks of the two stacked, and the cache's blocks
    /// can be used as they are.
    pub(crate) fn proj_cat(&self, vb: &Reader<'_>, parts: &[(&str, usize)], inp: usize, stored: Stored) -> Res<Proj> {
        if let [(name, out)] = parts {
            return self.proj(vb, name, *out, inp, stored);
        }
        #[cfg(target_os = "macos")]
        if let Some(p) = self.littlebit(vb, parts, inp)? {
            return Ok(p);
        }
        // A GGUF's parts may each be a different type, and blocks of two
        // types are not one matrix. No model read from one merges any yet.
        if parts.iter().any(|(name, _)| vb.gguf.as_ref().is_some_and(|g| g.stored(&vb.full(name)).is_some_and(|t| t.quantised()))) {
            return Err(format!("{}: merging matrices a GGUF already quantised is not implemented", vb.full(parts[0].0)).into());
        }
        let total = parts.iter().map(|p| p.1).sum();
        let Some(gd) = self.quant else {
            let ws = parts
                .iter()
                .map(|&(name, out)| {
                    Ok(match stored {
                        Stored::OutIn => vb.get((out, inp), name)?.t()?,
                        Stored::InOut => vb.get((inp, out), name)?,
                    })
                })
                .collect::<Res<Vec<_>>>()?;
            // `cat` along a later axis of parts that are not contiguous
            // returns the transpose of a contiguous result, not a contiguous
            // one, and the M5's dense kernel declines a strided weight:
            // prefill ran on candle's matmul at half the speed.
            return Ok(Proj::Dense(Tensor::cat(&ws, 1)?.contiguous()?.to_device(&self.device)?));
        };
        // At its final size from the start. Grown by doubling, each layer's
        // buffer was a `realloc`ed block of its own, and macOS's allocator
        // keeps freed blocks like that rather than handing them back or
        // reusing them for the next layer's: Qwen3-14B's load at q8 peaked
        // 7.35 GB above what it held once loaded, on those alone. One size,
        // allocated once a layer, is one block reused.
        let mut bytes = Vec::with_capacity(total * inp / gd.block_size() * gd.type_size());
        for &(name, out) in parts {
            let size = out * inp / gd.block_size() * gd.type_size();
            match self.vault.blocks(&vb.full(name), (out, inp)).filter(|b| b.len() == size) {
                Some(b) => {
                    vb.record(name);
                    bytes.extend_from_slice(&b);
                }
                None => bytes.extend_from_slice(&self.quantize(vb, name, out, inp, stored)?.data()?),
            }
        }
        #[cfg(target_os = "macos")]
        if self.blocks() {
            return Ok(Proj::Blocks(crate::mpp::Blocks::new(GgmlDType::Q8_0, &bytes, total, inp, &self.device)?));
        }
        let q = QTensor::new(QStorage::from_data(bytes.into(), &self.device, gd)?, (total, inp))?;
        Ok(Proj::Quant(QMatMul::from_qtensor(q)?))
    }

    /// `parts` as LittleBit factors on Metal, if the checkpoint stores the
    /// first that way; then every part must be. Neither the quantisation nor
    /// the cache has anything to do with them: they are already smaller than
    /// any blocks, and reading them is a copy.
    #[cfg(target_os = "macos")]
    fn littlebit(&self, vb: &Reader<'_>, parts: &[(&str, usize)], inp: usize) -> Res<Option<Proj>> {
        if !self.device.is_metal() {
            return Ok(None);
        }
        let Some(first) = vb.factored(parts[0].0)? else { return Ok(None) };
        let mut all = vec![crate::littlebit::LittleBit::new(&first, parts[0].1, inp, &self.device)?];
        drop(first);
        for &(name, out) in &parts[1..] {
            let f = vb
                .factored(name)?
                .ok_or_else(|| format!("{}: not LittleBit factors, where {} is", vb.full(name), vb.full(parts[0].0)))?;
            all.push(crate::littlebit::LittleBit::new(&f, out, inp, &self.device)?);
        }
        Ok(Some(Proj::LittleBit(all)))
    }

    /// One matrix in blocks: read back from the cache, or quantised and filed.
    ///
    /// A `QTensor` keeps `[out, in]` whichever way the checkpoint spelled it,
    /// so one name means one blob and a `Conv1D` model and a `Linear` one cache
    /// alike.
    pub(crate) fn quantized(
        &self,
        vb: &Reader<'_>,
        name: &str,
        out: usize,
        inp: usize,
        stored: Stored,
    ) -> Res<QTensor> {
        let gd = self.quant.ok_or("asked for blocks on a load that is not quantised")?;
        let full = vb.full(name);
        if let Some(q) = self.vault.get(&full, (out, inp), &self.device) {
            // The cache answered and the checkpoint still gets the credit:
            // what [`unread`] subtracts is the names this loader asked about,
            // not the ones it happened to read bytes for.
            vb.record(name);
            return Ok(q);
        }
        let cpu = self.quantize(vb, name, out, inp, stored)?;
        if self.device.is_cpu() {
            return Ok(cpu);
        }
        Ok(QTensor::new(QStorage::from_data(cpu.data()?, &self.device, gd)?, (out, inp))?)
    }

    /// A cache miss: read the matrix, quantise it on the host, and file the
    /// blocks.
    fn quantize(&self, vb: &Reader<'_>, name: &str, out: usize, inp: usize, stored: Stored) -> Res<QTensor> {
        let gd = self.quant.ok_or("asked for blocks on a load that is not quantised")?;
        let w = match stored {
            Stored::OutIn => vb.get((out, inp), name)?,
            Stored::InOut => vb.get((inp, out), name)?.t()?.contiguous()?,
        };

        // Candle quantises on the host even when the destination is a GPU, so
        // going by way of the CPU costs nothing that `quantize_onto` does not
        // also spend — and it hands over the blocks the cache wants without
        // reading them back off the device afterwards.
        let cpu = QTensor::quantize(&w, gd)?;
        self.vault.put(&vb.full(name), (out, inp), &cpu.data()?);
        Ok(cpu)
    }
}

/// Every expert of a layer in one tensor, `[experts, out, in]`, read from the
/// checkpoint the first time one is asked for.
pub(crate) struct Stack<'r, 'a> {
    vb: &'r Reader<'a>,
    name: &'static str,
    shape: (usize, usize, usize),
    held: std::cell::OnceCell<Tensor>,
}

impl<'r, 'a> Stack<'r, 'a> {
    /// `None` when the checkpoint has no such tensor: one matrix per expert.
    pub(crate) fn find(vb: &'r Reader<'a>, name: &'static str, shape: (usize, usize, usize)) -> Option<Self> {
        // Recorded here, as a load served from the cache never reads it.
        vb.record(name);
        vb.vb.contains_tensor(name).then(|| Stack { vb, name, shape, held: Default::default() })
    }

    fn expert(&self, x: usize) -> Res<Tensor> {
        if self.held.get().is_none() {
            let _ = self.held.set(self.vb.get(self.shape, self.name)?);
        }
        Ok(self.held.get().expect("just set").get(x)?)
    }
}

/// The token table and the output head, which are usually one matrix.
///
/// The same forty lines stood in all three architectures here, which is two
/// chances to get tying wrong. `at` is where the table lives — under `model`
/// for Llama and DeepSeek, at the root for GPT-2 — and `root` is where an
/// untied head would be. Returns the two, and whether they share storage.
pub(crate) fn embedding(
    ld: &Loader<'_>,
    root: &Reader<'_>,
    at: &Reader<'_>,
    name: &str,
    spec: &Spec,
) -> Res<(Embed, Proj, bool)> {
    let (vocab, e) = (spec.vocab_size, spec.n_embd);

    // Whether the head is its own matrix is the *config's* statement, not the
    // checkpoint's. `tie_word_embeddings` means `lm_head.weight` **is** the
    // table, so a file that carries both is saying one matrix twice —
    // Qwen3-0.6B ships 297 MB of byte-identical duplicate, and HuggingFace
    // itself overwrites the stored copy when it ties. Reading whichever tensor
    // happened to be present is how this backend came to disagree with
    // `llama.rs`, which reads the flag.
    //
    // And an untied model with no head of its own is a broken checkpoint:
    // falling through to the table would run a different model from the one
    // the config describes, at full speed and without a word.
    let untied = !spec.tie_embeddings;
    if !untied {
        // Skipped on purpose, and recorded so the guard does not read that as
        // an omission.
        root.record("lm_head.weight");
    }

    let Some(gd) = ld.quant else {
        // Dense keeps two copies: `index_select` wants `[vocab, n_embd]` and
        // `matmul` wants the transpose, and neither is cheap to fake from the
        // other.
        // As in `Loader::proj`: the transpose happens on the host, so the
        // device is never asked to hold the table and its transpose at once.
        let table = at.get((vocab, e), name)?;
        let w = match untied {
            false => table.clone(),
            true => root.get((vocab, e), "lm_head.weight").map_err(|_| no_head())?,
        };
        let head = w.t()?.contiguous()?.to_device(&ld.device)?;
        return Ok((Embed::Dense(table.to_device(&ld.device)?), Proj::Dense(head), false));
    };

    // The arrangement this replaced, kept behind a flag so the difference it
    // makes is one environment variable wide: a dense half-precision table,
    // and the head quantised separately from it. Not cached, because a
    // measurement wants to be measuring the thing and not a file written by an
    // earlier run of it.
    if dense_embedding() {
        let table = at.get((vocab, e), name)?;
        let w = match untied {
            false => table.clone(),
            true => root.get((vocab, e), "lm_head.weight").map_err(|_| no_head())?,
        };
        let head = QTensor::quantize_onto(&w, gd, &ld.device)?;
        let table = table.to_dtype(DType::BF16)?.to_device(&ld.device)?;
        return Ok((Embed::Dense(table), Proj::Quant(QMatMul::from_qtensor(head)?), false));
    }

    // Quantised, the lookup table and the matmul want the same bytes, so a
    // tied model gets one allocation and two uses.
    let q = Arc::new(ld.quantized(at, name, vocab, e, Stored::OutIn)?);
    match untied {
        true => {
            let w = ld
                .quantized(root, "lm_head.weight", vocab, e, Stored::OutIn)
                .map_err(|_| no_head())?;
            Ok((Embed::Quant(q), Proj::Quant(QMatMul::from_qtensor(w)?), false))
        }
        false => {
            let head = QMatMul::from_arc(Arc::clone(&q))?;
            Ok((Embed::Quant(q), Proj::Quant(head), true))
        }
    }
}

fn no_head() -> String {
    concat!(
        "this model does not tie its embeddings, so it needs its own ",
        "`lm_head.weight`, and the checkpoint has none.\n",
        "If it is meant to be tied, its config is missing ",
        "`tie_word_embeddings: true`."
    )
    .to_string()
}

// ---------------------------------------------------------------------------
// The attention cache
// ---------------------------------------------------------------------------

/// The dtype a model's attention cache is kept in, if not its compute dtype.
///
/// A quantised model computes in f32, because candle's quantised matmul
/// takes nothing else, and so its cache was f32: four bytes a number where
/// a dense model's cache has two. Attention reads the whole cache every
/// token, so at long context that is a large share of what a token reads.
/// At 8,422 positions of Qwen2.5-1.5B it is about 480 MB a token, against
/// 1.64 GB of q8 weights. Kept in f16 instead, it is half that, and so is
/// the memory it holds.
///
/// f16 rather than bf16: a cached key or value is a projection's output,
/// small numbers that want the mantissa (f16 has 11 bits, bf16 8), not the
/// range bf16 buys. Attention casts the query to match, and the fused kernel
/// accumulates in f32 whatever it is given. The measured effect on what the
/// model says is in `examples/kv_precision`.
///
/// Only for quantised models on Metal, where the fused kernel is. A dense
/// model's cache is already its own two-byte dtype, or f32 because f32 was
/// asked for. `KVAD_GPU_KV_F32=1` keeps the f32 cache, for measuring what
/// this is worth.
pub(crate) fn kv_store(device: &Device, quant: Option<GgmlDType>) -> Option<DType> {
    kv_store_on(device.is_metal(), quant)
}

/// [`kv_store`] for a device that is Metal or not, for asking before there
/// is one: `model::kv_number_bytes`.
pub(crate) fn kv_store_on(metal: bool, quant: Option<GgmlDType>) -> Option<DType> {
    let off = matches!(std::env::var("KVAD_GPU_KV_F32").as_deref(), Ok("1") | Ok("true"));
    (quant.is_some() && metal && !off).then_some(DType::F16)
}

/// One layer's keys and values for every position so far, grown in place.
///
/// This was a pair of tensors rebuilt with `Tensor::cat` every step, and
/// `cat` copies both whole to add one position: the cache is copied once a
/// token, so a reply costs quadratic time in its context.
/// `examples/decode_breakdown` measured it at 0.14 ms a token at 128
/// positions of Qwen2.5-1.5B and 0.44 ms at 2,048, still growing.
///
/// Now each is a buffer with room to spare. A step writes its positions into
/// place — with `slice_set`, or on Metal from inside `fused::rope_cache`,
/// between [`room`](Self::room) and [`advance`](Self::advance) — and
/// attention reads a `narrow` view of the part in use. That view is not contiguous, and it needs not be: the fused
/// kernel takes the cache's strides, and the written-out path makes its own
/// contiguous copy of the transpose it wants anyway. When the room runs out
/// the buffer doubles, so a position is copied a handful of times over a
/// conversation rather than once per token after it, and the memory held is
/// never more than twice what is in use.
///
/// `axis` is the position axis: 2 for `[1, heads, seq, head_dim]`, 0 for
/// DeepSeek's compressed `[seq, width]`.
///
/// `store` is the dtype the positions are kept in, when it is not the one
/// they arrive in: see [`kv_store`].
pub(crate) struct KvCache {
    k: Option<Tensor>,
    v: Option<Tensor>,
    len: usize,
    axis: usize,
    store: Option<DType>,
}

impl KvCache {
    /// Positions the first buffer holds, so that a short exchange never grows.
    const FIRST: usize = 256;

    pub(crate) fn new(axis: usize) -> Self {
        KvCache { k: None, v: None, len: 0, axis, store: None }
    }

    /// Positions the buffers have memory for, held or not.
    pub(crate) fn room_held(&self) -> usize {
        self.k.as_ref().and_then(|k| k.dim(self.axis).ok()).unwrap_or(0)
    }

    /// A cache like this one with nothing in it: what a session holds after
    /// its conversation has been set aside.
    pub(crate) fn emptied(&self) -> Self {
        KvCache { k: None, v: None, len: 0, axis: self.axis, store: self.store }
    }

    /// Set a session's caches aside, leaving empty ones: the body of
    /// `Session::park` for every backend whose cache is keys and values and
    /// a position.
    pub(crate) fn park(kv: &mut Vec<KvCache>, pos: &mut usize) -> kvad::model::Parked {
        let empty = kv.iter().map(KvCache::emptied).collect();
        Box::new((std::mem::replace(kv, empty), std::mem::take(pos)))
    }

    /// Take back what [`KvCache::park`] set aside.
    pub(crate) fn resume(kv: &mut Vec<KvCache>, pos: &mut usize, parked: kvad::model::Parked) -> Res<()> {
        let (theirs, at) = *parked.downcast::<(Vec<KvCache>, usize)>().map_err(|_| "that cache was not this backend's")?;
        if theirs.len() != kv.len() {
            return Err("that cache is another model's".into());
        }
        (*kv, *pos) = (theirs, at);
        Ok(())
    }

    /// Bytes one cached number takes, for a model that computes in
    /// `compute`: what `Session::kv_number_bytes` reports.
    pub(crate) fn number_bytes(&self, compute: DType) -> usize {
        self.store.unwrap_or(compute).size_in_bytes()
    }

    /// The same cache, keeping its positions in `store` where that is
    /// `Some`: [`kv_store`]'s answer.
    pub(crate) fn stored_as(mut self, store: Option<DType>) -> Self {
        self.store = store;
        self
    }

    /// Positions held.
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// The dtype positions are held in, when they are computed in `compute`.
    pub(crate) fn dtype(&self, compute: DType) -> DType {
        self.store.unwrap_or(compute)
    }

    /// Add `k` and `v`'s positions after the ones held, and return all of
    /// them: views onto the buffers, not copies.
    pub(crate) fn push(&mut self, k: &Tensor, v: &Tensor) -> candle_core::Result<(Tensor, Tensor)> {
        let (k, v) = match self.store {
            Some(dt) => (k.to_dtype(dt)?, v.to_dtype(dt)?),
            None => (k.clone(), v.clone()),
        };
        let (kb, vb) = self.room(k.dims(), v.dims(), k.dtype(), k.device())?;
        crate::grad::slice_set(&kb, &k.contiguous()?, self.axis, self.len)?;
        crate::grad::slice_set(&vb, &v.contiguous()?, self.axis, self.len)?;
        self.advance(k.dim(self.axis)?)
    }

    /// The two buffers, grown if they must be to take the positions `k` and
    /// `v` describe, the shapes of what is to be written: whatever those
    /// are along `axis` goes after the positions held.
    ///
    /// For a caller that writes the positions itself, and then calls
    /// [`advance`](Self::advance). [`push`](Self::push) is the one that
    /// does not.
    pub(crate) fn room(&mut self, k: &[usize], v: &[usize], dtype: DType, device: &Device)
     -> candle_core::Result<(Tensor, Tensor)> {
        let (axis, len, m) = (self.axis, self.len, k[self.axis]);
        let grow = |held: &Option<Tensor>, dims: &[usize]| -> candle_core::Result<Tensor> {
            let room = held.as_ref().map_or(Ok(0), |b| b.dim(axis))?;
            match held {
                Some(b) if len + m <= room => Ok(b.clone()),
                _ => {
                    let mut shape = dims.to_vec();
                    shape[axis] = (len + m).max(2 * room).max(Self::FIRST);
                    let bigger = Tensor::zeros(shape, dtype, device)?;
                    if let Some(b) = held {
                        crate::grad::slice_set(&bigger, b, axis, 0)?;
                    }
                    Ok(bigger)
                }
            }
        };
        let (kb, vb) = (grow(&self.k, k)?, grow(&self.v, v)?);
        (self.k, self.v) = (Some(kb.clone()), Some(vb.clone()));
        Ok((kb, vb))
    }

    /// Count `m` positions written after the ones held, and return all of
    /// them.
    pub(crate) fn advance(&mut self, m: usize) -> candle_core::Result<(Tensor, Tensor)> {
        let (Some(k), Some(v)) = (&self.k, &self.v) else {
            candle_core::bail!("the cache advanced with no room made")
        };
        self.len += m;
        Ok((k.narrow(self.axis, 0, self.len)?, v.narrow(self.axis, 0, self.len)?))
    }

    /// Forget everything after `len` positions. The room stays for the next
    /// turn of a conversation, except at zero, which gives the memory back.
    pub(crate) fn truncate(&mut self, len: usize) {
        self.len = self.len.min(len);
        if self.len == 0 {
            (self.k, self.v) = (None, None);
        }
    }
}

// ---------------------------------------------------------------------------
// Reading the checkpoint, and noticing what was not read
// ---------------------------------------------------------------------------

/// A [`VarBuilder`] that remembers every name it was asked for.
///
/// The bug this exists to prevent was not a wrong answer but a question never
/// asked: Qwen3's `self_attn.q_norm.weight` sat in the checkpoint unread, and a
/// `VarBuilder` has no opinion about tensors nobody wants. The model loaded,
/// reported the right parameter count, ran at full speed, and talked nonsense.
///
/// So every read goes through here and the names pile up in one set, which
/// [`unread`] subtracts from the checkpoint's own list at the end of the load.
/// The set is shared by `Rc` rather than copied, so however deep the prefixes
/// nest there is one record — and the only way to add a weight to this backend
/// is to read it through a `Reader`, which registers it without being asked to.
pub(crate) struct Reader<'a> {
    vb: VarBuilder<'a>,
    seen: Rc<RefCell<HashSet<String>>>,
    /// Whole subtrees this backend knows about and does not implement, by the
    /// prefix the checkpoint files them under.
    ///
    /// By prefix rather than by name because the alternative is a list of those
    /// tensors kept in this crate, and a list that has to be remembered is what
    /// went wrong in the first place. DeepSeek V3's multi-token-prediction head
    /// is the case this exists for.
    skipped: Rc<RefCell<Vec<String>>>,
    /// A LoRA fused into what is read; see [`Lora`].
    lora: Option<Rc<Lora>>,
    /// The checkpoint, when it is a GGUF: where a matrix already in blocks
    /// is read from as blocks ([`Reader::blocks`]).
    gguf: Option<Arc<crate::gguf::Gguf>>,
    /// Where the linear layers read through it register for LoRAs applied at
    /// run time ([`crate::image::lora`]).
    adapters: Option<crate::image::lora::Part>,
    /// The checkpoint again, when it holds LittleBit factors: they are
    /// `int32` words that a `VarBuilder` would read as numbers, so they are
    /// read through the CPU engine's reader instead ([`Reader::factored`]).
    factors: Option<Rc<kvad::weights::Checkpoint>>,
}

/// A LoRA, fused into each weight it adapts as the weight is read:
/// `W + strength · B·A`.
///
/// LTX-2.5's distilled LoRA is how its dev model makes its second stage,
/// and it is fused before quantising, as the reference fuses it into the
/// bf16 weights before anything runs: in f32, then rounded to the
/// checkpoint's dtype, `stored`, once, whatever dtype the rest of the load
/// reads in. Kept in f32 instead, a DiT's first two blocks came out 55–62 dB
/// from the reference's in f32, where they are 110 dB and more otherwise. So a quantised cache of the fused model is written once, and
/// a load that reads that cache never comes here.
///
/// A LoRA's names are the model's, with `strip` taken off the front, and
/// `.lora_A.weight` and `.lora_B.weight` for `.weight`; its `alpha / rank`
/// scale is 1 (checked at [`Lora::open`]).
pub(crate) struct Lora {
    st: candle_core::safetensors::MmapedSafetensors,
    strength: f64,
    strip: String,
    stored: DType,
    /// Where the product `B·A` is taken: a rank-450 product over the whole
    /// DiT is about 20 TFLOP, seconds on the GPU and minutes on the host.
    device: Device,
    /// The A–B pairs fused so far, to say at the end if any was not.
    fused: RefCell<usize>,
    pairs: usize,
}

impl Lora {
    pub(crate) fn open(path: &std::path::Path, strength: f64, strip: &str, stored: DType, device: &Device) -> Res<Self> {
        // SAFETY: a read-only file in the Hub's cache, as every other here.
        let st = unsafe { candle_core::safetensors::MmapedSafetensors::new(path)? };
        let names: Vec<String> = st.tensors().into_iter().map(|(n, _)| n).collect();
        let pairs = names.iter().filter(|n| n.ends_with(".lora_A.weight")).count();
        if pairs == 0 || names.len() != 2 * pairs {
            return Err(format!("{}: {} tensors, of which {pairs} are LoRA A factors: not a plain LoRA", path.display(), names.len()).into());
        }
        // alpha / rank, where the file says; kvad fuses at a scale of one.
        let meta = crate::video::metadata_raw(path)?;
        if let (Some(a), Some(r)) = (meta.get("lora_alpha"), meta.get("lora_rank")) {
            if a != r {
                return Err(format!("{}: alpha {a} over rank {r}, and only a scale of one is implemented", path.display()).into());
            }
        }
        Ok(Lora { st, strength, strip: strip.to_string(), stored, device: device.clone(), fused: RefCell::new(0), pairs })
    }

    /// `w`, read as `name`, with this LoRA's product added if it adapts it.
    fn fuse(&self, name: &str, w: Tensor) -> candle_core::Result<Tensor> {
        let Some(base) = name.strip_suffix(".weight").and_then(|n| n.strip_prefix(self.strip.as_str())) else {
            return Ok(w);
        };
        let (Ok(a), Ok(b)) = (self.st.load(&format!("{base}.lora_A.weight"), &self.device), self.st.load(&format!("{base}.lora_B.weight"), &self.device)) else {
            return Ok(w);
        };
        let f = |t: Tensor| t.to_dtype(DType::F32);
        // (B · strength) · A in f32, plus the weight, rounded once.
        let delta = (f(b)? * self.strength)?.matmul(&f(a)?)?.to_device(w.device())?;
        if delta.dims() != w.dims() {
            candle_core::bail!("{name}: the LoRA's product is {:?} and the weight {:?}", delta.dims(), w.dims());
        }
        *self.fused.borrow_mut() += 1;
        (delta + f(w.clone())?)?.to_dtype(self.stored)?.to_dtype(w.dtype())
    }

    /// The pairs this LoRA holds that no read asked for: a LoRA meant for
    /// another model, or a part of this one not loaded.
    pub(crate) fn unused(&self) -> usize {
        self.pairs - *self.fused.borrow()
    }
}

impl<'a> Reader<'a> {
    pub(crate) fn new(vb: VarBuilder<'a>) -> Self {
        Reader {
            vb,
            seen: Rc::new(RefCell::new(HashSet::new())),
            skipped: Rc::new(RefCell::new(Vec::new())),
            lora: None,
            gguf: None,
            adapters: None,
            factors: None,
        }
    }

    /// The same reader, able to read LittleBit factors from `paths` where
    /// they hold any. Opening reads the headers only.
    pub(crate) fn with_littlebit(self, paths: &[std::path::PathBuf]) -> Res<Self> {
        let ckpt = kvad::weights::Checkpoint::open(paths)?;
        let any = ckpt.names().any(|n| n.ends_with(".U_packed") || n.ends_with(".U"));
        Ok(Reader { factors: any.then(|| Rc::new(ckpt)), ..self })
    }

    /// The factors of `name`, a `{stem}.weight`, if the checkpoint stores it
    /// as LittleBit factors; every tensor under `{stem}.` recorded as read,
    /// bookkeeping scalars included.
    pub(crate) fn factored(&self, name: &str) -> Res<Option<kvad::littlebit::Factored>> {
        let Some(ckpt) = &self.factors else { return Ok(None) };
        let full = self.full(name);
        let Some(stem) = full.strip_suffix(".weight") else { return Ok(None) };
        let Some(f) = kvad::littlebit::read(ckpt, stem)? else { return Ok(None) };
        let under = format!("{stem}.");
        self.seen.borrow_mut().extend(ckpt.names().filter(|n| n.starts_with(&under)).map(str::to_string));
        Ok(Some(f))
    }

    /// A reader over a GGUF file: its plain tensors read in `dtype`, like
    /// any checkpoint's, and its quantised matrices offered as they are.
    pub(crate) fn gguf(file: Arc<crate::gguf::Gguf>, dtype: DType) -> Self {
        let vb = VarBuilder::from_backend(Box::new(crate::gguf::Shared(Arc::clone(&file))), dtype, Device::Cpu);
        Reader { gguf: Some(file), ..Reader::new(vb) }
    }

    /// `name`'s blocks, when the checkpoint holds it quantised already, as
    /// a matrix of `shape`, and recorded as read. `None` means it is plain
    /// numbers, which [`Reader::get`] reads and records.
    pub(crate) fn blocks(&self, name: &str, shape: &[usize]) -> candle_core::Result<Option<(GgmlDType, crate::gguf::Bytes)>> {
        let Some(g) = &self.gguf else { return Ok(None) };
        let b = g.blocks(&self.full(name), shape)?;
        if b.is_some() {
            self.record(name);
            if self.lora.is_some() {
                candle_core::bail!("{}: a LoRA cannot be fused into a matrix that is already quantised", self.full(name));
            }
        }
        Ok(b)
    }

    /// The same reader, with `lora` fused into every weight it adapts.
    pub(crate) fn with_lora(self, lora: Rc<Lora>) -> Self {
        Reader { lora: Some(lora), ..self }
    }

    /// The same reader, its linear layers and convolutions registered as
    /// `part` of a model's adapters, for LoRAs applied at run time.
    pub(crate) fn with_adapters(self, part: crate::image::lora::Part) -> Self {
        Reader { adapters: Some(part), ..self }
    }

    pub(crate) fn adapters(&self) -> Option<&crate::image::lora::Part> {
        self.adapters.as_ref()
    }

    /// Descend into a prefix, keeping the shared record.
    pub(crate) fn pp(&self, s: impl std::fmt::Display) -> Self {
        Reader {
            vb: self.vb.pp(s.to_string()),
            seen: Rc::clone(&self.seen),
            skipped: Rc::clone(&self.skipped),
            lora: self.lora.clone(),
            gguf: self.gguf.clone(),
            adapters: self.adapters.clone(),
            factors: self.factors.clone(),
        }
    }

    /// The name this read is really about, prefixes and all — the spelling the
    /// checkpoint uses, and so the one worth recording.
    pub(crate) fn full(&self, name: &str) -> String {
        let prefix = self.vb.prefix();
        if prefix.is_empty() {
            name.to_string()
        } else {
            format!("{prefix}.{name}")
        }
    }

    /// Note that this backend knows about `name`.
    ///
    /// Every read calls this, and it is also called on its own for a tensor
    /// this backend knows about and deliberately does not use: the duplicate
    /// `lm_head.weight` in a tied checkpoint. Reading that one to satisfy the
    /// guard would move 300 MB for nothing, and leaving it out would make the
    /// guard refuse a model that is perfectly correct — so what the set records
    /// is the *decision*, which is what it was always about.
    pub(crate) fn record(&self, name: &str) {
        self.seen.borrow_mut().insert(self.full(name));
    }

    pub(crate) fn get(
        &self,
        shape: impl Into<candle_core::Shape>,
        name: &str,
    ) -> candle_core::Result<Tensor> {
        self.record(name);
        let w = self.vb.get(shape, name).map_err(|e| self.why_missing(name, e))?;
        match &self.lora {
            Some(l) => l.fuse(&self.full(name), w),
            None => Ok(w),
        }
    }

    /// The error for a weight that could not be read, saying why when the
    /// reason is that the checkpoint stores it as LittleBit factors.
    ///
    /// This backend runs those on Metal, for the models whose loaders open
    /// the checkpoint for them ([`Reader::with_littlebit`]); anywhere else,
    /// "cannot find tensor q_proj.weight" about a file whose `q_proj` is
    /// sitting right there would send someone looking in the wrong place.
    fn why_missing(&self, name: &str, e: candle_core::Error) -> candle_core::Error {
        let factors = match name.strip_suffix("weight") {
            Some("") => "U_packed".to_string(),
            Some(stem) if stem.ends_with('.') => format!("{stem}U_packed"),
            _ => return e,
        };
        if self.vb.contains_tensor(&factors) {
            return candle_core::Error::Msg(format!(
                "`{}` is stored as LittleBit factors, which this backend runs only on Metal, \
                 for Llama-family models: load it there, or on the CPU backend",
                self.full(name)
            ));
        }
        e
    }

    /// A depthwise convolution's filters, as `[channels, kernel]`.
    ///
    /// PyTorch stores a `Conv1d` with `groups = channels` as
    /// `[channels, 1, kernel]` — the middle axis is the input channels *per
    /// group*, which is one, and it carries nothing. The test fixtures write
    /// the two-dimensional spelling and the real checkpoints write the three,
    /// so both are accepted and the caller gets the shape it can use.
    pub(crate) fn conv(
        &self,
        channels: usize,
        kernel: usize,
        name: &str,
    ) -> candle_core::Result<Tensor> {
        match self.get((channels, kernel), name) {
            Ok(t) => Ok(t),
            Err(flat) => match self.vb.get((channels, 1, kernel), name) {
                Ok(t) => t.reshape((channels, kernel)),
                // The two-dimensional read is the one worth reporting: a
                // checkpoint that has neither shape has the wrong width, and
                // that is what the caller needs to be told.
                Err(_) => Err(flat),
            },
        }
    }

    /// A tensor this model may not have: a bias Qwen2 carries and Llama does
    /// not, an untied output head.
    ///
    /// Recorded whether or not it is there, because the set means *names this
    /// backend knows about*, not *names it found*. A bias that is absent is
    /// absent from the checkpoint too, so recording it costs nothing — and
    /// recording only the hits would make every optional weight in every model
    /// that lacks it look unread.
    pub(crate) fn try_get(&self, shape: impl Into<candle_core::Shape>, name: &str) -> Option<Tensor> {
        self.get(shape, name).ok()
    }

    /// Note a whole subtree this backend deliberately does not implement.
    ///
    /// `prefix` is relative to this reader, so a prefix under `model` reads the
    /// same here as the names around it do.
    pub(crate) fn skip_under(&self, prefix: &str) {
        self.skipped.borrow_mut().push(self.full(prefix));
        // A LoRA may adapt what is skipped: SDXL's reads CLIP-L's last
        // layer, which SDXL never computes. Its pairs there are known, and
        // change nothing, as in the reference.
        if let Some(part) = &self.adapters {
            part.inert(&self.full(prefix));
        }
    }

    pub(crate) fn seen(&self) -> HashSet<String> {
        self.seen.borrow().clone()
    }

    pub(crate) fn skipped(&self) -> Vec<String> {
        self.skipped.borrow().clone()
    }
}

/// Tensors the checkpoint holds that nothing in [`GpuLlama::load`] asked for.
///
/// Reopening the files costs one pass over the safetensors headers and reads no
/// tensor data — a rounding error against the load itself. The names come from
/// the file rather than from a list kept in this crate, which is the whole
/// point: a list would have to be remembered, and forgetting is what went
/// wrong.
pub(crate) fn unread(
    paths: &[std::path::PathBuf],
    seen: &HashSet<String>,
    skipped: &[String],
) -> Res<Vec<String>> {
    let ckpt = kvad::weights::Checkpoint::open(paths)?;
    let mut left: Vec<String> = ckpt
        .names()
        .filter(|n| !seen.contains(*n) && !kvad::weights::derived(n))
        .filter(|n| !skipped.iter().any(|p| n.starts_with(p.as_str())))
        .map(str::to_string)
        .collect();
    left.sort();
    Ok(left)
}

/// `y = proj(x) (+ b)`.
pub(crate) fn linear(x: &Tensor, w: &Proj, b: Option<&Tensor>) -> candle_core::Result<Tensor> {
    let y = w.forward(x)?;
    match b {
        Some(b) => y.broadcast_add(b),
        None => Ok(y),
    }
}

pub fn dtype_name(d: DType) -> &'static str {
    match d {
        DType::F32 => "f32",
        DType::F16 => "f16",
        DType::BF16 => "bf16",
        other => match other {
            DType::U8 => "u8",
            DType::U32 => "u32",
            DType::I64 => "i64",
            _ => "?",
        },
    }
}

pub fn ggml_name(d: GgmlDType) -> &'static str {
    match d {
        GgmlDType::Q8_0 => "q8",
        GgmlDType::Q4_0 => "q4",
        GgmlDType::Q4K => "q4k",
        GgmlDType::Q6K => "q6k",
        _ => "quant",
    }
}

/// Additive causal mask, `[1, 1, m, total]`: zero where a query may attend,
/// -inf where it may not.
///
/// The CPU engine never needed this — its cache only ever contained earlier
/// positions, so "causal" was free. Here the whole batch is one matmul, so the
/// future has to be masked out explicitly.
pub(crate) fn causal_mask(
    m: usize,
    pos0: usize,
    device: &Device,
    dtype: DType,
) -> candle_core::Result<Tensor> {
    let total = pos0 + m;
    let mut data = vec![0f32; m * total];
    for i in 0..m {
        for j in (pos0 + i + 1)..total {
            data[i * total + j] = f32::NEG_INFINITY;
        }
    }
    Tensor::from_vec(data, (1, 1, m, total), device)?.to_dtype(dtype)
}

/// Refuse a quantisation whose block size does not divide the model.
///
/// Every quantised format works in blocks along the contraction axis, and
/// k-quants use a 256-wide super-block. A model whose dimensions are not a
/// multiple of that simply cannot use them — Qwen2.5-0.5B is 896 wide, which
/// is fine for q8 and q4 (32) and hopeless for q4k. Candle reports it per
/// tensor, deep in the load; better to say it once, up front, and name the
/// alternative.
pub(crate) fn check_block(quant: Option<GgmlDType>, dims: &[(&str, usize)]) -> Res<()> {
    let Some(gd) = quant else { return Ok(()) };
    let block = gd.block_size();
    if let Some((what, n)) = dims.iter().find(|(_, n)| n % block != 0) {
        return Err(format!(
            "{} needs dimensions divisible by {block}, but this model's {what} is {n}.\n\
             Try --quant q8 or --quant q4, whose blocks are 32.",
            ggml_name(gd)
        )
        .into());
    }
    Ok(())
}

/// Waits for everything queued on `device`, and fails if any of it failed.
///
/// A plain `synchronize` misses a failure on Metal. candle 0.11.0's
/// (`candle-metal-kernels`, `Commands::flush_and_wait`) commits the current
/// command buffer and waits on the last one in flight, but reads that
/// one's status only *before* the wait: a buffer still running when asked,
/// which then fails, is taken off the list with its error unread. Earlier
/// buffers, done by then, are checked; the last is the one most often
/// still running. Nothing is said, and the outputs hold whatever their
/// buffers held: zeros if fresh, or — the pool hands a buffer dropped since
/// the last wait to the next tensor that fits — a stale tensor's numbers,
/// which no look at the numbers could tell from real ones. Only the error
/// can.
///
/// A readback waits another way (`flush_and_wait_current`). It too reads
/// the status before its wait, but it keeps every buffer that has not
/// completed on the list, and a synchronise after it finds that buffer done
/// and failed, and says so. So this reads one byte back, then synchronises.
///
/// Not tried against a real failure: none that could be made safely here.
/// An out-of-bounds read or write, a purged buffer and an oversized
/// dispatch all complete on Apple's GPUs; only running past the watchdog
/// or out of memory fails a buffer, and running out of memory has taken
/// this machine down. The argument is candle's source, read.
///
/// candle has fixed it since: `ensure_completed` reads the status again
/// after its wait (huggingface/candle#3862, merged 2026-08-14, after 0.11.0
/// and in no release yet). On a candle with it, a plain synchronise says
/// so itself, and [`drain`] can be `device.synchronize()` again: the
/// readback, and this paragraph's reason for it, go.
pub(crate) fn settle(device: &Device) -> candle_core::Result<()> {
    drain(device)?;
    report_failures(device)
}

/// `work`, with an autorelease pool of its own that is emptied when it
/// returns. Nothing but `work` itself anywhere but on macOS.
///
/// Metal hands back some of what it makes, a command buffer, an encoder,
/// *autoreleased*: not freed when the caller lets go, but when the nearest
/// pool on the thread is emptied. An app's main thread empties one every
/// turn of its event loop. A thread in a command-line program has no pool
/// at all, and what is autoreleased on it is never freed: a training run
/// grew by 5 MB a step, 6 GB over a thousand, until each step was given a
/// pool. Anything that runs for many steps on one thread wants one a step.
///
/// Inference leaks less and as surely: 1.5 kB a decoded token, 160 kB an
/// image. So every `Session::forward` has a pool, every image
/// (`lora::painting`), and every video and each of its steps
/// (`ltx_sample`). `examples/pool_drift` measures it.
///
/// And every pool is a turn at the device: see [`alone`].
pub fn pooled<T>(work: impl FnOnce() -> T) -> T {
    alone(|| {
        #[cfg(target_os = "macos")]
        return objc2::rc::autoreleasepool(|_| work());
        #[cfg(not(target_os = "macos"))]
        work()
    })
}

/// An autorelease pool and no turn at the device: for Metal work that
/// goes nowhere near candle, which is the only work that may run beside
/// a model.
pub(crate) fn pool_only<T>(work: impl FnOnce() -> T) -> T {
    #[cfg(target_os = "macos")]
    return objc2::rc::autoreleasepool(|_| work());
    #[cfg(not(target_os = "macos"))]
    work()
}

/// One thread at the device at a time.
static TURN: std::sync::Mutex<()> = std::sync::Mutex::new(());

thread_local! {
    /// Whether this thread has the turn already: a pass inside a pass.
    static HAS_TURN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Gives the turn back when the outermost holder is done, however it ends.
struct Turn;

impl Drop for Turn {
    fn drop(&mut self) {
        HAS_TURN.with(|has| has.set(false));
    }
}

/// Run `work` with the device to this thread alone.
///
/// candle's Metal backend is not safe for two threads at once. Its pool of
/// buffers is swept on every readback, and two threads sweeping it release
/// the same buffer twice: a segfault in `drop_unused_buffers`, found when a
/// thread kept the GPU warm beside the one running a model. While a
/// process had one model and one thread, nothing could meet. A server that
/// holds layers for another machine has a worker's thread beside its own
/// engine's, and a stage keeps a thread of its own between tokens
/// (`model::stage`'s `Warm`).
///
/// So everything that runs on the device takes a turn, and since every
/// pass, image and step already has a [`pooled`], that is where the turn
/// is taken. A thread that has it keeps it through whatever it calls.
pub fn alone<T>(work: impl FnOnce() -> T) -> T {
    if HAS_TURN.with(|has| has.get()) {
        return work();
    }
    let _held = TURN.lock().unwrap_or_else(|e| e.into_inner());
    HAS_TURN.with(|has| has.set(true));
    let _turn = Turn;
    work()
}


/// [`settle`]'s first half: waits for everything queued on `device`, on
/// Metal by a one-byte readback, which keeps a command buffer that failed
/// for [`report_failures`] to find. As long as a synchronise, so the
/// profiler times with it (`prof::span`) and reports after its clock stops.
pub(crate) fn drain(device: &Device) -> candle_core::Result<()> {
    match device.is_metal() {
        true => Tensor::zeros(1, DType::U8, device)?.to_vec1::<u8>().map(|_| ()),
        false => device.synchronize(),
    }
}

/// [`settle`]'s second half, for just after a readback: the synchronise
/// that finds a command buffer the readback kept because it failed, and
/// says so. A readback alone never does. The work is done by then, so it
/// waits for nothing; LLM decoding runs it once a token, after the logits.
pub(crate) fn report_failures(device: &Device) -> candle_core::Result<()> {
    device.synchronize().map_err(|e| {
        candle_core::Error::Msg(format!(
            "work on the GPU failed ({e}), most likely for want of memory, so what it made is not used. Free some \
             memory (another model loaded?) and try again"
        ))
    })
}

/// What a loaded model calls the place it runs: `metal bf16`, `cpu q8`.
pub(crate) fn label(device: &Device, dtype: DType, quant: Option<GgmlDType>) -> String {
    let kind = if device.is_metal() {
        "metal"
    } else if device.is_cuda() {
        "cuda"
    } else {
        "cpu"
    };
    match quant {
        None => format!("{kind} {}", dtype_name(dtype)),
        Some(q) => format!("{kind} {}", ggml_name(q)),
    }
}

/// The message a load gives when the checkpoint holds weights nobody read.
pub(crate) fn unread_error(arch: &str, left: &[String]) -> String {
    format!(
        "this checkpoint holds {} tensor(s) that the GPU backend's `{arch}` loader never \
         reads:\n  {}\n\
         A weight nobody reads is a piece of the model that is not running — a wrong\n\
         answer at full speed rather than an error, which is how Qwen3's per-head Q/K\n\
         norms were missed. Run it on the CPU engine instead:  kvad run",
        left.len(),
        kvad::weights::collapsed(left).join("\n  ")
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::quantized::GgmlDType;

    /// `settle` waits for what is queued and passes when none of it failed,
    /// on the CPU and on Metal, and what was queued is there after it. That
    /// it fails when a command buffer did is candle's source read, not
    /// tested: see `settle` for why.
    #[test]
    fn settle_waits_and_passes_when_nothing_failed() {
        let mut devices = vec![Device::Cpu];
        if let Ok(metal) = Device::new_metal(0) {
            devices.push(metal);
        }
        for dev in devices {
            let y = (Tensor::ones((256, 256), DType::F32, &dev).unwrap() * 3.0).unwrap();
            settle(&dev).unwrap();
            assert_eq!(y.sum_all().unwrap().to_scalar::<f32>().unwrap(), 3.0 * 256.0 * 256.0);
            settle(&dev).unwrap();
        }
    }

    /// A quantised projection of rows taken from the middle of a tensor gives
    /// those rows' answers, not the first rows' — see `Proj::forward` for the
    /// kernel that did the second.
    #[test]
    fn a_quantised_projection_reads_a_narrowed_input_from_where_it_starts() {
        let Ok(dev) = Device::new_metal(0) else {
            eprintln!("no Metal device; the kernel in question is Metal's");
            return;
        };
        let rand = |n: usize, seed: f32| -> Tensor {
            let v: Vec<f32> = (0..n).map(|i| ((i as f32 * 12.9898 + seed).sin() * 43758.547).fract() - 0.5).collect();
            Tensor::from_vec(v, n, &Device::Cpu).unwrap()
        };
        let w = rand(64 * 128, 1.0).reshape((64, 128)).unwrap();
        let q = Proj::Quant(QMatMul::from_qtensor(QTensor::quantize_onto(&w, GgmlDType::Q8_0, &dev).unwrap()).unwrap());
        let x = rand(40 * 128, 2.0).reshape((40, 128)).unwrap().to_device(&dev).unwrap();
        let whole = q.forward(&x).unwrap().to_vec2::<f32>().unwrap();
        let part = x.narrow(0, 10, 30).unwrap();
        assert_ne!(part.layout().start_offset(), 0, "the case this is about");
        let got = q.forward(&part).unwrap().to_vec2::<f32>().unwrap();
        assert_eq!(got[0], whole[10]);
        assert_eq!(got[29], whole[39]);
    }

    /// The cache holds exactly what `cat` would have: through growth, after
    /// a rewind, and from pushes of every size, on the axes both layouts use.
    #[test]
    fn the_cache_holds_what_cat_would() {
        let mut devices = vec![Device::Cpu];
        if let Ok(m) = Device::new_metal(0) {
            devices.push(m);
        }
        for dev in &devices {
            for axis in [2usize, 0] {
                let shape = |n: usize| if axis == 2 { vec![1, 2, n, 4] } else { vec![n, 6] };
                let chunk = |n: usize, seed: f32| {
                    let count: usize = shape(n).iter().product();
                    let v: Vec<f32> = (0..count).map(|i| (i as f32 * 0.37 + seed).sin()).collect();
                    Tensor::from_vec(v, shape(n), dev).unwrap()
                };
                let mut cache = KvCache::new(axis);
                let (mut ks, mut vs): (Vec<Tensor>, Vec<Tensor>) = (vec![], vec![]);
                // One big prompt, single tokens across the first growth, a
                // chunk across the second, a rewind, and more after it.
                let mut steps: Vec<usize> = vec![200];
                steps.extend(std::iter::repeat(1).take(80));
                steps.push(300);
                for (i, &n) in steps.iter().enumerate() {
                    let (k, v) = (chunk(n, i as f32), chunk(n, 100.0 + i as f32));
                    let (gk, gv) = cache.push(&k, &v).unwrap();
                    ks.push(k);
                    vs.push(v);
                    let want_k = Tensor::cat(&ks.iter().collect::<Vec<_>>(), axis).unwrap();
                    let want_v = Tensor::cat(&vs.iter().collect::<Vec<_>>(), axis).unwrap();
                    assert_eq!(cache.len(), want_k.dim(axis).unwrap());
                    let flat = |t: &Tensor| t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
                    assert_eq!(flat(&gk.contiguous().unwrap()), flat(&want_k), "axis {axis}, step {i}");
                    assert_eq!(flat(&gv.contiguous().unwrap()), flat(&want_v), "axis {axis}, step {i}");
                }
                // Rewind to 150, then push again: the tail is written over.
                cache.truncate(150);
                let (k, v) = (chunk(3, 7.0), chunk(3, 8.0));
                let (gk, _) = cache.push(&k, &v).unwrap();
                let whole = Tensor::cat(&ks.iter().collect::<Vec<_>>(), axis).unwrap();
                let want = Tensor::cat(&[&whole.narrow(axis, 0, 150).unwrap(), &k], axis).unwrap();
                assert_eq!(
                    gk.contiguous().unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap(),
                    want.flatten_all().unwrap().to_vec1::<f32>().unwrap()
                );
                cache.truncate(0);
                assert_eq!(cache.len(), 0);
            }
        }
    }


    /// A cache kept in another dtype holds what `cat` would, cast.
    #[test]
    fn a_cache_kept_in_f16_holds_the_cast() {
        let mut devices = vec![Device::Cpu];
        if let Ok(m) = Device::new_metal(0) {
            devices.push(m);
        }
        for dev in &devices {
            let mut cache = KvCache::new(2).stored_as(Some(DType::F16));
            let mut ks = Vec::new();
            for (i, n) in [300usize, 1, 1, 40].into_iter().enumerate() {
                let v: Vec<f32> = (0..2 * n * 4).map(|j| (j as f32 * 0.11 + i as f32).cos() * 30.0).collect();
                let k = Tensor::from_vec(v, (1, 2, n, 4), dev).unwrap();
                let (gk, gv) = cache.push(&k, &k).unwrap();
                assert_eq!((gk.dtype(), gv.dtype()), (DType::F16, DType::F16));
                ks.push(k);
                let want = Tensor::cat(&ks.iter().collect::<Vec<_>>(), 2).unwrap().to_dtype(DType::F16).unwrap();
                let flat = |t: &Tensor| t.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
                assert_eq!(flat(&gk.contiguous().unwrap()), flat(&want));
            }
        }
    }

}
