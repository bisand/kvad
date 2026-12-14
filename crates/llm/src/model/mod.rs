//! Model architectures, and the parts they have in common.
//!
//! # What is actually shared
//!
//! GPT-2 (2019) and the Llama family (2023 onwards) look different in every
//! sub-component, and yet:
//!
//! ```text
//!   x = embed(token)
//!   repeat n_layer times:
//!       x = x + Attention(Norm(x))
//!       x = x + MLP(Norm(x))
//!   logits = Norm(x) @ embedding_matrixᵀ
//! ```
//!
//! is still exactly the shape of both. The residual stream, the alternation of
//! "tokens talk to each other" and "each token thinks alone", the final
//! projection back to vocabulary — none of it moved. What changed was the
//! *contents* of `Norm`, `MLP`, and how position gets into `Attention`.
//!
//! So this module holds the skeleton — [`Spec`], [`KvCache`], [`attend`] — and
//! the architecture modules supply the rest. Reading `gpt2.rs` first is
//! recommended: it is the simplest of them, and `llama.rs` is written to be
//! read as a diff against it. `deepseek.rs` is a diff against *that*, and is
//! where the skeleton stops being enough.
//!
//! Which of them a build contains is a Cargo feature; see [`arch`], which is
//! also where to look when adding one.

pub mod arch;
#[cfg(feature = "arch-deepseek")]
pub mod deepseek;

/// What a block does after it has attended, shared by every architecture
/// that has experts.
pub mod ffn;
#[cfg(feature = "arch-gpt2")]
pub mod gpt2;
#[cfg(feature = "arch-llama")]
pub mod llama;
#[cfg(feature = "arch-nemotron-h")]
pub mod nemotron_h;
#[cfg(feature = "arch-qwen3-5")]
pub mod qwen3_5;

pub use arch::{Arch, Architecture};

use crate::tensor::{dot, softmax_inplace, Rope};
use crate::weights::read_json;
use rayon::prelude::*;
use std::path::Path;
use std::sync::Arc;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

/// Everything the runtime needs to know about a model, normalised across
/// architectures so the rest of the program does not have to branch.
#[derive(Debug, Clone)]
pub struct Spec {
    pub arch: Arch,
    pub n_layer: usize,
    pub n_head: usize,
    /// Number of *key/value* heads. Equal to `n_head` for ordinary multi-head
    /// attention; smaller under grouped-query attention.
    pub n_kv_head: usize,
    pub n_embd: usize,
    pub head_dim: usize,
    pub n_ctx: usize,
    pub vocab_size: usize,
    /// Width of the MLP's hidden layer.
    ///
    /// The hand-written loader never needed this — it reads each matrix's
    /// shape straight from the checkpoint. A framework that allocates tensors
    /// up front has to be told.
    pub intermediate: usize,
    pub eps: f32,
    pub rope_theta: f32,
    pub tie_embeddings: bool,
    /// How wide one position's worth of cache is, in each of the two streams.
    ///
    /// Ordinary attention stores a key and a value, both [`Spec::kv_dim`]
    /// wide, and for every architecture here but one that is what this says.
    /// DeepSeek's latent attention stores something else, in two streams of
    /// different widths, which is why this is a field the architecture sets
    /// rather than a number the skeleton computes.
    pub cache: CacheLayout,
    /// The model's `config.json`, as it was read.
    ///
    /// Everything above this line is a field most of the Hub agrees on.
    /// Everything an architecture needs and nobody else has heard of —
    /// `kv_lora_rank`, `n_routed_experts`, `first_k_dense_replace` — is read
    /// from here, by the module that knows what it means.
    pub config: Json,
}

/// What one layer keeps between tokens.
///
/// Two different things, and the difference is the whole of why
/// [`KvCache::truncate`] cannot always do what it is asked. `k` and `v` are
/// widths *per position*: the cache holds one row of each per token, and a
/// prefix's state is exactly the rows belonging to that prefix. `state` is a
/// width *per layer*: one vector however long the sequence is, carrying
/// everything the layer has read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheShape {
    pub k: usize,
    pub v: usize,
    /// A recurrent state that does not grow with position, as the linear
    /// layers of every architecture released since Qwen3 carry — three
    /// layers in four, with ordinary attention on the fourth.
    ///
    /// Zero for every architecture this engine runs today, which is why
    /// [`CacheShape::kv`] exists to say so in one word.
    pub state: usize,
}

impl CacheShape {
    /// Keys and values, and no recurrent state: the ordinary answer.
    pub const fn kv(k: usize, v: usize) -> Self {
        CacheShape { k, v, state: 0 }
    }

    /// A recurrent state and nothing per position: a linear-attention layer.
    pub const fn recurrent(state: usize) -> Self {
        CacheShape { k: 0, v: 0, state }
    }

    /// Bytes one layer keeps at `len` positions, in f32 as this engine keeps
    /// them.
    pub fn bytes(&self, len: usize) -> usize {
        let f = std::mem::size_of::<f32>();
        self.bytes_as(len, f, f)
    }

    /// The same, with each cached key and value number `number` bytes wide
    /// and each number of the recurrent state `state` bytes wide. A GPU
    /// backend keeps neither in f32 as a rule, and not always the two alike:
    /// see [`Session::kv_number_bytes`] and [`Session::state_number_bytes`].
    pub fn bytes_as(&self, len: usize, number: usize, state: usize) -> usize {
        len * (self.k + self.v) * number + self.state * state
    }
}

/// What *every* layer keeps, which is not always the same thing.
///
/// One shape sufficed while every layer of a model did the same thing. Qwen3.8
/// is the first here that does not: sixteen of its sixty-four layers are
/// ordinary attention holding keys and values, and the other forty-eight are
/// linear-attention layers holding a recurrent state and nothing per position.
/// No single [`CacheShape`] describes that, so the layout carries one per
/// layer when it has to and one for all of them when it does not.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CacheLayout {
    /// The shape every layer has, when they all have the same one.
    uniform: CacheShape,
    /// Per layer, when they differ. Never empty when present.
    per_layer: Option<Vec<CacheShape>>,
}

impl CacheLayout {
    pub fn uniform(shape: CacheShape) -> Self {
        CacheLayout { uniform: shape, per_layer: None }
    }

    /// A layout that differs layer by layer. The `uniform` shape it reports
    /// for an out-of-range layer is the first one, which only a bug asks for.
    pub fn per_layer(shapes: Vec<CacheShape>) -> Self {
        let uniform = shapes.first().copied().unwrap_or(CacheShape::kv(0, 0));
        CacheLayout { uniform, per_layer: Some(shapes) }
    }

    /// What layer `i` keeps.
    pub fn at(&self, layer: usize) -> CacheShape {
        match &self.per_layer {
            None => self.uniform,
            Some(shapes) => shapes.get(layer).copied().unwrap_or(self.uniform),
        }
    }

    /// Bytes the whole cache holds at `len` positions, across `n_layer`
    /// layers.
    pub fn bytes(&self, n_layer: usize, len: usize) -> usize {
        let f = std::mem::size_of::<f32>();
        self.bytes_as(n_layer, len, f, f)
    }

    /// [`CacheLayout::bytes`] with keys and values `number` bytes a number,
    /// and recurrent states `state`: see [`CacheShape::bytes_as`].
    pub fn bytes_as(&self, n_layer: usize, len: usize, number: usize, state: usize) -> usize {
        match &self.per_layer {
            None => n_layer * self.uniform.bytes_as(len, number, state),
            Some(shapes) => shapes.iter().take(n_layer).map(|s| s.bytes_as(len, number, state)).sum(),
        }
    }

    /// What one more token of context costs, across every layer.
    ///
    /// The recurrent state is deliberately absent: it is a cost *per layer*
    /// and does not move when a token arrives, so no per-token figure can
    /// carry it. [`CacheLayout::bytes`] is the one that counts everything.
    pub fn bytes_per_token(&self, n_layer: usize) -> usize {
        self.bytes_per_token_as(n_layer, std::mem::size_of::<f32>())
    }

    /// [`CacheLayout::bytes_per_token`] with keys and values `number` bytes
    /// a number.
    pub fn bytes_per_token_as(&self, n_layer: usize, number: usize) -> usize {
        let per = |s: &CacheShape| (s.k + s.v) * number;
        match &self.per_layer {
            None => n_layer * per(&self.uniform),
            Some(shapes) => shapes.iter().take(n_layer).map(per).sum(),
        }
    }

    /// Whether any layer holds something that cannot be rewound.
    pub fn any_recurrent(&self) -> bool {
        match &self.per_layer {
            None => self.uniform.state > 0,
            Some(shapes) => shapes.iter().any(|s| s.state > 0),
        }
    }
}

/// A model's `config.json`, with the lookups every architecture needs.
///
/// Shared behind an `Arc` because [`Spec`] is cloned freely and a config is a
/// few kilobytes of `serde_json` tree that nobody mutates.
#[derive(Clone, Default)]
pub struct Json(Arc<serde_json::Value>);

impl Json {
    pub fn new(v: serde_json::Value) -> Self {
        Json(Arc::new(v))
    }

    pub fn get(&self, key: &str) -> Option<&serde_json::Value> {
        self.0.get(key)
    }

    /// The whole tree, for a question asked of a config wherever it came
    /// from -- [`crate::hub::Reads::of`] is asked of the Hub's copy too.
    pub fn value(&self) -> &serde_json::Value {
        &self.0
    }

    /// The first of `keys` that is present and a number.
    ///
    /// Several keys because the same quantity has different names in
    /// different eras: `n_layer` became `num_hidden_layers`, `n_embd` became
    /// `hidden_size`.
    pub fn num(&self, keys: &[&str]) -> Option<usize> {
        keys.iter().find_map(|k| self.0.get(*k)?.as_u64()).map(|n| n as usize)
    }

    pub fn float(&self, keys: &[&str]) -> Option<f32> {
        keys.iter().find_map(|k| self.0.get(*k)?.as_f64()).map(|n| n as f32)
    }

    pub fn flag(&self, key: &str) -> Option<bool> {
        self.0.get(key)?.as_bool()
    }

    pub fn text(&self, key: &str) -> Option<&str> {
        self.0.get(key)?.as_str()
    }

    /// The text half of a multimodal config, or the whole of a text one.
    ///
    /// Named for what it returns rather than for the key it reads, because
    /// [`Json::text`] already means "this key, as a string".
    ///
    /// Qwen3.8 ships as a `Qwen3_5ForConditionalGeneration`: a vision tower
    /// and a language model, with `model_type` and little else at the top and
    /// everything textual under `text_config`. Unwrapping it here means every
    /// architecture goes on reading the field names it always read, and only
    /// the discriminator is taken from the outer object — which is the right
    /// way round, because the outer `model_type` is what names the whole
    /// thing and the inner one (`qwen3_5_text`) names only a part of it.
    pub fn text_model(&self) -> Json {
        match self.0.get("text_config") {
            Some(v) if v.is_object() => Json::new(v.clone()),
            _ => self.clone(),
        }
    }

    /// A number the architecture cannot run without.
    pub fn need(&self, key: &str) -> Res<usize> {
        self.num(&[key]).ok_or_else(|| format!("config: no `{key}`").into())
    }
}

/// Terse on purpose: a `Spec` is printed in logs and in error messages, and
/// the config behind it is a few hundred lines.
impl std::fmt::Debug for Json {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("config.json")
    }
}

impl Spec {
    /// Width of one position's worth of cached keys (and of values).
    ///
    /// This is the number that grouped-query attention shrinks. Qwen2.5-0.5B
    /// has 14 query heads but only 2 KV heads, so its cache is one seventh the
    /// size it would otherwise be — which at 32k context is the difference
    /// between 3.4 GB and 0.5 GB.
    pub fn kv_dim(&self) -> usize {
        self.n_kv_head * self.head_dim
    }

    /// How many query heads share each KV head.
    pub fn group_size(&self) -> usize {
        self.n_head / self.n_kv_head
    }

    pub fn from_json(path: &Path) -> Res<Self> {
        Spec::from_config(Json::new(read_json(path)?))
    }

    /// As [`Spec::from_json`], from a config already in hand.
    ///
    /// The shared fields are read here; then the architecture is handed the
    /// half-built `Spec` to finish, because the rest of the file is written in
    /// its vocabulary and not ours.
    pub fn from_config(config: Json) -> Res<Self> {
        // `model_type` is the reliable discriminator; `architectures` is a
        // fallback for the handful of configs that omit it.
        let model_type = config
            .text("model_type")
            .map(str::to_ascii_lowercase)
            .or_else(|| {
                config.get("architectures")?.as_array()?.first()?.as_str().map(str::to_ascii_lowercase)
            })
            .ok_or("config.json has neither model_type nor architectures")?;

        let arch = Arch::from_model_type(&model_type).ok_or_else(|| {
            format!("unsupported architecture `{model_type}`.\nThis build runs: {}.", arch::supported())
        })?;

        // Everything below this line is the *text* model's shape, which for a
        // multimodal checkpoint is a level down. The architecture was chosen
        // from the outer object above, because that is what names the whole.
        let config = config.text_model();

        let n_embd = config.num(&["n_embd", "hidden_size"]).ok_or("config: no hidden size")?;
        let n_head = config.num(&["n_head", "num_attention_heads"]).ok_or("config: no head count")?;
        // Llama 3.2 states head_dim explicitly; everyone else implies it.
        let head_dim = config.num(&["head_dim"]).unwrap_or(n_embd / n_head);
        // Absent means ordinary multi-head attention.
        let n_kv_head = config.num(&["num_key_value_heads"]).unwrap_or(n_head);

        let mut spec = Spec {
            arch,
            n_layer: config.num(&["n_layer", "num_hidden_layers"]).ok_or("config: no layer count")?,
            n_head,
            n_kv_head,
            n_embd,
            head_dim,
            n_ctx: config.num(&["n_positions", "n_ctx", "max_position_embeddings"]).unwrap_or(1024),
            vocab_size: config.num(&["vocab_size"]).ok_or("config: no vocab_size")?,
            // GPT-2 does not state it; its MLP widens by 4x by construction.
            intermediate: config.num(&["intermediate_size", "n_inner"]).unwrap_or(4 * n_embd),
            eps: config.float(&["layer_norm_epsilon", "rms_norm_eps"]).unwrap_or(1e-5),
            // transformers 5 writes it inside `rope_parameters`.
            rope_theta: config
                .float(&["rope_theta"])
                .or_else(|| config.get("rope_parameters")?.get("rope_theta")?.as_f64().map(|t| t as f32))
                .unwrap_or(10000.0),
            // GPT-2 ties unconditionally and does not say so in its config.
            tie_embeddings: config.flag("tie_word_embeddings").unwrap_or(arch.is("gpt2")),
            // The ordinary answer. An architecture that caches something else
            // overwrites this in `configure`.
            cache: CacheLayout::uniform(CacheShape::kv(n_kv_head * head_dim, n_kv_head * head_dim)),
            config,
        };
        arch.configure(&mut spec)?;
        Ok(spec)
    }

    pub fn summary(&self) -> String {
        let gqa = if self.n_kv_head == self.n_head {
            String::new()
        } else {
            format!(" ({} KV heads, {}x grouped)", self.n_kv_head, self.group_size())
        };
        format!(
            "{} · {} layers · {} heads{} · {} embd · {} ctx · {} vocab",
            self.arch, self.n_layer, self.n_head, gqa, self.n_embd, self.n_ctx, self.vocab_size
        )
    }
}

/// Which part of a model one process holds.
///
/// A model is its embedding, a stack of blocks, and an output head. Cut the
/// stack and the only thing that crosses a cut is the residual stream —
/// `n_embd` floats a token — so the blocks can live on as many machines as
/// it takes to hold them. The two ends stay together, on whichever machine
/// has the tokens and wants the logits: sending the final hidden state back
/// is 32 KB a token for a 70B where sending logits would be half a megabyte,
/// and with tied embeddings the table then exists once and not twice.
///
/// A whole model is the shard with every layer and the ends, and is what
/// every load was before there was this.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shard {
    pub layers: std::ops::Range<usize>,
    /// The embedding, the final norm and the output head. Exactly one shard
    /// of a model has them.
    pub ends: bool,
}

impl Shard {
    pub fn whole(spec: &Spec) -> Shard {
        Shard { layers: 0..spec.n_layer, ends: true }
    }

    pub fn is_whole(&self, spec: &Spec) -> bool {
        *self == Shard::whole(spec)
    }

    /// `n_layer` layers in `parts` runs as near equal as they come, the
    /// first of them with the ends.
    pub fn cut(n_layer: usize, parts: usize) -> Vec<Shard> {
        let parts = parts.clamp(1, n_layer.max(1));
        (0..parts).map(|i| Shard { layers: i * n_layer / parts..(i + 1) * n_layer / parts, ends: i == 0 }).collect()
    }

    /// Whether a tensor of the checkpoint, by its name, is this shard's to
    /// read: a layer's if the layer is one of these, and anything that is
    /// no layer's — the embedding, the final norm, the head — if this
    /// shard has the ends.
    ///
    /// By name and for every architecture at once, because this is asked
    /// before a model exists to ask: it decides which files of a checkpoint
    /// a machine downloads. A layer's tensors are filed under `layers.N.`
    /// by everything since GPT-2, which files them under `h.N.`.
    pub fn wants(&self, tensor: &str) -> bool {
        let mut parts = tensor.split('.');
        while let Some(part) = parts.next() {
            if part == "layers" || part == "h" {
                if let Some(Ok(layer)) = parts.clone().next().map(str::parse::<usize>) {
                    return self.layers.contains(&layer);
                }
            }
        }
        self.ends
    }

    /// As a cache file is tagged: `layers-15-30`, and `-ends` after it
    /// where the shard has them.
    pub fn tag(&self) -> String {
        format!("layers-{}-{}{}", self.layers.start, self.layers.end, if self.ends { "-ends" } else { "" })
    }

    /// Whether these, in this order, are one model: every layer once, in
    /// order, and the ends exactly once.
    pub fn check(shards: &[Shard], n_layer: usize) -> Res<()> {
        let mut next = 0;
        for shard in shards {
            if shard.layers.start != next {
                let what = if shard.layers.start < next { "twice" } else { "nowhere" };
                return Err(format!("layer {} is {what}: the split has to cover every layer once, in order", shard.layers.start.min(next)).into());
            }
            next = shard.layers.end.max(next);
        }
        if next != n_layer {
            return Err(format!("the split covers {next} layers of {n_layer}").into());
        }
        match shards.iter().filter(|s| s.ends).count() {
            1 => Ok(()),
            n => Err(format!("{n} shards hold the embedding and the output head, and exactly one has to").into()),
        }
    }
}

impl std::fmt::Display for Shard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "layers {}..{}{}", self.layers.start, self.layers.end, if self.ends { " and the ends" } else { "" })
    }
}

/// The interface the runtime talks to. Two implementations, one shape.
///
/// # The three methods a model splits into
///
/// [`Transformer::embed`], [`Transformer::blocks`] and [`Transformer::head`]
/// are a forward pass in three pieces, and an architecture that has them
/// says so with [`Transformer::splits`]. `forward_batch` and
/// `forward_batch_all` are then those three in a row and nothing else, which
/// is the property everything about a cluster rests on: a model run as
/// several shards does the same arithmetic in the same order as the model
/// run whole, because the model run whole *is* the three calls.
pub trait Transformer: Send + Sync {
    fn spec(&self) -> &Spec;

    /// The part of the model this is. Everything, unless it was loaded as
    /// less.
    fn shard(&self) -> Shard {
        Shard::whole(self.spec())
    }

    /// Whether this architecture has the three methods below. One that does
    /// not runs whole and only whole.
    fn splits(&self) -> bool {
        false
    }

    /// Tokens into rows of the residual stream: `tokens.len()` rows of
    /// `n_embd`, the first of them at position `pos0` of its sequence. Needs
    /// the ends.
    ///
    /// The position is here for the one architecture that adds it at the
    /// door. Everything since GPT-2 puts position in inside attention, where
    /// each shard knows it from the length of its own cache.
    fn embed(&self, _tokens: &[u32], _pos0: usize) -> Vec<f32> {
        panic!("the `{}` architecture does not split", self.spec().arch)
    }

    /// This shard's blocks over `m` rows, in place, adding the rows' keys
    /// and values to `cache` — which is this shard's own, a layer for each
    /// of its blocks; see [`KvCache::for_shard`].
    fn blocks(&self, _xs: &mut [f32], _m: usize, _cache: &mut KvCache) {
        panic!("the `{}` architecture does not split", self.spec().arch)
    }

    /// Rows of the residual stream into logits: for the last row, or for
    /// `all` of them as `m` rows of `vocab_size`. Needs the ends.
    fn head(&self, _xs: &[f32], _m: usize, _all: bool) -> Vec<f32> {
        panic!("the `{}` architecture does not split", self.spec().arch)
    }

    /// Run one token and return logits over the vocabulary.
    fn forward(&self, token: u32, cache: &mut KvCache) -> Vec<f32>;

    /// Run several tokens in one pass, returning logits for the **last** one.
    ///
    /// This is prefill. Feeding the prompt a token at a time re-reads every
    /// weight matrix once per token; feeding them together reads each weight
    /// once and reuses it across the batch, which is the difference between a
    /// memory-bound and a compute-bound operation.
    ///
    /// Causal masking comes for free. All the batch's keys and values go into
    /// the cache first, then query `i` attends over exactly `pos0 + i + 1`
    /// positions — so it never sees a token that comes after it, without an
    /// explicit mask anywhere.
    ///
    /// The default is the three pieces in a row where the architecture has
    /// them, and otherwise the equivalent loop.
    fn forward_batch(&self, tokens: &[u32], cache: &mut KvCache) -> Vec<f32> {
        if self.splits() {
            let mut xs = self.embed(tokens, cache.len);
            self.blocks(&mut xs, tokens.len(), cache);
            return self.head(&xs, tokens.len(), false);
        }
        let mut logits = Vec::new();
        for &t in tokens {
            logits = self.forward(t, cache);
        }
        logits
    }
    /// As [`Transformer::forward_batch`], returning logits for **every**
    /// position: `tokens.len()` rows of `vocab_size`.
    ///
    /// This is what scoring text needs. Generation only ever wants the last
    /// row, so the fast path throws the rest away; perplexity wants all of
    /// them, and getting them from `m` separate forward passes would cost `m`
    /// times the memory traffic for the same arithmetic.
    ///
    /// The default is the three pieces again, with the head over every row;
    /// or, for an architecture without them, that slow, correct loop.
    fn forward_batch_all(&self, tokens: &[u32], cache: &mut KvCache) -> Vec<f32> {
        if self.splits() {
            let mut xs = self.embed(tokens, cache.len);
            self.blocks(&mut xs, tokens.len(), cache);
            return self.head(&xs, tokens.len(), true);
        }
        let mut all = Vec::new();
        for &t in tokens {
            all.extend(self.forward(t, cache));
        }
        all
    }
    /// Advance several sequences by one token each: `tokens[i]` goes onto
    /// the end of `caches[i]`, and the answer is `tokens.len()` rows of
    /// `vocab_size`, logits for each sequence's next token.
    ///
    /// This is decode, batched. Generating one token reads every weight in
    /// the model to produce one row of logits; the weights are the same for
    /// every sequence, so the projections and the MLP for `B` sequences can
    /// be `B` rows of one matmul each, and the weights are read once. What
    /// cannot be shared is attention: each sequence has its own history, of
    /// its own length, and attends over that and nothing else — which is
    /// also why no mask is needed between them.
    ///
    /// The default is the loop over sequences, which is correct on anything
    /// and reads the weights `B` times. It is what the batched
    /// implementations are tested against.
    fn forward_each(&self, tokens: &[u32], caches: &mut [&mut KvCache]) -> Vec<f32> {
        assert_eq!(tokens.len(), caches.len(), "a token for each sequence, and a sequence for each token");
        let mut all = Vec::new();
        for (&t, cache) in tokens.iter().zip(caches.iter_mut()) {
            all.extend(self.forward(t, cache));
        }
        all
    }
    fn param_count(&self) -> usize;
    /// Bytes the weight matrices occupy in memory, after quantisation.
    fn memory_bytes(&self) -> usize;
}

/// Per-layer key and value history.
///
/// Without this, generating token N means recomputing the whole prefix — O(N²)
/// work across a sequence instead of O(N). It is not an optimisation you add
/// later; it is why inference is tractable at all, and why memory use climbs
/// as you fill the context window.
pub struct KvCache {
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    /// Per layer, a recurrent state of `shape.state` floats — one vector for
    /// the whole sequence, not one per position. Empty when the architecture
    /// has none, which is all of them so far.
    state: Vec<Vec<f32>>,
    shape: CacheLayout,
    /// The model's layer that this cache's layer 0 is: nonzero for a shard
    /// that starts part way up the stack.
    first: usize,
    pub len: usize,
}

impl KvCache {
    pub fn new(spec: &Spec) -> Self {
        KvCache::for_shard(spec, &Shard::whole(spec))
    }

    /// A cache for one shard's blocks and no others: layer `i` here is the
    /// shard's `i`th block, which is how a shard's own loop counts them.
    pub fn for_shard(spec: &Spec, shard: &Shard) -> Self {
        // Deliberately not pre-allocated: a 32k-context model would reserve
        // gigabytes up front for a conversation that may run to fifty tokens.
        // The recurrent state is the opposite case and *is* allocated: it is
        // a fixed size that the first token needs in full, and zero is its
        // correct initial value.
        KvCache {
            k: shard.layers.clone().map(|_| Vec::new()).collect(),
            v: shard.layers.clone().map(|_| Vec::new()).collect(),
            state: shard.layers.clone().map(|i| vec![0.0; spec.cache.at(i).state]).collect(),
            shape: spec.cache.clone(),
            first: shard.layers.start,
            len: 0,
        }
    }

    /// This layer's recurrent state, to read and to write in place.
    ///
    /// Empty for an architecture that has none, so a layer that does not use
    /// one never touches it.
    pub fn state_mut(&mut self, layer: usize) -> &mut [f32] {
        &mut self.state[layer]
    }

    pub fn state(&self, layer: usize) -> &[f32] {
        &self.state[layer]
    }

    /// Whether anything here refuses to rewind. See [`KvCache::truncate`].
    pub fn is_recurrent(&self) -> bool {
        self.shape.any_recurrent()
    }

    pub fn push(&mut self, layer: usize, k: &[f32], v: &[f32]) {
        self.k[layer].extend_from_slice(k);
        self.v[layer].extend_from_slice(v);
    }

    pub fn keys(&self, layer: usize) -> &[f32] {
        &self.k[layer]
    }

    pub fn values(&self, layer: usize) -> &[f32] {
        &self.v[layer]
    }

    /// Drop everything after `len` positions, and say how far back it got.
    ///
    /// This is what makes *prefix caching* possible. Two turns of a
    /// conversation share a long common prefix — the entire history — so
    /// rather than rebuilding the cache from scratch each turn, keep the part
    /// that still matches and recompute only the tail. On a long chat this is
    /// the difference between re-reading the whole transcript every time and
    /// processing just the new message.
    ///
    /// # Why this returns a number
    ///
    /// Because a recurrent state cannot be rewound, and the caller has to
    /// find out. Keys and values are *per position*: a prefix's state is
    /// exactly the rows belonging to that prefix, so dropping the rest is a
    /// `Vec::truncate` and the answer is always `len`. A recurrent state is
    /// one vector that has already absorbed every token it has seen, and
    /// there is no subtraction that takes the unwanted ones back out.
    ///
    /// So this engine's answer, for now, is to **refuse**: a cache with a
    /// recurrent state rewinds to zero or not at all, and says `0`. Every
    /// turn of such a conversation is a fresh prefill, which is honest and
    /// slow rather than fast and wrong. The alternative is to snapshot the
    /// state every N tokens and rewind to the nearest one — memory
    /// proportional to context / N, and an N nobody can choose without a
    /// model to measure. This returning a number is what makes that a later
    /// change here rather than a change to everything that calls it.
    ///
    /// The caller must forward from the position this returns, not from the
    /// one it asked for.
    #[must_use]
    pub fn truncate(&mut self, len: usize) -> usize {
        if len >= self.len {
            return self.len;
        }
        // The state has read tokens we are dropping, and cannot un-read them.
        if self.is_recurrent() {
            self.clear();
            return 0;
        }
        for (i, (k, v)) in self.k.iter_mut().zip(self.v.iter_mut()).enumerate() {
            let shape = self.shape.at(self.first + i);
            k.truncate(len * shape.k);
            v.truncate(len * shape.v);
        }
        self.len = len;
        self.len
    }

    pub fn clear(&mut self) {
        for (k, v) in self.k.iter_mut().zip(self.v.iter_mut()) {
            k.clear();
            v.clear();
        }
        // Zeroed rather than emptied: a recurrent state is a fixed size that
        // the next first token needs in full, and zero is what it starts from.
        for state in self.state.iter_mut() {
            state.fill(0.0);
        }
        self.len = 0;
    }

    /// Bytes currently held.
    pub fn bytes(&self) -> usize {
        (self.first..self.first + self.k.len()).map(|layer| self.shape.at(layer).bytes(self.len)).sum()
    }

    /// Bytes this cache would hold at full context.
    pub fn max_bytes(spec: &Spec) -> usize {
        spec.cache.bytes(spec.n_layer, spec.n_ctx)
    }
}

/// Multi-head causal self-attention for a single query position.
///
/// Shared by GPT-2 and the Llama family, because attention itself did not
/// change between them. (DeepSeek's does not call this; see `deepseek.rs`.) For
/// each head: score this token's query against the key of every token so far,
/// softmax those scores into weights, and return the correspondingly weighted
/// average of the values.
///
/// "Causal" is free here — the cache only holds earlier positions, so there is
/// nothing in the future to mask. (Processing a whole prompt in one pass *does*
/// need an explicit triangular mask, which is the usual first bug.)
///
/// # Grouped-query attention
///
/// When `n_kv_head < n_head`, several query heads read the same cached key and
/// value. That is the whole trick: the expensive thing to store is the KV
/// cache, the cheap thing is queries, so keep all the query heads and share the
/// keys. Quality barely moves; memory drops by the group factor.
pub fn attend(spec: &Spec, q: &[f32], k_cache: &[f32], v_cache: &[f32], n_positions: usize) -> Vec<f32> {
    let hd = spec.head_dim;
    let kv_dim = spec.kv_dim();
    let group = spec.group_size();
    // Divide by sqrt(head_dim) before the softmax. The dot product of two
    // random vectors of dimension d has standard deviation sqrt(d); left
    // unscaled, the softmax saturates towards one-hot as d grows and gradients
    // vanish. This constant is the "scaled" in "scaled dot-product attention".
    let scale = 1.0 / (hd as f32).sqrt();

    // One contiguous output, sliced per task, rather than a `Vec` per head
    // and a `concat` to join them: heads are small and there are a lot of
    // layers, so those allocations are not free at 169 matmuls a token.
    let mut out = vec![0.0f32; spec.n_head * hd];
    let per_task = spec.n_head.div_ceil(rayon::current_num_threads().max(1)).max(1);
    out.par_chunks_mut(per_task * hd).enumerate().for_each(|(task, dst)| {
        // Reused across every head this task handles.
        let mut scores = Vec::with_capacity(n_positions);

        for (j, slot) in dst.chunks_mut(hd).enumerate() {
            let head = task * per_task + j;
            let q_head = &q[head * hd..(head + 1) * hd];
            // Which KV head this query head reads from.
            let kv_off = (head / group) * hd;

            scores.clear();
            for t in 0..n_positions {
                let base = t * kv_dim + kv_off;
                // [`crate::tensor::dot`] rather than a running sum written
                // out here. This is the only loop in a decode step whose
                // length grows with the conversation, so the difference
                // between FMA latency and FMA throughput is the difference
                // between a long chat staying fast and not.
                scores.push(dot(q_head, &k_cache[base..base + hd]) * scale);
            }
            softmax_inplace(&mut scores);

            for (t, &w) in scores.iter().enumerate() {
                if w < 1e-8 {
                    continue;
                }
                let base = t * kv_dim + kv_off;
                let v_head = &v_cache[base..base + hd];
                for i in 0..hd {
                    slot[i] += w * v_head[i];
                }
            }
        }
    });
    out
}

// ---------------------------------------------------------------------------
// Sessions
// ---------------------------------------------------------------------------

/// A loaded model plus its KV cache, behind one interface.
///
/// [`Transformer`] deliberately keeps the cache outside the model, because on
/// the CPU it is a plain `Vec<f32>` the caller can own. A GPU backend cannot
/// work that way — its cache lives in device memory and must never round-trip
/// through the host between layers. So the cache moves inside, and everything
/// above this line (prefix reuse, sampling, streaming) stops caring which
/// backend it is talking to.
/// A session's cache, taken out of it: one conversation's keys and values,
/// to be put back when that conversation speaks again. Opaque, because what
/// it is belongs to the backend that made it, and only that backend can
/// take it back.
pub type Parked = Box<dyn std::any::Any + Send>;

pub trait Session: Send {
    fn spec(&self) -> &Spec;
    /// Run `tokens` and return logits for the **last** one.
    fn forward(&mut self, tokens: &[u32]) -> Res<Vec<f32>>;
    /// Tokens currently held in the cache.
    fn cached(&self) -> usize;
    /// Drop everything after `len` positions, and return how far back it
    /// actually got — which is `len` for a cache of keys and values, and `0`
    /// for one holding a recurrent state that cannot be rewound at all.
    ///
    /// **The caller must forward from the returned position**, not from the
    /// one it asked for, and must report that number as the tokens it
    /// reused. See [`KvCache::truncate`], which explains why the refusal is
    /// the answer and what the alternative would cost.
    #[must_use]
    fn truncate(&mut self, len: usize) -> Res<usize>;
    /// How many of `left` prompt tokens this backend would read in its
    /// next pass, were it handed all of them.
    ///
    /// A long prompt is read in several passes whoever asks — a pass over
    /// everything at once is an attention matrix that does not fit. This
    /// says where the backend would cut, so that a caller with something to
    /// do between passes can feed the prompt a pass at a time and have the
    /// model do exactly the arithmetic it would have done in one call.
    ///
    /// The default is all of them: a backend that does not say reads a
    /// prompt in one go.
    fn prefill_pass(&self, left: usize) -> usize {
        left
    }

    /// Positions the cache has memory for, which is at least the tokens it
    /// holds and, where a backend grows its buffers ahead of need, more.
    ///
    /// What a conversation set aside costs is this and not its length: a
    /// buffer that doubled to take token 257 is 512 positions of memory
    /// whatever is in it.
    fn room(&self) -> usize {
        self.cached()
    }

    /// Take the cache out and leave an empty one in its place, or `None`
    /// from a backend that keeps only the one conversation.
    ///
    /// This is what lets several conversations share a model without each
    /// turn re-reading the whole of its own: the weights are everybody's,
    /// and the cache is the only thing that is one conversation's. Setting
    /// it aside moves a few pointers and copies nothing.
    ///
    /// `None` must leave the session exactly as it was.
    fn park(&mut self) -> Option<Parked> {
        None
    }

    /// Put back a cache [`Session::park`] gave out, in place of whatever
    /// is held now, which is dropped.
    fn resume(&mut self, _parked: Parked) -> Res<()> {
        Err("this backend keeps one conversation, and has none set aside to take back".into())
    }

    /// Advance several conversations by one token each: `tokens[i]` onto
    /// the end of `caches[i]`, each a cache [`Session::park`] gave out. The
    /// answer is a row of logits for each, in order. The session's own
    /// conversation is as it was afterwards.
    ///
    /// See [`Transformer::forward_each`] for why this is worth having. The
    /// default takes each cache in turn — resume, one token, park — which
    /// is right wherever a cache can be set aside, and no faster than doing
    /// that by hand.
    fn forward_each(&mut self, tokens: &[u32], caches: &mut [Parked]) -> Res<Vec<Vec<f32>>> {
        if tokens.len() != caches.len() {
            return Err("a token for each conversation, and a conversation for each token".into());
        }
        let Some(own) = self.park() else {
            return Err("this backend keeps one conversation, and cannot advance several".into());
        };
        let mut rows = Vec::with_capacity(tokens.len());
        let mut failed = None;
        for (&token, cache) in tokens.iter().zip(caches.iter_mut()) {
            // The slot holds a placeholder for as long as its cache is in
            // the session.
            let theirs = std::mem::replace(cache, Box::new(()));
            let step = self.resume(theirs).and_then(|()| self.forward(&[token]));
            if let Some(back) = self.park() {
                *cache = back;
            }
            match step {
                Ok(logits) => rows.push(logits),
                Err(e) => {
                    failed = Some(e);
                    break;
                }
            }
        }
        self.resume(own)?;
        failed.map_or(Ok(rows), Err)
    }

    /// Short description of where this runs, e.g. `cpu q8` or `metal bf16`.
    fn label(&self) -> String;
    fn param_count(&self) -> usize;
    fn weight_bytes(&self) -> usize;

    /// Bytes one cached key or value number takes: 4 for this engine's f32
    /// cache, and whatever a GPU session keeps its cache in, which is 2 for
    /// a bf16 model or a quantised one whose cache is f16.
    ///
    /// The server charges a resident model for its cache from this, so a
    /// figure that assumed f32 everywhere charged every GPU model double.
    fn kv_number_bytes(&self) -> usize {
        std::mem::size_of::<f32>()
    }

    /// The same for a recurrent state's numbers, where the model has one: 4
    /// for this engine, and a GPU session's compute dtype, which is 2 for a
    /// bf16 model. Not always [`Session::kv_number_bytes`]: a quantised
    /// model on Metal keeps its attention cache in f16 and its state in f32.
    ///
    /// The server charges a model's state from the rule that predicts this
    /// before it loads. Until there was one, every state was charged as f32.
    fn state_number_bytes(&self) -> usize {
        std::mem::size_of::<f32>()
    }

    /// Run `tokens` and return logits for **every** one of them, in order.
    ///
    /// Scoring text needs a distribution per position; generation needs only
    /// the last. The default here is the one-token-at-a-time loop, which is
    /// correct on any backend and slow on all of them — a session that can do
    /// better says so by overriding it.
    fn forward_all(&mut self, tokens: &[u32]) -> Res<Vec<f32>> {
        let mut all = Vec::new();
        for &t in tokens {
            all.extend(self.forward(&[t])?);
        }
        Ok(all)
    }
}

/// The hand-written engine, as a [`Session`].
pub struct CpuSession {
    model: Box<dyn Transformer>,
    cache: KvCache,
    precision: crate::quant::Precision,
    /// Prompt tokens per batched prefill pass.
    chunk: usize,
    /// The threads every matmul runs on.
    ///
    /// Owning a pool rather than using rayon's global one is not about
    /// isolation — it is so the forward pass can run *inside* it. See
    /// [`CpuSession::forward`].
    pool: rayon::ThreadPool,
}

impl CpuSession {
    pub fn new(model: Box<dyn Transformer>, precision: crate::quant::Precision) -> Self {
        let cache = KvCache::new(model.spec());
        let chunk = prefill_chunk_for(&model.spec().config);
        CpuSession { model, cache, precision, chunk, pool: pool() }
    }
}

/// Prompt tokens a batched prefill pass, unless a session is told otherwise.
///
/// Tunable so the effect of batching stays measurable; 1 gives the old
/// token-at-a-time behaviour.
pub fn prefill_chunk() -> usize {
    prefill_chunk_set().unwrap_or(64)
}

/// [`prefill_chunk`] for a model of this config. A mixture reads a bigger
/// pass, because a pass reads each expert it reaches once: more tokens in it
/// is more rows for each read. Not the whole prompt, because a stop, or
/// another conversation's next token, waits for the pass in hand.
pub fn prefill_chunk_for(config: &Json) -> usize {
    let mixture = ffn::Router::count(config).is_some_and(|n| n > 0);
    prefill_chunk_set().unwrap_or(if mixture { 512 } else { 64 })
}

fn prefill_chunk_set() -> Option<usize> {
    std::env::var("KVAD_PREFILL_CHUNK").ok().and_then(|v| v.parse::<usize>().ok()).filter(|v| *v > 0)
}

/// A machine kept awake for work that is on its way: see [`linger`].
/// Dropping it says the wait is over.
pub struct Lingering(Arc<std::sync::atomic::AtomicBool>);

impl Drop for Lingering {
    fn drop(&mut self) {
        self.0.store(true, std::sync::atomic::Ordering::Release);
    }
}

/// How long a machine is kept awake for a token that has not come yet, in
/// milliseconds: half a second, unless `KVAD_LINGER_MS` says otherwise.
/// `0` turns it off.
pub fn linger_ms() -> u64 {
    static ONCE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *ONCE.get_or_init(|| std::env::var("KVAD_LINGER_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(500))
}

/// Keep this machine awake until the answer is dropped, or for
/// [`linger_ms`], whichever is first: one thread of `pool`, or of the pool
/// this is called from, spinning.
///
/// A stage of a split model works in bursts. A token's rows arrive, its
/// layers run, and then nothing until the token has been round the other
/// machines — and a machine that has done nothing for a few tens of
/// milliseconds does its next burst several times slower. Measured on an
/// M2 MacBook Air: thirty layers that take 6.4 ms back to back take 23 ms
/// after a tenth of a second idle, and an M5 Pro is the same shape at 4.6
/// and 11.3. It is not the pool waking, which one thread shows as well as
/// fourteen; it is not the process's priority or its scheduling class. It
/// is the processor, which has stepped down and steps back up slowly, and
/// what keeps it up is having something to do.
///
/// So between one token and the next, one thread has something to do. One
/// is enough — it measured as well as all of them — and one core spinning
/// for the length of a reply is what a model run whole costs on every core
/// anyway. The limit is for the token that never comes: a reply that has
/// ended is half a second of one core, and then quiet.
pub fn linger(pool: Option<&rayon::ThreadPool>) -> Option<Lingering> {
    let limit = std::time::Duration::from_millis(linger_ms());
    if limit.is_zero() {
        return None;
    }
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let (flag, started) = (stop.clone(), std::time::Instant::now());
    let spin = move || {
        while !flag.load(std::sync::atomic::Ordering::Acquire) && started.elapsed() < limit {
            std::hint::spin_loop();
        }
    };
    match pool {
        Some(pool) => pool.spawn(spin),
        None => rayon::spawn(spin),
    }
    Some(Lingering(stop))
}

/// The threads a session's matmuls run on: [`threads`] of them.
pub fn pool() -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads())
        .thread_name(|i| format!("kvad-{i}"))
        .build()
        .expect("building a thread pool")
}

/// Run `work` inside one [`pool`] kept for the process, for a backend that
/// hands the CPU engine a piece of each pass. See [`CpuSession::forward`] for
/// why from inside.
pub fn in_shared_pool<T: Send>(work: impl FnOnce() -> T + Send) -> T {
    static POOL: std::sync::OnceLock<rayon::ThreadPool> = std::sync::OnceLock::new();
    POOL.get_or_init(pool).install(work)
}

impl CpuSession {
    /// Read a prompt `chunk` tokens a pass rather than the usual 64. For
    /// measuring what the size is worth, and for tests that want several
    /// passes out of a prompt a small model can hold.
    pub fn reading(mut self, chunk: usize) -> Self {
        self.chunk = chunk.max(1);
        self
    }
}

/// How many threads to decode on.
///
/// Not `num_cpus`. This machine reports 18 logical CPUs, but six of them are
/// performance cores and twelve are efficiency cores, and rayon splits a matmul
/// into equal pieces regardless. Every parallel section then ends when the
/// slowest piece does, so the E-cores set the pace and adding them past a point
/// makes decoding *slower* — measured at 35 tok/s on all 18 against 50 on
/// eleven.
///
/// So: all the performance cores, plus a few efficiency cores to absorb the
/// tail, and never the whole machine. `KVAD_THREADS` overrides it.
pub fn threads() -> usize {
    if let Some(n) = std::env::var("KVAD_THREADS").ok().and_then(|v| v.parse().ok()) {
        return n;
    }
    let total = std::thread::available_parallelism().map_or(4, |n| n.get());
    match perf_cores() {
        // Apple silicon and other big.LITTLE parts. Two thirds of the slow
        // cores is where this machine measures best (69 tok/s at 14-15 of 18);
        // the last few add throughput worth less than the barrier they extend.
        Some(fast) if fast < total => (fast + 2 * (total - fast) / 3).clamp(1, total),
        _ => total,
    }
}

/// Performance-core count, where the OS will say.
#[cfg(target_os = "macos")]
fn perf_cores() -> Option<usize> {
    let out = std::process::Command::new("sysctl")
        .args(["-n", "hw.perflevel0.logicalcpu"])
        .output()
        .ok()?;
    String::from_utf8(out.stdout).ok()?.trim().parse().ok()
}

#[cfg(not(target_os = "macos"))]
fn perf_cores() -> Option<usize> {
    None
}

impl Session for CpuSession {
    fn spec(&self) -> &Spec {
        self.model.spec()
    }

    /// Run the whole pass *inside* the pool, not from outside it.
    ///
    /// This one line was worth more than every kernel in `quant.rs` put
    /// together, and the reason is worth understanding.
    ///
    /// A `par_iter()` called from a thread that is not a pool worker takes
    /// rayon's cold path: push the job onto an injection queue, wake the
    /// workers, then block the caller on a condition variable until they
    /// finish. Two kernel transitions and a scheduler round trip, per matmul.
    /// Decoding one token runs 169 matmuls, so that is 169 sleeps and 169
    /// wake-ups, each one costing more than the arithmetic it is waiting for.
    /// A profile of the old code found 20% of CPU time in the kernels and the
    /// rest in `swtch_pri` and `psynch_cvwait` — the pool thrashing.
    ///
    /// `install` moves the whole pass onto a pool thread and blocks the caller
    /// once. Every `par_iter` inside is then being called *from* a worker, so
    /// it takes the hot path — push onto that worker's own deque, and let the
    /// other workers steal — with no injection queue and no condvar. The cold
    /// path is paid once per token instead of 169 times.
    fn forward(&mut self, tokens: &[u32]) -> Res<Vec<f32>> {
        let CpuSession { model, cache, chunk, pool, .. } = self;
        Ok(pool.install(|| {
            let mut logits = Vec::new();
            for part in tokens.chunks(*chunk) {
                logits = model.forward_batch(part, cache);
            }
            logits
        }))
    }

    fn forward_all(&mut self, tokens: &[u32]) -> Res<Vec<f32>> {
        let CpuSession { model, cache, chunk, pool, .. } = self;
        // The same chunking as `forward`, and for the same reason; the only
        // difference is which rows of the result survive. A chunk's worth of
        // logits is `chunk × vocab` floats, which is why the chunk stays
        // small rather than being the whole file.
        Ok(pool.install(|| {
            let mut all = Vec::new();
            for part in tokens.chunks(*chunk) {
                all.extend(model.forward_batch_all(part, cache));
            }
            all
        }))
    }

    fn cached(&self) -> usize {
        self.cache.len
    }

    /// Whole chunks from the front, and what is left over last: as
    /// [`CpuSession::forward`] cuts.
    fn prefill_pass(&self, left: usize) -> usize {
        left.min(self.chunk)
    }

    fn truncate(&mut self, len: usize) -> Res<usize> {
        Ok(self.cache.truncate(len))
    }

    /// One pass for all of them, inside the pool like every other.
    fn forward_each(&mut self, tokens: &[u32], caches: &mut [Parked]) -> Res<Vec<Vec<f32>>> {
        if tokens.len() != caches.len() {
            return Err("a token for each conversation, and a conversation for each token".into());
        }
        let mut theirs = Vec::with_capacity(caches.len());
        for cache in caches.iter_mut() {
            theirs.push(cache.downcast_mut::<KvCache>().ok_or("that cache was not this backend's")?);
        }
        let CpuSession { model, pool, .. } = self;
        let vocab = model.spec().vocab_size;
        let all = pool.install(|| model.forward_each(tokens, &mut theirs));
        Ok(all.chunks(vocab).map(<[f32]>::to_vec).collect())
    }

    fn park(&mut self) -> Option<Parked> {
        let empty = KvCache::new(self.model.spec());
        Some(Box::new(std::mem::replace(&mut self.cache, empty)))
    }

    fn resume(&mut self, parked: Parked) -> Res<()> {
        self.cache = *parked.downcast::<KvCache>().map_err(|_| "that cache was not this backend's")?;
        Ok(())
    }

    fn label(&self) -> String {
        format!("cpu {}", self.precision)
    }

    fn param_count(&self) -> usize {
        self.model.param_count()
    }

    fn weight_bytes(&self) -> usize {
        self.model.memory_bytes()
    }
}

#[cfg(test)]
mod tests {

    use super::*;

    /// The families this engine has actually been run against, and the
    /// near-misses that a substring test used to accept.
    #[test]
    fn only_architectures_that_have_been_run_here_are_claimed() {
        let llama = Arch::require("llama");
        for t in ["llama", "mistral", "qwen2", "qwen3", "LlamaForCausalLM", "Qwen3ForCausalLM"] {
            assert_eq!(Arch::from_model_type(t), Some(llama), "{t}");
        }
        let gpt2 = Arch::require("gpt2");
        assert_eq!(Arch::from_model_type("gpt2"), Some(gpt2));
        assert_eq!(Arch::from_model_type("GPT2LMHeadModel"), Some(gpt2));

        // Each of these is a real model_type on the Hub, and each one a
        // substring test said yes to. A mixture of experts, and a model that
        // skips RoPE on every fourth layer.
        // DeepSeek is its own module now, and answers to its own names.
        assert!(Arch::from_model_type("deepseek_v2").unwrap().is("deepseek_v2"));
        assert!(Arch::from_model_type("DeepseekV3ForCausalLM").unwrap().is("deepseek_v3"));
        // Qwen4 under its three names: the preview, the mixture, the dense.
        for t in ["qwen4_exp", "qwen4_moe", "qwen4", "Qwen4MoeForCausalLM"] {
            assert!(Arch::from_model_type(t).is_some_and(|a| a.is("qwen4_exp")), "{t}");
        }

        for t in ["qwen3_5_moe", "qwen2_moe", "smollm3", "deepseek_v4", "gemma2", "phi3"] {
            assert_eq!(Arch::from_model_type(t), None, "claimed to run `{t}`");
        }
    }

    /// No two modules may answer to the same `model_type`, or which one runs a
    /// checkpoint would depend on the order of the registry.
    #[test]
    fn no_two_architectures_claim_the_same_model_type() {
        let mut seen: Vec<&str> =
            arch::registry().iter().flat_map(|a| a.model_types()).copied().collect();
        let before = seen.len();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), before, "two architectures claim the same model_type");
    }

    fn test_spec() -> Spec {
        let (n_kv_head, head_dim) = (2, 2);
        Spec {
            arch: Arch::require("llama"),
            n_layer: 2,
            n_head: 4,
            n_kv_head,
            n_embd: 8,
            head_dim,
            n_ctx: 16,
            vocab_size: 32,
            intermediate: 32,
            eps: 1e-5,
            rope_theta: 10000.0,
            tie_embeddings: true,
            cache: CacheLayout::uniform(CacheShape::kv(n_kv_head * head_dim, n_kv_head * head_dim)),
            config: Json::default(),
        }
    }

    #[test]
    fn grouped_query_attention_shrinks_the_cache() {
        let spec = test_spec();
        // 4 query heads over 2 KV heads: each KV head serves two queries, so
        // only half as much has to be stored per position.
        assert_eq!(spec.group_size(), 2);
        assert_eq!(spec.kv_dim(), 4);
        assert_eq!(spec.kv_dim() * 2, spec.n_head * spec.head_dim);
    }

    #[test]
    fn cache_truncation_keeps_the_prefix_intact() {
        let spec = test_spec();
        let mut cache = KvCache::new(&spec);
        for pos in 0..5 {
            let k: Vec<f32> = (0..spec.kv_dim()).map(|i| (pos * 10 + i) as f32).collect();
            cache.push(0, &k, &k);
            cache.push(1, &k, &k);
            cache.len += 1;
        }
        assert_eq!(cache.len, 5);
        assert_eq!(cache.keys(0).len(), 5 * spec.kv_dim());

        assert_eq!(cache.truncate(3), 3, "a cache of keys and values rewinds exactly");
        assert_eq!(cache.len, 3);
        assert_eq!(cache.keys(0).len(), 3 * spec.kv_dim());
        assert_eq!(cache.keys(1).len(), 3 * spec.kv_dim());
        // Position 2 must still hold exactly what it held before.
        assert_eq!(cache.keys(0)[2 * spec.kv_dim()], 20.0);

        // Truncating upwards is a no-op, not an extension — and it reports
        // what is held rather than what was asked for.
        assert_eq!(cache.truncate(99), 3);
        assert_eq!(cache.len, 3);
    }

    /// The same spec with a recurrent state, which nothing loads yet.
    fn recurrent_spec() -> Spec {
        let mut spec = test_spec();
        spec.cache = CacheLayout::uniform(CacheShape { k: 4, v: 4, state: 6 });
        spec
    }

    /// A recurrent state cannot be rewound, and the cache says so rather than
    /// pretending.
    ///
    /// This is the whole of the decision recorded in [`KvCache::truncate`],
    /// as a test: a partial rewind is refused and answered `0`, so a caller
    /// that forwards from the returned position re-reads the prompt instead
    /// of running the tail over a state that already absorbed it.
    #[test]
    fn a_recurrent_cache_refuses_to_rewind_and_says_zero() {
        let spec = recurrent_spec();
        let mut cache = KvCache::new(&spec);
        assert!(cache.is_recurrent());
        assert_eq!(cache.state(0).len(), 6, "allocated up front, and zeroed");

        for pos in 0..5 {
            let k: Vec<f32> = (0..spec.kv_dim()).map(|i| (pos * 10 + i) as f32).collect();
            cache.push(0, &k, &k);
            cache.push(1, &k, &k);
            cache.len += 1;
        }
        cache.state_mut(0).fill(7.0);

        // What a KV cache would have answered with 3, and what this cannot.
        assert_eq!(cache.truncate(3), 0);
        assert_eq!(cache.len, 0);
        assert_eq!(cache.keys(0).len(), 0, "a refused rewind keeps nothing");
        assert_eq!(cache.state(0), &[0.0; 6], "and the state goes back to where it starts");
    }

    /// Asking for everything that is held is not a rewind, so it is not
    /// refused. Otherwise a second turn that adds tokens to the end of the
    /// first — the ordinary case in a chat — would throw away a prefix that
    /// is still exactly right.
    #[test]
    fn a_recurrent_cache_keeps_a_prefix_it_was_not_asked_to_drop() {
        let spec = recurrent_spec();
        let mut cache = KvCache::new(&spec);
        cache.len = 5;
        cache.state_mut(1).fill(2.5);

        assert_eq!(cache.truncate(5), 5);
        assert_eq!(cache.state(1), &[2.5; 6], "nothing was dropped, so nothing was reset");
    }

    /// Lingering ends when it is told to and, untold, when its time is up;
    /// and it takes one thread, so the work it waits for has the others.
    #[test]
    fn a_machine_is_kept_awake_until_the_work_comes_and_no_longer() {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let awake = linger(Some(&pool)).expect("on unless turned off");
        let started = std::time::Instant::now();
        // The other thread is free while one spins.
        assert_eq!(pool.install(|| 6 * 7), 42);
        drop(awake);
        // Both are free again at once, long before the limit.
        pool.broadcast(|_| ());
        assert!(started.elapsed() < std::time::Duration::from_millis(linger_ms().max(400) - 100), "{:?}", started.elapsed());
    }

    #[test]
    fn a_model_is_cut_into_runs_that_cover_it() {
        let whole = Shard::cut(30, 1);
        assert_eq!(whole, [Shard { layers: 0..30, ends: true }]);
        let four: Vec<_> = Shard::cut(30, 4).iter().map(|s| (s.layers.clone(), s.ends)).collect();
        assert_eq!(four, [(0..7, true), (7..15, false), (15..22, false), (22..30, false)]);
        // More parts than layers is a part a layer, and never an empty one.
        assert_eq!(Shard::cut(2, 5).len(), 2);
        for parts in 1..=6 {
            assert!(Shard::check(&Shard::cut(5, parts), 5).is_ok(), "{parts} parts");
        }
        assert_eq!(Shard { layers: 7..15, ends: false }.to_string(), "layers 7..15");
        assert_eq!(Shard { layers: 0..7, ends: true }.to_string(), "layers 0..7 and the ends");
        assert!(Shard::whole(&test_spec()).is_whole(&test_spec()));
    }

    #[test]
    fn a_shard_knows_its_tensors_by_their_names() {
        let middle = Shard { layers: 2..4, ends: false };
        let first = Shard { layers: 0..2, ends: true };
        for name in ["model.layers.2.self_attn.q_proj.weight", "layers.3.mlp.down_proj.weight", "transformer.h.2.attn.c_attn.weight", "h.3.ln_1.bias"] {
            assert!(middle.wants(name) && !first.wants(name), "{name}");
        }
        for name in ["model.layers.0.input_layernorm.weight", "h.1.mlp.c_fc.weight", "model.layers.12.mlp.gate_proj.weight"] {
            assert!(!middle.wants(name), "{name}");
        }
        assert!(!first.wants("model.layers.12.mlp.gate_proj.weight"), "a layer past the last is nobody's");
        for name in ["model.embed_tokens.weight", "lm_head.weight", "model.norm.weight", "wte.weight", "ln_f.bias"] {
            assert!(first.wants(name) && !middle.wants(name), "{name}");
        }
        // A name that only looks like a layer's.
        assert!(first.wants("model.layers.weight") && first.wants("h.bias"));
        assert_eq!((middle.tag(), first.tag()), ("layers-2-4".to_string(), "layers-0-2-ends".to_string()));
    }

    #[test]
    fn a_split_with_a_gap_an_overlap_or_the_wrong_ends_is_refused() {
        let part = |layers: std::ops::Range<usize>, ends: bool| Shard { layers, ends };
        let why = |shards: &[Shard]| Shard::check(shards, 6).unwrap_err().to_string();
        assert!(Shard::check(&[part(0..0, true), part(0..4, false), part(4..6, false)], 6).is_ok(), "ends on their own");
        assert!(why(&[part(0..2, true), part(3..6, false)]).contains("layer 2 is nowhere"));
        assert!(why(&[part(0..4, true), part(2..6, false)]).contains("layer 2 is twice"));
        assert!(why(&[part(1..6, true)]).contains("layer 0 is nowhere"));
        assert!(why(&[part(0..5, true)]).contains("5 layers of 6"));
        assert!(why(&[part(0..3, false), part(3..6, false)]).contains("0 shards hold"));
        assert!(why(&[part(0..3, true), part(3..6, true)]).contains("2 shards hold"));
        // Out of order is a gap and then an overlap, and is refused as one.
        assert!(Shard::check(&[part(3..6, false), part(0..3, true)], 6).is_err());
    }

    /// A shard's cache counts its own layers from zero, and knows which of
    /// the model's they are: a layout that differs by layer is read at the
    /// layer the shard really holds.
    #[test]
    fn a_shards_cache_is_its_own_layers_at_their_own_shapes() {
        let mut spec = test_spec();
        spec.n_layer = 4;
        spec.cache = CacheLayout::per_layer(vec![CacheShape::kv(4, 4), CacheShape::kv(2, 6), CacheShape::recurrent(5), CacheShape::kv(4, 4)]);
        let mut cache = KvCache::for_shard(&spec, &Shard { layers: 1..3, ends: false });
        assert_eq!(cache.state(0).len(), 0, "the model's layer 1 holds keys and values");
        assert_eq!(cache.state(1).len(), 5, "and its layer 2 a state");
        for _ in 0..3 {
            cache.push(0, &[1.0; 2], &[1.0; 6]);
            cache.len += 1;
        }
        let f = std::mem::size_of::<f32>();
        assert_eq!(cache.bytes(), (3 * 8 + 5) * f);

        // With no recurrent layer in it, a shard rewinds at its own widths.
        spec.cache = CacheLayout::per_layer(vec![CacheShape::kv(4, 4), CacheShape::kv(2, 6), CacheShape::kv(4, 4), CacheShape::kv(4, 4)]);
        let mut cache = KvCache::for_shard(&spec, &Shard { layers: 1..3, ends: false });
        for _ in 0..3 {
            cache.push(0, &[1.0; 2], &[1.0; 6]);
            cache.push(1, &[1.0; 4], &[1.0; 4]);
            cache.len += 1;
        }
        assert_eq!(cache.truncate(1), 1);
        assert_eq!((cache.keys(0).len(), cache.values(0).len(), cache.keys(1).len()), (2, 6, 4));
        assert_eq!(KvCache::new(&spec).bytes(), 0);
    }

    /// The recurrent state is a cost per layer, not per position, and the
    /// byte accounting has to show that or it will scale with context.
    #[test]
    fn a_recurrent_state_costs_the_same_at_every_length() {
        let shape = CacheShape { k: 4, v: 4, state: 6 };
        let f = std::mem::size_of::<f32>();
        assert_eq!(shape.bytes(0), 6 * f, "the state is there before any token is");
        assert_eq!(shape.bytes(10) - shape.bytes(9), 8 * f, "one more position, one k and one v");
        assert_eq!(CacheShape::kv(4, 4).bytes(10), 80 * f);
    }

    /// The two widths are counted apart: keys and values per position at
    /// one, the state once at the other.
    #[test]
    fn a_recurrent_state_is_counted_at_its_own_width() {
        let shape = CacheShape { k: 4, v: 4, state: 6 };
        assert_eq!(shape.bytes_as(10, 2, 4), 10 * 8 * 2 + 6 * 4);
        assert_eq!(shape.bytes_as(10, 2, 2), 10 * 8 * 2 + 6 * 2);
        let layout = CacheLayout::per_layer(vec![CacheShape::recurrent(6), CacheShape::kv(4, 4)]);
        assert_eq!(layout.bytes_as(2, 10, 2, 4), 6 * 4 + 10 * 8 * 2);
        assert_eq!(layout.bytes(2, 10), layout.bytes_as(2, 10, 4, 4));
    }
}

// ---------------------------------------------------------------------------
// Rotary tables
// ---------------------------------------------------------------------------

/// YaRN's attention-temperature correction, `0.1 m ln(s) + 1`.
pub(super) fn yarn_mscale(scale: f32, mscale: f32) -> f32 {
    if scale <= 1.0 {
        return 1.0;
    }
    0.1 * mscale * scale.ln() + 1.0
}

/// The dimension whose wavelength is `rotations` full turns at the trained
/// context length — YaRN's way of asking "which frequencies has this model
/// actually seen wrap around?".
fn correction_dim(rotations: f32, dim: usize, base: f32, trained: f32) -> f32 {
    (dim as f32 * (trained / (rotations * 2.0 * std::f32::consts::PI)).ln()) / (2.0 * base.ln())
}

/// Llama 3.1's stretch, which Apertus uses too: by wavelength rather than
/// YaRN's dimension count. Waves shorter than `original / high_freq_factor`
/// keep their frequency, ones longer than `original / low_freq_factor` are
/// slowed by `factor`, and those between blend by how many times they fit in
/// the trained length. The amplitude stays 1.
fn llama3_freqs(freqs: &[f32], scaling: &serde_json::Value) -> Vec<f32> {
    let get = |k: &str, fallback: f32| scaling.get(k).and_then(|v| v.as_f64()).map_or(fallback, |v| v as f32);
    let factor = get("factor", 8.0);
    let (low, high) = (get("low_freq_factor", 1.0), get("high_freq_factor", 4.0));
    let trained = get("original_max_position_embeddings", 8192.0);
    freqs
        .iter()
        .map(|&f| {
            let wavelen = 2.0 * std::f32::consts::PI / f;
            if wavelen < trained / high {
                f
            } else if wavelen > trained / low {
                f / factor
            } else {
                let smooth = (trained / wavelen - low) / (high - low);
                (1.0 - smooth) * f / factor + smooth * f
            }
        })
        .collect()
}

/// `rope_scaling` is the old spelling; transformers 5 writes the same fields,
/// and `rope_theta` beside them, as `rope_parameters`, whose type is
/// `default` when there is no scaling to do.
fn rope_scaling(config: &Json) -> Option<&serde_json::Value> {
    config
        .get("rope_scaling")
        .filter(|s| s.is_object())
        .or_else(|| config.get("rope_parameters").filter(|p| kind_of(p).is_some_and(|k| k != "default")))
}

fn kind_of(s: &serde_json::Value) -> Option<String> {
    s.get("type").or_else(|| s.get("rope_type")).and_then(|t| t.as_str()).map(str::to_string)
}

/// The Llama family's rotation frequencies: the plain series, stretched as
/// Llama 3.1 does when the config says `llama3`.
///
/// Every other kind of scaling is left as it always was here, the plain
/// series, rather than refused: a Qwen2.5 config that names YaRN for a long
/// context it is seldom given would otherwise stop loading.
/// shortcut: YaRN, linear and dynamic are ignored for this family; route them
/// through [`build_rope`] when a model here needs one of them to be right.
pub fn llama_freqs(dim: usize, theta: f32, config: &Json) -> Vec<f32> {
    let plain: Vec<f32> = (0..dim / 2).map(|i| 1.0 / theta.powf(2.0 * i as f32 / dim as f32)).collect();
    match rope_scaling(config) {
        Some(s) if kind_of(s).as_deref() == Some("llama3") => llama3_freqs(&plain, s),
        _ => plain,
    }
}

/// Build the rotation table, interpolating frequencies if the config asks.
///
/// Without `rope_scaling` this is the ordinary geometric series and matches
/// [`Rope::new`]. With it, YaRN: the fast dimensions — the ones that have
/// wrapped around many times during training, and so have seen every phase —
/// keep their frequencies, the slow ones are divided by the scaling factor so
/// the model's whole trained range is stretched over the longer context, and
/// a linear ramp blends between the two.
///
/// This is why a 4k model reads 160k: not by being told a bigger number, but
/// by moving only the frequencies that would otherwise be extrapolated past
/// anything they were trained on.
pub fn build_rope(dim: usize, max_positions: usize, theta: f32, config: &Json) -> Res<Rope> {
    let half = dim / 2;
    let extra: Vec<f32> = (0..half)
        .map(|i| 1.0 / theta.powf(2.0 * i as f32 / dim as f32))
        .collect();

    let Some(scaling) = rope_scaling(config) else {
        return Ok(Rope::from_freqs(&extra, max_positions, 1.0));
    };
    let kind = kind_of(scaling);
    let kind = kind.as_deref();
    if kind == Some("llama3") {
        return Ok(Rope::from_freqs(&llama3_freqs(&extra, scaling), max_positions, 1.0));
    }
    if kind != Some("yarn") {
        return Err(format!(
            "rope_scaling type `{}` is not implemented; this engine does yarn and llama3",
            kind.unwrap_or("?")
        )
        .into());
    }
    let get = |k: &str, fallback: f32| {
        scaling
            .get(k)
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
            .unwrap_or(fallback)
    };
    let factor = get("factor", 1.0);
    let trained = get("original_max_position_embeddings", 4096.0);
    let (beta_fast, beta_slow) = (get("beta_fast", 32.0), get("beta_slow", 1.0));

    let low = correction_dim(beta_fast, dim, theta, trained)
        .floor()
        .max(0.0);
    let high = correction_dim(beta_slow, dim, theta, trained)
        .ceil()
        .min(dim as f32 - 1.0);
    // The reference guards this singularity the same way; it only bites on a
    // config where the two betas land on one dimension.
    let high = if (high - low).abs() < f32::EPSILON {
        high + 0.001
    } else {
        high
    };

    let inv_freq: Vec<f32> = extra
        .iter()
        .enumerate()
        .map(|(i, &fast)| {
            let slow = fast / factor;
            // 1 at the fast end, 0 at the slow end.
            let ramp = ((i as f32 - low) / (high - low)).clamp(0.0, 1.0);
            slow * ramp + fast * (1.0 - ramp)
        })
        .collect();

    // `mscale` scales the rotated vector; `mscale_all_dim` is already in the
    // softmax scale. Their ratio is what is left for the table, and it is 1.0
    // for every DeepSeek config published so far.
    //
    // That ratio is transformers' rule when the config names both; with
    // either missing it is the plain temperature `0.1 ln(s) + 1`, and an
    // `attention_factor` the config states wins over both.
    let named = |k: &str| scaling.get(k).and_then(|v| v.as_f64()).filter(|&v| v != 0.0).map(|v| v as f32);
    let amplitude = match (named("attention_factor"), named("mscale"), named("mscale_all_dim")) {
        (Some(a), ..) => a,
        (None, Some(m), Some(all)) => yarn_mscale(factor, m) / yarn_mscale(factor, all),
        _ => yarn_mscale(factor, 1.0),
    };
    Ok(Rope::from_freqs(&inv_freq, max_positions, amplitude))
}
