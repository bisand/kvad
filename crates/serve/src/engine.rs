//! Which backends this build can load, and the loader that does it.
//!
//! `kvad` describes `Backend::Gpu` and cannot build one — the GPU crate
//! depends on `kvad`, so the dependency runs the wrong way — which is why
//! `Engine::spawn` takes a loader from whoever spawns it. This is the
//! server's, and it is the only file that knows whether this build has a GPU
//! backend in it.

use kvad::model::Arch;
use kvad::quant::Precision;
#[cfg(feature = "gpu")]
use kvad::service::Model;
use kvad::service::{Backend, Loader};

/// A language model at a CPU backend, across this machine and the workers
/// `[cluster]` names — or `None` where that is not what this load is: no
/// workers named, or not a model that could be spread.
///
/// What comes back for a model that fits here is that model whole, loaded
/// as it always was: the placing gives the workers nothing, and
/// `session::across` then makes no pipeline. So this costs a model that
/// needs no cluster the asking and nothing else.
fn across(repo: &str, backend: Backend, progress: &mut dyn FnMut(&str), watch: &kvad::weights::Watcher) -> Option<Result<kvad::service::Model, Box<dyn std::error::Error>>> {
    use kvad::cluster::{key::Key, plan::Mix, session};
    let cluster = crate::cluster::running();
    // An architecture that runs whole and only whole is loaded whole.
    if !crate::cluster::spreads(repo, backend) {
        return None;
    }
    // On a GPU the layers are the GPU's and the embedding and the head are
    // the CPU's, with the tokens: at the precision the GPU's weights are
    // quantised to, or f32 beside dense ones.
    let precision = match backend {
        Backend::Cpu(precision) => precision,
        Backend::Gpu(kvad::service::GpuMode::Q8 | kvad::service::GpuMode::Q8Streamed) => Precision::Q8,
        Backend::Gpu(kvad::service::GpuMode::Q4) => Precision::Q4,
        Backend::Gpu(kvad::service::GpuMode::Bf16) => Precision::F32,
    };
    let name = kvad::weights::model_id(repo);
    let local = kvad::hub::find_local(&name).or_else(|| kvad::hub::find_trained(&name));
    let params = local.and_then(|model| model.params);
    let mut load = || -> Result<kvad::service::Model, Box<dyn std::error::Error>> {
        let key = Key::ours()?;
        let mix = Mix::parse(&cluster.place)?;
        let split = cluster.split.as_deref().map(session::parse_split).transpose()?;
        let llm = kvad::runtime::Llm::load_custom(repo, progress, watch, &mut |files, spec, progress| {
            #[cfg(feature = "gpu")]
            let (asks, stage, bench) = (
                id_of(backend),
                |shard: &kvad::model::Shard, progress: &mut dyn FnMut(&str)| match backend {
                    Backend::Gpu(mode) => gpu::stage(&name, &files.weights, spec, mode, shard.layers.clone(), progress),
                    Backend::Cpu(_) => Err("a CPU load makes its own stages".into()),
                },
                || match backend {
                    Backend::Gpu(mode) => gpu::speed(spec.n_embd, spec.intermediate, mode),
                    Backend::Cpu(_) => Err(String::new()),
                }
                // A device that will not be timed is planned for as the
                // CPU is, and found out at the first token.
                .unwrap_or_else(|_| kvad::cluster::plan::bench(spec.n_embd, spec.intermediate, precision)),
            );
            #[cfg(feature = "gpu")]
            let runs = matches!(backend, Backend::Gpu(_)).then_some(session::Runs { asks: &asks, stage: &stage, bench: &bench });
            #[cfg(not(feature = "gpu"))]
            let runs = None;
            let want = session::Across {
                repo: &name,
                files,
                spec,
                precision,
                workers: &cluster.workers,
                split: split.as_deref(),
                key: &key,
                params,
                // As long a conversation as this model can have, up to
                // what a plan leaves room for unless told.
                context: spec.n_ctx.min(8192),
                mix,
                watch,
                // What the server's other models have left, and not what
                // the machine has: the scheduler said before it asked.
                memory: crate::cluster::room(),
                runs,
            };
            match (session::placed(&want, progress)?, backend) {
                (session::Placed::Staged(pipeline), _) => Ok(Box::new(pipeline) as Box<dyn kvad::model::Session>),
                // Every layer is this machine's: the model whole, loaded
                // as it would have been with no workers named.
                #[cfg(feature = "gpu")]
                (session::Placed::Whole, Backend::Gpu(mode)) => gpu::whole(&name, files, spec, mode, progress),
                (session::Placed::Whole, _) => {
                    let model = kvad::qcache::load(&name, files, spec, precision, progress)?;
                    Ok(Box::new(kvad::model::CpuSession::new(model, precision)))
                }
            }
        })?;
        Ok(kvad::service::Model::from(llm))
    };
    Some(load())
}

/// Layers of a model on this machine's GPU for a coordinator somewhere
/// else: its own shards of the checkpoint from this disk or the Hub, as a
/// CPU worker fetches them, and the stage made of them.
#[cfg(feature = "gpu")]
pub fn worker_stage(
    load: &kvad::cluster::wire::Load,
    mode: kvad::service::GpuMode,
    progress: &mut dyn FnMut(&str),
    watch: &kvad::weights::Watcher,
) -> Result<Box<dyn kvad::cluster::stage::Stage>, kvad::cluster::stage::Fault> {
    let shard = kvad::model::Shard { layers: load.layers[0]..load.layers[1], ends: false };
    let files = kvad::weights::fetch_for(&load.repo, &|tensor| shard.wants(tensor), progress, watch).map_err(|e| e.to_string())?;
    let spec = kvad::model::Spec::from_json(&files.config).map_err(|e| e.to_string())?;
    progress(&format!("reading {shard} of {} onto the GPU at {}", load.repo, load.precision));
    gpu::stage(&load.repo, &files.weights, &spec, mode, shard.layers.clone(), progress)
}

/// How long a layer of this shape takes this machine's GPU, for a
/// coordinator that is deciding where layers go.
#[cfg(feature = "gpu")]
pub fn worker_speed(asked: &kvad::cluster::wire::Bench) -> Option<Result<kvad::cluster::plan::Speed, String>> {
    match parse(&asked.precision)? {
        Backend::Gpu(mode) => Some(gpu::speed(asked.n_embd, asked.intermediate, mode)),
        Backend::Cpu(_) => None,
    }
}

/// A loader for whatever this build can run.
pub fn loader() -> Loader {
    #[cfg(feature = "gpu")]
    {
        let mut cpu = kvad::service::cpu_loader();
        Box::new(move |repo, backend, progress, watch| {
            // A DiT trained by nervus draws on the CPU at any backend, and
            // the CPU loader is the one that knows it; see `kvad::dit`.
            if kvad::dit::is_one(repo) || kvad::dit::is_clips(repo) {
                return cpu(repo, backend, progress, watch);
            }
            // A Whisper runs on either, by one decoding loop
            // (`kvad::speech::Model`).
            if kvad::speech::is_whisper_fetching(repo, watch) {
                return match backend {
                    Backend::Cpu(_) => cpu(repo, backend, progress, watch),
                    Backend::Gpu(mode) => gpu::listen(repo, mode, progress, watch),
                };
            }
            // Text to speech has no CPU implementation (docs/voice-plan.md).
            if kvad::voice::is_voice_fetching(repo, watch) {
                return match backend {
                    Backend::Cpu(_) => Err(format!("{repo} reads text aloud, which is done on the GPU only; load it at a gpu backend").into()),
                    Backend::Gpu(mode) => gpu::speak(repo, mode, progress, watch),
                };
            }
            // An image pipeline is not a language model at any precision,
            // and has no CPU implementation at all; see docs/image-plan.md.
            // Nor has a video pipeline. Video is asked first, because it
            // never asks the Hub.
            let video = kvad_gpu::video::ltx::is_pipeline(repo) || kvad_gpu::video::ltx::is_gguf_of_ltx(repo, watch);
            let image = !video && kvad_gpu::image::is_pipeline(repo, watch);
            match backend {
                Backend::Cpu(_) if image || video => Err(format!(
                    "{repo} makes {}, and those are made on the GPU only; load it at a gpu backend",
                    if video { "videos" } else { "images" }
                )
                .into()),
                Backend::Cpu(_) => match across(repo, backend, progress, watch) {
                    Some(loaded) => loaded,
                    None => cpu(repo, backend, progress, watch),
                },
                Backend::Gpu(mode) if video => gpu::film(repo, mode, progress, watch),
                Backend::Gpu(mode) if image => gpu::paint(repo, mode, progress, watch),
                Backend::Gpu(mode) => match across(repo, backend, progress, watch) {
                    Some(loaded) => loaded,
                    None => gpu::load(repo, mode, progress, watch).map(Model::from),
                },
            }
        })
    }
    #[cfg(not(feature = "gpu"))]
    {
        let mut cpu = kvad::service::cpu_loader();
        Box::new(move |repo, backend, progress, watch| match kvad::speech::is_whisper_fetching(repo, watch) || kvad::voice::is_voice_fetching(repo, watch) {
            true => cpu(repo, backend, progress, watch),
            false => match across(repo, backend, progress, watch) {
                Some(loaded) => loaded,
                None => cpu(repo, backend, progress, watch),
            },
        })
    }
}

/// The backend to use when nobody has said which.
///
/// The GPU where there is one and it can run this architecture, and the CPU
/// otherwise. Measured on an M5 Pro at q8, medians of interleaved rounds:
///
/// | model | cpu-q8 | gpu-q8 |
/// |---|---|---|
/// | GPT-2 medium | 127.9 tok/s | 292.5 tok/s |
/// | Qwen2.5-0.5B | 117.0 tok/s | 209.6 tok/s |
/// | DeepSeek-V2-Lite | 26.7 tok/s | 39.1 tok/s |
///
/// The last row was run as two separate benchmarks rather than one
/// interleaved pair: at 17 GB a side on a 48 GB machine, the GPU variant
/// evicts the CPU variant's memory-mapped weights between rounds, and the
/// CPU then reads them off the disk while it decodes. Interleaved it reads
/// 13.6 rather than 26.7, which is a measurement of the memory and not of
/// the backend.
///
/// A model whose architecture the GPU backend has no implementation for gets
/// the CPU, because a default that fails to load is worse than one that is
/// slower, and [`kvad_gpu::model::supports`] is the same list the loader
/// dispatches on. [`For`] says how much is known.
///
/// q8 on both sides, so this is the same arithmetic in two places rather
/// than a quantisation trade. bf16 on the GPU is not offered as a default:
/// it is twice the memory and, on this machine, no faster than the CPU's q8.
pub fn preferred(what: For) -> Backend {
    #[cfg(feature = "gpu")]
    if match what {
        // Nobody named a model, so there is nothing to rule the GPU out.
        For::Anything => true,
        For::This(arch) => kvad_gpu::model::supports(arch),
        // Named, and this machine has never read its config. Its architecture
        // is whatever the download turns out to hold, and the GPU backend does
        // not implement all of them.
        For::Unknown => false,
    } {
        return Backend::Gpu(kvad::service::GpuMode::Q8);
    }
    let _ = what;
    Backend::Cpu(Precision::Q8)
}

/// How much is known about the model a backend is being chosen for.
///
/// Three questions, and the bug this replaced was two of them sharing a
/// spelling. The architecture used to arrive as an `Option<Arch>`, and `None`
/// meant both "no model was named" — the picker asking what this build likes
/// in general — and "a model was named that this machine has never seen".
/// Those want opposite answers, so an `Option` could not carry them: the
/// second was getting the first's, which is how naming an undownloaded model
/// came to default to a backend that might not be able to load it.
#[derive(Clone, Copy)]
pub enum For {
    /// No model in particular.
    Anything,
    /// A model on this disk, whose config names this architecture.
    ///
    /// Carried but not read in a build without a GPU backend, where there is
    /// nothing for an architecture to decide: everything gets the CPU.
    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    This(Arch),
    /// A model named but not downloaded, so there is no config to read.
    Unknown,
}

/// Every backend this build can be asked for, for the picker in the UI.
///
/// The list is what the build can do, not what the enum can name: offering a
/// GPU option that this binary cannot honour would be a picker that lies.
pub fn available() -> Vec<Choice> {
    Backend::ALL
        .iter()
        .filter(|b| cfg!(feature = "gpu") || matches!(b, Backend::Cpu(_)))
        .map(|b| Choice { id: id_of(*b), label: b.to_string() })
        .collect()
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct Choice {
    /// What the client sends back, e.g. `cpu-q8`.
    pub id: String,
    /// What a person reads, e.g. `cpu q8`.
    pub label: String,
}

/// A backend's wire name: its display name with the space made a hyphen, so
/// there is one spelling and it is safe in a URL.
pub fn id_of(backend: Backend) -> String {
    backend.to_string().replace(' ', "-")
}

/// The backend a wire name means, if this build has it: one of
/// [`Backend::ALL`], or the GPU streaming a mixture, which the Models page
/// offers per model.
pub fn parse(id: &str) -> Option<Backend> {
    Backend::ALL
        .iter()
        .copied()
        .chain([STREAMED])
        .filter(|b| cfg!(feature = "gpu") || matches!(b, Backend::Cpu(_)))
        .find(|b| id_of(*b) == id)
}

/// A mixture at q8 on the GPU with its routed experts read from the disk.
pub const STREAMED: Backend = Backend::Gpu(kvad::service::GpuMode::Q8Streamed);

/// Whether this build can load a pipeline of this class: an image
/// pipeline's, a video pipeline's, Whisper's, or VoxCPM2's.
///
/// A DiT trained by nervus is one in every build: it draws on the CPU. So is
/// a Whisper, which listens on it.
pub fn implements(pipeline: &str) -> bool {
    if [kvad::dit::PIPELINE, kvad::dit::CLIP_PIPELINE, kvad::speech::PIPELINE].contains(&pipeline) {
        return true;
    }
    #[cfg(feature = "gpu")]
    return kvad_gpu::image::PIPELINES.contains(&pipeline) || kvad_gpu::video::ltx::PIPELINES.contains(&pipeline) || pipeline == kvad::voice::PIPELINE;
    #[cfg(not(feature = "gpu"))]
    false
}

/// The pipelines this build implements, for a message.
pub fn pipelines() -> String {
    #[cfg(feature = "gpu")]
    return kvad_gpu::image::PIPELINES.iter().chain(&kvad_gpu::video::ltx::PIPELINES).chain(&[kvad::dit::PIPELINE, kvad::dit::CLIP_PIPELINE, kvad::speech::PIPELINE, kvad::voice::PIPELINE]).copied().collect::<Vec<_>>().join(", ");
    #[cfg(not(feature = "gpu"))]
    format!("{}, {}, {}", kvad::dit::PIPELINE, kvad::dit::CLIP_PIPELINE, kvad::speech::PIPELINE)
}

/// The backend a pipeline gets when nobody has said which.
///
/// SDXL and SD 1.5 run in f16 whatever they are asked, so any GPU backend is
/// the same load
/// and `gpu-bf16` is the one whose name does not promise a quantisation that
/// will not happen. Qwen-Image does not fit in bf16 on a machine this server
/// is likely to be on (41 GB of denoiser alone) and gets q8. So does FLUX:
/// its 24 GB of transformer and 9.5 GB of T5 would fit in bf16 on their own,
/// and leave room for nothing else.
///
/// LTX-2.5 runs at q8 or not at all: its DiT is 42 GB in bf16.
///
/// VoxCPM2 gets bf16: it is 4.6 GB, and q8 is no faster (docs/voice-plan.md).
///
/// A Whisper gets the GPU at q8 where there is one. On nb-whisper-large and
/// the 85 seconds of `king.mp3` that is 11× the CPU at q8 and 17× at f32
/// (docs/speech-plan.md), and its tokens are transformers' f32 ones as the
/// CPU's q8 are: the same on tiny and large, and on small the same comma
/// lost. Without a GPU it gets f32 on the CPU, which is what
/// `kvad transcribe --local` loads.
pub fn preferred_pipeline(pipeline: &str) -> Backend {
    match pipeline {
        kvad::speech::PIPELINE if gpu_here() => Backend::Gpu(kvad::service::GpuMode::Q8),
        kvad::speech::PIPELINE => Backend::Cpu(kvad::quant::Precision::F32),
        // Drawn on the CPU in f32 whatever it is asked, so the backend that
        // says so is the one it gets.
        kvad::dit::PIPELINE | kvad::dit::CLIP_PIPELINE => Backend::Cpu(kvad::quant::Precision::F32),
        "QwenImagePipeline" | "FluxPipeline" | kvad::video::LTX_PIPELINE => Backend::Gpu(kvad::service::GpuMode::Q8),
        _ => Backend::Gpu(kvad::service::GpuMode::Bf16),
    }
}

/// Whether this build has a GPU backend and this machine a GPU it can use:
/// asked once, of candle.
/// Whether a mixture of `arch` can stream its experts on this machine's GPU
/// ([`STREAMED`]), rather than only on the CPU.
pub fn streams_on_gpu(arch: Option<kvad::model::Arch>) -> bool {
    #[cfg(feature = "gpu")]
    return gpu_here()
        && arch.is_some_and(|arch| kvad_gpu::model::supports(arch) && kvad_gpu::model::hosts_experts(arch));
    #[cfg(not(feature = "gpu"))]
    {
        let _ = arch;
        false
    }
}

fn gpu_here() -> bool {
    #[cfg(feature = "gpu")]
    {
        static HERE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *HERE.get_or_init(|| kvad_gpu::model::pick_device(None).is_ok_and(|d| d.is_metal() || d.is_cuda()))
    }
    #[cfg(not(feature = "gpu"))]
    false
}

/// What an image or video pipeline on this disk will take at `backend`, or
/// `None` for anything that is not one (and for everything, in a build with
/// no GPU).
///
/// Asked of the pipeline rather than worked out from the repo's size: each
/// reads only some of its repo, in its own precision. See
/// [`kvad_gpu::image::weight_bytes`], and [`kvad_gpu::video::ltx::weight_bytes`]
/// for why a video pipeline's answer is a generation's peak instead.
pub fn pipeline_weight_bytes(repo: &str, backend: Backend) -> Option<u64> {
    if kvad::dit::is_one(repo) {
        return kvad::dit::weight_bytes(repo);
    }
    if kvad::dit::is_clips(repo) {
        return kvad::dit::clip_weight_bytes(repo);
    }
    // At the precision a CPU backend names, or as the GPU holds it.
    if kvad::speech::is_whisper(repo) {
        return match backend {
            Backend::Cpu(p) => kvad::speech::weight_bytes(repo, p),
            #[cfg(feature = "gpu")]
            Backend::Gpu(mode) => kvad::speech::local_config(repo).map(|c| kvad_gpu::speech::weight_bytes(&c, kvad_gpu::speech::DENSE, gpu::quant(mode))),
            // Refused at the load in a build without one; charged what the
            // CPU's default would take until then.
            #[cfg(not(feature = "gpu"))]
            Backend::Gpu(_) => kvad::speech::weight_bytes(repo, Precision::F32),
        };
    }
    #[cfg(feature = "gpu")]
    if let Backend::Gpu(mode) = backend {
        if kvad::voice::is_voice(repo) {
            return kvad_gpu::voice::weight_bytes(&kvad::voice::Files::local(repo)?, gpu::quant(mode));
        }
        if kvad_gpu::video::ltx::is_pipeline(repo) {
            return kvad_gpu::video::ltx::weight_bytes(repo, gpu::quant(mode));
        }
        return kvad_gpu::image::weight_bytes(repo, gpu::quant(mode));
    }
    let _ = (repo, backend);
    None
}

/// Pull a GGUF, `repo:QUANT`, and what its model reads from its base.
pub fn pull_gguf(name: &str, progress: &mut dyn FnMut(&str), watch: &kvad::weights::Watcher) -> Result<(), Box<dyn std::error::Error>> {
    #[cfg(feature = "gpu")]
    return kvad_gpu::image::pull(name, progress, watch);
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (progress, watch);
        Err(format!("{name} is a GGUF of a denoiser, and this build has no GPU backend to run one").into())
    }
}

/// Pull an image pipeline in diffusers' layout, every file its load reads.
/// Whether `repo` was one: a repo with no `model_index.json` is not, and
/// nothing of it has been fetched.
pub fn pull_pipeline(repo: &str, progress: &mut dyn FnMut(&str), watch: &kvad::weights::Watcher) -> Result<bool, Box<dyn std::error::Error>> {
    #[cfg(feature = "gpu")]
    return kvad::pipeline::pull(repo, progress, watch).map(|files| files.is_some());
    #[cfg(not(feature = "gpu"))]
    {
        let _ = progress;
        match kvad::weights::fetch_file(repo, "model_index.json", watch) {
            Ok(_) => Err(format!("{repo} is an image pipeline, and this build has no GPU backend to run one").into()),
            Err(_) => Ok(false),
        }
    }
}

/// Pull an SDXL or SD 1.5 checkpoint in one file, `repo`,
/// `repo:file.safetensors` or a path, and what it reads beside it; or a
/// LoRA, named the same ways.
pub fn pull_single(name: &str, progress: &mut dyn FnMut(&str), watch: &kvad::weights::Watcher) -> Result<(), Box<dyn std::error::Error>> {
    #[cfg(feature = "gpu")]
    return kvad::pipeline::pull_single(name, progress, watch);
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (progress, watch);
        Err(format!("{name} is a checkpoint or LoRA of an image model, and this build has no GPU backend to run one").into())
    }
}

/// Whether `repo` is LTX-2.5, by name or by the files it holds, asking the
/// disk and never the Hub.
pub fn is_ltx(repo: &str) -> bool {
    #[cfg(feature = "gpu")]
    return kvad_gpu::video::ltx::is_pipeline(repo);
    #[cfg(not(feature = "gpu"))]
    {
        let _ = repo;
        false
    }
}

/// Whether `repo`'s guided pipeline can run here: `Err` says what to fetch
/// when its files are not on this machine. Asked when a request wants
/// guidance rather than at load, since the files can be pulled after.
pub fn guided_ready(repo: &str) -> Result<(), String> {
    #[cfg(feature = "gpu")]
    if kvad_gpu::video::ltx::is_pipeline(repo) {
        return kvad_gpu::video::ltx::guided_ready(repo);
    }
    let _ = repo;
    Ok(())
}

/// Bytes one cached key or value number will take for `spec` at `backend`:
/// what the loaded session's `kv_number_bytes` will report, asked before
/// there is one, so that admission charges what the cache will hold.
///
/// f32 on the CPU. On the GPU it is the GPU crate's answer, and it depends
/// on the architecture and the quantisation: 2 for a bf16 model, 2 for a
/// quantised Llama or Qwen3.5 whose cache is f16, 4 for a quantised GPT-2 or
/// DeepSeek. The server's GPU is Metal wherever it is built with one.
pub fn kv_number_bytes(spec: &kvad::model::Spec, backend: Backend) -> usize {
    #[cfg(feature = "gpu")]
    if let Backend::Gpu(mode) = backend {
        let dtype = kvad_gpu::model::parse_dtype(gpu::DTYPE).expect("known dtype");
        return kvad_gpu::model::kv_number_bytes(spec.arch, dtype, gpu::quant(mode), cfg!(target_os = "macos"));
    }
    let _ = (spec, backend);
    std::mem::size_of::<f32>()
}

/// Bytes one number of a recurrent state will take for `spec` at `backend`,
/// as [`kv_number_bytes`] is for the attention cache: what the loaded
/// session's `state_number_bytes` will report.
///
/// f32 on the CPU. On the GPU, the dtype the model computes in: 2 for a
/// bf16 model, 4 for a quantised one, which computes in f32 — whatever its
/// attention cache is kept in.
pub fn state_number_bytes(spec: &kvad::model::Spec, backend: Backend) -> usize {
    #[cfg(feature = "gpu")]
    if let Backend::Gpu(mode) = backend {
        let dtype = kvad_gpu::model::parse_dtype(gpu::DTYPE).expect("known dtype");
        return kvad_gpu::model::state_number_bytes(dtype, gpu::quant(mode));
    }
    let _ = (spec, backend);
    std::mem::size_of::<f32>()
}

#[cfg(feature = "gpu")]
mod gpu {
    use kvad::runtime::Llm;
    use kvad::service::{GpuMode, Model};
    use kvad::weights::Watcher;

    /// The dtype every GPU model is loaded at, as `kvad_gpu` spells it. One
    /// place, because `kv_number_bytes` and `state_number_bytes` have to
    /// agree with `load` about it.
    pub(super) const DTYPE: &str = "bf16";

    /// The quantisation a mode names, as `kvad_gpu` spells it.
    pub(super) fn quant(mode: GpuMode) -> Option<kvad_gpu::model::Quant> {
        let name = match mode {
            GpuMode::Bf16 => "none",
            GpuMode::Q8 | GpuMode::Q8Streamed => "q8",
            GpuMode::Q4 => "q4",
        };
        kvad_gpu::model::parse_quant(name).expect("known quant")
    }

    /// A run of a model's layers on the GPU: a stage of a model that is
    /// across several machines.
    pub fn stage(
        name: &str,
        paths: &[std::path::PathBuf],
        spec: &kvad::model::Spec,
        mode: GpuMode,
        layers: std::ops::Range<usize>,
        progress: &mut dyn FnMut(&str),
    ) -> Result<Box<dyn kvad::cluster::stage::Stage>, kvad::cluster::stage::Fault> {
        let dtype = kvad_gpu::model::parse_dtype(DTYPE).expect("known dtype");
        let (quant, device) = (quant(mode), kvad_gpu::model::pick_device(None).map_err(|e| e.to_string())?);
        let stage = kvad_gpu::model::stage::GpuStage::load(name, paths, spec.clone(), dtype, quant, device, layers, progress).map_err(|e| e.to_string())?;
        Ok(Box::new(stage))
    }

    /// How long a layer this wide takes the GPU at `mode`.
    pub fn speed(n_embd: usize, intermediate: usize, mode: GpuMode) -> Result<kvad::cluster::plan::Speed, String> {
        let dtype = kvad_gpu::model::parse_dtype(DTYPE).expect("known dtype");
        let (quant, device) = (quant(mode), kvad_gpu::model::pick_device(None).map_err(|e| e.to_string())?);
        kvad_gpu::model::stage::bench(n_embd, intermediate, dtype, quant, device).map_err(|e| e.to_string())
    }

    /// A language model whole on the GPU, from files already found.
    pub fn whole(
        id: &str,
        files: &kvad::weights::ModelFiles,
        spec: &kvad::model::Spec,
        mode: GpuMode,
        progress: &mut dyn FnMut(&str),
    ) -> Result<Box<dyn kvad::model::Session>, Box<dyn std::error::Error>> {
        let dtype = kvad_gpu::model::parse_dtype(DTYPE).expect("known dtype");
        let (quant, device) = (quant(mode), kvad_gpu::model::pick_device(None).map_err(|e| e.to_string())?);
        kvad_gpu::model::session(id, &files.weights, spec, dtype, quant, device, progress)
    }

    pub fn paint(
        repo: &str,
        mode: GpuMode,
        progress: &mut dyn FnMut(&str),
        watch: &Watcher,
    ) -> Result<Model, Box<dyn std::error::Error>> {
        Ok(Model::Image(kvad_gpu::image::load(repo, quant(mode), progress, watch)?))
    }

    /// A Whisper on the GPU: dense in `kvad_gpu::speech::DENSE` at
    /// `gpu-bf16`, which says why it is not bf16.
    pub fn listen(
        repo: &str,
        mode: GpuMode,
        progress: &mut dyn FnMut(&str),
        watch: &Watcher,
    ) -> Result<Model, Box<dyn std::error::Error>> {
        Ok(Model::Speech(Box::new(kvad_gpu::speech::load(repo, kvad_gpu::speech::DENSE, quant(mode), progress, watch)?)))
    }

    /// Text to speech on the GPU.
    pub fn speak(
        repo: &str,
        mode: GpuMode,
        progress: &mut dyn FnMut(&str),
        watch: &Watcher,
    ) -> Result<Model, Box<dyn std::error::Error>> {
        Ok(Model::Voice(kvad_gpu::voice::load(repo, quant(mode), progress, watch)?))
    }

    pub fn film(
        repo: &str,
        mode: GpuMode,
        progress: &mut dyn FnMut(&str),
        watch: &Watcher,
    ) -> Result<Model, Box<dyn std::error::Error>> {
        Ok(Model::Video(Box::new(kvad_gpu::video::ltx::Ltx::load(repo, quant(mode), progress, watch)?)))
    }

    pub fn load(
        repo: &str,
        mode: GpuMode,
        progress: &mut dyn FnMut(&str),
        watch: &Watcher,
    ) -> Result<Llm, Box<dyn std::error::Error>> {
        let dtype = kvad_gpu::model::parse_dtype(DTYPE).expect("known dtype");
        let quant = quant(mode);
        let host = mode == GpuMode::Q8Streamed;
        if host {
            write_cpu_cache(repo, progress, watch)?;
        }
        // Which architecture this is, and whether there is a GPU
        // implementation of it, is the GPU crate's question and is answered
        // in one place: `session` dispatches on the config and names what it
        // has if it cannot. The server kept its own copy of that answer
        // until GPT-2 and DeepSeek arrived on the GPU and the CLI could run
        // models this could not — a list in two places is a list that
        // disagrees.
        let id = kvad::weights::model_id(repo);
        Llm::load_custom(repo, progress, watch, &mut |files, spec, progress| {
            let device = kvad_gpu::model::pick_device(None)?;
            kvad_gpu::model::session_at(&id, &files.weights, spec, dtype, quant, device, host, progress)
        })
    }

    /// The CPU engine's q8 cache file, which a streamed GPU load reads its
    /// experts from: written by a CPU load at q8 when it is not there yet,
    /// once, which takes minutes for a big mixture.
    fn write_cpu_cache(repo: &str, progress: &mut dyn FnMut(&str), watch: &Watcher) -> Result<(), Box<dyn std::error::Error>> {
        let id = kvad::weights::model_id(repo);
        if kvad::qcache::path_for(&id, kvad::quant::Precision::Q8).exists() {
            return Ok(());
        }
        progress("writing the q8 cache file the GPU streams experts from, once");
        drop(kvad::service::cpu_loader()(repo, kvad::service::Backend::Cpu(kvad::quant::Precision::Q8), progress, watch)?);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The preference is a backend this build actually has, whichever build
    /// this is, and it never offers the GPU for an architecture the GPU
    /// backend cannot load.
    #[test]
    fn the_preferred_backend_is_one_this_build_can_load() {
        let cases = [
            For::Anything,
            For::This(Arch::require("llama")),
            For::This(Arch::require("deepseek_v3")),
            For::Unknown,
        ];
        for what in cases {
            let id = id_of(preferred(what));
            assert!(parse(&id).is_some(), "preferred `{id}` and could not parse it");
        }
        assert_eq!(
            id_of(preferred(For::This(Arch::require("llama")))),
            if cfg!(feature = "gpu") { "gpu-q8" } else { "cpu-q8" },
        );
        // No GPU implementation of V3, so no GPU default for it — even in a
        // build that has the GPU backend.
        assert_eq!(id_of(preferred(For::This(Arch::require("deepseek_v3")))), "cpu-q8");
        // And knowing nothing about a named model is not the same as being
        // asked about no model: the architecture arrives with the download,
        // and the engine reads one the GPU backend has no implementation for.
        assert_eq!(id_of(preferred(For::Unknown)), "cpu-q8");
    }

    /// Whatever the picker offers, the server must be able to load. The two
    /// come from the same filter so that they cannot disagree.
    #[test]
    fn every_offered_backend_parses_back() {
        let offered = available();
        assert!(!offered.is_empty());
        for choice in &offered {
            assert!(parse(&choice.id).is_some(), "offered `{}` and could not parse it", choice.id);
        }
        assert!(offered.iter().any(|c| c.id == "cpu-q8"));
        assert_eq!(parse("cpu-q8").map(id_of).as_deref(), Some("cpu-q8"));
        assert!(parse("nonsense").is_none());
        assert_eq!(offered.iter().any(|c| c.id.starts_with("gpu-")), cfg!(feature = "gpu"));
        // Streaming on the GPU is offered per model, not in the picker, and
        // its name parses back where there is a GPU.
        assert_eq!(id_of(STREAMED), "gpu-q8-streamed");
        assert!(!offered.iter().any(|c| c.id == "gpu-q8-streamed"));
        assert_eq!(parse("gpu-q8-streamed"), cfg!(feature = "gpu").then_some(STREAMED));
    }
}
