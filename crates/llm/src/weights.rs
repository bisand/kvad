//! Fetching models from the HuggingFace Hub and reading their weights.
//!
//! # safetensors
//!
//! The format is deliberately boring, which is the point — the older `.bin`
//! format was a pickled Python object graph, i.e. arbitrary code execution on
//! load. A safetensors file is:
//!
//! ```text
//! [8 bytes: header length, little-endian u64]
//! [header: JSON mapping tensor name -> {dtype, shape, byte offsets}]
//! [the raw tensor bytes, back to back]
//! ```
//!
//! So loading is: parse a small JSON blob, then slice into a memory map.
//!
//! Models above a few GB are split into shards, with a
//! `model.safetensors.index.json` mapping each tensor name to the file holding
//! it. [`Checkpoint`] hides that: open all the shards, build one name index,
//! and look tensors up without caring where they live.
//!
//! # Models that are not on the Hub
//!
//! Wherever a repo id is accepted, a directory is too: if the name given is a
//! directory that exists, it is read in place and nothing is fetched. That is
//! how a model trained by this repository's own `nervus` gets here, and the
//! rule — an existing directory wins over a repo of the same name — is the one
//! `transformers` uses, so nobody has to learn a second one. The directory
//! holds what a Hub repo would: `config.json`, `tokenizer.json`, and either
//! `model.safetensors` or a shard index.
//!
//! A directory is a poor name, though. `kvad train --name shakespeare` puts
//! its model in a home of its own — `$XDG_DATA_HOME/kvad/models/shakespeare`
//! — and from then on the bare word `shakespeare` means that model from any
//! working directory. So a model name is resolved in three steps, in this
//! order:
//!
//! 1. a directory of that name that exists, relative to where you are;
//! 2. a model of that name trained here;
//! 3. a repo id on the Hub.
//!
//! The three cannot be confused by accident. A Hub repo id always contains a
//! slash (`owner/name`) and a trained model's name never may, because it has
//! to be one path component — which is also what keeps `../../etc` from being
//! a model name. And step 1 comes first so that the `transformers` rule still
//! holds: a directory that is there wins.

use crate::tensor::Tensor;
use safetensors::{tensor::TensorView, Dtype, SafeTensors};
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

pub struct ModelFiles {
    pub weights: Vec<PathBuf>,
    pub tokenizer: PathBuf,
    pub config: PathBuf,
    /// Holds the chat template, when the model has one.
    pub tokenizer_config: Option<PathBuf>,
    pub generation_config: Option<PathBuf>,
}

/// Where everything this machine cannot download again is kept.
///
/// Data rather than cache, because a model you trained has exactly one copy,
/// and so does the server's database. Settings live next door under
/// `XDG_CONFIG_HOME`; see [`crate::hub::config_dir`]. Models pulled from the
/// Hub come in here too when this directory was chosen rather than defaulted;
/// see [`crate::hub::cache_dir`].
///
/// [`chosen_data_dir`], or `$XDG_DATA_HOME/kvad`, or `~/.local/share/kvad`.
///
/// Worked out every time rather than once, because it is cheap next to what
/// anybody does with the answer and a test that points it somewhere else
/// should not have to be the first to ask.
pub fn data_dir() -> PathBuf {
    chosen_data_dir().unwrap_or_else(default_data_dir)
}

/// The data directory somebody named, if anybody did. The first of these
/// that says anything:
///
/// 1. what this process was told with [`set_data_dir`] — `kvad-serve`, which
///    has read the config file it was started with, and may have been told
///    that nobody named one;
/// 2. `KVAD_DATA_DIR`;
/// 3. `dir` under `[data]` in `kvad.toml`.
pub fn chosen_data_dir() -> Option<PathBuf> {
    if let Some(fixed) = FIXED_DATA_DIR.get() {
        return fixed.clone();
    }
    if let Some(dir) = std::env::var_os("KVAD_DATA_DIR").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(dir));
    }
    // A kvad.toml that does not parse is reported by whatever reads it for
    // its own sake — every command that talks to a server, and the server.
    // This only wants one key, and falls back rather than failing a path.
    crate::client::Settings::read().ok().and_then(|s| s.data_dir)
}

/// `$XDG_DATA_HOME/kvad`, or `~/.local/share/kvad`: the data directory when
/// nothing names another.
pub fn default_data_dir() -> PathBuf {
    let base = std::env::var("XDG_DATA_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|_| home().join(".local/share"));
    base.join("kvad")
}

static FIXED_DATA_DIR: std::sync::OnceLock<Option<PathBuf>> = std::sync::OnceLock::new();

/// Settle [`chosen_data_dir`] for the rest of this process: `None` for "the
/// default", which is an answer too.
///
/// For `kvad-serve`, which may have been started with `--config` naming a
/// file other than the one [`data_dir`] would read. Only the first call
/// counts.
pub fn set_data_dir(chosen: Option<PathBuf>) {
    let _ = FIXED_DATA_DIR.set(chosen);
}

/// A directory as a config file wrote it: `~/` is the home directory, and
/// anything else relative is taken from the file's own directory, so that
/// the file means the same thing whoever reads it and from wherever.
pub fn configured_dir(written: &str, config_file: &Path) -> PathBuf {
    let path = match written.strip_prefix("~/") {
        Some(rest) => home().join(rest),
        None if written == "~" => home(),
        None => PathBuf::from(written),
    };
    match path.is_absolute() {
        true => path,
        false => config_file.parent().unwrap_or(Path::new(".")).join(path),
    }
}

/// Where models trained on this machine live: `models` under [`data_dir`].
pub fn models_dir() -> PathBuf {
    data_dir().join("models")
}

fn home() -> PathBuf {
    std::env::var("HOME").map(PathBuf::from).unwrap_or_else(|_| PathBuf::from("."))
}

/// Whether `name` is usable as the name of a trained model: exactly one
/// ordinary path component.
///
/// This is the check that makes `models_dir().join(name)` safe to build. A
/// name with a slash in it, an absolute path, `.` or `..` would all escape
/// the models directory, and `..` is the one somebody would try.
pub fn is_model_name(name: &str) -> bool {
    let mut parts = Path::new(name).components();
    matches!(parts.next(), Some(std::path::Component::Normal(_))) && parts.next().is_none()
}

/// Where a model trained here by that name lives, if one does.
///
/// The path comes back resolved, as [`local_dir`]'s does, so that the two
/// answers can be compared and neither depends on how the models home was
/// reached.
pub fn trained_dir(name: &str) -> Option<PathBuf> {
    let dir = models_dir().join(name);
    (is_model_name(name) && dir.is_dir()).then(|| std::fs::canonicalize(&dir).unwrap_or(dir))
}

/// The directory a model name refers to on this machine, if any: a directory
/// that exists as typed, else a model trained here under that name.
pub fn local_dir(model: &str) -> Option<PathBuf> {
    let typed = Path::new(model);
    if typed.is_dir() {
        return Some(std::fs::canonicalize(typed).unwrap_or_else(|_| typed.to_path_buf()));
    }
    trained_dir(model)
}

/// Whether `model` names a directory on this machine rather than a Hub repo.
pub fn is_local(model: &str) -> bool {
    local_dir(model).is_some()
}

/// Whether `model` was written the way paths are and repo ids never are.
pub fn looks_like_path(model: &str) -> bool {
    model.starts_with(['.', '/', '~'])
}

/// The name a model is known by once loaded: a repo id as it is, a model
/// trained here by its bare name, any other directory by its absolute path.
///
/// Anything keyed on the name — the quantised-weight cache above all — must
/// not think `out/readme`, `./out/readme` and the same words typed from
/// another working directory are three models, or worse, one. The same goes
/// for `shakespeare` and the long path it stands for, which is why a trained
/// model resolves *back* to its name here rather than forward to its path.
pub fn model_id(model: &str) -> String {
    match local_dir(model) {
        Some(dir) => trained_name(&dir).unwrap_or_else(|| dir.display().to_string()),
        None => model.to_string(),
    }
}

/// The name of a trained model, given its directory — the reverse of
/// [`trained_dir`], and `None` for a directory that is not in the models home.
pub fn trained_name(dir: &Path) -> Option<String> {
    let root = std::fs::canonicalize(models_dir()).ok()?;
    let dir = std::fs::canonicalize(dir).ok()?;
    (dir.parent()? == root).then(|| dir.file_name()?.to_str().map(str::to_string))?
}

/// Where Qwen4's repos keep the tokenizer everybody else reads.
///
/// At their root is a tokenizer in Python with the chat format written as
/// code; `tokenizer.json` and `chat_template.jinja`, the same vocabulary and
/// the same text, are in here "for compatibility".
pub const COMPAT: &str = "tokenizer-compat/";

impl ModelFiles {
    /// The files of a model that is already in `dir`.
    pub fn from_dir(dir: &Path) -> Res<Self> {
        ModelFiles::from_dir_for(dir, None)
    }

    /// As [`ModelFiles::from_dir`], with only the weight files that hold a
    /// tensor `wants` says yes to: see [`fetch_for`].
    pub fn from_dir_for(dir: &Path, wants: Option<Wants>) -> Res<Self> {
        let need = |name: &str| -> Res<PathBuf> {
            let path = dir.join(name);
            match path.is_file() {
                true => Ok(path),
                false => Err(format!("{} has no {name}", dir.display()).into()),
            }
        };
        let maybe = |name: &str| Some(dir.join(name)).filter(|p| p.is_file());

        let weights = match maybe("model.safetensors") {
            Some(single) => vec![single],
            None => {
                let index = maybe("model.safetensors.index.json").ok_or_else(|| {
                    format!("{} has no model.safetensors, and no shard index either", dir.display())
                })?;
                shards_for(&index, wants)?.iter().map(|s| need(s)).collect::<Res<Vec<_>>>()?
            }
        };

        Ok(ModelFiles {
            weights,
            tokenizer: need("tokenizer.json").or_else(|e| need(&format!("{COMPAT}tokenizer.json")).map_err(|_| e))?,
            config: need("config.json")?,
            tokenizer_config: maybe("tokenizer_config.json"),
            generation_config: maybe("generation_config.json"),
        })
    }
}

/// The distinct files a shard index points at.
fn shard_names(index: &Path) -> Res<Vec<String>> {
    shards_for(index, None)
}

/// Says, of a tensor's name, whether somebody wants it.
pub type Wants<'a> = &'a dyn Fn(&str) -> bool;

/// The files a shard index points at that hold at least one tensor
/// `wants` says yes to — or every file, asked with no `wants`.
///
/// This is how a machine holding layers 20 to 49 of a model downloads
/// those and not the other three hundred gigabytes. A large checkpoint is
/// a dozen files and an index from every tensor's name to the file it is
/// in; a tensor's name says which layer it belongs to; so which files a
/// run of layers needs is known before a byte of any of them is fetched.
/// The cut is by file and not by tensor: a file that holds one wanted
/// tensor is fetched whole, with whatever else is in it.
fn shards_for(index: &Path, wants: Option<Wants>) -> Res<Vec<String>> {
    let json = read_json(index)?;
    let map = json.get("weight_map").and_then(|m| m.as_object()).ok_or("shard index has no weight_map")?;

    // Many tensor names point at the same handful of files.
    let mut shards: Vec<String> = map
        .iter()
        .filter(|(tensor, _)| wants.is_none_or(|wants| wants(tensor)))
        .filter_map(|(_, file)| file.as_str().map(String::from))
        .collect();
    shards.sort();
    shards.dedup();
    Ok(shards)
}

/// What a fetch is doing, in numbers rather than words.
///
/// This exists *beside* the line of text a fetch already reports, not instead
/// of it. "fetching model.safetensors" is what a person reads; a progress bar
/// needs to know that 412 of 990 MB have arrived, and a bar is the only
/// honest way to show a download that takes two minutes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Fetch {
    /// Nothing will be downloaded: the model is already a directory here.
    Local,
    /// The checkpoint is split, and this many shards are about to be fetched.
    Shards(usize),
    /// Bytes moved so far for one file. `total` is 0 when the size is not
    /// known — a file answered from the cache reports that it is done and
    /// never says how big it was.
    Download { file: String, bytes: u64, total: u64 },
    /// A file is on disk, whether it was downloaded now or cached earlier.
    Fetched { file: String },
    /// A model loaded across several machines, and what one of them has
    /// just done about the layers it was given. Every machine loads at
    /// once, so these come interleaved, and it is the name that says whose
    /// each is. This machine is one of them, under its own name.
    Part { machine: String, layers: [usize; 2], step: Part },
}

/// A step of one machine's part of a load: see [`Fetch::Part`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Part {
    /// It has been asked for its layers, and has said nothing yet.
    Asked,
    /// A line of its own about what it is doing.
    Said(String),
    /// Bytes of a file it is downloading, as [`Fetch::Download`].
    Download { file: String, bytes: u64, total: u64 },
    /// A file it has on its disk now.
    Fetched { file: String },
    /// Its layers are in memory, in this many bytes, and it can run them.
    Ready { bytes: u64 },
    /// It could not, and the load has failed with it.
    Failed(String),
}

/// Where [`Fetch`] events go.
///
/// Two things make this unlike the `&mut dyn FnMut(&str)` beside it, and both
/// come from `hf-hub`: it takes `&self`, and it is `Send + Sync`. The
/// download runs on tokio tasks of its own while this thread sits blocked
/// inside the request, so the handler is called from a thread that is not
/// this one and cannot be handed a `&mut` to anything on it.
///
/// A watcher nobody is listening to drops every event, so callers that do not
/// want progress pass [`Watcher::none`] rather than an `Option`.
#[derive(Clone, Default)]
pub struct Watcher(Option<Arc<dyn Fn(Fetch) + Send + Sync>>);

impl Watcher {
    pub fn new(f: impl Fn(Fetch) + Send + Sync + 'static) -> Self {
        Watcher(Some(Arc::new(f)))
    }

    /// A watcher that discards everything. What [`fetch_with`] uses.
    pub fn none() -> Self {
        Watcher(None)
    }

    pub fn is_listening(&self) -> bool {
        self.0.is_some()
    }

    /// Tell whoever is listening. Public for a loader that is not in this
    /// crate: what makes a cluster worker's stages may be.
    pub fn emit(&self, event: Fetch) {
        if let Some(f) = &self.0 {
            f(event);
        }
    }
}

impl std::fmt::Debug for Watcher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("Watcher").field(&self.is_listening()).finish()
    }
}

/// Adapts one `hf-hub` download to a [`Watcher`].
///
/// Every event is reported under the filename this relay was built for rather
/// than the one `hf-hub` names, so that a caller drawing a bar sees the file
/// it asked for whichever path the download took. One `download_file` call
/// fetches exactly one file, so the two can only ever be the same name; the
/// xet batch path does not carry a name at all.
struct Relay {
    file: String,
    watch: Watcher,
}

impl hf_hub::progress::ProgressHandler for Relay {
    fn on_progress(&self, event: &hf_hub::progress::ProgressEvent) {
        use hf_hub::progress::{DownloadEvent as D, FileStatus, ProgressEvent as P};
        let file = || self.file.clone();
        match event {
            P::Download(D::Progress { files }) => {
                for f in files {
                    self.watch.emit(match f.status {
                        FileStatus::Complete => Fetch::Fetched { file: file() },
                        _ => Fetch::Download {
                            file: file(),
                            bytes: f.bytes_completed,
                            total: f.total_bytes,
                        },
                    });
                }
            }
            P::Download(D::AggregateProgress { bytes_completed, total_bytes, .. }) => {
                self.watch.emit(Fetch::Download {
                    file: file(),
                    bytes: *bytes_completed,
                    total: *total_bytes,
                });
            }
            _ => {}
        }
    }
}

/// Everything needed to run `repo_id`, from the Hub cache on this machine
/// where it is there and downloaded where it is not, reporting progress to
/// stderr. A directory is used as it is.
pub fn fetch(repo_id: &str) -> Res<ModelFiles> {
    fetch_with(repo_id, &mut |msg| eprintln!("  {msg}"))
}

/// As [`fetch`], but progress goes to a callback.
///
/// The TUI needs this: anything written straight to stderr lands on top of the
/// rendered frame and corrupts the display.
pub fn fetch_with(repo_id: &str, progress: &mut dyn FnMut(&str)) -> Res<ModelFiles> {
    fetch_watched(repo_id, progress, &Watcher::none())
}

/// As [`fetch_with`], and also reporting [`Fetch`] events to `watch`.
///
/// Loading is not updating. A file the cache has is used without asking the
/// Hub whether a newer one exists, because asking is a request per file, and
/// `hf-hub` retries each one before it falls back to the cache it could have
/// read in the first place — for three minutes a file when DNS for the Hub
/// is timing out. With huggingface.co
/// unreachable, a service restart spent nine minutes on three such probes
/// for a 14B model the cache held in full, and had loaded nothing.
/// [`pull_watched`] is the one that asks.
pub fn fetch_watched(
    repo_id: &str,
    progress: &mut dyn FnMut(&str),
    watch: &Watcher,
) -> Res<ModelFiles> {
    resolve(repo_id, progress, watch, Ask::CacheFirst, None)
}

/// As [`fetch_with`], for a part of a model: of a checkpoint split across
/// files, only the files that hold a tensor `wants` says yes to are
/// fetched, and only those are in the answer. A checkpoint in one file is
/// that file whatever is wanted of it.
///
/// What a worker calls, with [`crate::model::Shard::wants`]: see
/// [`shards_for`].
pub fn fetch_for(repo_id: &str, wants: Wants, progress: &mut dyn FnMut(&str), watch: &Watcher) -> Res<ModelFiles> {
    resolve(repo_id, progress, watch, Ask::CacheFirst, Some(wants))
}

/// As [`fetch`], but asking the Hub for every file, so that a model already
/// in the cache is brought up to the repo's latest revision. What `kvad pull`
/// means.
pub fn pull(repo_id: &str) -> Res<ModelFiles> {
    pull_watched(repo_id, &mut |msg| eprintln!("  {msg}"), &Watcher::none())
}

/// As [`pull`], with progress to a callback and [`Fetch`] events to `watch`.
pub fn pull_watched(repo_id: &str, progress: &mut dyn FnMut(&str), watch: &Watcher) -> Res<ModelFiles> {
    resolve(repo_id, progress, watch, Ask::Hub, None)
}

/// The files of `repo_id` if all of them are on this machine already — a
/// directory, or the Hub cache — and `None` if any would need a download.
/// Never touches the network.
pub fn in_cache(repo_id: &str) -> Option<ModelFiles> {
    resolve(repo_id, &mut |_| {}, &Watcher::none(), Ask::CacheOnly, None).ok()
}

/// What the Hub cache on this machine knows about one file of a repo, found
/// without asking the Hub.
///
/// Three answers rather than two, because "not in the cache" means two
/// different things. `hf-hub` writes a `.no_exist` marker when the Hub says a
/// file is not in the repo, so a file the cache has already asked about and
/// been told is missing can be treated as missing — a language model has no
/// `model_index.json`, a split checkpoint no `model.safetensors` — while one
/// it has never asked about can only be found out by asking.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Cached {
    /// On disk, at this path.
    Here(PathBuf),
    /// The Hub said, at the revision the cache holds, that there is no such file.
    Absent,
    /// Nothing is known here; only the Hub can say.
    Unknown,
}

/// [`Cached`] for `filename` in `repo_id`. A directory standing in for the
/// repo is complete by definition, so a file it lacks is [`Cached::Absent`].
pub fn cached(repo_id: &str, filename: &str) -> Cached {
    if let Some(dir) = local_dir(repo_id) {
        let path = dir.join(filename);
        return match path.is_file() {
            true => Cached::Here(path),
            false => Cached::Absent,
        };
    }
    let Some((owner, name)) = repo_id.split_once('/') else { return Cached::Unknown };
    match crate::hub::client() {
        Ok(client) => look(&client.model(owner, name), filename),
        Err(_) => Cached::Unknown,
    }
}

/// `file` from `repo` if it is already on this machine: in a directory
/// standing in for the repo, or in the Hub cache, at any revision it holds.
pub fn local_file(repo: &str, file: &str) -> Option<PathBuf> {
    if let Some(dir) = local_dir(repo) {
        return Some(dir.join(file)).filter(|p| p.is_file());
    }
    let snapshots = crate::hub::cache_dir().join(format!("models--{}", repo.replace('/', "--"))).join("snapshots");
    std::fs::read_dir(snapshots).ok()?.flatten().map(|e| e.path().join(file)).find(|p| p.is_file())
}

fn look(repo: &hf_hub::HFRepositorySync<hf_hub::RepoTypeModel>, filename: &str) -> Cached {
    match repo.download_file().filename(filename.to_string()).local_files_only(true).send() {
        Ok(path) => Cached::Here(path),
        Err(hf_hub::HFError::EntryNotFound { .. }) => Cached::Absent,
        Err(_) => Cached::Unknown,
    }
}

/// How far [`resolve`] may go for a file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Ask {
    /// The cache, and nothing else.
    CacheOnly,
    /// The cache, and the Hub for what the cache cannot answer.
    CacheFirst,
    /// The Hub for every file, as a pull does. `hf-hub` still skips the
    /// download of a file whose etag has not changed.
    Hub,
}

fn resolve(repo_id: &str, progress: &mut dyn FnMut(&str), watch: &Watcher, ask: Ask, wants: Option<Wants>) -> Res<ModelFiles> {
    if let Some(dir) = local_dir(repo_id) {
        progress(match trained_name(&dir) {
            Some(_) => "a model trained here; nothing to fetch",
            None => "a directory on this machine; nothing to fetch",
        });
        watch.emit(Fetch::Local);
        return ModelFiles::from_dir_for(&dir, wants);
    }
    // Typed as a path, so meant as one: say the directory is missing, rather
    // than go and ask the Hub for a repo called `./out`.
    if looks_like_path(repo_id) {
        return Err(format!("`{repo_id}` looks like a path, and there is no such directory").into());
    }

    let (owner, name) = repo_id.split_once('/').ok_or_else(|| {
        // No slash, so it cannot be a repo id and was not a trained model
        // either. Say which of the two they might have meant.
        format!(
            "`{repo_id}` is not a model trained here, and a Hub repo id looks like \
             `openai-community/gpt2`. `kvad ls` lists what is on this machine."
        )
    })?;

    let client = crate::hub::client()?;
    let repo = client.model(owner, name);

    let repo = &repo;
    let progress = std::cell::RefCell::new(progress);
    let downloaded = std::cell::Cell::new(false);
    // `hf-hub` emits nothing at all when no handler is set, so a fetch nobody
    // is watching pays for none of this.
    let handler = |filename: &str| {
        watch
            .is_listening()
            .then(|| hf_hub::progress::Progress::new(Relay { file: filename.to_string(), watch: watch.clone() }))
    };
    let fetched = |filename: &str, path: PathBuf| -> PathBuf {
        watch.emit(Fetch::Fetched { file: filename.to_string() });
        path
    };
    let cache = |filename: &str| match ask {
        Ask::Hub => Cached::Unknown,
        _ => look(repo, filename),
    };
    let download = |filename: &str| -> Res<PathBuf> {
        if ask == Ask::CacheOnly {
            return Err(format!("{repo_id} has no {filename} in the cache here").into());
        }
        downloaded.set(true);
        let path = repo
            .download_file()
            .filename(filename.to_string())
            .maybe_progress(handler(filename))
            .send()?;
        Ok(fetched(filename, path))
    };
    let get = |filename: &str| -> Res<PathBuf> {
        match cache(filename) {
            Cached::Here(path) => Ok(fetched(filename, path)),
            Cached::Absent => Err(format!("{repo_id} has no {filename}").into()),
            Cached::Unknown => {
                if ask != Ask::CacheOnly {
                    (progress.borrow_mut())(&format!("fetching {filename}"));
                }
                download(filename)
            }
        }
    };
    let try_get = |filename: &str| -> Option<PathBuf> {
        match cache(filename) {
            Cached::Here(path) => Some(fetched(filename, path)),
            Cached::Absent => None,
            Cached::Unknown => download(filename).ok(),
        }
    };
    let sharded = |index: PathBuf| -> Res<Vec<PathBuf>> {
        let shards = shards_for(&index, wants)?;
        (progress.borrow_mut())(&match wants {
            None => format!("checkpoint is split across {} shards", shards.len()),
            Some(_) => format!("checkpoint is split across {} shards, of which {} hold what is wanted here", shard_names(&index)?.len(), shards.len()),
        });
        watch.emit(Fetch::Shards(shards.len()));
        shards.iter().map(|s| get(s)).collect()
    };
    // Every shard an index in the cache names is in the cache too. The fetch
    // that put them there asked for `model.safetensors` first and would have
    // stopped at it, so a complete set of shards also says that there is no
    // single file — whether or not a `.no_exist` marker is there to say so.
    let whole_set = || -> Option<PathBuf> {
        let Cached::Here(index) = cache("model.safetensors.index.json") else { return None };
        let shards = shards_for(&index, wants).ok()?;
        shards.iter().all(|s| matches!(cache(s), Cached::Here(_))).then_some(index)
    };

    // The config first: it is kilobytes, and a repo without one is no
    // language model, which is better found out before its weights are
    // fetched than after. A repo whose only model is a checkpoint in one
    // file is refused here, and its pull then reads the file's header first
    // (`crate::checkpoint`), and fetches it only if it is one.
    let config = get("config.json")?;

    // Single file, or a shard index naming several.
    let weights = match cache("model.safetensors") {
        Cached::Here(single) => vec![fetched("model.safetensors", single)],
        other => match (other, whole_set()) {
            (_, Some(index)) => sharded(index)?,
            (Cached::Absent, None) => sharded(get("model.safetensors.index.json")?)?,
            _ => match try_get("model.safetensors") {
                Some(single) => vec![single],
                None => sharded(get("model.safetensors.index.json")?)?,
            },
        },
    };

    // The chat template, when a repo keeps it in a file of its own rather than
    // in `tokenizer_config.json`, as Mistral 3's do. Fetched so it is in the
    // snapshot beside that file, where `ChatTemplate` looks for it. By a pull
    // only: a load from the cache asks the Hub for nothing, and a repo
    // without the file would otherwise be asked about it on every load.
    if ask == Ask::Hub {
        let _ = try_get("chat_template.jinja").or_else(|| try_get(&format!("{COMPAT}chat_template.jinja")));
    }
    let files = ModelFiles {
        weights,
        tokenizer: get("tokenizer.json").or_else(|e| get(&format!("{COMPAT}tokenizer.json")).map_err(|_| e))?,
        config,
        tokenizer_config: try_get("tokenizer_config.json"),
        generation_config: try_get("generation_config.json"),
    };
    if !downloaded.get() {
        (progress.borrow_mut())("in the Hub cache on this machine; nothing to fetch");
    }
    Ok(files)
}

/// One file of a repo, by its path inside the repo, from the cache or
/// downloaded — or from a directory standing in for the repo.
///
/// [`fetch_watched`] knows what a language model's repo holds and asks for
/// exactly that. A diffusion pipeline's repo is laid out differently — a
/// directory per model, `unet/diffusion_pytorch_model.fp16.safetensors`
/// beside `text_encoder/model.fp16.safetensors` — and the caller is the only
/// one who knows which of its several variants it wants, so it names them.
///
/// The cache is read first, as [`fetch_watched`] reads it, and a file the Hub
/// has already said is not in the repo is an error without asking again.
pub fn fetch_file(repo_id: &str, filename: &str, watch: &Watcher) -> Res<PathBuf> {
    if let Some(dir) = local_dir(repo_id) {
        let path = dir.join(filename);
        return match path.is_file() {
            true => Ok(path),
            false => Err(format!("{} has no {filename}", dir.display()).into()),
        };
    }
    let (owner, name) =
        repo_id.split_once('/').ok_or_else(|| format!("`{repo_id}` is not a directory here or a Hub repo id"))?;
    let client = crate::hub::client()?;
    let repo = client.model(owner, name);
    let path = match look(&repo, filename) {
        Cached::Here(path) => path,
        Cached::Absent => return Err(format!("{repo_id} has no {filename}").into()),
        Cached::Unknown => {
            let progress = watch
                .is_listening()
                .then(|| hf_hub::progress::Progress::new(Relay { file: filename.to_string(), watch: watch.clone() }));
            repo.download_file().filename(filename.to_string()).maybe_progress(progress).send()?
        }
    };
    watch.emit(Fetch::Fetched { file: filename.to_string() });
    Ok(path)
}

/// Names a checkpoint may hold that are not weights, so leaving them unread is
/// correct rather than a gap in the implementation.
///
/// Each is a constant an engine builds for itself. `rotary_emb.inv_freq` is the
/// RoPE frequency table, which Llama-2-era exports saved as a buffer and every
/// loader here computes from `rope_theta`. GPT-2's `attn.bias` is its causal
/// mask — a lower-triangular block of ones the size of the context window,
/// stored because `torch` had nowhere else to put it. CLIP's
/// `embeddings.position_ids` is the numbers 0 to 76, which older exports of
/// its text model (SD 1.5's) saved the same way.
///
/// The list is exact on purpose. Anything not here that nobody reads is a piece
/// of the model that is not running.
pub fn derived(name: &str) -> bool {
    name.ends_with("rotary_emb.inv_freq")
        || name.ends_with("embeddings.position_ids")
        || name.ends_with("attn.bias")
        || name.ends_with("attn.masked_bias")
}

/// The same names with every numeric path segment collapsed to `*`, each line
/// carrying a count when it stands for more than one tensor.
///
/// For naming what a loader did not read. Twenty-eight layers means twenty-eight
/// copies of one omission, and a message that lists them all buries the single
/// fact worth reading — DeepSeek-V2-Lite would put sixty-four experts on top of
/// that. Shared by both engines because the complaint is the same on either.
pub fn collapsed(names: &[String]) -> Vec<String> {
    let mut order: Vec<String> = Vec::new();
    let mut counts: HashMap<String, usize> = HashMap::new();
    for name in names {
        let key: String = name
            .split('.')
            .map(|part| match !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit()) {
                true => "*",
                false => part,
            })
            .collect::<Vec<_>>()
            .join(".");
        match counts.get_mut(&key) {
            Some(n) => *n += 1,
            None => {
                counts.insert(key.clone(), 1);
                order.push(key);
            }
        }
    }
    order
        .into_iter()
        .map(|k| match counts[&k] {
            1 => k,
            n => format!("{k}  ({n} tensors)"),
        })
        .collect()
}

/// What a checkpoint holds, and which of it a loader has asked for.
///
/// A weight nobody reads is a piece of the model that is not running, and
/// nothing else notices: a loader asks for what it knows about, and a file has
/// no opinion about the rest. That is how the GPU backend ran a Llama forward
/// pass over a Qwen3 model at full speed, saying nothing. [`Audit::unread`] is
/// the subtraction that ends it — what the file holds, minus what was asked
/// for, minus the buffers in [`derived`] that no engine here reads on purpose.
///
/// It is built from a list of names rather than from a [`Checkpoint`] because
/// there are two places that list can come from, and both need the same
/// arithmetic: the checkpoint itself, when one is open, and the copy of its
/// tensor list stamped into a quantised cache file, when it is not. Without the
/// second the check has a blind spot the size of the cache — see
/// [`crate::qcache::VERSION`].
pub struct Audit {
    have: HashSet<String>,
    seen: RefCell<HashSet<String>>,
}

impl Audit {
    pub fn new(names: impl IntoIterator<Item = String>) -> Self {
        Audit { have: names.into_iter().collect(), seen: RefCell::new(HashSet::new()) }
    }

    /// Every name, sorted — for stamping one of these lists into a file, and
    /// for reading it back out with `jq`.
    pub fn names(&self) -> Vec<&str> {
        let mut names: Vec<&str> = self.have.iter().map(String::as_str).collect();
        names.sort_unstable();
        names
    }

    /// The spelling this list files `name` under, if it has it at all.
    ///
    /// Which spelling won is the whole point: a loader asks for
    /// `layers.0.mlp.down_proj.weight` and the file answers to
    /// `model.layers.0.mlp.down_proj.weight`, and only the latter can be
    /// subtracted from [`Audit::names`].
    fn resolve(&self, name: &str) -> Option<&str> {
        spellings(name).into_iter().find_map(|c| self.have.get(c.as_str()).map(String::as_str))
    }

    /// Note that something asked about `name`.
    ///
    /// A name this list does not hold records nothing, which is right: there is
    /// no such tensor here to leave unread.
    ///
    /// An fp8 weight takes its scales with it. `X.weight_scale_inv` is never
    /// asked for by name — [`Checkpoint::read`] fetches it while reading
    /// `X.weight`, because the two are one number each — so without this the
    /// audit would report every scale in the file as a weight nobody ran,
    /// which is how the first fp8 model to load here was refused.
    ///
    /// Deliberately not on the [`derived`] list. A scale is not a buffer the
    /// engine could rebuild for itself: it is read, and a scale left over
    /// with no weight to belong to is exactly the gap this is for.
    pub fn saw(&self, name: &str) {
        if let Some(key) = self.resolve(name) {
            let scale = format!("{key}_scale_inv");
            let key = key.to_string();
            let mut seen = self.seen.borrow_mut();
            if let Some(scale) = self.have.get(scale.as_str()) {
                seen.insert(scale.clone());
            }
            seen.insert(key);
        }
    }

    /// The same for a whole subtree at once, whatever prefix the file itself
    /// puts in front of it.
    ///
    /// For naming a part of a model this build knowingly does not run. See
    /// [`crate::qcache::Source::skip_under`].
    pub fn saw_under(&self, prefix: &str) {
        let want = spellings(prefix);
        let under: Vec<String> = self
            .have
            .iter()
            .filter(|n| want.iter().any(|w| n.starts_with(w.as_str())))
            .cloned()
            .collect();
        self.seen.borrow_mut().extend(under);
    }

    /// Everything nothing asked about, derived buffers aside.
    ///
    /// Call it once the architecture has finished loading. Anything here is a
    /// weight that is not running.
    pub fn unread(&self) -> Vec<String> {
        let seen = self.seen.borrow();
        let mut left: Vec<String> = self
            .have
            .iter()
            .filter(|n| !seen.contains(*n) && !derived(n))
            .cloned()
            .collect();
        left.sort();
        left
    }
}

/// The spellings a checkpoint might file `name` under.
///
/// GPT-2 saves `wte.weight` or `transformer.wte.weight` depending on which
/// Python class wrote it, and the Llama family puts `model.` in front of
/// everything but `lm_head.weight`.
fn spellings(name: &str) -> [String; 3] {
    [name.to_string(), format!("transformer.{name}"), format!("model.{name}")]
}

/// One or more safetensors files, presented as a single namespace.
pub struct Checkpoint {
    maps: Vec<memmap2::Mmap>,
    /// tensor name -> where it lives: its shard, dtype, shape and bytes there
    index: HashMap<String, Entry>,
    /// The files, for a [`Table`] that has to map them again to outlive this.
    paths: Vec<PathBuf>,
}

/// Where one tensor is, read from its shard's header when the checkpoint is
/// opened.
struct Entry {
    shard: usize,
    dtype: Dtype,
    shape: Vec<usize>,
    bytes: std::ops::Range<usize>,
}

impl Checkpoint {
    pub fn open(paths: &[PathBuf]) -> Res<Self> {
        let mut maps = Vec::with_capacity(paths.len());
        for path in paths {
            let file = std::fs::File::open(path)?;
            // SAFETY: we only ever read, and these are read-only cache entries.
            // A concurrent writer truncating the file would be undefined
            // behaviour, which is the standard caveat on every mmap.
            maps.push(unsafe { memmap2::Mmap::map(&file)? });
        }

        // Parse each header once and remember where every tensor lives.
        // Each read used to parse its shard's header again: a LittleBit
        // Qwen3-8B is 4,935 tensors in one file, a 536 kB header, and the
        // loader reads nearly every one, so a load parsed some 24 million
        // header entries, and that was 5 of its 6 s.
        let mut index = HashMap::new();
        for (i, map) in maps.iter().enumerate() {
            let st = SafeTensors::deserialize(map)?;
            for (name, view) in st.iter() {
                let start = view.data().as_ptr() as usize - map.as_ptr() as usize;
                let entry = Entry { shard: i, dtype: view.dtype(), shape: view.shape().to_vec(), bytes: start..start + view.data().len() };
                index.insert(name.to_string(), entry);
            }
        }
        Ok(Checkpoint { maps, index, paths: paths.to_vec() })
    }

    pub fn paths(&self) -> &[PathBuf] {
        &self.paths
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.index.keys().map(|s| s.as_str())
    }

    /// The name this checkpoint actually files `name` under, if it has it.
    ///
    /// Checkpoints disagree about prefixes — GPT-2 saves `wte.weight` or
    /// `transformer.wte.weight` depending on which Python class wrote it — so a
    /// few spellings are tried before giving up.
    pub fn resolve(&self, name: &str) -> Option<&str> {
        spellings(name)
            .into_iter()
            .find_map(|c| self.index.get_key_value(c.as_str()).map(|(k, _)| k.as_str()))
    }

    /// The view of a tensor [`Checkpoint::resolve`] found.
    fn view(&self, key: &str) -> Res<TensorView<'_>> {
        let e = &self.index[key];
        Ok(TensorView::new(e.dtype, e.shape.clone(), &self.maps[e.shard][e.bytes.clone()])?)
    }

    /// Look a tensor up, converting to `f32`, or `None` if it is not there.
    pub fn try_get(&self, name: &str) -> Option<Tensor> {
        self.read(name).ok().flatten()
    }

    pub fn get(&self, name: &str) -> Res<Tensor> {
        match self.read(name)? {
            Some(t) => Ok(t),
            None => Err(format!("tensor `{name}` not found in checkpoint").into()),
        }
    }

    /// `Ok(None)` when the checkpoint does not have it, and an error when it
    /// does and this cannot read it.
    ///
    /// Two different problems, reported as the same one until a real
    /// Qwen3-Next turned up: its depthwise convolutions are stored
    /// `[channels, 1, kernel]`, this read rank three and gave up, and the
    /// error said the tensor was *missing* from a file it was sitting in.
    fn read(&self, name: &str) -> Res<Option<Tensor>> {
        let Some(key) = self.resolve(name) else { return Ok(None) };
        let view = self.view(key)?;

        let (rows, cols) = match view.shape() {
            // A scalar: Mistral's fp8 checkpoints scale each weight by one
            // number, which `rescale` then reads as a single block.
            [] => (1, 1),
            [n] => (1, *n),
            [r, c] => (*r, *c),
            // A `Conv1d`'s filters, `[out, in, kernel]`, read as the matrix a
            // convolution written as a matmul multiplies by: one row per
            // output channel, `in × kernel` wide. Whisper's encoder starts
            // with two. A depthwise convolution (`groups = channels`) is the
            // case with `in = 1`: one filter per channel and no mixing, which
            // is Qwen3-Next's.
            [r, i, k] => (*r, i * k),
            other => {
                return Err(format!("tensor `{name}` has shape {other:?}, which this cannot read")
                    .into())
            }
        };
        let data = decode(view.data(), view.dtype()).ok_or_else(|| {
            format!("tensor `{name}` is stored as {:?}, which this cannot read", view.dtype())
        })?;
        let data = match view.dtype() {
            Dtype::F8_E4M3 => self.rescale(key, rows, cols, data)?,
            _ => data,
        };
        Ok(Some(Tensor::new(rows, cols, data)))
    }

    /// Put an fp8 tensor back on the scale it was quantised from.
    ///
    /// An fp8 checkpoint stores `X.weight` beside `X.weight_scale_inv`: one
    /// f32 for each block of the weight matrix, and the weight is the product
    /// of the two. The name says *inv*, and the multiplication is still a
    /// multiplication — that is DeepSeek's spelling, which Qwen and everyone
    /// publishing fp8 has followed, and it is the kind of thing that returns
    /// plausible text rather than an error when read the wrong way round.
    ///
    /// Nothing here reads the block size from the config, because it is
    /// already implied: a `[2048, 512]` weight under a `[16, 4]` scale is
    /// blocked 128 by 128, and deriving it cannot disagree with the file the
    /// way a separately-parsed constant could.
    fn rescale(&self, key: &str, rows: usize, cols: usize, mut data: Vec<f32>) -> Res<Vec<f32>> {
        let name = format!("{key}_scale_inv");
        let scale = self.read(&name)?.ok_or_else(|| {
            format!("`{key}` is fp8, and there is no `{name}` beside it to scale it by")
        })?;
        if scale.rows == 0 || scale.cols == 0 || scale.rows > rows || scale.cols > cols {
            return Err(format!(
                "`{key}` is {rows}x{cols} and its scales are {}x{}, which is not a blocking of it",
                scale.rows, scale.cols
            )
            .into());
        }
        let (high, wide) = (rows.div_ceil(scale.rows), cols.div_ceil(scale.cols));
        for r in 0..rows {
            let row = &mut data[r * cols..(r + 1) * cols];
            let base = (r / high) * scale.cols;
            // By block along the row, so the inner loop is a constant times a
            // contiguous run and the compiler can use the wide multiply.
            for (b, run) in row.chunks_mut(wide).enumerate() {
                let s = scale.data[base + b];
                for v in run.iter_mut() {
                    *v *= s;
                }
            }
        }
        Ok(data)
    }

    /// An integer tensor's raw 32-bit words, and its shape; `Ok(None)` if the
    /// checkpoint does not have it.
    ///
    /// For tensors that are not numbers to be widened but bits to be kept:
    /// LittleBit's packed signs, stored as `int32` because that is the widest
    /// integer PyTorch will save without a sign. A 64-bit tensor comes back as
    /// two words per value, low half first, which is what a little-endian file
    /// holds. See [`crate::littlebit::read`].
    pub fn read_words(&self, name: &str) -> Res<Option<(Vec<usize>, Vec<u32>)>> {
        let Some(key) = self.resolve(name) else { return Ok(None) };
        let view = self.view(key)?;
        if !matches!(view.dtype(), Dtype::I32 | Dtype::U32 | Dtype::I64 | Dtype::U64) {
            return Err(format!("`{name}` is {:?}, not a tensor of integer words", view.dtype()).into());
        }
        let words =
            view.data().chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        Ok(Some((view.shape().to_vec(), words)))
    }

    /// Band `part` of `parts` equal bands of rows of matrix `index` in a
    /// stack of them, `[n, rows, cols]`, decoding nothing else.
    ///
    /// Qwen3.8-Flash-Next packs a layer's 512 experts into one
    /// `experts.gate_up_proj` of `[512, 1280, 2560]` — 3.4 GB in bf16 — where
    /// every other mixture here stores `experts.N.gate_proj`. Widening the
    /// whole stack to take one expert's gate out of it would be 6.7 GB of f32
    /// a thousand times a layer; this is the one expert's bytes.
    pub fn stacked(&self, name: &str, index: usize, part: usize, parts: usize) -> Res<Option<Tensor>> {
        let Some(key) = self.resolve(name) else { return Ok(None) };
        let view = self.view(key)?;
        let [n, rows, cols] = view.shape() else {
            return Err(format!("`{name}` has shape {:?}, not a stack of matrices", view.shape()).into());
        };
        if index >= *n || part >= parts || rows % parts != 0 {
            return Err(format!("`{name}` is {n}x{rows}x{cols}; asked for band {part} of {parts} of {index}").into());
        }
        let (count, start) = (rows / parts, part * (rows / parts));
        let width = view.dtype().bitsize() / 8;
        let from = ((index * rows + start) * cols) * width;
        let bytes = &view.data()[from..from + count * cols * width];
        let data = match view.dtype() {
            // A block scale per tile of the whole stack, which a slice would
            // have to cut to match. Nothing published packs fp8 experts yet.
            Dtype::F8_E4M3 => return Err(format!("`{name}` is a stack of fp8 matrices, which this cannot slice").into()),
            d => decode(bytes, d).ok_or_else(|| format!("`{name}` is stored as {d:?}, which this cannot read"))?,
        };
        Ok(Some(Tensor::new(count, *cols, data)))
    }

    /// For 1-D tensors, where the shape is noise.
    pub fn get_flat(&self, name: &str) -> Res<Vec<f32>> {
        Ok(self.get(name)?.data)
    }

    pub fn try_get_flat(&self, name: &str) -> Option<Vec<f32>> {
        self.try_get(name).map(|t| t.data)
    }
}

/// An embedding table read a row at a time where it lies, and never loaded.
///
/// Qwen3.8-Flash-Next's n-gram table is 51 billion numbers, 102 GB in bf16:
/// a third of the checkpoint, and a token reads sixteen rows of 160 out of
/// it. Quantising it into a cache would write 32 GB at q4 to save reading
/// 5 kB a token, so it stays in the checkpoint's own files, mapped, and the
/// rows a token asks for are the only ones that leave the SSD.
///
/// The checkpoint splits it in `shard_0 … shard_127` along the rows; one
/// stored whole is the same table with one part.
pub struct Table {
    ckpt: Checkpoint,
    /// `(file, byte offset, rows)` per part, in row order.
    parts: Vec<(usize, usize, usize)>,
    pub rows: usize,
    pub cols: usize,
    dtype: Dtype,
    /// What every number is multiplied by: an fp8 table's one `weight_scale`,
    /// and 1 for any other.
    scale: f32,
}

impl Table {
    /// `stem.weight`, or `stem.shard_0.weight` and on for as long as the
    /// numbers go — numerically, as transformers concatenates them.
    pub fn open(paths: &[PathBuf], stem: &str) -> Res<Self> {
        let ckpt = Checkpoint::open(paths)?;
        let whole = format!("{stem}.weight");
        let names: Vec<String> = match ckpt.resolve(&whole) {
            Some(_) => vec![whole],
            None => (0..).map(|k| format!("{stem}.shard_{k}.weight")).take_while(|n| ckpt.resolve(n).is_some()).collect(),
        };
        if names.is_empty() {
            return Err(format!("no `{stem}` in the checkpoint, whole or in shards").into());
        }
        let (mut parts, mut rows, mut shape) = (Vec::new(), 0, None);
        for name in &names {
            let key = ckpt.resolve(name).unwrap_or(name);
            let file = ckpt.index[key].shard;
            let map = &ckpt.maps[file];
            let view = ckpt.view(key)?;
            let [r, c] = view.shape() else { return Err(format!("`{name}` is not a matrix").into()) };
            if !matches!(view.dtype(), Dtype::F32 | Dtype::BF16 | Dtype::F16 | Dtype::F8_E4M3) {
                return Err(format!("`{name}` is {:?}; a table here is f32, bf16, f16 or fp8", view.dtype()).into());
            }
            if shape.is_some_and(|s| s != (*c, view.dtype())) {
                return Err(format!("`{name}` differs in width or type from the parts before it").into());
            }
            shape = Some((*c, view.dtype()));
            parts.push((file, view.data().as_ptr() as usize - map.as_ptr() as usize, *r));
            rows += r;
        }
        let (cols, dtype) = shape.expect("at least one part");
        // One scale for the whole table and the right way up, where an fp8
        // matrix has one per block and named `_inv`. Qwen4-35B-A3B-FP8's rows
        // times it are the bf16 checkpoint's, to fp8's rounding.
        let scale = match dtype {
            Dtype::F8_E4M3 => match ckpt.try_get(&format!("{stem}.weight_scale")).as_ref().map(|t| t.data.as_slice()) {
                Some(&[scale]) => scale,
                _ => return Err(format!("`{stem}` is fp8 with no single `weight_scale`").into()),
            },
            _ => 1.0,
        };
        Ok(Table { ckpt, parts, rows, cols, dtype, scale })
    }

    /// Row `r`, widened to f32 into `out`.
    pub fn row_into(&self, mut r: usize, out: &mut [f32]) {
        assert!(r < self.rows, "row {r} of a {}-row table", self.rows);
        let mut part = 0;
        while r >= self.parts[part].2 {
            r -= self.parts[part].2;
            part += 1;
        }
        let (file, at, _) = self.parts[part];
        let width = self.dtype.bitsize() / 8;
        let from = at + r * self.cols * width;
        let bytes = &self.ckpt.maps[file][from..from + self.cols * width];
        for (o, v) in out.iter_mut().zip(decode(bytes, self.dtype).expect("checked at open")) {
            *o = v * self.scale;
        }
    }
}

fn decode(bytes: &[u8], dtype: Dtype) -> Option<Vec<f32>> {
    Some(match dtype {
        Dtype::F32 => bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        // Half precision: widen on load. bf16 is just f32 with the bottom 16
        // bits chopped off, which is why it is so cheap to convert and so
        // popular for training -- it keeps f32's exponent range, and range is
        // what gradients need.
        Dtype::BF16 => bytes
            .chunks_exact(2)
            .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
            .collect(),
        Dtype::F16 => bytes
            .chunks_exact(2)
            .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect(),
        // Raw, and not yet worth anything: an fp8 checkpoint stores a
        // separate scale for each block of weights, and these values are
        // meaningless until multiplied by it. `Checkpoint::read` does that
        // as soon as this returns, and is the only caller.
        Dtype::F8_E4M3 => bytes.iter().map(|&b| f8_e4m3_to_f32(b)).collect(),
        _ => return None,
    })
}

/// Every value an `e4m3` byte can take, by the byte.
///
/// There are two hundred and fifty-six of them, so the arithmetic is done
/// once at startup and never again — 80B weights would otherwise pay for the
/// same sixteen exponents over and over.
fn f8_e4m3_table() -> &'static [f32; 256] {
    static TABLE: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = [0.0f32; 256];
        for (b, v) in t.iter_mut().enumerate() {
            let b = b as u8;
            let sign = if b & 0x80 != 0 { -1.0 } else { 1.0 };
            let exp = ((b >> 3) & 0x0f) as i32;
            let man = (b & 0x07) as f32;
            *v = match exp {
                // Subnormal: no implicit leading one, and the exponent is
                // pinned at the smallest normal one.
                0 => sign * man / 8.0 * (2.0f32).powi(-6),
                // `e4m3fn`, the variant every checkpoint uses, spends no
                // encodings on infinity. All ones is the only NaN.
                0x0f if man == 7.0 => f32::NAN,
                _ => sign * (1.0 + man / 8.0) * (2.0f32).powi(exp - 7),
            };
        }
        t
    })
}

/// Whether the packing a `quantization_config` describes is one this engine
/// can read.
///
/// Kept beside [`decode`], which is what makes the answer true. Callers ask
/// it from two directions — a search result deciding whether to offer a
/// download, and a loader deciding whether to start one — and both were
/// answering "no" to everything before fp8 arrived.
///
/// `e4m3` only. `e5m2` trades mantissa for range and is published far less,
/// and guessing at it would be worse than saying no.
pub fn reads_packing(quant: &serde_json::Value) -> bool {
    let method = quant.get("quant_method").and_then(|m| m.as_str()).unwrap_or("");
    // Absent means e4m3: it is the default every fp8 publication uses, and
    // the ones that state it state that.
    let fmt = quant.get("fmt").and_then(|m| m.as_str()).unwrap_or("e4m3");
    method == "fp8" && fmt == "e4m3"
}

/// One `e4m3` byte: sign, four exponent bits biased by seven, three of
/// mantissa. Largest finite value 448, smallest subnormal 2^-9.
fn f8_e4m3_to_f32(b: u8) -> f32 {
    f8_e4m3_table()[b as usize]
}

/// IEEE 754 half -> single precision.
fn f16_to_f32(h: u16) -> f32 {
    let sign = (h >> 15) as u32;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x3ff) as u32;
    let bits = match exp {
        0 if mant == 0 => sign << 31,
        0 => {
            // Subnormal: there is no implicit leading 1, and the value is
            // `mant * 2^-24`. f32 has the range to store it as a normal
            // number, so renormalise: find the top set bit, make it the
            // implicit 1, and shift the rest into the fraction field.
            let top = 31 - mant.leading_zeros();
            let exp = 127 - 24 + top;
            let frac = (mant << (23 - top)) & 0x7f_ffff;
            (sign << 31) | (exp << 23) | frac
        }
        31 => (sign << 31) | (0xff << 23) | (mant << 13),
        _ => (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13),
    };
    f32::from_bits(bits)
}

/// Read a JSON file into a `serde_json::Value`.
pub fn read_json(path: &Path) -> Res<serde_json::Value> {
    let text = std::fs::read_to_string(path)?;
    match serde_json::from_str(&text) {
        Ok(v) => Ok(v),
        // Python's `json.dump` writes `Infinity` and `NaN` unless told not
        // to, and Nemotron-H's configs say `"time_step_limit": [0.0,
        // Infinity]`. JSON has no such numbers, so they are read as `null`:
        // absent, which every reader here already answers with its default.
        Err(err) => serde_json::from_str(&python_numbers_as_null(&text)).map_err(|_| err.into()),
    }
}

/// `Infinity`, `-Infinity` and `NaN` outside strings, as `null`.
fn python_numbers_as_null(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let (mut in_string, mut escaped) = (false, false);
    let mut rest = text;
    while let Some(c) = rest.chars().next() {
        if in_string {
            in_string = escaped || c != '"';
            escaped = !escaped && c == '\\';
        } else if c == '"' {
            in_string = true;
        } else if let Some(word) = ["-Infinity", "Infinity", "NaN"].into_iter().find(|w| rest.starts_with(w)) {
            out.push_str("null");
            rest = &rest[word.len()..];
            continue;
        }
        out.push(c);
        rest = &rest[c.len_utf8()..];
    }
    out
}

#[cfg(test)]
#[test]
fn pythons_infinity_is_read_as_absent() {
    let text = r#"{"time_step_limit": [0.0, Infinity], "a": -Infinity, "b": NaN, "s": "NaN \"Infinity\""}"#;
    let v: serde_json::Value = serde_json::from_str(&python_numbers_as_null(text)).unwrap();
    assert_eq!(v["time_step_limit"], serde_json::json!([0.0, null]));
    assert!(v["a"].is_null() && v["b"].is_null());
    assert_eq!(v["s"], "NaN \"Infinity\"");
}

#[cfg(test)]
mod fp8_tests {
    use super::*;

    /// Worked out from the format rather than from this implementation, so
    /// the test can disagree with the code: sign, four exponent bits biased
    /// by seven, three of mantissa, no implicit one when the exponent is
    /// zero.
    #[test]
    fn e4m3_decodes_to_the_values_the_format_defines() {
        assert_eq!(f8_e4m3_to_f32(0x00), 0.0);
        assert_eq!(f8_e4m3_to_f32(0x80), 0.0); // negative zero
        assert_eq!(f8_e4m3_to_f32(0x38), 1.0); // exp 7, mantissa 0
        assert_eq!(f8_e4m3_to_f32(0x3c), 1.5); // exp 7, mantissa 4 -> 1 + 4/8
        assert_eq!(f8_e4m3_to_f32(0xb8), -1.0);
        assert_eq!(f8_e4m3_to_f32(0x40), 2.0);

        // The ends. 448 is the largest finite value `e4m3fn` can hold, which
        // is the number every description of the format quotes.
        assert_eq!(f8_e4m3_to_f32(0x7e), 448.0);
        assert!(f8_e4m3_to_f32(0x7f).is_nan());
        assert!(f8_e4m3_to_f32(0xff).is_nan());

        // Smallest normal is 2^-6, and below it the mantissa carries the
        // value alone: 2^-9 is the smallest number the format has at all.
        assert_eq!(f8_e4m3_to_f32(0x08), 0.015625);
        assert_eq!(f8_e4m3_to_f32(0x01), 0.001953125);
    }

    /// Write a one-tensor-per-entry safetensors file by hand: eight bytes of
    /// header length, that much JSON, then the blob the offsets point into.
    fn write_safetensors(path: &std::path::Path, entries: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
        let mut header = String::from("{");
        let mut blob: Vec<u8> = Vec::new();
        for (i, (name, dtype, shape, bytes)) in entries.iter().enumerate() {
            let start = blob.len();
            blob.extend_from_slice(bytes);
            let shape = shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",");
            if i > 0 {
                header.push(',');
            }
            header.push_str(&format!(
                "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{shape}],\"data_offsets\":[{start},{}]}}",
                blob.len()
            ));
        }
        header.push('}');
        let mut out = (header.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(&blob);
        std::fs::write(path, out).unwrap();
    }

    /// The block indexing, which is the part worth doubting.
    ///
    /// A 4x8 weight under a 2x4 scale is blocked two rows by two columns, so
    /// every value in a block is multiplied by the same number and the four
    /// blocks across a row use four different ones. Getting the row stride
    /// wrong, or transposing the two, still produces a finite matrix of
    /// plausible size — which is why this checks a value per block rather
    /// than a norm over the whole thing.
    #[test]
    fn an_fp8_tensor_comes_back_multiplied_by_its_block_scales() {
        let dir = std::env::temp_dir().join(format!("kvad-fp8-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("model.safetensors");

        // Every weight is 1.0, so whatever comes back *is* the scale that was
        // applied to it, named by position.
        let weights = vec![0x38u8; 4 * 8];
        let scales: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let scale_bytes = scales.iter().flat_map(|s| s.to_le_bytes()).collect::<Vec<u8>>();
        write_safetensors(
            &path,
            &[
                ("w.weight", "F8_E4M3", vec![4, 8], weights),
                ("w.weight_scale_inv", "F32", vec![2, 4], scale_bytes),
            ],
        );

        let ck = Checkpoint::open(&[path]).unwrap();
        let t = ck.get("w.weight").unwrap();
        assert_eq!((t.rows, t.cols), (4, 8));
        for r in 0..4 {
            for c in 0..8 {
                let want = scales[(r / 2) * 4 + c / 2];
                assert_eq!(t.data[r * 8 + c], want, "at ({r}, {c})");
            }
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// An fp8 tensor with no scales beside it is not a tensor. Reading it as
    /// raw e4m3 would hand back numbers that are wrong by whatever the scale
    /// would have been, and nothing downstream could tell.
    #[test]
    fn an_fp8_tensor_without_its_scales_is_an_error() {
        let dir = std::env::temp_dir().join(format!("kvad-fp8-bare-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("model.safetensors");
        write_safetensors(&path, &[("w.weight", "F8_E4M3", vec![4, 8], vec![0x38u8; 32])]);

        let ck = Checkpoint::open(&[path]).unwrap();
        let err = ck.get("w.weight").unwrap_err().to_string();
        assert!(err.contains("weight_scale_inv"), "{err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Qwen4's fp8 table, in shards under one scale, and refused without it.
    #[test]
    fn an_fp8_table_is_multiplied_by_its_one_scale() {
        let dir = std::env::temp_dir().join(format!("kvad-fp8-table-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("model.safetensors");
        // 0x38 is 1.0 and 0x40 is 2.0.
        let shard = |k: usize, byte: u8| (format!("t.shard_{k}.weight"), vec![byte; 4]);
        let (a, b) = (shard(0, 0x38), shard(1, 0x40));
        let parts = [(a.0.as_str(), "F8_E4M3", vec![2, 2], a.1), (b.0.as_str(), "F8_E4M3", vec![2, 2], b.1)];
        write_safetensors(&path, &parts);
        assert!(Table::open(&[path.clone()], "t").err().unwrap().to_string().contains("weight_scale"));

        let [a, b] = parts;
        write_safetensors(&path, &[a, b, ("t.weight_scale", "F32", vec![1], 0.25f32.to_le_bytes().to_vec())]);
        let table = Table::open(&[path], "t").unwrap();
        let mut row = [0.0; 2];
        table.row_into(1, &mut row);
        assert_eq!(row, [0.25; 2]);
        table.row_into(2, &mut row);
        assert_eq!(row, [0.5; 2]);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The audit counts a scale as read when its weight is, and not before.
    ///
    /// This is the bug that refused the first fp8 model to reach the loader:
    /// 196 `weight_scale_inv` tensors reported as weights nobody ran, on a
    /// model that was running all of them.
    #[test]
    fn an_fp8_weight_takes_its_scales_with_it() {
        let names = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let audit = Audit::new(names(&[
            "model.layers.0.mlp.up_proj.weight",
            "model.layers.0.mlp.up_proj.weight_scale_inv",
            "model.layers.0.mlp.down_proj.weight",
            "model.layers.0.mlp.down_proj.weight_scale_inv",
        ]));

        audit.saw("model.layers.0.mlp.up_proj.weight");
        // One weight read, and its scale went with it. The other pair is
        // untouched, so both of its names are still outstanding.
        let left = audit.unread();
        assert_eq!(
            left,
            names(&[
                "model.layers.0.mlp.down_proj.weight",
                "model.layers.0.mlp.down_proj.weight_scale_inv",
            ]),
            "{left:?}"
        );

        audit.saw("model.layers.0.mlp.down_proj.weight");
        assert!(audit.unread().is_empty(), "{:?}", audit.unread());
    }

    /// A scale with no weight to belong to is still a gap, which is why this
    /// is not on the `derived` list.
    #[test]
    fn an_orphaned_scale_is_still_reported() {
        let audit = Audit::new(vec!["model.layers.0.mlp.up_proj.weight_scale_inv".to_string()]);
        audit.saw("model.layers.0.mlp.up_proj.weight");
        assert_eq!(audit.unread().len(), 1);
    }

    /// The reader's list and the blocker's list are the same list.
    #[test]
    fn only_the_packings_that_decode_are_accepted() {
        let q = |json: &str| serde_json::from_str::<serde_json::Value>(json).unwrap();

        assert!(reads_packing(&q(r#"{"quant_method":"fp8","fmt":"e4m3"}"#)));
        // Qwen's small publications omit `fmt`; e4m3 is what they mean.
        assert!(reads_packing(&q(r#"{"quant_method":"fp8"}"#)));

        // Range in place of mantissa, published rarely, and not implemented.
        assert!(!reads_packing(&q(r#"{"quant_method":"fp8","fmt":"e5m2"}"#)));
        assert!(!reads_packing(&q(r#"{"quant_method":"awq"}"#)));
        assert!(!reads_packing(&q(r#"{"quant_method":"compressed-tensors"}"#)));
        assert!(!reads_packing(&q("{}")));
    }
}

#[cfg(test)]
mod tests {
    use super::{configured_dir, f16_to_f32, home, Path, PathBuf};
    use std::process;

    #[test]
    fn a_configured_directory_is_read_the_way_the_file_meant_it() {
        let file = Path::new("/etc/kvad/kvad.toml");
        assert_eq!(configured_dir("/srv/kvad", file), PathBuf::from("/srv/kvad"));
        assert_eq!(configured_dir("store", file), PathBuf::from("/etc/kvad/store"));
        assert_eq!(configured_dir("~/kvad-data", file), home().join("kvad-data"));
        assert_eq!(configured_dir("~", file), home());
    }

    #[test]
    fn half_precision_conversion() {
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xbc00), -1.0);
        assert_eq!(f16_to_f32(0x4000), 2.0);
        assert!((f16_to_f32(0x3555) - 0.333_251).abs() < 1e-5);
        assert!(f16_to_f32(0x7c00).is_infinite());
        // Smallest positive subnormal: 2^-24.
        assert!((f16_to_f32(0x0001) - 5.960_464_5e-8).abs() < 1e-12);
    }

    /// A depthwise convolution's filters, as a real checkpoint stores them.
    ///
    /// PyTorch writes a `Conv1d` with `groups = channels` as
    /// `[channels, 1, kernel]`. Every fixture in this repository writes the
    /// two-dimensional spelling, because that is what the engine asks for, so
    /// nothing else here would notice this going back.
    #[test]
    fn a_depthwise_convolution_reads_as_the_matrix_it_is() {
        let path = std::env::temp_dir().join(format!("kvad-rank3-{}.safetensors", process::id()));
        write(&path, &[("conv.weight", &[3, 1, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0][..])]);
        let ckpt = super::Checkpoint::open(std::slice::from_ref(&path)).unwrap();

        let t = ckpt.get("conv.weight").unwrap();
        assert_eq!((t.rows, t.cols), (3, 2), "the middle axis carries nothing");
        assert_eq!(t.data, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        std::fs::remove_file(&path).unwrap();
    }

    /// Absent and unreadable are different problems.
    ///
    /// They were the same message until a real Qwen3-Next arrived: rank three
    /// fell through to `None` and the error said the tensor was missing from a
    /// file it was sitting in, which sends a reader looking in the wrong
    /// place.
    #[test]
    fn a_tensor_that_is_there_and_unreadable_does_not_say_it_is_missing() {
        let path = std::env::temp_dir().join(format!("kvad-rank4-{}.safetensors", process::id()));
        write(&path, &[("odd.weight", &[2, 1, 1, 2], &[1.0, 2.0, 3.0, 4.0][..])]);
        let ckpt = super::Checkpoint::open(std::slice::from_ref(&path)).unwrap();

        let err = ckpt.get("odd.weight").unwrap_err().to_string();
        assert!(err.contains("shape"), "{err}");
        assert!(!err.contains("not found"), "{err}");
        assert!(ckpt.try_get("odd.weight").is_none(), "and still not usable");

        let missing = ckpt.get("absent.weight").unwrap_err().to_string();
        assert!(missing.contains("not found"), "{missing}");
        std::fs::remove_file(&path).unwrap();
    }

    /// The smallest safetensors writer that will do: a header of shapes and
    /// offsets, then f32 back to back.
    fn write(path: &std::path::Path, tensors: &[(&str, &[usize], &[f32])]) {
        let mut header = String::from("{");
        let mut blob: Vec<u8> = Vec::new();
        for (i, (name, shape, data)) in tensors.iter().enumerate() {
            let start = blob.len();
            for v in *data {
                blob.extend_from_slice(&v.to_le_bytes());
            }
            let dims: Vec<String> = shape.iter().map(usize::to_string).collect();
            if i > 0 {
                header.push(',');
            }
            header.push_str(&format!(
                "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[{start},{}]}}",
                dims.join(","),
                blob.len()
            ));
        }
        header.push('}');
        let mut out = (header.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(&blob);
        std::fs::write(path, out).unwrap();
    }
}
