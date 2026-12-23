//! Command-line front end.
//!
//!     kvad search QUERY      find models on the Hub, flagging which we can run
//!     kvad pull REPO         download a model into the local cache
//!     kvad crawl URL         read a documentation site into a text file
//!     kvad train --data F    train a model of your own, from a text file
//!     kvad ls                list downloaded and trained models
//!     kvad use REPO          set the default model
//!     kvad rm REPO           delete a model
//!     kvad cache [REPO]      list (or delete) pre-quantised weight files
//!     kvad info [--model R]  read the config without downloading weights
//!     kvad run  [--model R] [--prompt TEXT]
//!     kvad chat [--model R] [--system TEXT]
//!     kvad speak TEXT        a recording of a text, from a server
//!     kvad serve [...]       the HTTP server and web UI
//!     kvad service ...       that server as a service that starts at login
//!     kvad help [COMMAND]    every command, or what one takes
//!     kvad completions       Tab completion for zsh, bash and fish
//!
//! That is a sample. The whole list, with every word and flag each command
//! takes, is the table in [`cli::spec`]: `kvad help` prints it and a shell's
//! Tab completes from it, so neither is written down a second time here.
//!
//! Wherever a model is named, three things are accepted and tried in this
//! order: a directory that exists, a model trained here by that name, a Hub
//! repo id. See `kvad::weights`.
//!
//! # Here, or on the server
//!
//! Most of these commands can be answered two ways: in this process, which is
//! how the CLI has always worked, or by a running `kvad-serve`. When one is
//! running they go to it, so that `kvad chat` talks to the model the service
//! already holds instead of loading a second copy beside it. Which one, and
//! why, is `kvad::client`'s question, and the answer is the first line every
//! such command prints. The commands that only a server can answer — `load`,
//! `conversations`, `keys` and the rest — live in [`cli`].

use kvad::chat::Message;
use kvad::crawl;
use kvad::hub::{self, State};
use kvad::model::{KvCache, Spec};
use kvad::qcache;
use kvad::quant::Precision;
use kvad::runtime::Llm;
use kvad::train;
use kvad::sampler::Sampler;
use kvad::weights;
use std::io::{BufRead, Write};
use std::path::PathBuf;

mod cli;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

/// A small instruction-tuned model: 135M parameters, genuinely converses, and
/// downloads in seconds. See the README for why the default is not GPT-2.
const DEFAULT_MODEL: &str = "HuggingFaceTB/SmolLM2-135M-Instruct";

struct Args {
    command: String,
    /// Positional argument after the subcommand: a query for `search`, a repo
    /// id for `pull` / `use` / `rm`.
    target: Option<String>,
    /// The same words one at a time, for the commands that take several:
    /// `kvad keys rm 4`, `kvad service logs`.
    words: Vec<String>,
    /// Where to run: `--remote URL`, `--local`, or neither. See
    /// `kvad::client`.
    choice: kvad::client::Choice,
    /// Print what the server sent, as JSON, instead of a table.
    json: bool,
    /// Answer yes to the one question a command would ask.
    yes: bool,
    /// Keep going: `kvad service logs -f`.
    follow: bool,
    /// Asked for with `--help` after a command: that command's usage.
    help: bool,
    /// Whether `--quant` was given, which only matters on a server: there it
    /// picks a CPU backend, and not giving it leaves the server to choose.
    quant_given: bool,
    backend: Option<String>,
    host: Option<String>,
    port: Option<u16>,
    limit: Option<usize>,
    days: Option<u32>,
    role: Option<String>,
    title: Option<String>,
    dataset: Option<String>,
    conversation: Option<i64>,
    /// `kvad chat --save`: keep the conversation on the server.
    save: bool,
    /// `kvad run --raw`: continue the prompt, with no chat template.
    raw: bool,
    /// `kvad service install --force`: install over the objections.
    force: bool,
    /// `kvad auth login --key`: paste a key rather than sign in.
    key: bool,
    /// `kvad remote pair --admin`: the device acts as an administrator.
    admin: bool,
    /// `kvad tunnel --with-key`: add the device's key to every request.
    with_key: bool,
    /// `kvad users edit --password`: set a new one.
    password: bool,
    k: Option<usize>,
    /// `search --kind`: text, speech, image, video or voice.
    kind: Option<String>,
    window: Option<usize>,
    rounds: Option<usize>,
    /// `cluster` only: the frame sizes to sweep, megabytes to send one
    /// way, and whether `find` asks every interface.
    sizes: Option<String>,
    /// `cluster ping`: milliseconds to leave the link idle before each frame.
    gap: Option<f64>,
    /// `run` and `chat`: the machines to spread a model over, and which
    /// layers each holds.
    workers: Option<String>,
    split: Option<String>,
    /// The longest conversation a plan leaves room for, in tokens.
    context: Option<usize>,
    /// What layers are placed for: `reply`, `prompt` or `N:M`.
    place: Option<String>,
    stream_mb: Option<usize>,
    all: bool,
    tokens: Option<usize>,
    model: Option<String>,
    prompt: Option<String>,
    system: Option<String>,
    /// `--max-tokens`, if given. What it is otherwise depends on whether a
    /// reply or a continuation is being written; see `token_budget`.
    max_tokens: Option<usize>,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    seed: u64,
    /// Whether `--seed` was given: an image with no seed asked for gets a
    /// fresh one, where a completion gets 7.
    seed_given: bool,
    temperature_given: bool,
    /// `images make` only: how hard to follow the prompt, and what to avoid.
    guidance: Option<f32>,
    negative: Option<String>,
    /// `images make` and `videos make`: LoRAs to apply, `NAME` or
    /// `NAME:SCALE`, as often as `--lora` is given.
    loras: Vec<String>,
    /// `videos make` only: how long, at how many frames a second, and
    /// whether without sound.
    seconds: Option<f64>,
    frames: Option<usize>,
    fps: Option<u32>,
    silent: bool,
    /// `pull` only: LTX-2.5's dev model too, for guided videos.
    dev: bool,
    /// The picture a video starts from, or `images edit` edits.
    image: Option<String>,
    /// `images edit`: the mask's file, and how far the picture is noised.
    mask: Option<String>,
    strength: Option<f32>,
    /// `videos make` only: which of LTX-2.5's decoders, `diffusion` or
    /// `conv`.
    decoder: Option<String>,
    /// `videos make` only: which of LTX-2.5's unguided pipelines, `fast` or
    /// `dfr`.
    pipeline: Option<String>,
    /// `videos make` only: end DFR with its spatial epilogue.
    epilogue: bool,
    quant: Precision,
    /// `crawl` only.
    out: Option<String>,
    pages: Option<usize>,
    megabytes: Option<f64>,
    pause: Option<u64>,
    drop_rare: Option<usize>,
    same_host: bool,
    /// `train` only.
    data: Option<String>,
    from: Option<String>,
    name: Option<String>,
    size: Option<String>,
    steps: Option<usize>,
    batch: Option<usize>,
    lr: Option<f32>,
    eval_every: Option<usize>,
    threads: Option<usize>,
    sample: Option<usize>,
    /// `tune` only: `--sample` as it was written, a prompt to draw, as often
    /// as it is given. `train`'s is a number, kept above.
    samples: Vec<String>,
    rank: Option<usize>,
    caption: Option<String>,
    sample_size: Option<usize>,
    sample_steps: Option<usize>,
    warmup: Option<usize>,
    decay_to: Option<f32>,
    clip: Option<f32>,
    /// `transcribe`: what is spoken, how to write it down, and whether to
    /// translate it and time it, and each word.
    language: Option<String>,
    format: Option<String>,
    translate: bool,
    timestamps: bool,
    /// `transcribe --live -`: raw audio from stdin, written down as it comes.
    live: bool,
    word_times: bool,
    /// `transcribe --speakers`: who says what.
    speakers: bool,
    /// `speak` only: the voice in words, or a recording of it and its words.
    voice: Option<String>,
    like: Option<String>,
    transcript: Option<String>,
}

impl Default for Args {
    fn default() -> Self {
        Args {
            command: "run".into(),
            target: None,
            words: Vec::new(),
            choice: kvad::client::Choice::Unset,
            json: false,
            yes: false,
            follow: false,
            help: false,
            quant_given: false,
            backend: None,
            host: None,
            port: None,
            limit: None,
            days: None,
            role: None,
            title: None,
            dataset: None,
            conversation: None,
            save: false,
            raw: false,
            force: false,
            key: false,
            admin: false,
            with_key: false,
            password: false,
            k: None,
            kind: None,
            window: None,
            rounds: None,
            sizes: None,
            gap: None,
            workers: None,
            split: None,
            context: None,
            place: None,
            stream_mb: None,
            all: false,
            tokens: None,
            model: None,
            prompt: None,
            system: None,
            max_tokens: None,
            temperature: 0.7,
            top_k: 40,
            top_p: 0.95,
            seed: 7,
            seed_given: false,
            temperature_given: false,
            guidance: None,
            negative: None,
            loras: Vec::new(),
            seconds: None,
            frames: None,
            fps: None,
            silent: false,
            dev: false,
            image: None,
            mask: None,
            strength: None,
            decoder: None,
            pipeline: None,
            epilogue: false,
            quant: Precision::F32,
            out: None,
            pages: None,
            megabytes: None,
            pause: None,
            drop_rare: None,
            same_host: false,
            data: None,
            from: None,
            name: None,
            size: None,
            steps: None,
            batch: None,
            lr: None,
            eval_every: None,
            threads: None,
            sample: None,
            samples: Vec::new(),
            rank: None,
            caption: None,
            sample_size: None,
            sample_steps: None,
            warmup: None,
            decay_to: None,
            clip: None,
            language: None,
            format: None,
            translate: false,
            timestamps: false,
            live: false,
            word_times: false,
            speakers: false,
            voice: None,
            like: None,
            transcript: None,
        }
    }
}

/// Commands that take words after them, rather than only flags.
const POSITIONAL: &[&str] = &[
    "search", "pull", "use", "rm", "cache", "crawl", "diarize", "info", "train", "load", "unload", "cancel",
    "tokenize", "service", "conversations", "jobs", "datasets", "tune", "evals", "bench", "metrics",
    "auth", "users", "sessions", "keys", "api", "images", "videos", "cluster", "transcribe", "speak", "remote", "devices",
];

/// Flags that stand alone, and the short spellings some of them have.
fn switch(a: &mut Args, flag: &str) -> bool {
    match flag {
        "--greedy" => a.temperature = 0.0,
        "--same-host" => a.same_host = true,
        "--local" => a.choice = kvad::client::Choice::Local,
        "--json" => a.json = true,
        "--yes" | "-y" => a.yes = true,
        "--follow" | "-f" => a.follow = true,
        "--help" | "-h" => a.help = true,
        "--save" => a.save = true,
        "--raw" => a.raw = true,
        "--force" => a.force = true,
        "--key" => a.key = true,
        "--admin" => a.admin = true,
        "--with-key" => a.with_key = true,
        "--password" => a.password = true,
        "--silent" => a.silent = true,
        "--epilogue" => a.epilogue = true,
        "--dev" => a.dev = true,
        "--all" => a.all = true,
        "--translate" => a.translate = true,
        "--timestamps" => a.timestamps = true,
        "--live" => a.live = true,
        "--words" => a.word_times = true,
        "--speakers" => a.speakers = true,
        _ => return false,
    }
    true
}

fn parse_args() -> Args {
    parse_from(std::env::args().skip(1).collect())
}

fn parse_from(argv: Vec<String>) -> Args {
    let mut a = Args::default();
    let mut i = 0;

    if let Some(first) = argv.first() {
        if !first.starts_with("--") {
            a.command = first.clone();
            i = 1;
        }
    }
    // Before its flags are read: a typo in the command should be told so,
    // not told that the word after it is no flag.
    if cli::spec::command(&a.command).is_none() {
        cli::help::unknown_command(&a.command);
    }
    let positional = POSITIONAL.contains(&a.command.as_str());

    while i < argv.len() {
        let flag = argv[i].clone();
        // A word, for a command that takes them. Anywhere on the line, so
        // that `kvad keys rm --json 4` means what it looks like. A lone `-`
        // is a word too: stdin, as a file.
        if positional && (!flag.starts_with('-') || flag == "-") {
            a.words.push(flag);
            i += 1;
            continue;
        }
        if switch(&mut a, &flag) {
            i += 1;
            continue;
        }
        // A word, after a command that takes none.
        if !flag.starts_with('-') {
            let hint = match a.command.as_str() {
                "run" => "\nThe prompt goes after --prompt.",
                _ => "",
            };
            cli::help::bad_flag(&a.command, &format!("`kvad {}` takes options and no words, and `{flag}` is a word.{hint}", a.command), "");
        }
        if cli::spec::takes_value(&flag).is_none() {
            cli::help::bad_flag(&a.command, &format!("{flag} is not an option of `kvad {}`.", a.command), &flag);
        }
        let Some(value) = argv.get(i + 1).cloned() else {
            cli::help::bad_flag(&a.command, &format!("{flag} needs a value after it."), "");
        };
        let num = || -> f64 {
            value.parse().unwrap_or_else(|_| {
                eprintln!("{flag} expects a number, got `{value}`");
                std::process::exit(2);
            })
        };
        match flag.as_str() {
            "--model" => a.model = Some(value.clone()),
            "--prompt" => a.prompt = Some(value.clone()),
            "--system" => a.system = Some(value.clone()),
            "--max-tokens" => a.max_tokens = Some(num() as usize),
            "--temperature" => {
                a.temperature = num() as f32;
                a.temperature_given = true;
            }
            "--top-k" => a.top_k = num() as usize,
            "--top-p" => a.top_p = num() as f32,
            "--seed" => {
                a.seed = num() as u64;
                a.seed_given = true;
            }
            "--guidance" => a.guidance = Some(num() as f32),
            "--negative" => a.negative = Some(value.clone()),
            "--lora" => a.loras.push(value.clone()),
            "--seconds" => a.seconds = Some(num()),
            "--frames" => a.frames = Some(num() as usize),
            "--fps" => a.fps = Some(num() as u32),
            "--image" => a.image = Some(value.clone()),
            "--mask" => a.mask = Some(value.clone()),
            "--strength" => a.strength = Some(num() as f32),
            "--decoder" => a.decoder = Some(value.clone()),
            "--pipeline" => a.pipeline = Some(value.clone()),
            "--out" => a.out = Some(value.clone()),
            "--pages" => a.pages = Some(num() as usize),
            "--mb" => a.megabytes = Some(num()),
            "--pause" => a.pause = Some(num() as u64),
            "--drop-rare" => a.drop_rare = Some(num() as usize),
            "--data" => a.data = Some(value.clone()),
            "--from" => a.from = Some(value.clone()),
            "--name" => a.name = Some(value.clone()),
            "--size" => a.size = Some(value.clone()),
            "--steps" => a.steps = Some(num() as usize),
            "--batch" => a.batch = Some(num() as usize),
            "--lr" => a.lr = Some(num() as f32),
            "--eval-every" => a.eval_every = Some(num() as usize),
            "--warmup" => a.warmup = Some(num() as usize),
            "--decay-to" => a.decay_to = Some(num() as f32),
            "--clip" => a.clip = Some(num() as f32),
            "--threads" => a.threads = Some((num() as usize).max(1)),
            // A number of characters for `train`, a prompt for `tune`: each
            // reads its own, and `train` refuses a prompt.
            "--sample" => {
                a.sample = value.parse().ok();
                a.samples.push(value.clone());
            }
            "--rank" => a.rank = Some(num() as usize),
            "--caption" => a.caption = Some(value.clone()),
            "--sample-size" => a.sample_size = Some(num() as usize),
            "--sample-steps" => a.sample_steps = Some(num() as usize),
            "--quant" => {
                a.quant = Precision::parse(&value).unwrap_or_else(|| {
                    eprintln!("--quant expects f32, q8 or q4, got `{value}`");
                    std::process::exit(2);
                });
                a.quant_given = true;
            }
            "--remote" => a.choice = kvad::client::Choice::Remote(value.clone()),
            "--backend" => a.backend = Some(value.clone()),
            "--host" => a.host = Some(value.clone()),
            "--port" => {
                a.port = Some(value.parse().unwrap_or_else(|_| {
                    eprintln!("--port expects a port number, 1 to 65535, got `{value}`");
                    std::process::exit(2);
                }))
            }
            "--limit" | "--lines" | "-n" => a.limit = Some(num() as usize),
            "--days" => a.days = Some(num() as u32),
            "--role" => a.role = Some(value.clone()),
            "--title" => a.title = Some(value.clone()),
            "--dataset" => a.dataset = Some(value.clone()),
            "--conversation" => a.conversation = Some(num() as i64),
            "--k" => a.k = Some(num() as usize),
            "--kind" => a.kind = Some(value.clone()),
            "--window" => a.window = Some(num() as usize),
            "--rounds" => a.rounds = Some(num() as usize),
            "--sizes" => a.sizes = Some(value.clone()),
            "--gap" => a.gap = Some(num()),
            "--workers" => a.workers = Some(value.clone()),
            "--split" => a.split = Some(value.clone()),
            "--context" => a.context = Some(num() as usize),
            "--place" => a.place = Some(value.clone()),
            "--stream-mb" => a.stream_mb = Some(num() as usize),
            "--tokens" => a.tokens = Some(num() as usize),
            "--language" => a.language = Some(value.clone()),
            "--voice" => a.voice = Some(value.clone()),
            "--like" => a.like = Some(value.clone()),
            "--transcript" => a.transcript = Some(value.clone()),
            "--format" => a.format = Some(value.clone()),
            // In the table and not in this match: the test in `cli::spec`
            // that holds the two together has been broken.
            _ => cli::help::bad_flag(&a.command, &format!("{flag} is not an option of `kvad {}`.", a.command), &flag),
        }
        i += 2;
    }
    if !a.words.is_empty() {
        a.target = Some(a.words.join(" "));
    }
    // A model spread over workers is put together in this process: a server
    // has its own models, and no way to be told of somebody else's workers.
    if a.workers.is_some() || a.split.is_some() {
        match a.choice {
            kvad::client::Choice::Remote(_) => {
                eprintln!("--workers builds the model in this process, and --remote asks a server for one: not both.");
                std::process::exit(2);
            }
            _ => a.choice = kvad::client::Choice::Local,
        }
    }
    // A live transcription is this process's: the server's is a WebSocket,
    // which this binary does not speak.
    if a.live {
        match a.choice {
            kvad::client::Choice::Remote(_) => {
                eprintln!("--live transcribes in this process, and --remote asks a server: not both.");
                std::process::exit(2);
            }
            _ => a.choice = kvad::client::Choice::Local,
        }
    }
    if let (true, None, Some(given)) = (a.command == "train", a.sample, a.samples.first()) {
        eprintln!("--sample expects a number, got `{given}`");
        std::process::exit(2);
    }
    a
}

/// Which model to use: the flag, else whatever `kvad use` selected, else the
/// built-in default.
fn resolve_model(args: &Args) -> String {
    args.model
        .clone()
        .or_else(State::active)
        .unwrap_or_else(|| DEFAULT_MODEL.to_string())
}

fn load(args: &Args) -> Res<Llm> {
    let repo = resolve_model(args);
    eprintln!("model: {repo}");
    // Timestamped progress, because the interesting question about a load is
    // not how long it took but which part of it took that long.
    let t0 = std::time::Instant::now();
    let mut said = |msg: &str| eprintln!("  [{:>6.3}s] {msg}", t0.elapsed().as_secs_f32());
    let llm = match (&args.workers, &args.split) {
        (None, None) => Llm::load_with(&repo, args.quant, &mut said)?,
        #[cfg(feature = "cluster")]
        (Some(workers), split) => {
            use kvad::cluster::{key::Key, session};
            let workers: Vec<String> = workers.split(',').map(|w| w.trim().to_string()).filter(|w| !w.is_empty()).collect();
            let split = split.as_deref().map(session::parse_split).transpose()?;
            let key = Key::ours()?;
            let name = weights::model_id(&repo);
            let params = kvad::hub::find_local(&name).and_then(|model| model.params);
            let mix = args.place.as_deref().map(kvad::cluster::plan::Mix::parse).transpose()?.unwrap_or(kvad::cluster::plan::Mix::REPLY);
            Llm::load_custom(&repo, &mut said, &weights::Watcher::none(), &mut |files, spec, progress| {
                let want = session::Across {
                    repo: &name,
                    files,
                    spec,
                    precision: args.quant,
                    workers: &workers,
                    split: split.as_deref(),
                    key: &key,
                    params,
                    context: args.context.unwrap_or(spec.n_ctx.min(cli::cluster::CONTEXT)),
                    mix,
                    watch: &weights::Watcher::none(),
                    memory: None,
                    runs: None,
                };
                session::across(&want, progress)
            })?
        }
        #[cfg(feature = "cluster")]
        (None, Some(_)) => return Err("--split says which layers each machine holds, and needs --workers to say which machines.".into()),
        #[cfg(not(feature = "cluster"))]
        _ => return Err("this build was made without the `cluster` feature.".into()),
    };
    eprintln!("  {}", llm.spec.summary());
    eprintln!(
        "  {:.1}M parameters · weights {:.0} MB ({}) · loaded in {:.1}s",
        llm.param_count as f64 / 1e6,
        llm.weight_bytes as f64 / 1e6,
        llm.backend(),
        t0.elapsed().as_secs_f32(),
    );
    eprintln!(
        "  KV cache at full context {:.0} MB · {}",
        KvCache::max_bytes(&llm.spec) as f64 / 1e6,
        if llm.is_instruct() { "instruction-tuned" } else { "base model (completion only)" }
    );
    Ok(llm)
}

/// Hand over to `kvad-serve`, passing everything through.
///
/// # Why this is an exec and not a function call
///
/// `kvad-serve` depends on this crate — it is built around this engine — so
/// this crate cannot depend on it back. Cargo would refuse the cycle, and it
/// would be right to: the server knows about the engine and the engine must
/// not know about the server.
///
/// So there are two binaries, and this subcommand is the bridge. It looks
/// beside itself first, which is where `cargo build` and any sane
/// installation put them both, and then on `PATH`.
///
/// On Unix it *replaces* this process rather than spawning a child. That
/// matters more than it looks: Ctrl-C reaches the server directly, its exit
/// status is this command's exit status, and there is no parent sitting in
/// the process table forwarding signals it might get wrong.
fn serve(args: Vec<std::ffi::OsString>) -> ! {
    const BIN: &str = "kvad-serve";

    let beside = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(|dir| dir.join(BIN)))
        .filter(|path| path.is_file());

    let mut command = std::process::Command::new(match &beside {
        Some(path) => path.as_os_str(),
        // Not beside us: let the OS look on PATH, and if that fails the error
        // below says what to do about it.
        None => std::ffi::OsStr::new(BIN),
    });
    command.args(args);

    #[cfg(unix)]
    let failure = {
        use std::os::unix::process::CommandExt;
        // Only returns if the exec failed.
        command.exec()
    };
    #[cfg(not(unix))]
    let failure = match command.status() {
        Ok(status) => std::process::exit(status.code().unwrap_or(1)),
        Err(e) => e,
    };

    // Printed and exited rather than returned: the whole point of it is
    // that somebody reads it, and it is written with its own layout.
    eprintln!(
        "could not start `{BIN}`: {failure}\n\n\
         It is a separate binary, because the server depends on this engine and so\n\
         cannot be linked into it. Build it once:\n\n    \
         cargo build --release -p kvad-serve\n\n\
         and it will be found beside this one."
    );
    std::process::exit(1);
}

fn main() {
    // Printed with `Display`, not the `Debug` that returning the error from
    // `main` would use: that shows a message as one quoted line with `\n`
    // in it, and the messages here are written to be read.
    if let Err(e) = real_main() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn real_main() -> Res<()> {
    // Handled before anything else is parsed, because everything after
    // `serve` belongs to the server and this program must not have opinions
    // about it.
    let mut raw = std::env::args_os().skip(1);
    if raw.next().is_some_and(|first| first == "serve") {
        serve(raw.collect());
    }

    // Before parsing too, and for the same reason the installer wants it:
    // "what is on this machine already" has to be answerable by a binary
    // that may be older than whatever is asking.
    let completing = std::env::args().nth(1).is_some_and(|a| a.starts_with("__complete"));
    if !completing && std::env::args().skip(1).any(|a| a == "--version" || a == "-V") {
        println!("kvad {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }

    // Help, and the two commands that are about the command line itself.
    // Bare `kvad` is the overview: it used to be `kvad run`, which answered
    // "what is this" by downloading a model.
    let argv: Vec<String> = std::env::args().skip(1).collect();
    match argv.first().map(String::as_str) {
        None | Some("-h" | "--help") => cli::help::show(None),
        Some("help") => cli::help::show(argv.get(1).map(String::as_str)),
        Some("__complete") => {
            cli::complete::run(&argv[1..]);
            return Ok(());
        }
        Some("__complete-for") => {
            if let Some((program, words)) = argv[1..].split_first() {
                cli::complete::run_for(program, words);
            }
            return Ok(());
        }
        Some("completions") => match argv.iter().skip(1).any(|a| a == "--help" || a == "-h") {
            true => cli::help::show(Some("completions")),
            false => return cli::complete::completions(&argv[1..]),
        },
        _ => {}
    }

    let args = parse_args();
    if args.help {
        cli::help::show(Some(&args.command));
    }

    // Local-only commands first. `arch` is a fact about this binary, and
    // `crawl` writes a file here: the server's version of it makes a dataset
    // instead, and is `kvad datasets crawl`.
    match args.command.as_str() {
        "arch" => return arch(),
        "crawl" => return crawl_site(args),
        "diarize" => return diarize(args),
        "service" => return cli::service::run(&args),
        "remote" => return cli::remote::run(&args),
        "tunnel" => return cli::tunnel::run(&args),
        #[cfg(feature = "cluster")]
        "cluster" => return cli::cluster::run(&args),
        #[cfg(feature = "cluster")]
        "worker" => return cli::cluster::worker(&args),
        #[cfg(not(feature = "cluster"))]
        "worker" => return Err("this build was made without the `cluster` feature.".into()),
        #[cfg(not(feature = "cluster"))]
        "cluster" => return Err("this build was made without the `cluster` feature.".into()),
        _ => {}
    }

    if !cli::known(&args.command) {
        cli::help::unknown_command(&args.command);
    }

    // Everything else can be answered by a server, and some of it only by
    // one. Where it goes is decided once and said first.
    let target = cli::target(&args)?;
    let remote = match target {
        kvad::client::Target::Remote(remote) => remote,
        kvad::client::Target::Local { .. } => {
            return match args.command.as_str() {
                "info" => info(&args),
                "search" => search(args),
                "train" => train_model(args),
                "pull" => pull(args),
                "ls" => list_local(),
                "use" => use_model(args),
                "rm" => remove(args),
                "cache" => cache(args),
                "run" => run(args),
                "chat" => chat(args),
                "transcribe" => transcribe(args),
                other if cli::remote_only(other) => cli::no_server(other),
                other => cli::help::unknown_command(other),
            };
        }
    };
    cli::remote(&remote, &args)
}

/// `kvad info` — a model's config, read without downloading its weights.
fn info(args: &Args) -> Res<()> {
    let model = args.target.clone().or_else(|| args.model.clone()).unwrap_or_else(|| resolve_model(args));
    let files = weights::fetch(&model)?;
    let spec = Spec::from_json(&files.config)?;
    println!("{}", spec.summary());
    println!("  weight files: {}", files.weights.len());
    println!(
        "  KV cache at full context: {:.0} MB",
        KvCache::max_bytes(&spec) as f64 / 1e6
    );
    println!(
        "  chat template: {}",
        match &files.tokenizer_config {
            Some(p) => match kvad::chat::ChatTemplate::from_tokenizer_config(p)? {
                Some(_) => "yes (instruction-tuned)",
                None => "no (base model)",
            },
            None => "no (base model)",
        }
    );
    Ok(())
}

/// `kvad arch` — what *this* binary can run, which is a build-time question:
/// every architecture is a Cargo feature.
fn arch() -> Res<()> {
    // The middle column is as wide as it has to be: `llama` answers to
    // five `model_type`s now, and a fixed width that one row overflows
    // pushes that row's description out of line with every other.
    let types: Vec<String> =
        kvad::model::arch::registry().iter().map(|a| a.model_types().join(", ")).collect();
    let w = types.iter().map(String::len).chain([17]).max().unwrap_or(17);
    println!("{:<14} {:<w$} WHAT IT IS", "ARCHITECTURE", "CONFIG model_type");
    for (a, t) in kvad::model::arch::registry().iter().zip(&types) {
        println!("{:<14} {t:<w$} {}", a.id(), a.about());
    }
    println!(
        "\n{} of them, chosen at build time; see `arch-*` in crates/llm/Cargo.toml.",
        kvad::model::arch::registry().len()
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// Model management
// ---------------------------------------------------------------------------

/// `kvad transcribe` — a recording to text, with a Whisper, here: with
/// `--local`, or with no server running. A server's is `cli::models::transcribe`.
///
/// As plain text to the terminal, each stretch is printed as its window is
/// done, which for an hour of audio is the difference between watching it
/// work and wondering whether it does. Every other format is one document,
/// and is written once at the end.
fn transcribe(args: Args) -> Res<()> {
    use kvad::speech::{self, Format, Request, Task, Transcriber};
    let Some(file) = args.target.clone() else {
        eprintln!("usage: kvad transcribe FILE --model MODEL [--language CODE] [--format text|json|verbose_json|srt|vtt]");
        std::process::exit(2);
    };
    let Some(model) = args.model.clone() else {
        return Err("which Whisper? --model NbAiLab/nb-whisper-small, say, or openai/whisper-small".into());
    };
    let format = speech_format(&args, Format::Text)?;
    let speakers = args.speakers || format == Format::DiarizedJson;
    let timestamps = args.timestamps || speakers || matches!(format, Format::Srt | Format::Vtt | Format::VerboseJson);
    let task = if args.translate { Task::Translate } else { Task::Transcribe };
    let req = Request {
        language: args.language.clone(),
        task,
        // Always, for the paragraphs (`speech::paragraphs`): without them a
        // segment is a whole window. `timestamps` is whether to print them.
        timestamps: true,
        prompt: args.prompt.clone(),
        // OpenAI's meaning, as the server reads it: 0 is where the fallback
        // starts, not a temperature to keep to. The same command line is the
        // same transcript whichever process answers it.
        temperature: args.temperature_given.then_some(args.temperature).filter(|&t| t > 0.0),
        seed: args.seed_given.then_some(args.seed),
        // Speakers are given a word at a time.
        words: args.word_times || speakers,
        ..Request::default()
    };

    if format == Format::DiarizedJson && task == Task::Translate {
        return Err("diarized_json is a transcription's: --translate with --speakers writes any other format".into());
    }
    if args.live && speakers {
        return Err("--speakers needs the whole recording, and --live has not heard it yet".into());
    }
    if args.live && file != "-" {
        return Err("--live reads raw 16 kHz mono f32 from stdin: `kvad transcribe --live - --model …`".into());
    }
    let audio = match args.live {
        true => Vec::new(),
        false => {
            let path: Vec<PathBuf> = std::env::var_os("PATH").map(|p| std::env::split_paths(&p).collect()).unwrap_or_default();
            let ffmpeg = kvad::video::ffmpeg_on(&path);
            let audio = speech::audio::load(std::path::Path::new(&file), ffmpeg.as_deref())?;
            eprintln!("{file}: {:.1} s", audio.len() as f32 / speech::mel::SAMPLE_RATE as f32);
            audio
        }
    };
    let seconds = audio.len() as f32 / speech::mel::SAMPLE_RATE as f32;

    // This process has the CPU only: the GPU's Whisper is in kvad-gpu,
    // which a server links and this binary does not.
    let precision = match args.backend.as_deref() {
        None => args.quant,
        Some(b) => match b.strip_prefix("cpu-").and_then(kvad::quant::Precision::parse) {
            Some(p) => p,
            None if b.starts_with("gpu-") => {
                return Err(format!("--backend {b} runs on a server's GPU, and this process has none: start the service (`kvad service start`) and leave out --local").into())
            }
            None => return Err(format!("--backend expects cpu-f32, cpu-q8, cpu-q4 or a server's gpu-…, got `{b}`").into()),
        },
    };
    let started = std::time::Instant::now();
    let t = Transcriber::load(&model, precision, &mut |m| eprintln!("{m}"), &weights::Watcher::none())?;
    eprintln!("{} (loaded in {:.1} s)", t.summary(), started.elapsed().as_secs_f32());
    if args.live {
        return transcribe_live(&t, &req);
    }

    // Speakers are found once the whole recording has been heard.
    let streaming = format == Format::Text && args.out.is_none() && !speakers;
    let started = std::time::Instant::now();
    let mut done = t.transcribe(&audio, &req, &mut |p| {
        if streaming {
            let mut out = std::io::stdout().lock();
            for s in &p.segments {
                let _ = match timestamps {
                    true => writeln!(out, "[{} → {}] {}", speech::transcribe::clock(s.start, "."), speech::transcribe::clock(s.end, "."), s.text.trim()),
                    false => writeln!(out, "{}", s.text.trim()),
                };
            }
            let _ = out.flush();
        } else {
            eprint!("\r{:.0} of {:.0} s", p.done, p.total);
        }
        true
    })?;
    if !streaming {
        eprintln!();
    }
    let took = started.elapsed().as_secs_f32();
    eprintln!("{} in {took:.1} s: {:.1}× real time, language {}", file, seconds / took.max(1e-3), done.language);
    if speakers {
        let model = speech::nemotron::Nemotron::fetch(speech::nemotron::REPO, kvad::quant::Precision::F32, &weights::Watcher::none())?;
        let started = std::time::Instant::now();
        done = speech::speakers::diarize(&done, &audio, &model, args.word_times, &mut |d, t| eprint!("\rspeakers: {d:.0} of {t:.0} s"));
        let named = done.segments.iter().filter_map(|s| s.speaker.as_deref()).collect::<std::collections::BTreeSet<_>>().len();
        eprintln!("\rspeakers: {named} in {:.1} s", started.elapsed().as_secs_f32());
    }

    if !streaming {
        let text = done.render(format, task);
        match &args.out {
            Some(out) => {
                std::fs::write(out, &text)?;
                eprintln!("wrote {out}");
            }
            None => print!("{text}"),
        }
    }
    Ok(())
}

/// `kvad diarize FILE`: who spoke when, as RTTM, by Nemotron-3-Diarization
/// in this process.
fn diarize(args: Args) -> Res<()> {
    use kvad::speech::{self, nemotron};
    let Some(file) = args.target.clone() else {
        eprintln!("usage: kvad diarize FILE [--model MODEL] [--out FILE.rttm]");
        std::process::exit(2);
    };
    let path: Vec<PathBuf> = std::env::var_os("PATH").map(|p| std::env::split_paths(&p).collect()).unwrap_or_default();
    let audio = speech::audio::load(std::path::Path::new(&file), kvad::video::ffmpeg_on(&path).as_deref())?;
    let seconds = audio.len() as f32 / speech::mel::SAMPLE_RATE as f32;
    eprintln!("{file}: {seconds:.1} s");

    let repo = args.model.as_deref().unwrap_or(nemotron::REPO);
    let started = std::time::Instant::now();
    let model = nemotron::Nemotron::fetch(repo, args.quant, &weights::Watcher::none())?;
    eprintln!("{} (loaded in {:.1} s)", model.summary(), started.elapsed().as_secs_f32());

    let started = std::time::Instant::now();
    let probs = model.diarize(&audio, &mut |done, total| eprint!("\r{done:.0} of {total:.0} s"));
    let took = started.elapsed().as_secs_f32();
    let turns = nemotron::turns(&probs, model.config.speakers, 0.5);
    let speakers = turns.iter().map(|t| &t.speaker).collect::<std::collections::BTreeSet<_>>().len();
    eprintln!("\r{file} in {took:.1} s: {:.1}× real time, {speakers} speakers, {} turns", seconds / took.max(1e-3), turns.len());

    let name = std::path::Path::new(&file).file_stem().and_then(|s| s.to_str()).unwrap_or("audio").replace(' ', "_");
    let rttm = speech::score::to_rttm(&name, &turns);
    match &args.out {
        Some(out) => {
            std::fs::write(out, &rttm)?;
            eprintln!("wrote {out}");
        }
        None => print!("{rttm}"),
    }
    Ok(())
}

/// `kvad transcribe --live -`: raw 16 kHz mono f32, little-endian, from
/// stdin, as it comes, decoded about once a second by the same live session
/// the server's `/v1/realtime` runs. Settled text goes to stdout as it
/// settles; the partial is shown on stderr, replaced as it changes. The
/// end of the input settles the rest.
///
/// ```text
/// ffmpeg -loglevel error -i talk.mp3 -f f32le -ac 1 -ar 16000 - | kvad transcribe --live - --model NbAiLab/nb-whisper-tiny
/// ```
fn transcribe_live(t: &kvad::speech::Transcriber, req: &kvad::speech::Request) -> Res<()> {
    use std::io::Read;
    use std::sync::mpsc::RecvTimeoutError;
    let (tx, rx) = std::sync::mpsc::channel::<Vec<f32>>();
    std::thread::spawn(move || {
        let mut stdin = std::io::stdin().lock();
        let (mut buf, mut carry) = (vec![0u8; 3200], Vec::new());
        loop {
            match stdin.read(&mut buf) {
                Ok(0) | Err(_) => return,
                Ok(n) => {
                    carry.extend_from_slice(&buf[..n]);
                    let whole = carry.len() / 4 * 4;
                    let samples = carry[..whole].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                    carry.drain(..whole);
                    if tx.send(samples).is_err() {
                        return;
                    }
                }
            }
        }
    });
    let mut live = kvad::speech::Live::new(t, req)?;
    let (mut out, mut err) = (std::io::stdout(), std::io::stderr());
    let terminal = std::io::IsTerminal::is_terminal(&err);
    let mut due = std::time::Instant::now() + std::time::Duration::from_secs(1);
    let (mut ended, mut begun) = (false, false);
    while !ended {
        match rx.recv_timeout(due.saturating_duration_since(std::time::Instant::now())) {
            Ok(samples) => {
                live.push(&samples);
                continue;
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => ended = true,
        }
        // An update that runs past the next one's time skips it.
        due = std::time::Instant::now().max(due) + std::time::Duration::from_secs(1);
        while let Ok(samples) = rx.try_recv() {
            live.push(&samples);
        }
        let u = if ended { live.finish(t)? } else { live.update(t)? };
        if terminal {
            let _ = write!(err, "\r\x1b[K");
        }
        // Whisper writes a space before every word, the first too.
        let settled = if !begun { u.settled.trim_start() } else { &u.settled };
        begun |= !settled.is_empty();
        let _ = write!(out, "{settled}");
        let _ = out.flush();
        if terminal && !u.partial.is_empty() {
            // Dimmed, after the settled text, on the line stdout shares.
            let _ = write!(err, "\x1b[2m{}\x1b[0m", u.partial);
        }
    }
    let _ = writeln!(out);
    eprintln!("{:.1} s of audio, language {}", live.received(), live.language().unwrap_or("?"));
    Ok(())
}

/// What `kvad transcribe` writes: `--format`, or `plain` without one.
/// `--words` is written in `verbose_json` only, the one format with room for
/// them, and is that format when no other is named.
pub(crate) fn speech_format(args: &Args, plain: kvad::speech::Format) -> Res<kvad::speech::Format> {
    use kvad::speech::Format;
    match args.format.as_deref() {
        None if args.word_times => Ok(Format::VerboseJson),
        None => Ok(plain),
        Some(f) => {
            let format = Format::parse(f).ok_or_else(|| format!("--format expects text, json, verbose_json, srt, vtt or diarized_json, got `{f}`"))?;
            if args.word_times && format != Format::VerboseJson {
                return Err(format!("--words are written in verbose_json, not {f}: leave out --format, or name that one").into());
            }
            Ok(format)
        }
    }
}

/// `kvad crawl` — the other way to get something to train on.
///
/// Writes two files: the text, and the manifest beside it. It does not make a
/// dataset, because datasets are rows in the server's database and this
/// binary has no business opening it; what it makes is a file, which is what
/// `kvad train --data` wanted all along.
fn crawl_site(args: Args) -> Res<()> {
    let Some(url) = args.target.clone() else {
        eprintln!("usage: kvad crawl URL [--out FILE]");
        eprintln!("       kvad crawl https://doc.rust-lang.org/book/");
        std::process::exit(2);
    };

    let out = PathBuf::from(args.out.clone().unwrap_or_else(|| {
        match crawl::suggested_name(&url).as_str() {
            "" => "corpus.txt".to_string(),
            name => format!("{name}.txt"),
        }
    }));
    // The manifest is named after the file and not after the site, so that
    // two crawls into one directory cannot quietly share one record.
    let manifest = PathBuf::from(format!("{}.crawl.json", out.display()));

    let defaults = crawl::Request::new(&url);
    let request = crawl::Request {
        name: out.file_stem().map_or(String::new(), |s| s.to_string_lossy().into_owned()),
        same_host: args.same_host,
        max_pages: args.pages.unwrap_or(defaults.max_pages),
        max_bytes: args
            .megabytes
            .map_or(defaults.max_bytes, |mb| (mb * 1024.0 * 1024.0).max(1024.0) as usize),
        delay_ms: args.pause.unwrap_or(defaults.delay_ms),
        drop_rare: args.drop_rare.unwrap_or(defaults.drop_rare),
        ..defaults
    }
    .sane();

    // Before a single request: an address that cannot be fetched is worth
    // saying now rather than after the first connection times out.
    crawl::check(&request)?;
    if out.exists() {
        println!("overwriting {}", out.display());
    }

    let mut last = 0;
    let mut say = |note: crawl::Note| match note {
        crawl::Note::Say(message) => println!("{message}"),
        crawl::Note::Page { title, done, total, .. } => {
            // The total is a guess that grows as links turn up, so it is
            // printed every time rather than remembered from the first page.
            let width = total.to_string().len();
            println!("  {done:>width$}/{total}  {title}");
            last = done;
        }
    };

    let crawled = crawl::run(&request, &mut say, &std::sync::atomic::AtomicBool::new(false))?;
    let manifest_json = serde_json::to_vec_pretty(&crawled.manifest)?;
    std::fs::write(&out, &crawled.text)
        .map_err(|e| format!("could not write {}: {e}", out.display()))?;
    std::fs::write(&manifest, manifest_json)
        .map_err(|e| format!("could not write {}: {e}", manifest.display()))?;

    let m = &crawled.manifest;
    println!();
    println!("wrote {} ({})", out.display(), hub::human_bytes(crawled.text.len() as u64));
    println!("  {} pages, {} characters, {} distinct", m.pages.len(), m.characters, m.distinct);
    if !m.skipped.is_empty() {
        println!("  {} skipped, and why is in the manifest", m.skipped.len());
    }
    if let Some(stopped) = &m.stopped {
        println!("  stopped at {stopped}");
    }
    let mapped: usize = m.mapped.iter().map(|c| c.count).sum();
    if mapped > 0 || !m.dropped.is_empty() {
        println!(
            "  {mapped} characters mapped onto ASCII, {} dropped as too rare",
            m.dropped.len()
        );
    }
    println!("  {}", manifest.display());
    println!();
    // The whole point of the file. `--name` is left blank on purpose: naming
    // a model is a decision, and a suggested one would be taken.
    println!("  kvad train --data {} --name NAME", out.display());
    Ok(())
}

/// `kvad train` — the one command that makes a model instead of fetching one.
fn train_model(args: Args) -> Res<()> {
    let Some(data) = args.data.as_deref() else {
        eprintln!("usage: kvad train --data FILE --name NAME");
        eprintln!("       kvad train --data FILE --from NAME     (train an existing model further)");
        std::process::exit(2);
    };

    let size = match args.size.as_deref() {
        None => &train::SIZES[train::DEFAULT_SIZE],
        Some(name) => train::size(name).unwrap_or_else(|| {
            let names: Vec<_> = train::SIZES.iter().map(|s| s.name).collect();
            eprintln!("--size expects one of {}, got `{name}`", names.join(", "));
            std::process::exit(2);
        }),
    };

    let d = nervus::text::Training::default();
    let training = nervus::text::Training {
        steps: args.steps.unwrap_or(d.steps),
        batch: args.batch.unwrap_or(d.batch),
        lr: args.lr.unwrap_or(d.lr),
        eval_every: args.eval_every.unwrap_or(d.eval_every),
        threads: args.threads.unwrap_or(d.threads),
        // `--warmup` unset means a tenth of the run; see `Training::schedule`.
        warmup: args.warmup.or(d.warmup),
        decay_to: args.decay_to.unwrap_or(d.decay_to),
        // Zero is not a clip anyone would want, so it means "none".
        clip: args.clip.map_or(d.clip, |c| Some(c).filter(|&c| c > 0.0)),
        ..d
    };

    let opts = train::Options {
        data: data.into(),
        from: args.from.clone(),
        name: args.name.clone(),
        size,
        training,
        seed: args.seed,
        sample: args.sample.unwrap_or(160),
        temperature: args.temperature,
        // A command line already has a way to stop a run: Ctrl-C.
        cancel: None,
    };

    // Say where it is going before it starts, because it is about to take a
    // while and overwriting a model is not undoable.
    match (&opts.name, &opts.from) {
        (Some(name), _) if !weights::is_model_name(name) => {
            eprintln!("`{name}` is not a model name: it has to be one word, with no `/` in it");
            std::process::exit(2);
        }
        (Some(name), _) => {
            let dir = train::would_write(name);
            match train::holds_a_model(&dir) {
                true => println!("training `{name}`, replacing the model already in {}", dir.display()),
                false => println!("training `{name}` into {}", dir.display()),
            }
        }
        (None, Some(from)) => {
            println!("training `{from}` further, in place — pass --name to keep the old one as well");
        }
        (None, None) => {
            eprintln!("a new model needs a name:  kvad train --data {data} --name NAME");
            std::process::exit(2);
        }
    }
    // Only for a new model. With `--from` the shape comes from the
    // checkpoint, so say plainly that `--size` is being ignored rather than
    // let someone believe they resized a model by asking.
    match (opts.from.is_some(), args.size.is_some()) {
        (false, _) => println!("size {}: {}", size.name, size.shape()),
        (true, true) => eprintln!("ignoring --size: a model's shape is fixed when it is first trained"),
        (true, false) => {}
    }

    let summary = train::run(&opts, &mut |line| println!("{line}"))?;

    // Step 0 is "nothing was written": a continuation where no checkpoint
    // beat the model it started from. Reporting a kept step there would name
    // a step whose model is not on disk and never was.
    if !summary.improved() {
        let reached = match summary.reached.is_finite() {
            true => format!("the best checkpoint here reached {:.3}", summary.reached),
            false => "no checkpoint was measured".to_string(),
        };
        println!(
            "\nnothing beat the model this run started from: it scores {:.3}, and {reached}.",
            summary.best_val
        );
        let from = opts.from.as_deref().unwrap_or(&summary.handle);
        match &opts.name {
            Some(name) => println!("Nothing was written: `{name}` was not created and `{from}` is untouched."),
            None => println!("Nothing was written, and `{from}` is untouched."),
        }
        println!("\nrun it with:  kvad run --model {from} --prompt \"...\"");
        return Ok(());
    }

    println!(
        "\nkept step {} of {}: validation loss {:.3} (the last step measured {:.3})",
        summary.best_step, opts.training.steps, summary.best_val, summary.last_val
    );
    println!(
        "{} parameters, {} in {}",
        summary.params,
        hub::human_bytes(summary.dir.join("model.safetensors").metadata().map(|m| m.len()).unwrap_or(0)),
        summary.dir.display()
    );
    println!("\nrun it with:  kvad run --model {} --prompt \"...\"", summary.handle);
    Ok(())
}

fn search(args: Args) -> Res<()> {
    let Some(query) = args.target else {
        eprintln!("usage: kvad search QUERY");
        std::process::exit(2);
    };

    let wanted = match args.kind.as_deref().map(hub::Wanted::parse) {
        None => hub::Wanted::Text,
        Some(Some(w)) => w,
        Some(None) => {
            eprintln!("--kind expects text, speech, image or video");
            std::process::exit(2);
        }
    };
    let results = hub::search(&query, 20, wanted)?;
    if results.is_empty() {
        println!("no models matched `{query}`");
        return Ok(());
    }

    let local: Vec<String> = hub::local_models().into_iter().map(|m| m.id).collect();
    println!(
        "{:<40} {:>10} {:>9}  {:<11} {}",
        "MODEL", "DOWNLOADS", "SIZE", "ARCH", "STATUS"
    );
    for m in &results {
        // The size is the download; the fit is what it costs *here*, which is
        // a different number because the weights are quantised on load.
        let size = m
            .download_bytes
            .map(hub::human_bytes)
            .unwrap_or_else(|| "-".into());
        let status = match m.blocker() {
            Some(reason) => reason,
            None if local.contains(&m.id) => "downloaded".into(),
            None if m.pipeline.is_some() => format!("runs as {}", m.pipeline.as_deref().unwrap_or_default()),
            None if m.looks_instruct => format!("chat · {}", m.fit()),
            None => format!("completion · {}", m.fit()),
        };
        // Names come from the Hub; print them, never act on them.
        println!(
            "{:<40} {:>10} {:>9}  {:<11} {}",
            truncate(&m.id, 40),
            m.downloads,
            size,
            m.arch.map(|a| a.to_string()).unwrap_or_else(|| "-".into()),
            status
        );
    }

    let runnable = results.iter().filter(|m| m.runnable()).count();
    println!("\n{runnable} of {} runnable here.", results.len());
    Ok(())
}

fn pull(args: Args) -> Res<()> {
    let Some(repo) = args.target.as_deref().map(str::to_string).or_else(|| args.model.clone())
    else {
        eprintln!("usage: kvad pull REPO [--dev]");
        std::process::exit(2);
    };

    eprintln!("pulling {repo}");
    // What is not a language model first, by the same arms as the server's
    // pull (`jobs::pull`): fetched here, and drawn with by a server, which
    // is where the GPU backend is.
    let watch = weights::Watcher::none();
    let mut say = |msg: &str| eprintln!("  {msg}");
    // `--dev`: LTX-2.5's dev model and distilled LoRA, and nothing else.
    if args.dev {
        kvad::video::pull_dev(&repo, &mut say, &watch)?;
        println!("\nguided videos, 30 steps unless --steps says:  kvad videos make \"…\" --guidance 3   (with kvad-serve running)");
        return Ok(());
    }
    // A GGUF, `repo:QUANT`: one file of its repo, and what its base holds
    // beside its denoiser. No backend here to ask whether it runs the base.
    if kvad::gguf::split(&repo).is_some() {
        kvad::pipeline::pull_gguf(&repo, &|_, _| Ok(()), &mut say, &watch)?;
        return pulled_for_a_server(&repo);
    }
    // A checkpoint in one file, or a LoRA, named by the file or a path.
    if kvad::checkpoint::split(&repo).is_some() || kvad::checkpoint::is_path(&repo) {
        kvad::pipeline::pull_single(&repo, &mut say, &watch)?;
        return pulled_for_a_server(&repo);
    }
    if repo.contains(':') {
        return Err(format!(
            "`{repo}`: what follows the colon is a GGUF's quantisation, such as Q4_K_S, or a checkpoint's file, such as model.safetensors"
        )
        .into());
    }
    // An image pipeline in diffusers' layout: a language model's pull finds
    // no config in one.
    if let Some(files) = kvad::pipeline::pull(&repo, &mut say, &watch)? {
        println!("  an image pipeline, {} files", files.len());
        return pulled_for_a_server(&repo);
    }
    if kvad::speech::nemotron::Nemotron::pull(&repo, &watch)? {
        if let Some(local) = hub::find_local(&repo) {
            println!("  {} on disk", hub::human_bytes(local.bytes));
        }
        println!("\nfind who speaks when with:  kvad diarize FILE, or kvad transcribe FILE --speakers");
        return Ok(());
    }

    if kvad::voice::pull(&repo, &watch)? {
        return pulled_for_a_server(&repo);
    }

    // Read the config first: no point downloading gigabytes for an
    // architecture we cannot run. A repo with no config, whose only model
    // is a checkpoint file, is asked of the Hub only then.
    let files = match weights::pull(&repo) {
        Ok(files) => files,
        Err(e) => match kvad::checkpoint::candidates(&repo) {
            Ok(Some(files)) if !files.is_empty() => {
                kvad::pipeline::pull_single(&repo, &mut say, &watch)?;
                return pulled_for_a_server(&repo);
            }
            _ => return Err(e),
        },
    };
    let spec = Spec::from_json(&files.config)?;
    println!("  {}", spec.summary());

    let instruct = match &files.tokenizer_config {
        Some(p) => kvad::chat::ChatTemplate::from_tokenizer_config(p)?.is_some(),
        None => false,
    };
    println!(
        "  {}",
        if instruct {
            "instruction-tuned — usable with `kvad chat`"
        } else {
            "base model — completion only, will not answer questions"
        }
    );

    if let Some(local) = hub::find_local(&repo) {
        println!("  {} on disk", hub::human_bytes(local.bytes));
    }
    println!("\nrun it with:  kvad run --model {repo}");
    Ok(())
}

/// What `kvad pull` says of a model this process cannot run and has
/// fetched: its size, and what a server makes with it.
fn pulled_for_a_server(name: &str) -> Res<()> {
    if let Some(local) = hub::find_local(name) {
        println!("  {} on disk", hub::human_bytes(local.bytes));
    }
    if kvad::voice::is_voice(name) {
        println!("\nread something aloud with:  kvad speak \"…\" --model {name}   (with kvad-serve running)");
        return Ok(());
    }
    let video = kvad::gguf::local(name).and_then(|g| g.base).is_some_and(|b| b.eq_ignore_ascii_case(kvad::video::LTX_REPO));
    match (kvad::lora::local(name).is_some() && kvad::checkpoint::local(name).is_none(), video) {
        (true, _) => println!("\napply it with:  kvad images make \"…\" --model MODEL --lora {name}   (with kvad-serve running)"),
        (false, true) => println!("\nmake a video with:  kvad videos make \"…\" --model {name}   (with kvad-serve running)"),
        (false, false) => println!("\nmake a picture with:  kvad images make \"…\" --model {name}   (with kvad-serve running)"),
    }
    Ok(())
}

/// `kvad ls` — everything runnable on this machine, in two sections.
///
/// Downloaded and trained models are listed apart because they are different
/// kinds of thing: one can be fetched again, and the other is the only copy
/// there is. Both are named the way `--model` wants them.
fn list_local() -> Res<()> {
    let downloaded = hub::local_models();
    let trained = hub::trained_models();
    if downloaded.is_empty() && trained.is_empty() {
        println!("nothing here yet. try:  kvad search smollm");
        println!("               or:  kvad train --data some.txt --name mine");
        return Ok(());
    }

    let active = State::active();
    let mut total = 0;
    let mut row = |m: &hub::LocalModel, note: &str| {
        total += m.bytes;
        let marker = if active.as_deref() == Some(m.id.as_str()) { " *" } else { "" };
        // A LoRA trained here is named by its path, and the end of a path
        // is the part that tells one from another.
        let name = match (&m.lora, m.id.chars().count()) {
            (Some(_), n) if n > 46 => format!("…{}", m.id.chars().skip(n - 45).collect::<String>()),
            _ => truncate(&m.id, 46),
        };
        println!(
            "{:<46} {:<11} {:>9}{}{}",
            name,
            m.arch.map(|a| a.to_string()).unwrap_or_else(|| "?".into()),
            hub::human_bytes(m.bytes),
            marker,
            note
        );
    };

    if !downloaded.is_empty() {
        println!("{:<46} {:<11} {:>9}", "DOWNLOADED", "ARCH", "SIZE");
        for m in &downloaded {
            row(m, if m.complete { "" } else { "  (config only)" });
        }
    }
    if !trained.is_empty() {
        if !downloaded.is_empty() {
            println!();
        }
        println!("{:<46} {:<11} {:>9}", "TRAINED HERE", "ARCH", "SIZE");
        for m in &trained {
            row(m, match (m.complete, &m.lora) {
                (_, Some(_)) => "  (a LoRA)",
                (true, None) => "",
                (false, None) => "  (unfinished — no weights)",
            });
        }
    }

    println!("\n{} models, {}", downloaded.len() + trained.len(), hub::human_bytes(total));
    if let Some(a) = active {
        println!("* active: {a}");
    } else {
        println!("no active model set (using {DEFAULT_MODEL})");
    }
    println!("cache: {}", hub::cache_dir().display());
    if !trained.is_empty() {
        println!("trained: {}", weights::models_dir().display());
    }
    Ok(())
}

fn use_model(args: Args) -> Res<()> {
    let Some(repo) = args.target else {
        eprintln!("usage: kvad use REPO");
        std::process::exit(2);
    };
    // A directory is remembered by its absolute path: the active model has to
    // mean the same thing from whichever directory `kvad` is next run in.
    let repo = weights::model_id(&repo);
    if !weights::is_local(&repo) && hub::find_local(&repo).is_none() {
        match (weights::looks_like_path(&repo), repo.contains('/')) {
            (true, _) => eprintln!("`{repo}` looks like a path, and there is no such directory"),
            (_, true) => eprintln!("`{repo}` is not downloaded. Run:  kvad pull {repo}"),
            // No slash, so not a repo id: they meant a model trained here.
            (_, false) => eprintln!("`{repo}` is not a model trained here. Run `kvad ls` to see what is."),
        }
        std::process::exit(1);
    }
    State::set_active(&repo)?;
    println!("active model is now {repo}");
    Ok(())
}

fn remove(args: Args) -> Res<()> {
    let Some(repo) = args.target else {
        eprintln!("usage: kvad rm REPO");
        std::process::exit(2);
    };
    // Trained first: `kvad ls` shows both, so `kvad rm` has to know both.
    let trained = hub::find_trained(&repo);
    let Some(local) = trained.clone().or_else(|| hub::find_local(&repo)) else {
        eprintln!("`{repo}` is not a model on this machine. Run `kvad ls` to see what is.");
        std::process::exit(1);
    };

    // Deleting is irreversible and the download may have been slow, so say
    // exactly what will go and require a typed yes.
    println!("about to delete:");
    println!("  {}", local.gguf.as_ref().map_or(&local.path, |g| &g.file).display());
    println!("  {} ({})", local.id, hub::human_bytes(local.bytes));
    match trained.is_some() {
        // There is nowhere to fetch a trained model back from. Say so
        // plainly: this is the one deletion in `kvad` that cannot be undone
        // by waiting for a download.
        true => print!("\nit was trained here and is not on the Hub; deleting it is final. delete? [y/N] "),
        false => print!("\nre-download would be needed to use it again. delete? [y/N] "),
    }
    std::io::stdout().flush()?;

    let mut answer = String::new();
    std::io::stdin().read_line(&mut answer)?;
    if !matches!(answer.trim().to_ascii_lowercase().as_str(), "y" | "yes") {
        println!("cancelled");
        return Ok(());
    }

    // A GGUF is one file of its repo, and only that file goes.
    hub::remove(&local)?;
    // The quantised copies are derived from what just went; leaving them
    // would be a cache with nothing behind it.
    match qcache::forget(&local.id) {
        0 => {}
        n => println!("also deleted {n} pre-quantised file(s)"),
    }
    if State::active().as_deref() == Some(local.id.as_str()) {
        State::clear()?;
        println!("(was the active model; cleared)");
    }
    println!("deleted {}", local.id);
    Ok(())
}

/// `kvad cache` — what has been pre-quantised, and how to get rid of it.
///
/// These files are pure derived data: deleting one costs a few seconds on the
/// next load of that model and nothing else, which is why there is no
/// confirmation prompt here and there is one on `kvad rm`.
fn cache(args: Args) -> Res<()> {
    match args.target.as_deref() {
        Some("clear") => {
            let n = qcache::entries()
                .into_iter()
                .filter(|(path, ..)| std::fs::remove_file(path).is_ok())
                .count();
            println!("deleted {n} file(s)");
            return Ok(());
        }
        Some(repo) => {
            // A directory is filed under its absolute path, however it was typed.
            println!("deleted {} file(s) for {repo}", qcache::forget(&weights::model_id(repo)));
            return Ok(());
        }
        None => {}
    }

    let entries = qcache::entries();
    if entries.is_empty() {
        println!("nothing pre-quantised yet.");
        println!("the first `kvad run --quant q8` writes a file here; later runs map it.");
    } else {
        println!("{:<44} {:<8} {:>10}", "MODEL", "QUANT", "SIZE");
        let mut total = 0;
        for (_, repo, precision, bytes) in &entries {
            let size = hub::human_bytes(*bytes);
            println!("{:<44} {:<8} {:>10}", truncate(repo, 43), precision, size);
            total += bytes;
        }
        println!("\n{} file(s), {}", entries.len(), hub::human_bytes(total));
    }
    println!("cache: {}", qcache::cache_root().display());
    Ok(())
}

fn truncate(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.to_string()
    } else {
        format!("{}…", s.chars().take(n - 1).collect::<String>())
    }
}

fn run(args: Args) -> Res<()> {
    let mut llm = load(&args)?;

    // An instruction-tuned model given a bare prompt still needs its template,
    // or it falls back to base-model behaviour and rambles.
    let prompt = args.prompt.clone().unwrap_or_else(|| {
        if llm.is_instruct() {
            "Explain what a neural network is, in two sentences.".into()
        } else {
            "The first time I saw the sea,".into()
        }
    });

    let ids = if llm.is_instruct() {
        let mut messages = Vec::new();
        if let Some(s) = &args.system {
            messages.push(Message::system(s.clone()));
        }
        messages.push(Message::user(prompt.clone()));
        llm.encode_chat(&messages, &[])?
    } else {
        print!("{prompt}");
        std::io::stdout().flush()?;
        llm.encode(&prompt)?
    };
    eprintln!("  prompt is {} tokens\n", ids.len());

    let mut sampler = Sampler::new(args.temperature, args.top_k, args.top_p, args.seed);
    let budget = kvad::service::token_budget(args.max_tokens, !llm.is_instruct());
    let (stats, _) = llm.generate(&ids, &mut sampler, budget, |piece| {
        print!("{piece}");
        let _ = std::io::stdout().flush();
        true
    })?;

    eprintln!(
        "\n\n[prefill {} tokens in {:.2}s · generated {} in {:.2}s = {:.1} tok/s]",
        stats.prompt_tokens, stats.prefill_secs, stats.generated_tokens, stats.decode_secs,
        stats.tokens_per_sec()
    );
    Ok(())
}

fn chat(args: Args) -> Res<()> {
    let mut llm = load(&args)?;
    if !llm.is_instruct() {
        eprintln!(
            "\nwarning: {} is a base model with no chat template. It will continue\n\
             text rather than answer questions. Try --model {DEFAULT_MODEL}.",
            resolve_model(&args)
        );
    }

    let mut messages = Vec::new();
    if let Some(s) = &args.system {
        messages.push(Message::system(s.clone()));
    }

    eprintln!("\nType a message, or /reset to clear history, /quit to exit.\n");
    let stdin = std::io::stdin();
    let mut sampler = Sampler::new(args.temperature, args.top_k, args.top_p, args.seed);

    loop {
        print!("\x1b[1m>\x1b[0m ");
        std::io::stdout().flush()?;
        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 {
            break;
        }
        let line = line.trim();
        match line {
            "" => continue,
            "/quit" | "/exit" => break,
            "/reset" => {
                messages.retain(|m: &Message| m.role == "system");
                llm.reset()?;
                eprintln!("(history cleared)");
                continue;
            }
            _ => {}
        }

        messages.push(Message::user(line));
        let ids = llm.encode_chat(&messages, &[])?;

        // The cache lives in the session and survives between turns: only the
        // newest message is prefilled, not the whole transcript.
        let mut reply = String::new();
        let budget = kvad::service::token_budget(args.max_tokens, !llm.is_instruct());
        let (stats, _) = llm.generate(&ids, &mut sampler, budget, |piece| {
            print!("{piece}");
            let _ = std::io::stdout().flush();
            reply.push_str(piece);
            true
        })?;
        println!();
        eprintln!(
            "  [{} tok, {:.1} tok/s, {} cached]\n",
            stats.generated_tokens,
            stats.tokens_per_sec(),
            stats.cached_tokens
        );
        messages.push(Message::assistant(reply));
    }
    Ok(())
}
