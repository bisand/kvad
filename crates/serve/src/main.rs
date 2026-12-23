//! `kvad-serve`: the HTTP server, and the web UI it carries.
//!
//!     kvad-serve                          loopback on 5823, no auth
//!     kvad-serve --bind 0.0.0.0:5823      needs an auth mode, or --insecure
//!     kvad-serve --config path/kvad.toml
//!     kvad-serve password NAME            a lost password, from the database
//!
//! It loads config, opens and migrates a database, decides who a request is
//! from, manages and runs models, trains them, scores them, measures them,
//! watches itself doing all of it, and serves the UI. `docs/ui-plan.md` is
//! the plan it was built from, phase by phase.
//!
//! # The shape of it
//!
//! * [`config`] — the few things that must be known before anything starts.
//! * [`db`] — SQLite, and the migrations that shape it.
//! * [`auth`] / [`users`] / [`accounts`] / [`oidc`] — who a request is from,
//!   and the seam the four modes fit into.
//! * [`engine`] — which backends this build can load.
//! * [`scheduler`] — the owner of the engines, one per model in memory, and
//!   the queue in front of them.
//! * [`memory`] — what the models in memory take, and whether one more fits.
//! * [`models`] — what is on this machine and what the engines hold.
//! * [`chat`] / [`conversations`] — conversations, stored and served.
//! * [`openai`] — `/v1`, shaped by somebody else's documentation.
//! * [`jobs`] — work that outlives the request that asked for it, and the
//!   two kinds that are not comparisons: downloads and training runs.
//! * [`training`] / [`datasets`] — starting runs, and the text they read.
//! * [`compare`] / [`evals`] / [`bench`] — running the same thing against
//!   several models, one at a time.
//! * [`playground`] — the model without the conversation around it.
//! * [`metrics`] / [`watching`] / [`machine`] / [`monitoring`] — what the
//!   server has been doing, in memory and in the database.
//! * [`settings`] — `[server]` from the web UI, and restarting to apply it.
//! * [`storage`] — where the data is, and moving it from the web UI.
//! * [`api`] — the routing table, and what every handler shares.
//! * [`openapi`] — that table, described, with a test that says the
//!   description and the router are the same server.
//! * [`assets`] — the built UI, embedded, with everything else falling back
//!   to it so a client-side router survives a reload.

mod accounts;
mod api;
mod assets;
mod auth;
mod bench;
mod chat;
mod cluster;
mod compare;
mod config;
mod conversations;
mod datasets;
mod db;
mod devices;
mod engine;
mod evals;
mod images;
mod jobs;
mod machine;
mod memory;
mod metrics;
mod models;
mod monitoring;
mod oidc;
mod openai;
mod openapi;
mod password;
mod playground;
mod realtime;
mod remote;
mod retrieval;
mod scheduler;
mod secret;
mod settings;
mod speech;
mod storage;
mod takes;
mod watching;
mod training;
mod tuning;
mod users;
mod videos;
mod voice;

use axum::Router;
use std::net::SocketAddr;
use std::path::PathBuf;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

/// How long per-request rows are kept. Long enough to answer "what happened
/// last Tuesday", short enough that the table stays readable.
const KEEP_REQUESTS_DAYS: u32 = 7;

struct Args {
    config: Option<PathBuf>,
    /// Overrides `server.bind` from the file. The common case is one address
    /// for one run, and editing a file to move a port is a poor trade.
    bind: Option<SocketAddr>,
    db: Option<PathBuf>,
    insecure: bool,
    /// `kvad-serve password NAME`: set NAME's password instead of serving.
    password: Option<String>,
}

/// `--help`: the page `kvad::help` prints from the table of this program's
/// flags, and the one thing only this binary knows, which is where the
/// configuration file is on this machine.
fn help() -> ! {
    print!("{}", kvad::help::program(&kvad::spec::SERVE));
    println!("configuration: {}", config::default_path().display());
    std::process::exit(0)
}

/// A flag that is not one, or one with nothing after it.
fn bad_flag(command: &kvad::spec::Command, problem: &str, flag: &str) -> ! {
    kvad::help::bad_flag(&kvad::spec::SERVE, command, problem, flag)
}

fn parse_args() -> Args {
    let mut a = Args { config: None, bind: None, db: None, insecure: false, password: None };
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let program = &kvad::spec::SERVE;
    // The command, if the first word names one. `serve` is what no command
    // means, and is taken so that `kvad-serve serve` is not a surprise.
    let (command, mut i) = match argv.first().map(String::as_str) {
        Some(word) if !word.starts_with('-') && word != "help" => {
            (program.command(word).unwrap_or_else(|| kvad::help::unknown_command(program, word)), 1)
        }
        _ => (program.bare, 0),
    };
    while i < argv.len() {
        let flag = argv[i].as_str();
        if matches!(flag, "-h" | "--help") {
            match command.name == program.bare.name {
                true => help(),
                false => kvad::help::show(program, Some(command.name)),
            }
        }
        if flag == "help" {
            match argv.get(i + 1) {
                None => help(),
                Some(name) => kvad::help::show(program, Some(name)),
            }
        }
        if matches!(flag, "-V" | "--version") {
            println!("kvad-serve {}", env!("CARGO_PKG_VERSION"));
            std::process::exit(0);
        }
        // `password`'s one word, the account's name.
        if command.name == "password" && !flag.starts_with('-') && a.password.is_none() {
            a.password = Some(flag.to_string());
            i += 1;
            continue;
        }
        let known = command.all_flags().iter().any(|f| f.name == flag);
        if !known {
            let called = format!("kvad-serve {}", command.name);
            match flag.starts_with('-') {
                true => bad_flag(command, &format!("{flag} is not an option of `{called}`."), flag),
                false => bad_flag(command, &format!("`{called}` takes options and no more words, and `{flag}` is one."), ""),
            }
        }
        if flag == "--insecure" {
            a.insecure = true;
            i += 1;
            continue;
        }
        let Some(value) = argv.get(i + 1) else {
            bad_flag(command, &format!("{flag} needs a value after it."), "");
        };
        match flag {
            "--config" => a.config = Some(value.into()),
            "--db" => a.db = Some(value.into()),
            "--bind" => {
                a.bind = Some(value.parse().unwrap_or_else(|_| {
                    eprintln!("--bind expects an address and port, got `{value}`");
                    std::process::exit(2);
                }))
            }
            // Turned away above, so that it is told so before it is told
            // that it has no value.
            _ => unreachable!("{flag} was let through and is not matched"),
        }
        i += 2;
    }
    if command.name == "password" && a.password.is_none() {
        bad_flag(command, "`kvad-serve password` needs the name of the account.", "");
    }
    a
}

#[tokio::main]
async fn main() {
    // `RUST_LOG` if it is set, otherwise our own requests and warnings from
    // everything else. A default of `info` across every dependency would bury
    // the line somebody is looking for.
    // The tail is kept where a browser can read it as well as printed, so
    // that "what did the server say" is answerable from a machine nobody is
    // sitting at.
    let metrics = std::sync::Arc::new(metrics::Metrics::new());
    tracing_subscriber::fmt()
        .with_writer(watching::LogTail(std::sync::Arc::clone(&metrics)))
        .with_ansi(false)
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "kvad_serve=info,kvad_tunnel=info,tower_http=warn,warn".into()),
        )
        .init();

    let args = parse_args();
    // Not a server at all: the database, a question, and an answer.
    if let Some(name) = &args.password {
        if let Err(e) = password::run(name, args.config.clone(), args.db.clone()) {
            eprintln!("kvad-serve password: {e}");
            std::process::exit(1);
        }
        return;
    }
    match run(args, metrics).await {
        Ok(Stopped::ForGood) => {}
        // After `run` has returned, so that everything it held — the
        // database above all — has been dropped before the process image is.
        Ok(Stopped::ToRestart) => settings::exec_self(),
        Err(e) => {
            // Startup failures are the ones a person reads, so they go to
            // stderr plainly rather than through the log's formatting.
            eprintln!("kvad-serve: {e}");
            std::process::exit(1);
        }
    }
}

/// Why the server stopped serving.
enum Stopped {
    /// Ctrl-C.
    ForGood,
    /// `POST /api/restart`; see [`settings`].
    ToRestart,
}

async fn run(args: Args, metrics: std::sync::Arc<metrics::Metrics>) -> Res<Stopped> {
    let config_path = args.config.clone().unwrap_or_else(config::default_path);
    let mut cfg = config::Config::load(&config_path)?;
    // Before anything asks where its files are.
    kvad::weights::set_data_dir(cfg.chosen_data_dir(&config_path));
    let data_dir = cfg.data_dir(&config_path);
    if let Some(bind) = args.bind {
        cfg.server.bind = bind;
    }
    if let Some(path) = args.db {
        cfg.database.path = Some(path);
    }
    // Before the socket, not after: the check exists to stop the server
    // listening somewhere it should not, and a check after `bind` has already
    // happened is a check that ran too late.
    cfg.check(args.insecure)?;

    let db_path = cfg.database_path();
    let db = db::Db::open(&db_path)?;
    let schema = db.version()?;
    // Sessions that ran out are refused whether or not they are still rows;
    // this only keeps the table from growing forever.
    let swept = users::sweep(&db).unwrap_or(0);

    // A mode with accounts and no accounts needs a way in. One token, printed
    // where only somebody with access to this terminal can read it, gone when
    // it is used or when the server restarts.
    // Anything that was running when the server last stopped is not running
    // now, whatever its row says.
    let job_runner = std::sync::Arc::new(jobs::Jobs::new(db.clone()));
    let orphans = job_runner.abandon_orphans().unwrap_or(0);
    // And any video that was being made: its generation died with the
    // process that ran it.
    let unfinished = videos::abandon(&db).unwrap_or(0);
    let ffmpeg = videos::use_ffmpeg(&cfg.videos.ffmpeg);

    let setup = std::sync::Arc::new(auth::Setup::default());
    let accounts = users::count(&db)?;
    // Not in OIDC mode: the first account there is made by the first person
    // on the allow-list who signs in, so a setup token would be a second way
    // in that nobody needs.
    let first_run =
        matches!(cfg.auth.mode, config::Mode::Local | config::Mode::Basic) && accounts == 0;

    let budget = memory::Budget::of_machine(cfg.server.memory_gb, cfg.server.context);
    // Before the engine can load anything: a load asks what the cluster is.
    cluster::start(&cfg.cluster, &cfg.worker);
    let settings = std::sync::Arc::new(settings::Running::new(
        config_path.clone(),
        &cfg,
        args.bind,
        args.insecure,
        data_dir.clone(),
    ));
    let scheduler = std::sync::Arc::new(scheduler::Scheduler::spawn(engine::loader, budget).bounded(cfg.server.queue.unwrap_or(scheduler::DEFAULT_LIMIT)).sharing(cfg.server.queue_per_account.unwrap_or(scheduler::DEFAULT_SHARE)).pacing(cfg.server.generations_per_minute.unwrap_or(0)).batching(cfg.server.batch.unwrap_or(scheduler::DEFAULT_BATCH)));
    // The layers a worker holds for others come out of the same budget.
    cluster::host(scheduler.clone());
    // The tunnel, a second way into the same router, and the pairings it
    // carries; see `config::Remote` and `remote`.
    let (tunnel, remote) = match cfg.remote.enabled {
        true => {
            let wanted = cfg.remote.tunnel(&data_dir)?;
            let mut server = kvad_tunnel::Server::start(&wanted).await.map_err(|e| format!("[remote]: {e}"))?;
            let remote = std::sync::Arc::new(remote::Remote::new(cfg.remote.ids()?, server.address().clone(), wanted.allowed.clone(), server.issuer()));
            remote.reload(&db)?;
            if let Some(pairings) = server.take_pairings() {
                tokio::spawn(remote.clone().serve_pairings(db.clone(), pairings));
            }
            (Some(server), Some(remote))
        }
        false => (None, None),
    };
    let state = auth::State {
        auth: auth::provider(cfg.auth.mode, &cfg.auth.oidc)?.into(),
        engine: scheduler.clone(),
        jobs: std::sync::Arc::clone(&job_runner),
        metrics: std::sync::Arc::clone(&metrics),
        setup: std::sync::Arc::clone(&setup),
        oidc: std::sync::Arc::new((cfg.auth.oidc.clone(), oidc::Flows::default())),
        started: std::time::Instant::now(),
        load_on_request: cfg.server.load_on_request,
        settings: std::sync::Arc::clone(&settings),
        remote: remote.clone(),
        db,
    };

    let app = Router::new()
        .merge(api::routes())
        // Everything that is not the API is the UI, including paths that do
        // not exist as files; see `assets::serve`.
        .fallback(assets::serve)
        // Outside the trace layer, so the time recorded is the time the
        // client waited rather than the time the handler ran.
        .layer(axum::middleware::from_fn_with_state(state.clone(), watching::timed))
        .layer(tower_http::trace::TraceLayer::new_for_http())
        .with_state(state.clone());

    // Requests go to memory as they happen and to the database in batches:
    // a lock on the database in the middle of every response would be a lock
    // on the server.
    tokio::spawn({
        let (metrics, db) = (std::sync::Arc::clone(&metrics), state.db.clone());
        async move {
            let mut tick = tokio::time::interval(metrics::FLUSH_EVERY);
            let mut since_prune = 0u32;
            loop {
                tick.tick().await;
                let (m, d) = (std::sync::Arc::clone(&metrics), db.clone());
                // An hour's worth of ticks between prunes. Cheap either way;
                // this just keeps it off the flush path.
                since_prune += 1;
                let prune = since_prune >= 720;
                if prune {
                    since_prune = 0;
                }
                let _ = tokio::task::spawn_blocking(move || {
                    let _ = m.flush(&d);
                    if prune {
                        let _ = metrics::Metrics::prune(&d, KEEP_REQUESTS_DAYS);
                    }
                })
                .await;
            }
        }
    });

    // What the autoload will do, worked out before the address is printed so
    // that the startup block can say so, and acted on after — the server is
    // answering by then, and a load takes tens of seconds.
    let bring_back = match cfg.server.autoload {
        true => kvad::hub::State::active(),
        false => None,
    };

    let listener = tokio::net::TcpListener::bind(cfg.server.bind).await.map_err(|e| {
        format!("could not bind {}: {e}", cfg.server.bind)
    })?;
    let bound = listener.local_addr()?;

    // Through `tracing` as well as stdout, so that the log tail on the
    // Monitoring page starts with something rather than with nothing.
    tracing::info!("listening on http://{bound}, auth {}, schema {schema}", cfg.auth.mode);
    println!("kvad-serve listening on http://{bound}");
    println!("  config     {}", config_path.display());
    println!("  data       {}", data_dir.display());
    println!("  hub cache  {}", kvad::hub::cache_dir().display());
    println!("  database   {} (schema {schema})", db_path.display());
    if cfg.auth.mode == config::Mode::Oidc {
        println!("  provider   {}", cfg.auth.oidc.issuer);
    }
    println!("  auth       {}{}", cfg.auth.mode, match accounts {
        0 => String::new(),
        1 => " · 1 account".into(),
        n => format!(" · {n} accounts"),
    });
    println!(
        "  backends   {}",
        engine::available().iter().map(|c| c.id.clone()).collect::<Vec<_>>().join(", ")
    );
    println!(
        "  memory     {:.1} GB for models, {} tokens of context charged to each{}",
        budget.total as f64 / 1e9,
        budget.context,
        match cfg.server.load_on_request {
            true => ", loaded on request when they fit",
            false => "",
        }
    );
    println!("  videos     {ffmpeg}");
    if let Some(t) = &tunnel {
        let how = match cfg.remote.direct.as_str() {
            "off" => "relay only".to_string(),
            _ => format!("direct on udp {}", cfg.remote.port),
        };
        let devices = match remote.as_ref().map_or(0, |r| r.allowed.len()) {
            0 => "no devices yet: kvad remote pair".to_string(),
            1 => "1 device".to_string(),
            n => format!("{n} devices"),
        };
        println!("  remote     {} · {how} · {devices}", t.address().label());
        // The whole address, knock included, where only somebody at this
        // terminal can read it: it is what `kvad --remote` dials.
        println!("             {}", t.address());
    }
    if let Some(repo) = &bring_back {
        println!("  autoload   {repo}, in the background");
    }
    if !assets::is_embedded() {
        println!("  web UI     not built into this binary — open the address above to see how");
    }

    if first_run {
        // After the address, so that the two things somebody needs — where to
        // go and what to type when they get there — are together at the end.
        println!();
        println!("This server has no accounts yet. Open the address above and use this");
        println!("one-time setup token to make the first one:");
        println!();
        println!("    {}", setup.issue());
        println!();
        println!("It is not stored anywhere, and a restart issues a new one.");
    }
    if swept > 0 {
        tracing::info!("swept {swept} expired session(s)");
    }
    if unfinished > 0 {
        tracing::info!("{unfinished} video(s) were interrupted by a restart and are marked failed");
    }
    if orphans > 0 {
        tracing::info!("{orphans} job(s) were interrupted by a restart and are marked failed");
    }

    if let Some(repo) = bring_back {
        autoload(&state, repo);
    }

    let stopping = {
        let settings = std::sync::Arc::clone(&settings);
        async move {
            tokio::select! {
                _ = interrupted() => {}
                _ = settings.restart_asked() => {}
            }
        }
    };
    // One signal for both ways in, so that a restart stops them together.
    let (stop, stopped) = tokio::sync::watch::channel(false);
    tokio::spawn(async move {
        stopping.await;
        let _ = stop.send(true);
    });
    let until = |mut rx: tokio::sync::watch::Receiver<bool>| async move {
        let _ = rx.wait_for(|s| *s).await;
    };
    let http = axum::serve(listener, app.clone()).with_graceful_shutdown(until(stopped.clone()));
    match tunnel {
        Some(tunnel) => {
            let closer = tunnel.closer();
            // With the device each request came from, which a device's key
            // is checked against; see `remote::Tunnelled`.
            let remote = axum::serve(tunnel, app.into_make_service_with_connect_info::<remote::Tunnelled>())
                .with_graceful_shutdown(until(stopped));
            let (http, remote) = tokio::join!(async { http.await }, async { remote.await });
            // Before a restart binds the UDP port again.
            closer.close().await;
            http?;
            remote?;
        }
        None => http.await?,
    }
    if settings.is_restarting() {
        return Ok(Stopped::ToRestart);
    }
    println!("stopped");
    Ok(Stopped::ForGood)
}

/// Put the active model back in memory, without making anyone wait for it.
///
/// A job on the scheduler like any other, which is what makes this safe: a
/// request that arrives while the load is running queues behind it instead
/// of starting a second load of its own, and the queue depth on the
/// dashboard counts it. The server is already listening and answering — the
/// Models page will show the load arriving — so nothing here blocks startup.
///
/// A failure is a log line and not a crash. The active model may have been
/// deleted since it was set, or be a GPU model in a build without one, and
/// neither is a reason for a server that is otherwise fine to refuse to run.
fn autoload(state: &auth::State, repo: String) {
    let scheduler = std::sync::Arc::clone(&state.engine);
    tokio::spawn(async move {
        // Inside the task rather than before it, because deciding the backend
        // reads the disk and, for a model that is not on it, asks the Hub what
        // that model is. Neither belongs on the thread that is supposed to be
        // getting the server listening.
        let named = repo.clone();
        let Ok(chosen) = api::blocking(move || Ok(models::default_backend(Some(&named)))).await
        else {
            return;
        };
        // `default_backend` only ever answers with a backend this build can
        // parse, so this is unreachable rather than a case worth handling.
        let Some(backend) = engine::parse(&chosen) else { return };

        // Progress goes nowhere, but it has to go somewhere: the load writes
        // to this channel as it reads files, and a receiver that has been
        // dropped would have it writing into a closed pipe for the whole
        // load.
        let (progress, mut arriving) = tokio::sync::mpsc::channel(8);
        tokio::spawn(async move { while arriving.recv().await.is_some() {} });
        let started = std::time::Instant::now();
        match scheduler.load(repo.clone(), backend, progress).await {
            Ok(loaded) => tracing::info!(
                "autoloaded {} on {} in {:.1}s",
                loaded.repo,
                loaded.backend,
                started.elapsed().as_secs_f32()
            ),
            Err(why) => tracing::warn!("could not autoload {repo}: {why}"),
        }
    });
}

/// Resolves on Ctrl-C, so an in-flight request finishes rather than being cut.
async fn interrupted() {
    let _ = tokio::signal::ctrl_c().await;
    println!();
}
