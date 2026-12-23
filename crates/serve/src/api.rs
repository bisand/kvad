//! The JSON API, and the plumbing every handler in it shares.
//!
//! Two surfaces, kept apart on purpose:
//!
//! * `/api/**` is this server's own — models, conversations, health. It can
//!   change whenever the UI needs it to.
//! * `/v1/**` is the OpenAI-compatible surface. It is shaped by somebody
//!   else's documentation and has to stay that way, which is the whole point
//!   of it: anything that already speaks to OpenAI speaks to this.
//!
//! The UI's chat goes through `/v1/chat/completions` like any other client,
//! so the compatible path is the one that gets exercised every day rather
//! than the one that quietly rots.

use crate::auth::{Identity, State};
use axum::extract::State as St;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};

pub fn routes() -> Router<State> {
    Router::new()
        .merge(crate::cluster::routes())
        .route("/api/health", get(health))
        .route("/api/openapi.json", get(crate::openapi::document))
        .route("/api/models", get(crate::models::list).delete(crate::models::remove))
        .route("/api/models/search", get(crate::models::search))
        .route("/api/models/detail", get(crate::models::hub_detail))
        .route("/api/models/load", post(crate::models::load))
        .route("/api/models/unload", post(crate::models::unload))
        .route("/api/models/active", post(crate::models::set_active))
        .route("/api/models/pull", post(crate::models::pull))
        .route("/api/qcache", delete(crate::models::forget_qcache))
        .route("/api/generation", delete(crate::openai::cancel))
        .route("/api/generation/{id}", delete(crate::openai::cancel_one))
        .route("/api/queue", get(crate::openai::queue))
        .route(
            "/api/conversations",
            get(crate::conversations::list).post(crate::conversations::create),
        )
        .route(
            "/api/conversations/{id}",
            get(crate::conversations::get)
                .patch(crate::conversations::update)
                .delete(crate::conversations::remove),
        )
        .route("/api/conversations/{id}/messages", post(crate::conversations::append))
        .route("/v1/models", get(crate::openai::models))
        .route("/v1/chat/completions", post(crate::openai::completions))
        // Signing in, and the one route that has to answer a request with no
        // credential at all.
        .route("/api/auth", get(crate::accounts::situation))
        .route("/api/auth/login", post(crate::accounts::sign_in))
        .route("/api/auth/logout", post(crate::accounts::sign_out))
        .route("/api/auth/setup", post(crate::accounts::setup))
        .route("/api/auth/oidc/start", get(crate::accounts::oidc_start))
        .route("/api/auth/oidc/callback", get(crate::accounts::oidc_callback))
        .route("/api/auth/password", post(crate::accounts::change_password))
        .route("/api/users", get(crate::accounts::list_users).post(crate::accounts::create_user))
        .route(
            "/api/users/{id}",
            axum::routing::patch(crate::accounts::update_user)
                .delete(crate::accounts::delete_user),
        )
        .route("/api/sessions", get(crate::accounts::list_sessions))
        .route("/api/sessions/{hash}", delete(crate::accounts::revoke_session))
        .route("/api/keys", get(crate::accounts::list_keys).post(crate::accounts::create_key))
        .route("/api/keys/{id}", delete(crate::accounts::revoke_key))
        .route("/api/remote", get(crate::remote::status))
        .route("/api/remote/pair", post(crate::remote::pair))
        .route("/api/remote/pair/{slot}", get(crate::remote::slot).delete(crate::remote::cancel))
        .route("/api/remote/voucher", get(crate::remote::voucher))
        .route("/api/devices", get(crate::remote::list))
        .route("/api/devices/{id}", delete(crate::remote::remove))
        .merge(crate::training::routes())
        .merge(crate::tuning::routes())
        .merge(crate::monitoring::routes())
        .merge(crate::playground::routes())
        .merge(crate::evals::routes())
        .merge(crate::bench::routes())
        .merge(crate::images::routes())
        .merge(crate::videos::routes())
        .merge(crate::speech::routes())
        .merge(crate::voice::routes())
        .merge(crate::realtime::routes())
        .merge(crate::takes::routes())
        .merge(crate::settings::routes())
        .merge(crate::storage::routes())
}

/// A request that could not be answered, as a status and a sentence.
///
/// One shape for every failure, so a client has one thing to parse:
/// `{"error": "..."}`. The message is for a person to read — it is what lands
/// in a toast — so it says what went wrong rather than which function it
/// happened in.
#[derive(Debug)]
pub struct Fail(pub StatusCode, pub String, pub Option<u64>);

impl Fail {
    pub fn bad(why: impl Into<String>) -> Self {
        Fail(StatusCode::BAD_REQUEST, why.into(), None)
    }
    pub fn missing(what: impl Into<String>) -> Self {
        Fail(StatusCode::NOT_FOUND, what.into(), None)
    }
    /// Refused because of what the server is holding, not because of what
    /// was asked: a model that would fit if something else were unloaded.
    pub fn conflict(why: impl Into<String>) -> Self {
        Fail(StatusCode::CONFLICT, why.into(), None)
    }
    pub fn internal(why: impl Into<String>) -> Self {
        Fail(StatusCode::INTERNAL_SERVER_ERROR, why.into(), None)
    }
    /// Signed in, and not allowed this. Distinct from [`crate::auth::Denied`],
    /// which answers a request that failed to say who it was at all.
    pub fn denied(why: impl Into<String>) -> Self {
        Fail(StatusCode::FORBIDDEN, why.into(), None)
    }
    /// Nothing wrong with the request, and no room for it now. Answered
    /// with a `Retry-After`; see [`RETRY_AFTER_SECS`].
    pub fn busy(why: impl Into<String>) -> Self {
        Fail(StatusCode::SERVICE_UNAVAILABLE, why.into(), Some(RETRY_AFTER_SECS))
    }
    /// Room for others, and none for this caller, who has had their share.
    /// A `Retry-After` goes with this one too.
    pub fn crowding(why: impl Into<String>) -> Self {
        Fail(StatusCode::TOO_MANY_REQUESTS, why.into(), Some(RETRY_AFTER_SECS))
    }
    /// The caller has asked too often, and may again in `secs`: a
    /// `Retry-After` that is known rather than guessed.
    pub fn hurried(why: impl Into<String>, secs: u64) -> Self {
        Fail(StatusCode::TOO_MANY_REQUESTS, why.into(), Some(secs.max(1)))
    }
}

/// What a client turned away for want of room is told to wait.
///
/// A guess, and a short one: a place in the queue opens when one generation
/// starts, and how long the one in front of it runs is not something the
/// server knows until it has. Short enough that a client which obeys it is
/// not kept out long after room appears; long enough not to be a busy loop.
pub const RETRY_AFTER_SECS: u64 = 5;

impl IntoResponse for Fail {
    fn into_response(self) -> Response {
        let body = Json(serde_json::json!({ "error": self.1 }));
        match self.2 {
            Some(secs) => (self.0, [(axum::http::header::RETRY_AFTER, secs.to_string())], body).into_response(),
            None => (self.0, body).into_response(),
        }
    }
}

/// A full queue is a 503 and a hint, and an account over its share of one
/// a 429 and the same hint: the first is the server's state and the second
/// the caller's doing. An account asking too often is a 429 too, with the
/// wait it actually has. A scheduler that has stopped is this server's fault
/// and says so.
impl From<crate::scheduler::Refused> for Fail {
    fn from(refused: crate::scheduler::Refused) -> Self {
        match refused {
            crate::scheduler::Refused::Full { .. } => Fail::busy(refused.to_string()),
            crate::scheduler::Refused::Yours { .. } => Fail::crowding(refused.to_string()),
            crate::scheduler::Refused::Hurried { retry_secs, .. } => Fail::hurried(refused.to_string(), retry_secs),
            crate::scheduler::Refused::Stopped => Fail::internal(refused.to_string()),
        }
    }
}

/// Run blocking work — SQLite, the filesystem, the Hub — off the runtime.
///
/// Everything under this server that touches a disk is synchronous, because
/// the engine is. Rather than pretend otherwise, each handler says so by
/// going through here, and the error comes back as text because
/// `Box<dyn Error>` is not `Send` and cannot cross a thread boundary.
pub async fn blocking<T, F>(f: F) -> Result<T, Fail>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T, Box<dyn std::error::Error>> + Send + 'static,
{
    match tokio::task::spawn_blocking(move || f().map_err(|e| e.to_string())).await {
        Ok(Ok(value)) => Ok(value),
        Ok(Err(why)) => Err(Fail::internal(why)),
        Err(e) => Err(Fail::internal(format!("a background task failed: {e}"))),
    }
}

/// [`blocking`] for work that answers with its own [`Fail`], so that a
/// refusal stays a 400 or a 409 rather than becoming a 500.
pub async fn blocking_or<T, F>(f: F) -> Result<T, Fail>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T, Fail> + Send + 'static,
{
    tokio::task::spawn_blocking(f)
        .await
        .map_err(|e| Fail::internal(format!("a background task failed: {e}")))?
}

#[derive(serde::Serialize)]
pub struct Health {
    /// Always `"ok"`: a handler that runs at all is a server that is serving.
    status: &'static str,
    version: &'static str,
    uptime_secs: u64,
    /// Which schema version the database is at. Cheap, and it is the first
    /// thing to look at when a deployment behaves like an older one.
    schema: u32,
    /// Whether a built UI is in this binary. A person who sees the stub page
    /// and thinks the server is broken can be pointed here.
    ui_embedded: bool,
    /// The model in memory used most recently, every model in memory, and
    /// how many requests are waiting for them, the running one included.
    loaded: Option<crate::scheduler::Loaded>,
    residents: Vec<crate::scheduler::Resident>,
    queue_depth: usize,
    /// Which authentication mode is in force. The UI shows or hides the
    /// sign-out button by it.
    auth: String,
    /// Who the server thinks is asking. With `auth.mode = "none"` this is
    /// always the local operator, and saying so out loud is the point.
    you: Identity,
}

async fn health(who: Identity, St(state): St<State>) -> Json<Health> {
    Json(Health {
        status: "ok",
        version: env!("CARGO_PKG_VERSION"),
        uptime_secs: state.started.elapsed().as_secs(),
        // A database that cannot answer is worth a zero rather than a 500:
        // health is what you call when things are already wrong.
        schema: state.db.version().unwrap_or(0),
        ui_embedded: crate::assets::is_embedded(),
        loaded: state.engine.loaded(),
        residents: state.engine.residents(),
        queue_depth: state.engine.depth(),
        auth: state.auth.mode().to_string(),
        you: who,
    })
}
