//! The API, described: `/api/openapi.json`, and the table it is built from.
//!
//! # What is described, and what is not
//!
//! Every endpoint, its method, its parameters, what may call it, whether it
//! streams, and — for the ones that do — the names of the events it sends.
//! Not the shape of every request and response body.
//!
//! That is a deliberate line rather than an unfinished job. Hand-written
//! JSON schemas for forty-odd endpoints are a second copy of the handlers,
//! and a second copy is a copy that drifts: the first time somebody adds a
//! field and the schema does not, the document has stopped being
//! documentation and started being a lie with a `$ref` in it. What is
//! enumerated here is exactly what a test can check against the router, and
//! [`tests::the_document_and_the_router_describe_the_same_server`] checks it.
//!
//! The one thing a schema would be worth is `/v1/chat/completions`, and there
//! the answer is better than a schema of ours: it is OpenAI's, it has not
//! changed in years, and anything that already speaks it speaks this.
//!
//! # Why not a generator
//!
//! `utoipa` and friends derive this from the handlers, which is the right
//! answer for a codebase whose handlers carry typed extractors for every
//! body. Half of these stream, several take a plain `String` body, and the
//! macro annotations would be about as long as the table below — with the
//! drift moved into attributes where no test can see it.

//! # Why this module registers no route of its own
//!
//! `/api/openapi.json` is registered in `api.rs` with everything else, and
//! the reason is the test below: it looks for route registrations by reading
//! the source of the files that make them. A scanner that scanned its own
//! source would find the string it searches *with*, and report a route called
//! `.route(`. It did, the first time.

use crate::api::Fail;
use crate::auth::Identity;
use axum::Json;
use serde_json::json;

/// Who may call an endpoint.
#[derive(Clone, Copy, PartialEq)]
pub enum Access {
    /// No credential needed. Three endpoints, and each one is a route that
    /// *has* to answer someone who has none yet.
    Anyone,
    /// Any signed-in account.
    SignedIn,
    /// An administrator. Everything that changes what the machine is doing.
    Admin,
}

pub struct Endpoint {
    pub method: &'static str,
    pub path: &'static str,
    pub tag: &'static str,
    pub summary: &'static str,
    pub description: &'static str,
    pub access: Access,
    /// `(name, required, what it means)`.
    pub query: &'static [(&'static str, bool, &'static str)],
    /// What the request body is, when there is one.
    pub body: Option<Body>,
    /// What comes back. `text/event-stream` means the `events` below.
    pub produces: &'static str,
    /// The named SSE events a streaming endpoint sends.
    pub events: &'static [(&'static str, &'static str)],
}

pub struct Body {
    pub content_type: &'static str,
    pub description: &'static str,
}

const JSON: &str = "application/json";
const SSE: &str = "text/event-stream";

/// A JSON request body, described in a sentence.
const fn json_body(description: &'static str) -> Option<Body> {
    Some(Body { content_type: JSON, description })
}

/// Every route this server answers.
///
/// In the order the sidebar visits them, because the reader of this document
/// is usually looking for the page they were just on.
pub const ENDPOINTS: &[Endpoint] = &[
    // -- Meta ---------------------------------------------------------------
    Endpoint {
        method: "get", path: "/api/health", tag: "Meta", access: Access::SignedIn,
        summary: "Is it up, and what is it holding",
        description: "Version, uptime, schema version, whether a UI is embedded, the \
                      models in memory, the queue depth, the auth mode, and who the \
                      server thinks you are. The first thing to call when something is \
                      wrong.",
        query: &[], body: None, produces: JSON, events: &[],
    },
    Endpoint {
        method: "get", path: "/api/openapi.json", tag: "Meta", access: Access::SignedIn,
        summary: "This document",
        description: "The OpenAPI 3.1 description of everything here.",
        query: &[], body: None, produces: JSON, events: &[],
    },

    // -- Settings -----------------------------------------------------------
    Endpoint {
        method: "get", path: "/api/settings", tag: "Settings", access: Access::Admin,
        summary: "The server's settings, in the file and in force",
        description: "`[server]` from kvad.toml as the file says it (`saved`) and as this \
                      process runs with it (`running`); where they differ, a restart is \
                      what changes it. Also the defaults an unset `memory_gb` and \
                      `context` come to here, a `--bind` that overrides the file, and \
                      the auth mode, data directory and database, which are shown and \
                      not editable.",
        query: &[], body: None, produces: JSON, events: &[],
    },
    Endpoint {
        method: "put", path: "/api/settings", tag: "Settings", access: Access::Admin,
        summary: "Change the server's settings in kvad.toml",
        description: "Writes only the keys that changed, leaving the rest of the file and \
                      its comments as they were. Refused, with nothing written, when the \
                      result is a file the server could not start from: an open address \
                      with no auth, an address something else holds, or a layout the \
                      edit cannot change safely. Takes effect at the next restart. \
                      Answers as the GET does.",
        query: &[],
        body: json_body("`{ autoload, load_on_request, memory_gb, context, bind }`; \
                         `null` for `memory_gb` or `context` means the default."),
        produces: JSON, events: &[],
    },
    Endpoint {
        method: "post", path: "/api/restart", tag: "Settings", access: Access::Admin,
        summary: "Restart the server in place",
        description: "Answers 202, then stops taking requests, waits up to five seconds \
                      for those in flight, and starts again as the same process with the \
                      same arguments. Models in memory are unloaded and running jobs are \
                      interrupted. Refused with 409 when kvad.toml is one the server \
                      could not start from.",
        query: &[], body: None, produces: JSON, events: &[],
    },
    Endpoint {
        method: "get", path: "/api/data", tag: "Settings", access: Access::Admin,
        summary: "Where the data is, and how much",
        description: "The data directory and what is in it, sized; the database and \
                      whether a move takes it along; the Hugging Face cache and whether \
                      it follows the data directory (not when HF_HUB_CACHE or HF_HOME \
                      is set); why a move is not possible, if it is not; a copy an \
                      earlier move left behind; and the move under way, if there is \
                      one, with its progress.",
        query: &[], body: None, produces: JSON, events: &[],
    },
    Endpoint {
        method: "get", path: "/api/data/plan", tag: "Settings", access: Access::Admin,
        summary: "What moving the data somewhere would do",
        description: "Each thing that would move, where to, its size, and whether it is \
                      renamed (same disk) or copied. Refused with a reason when the \
                      target is not empty, overlaps the data, lacks the space, or \
                      kvad.toml cannot take the setting. Changes nothing.",
        query: &[("to", true, "The directory to move to: a full path, or one starting with ~/.")],
        body: None, produces: JSON, events: &[],
    },
    Endpoint {
        method: "post", path: "/api/data/move", tag: "Settings", access: Access::Admin,
        summary: "Move the data, and restart into it",
        description: "Answers 202 and moves in the background: what is on another disk is \
                      copied while the server goes on serving, then, with the database \
                      held, the database is copied, late changes are caught up, what is \
                      on the same disk is renamed, `[data] dir` is written to kvad.toml \
                      and the server restarts. What was copied stays where it was until \
                      DELETE /api/data/previous. Progress is in GET /api/data.",
        query: &[],
        body: json_body("`{ to }`: the directory to move to, empty or new."),
        produces: JSON, events: &[],
    },
    Endpoint {
        method: "delete", path: "/api/data/move", tag: "Settings", access: Access::Admin,
        summary: "Cancel a move",
        description: "Stops a move that is still copying and removes what it made. \
                      Refused with 409 once it is switching over.",
        query: &[], body: None, produces: JSON, events: &[],
    },
    Endpoint {
        method: "delete", path: "/api/data/previous", tag: "Settings", access: Access::Admin,
        summary: "Delete the copy a move left behind",
        description: "Removes exactly the paths the move recorded, and the old data \
                      directory if that empties it. Refused when any of them overlaps \
                      what the server uses now.",
        query: &[], body: None, produces: JSON, events: &[],
    },

    // -- Models -------------------------------------------------------------
    Endpoint {
        method: "get", path: "/api/models", tag: "Models", access: Access::SignedIn,
        summary: "What is on this machine",
        description: "Downloaded models, models trained here, the quantised-weight \
                      cache, the active model, the models in memory and what each is \
                      charged, the memory budget and what is left of it, and the \
                      backends this build can actually load. The filesystem is the \
                      truth: nothing here is read from the database.",
        query: &[], body: None, produces: JSON, events: &[],
    },
    Endpoint {
        method: "delete", path: "/api/models", tag: "Models", access: Access::Admin,
        summary: "Delete a model",
        description: "Refused while that model is in memory on any backend. Deleting it \
                      also forgets its \
                      quantised weights, which were derived from the files that just \
                      went.",
        query: &[("id", true, "A repo id or the name of a model trained here. In the \
                               query string rather than the path because repo ids \
                               contain slashes.")],
        body: None, produces: JSON, events: &[],
    },
    Endpoint {
        method: "get", path: "/api/models/search", tag: "Models", access: Access::Admin,
        summary: "Search the Hub",
        description: "Each result says whether this engine can run it, and if not, why \
                      — read from the Hub's own config, before any download.",
        query: &[
            ("q", true, "What to search for."),
            ("limit", false, "1 to 100, default 40."),
            ("kind", false, "text, speech, image, video or voice; default text."),
        ],
        body: None, produces: JSON, events: &[],
    },
    Endpoint {
        method: "get", path: "/api/models/detail", tag: "Models", access: Access::SignedIn,
        summary: "What a model on the Hub is",
        description: "The shape its `config.json` describes — layers, heads, context, \
                      and for a mixture how many experts there are and how many run per \
                      token. One request for one config, so it is asked when somebody \
                      opens a result rather than for every row of every search.",
        query: &[
            ("repo", true, "The repo id, `owner/name`."),
            ("params", false, "Its parameter count, as the search result gave it. With it the \
                               answer carries a verdict: whether the model fits here, or \
                               streams from the disk, and roughly what a token pages in."),
        ],
        body: None, produces: JSON, events: &[],
    },
    Endpoint {
        method: "post", path: "/api/models/load", tag: "Models", access: Access::Admin,
        summary: "Load a model, streaming the progress",
        description: "Loads beside the models already in memory, if it fits in what \
                      they have left; nothing is unloaded to make room. A model already \
                      in memory on that backend is answered at once. Loading takes tens \
                      of seconds and may download gigabytes first, so the answer is a \
                      stream rather than a request with nothing in it. `POST` and not \
                      `EventSource`, because the body names the model.",
        query: &[], body: json_body("`{ repo, backend? }`. The backend is an id from \
                                     `/api/models`, for this load only; omitted means \
                                     what this build prefers for the model, `gpu-q8` \
                                     wherever the GPU backend can run it."),
        produces: SSE,
        events: &[
            ("progress", "A status line, or bytes for a download bar. For a model \
                          across several machines, also each machine's own steps: \
                          `kind` is `machine`, with its name, its layers, and a \
                          `state` of `asked`, `loading`, `ready` or `failed`."),
            ("loaded", "The model is in memory; the payload describes it."),
            ("error", "It did not load, and why. `full` is true when it was refused \
                       for want of memory rather than tried and failed."),
        ],
    },
    Endpoint {
        method: "post", path: "/api/models/unload", tag: "Models", access: Access::Admin,
        summary: "Drop a model from memory, or all of them",
        description: "Gives the memory back without being told what to spend it on next. \
                      Answers with the ids of what went.",
        query: &[], body: json_body("Optional. `{ id }`, as `repo@backend` or a bare repo; \
                                     with no body every model in memory goes."),
        produces: JSON, events: &[],
    },
    Endpoint {
        method: "post", path: "/api/models/active", tag: "Models", access: Access::Admin,
        summary: "Set the default model",
        description: "The one `kvad run` picks with no `--model`. Shared with the CLI \
                      and the TUI, so setting it here sets it there.",
        query: &[], body: json_body("`{ repo }`, or `{ repo: null }` to clear it."),
        produces: JSON, events: &[],
    },
    Endpoint {
        method: "post", path: "/api/models/pull", tag: "Models", access: Access::Admin,
        summary: "Download a model without loading it",
        description: "A job, not a stream: a checkpoint of several gigabytes takes \
                      longer than a browser tab reliably stays open. Watch it at \
                      `/api/jobs/{id}/events`. `dev: true` also fetches LTX-2.5's dev \
                      model and distilled LoRA, 51 GB, which guided videos read and \
                      nothing else fetches. A GGUF of a denoiser is named `repo:QUANT`, \
                      as `city96/Qwen-Image-gguf:Q4_K_S`: that one file, and the text \
                      encoder, VAE and configs of the model its card names as \
                      `base_model`. It is listed, loaded and deleted by that name. An SDXL \
                      or SD 1.5 checkpoint in one file, in Stability's layout, is `repo` \
                      when it is the repo's only model, `repo:file.safetensors` otherwise, \
                      or a path on this machine; its configs come from its kind's base.",
        query: &[], body: json_body("`{ repo, dev? }`."), produces: JSON, events: &[],
    },
    Endpoint {
        method: "delete", path: "/api/qcache", tag: "Models", access: Access::Admin,
        summary: "Forget one file of pre-quantised weights",
        description: "One model at one precision, which is one file. It rebuilds on the \
                      next load at that precision, more slowly. Nothing is lost but time.",
        query: &[
            ("repo", true, "The model whose cached weights to delete."),
            ("precision", true, "Which file, by the tag the listing shows: `q8`, `gpu-q4`."),
        ],
        body: None, produces: JSON, events: &[],
    },

    // -- Chat ---------------------------------------------------------------
    Endpoint {
        method: "post", path: "/v1/chat/completions", tag: "Chat", access: Access::SignedIn,
        summary: "Generate a reply (OpenAI-compatible)",
        description: "The compatibility surface, shaped by somebody else's \
                      documentation and kept that way. `stream: true` returns \
                      `text/event-stream` in OpenAI's chunk format, ending with \
                      `[DONE]`; otherwise one JSON object. Per-generation numbers — \
                      prefill and decode rates, cached tokens — are in an extension \
                      field, which is how this server's own UI gets them.\n\n\
                      `tools` go to the model's own chat template and the calls it \
                      writes come back as `tool_calls`, with a `finish_reason` of \
                      `tool_calls`; send the results as `tool` messages carrying the \
                      same ids. A model whose template has no place for tools is \
                      refused rather than quietly answering in prose — `tools` on \
                      `/v1/models` says which those are. `tool_choice` is `auto` or \
                      `none`: forcing a call would need the sampler constrained, \
                      which this engine does not do.\n\n\
                      `model` names a model in memory, as a repo or as \
                      `repo@backend`. One on disk and not in memory is loaded if it \
                      fits beside what is, and refused with a 409 naming what holds \
                      the memory if not; nothing is unloaded to make room. One not on \
                      disk is a 404. Omitted, it means the one model in memory, and \
                      is refused when there are several.",
        query: &[], body: json_body("OpenAI's request: `{ messages, stream?, \
                                     temperature?, top_p?, max_tokens?, seed?, \
                                     max_completion_tokens?, tools?, tool_choice? }`."),
        produces: "application/json or text/event-stream",
        events: &[("message", "An OpenAI chunk, or the literal `[DONE]`.")],
    },
    Endpoint {
        method: "get", path: "/v1/models", tag: "Chat", access: Access::SignedIn,
        summary: "Every model this machine has, in OpenAI's shape",
        description: "One entry per model on disk, and one more per model in memory \
                      under `repo@backend`. Each carries a `kvad` object beside \
                      OpenAI's fields saying whether it is a `chat` or an `image` \
                      model, whether its chat template can be offered tools, and \
                      whether it is in memory — naming one that is not costs a load.",
        query: &[], body: None, produces: JSON, events: &[],
    },
    Endpoint {
        method: "delete", path: "/api/generation", tag: "Chat", access: Access::SignedIn,
        summary: "Stop generating",
        description: "Stops everything the caller has generating or waiting to, and \
                      nobody else's. `stopped` is how many that was.",
        query: &[], body: None, produces: JSON, events: &[],
    },
    Endpoint {
        method: "get", path: "/api/queue", tag: "Chat", access: Access::SignedIn,
        summary: "Who is waiting for the engine",
        description: "The caller's generations, waiting and running, in the order they \
                      run: what each is, on which model, how many are ahead of it and how \
                      long it has waited. The order is by turns: the account served \
                      longest ago goes next, so a later request can be ahead of an \
                      earlier one. `waiting` and `running` count everybody's. `limit` is \
                      how many may wait before a request is answered 503 with a \
                      `Retry-After`, and `per_account` how many of those one account may \
                      have before its next is answered 429 — zero for no limit. \
                      `per_minute` is how many generations one account may ask for in a \
                      minute, zero for any number. `batch` is how many replies are \
                      written at once on one model. An \
                      administrator is shown every generation, with whose it is.",
        query: &[], body: None, produces: JSON, events: &[],
    },
    Endpoint {
        method: "delete", path: "/api/generation/{id}", tag: "Chat", access: Access::SignedIn,
        summary: "Stop one generation",
        description: "The id is the one its reply carried in the `x-kvad-generation` \
                      header. A generation that has ended, and one that is somebody \
                      else's, are both a 404.",
        query: &[], body: None, produces: JSON, events: &[],
    },
    Endpoint {
        method: "get", path: "/api/conversations", tag: "Chat", access: Access::SignedIn,
        summary: "Your conversations",
        description: "Yours only: another account's are a 404 rather than a 403, \
                      because whether a conversation exists is itself private.",
        query: &[], body: None, produces: JSON, events: &[],
    },
    Endpoint {
        method: "post", path: "/api/conversations", tag: "Chat", access: Access::SignedIn,
        summary: "Start a conversation",
        description: "", query: &[],
        body: json_body("`{ title?, system? }`."), produces: JSON, events: &[],
    },
    Endpoint {
        method: "get", path: "/api/conversations/{id}", tag: "Chat", access: Access::SignedIn,
        summary: "A conversation and its messages",
        description: "", query: &[], body: None, produces: JSON, events: &[],
    },
    Endpoint {
        method: "patch", path: "/api/conversations/{id}", tag: "Chat", access: Access::SignedIn,
        summary: "Rename it, or change its system prompt",
        description: "", query: &[],
        body: json_body("`{ title?, system? }`."), produces: JSON, events: &[],
    },
    Endpoint {
        method: "delete", path: "/api/conversations/{id}", tag: "Chat", access: Access::SignedIn,
        summary: "Delete a conversation",
        description: "Takes its messages with it.", query: &[], body: None,
        produces: JSON, events: &[],
    },
    Endpoint {
        method: "post", path: "/api/conversations/{id}/messages", tag: "Chat",
        access: Access::SignedIn,
        summary: "Append a message",
        description: "Written by the client after a generation finishes, with the \
                      numbers that generation reported.",
        query: &[], body: json_body("`{ role, content, stats? }`."),
        produces: JSON, events: &[],
    },

    // -- Images -------------------------------------------------------------
    Endpoint {
        method: "post", path: "/v1/images/generations", tag: "Images", access: Access::SignedIn,
        summary: "Make an image (OpenAI-compatible)",
        description: "OpenAI's request — `prompt`, `n` (at most 4), `size` as \
                      `WIDTHxHEIGHT` or `auto`, `response_format` of `b64_json` (the \
                      default) or `url` — plus diffusers' knobs OpenAI has no field \
                      for: `negative_prompt`, `steps` (or `num_inference_steps`), \
                      `guidance_scale` and `seed`. Anything left out is the model's \
                      own default. `model` names an image model the way it names a \
                      language model on `/v1/chat/completions`, and is loaded if it \
                      fits; a language model is refused. Every image is kept, and a \
                      `url` is this server's link to it, which asks for the same \
                      credential this request did.\n\n\
                      `loras`, kvad's own, is `[{name, scale}]`: LoRAs to apply for \
                      this request and take off after it, at most 4, each by the name \
                      it was pulled by (`repo`, `repo:file.safetensors` or a path) and \
                      a `scale` of 1 unless given. A LoRA not on this machine, or a \
                      model that takes none (Qwen-Image, FLUX, SDXL and SD 1.5 do), is a 400; one \
                      that does not fit the model fails the request when it is set, \
                      naming the layers it adapts that the model has not.\n\n\
                      `stream: true` sends a step event per denoising step, a preview \
                      beside each when `partial_images` or `preview` asks, and one \
                      completed event per image. Each image carries a `kvad` object: \
                      its id, seed, settings and the time each stage took.",
        query: &[], body: json_body("`{ prompt, model?, n?, size?, response_format?, \
                                     stream?, partial_images?, preview?, \
                                     negative_prompt?, steps?, guidance_scale?, seed? }`"),
        produces: "application/json or text/event-stream",
        events: &[
            ("image_generation.step", "`{ index, step, total }`: a denoising step is done."),
            ("image_generation.partial_image", "A rough preview of the image so far, \
                                                as `b64_json`, at the latent's size."),
            ("image_generation.completed", "The image, as `b64_json` or `url`, with \
                                            its `kvad` object."),
            ("error", "`{ error }`, and the stream ends."),
        ],
    },
    Endpoint {
        method: "post", path: "/v1/images/edits", tag: "Images", access: Access::SignedIn,
        summary: "Make an image from a picture",
        description: "OpenAI's route, run as image-to-image on the model that draws: the \
                      picture is noised part of the way, by `strength` (above 0, at most 1; \
                      0.75 unless said), and drawn over from there. The prompt says what the \
                      picture should be, not what to change in it; this is not a model \
                      trained to follow an instruction. With a `mask` only part is drawn \
                      anew, at strength 1 unless said, and the rest comes back as it was \
                      sent: where the mask is transparent, as OpenAI's are, or white if it \
                      has no transparency. Without a `size` the result is the picture's own \
                      shape at about the model's own number of pixels. SDXL and SD 1.5 \
                      edit. The picture and the mask are kept with the image. Streams as \
                      `/v1/images/generations` does; `step` counts the steps an edit runs.",
        query: &[],
        body: Some(Body {
            content_type: "multipart/form-data",
            description: "`image` (a file) and `prompt`, with `mask?` (a file), `strength?`, and \
                          whatever `/v1/images/generations` takes; or the same as JSON, `image` \
                          and `mask` each a `data:` URL.",
        }),
        produces: "application/json or text/event-stream",
        events: &[
            ("image_generation.step", "`{index, step, total}` after each denoising step."),
            ("image_generation.partial_image", "A preview, when previews were asked for."),
            ("image_generation.completed", "The image, as `/v1/images/generations` gives one."),
            ("error", "`{error}`; the stream ends."),
        ],
    },
    Endpoint {
        method: "get", path: "/api/images/{id}/input", tag: "Images", access: Access::SignedIn,
        summary: "The picture an edit was made from",
        description: "As it was sent. 404 for an image made from a prompt alone.",
        query: &[], body: None, produces: "image/*", events: &[],
    },
    Endpoint {
        method: "get", path: "/api/images/{id}/mask", tag: "Images", access: Access::SignedIn,
        summary: "An edit's mask",
        description: "As it was sent. 404 for an image made without one.",
        query: &[], body: None, produces: "image/*", events: &[],
    },
    Endpoint {
        method: "get", path: "/api/images", tag: "Images", access: Access::SignedIn,
        summary: "Your images",
        description: "Newest first, each with the settings that made it — the seed \
                      above all — and its `url`. Yours only; another account's are \
                      not listed.",
        query: &[], body: None, produces: JSON, events: &[],
    },
    Endpoint {
        method: "get", path: "/api/images/{id}", tag: "Images", access: Access::SignedIn,
        summary: "An image, as a PNG",
        description: "`12` or `12.png`. Another account's image is a 404, as a \
                      conversation is.",
        query: &[], body: None, produces: "image/png", events: &[],
    },
    Endpoint {
        method: "delete", path: "/api/images/{id}", tag: "Images", access: Access::SignedIn,
        summary: "Delete an image",
        description: "The file and its row together. Another account's image is a 404.",
        query: &[], body: None, produces: JSON, events: &[],
    },

    // -- Takes --------------------------------------------------------------
    Endpoint {
        method: "get", path: "/api/takes", tag: "Speech", access: Access::SignedIn,
        summary: "Your takes",
        description: "What was said into a microphone or sent as a recording, and what \
                      was written of it, newest first: each with a `preview` of its text, \
                      `audio` (the recording's extension, or null until it is sent) and \
                      `updated`, the client's clock in ms at its last change. Yours only.",
        query: &[], body: None, produces: JSON, events: &[],
    },
    Endpoint {
        method: "get", path: "/api/takes/{id}", tag: "Speech", access: Access::SignedIn,
        summary: "A take, whole",
        description: "With its `text`, the `pauses` heard and, for a take transcribed with \
                      timestamps, its `segments`. `id` is the millisecond it began.",
        query: &[], body: None, produces: JSON, events: &[],
    },
    Endpoint {
        method: "put", path: "/api/takes/{id}", tag: "Speech", access: Access::SignedIn,
        summary: "Keep a take, or change it",
        description: "Makes take `id` (it needs `started`, in seconds) or changes the \
                      fields sent, leaving the rest as they were.",
        query: &[],
        body: json_body("`{started, seconds, model, language, text, how, server, pauses, segments, updated}`, any of them."),
        produces: JSON, events: &[],
    },
    Endpoint {
        method: "delete", path: "/api/takes/{id}", tag: "Speech", access: Access::SignedIn,
        summary: "Delete a take",
        description: "Its row and its recording together. Another account's take is a 404.",
        query: &[], body: None, produces: JSON, events: &[],
    },
    Endpoint {
        method: "get", path: "/api/takes/{id}/audio", tag: "Speech", access: Access::SignedIn,
        summary: "A take's recording",
        description: "As it was sent, answering Range.",
        query: &[], body: None, produces: "audio/*", events: &[],
    },
    Endpoint {
        method: "put", path: "/api/takes/{id}/audio", tag: "Speech", access: Access::SignedIn,
        summary: "Send a take's recording",
        description: "The bytes as they are, typed by `Content-Type`, up to 2 GiB; it \
                      replaces any the take had. The take must exist.",
        query: &[],
        body: Some(Body { content_type: "audio/*", description: "The recording." }),
        produces: JSON, events: &[],
    },

    // -- Videos -------------------------------------------------------------
    Endpoint {
        method: "post", path: "/v1/videos", tag: "Videos", access: Access::SignedIn,
        summary: "Make a video (OpenAI-compatible)",
        description: "OpenAI's request — `prompt`, `model`, `size` as `WIDTHxHEIGHT`, \
                      `seconds` — as JSON or as `multipart/form-data`, which is how \
                      OpenAI's SDKs send it. Beside them: `frames` (or `num_frames`) \
                      instead of `seconds`, `fps`, `seed`, and `audio: false` for a \
                      silent file. A length in seconds becomes the nearest number of \
                      frames the model can make. With neither, the model chooses the \
                      length from the prompt (LTX-2.5's duration head: a second or more, \
                      at most what it makes here at that size); the video's `seconds` is \
                      `null` until it has, after the text phase, and `kvad.length_chosen` \
                      says it was chosen.\n\n\
                      `steps` (or `num_inference_steps`), `guidance_scale` and \
                      `negative_prompt` ask for guidance: any of them runs LTX-2.5's \
                      dev model, 30 steps at CFG 3 unless given, each step four DiT \
                      calls, rather than its distilled one; about four times as long. \
                      Its files come from a pull with `dev: true`; a guided request \
                      before that is a 400 that says so. `kvad.guided` says how a \
                      video was guided.\n\n\
                      `decoder` picks how LTX-2.5's latents become frames: `diffusion`, \
                      the default and the reference's, a transformer that finishes with \
                      one step of diffusion from the seed's noise; or `conv`, the \
                      convolutional decoder, lighter and about twice as fast to decode. \
                      `kvad.decoder` says which made a video.\n\n\
                      `pipeline` picks LTX-2.5's unguided pipeline: `fast`, its two \
                      distilled stages, or `dfr`, the reference's production pipeline, \
                      with generated keyframes, a detailing pass and a keyframe-aware \
                      decode; slower, and finer. `fps` above 30 runs DFR whatever is \
                      asked: its temporal rounds make the clip at half or a quarter of \
                      the rate and double it, so fps must halve to 30 or less (48, 50, \
                      60, 96, 100, 120), and frames are on a grid of 16 or 32. \
                      `frames` and `fps` are the clip's as delivered. DFR's detailing \
                      LoRA is gated on Hugging Face: its first request fetches it, and \
                      is a 400 naming the page whose terms to accept when the server's \
                      token may not. `kvad.pipeline` says which made a video.\n\n\
                      `epilogue: true` ends DFR with its spatial epilogue, for sizes \
                      its second stage could not hold whole: the clip is made at half \
                      the width and height, the first stage at a quarter, and then \
                      upsampled once more and detailed in overlapping spatial tiles at \
                      the size asked for. It makes the request DFR's, wants the width \
                      and height to be multiples of 128, and takes several times as \
                      long. `kvad.epilogue` says whether a video had it.\n\n\
                      `loras`, kvad's own, is `[{name, scale}]`, in a form as that list \
                      in JSON text: LoRAs to apply to every DiT the video's pipeline \
                      runs, at most 4, each by the name it was pulled by and a `scale` of \
                      1 unless given. A LoRA not on this machine, or more than fits \
                      beside the models in memory, is a 400; one that does not fit the \
                      DiT fails the video, naming what it adapts that the DiT has not. \
                      `kvad.loras` says which made a video.\n\n\
                      `input_reference` is a picture to start from, 20 MiB at most: a \
                      file in the form, or in JSON `{ image_url }` with a `data:` URL. \
                      A URL elsewhere and a `file_id` are refused. It becomes the first \
                      frame, scaled to cover the video's size and cut from the middle. \
                      It is read by `ffmpeg`, so it needs one on the server, and a file \
                      that is not a picture is a 400.\n\n\
                      Answers at once with the video in OpenAI's shape, `queued`; the \
                      generation is the server's from then on, and takes minutes. The \
                      engine that makes it answers nothing else meanwhile.",
        query: &[], body: json_body("`{ prompt, model?, size?, seconds?, frames?, fps?, seed?, \
                                     audio?, input_reference?, steps?, guidance_scale?, \
                                     negative_prompt?, decoder?, pipeline?, epilogue?, loras? }`, or the same fields as \
                                     `multipart/form-data`, with `input_reference` a file."),
        produces: JSON, events: &[],
    },
    Endpoint {
        method: "get", path: "/v1/videos", tag: "Videos", access: Access::SignedIn,
        summary: "Your videos",
        description: "OpenAI's list: `{ object, data, first_id, last_id, has_more }`, \
                      newest first. Each video carries a `kvad` object with its \
                      settings, its finer progress and phase, what each part took, and \
                      links to the file and its poster frame once it is done, and to the \
                      picture it started from, if it did.",
        query: &[
            ("limit", false, "At most this many, 0 to 100; 20 when left out."),
            ("order", false, "`desc` (the default) or `asc`, by when each was asked for."),
            ("after", false, "Continue after this video's id."),
        ],
        body: None, produces: JSON, events: &[],
    },
    Endpoint {
        method: "get", path: "/v1/videos/{id}", tag: "Videos", access: Access::SignedIn,
        summary: "A video, and how far along it is",
        description: "`video_12` or `12`. `status` is `queued`, `in_progress`, \
                      `completed` or `failed`, and `progress` a whole percentage, \
                      weighted by what each part of a generation takes. Another \
                      account's video is a 404.",
        query: &[], body: None, produces: JSON, events: &[],
    },
    Endpoint {
        method: "delete", path: "/v1/videos/{id}", tag: "Videos", access: Access::SignedIn,
        summary: "Delete a video",
        description: "The file, its poster and its row. A video still being made stops \
                      at its next step.",
        query: &[], body: None, produces: JSON, events: &[],
    },
    Endpoint {
        method: "get", path: "/v1/videos/{id}/content", tag: "Videos", access: Access::SignedIn,
        summary: "A video's file",
        description: "The MP4, with HTTP Range requests answered so that a player can \
                      seek before it has the whole file. A 404 until the video is \
                      `completed`.",
        query: &[
            ("variant", false, "`video` (the default), or `thumbnail` for the middle frame as a \
                         PNG. OpenAI's thumbnail is a WebP, and there is no `spritesheet`. \
                         kvad's own: `preview`, a rough look while it is made, and `input`, \
                         the picture it started from, as it was sent, at any status."),
        ],
        body: None, produces: "video/mp4, or a picture", events: &[],
    },
    Endpoint {
        method: "get", path: "/v1/videos/{id}/events", tag: "Videos", access: Access::SignedIn,
        summary: "Follow a video until it ends",
        description: "kvad's own, beside OpenAI's polled shape: the video object as it \
                      stands, then again at every change — each step, the finish, a \
                      deletion — until it ends. A video that ended long ago is one event.",
        query: &[], body: None, produces: SSE,
        events: &[
            ("video.updated", "The video object, still queued or in progress."),
            ("video.completed", "The video object, done; the stream ends."),
            ("video.failed", "The video object, with its `error`; the stream ends."),
            ("video.deleted", "`{ id, deleted }`: somebody deleted it; the stream ends."),
        ],
    },

    // -- Speech -------------------------------------------------------------
    Endpoint {
        method: "post", path: "/v1/audio/speech", tag: "Speech", access: Access::SignedIn,
        summary: "Read a text aloud (OpenAI-compatible)",
        description: "OpenAI's request: `input`, the text, 4096 characters at most, and \
                      `model`, a text-to-speech model — `openbmb/VoxCPM2` — named as any \
                      other model is, and loaded if it is not in memory and fits. The \
                      answer is the recording, 48 kHz mono.\n\n\
                      The model has no named voices, so `voice` is left out or \
                      `default`, and OpenAI's names are refused. `instructions` \
                      describes the voice in words, in any language: `A gruff middle-aged \
                      woman, a shipwright, short of patience`. With nothing said, the \
                      model picks a voice, another for every seed. The same description \
                      is the same kind of voice each time and not the same person.\n\n\
                      kvad's own: `reference`, a recording of the voice to speak in, as a \
                      `data:` URL, up to 60 seconds and best at 5 to 15. That is how a \
                      voice stays the same from text to text. With `reference_text`, what \
                      is said in it word for word, the model goes on from the recording, \
                      which is the closest likeness; `instructions` cannot be given with \
                      it. Without it, `instructions` is the manner to speak in. A WAV is \
                      read as it is; anything else takes the server's `ffmpeg`. Use only a \
                      voice you have the right to use.\n\n\
                      `seed` makes the same recording again; `steps`, 10 unless given, is \
                      the diffusion steps for each 160 ms, and `guidance_scale`, 2 unless \
                      given, how hard they are pushed towards the text.\n\n\
                      `response_format` is `wav` (the default) or `pcm`, OpenAI's: 16-bit \
                      little-endian mono at 24 kHz. mp3, opus, aac and flac are refused, \
                      for want of an encoder, and so is any `speed` but 1. The response \
                      carries `x-kvad-seed`, and `x-kvad-finished`: `false` when the model \
                      did not end the text by itself, in four tries, and the recording is \
                      worth hearing before it is used. Nothing is kept. It runs on the \
                      GPU only.",
        query: &[],
        body: Some(Body {
            content_type: "application/json",
            description: "`{ input, model?, instructions?, reference?, reference_text?, seed?, \
                          steps?, guidance_scale?, response_format?, voice?, speed? }`",
        }),
        produces: "audio/wav, or audio/pcm",
        events: &[],
    },
    Endpoint {
        method: "post", path: "/v1/audio/transcriptions", tag: "Speech", access: Access::SignedIn,
        summary: "Write down what is said in a recording (OpenAI-compatible)",
        description: "OpenAI's form: `file`, the recording, and `model`, a Whisper — \
                      `openai/whisper-*`, the distilled ones, NbAiLab/nb-whisper-* — named \
                      as any other model is, and loaded if it is not in memory and fits. \
                      `language` (`no`, `en`; `auto` detects), `prompt`, `temperature` and \
                      `response_format`: `json` (the default), `text`, `srt`, `vtt` or \
                      `verbose_json`, with every segment's times. A WAV is read as it is; \
                      anything else (MP3, M4A, FLAC, OGG, a video's sound) takes the \
                      server's `ffmpeg`, `[videos] ffmpeg`. 200 MiB at most.\n\n\
                      `temperature` 0, or none, is greedy, and a 30-second window that \
                      fails — repeats itself, or is unsure of every word — is decoded \
                      again warmer; above 0 it is the only temperature tried.\n\n\
                      `timestamp_granularities[]=word`, with `verbose_json`, adds `words`, \
                      each `{word, start, end}`, beside the segments: timed by the \
                      decoder's cross-attention, at the cost of one more decoder pass \
                      over each window's text.\n\n\
                      `response_format=diarized_json`, OpenAI's, says who says what: \
                      `segments`, each `{type, id, start, end, text, speaker}`, speakers \
                      `A`, `B`, … in the order they are heard, and `text` a turn a paragraph, \
                      `A: …`. kvad's `diarize: true` does the same for every other \
                      format: `A: …` lines in `text`, `json` and `srt`, WebVTT's `<v A>` \
                      in `vtt`, and a `speaker` on each segment and word of \
                      `verbose_json`. The speakers are Nemotron-3-Diarization's, on the \
                      CPU, which tells up to eight people apart: `num_speakers` or \
                      `max_speakers` over eight is refused. With `stream`, the deltas have \
                      no speakers, and `transcript.text.done` has them, its `kvad.segments` \
                      each with a `speaker`.\n\n\
                      kvad's own: `seed`, and `timestamps`, on unless it is `false`, \
                      which decodes with timestamp tokens (`srt`, `vtt` and \
                      `verbose_json` always do). They change the words a Whisper writes, \
                      not only how they are laid out, and without them the text has no \
                      paragraphs: a blank line begins one wherever the speaker paused.\n\n\
                      `stream: true` answers with events, a delta as each 30 seconds is \
                      done. Nothing is kept: neither the recording nor its transcript. \
                      A Whisper runs on the CPU only, so a load names a cpu backend; with \
                      none named it is `cpu-f32`.",
        query: &[],
        body: Some(Body {
            content_type: "multipart/form-data",
            description: "`file` and `model?`, with `language?`, `prompt?`, `response_format?`, \
                          `temperature?`, `timestamp_granularities[]?`, `seed?`, `timestamps?`, \
                          `diarize?`, `num_speakers?`, `max_speakers?` and `stream?`.",
        }),
        produces: "application/json, text/plain, application/x-subrip, text/vtt, or text/event-stream",
        events: &[
            ("transcript.text.delta", "`{type, delta}` after each 30-second window, and under \
                                       `kvad` how far it has got (`done` and `total`, in seconds) \
                                       and the window's `segments`, each `{start, end, text}`, \
                                       and its `words` when they were asked for."),
            ("transcript.text.done", "`{type, text}`, the whole of it, and under `kvad` the \
                                      `language` and the recording's `duration`; the stream ends."),
            ("error", "`{error}`: it failed; the stream ends."),
        ],
    },
    Endpoint {
        method: "post", path: "/v1/audio/translations", tag: "Speech", access: Access::SignedIn,
        summary: "Write down a recording in English (OpenAI-compatible)",
        description: "As `/v1/audio/transcriptions`, in English whatever is spoken. \
                      `language` is taken here too, as the language the recording is in. \
                      A fine-tune may not have kept the task: NB-Whisper writes Norwegian \
                      when asked to translate, and English for `language=en` on the other \
                      endpoint.",
        query: &[],
        body: Some(Body {
            content_type: "multipart/form-data",
            description: "As `/v1/audio/transcriptions`.",
        }),
        produces: "application/json, text/plain, application/x-subrip, text/vtt, or text/event-stream",
        events: &[
            ("transcript.text.delta", "As `/v1/audio/transcriptions`."),
            ("transcript.text.done", "As `/v1/audio/transcriptions`."),
            ("error", "`{error}`: it failed; the stream ends."),
        ],
    },

    Endpoint {
        method: "get", path: "/v1/realtime", tag: "Speech", access: Access::SignedIn,
        summary: "Transcribe live, over a WebSocket (OpenAI Realtime, transcription only)",
        description: "Upgraded to a WebSocket: audio goes up as it is recorded, and words \
                      come down while somebody is speaking. OpenAI's Realtime events for a \
                      transcription session. In: `session.update`, `{session: {type: \
                      \"transcription\", audio: {input: {format: {type: \"audio/pcm\", rate}, \
                      transcription: {model, language, prompt}}}}}`, before the first audio; \
                      `input_audio_buffer.append`, `{audio}`, base64 of 16-bit little-endian \
                      mono PCM; and `input_audio_buffer.commit`, the end of a turn. The clean \
                      end is a commit, its `completed`, then the client's close.\n\n\
                      kvad's own: a binary frame is audio, the same PCM without the base64; \
                      the rate is 16 kHz unless the session names another (8 to 48 kHz, \
                      resampled); and a replaceable partial beside the settled deltas. About \
                      once a second the window is decoded again; a word is settled once two \
                      updates agree on it, and never changes after. An update still running \
                      when the next is due skips it: audio is never dropped. A session cookie \
                      needs an `Origin` that is this server.\n\n\
                      When the link drops, without a close, the session is held for 60 s, in \
                      memory only. Every piece of audio has a sample offset at the session's \
                      rate: `kvad: {offset}` on `input_audio_buffer.append`, and for binary \
                      frames a `kvad.input_audio_buffer.offset`, `{offset}`, before them; audio \
                      without one follows on. What the session has already is passed over, and \
                      audio after a gap is refused (`audio_gap`). A reconnect names the session \
                      (`resume`) and the `kvad.offset` of the last settled event it has \
                      (`offset`): it is the same session, every settled event from there on \
                      comes again with its `event_id`, and the client sends its audio on from \
                      the `kvad.offset` its `session.created` gives. A reconnect takes a session \
                      off a socket the server still thinks open. After the minute, or for \
                      another's session, `error` `session_not_found`: send the recording to \
                      `POST /v1/audio/transcriptions`. Nothing is kept beyond that.",
        query: &[
            ("intent", false, "`transcription`, the only kind of session there is."),
            ("model", false, "A Whisper, as `session.update` would name it; loaded if it fits."),
            ("resume", false, "A session to go on with, by the `session.id` its `session.created` \
                gave: held for 60 s after its socket went, for the account and device that began it."),
            ("offset", false, "With `resume`: the `kvad.offset` of the last settled event the \
                client has. Every settled event from that sample on is sent again; 0 by default."),
        ],
        body: None,
        produces: "a WebSocket of JSON events",
        events: &[
            ("session.created", "`{session}`, on connecting: its `id`, for a reconnect, and the \
                format and transcription it will use. On a reconnect, with `kvad: {resumed, offset, \
                item_id, transcript}`: the samples the server has, the item under way and its text \
                settled so far; the settled events from the `offset` asked for follow."),
            ("session.updated", "`{session}`, after a `session.update`."),
            ("conversation.item.input_audio_transcription.delta", "`{item_id, content_index, delta}`: \
                text settled, to be added to what came before; and under `kvad` how many seconds \
                the update had `heard`, as the sample `offset` too, and the `lag` behind the audio \
                received."),
            ("kvad.transcription.partial", "`{item_id, text, kvad}`: the guess at the words after \
                the settled ones. Each replaces the last."),
            ("kvad.transcription.speaker", "`{item_id, speaker, text, start, end}`, with \
                `session.kvad.speakers` true: a run of settled text one speaker said, `A`, `B`, … \
                by who was heard first, `start` and `end` in seconds since the session began. \
                Their `text`, joined, is the deltas again, up to a second or two behind them. Never \
                changes once sent (Nemotron-3-Diarization, up to eight speakers)."),
            ("input_audio_buffer.committed", "`{item_id, previous_item_id}`, after a commit."),
            ("conversation.item.input_audio_transcription.completed", "`{item_id, content_index, \
                transcript}`: the turn's whole text, and under `kvad` its `language`."),
            ("error", "`{error: {type, code, message}}`. A `server_error` or a refused model \
                ends the session; so does `session_not_found`, for a `resume` not held, and \
                `session_taken`, on the socket a reconnect took the session from. `audio_gap` \
                refuses audio placed past what the session has."),
        ],
    },

    // -- Playground ---------------------------------------------------------
    Endpoint {
        method: "post", path: "/api/playground/complete", tag: "Playground",
        access: Access::SignedIn,
        summary: "Continue a prompt, with no chat template",
        description: "The base-model view of a model, which for an instruct model is a \
                      different and more revealing thing than talking to it. `explain` \
                      asks for the candidates behind each token — the model's own \
                      probabilities over the whole vocabulary, and a flag saying \
                      whether top-k and top-p left each one in play.",
        query: &[],
        body: json_body("`{ prompt, temperature?, top_k?, top_p?, max_tokens?, seed?, \
                         explain?, fresh? }`. `explain` is 0 to 20 candidates a token; \
                         `fresh` (default true) drops the KV cache first, so the same \
                         prompt twice is genuinely twice."),
        produces: SSE,
        events: &[
            ("token", "`{ text }`, or `{ id, text, top[] }` when `explain` was asked for."),
            ("done", "Prompt and generated token counts, prefill and decode seconds."),
            ("error", "It stopped, and why."),
        ],
    },
    Endpoint {
        method: "post", path: "/api/playground/tokenize", tag: "Playground",
        access: Access::SignedIn,
        summary: "How the model used last splits a text",
        description: "Each token as the vocabulary entry (`Ġthe`, and all) and as the \
                      piece of your text it covers. The two disagree, and seeing how \
                      is most of the point.",
        query: &[], body: json_body("`{ text }`."), produces: JSON, events: &[],
    },

    // -- Training -----------------------------------------------------------
    Endpoint {
        method: "post", path: "/api/train", tag: "Training", access: Access::Admin,
        summary: "Start a training run",
        description: "Refused if one is already going: two runs would fight for the \
                      same cores and each take twice as long. Every check that can be \
                      made before an hour is committed — the dataset exists, the model \
                      to continue from has a token for every character in it — is made \
                      here rather than at step one.",
        query: &[],
        body: json_body("`{ dataset, name?, from?, size?, steps?, lr?, eval_every?, \
                         threads?, sample?, seed? }`."),
        produces: JSON, events: &[],
    },
    Endpoint {
        method: "get", path: "/api/train/options", tag: "Training", access: Access::Admin,
        summary: "What a run can be asked for",
        description: "Model sizes, models that can be continued, defaults, the core \
                      count, and whether a run is already going.",
        query: &[], body: None, produces: JSON, events: &[],
    },
    Endpoint {
        method: "post", path: "/api/tune", tag: "Training", access: Access::Admin,
        summary: "Train a LoRA for an image model",
        description: "On a dataset of captioned pictures, for SDXL or a fine-tune of it. \
                      The run is `kvad-gpu tune` in a process of its own, followed as any \
                      job is; its validation loss is a `metric`, and what it draws of \
                      each sample prompt at each measurement a `picture`. Refused before \
                      it starts for a picture with no caption, naming every one, and when \
                      the memory a run at that size was measured to take is not left: that \
                      memory is set aside for the run, and no model is loaded into it. The \
                      LoRA is written to the data directory's `loras/NAME.safetensors`.",
        query: &[],
        body: json_body("`{ dataset, name, model?, size?, rank?, steps?, lr?, eval_every?, \
                         seed?, caption?, samples?, sample_size?, sample_steps? }`."),
        produces: JSON, events: &[],
    },
    Endpoint {
        method: "get", path: "/api/tune/options", tag: "Training", access: Access::Admin,
        summary: "What a LoRA run can be asked for",
        description: "The models on this machine one can be trained for, the sizes and \
                      what each is set aside in memory, the defaults, what is left of the \
                      budget, and why not if this machine cannot train one.",
        query: &[], body: None, produces: JSON, events: &[],
    },
    Endpoint {
        method: "get", path: "/api/jobs", tag: "Jobs", access: Access::SignedIn,
        summary: "Everything long-running, newest first",
        description: "Downloads, training runs, evals and benchmarks in one history.",
        query: &[("limit", false, "1 to 500, default 50.")],
        body: None, produces: JSON, events: &[],
    },
    Endpoint {
        method: "get", path: "/api/jobs/{id}", tag: "Jobs", access: Access::SignedIn,
        summary: "One job, with its chart",
        description: "The row, plus the training metrics and samples belonging to it.",
        query: &[], body: None, produces: JSON, events: &[],
    },
    Endpoint {
        method: "delete", path: "/api/jobs/{id}", tag: "Jobs", access: Access::Admin,
        summary: "Ask a job to stop",
        description: "Advisory: a download finishes the file it is on and a training \
                      run stops at its next step. The row stays — a cancelled run is \
                      history, not an absence.",
        query: &[], body: None, produces: JSON, events: &[],
    },
    Endpoint {
        method: "get", path: "/api/jobs/{id}/events", tag: "Jobs", access: Access::SignedIn,
        summary: "Follow a job",
        description: "Everything that has happened, then everything that does. The \
                      subscription is taken before the history is read, so an update \
                      landing between the two is seen rather than lost — and may \
                      therefore be seen twice, which is why every update is keyed.",
        query: &[], body: None, produces: SSE,
        events: &[("update", "One of `status`, `download`, `metric`, `sample`, `picture`, \
                              `pace`, `progress`, `case`, `scored`, `timing`, or `ended`.")],
    },
    Endpoint {
        method: "get", path: "/api/jobs/{id}/pictures/{file}", tag: "Jobs", access: Access::SignedIn,
        summary: "A picture a LoRA run drew",
        description: "By the `file` a `picture` update names, which is the one the run \
                      wrote it to. Its `prompt` counts the run's sample prompts from 0, and \
                      step 0 is the model without the LoRA.",
        query: &[], body: None, produces: "image/png", events: &[],
    },

    // -- Datasets -----------------------------------------------------------
    Endpoint {
        method: "get", path: "/api/datasets", tag: "Datasets", access: Access::Admin,
        summary: "The texts and the pictures runs are trained on",
        description: "", query: &[], body: None, produces: JSON, events: &[],
    },
    Endpoint {
        method: "post", path: "/api/datasets", tag: "Datasets", access: Access::Admin,
        summary: "Upload a corpus",
        description: "The body is the text itself, not a multipart form: what is being \
                      sent is one file's contents and nothing else.",
        query: &[("name", true, "What to call it.")],
        body: Some(Body { content_type: "text/plain", description: "The corpus." }),
        produces: JSON, events: &[],
    },
    Endpoint {
        method: "post", path: "/api/datasets/crawl", tag: "Datasets", access: Access::Admin,
        summary: "Read a website into a corpus",
        description: "Starts a job — answers with it, rather than with the dataset, \
                      because this takes minutes and several hundred requests. Links are \
                      followed within the starting URL's directory by default (the whole \
                      host with `same_host`), `robots.txt` is obeyed, and the text and a \
                      manifest of every page read are written together.",
        query: &[],
        body: Some(Body {
            content_type: "application/json",
            description: "`{url, name, same_host?, max_pages?, max_bytes?, delay_ms?, \
                          drop_rare?}`.",
        }),
        produces: JSON, events: &[],
    },
    Endpoint {
        method: "get", path: "/api/datasets/{id}", tag: "Datasets", access: Access::Admin,
        summary: "A dataset, with the start of it",
        description: "", query: &[], body: None, produces: JSON, events: &[],
    },
    Endpoint {
        method: "delete", path: "/api/datasets/{id}", tag: "Datasets", access: Access::Admin,
        summary: "Delete a dataset",
        description: "", query: &[], body: None, produces: JSON, events: &[],
    },
    Endpoint {
        method: "post", path: "/api/datasets/pictures", tag: "Datasets", access: Access::Admin,
        summary: "Start a dataset of pictures",
        description: "Empty, or the one of that name if there is one: pictures and \
                      their captions are then put into it a file at a time.",
        query: &[("name", true, "What to call it.")],
        body: None, produces: JSON, events: &[],
    },
    Endpoint {
        method: "get", path: "/api/datasets/{id}/pictures", tag: "Datasets", access: Access::Admin,
        summary: "The pictures in a dataset, each with its caption",
        description: "", query: &[], body: None, produces: JSON, events: &[],
    },
    Endpoint {
        method: "put", path: "/api/datasets/{id}/files/{file}", tag: "Datasets", access: Access::Admin,
        summary: "Put a picture, or a caption, into a dataset",
        description: "The body is the file. A picture is a JPEG, PNG, WebP or BMP of at \
                      most 32 MB, named as one; its caption is the `.txt` of the same \
                      name. Either replaces one of the same name.",
        query: &[],
        body: Some(Body { content_type: "application/octet-stream", description: "The file." }),
        produces: JSON, events: &[],
    },
    Endpoint {
        method: "get", path: "/api/datasets/{id}/files/{file}", tag: "Datasets", access: Access::Admin,
        summary: "One file of a dataset of pictures",
        description: "", query: &[], body: None, produces: "image/*", events: &[],
    },
    Endpoint {
        method: "delete", path: "/api/datasets/{id}/files/{file}", tag: "Datasets", access: Access::Admin,
        summary: "Take a file out of a dataset",
        description: "A picture goes with its caption; a caption goes alone.",
        query: &[], body: None, produces: JSON, events: &[],
    },
    Endpoint {
        method: "get", path: "/api/datasets/{id}/check", tag: "Datasets", access: Access::Admin,
        summary: "Would this text fit that model's vocabulary",
        description: "A character tokeniser is fixed at first training, so a corpus \
                      with a character the model has no token for cannot continue it. \
                      This is the answer before committing to a run, and it names every \
                      missing character rather than the first.",
        query: &[("model", true, "A model trained here.")],
        body: None, produces: JSON, events: &[],
    },

    Endpoint {
        method: "get", path: "/api/datasets/{id}/search", tag: "Datasets", access: Access::Admin,
        summary: "Find the passages that bear on a question",
        description: "BM25 over the passages the dataset splits into, built when first asked \
                      and kept until the file changes. Each hit carries its heading, the page \
                      it came from when a crawl recorded one, and what each word of the \
                      question contributed to its score. `dataset` on a completion does the \
                      same search and puts the result in front of the model.",
        query: &[("q", true, "The question."), ("k", false, "How many passages (default 5).")],
        body: None, produces: JSON, events: &[],
    },

    // -- Evals --------------------------------------------------------------
    Endpoint {
        method: "get", path: "/api/evals/suites", tag: "Evals", access: Access::SignedIn,
        summary: "Saved prompt suites",
        description: "", query: &[], body: None, produces: JSON, events: &[],
    },
    Endpoint {
        method: "post", path: "/api/evals/suites", tag: "Evals", access: Access::Admin,
        summary: "Save a suite",
        description: "Checked when it is written rather than when it is run: a case \
                      with no expectation is a prompt, not a test.",
        query: &[],
        body: json_body("`{ name, cases: [{ prompt, expect, match? }] }`, where `match` \
                         is `contains` (the default) or `equals`."),
        produces: JSON, events: &[],
    },
    Endpoint {
        method: "patch", path: "/api/evals/suites/{id}", tag: "Evals", access: Access::Admin,
        summary: "Change a suite",
        description: "", query: &[],
        body: json_body("`{ name?, cases? }`."), produces: JSON, events: &[],
    },
    Endpoint {
        method: "delete", path: "/api/evals/suites/{id}", tag: "Evals", access: Access::Admin,
        summary: "Delete a suite",
        description: "", query: &[], body: None, produces: JSON, events: &[],
    },
    Endpoint {
        method: "post", path: "/api/evals/run", tag: "Evals", access: Access::Admin,
        summary: "Run a suite across variants",
        description: "A job. Cases decode greedily with a fixed seed, so a case that \
                      fails is a change in the model rather than a change in the dice.",
        query: &[],
        body: json_body("`{ suite, variants: [{ model, backend }], max_tokens?, seed? }`."),
        produces: JSON, events: &[],
    },
    Endpoint {
        method: "post", path: "/api/evals/perplexity", tag: "Evals", access: Access::Admin,
        summary: "Score held-out text",
        description: "A job. The exponential of the model's mean surprise per token, \
                      scored in windows; the first token of each window is not graded, \
                      because nothing precedes it.",
        query: &[],
        body: json_body("`{ dataset, variants: [{ model, backend }], window? }`."),
        produces: JSON, events: &[],
    },
    Endpoint {
        method: "get", path: "/api/evals/runs", tag: "Evals", access: Access::SignedIn,
        summary: "Eval runs, newest first",
        description: "", query: &[], body: None, produces: JSON, events: &[],
    },
    Endpoint {
        method: "get", path: "/api/evals/runs/{id}", tag: "Evals", access: Access::SignedIn,
        summary: "One run, with every verdict",
        description: "Per-case verdicts for a suite, per-variant scores for a \
                      perplexity run.",
        query: &[], body: None, produces: JSON, events: &[],
    },

    // -- Benchmarks ---------------------------------------------------------
    Endpoint {
        method: "post", path: "/api/bench/run", tag: "Benchmarks", access: Access::Admin,
        summary: "Measure variants against each other",
        description: "A job. Refused while a training run, an eval or another \
                      benchmark is going, because a measurement taken next to other \
                      work measures the other work. A round visits every variant once \
                      and a run is several rounds, so a machine that warms up shows as \
                      a trend rather than as a winner. Every timed generation starts \
                      from an empty KV cache.",
        query: &[],
        body: json_body("`{ variants: [{ model, backend }], prompt?, rounds?, tokens?, \
                         seed?, keep_text? }`."),
        produces: JSON, events: &[],
    },
    Endpoint {
        method: "get", path: "/api/bench/runs", tag: "Benchmarks", access: Access::SignedIn,
        summary: "Benchmark runs, newest first",
        description: "", query: &[], body: None, produces: JSON, events: &[],
    },
    Endpoint {
        method: "get", path: "/api/bench/runs/{id}", tag: "Benchmarks", access: Access::SignedIn,
        summary: "Every sample of a run, and the summary from them",
        description: "The summary is recomputed from the samples rather than read \
                      back, so a run still going has one too.",
        query: &[], body: None, produces: JSON, events: &[],
    },

    // -- Monitoring ---------------------------------------------------------
    Endpoint {
        method: "get", path: "/api/metrics", tag: "Monitoring", access: Access::SignedIn,
        summary: "What the machine is doing",
        description: "The models in memory, decode and time-to-first-token summaries, \
                      queue depth, resident memory, the KV cache against what it would \
                      cost at full context, and disk broken into what can be downloaded \
                      again and what cannot.",
        query: &[], body: None, produces: JSON, events: &[],
    },
    Endpoint {
        method: "get", path: "/api/metrics/requests", tag: "Monitoring", access: Access::SignedIn,
        summary: "Recent requests, and what each route costs",
        description: "Percentiles are taken from the samples themselves, sorted. There \
                      are few enough that an estimate would be a worse number for no \
                      saving.",
        query: &[("limit", false, "How many recent requests to return.")],
        body: None, produces: JSON, events: &[],
    },
    Endpoint {
        method: "get", path: "/api/metrics/log", tag: "Monitoring", access: Access::SignedIn,
        summary: "The server log tail",
        description: "Bounded, in memory, and gone on restart: a log that has to \
                      outlive the process belongs to whatever is running it.",
        query: &[("limit", false, "How many lines.")],
        body: None, produces: JSON, events: &[],
    },
    Endpoint {
        method: "get", path: "/api/metrics/usage", tag: "Monitoring", access: Access::SignedIn,
        summary: "Who has used the engine",
        description: "Per account, over the last `days`: how many generations, the \
                      prompt tokens they read and how many of those came out of a cache, \
                      the tokens they generated, and the time to a first token and to a \
                      whole reply as median, p95 and worst. The caller's own figures; an \
                      administrator is shown every account's. Chat completions only, and \
                      only since accounts were recorded with them.",
        query: &[("days", false, "How far back to look. 7 unless given, 365 at most.")],
        body: None, produces: JSON, events: &[],
    },

    Endpoint {
        method: "get", path: "/api/cluster", tag: "Monitoring", access: Access::Admin,
        summary: "This server's part in a cluster",
        description: "What `[cluster]` and `[worker]` in `kvad.toml` came to: the workers \
                      this server spreads a model too large for it over, what it places \
                      layers for, and whether it is itself a worker for other machines and \
                      on which port. Then every worker the local network says is there, \
                      found by asking, which takes a couple of seconds: its name, its id, \
                      its build and whether that is this one, and the addresses it can be \
                      reached on. And every model loaded across machines now: its \
                      stages, the machine and the link each is on, and the time each has \
                      taken, written and read, since the model was loaded.",
        query: &[("find", false, "`false` to leave the network unasked, for a caller that looks often. The workers found are then null.")],
        body: None, produces: JSON, events: &[],
    },

    // -- Accounts -----------------------------------------------------------
    Endpoint {
        method: "get", path: "/api/auth", tag: "Accounts", access: Access::Anyone,
        summary: "How to sign in here, and whether you already are",
        description: "The one route that has to answer a request with no credential at \
                      all. Says which mode is in force and whether the server is still \
                      waiting for its first account.",
        query: &[], body: None, produces: JSON, events: &[],
    },
    Endpoint {
        method: "post", path: "/api/auth/login", tag: "Accounts", access: Access::Anyone,
        summary: "Sign in",
        description: "Sets an `HttpOnly; SameSite=Lax` session cookie. Wrong password \
                      and unknown account are the same answer.",
        query: &[], body: json_body("`{ name, password }`."), produces: JSON, events: &[],
    },
    Endpoint {
        method: "post", path: "/api/auth/logout", tag: "Accounts", access: Access::SignedIn,
        summary: "Sign out",
        description: "Ends this session server-side, not just in the browser.",
        query: &[], body: None, produces: JSON, events: &[],
    },
    Endpoint {
        method: "post", path: "/api/auth/setup", tag: "Accounts", access: Access::Anyone,
        summary: "Create the first account",
        description: "Needs the one-time token printed to the terminal at first start, \
                      and works exactly once.",
        query: &[], body: json_body("`{ token, name, password }`."),
        produces: JSON, events: &[],
    },
    Endpoint {
        method: "get", path: "/api/auth/oidc/start", tag: "Accounts", access: Access::Anyone,
        summary: "Begin an OIDC sign-in",
        description: "Authorization code with PKCE. Redirects to the provider.",
        query: &[], body: None, produces: "redirect", events: &[],
    },
    Endpoint {
        method: "get", path: "/api/auth/oidc/callback", tag: "Accounts", access: Access::Anyone,
        summary: "Where the provider sends them back",
        description: "", query: &[
            ("code", true, "The authorization code."),
            ("state", true, "The value this server issued."),
        ], body: None, produces: "redirect", events: &[],
    },
    Endpoint {
        method: "post", path: "/api/auth/password", tag: "Accounts", access: Access::SignedIn,
        summary: "Change your password",
        description: "Ends every other session for that account, which is the point of \
                      changing it.",
        query: &[], body: json_body("`{ current, new }`."), produces: JSON, events: &[],
    },
    Endpoint {
        method: "get", path: "/api/users", tag: "Accounts", access: Access::Admin,
        summary: "Accounts on this server",
        description: "", query: &[], body: None, produces: JSON, events: &[],
    },
    Endpoint {
        method: "post", path: "/api/users", tag: "Accounts", access: Access::Admin,
        summary: "Create an account",
        description: "", query: &[],
        body: json_body("`{ name, password, role }`, where role is `admin` or `user`."),
        produces: JSON, events: &[],
    },
    Endpoint {
        method: "patch", path: "/api/users/{id}", tag: "Accounts", access: Access::Admin,
        summary: "Change an account's role or password",
        description: "", query: &[],
        body: json_body("`{ role?, password? }`."), produces: JSON, events: &[],
    },
    Endpoint {
        method: "delete", path: "/api/users/{id}", tag: "Accounts", access: Access::Admin,
        summary: "Delete an account",
        description: "Takes its sessions, keys and conversations with it. The last \
                      administrator cannot be deleted.",
        query: &[], body: None, produces: JSON, events: &[],
    },
    Endpoint {
        method: "get", path: "/api/sessions", tag: "Accounts", access: Access::SignedIn,
        summary: "Your sessions",
        description: "", query: &[], body: None, produces: JSON, events: &[],
    },
    Endpoint {
        method: "delete", path: "/api/sessions/{hash}", tag: "Accounts", access: Access::SignedIn,
        summary: "End a session",
        description: "By the hash the listing gives, because the token itself is never \
                      stored and never shown again.",
        query: &[], body: None, produces: JSON, events: &[],
    },
    Endpoint {
        method: "get", path: "/api/keys", tag: "Accounts", access: Access::SignedIn,
        summary: "Your API keys",
        description: "", query: &[], body: None, produces: JSON, events: &[],
    },
    Endpoint {
        method: "post", path: "/api/keys", tag: "Accounts", access: Access::SignedIn,
        summary: "Create an API key",
        description: "Shown once. Only its hash is kept, so a lost key is replaced \
                      rather than recovered.",
        query: &[], body: json_body("`{ name }`."), produces: JSON, events: &[],
    },
    Endpoint {
        method: "delete", path: "/api/keys/{id}", tag: "Accounts", access: Access::SignedIn,
        summary: "Revoke an API key",
        description: "", query: &[], body: None, produces: JSON, events: &[],
    },
    Endpoint {
        method: "get", path: "/api/remote", tag: "Accounts", access: Access::SignedIn,
        summary: "Whether this server can be reached through the tunnel",
        description: "`{ enabled, server, allowed }`: the `kvad://` name, and how many devices the tunnel lets in.",
        query: &[], body: None, produces: JSON, events: &[],
    },
    Endpoint {
        method: "post", path: "/api/remote/pair", tag: "Accounts", access: Access::SignedIn,
        summary: "Open a pairing slot for a device of yours",
        description: "A single-use link that lives ten minutes; `kvad remote join` with it pairs the device to your \
                      account. A device acts as `user` unless `admin` is asked, which only an administrator \
                      may. A paired device cannot open a slot unless it was paired with `admin`. \
                      `{ link, slot, server, expires_in, role }`, and with `qr` the link's QR code as SVG. \
                      Sent `no-store`: the link is as good as a password until it is used or expires.",
        query: &[], body: json_body("`{ admin, qr }`, both optional."), produces: JSON, events: &[],
    },
    Endpoint {
        method: "get", path: "/api/remote/pair/{slot}", tag: "Accounts", access: Access::SignedIn,
        summary: "Whether a pairing slot of yours is still open",
        description: "`{ open, expires_in }`; `{ open: false }` once its link is used, cancelled or expired, \
                      and for a slot that is another account's, unless you are an administrator.",
        query: &[], body: None, produces: JSON, events: &[],
    },
    Endpoint {
        method: "delete", path: "/api/remote/pair/{slot}", tag: "Accounts", access: Access::SignedIn,
        summary: "Cancel a pairing slot",
        description: "Its link stops working now. Your own slots, or any for an administrator.",
        query: &[], body: None, produces: JSON, events: &[],
    },
    Endpoint {
        method: "get", path: "/api/remote/voucher", tag: "Accounts", access: Access::SignedIn,
        summary: "A fresh relay voucher for the device asking",
        description: "`{ voucher, expires_in }`, for a request made with a paired device's key. A relay \
                      that serves this server lets the device through with it, for thirty days.",
        query: &[], body: None, produces: JSON, events: &[],
    },
    Endpoint {
        method: "get", path: "/api/devices", tag: "Accounts", access: Access::SignedIn,
        summary: "Your paired devices",
        description: "`?all=true` lists every account's, for an administrator.",
        query: &[], body: None, produces: JSON, events: &[],
    },
    Endpoint {
        method: "delete", path: "/api/devices/{id}", tag: "Accounts", access: Access::SignedIn,
        summary: "Unpair a device",
        description: "Revokes its key and closes its connection through the tunnel.",
        query: &[], body: None, produces: JSON, events: &[],
    },
];

impl Access {
    /// What OpenAPI's `security` says for this endpoint.
    ///
    /// An empty list means "no credential required"; anything else means one
    /// of the listed schemes. OpenAPI cannot express "and must be an
    /// administrator", so that is in the description, where a person will
    /// read it.
    fn security(self) -> serde_json::Value {
        match self {
            Access::Anyone => json!([{}]),
            _ => json!([{ "apiKey": [] }, { "session": [] }, { "basic": [] }]),
        }
    }

    fn label(self) -> &'static str {
        match self {
            Access::Anyone => "no credential required",
            Access::SignedIn => "any signed-in account",
            Access::Admin => "administrators only",
        }
    }
}

/// The OpenAPI document, built from [`ENDPOINTS`].
pub fn build() -> serde_json::Value {
    let mut paths = serde_json::Map::new();
    for e in ENDPOINTS {
        let entry = paths
            .entry(e.path.to_string())
            .or_insert_with(|| json!({}));
        let operation = operation(e);
        if let Some(obj) = entry.as_object_mut() {
            obj.insert(e.method.to_string(), operation);
        }
    }

    json!({
        "openapi": "3.1.0",
        "info": {
            "title": "kvad-serve",
            "version": env!("CARGO_PKG_VERSION"),
            "description": DESCRIPTION,
            "license": { "name": "MIT" },
        },
        "servers": [{ "url": "/", "description": "This server." }],
        "tags": TAGS.iter().map(|(name, about)| json!({
            "name": name, "description": about
        })).collect::<Vec<_>>(),
        "components": { "securitySchemes": {
            "apiKey": {
                "type": "http", "scheme": "bearer",
                "description": "An API key from `/api/keys`, as \
                                `Authorization: Bearer kvad_…`. Works in every auth \
                                mode, and is what `/v1` is meant to be called with.",
            },
            "session": {
                "type": "apiKey", "in": "cookie", "name": "kvad_session",
                "description": "The cookie `/api/auth/login` sets. Mutating requests \
                                authenticated this way are also checked for a matching \
                                `Origin`, which is the CSRF defence; a bearer token \
                                needs no such check because a browser will not attach \
                                one on its own.",
            },
            "basic": {
                "type": "http", "scheme": "basic",
                "description": "The same accounts over HTTP Basic, when the server is \
                                started in `basic` mode. For scripts and reverse \
                                proxies.",
            },
        }},
        "paths": paths,
    })
}

const DESCRIPTION: &str = "\
Two surfaces, kept apart on purpose.

`/v1/**` is OpenAI-compatible. It is shaped by somebody else's documentation and \
has to stay that way, which is the whole point of it: anything that already speaks \
to OpenAI speaks to this. This server's own web UI chats through it like any other \
client, so it is the path that gets exercised every day rather than the one that \
quietly rots.

`/api/**` is this server's own — models, jobs, evals, monitoring, accounts. It can \
change whenever the UI needs it to.

Request and response bodies are described in prose rather than as schemas. That is \
a deliberate line: a hand-written schema for forty-odd endpoints is a second copy of \
the handlers, and a second copy drifts. What is enumerated here — every path, method, \
parameter and stream — is checked against the router by a test.";

const TAGS: &[(&str, &str)] = &[
    ("Meta", "Is it up, and what is it."),
    ("Settings", "The server's own settings, and restarting to apply them."),
    ("Models", "What is on this machine, and what the engine holds."),
    ("Chat", "Generating, and the conversations kept around it."),
    ("Images", "Text to image, and the pictures kept afterwards."),
    ("Videos", "Text to video, as jobs that run on the server, and the videos kept afterwards."),
    ("Speech", "Speech to text, with a Whisper, and text to speech, with VoxCPM2."),
    ("Playground", "The model without the conversation: raw completion, the \
                    tokeniser, and the choice behind each token."),
    ("Training", "Starting runs on this machine's own cores."),
    ("Jobs", "Work that outlives the request that asked for it."),
    ("Datasets", "The text files runs are trained and scored on."),
    ("Evals", "Perplexity, and prompt suites as regression tests."),
    ("Benchmarks", "The measurement protocol: interleaved rounds, median and range."),
    ("Monitoring", "Requests, latencies and the log."),
    ("Accounts", "Signing in, users, sessions and API keys."),
];

fn operation(e: &Endpoint) -> serde_json::Value {
    let mut parameters: Vec<serde_json::Value> = path_params(e.path)
        .into_iter()
        .map(|name| {
            json!({
                "name": name, "in": "path", "required": true,
                "schema": { "type": "string" },
            })
        })
        .collect();
    parameters.extend(e.query.iter().map(|(name, required, about)| {
        json!({
            "name": name, "in": "query", "required": required,
            "description": about, "schema": { "type": "string" },
        })
    }));

    // The events a stream sends are documented where a person will look for
    // them — in the description — because OpenAPI has nowhere to put the
    // names of server-sent events.
    let mut description = format!("{}\n\nAccess: {}.", e.description.trim(), e.access.label());
    if !e.events.is_empty() {
        description.push_str("\n\nEvents:\n");
        for (name, about) in e.events {
            description.push_str(&format!("\n- `{name}` — {about}"));
        }
    }

    let mut operation = json!({
        "summary": e.summary,
        "description": description.trim(),
        "tags": [e.tag],
        "security": e.access.security(),
        "responses": {
            "200": { "description": "Success.",
                     "content": { e.produces: { "schema": { "type": "object" } } } },
            "4XX": { "description": "`{ \"error\": \"…\" }`, a sentence for a person to read.",
                     "content": { "application/json": { "schema": { "type": "object" } } } },
        },
    });
    if !parameters.is_empty() {
        operation["parameters"] = json!(parameters);
    }
    if let Some(body) = &e.body {
        operation["requestBody"] = json!({
            "required": true,
            "description": body.description,
            "content": { body.content_type: { "schema": { "type": "object" } } },
        });
    }
    operation
}

/// The `{name}` placeholders in a path, in order.
fn path_params(path: &str) -> Vec<&str> {
    path.split('{').skip(1).filter_map(|rest| rest.split('}').next()).collect()
}

pub async fn document(_: Identity) -> Result<Json<serde_json::Value>, Fail> {
    Ok(Json(build()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    /// Every file that calls `.route(`.
    ///
    /// Read as text at compile time rather than asked of the `Router`, which
    /// has no way to list what is in it. Scanning the source is cruder than
    /// asking, and it has the one property that matters: a route added to any
    /// of these files and not to `ENDPOINTS` fails this test, without anybody
    /// having to remember to register it in a third place.
    /// `openapi.rs` is deliberately not here — see the note at the top of this
    /// module — and it registers nothing, so there is nothing to miss.
    const SOURCES: &[(&str, &str)] = &[
        ("api.rs", include_str!("api.rs")),
        ("training.rs", include_str!("training.rs")),
        ("tuning.rs", include_str!("tuning.rs")),
        ("monitoring.rs", include_str!("monitoring.rs")),
        ("playground.rs", include_str!("playground.rs")),
        ("evals.rs", include_str!("evals.rs")),
        ("bench.rs", include_str!("bench.rs")),
        ("images.rs", include_str!("images.rs")),
        ("videos.rs", include_str!("videos.rs")),
        ("speech.rs", include_str!("speech.rs")),
        ("voice.rs", include_str!("voice.rs")),
        ("realtime.rs", include_str!("realtime.rs")),
        ("takes.rs", include_str!("takes.rs")),
        ("settings.rs", include_str!("settings.rs")),
        ("storage.rs", include_str!("storage.rs")),
        ("cluster.rs", include_str!("cluster.rs")),
    ];

    const METHODS: &[&str] = &["get", "post", "put", "patch", "delete"];

    /// Every `(method, path)` the router actually serves.
    fn routes_in_source() -> BTreeSet<(String, String)> {
        let mut found = BTreeSet::new();
        for (_, source) in SOURCES {
            let mut rest = *source;
            while let Some(at) = rest.find(".route(") {
                rest = &rest[at + ".route(".len()..];
                // The path may be on the next line — `rustfmt` wraps a
                // `.route(` whose handlers are long — so skip to the quote
                // rather than expecting it immediately.
                let Some(quote) = rest.find('"') else { break };
                rest = &rest[quote + 1..];
                let Some(end) = rest.find('"') else { break };
                let path = rest[..end].to_string();
                rest = &rest[end + 1..];

                // The handlers, up to the `)` that closes this `.route(` call.
                let mut depth = 1usize;
                let mut cut = rest.len();
                for (i, c) in rest.char_indices() {
                    match c {
                        '(' => depth += 1,
                        ')' => {
                            depth -= 1;
                            if depth == 0 {
                                cut = i;
                                break;
                            }
                        }
                        _ => {}
                    }
                }
                let handlers = &rest[..cut];
                for method in METHODS {
                    if mentions(handlers, method) {
                        found.insert((method.to_string(), path.clone()));
                    }
                }
                rest = &rest[cut..];
            }
        }
        found
    }

    /// Does this text call `method(`, as a name of its own?
    ///
    /// The preceding character has to be something other than a letter, a
    /// digit or an underscore, or `budget(` would read as `get(` and
    /// `delete_suite(` — which is a handler, not a method — would read as a
    /// `delete`.
    fn mentions(handlers: &str, method: &str) -> bool {
        let needle = format!("{method}(");
        let mut from = 0;
        while let Some(at) = handlers[from..].find(&needle) {
            let at = from + at;
            let before = handlers[..at].chars().next_back();
            if !before.is_some_and(|c| c.is_alphanumeric() || c == '_') {
                return true;
            }
            from = at + 1;
        }
        false
    }

    /// The document and the server have to be the same server.
    ///
    /// This is the whole reason the description is a table rather than prose
    /// in a Markdown file: a table can be compared to the thing it describes.
    #[test]
    fn the_document_and_the_router_describe_the_same_server() {
        let served = routes_in_source();
        let described: BTreeSet<(String, String)> =
            ENDPOINTS.iter().map(|e| (e.method.to_string(), e.path.to_string())).collect();

        let missing: Vec<_> = served.difference(&described).collect();
        assert!(
            missing.is_empty(),
            "these routes are served and not described in ENDPOINTS: {missing:#?}"
        );
        let invented: Vec<_> = described.difference(&served).collect();
        assert!(
            invented.is_empty(),
            "these routes are described and not served: {invented:#?}"
        );

        // And the scanner has to have found something, or an empty set would
        // match an empty set and this test would pass on a broken parse.
        assert!(served.len() > 40, "only found {} routes; the scanner is broken", served.len());
    }

    /// A method that reads as another method's name would make the check
    /// above pass on a mismatch, so the scanner's own rule is tested.
    #[test]
    fn the_scanner_tells_a_method_from_a_handler_that_ends_in_one() {
        assert!(mentions("get(health)", "get"));
        assert!(mentions("axum::routing::patch(update)", "patch"));
        assert!(mentions("get(a).delete(b)", "delete"));
        assert!(!mentions("post(budget)", "get"), "`budget(` read as `get(`");
        assert!(!mentions("post(delete_suite)", "delete"), "a handler read as a method");
        // And a handler whose name *is* a method still does not count as one.
        assert!(!mentions("post(crate::conversations::get)", "get"));
    }

    /// The generated document has to be a document: every described endpoint
    /// present, tagged with a tag that exists, and secured.
    #[test]
    fn the_generated_document_covers_every_endpoint() {
        let doc = build();
        let paths = doc["paths"].as_object().expect("no paths");
        let tags: BTreeSet<&str> = TAGS.iter().map(|(n, _)| *n).collect();

        let mut operations = 0;
        for e in ENDPOINTS {
            let operation = &paths[e.path][e.method];
            assert!(!operation.is_null(), "{} {} is missing", e.method, e.path);
            assert_eq!(operation["summary"], e.summary);
            assert!(tags.contains(e.tag), "unknown tag `{}`", e.tag);
            assert!(operation["security"].is_array());
            // The access rule is in the description, because OpenAPI has
            // nowhere to say "and must be an administrator".
            let described = operation["description"].as_str().unwrap_or("");
            assert!(described.contains(e.access.label()), "{} {}", e.method, e.path);
            operations += 1;
        }
        assert_eq!(operations, ENDPOINTS.len());

        // Path placeholders become parameters, or a generated client builds
        // URLs with braces in them.
        let one = &paths["/api/jobs/{id}"]["get"]["parameters"][0];
        assert_eq!(one["name"], "id");
        assert_eq!(one["in"], "path");
        assert_eq!(one["required"], true);

        // Streams say so, and say what they send.
        let load = &paths["/api/models/load"]["post"];
        assert!(load["responses"]["200"]["content"]["text/event-stream"].is_object());
        assert!(load["description"].as_str().unwrap().contains("`loaded`"));
    }

    /// Three routes answer someone with no credential, and there must be no
    /// fourth by accident.
    #[test]
    fn only_the_routes_that_have_to_be_open_are_open() {
        let open: Vec<&str> = ENDPOINTS
            .iter()
            .filter(|e| e.access == Access::Anyone)
            .map(|e| e.path)
            .collect();
        assert_eq!(
            open,
            [
                "/api/auth",
                "/api/auth/login",
                "/api/auth/setup",
                "/api/auth/oidc/start",
                "/api/auth/oidc/callback",
            ],
            "the set of unauthenticated routes changed"
        );
    }

    /// Every route has a command, or a written reason it has none.
    ///
    /// The same trick as the router test above, one step further out: a
    /// route added here and not to `kvad::client::COMMANDS` fails, so "the
    /// CLI can do everything the API can" is checked rather than remembered.
    /// The CLI's own tests take it the rest of the way, from its table to the
    /// requests its source actually makes.
    #[test]
    fn every_route_has_a_command_or_a_reason_it_has_none() {
        let described: BTreeSet<(String, String)> =
            ENDPOINTS.iter().map(|e| (e.method.to_string(), e.path.to_string())).collect();
        let covered: BTreeSet<(String, String)> = kvad::client::COMMANDS
            .iter()
            .chain(kvad::client::NOT_COMMANDS)
            .map(|(method, path, _)| (method.to_string(), path.to_string()))
            .collect();

        let missing: Vec<_> = described.difference(&covered).collect();
        assert!(
            missing.is_empty(),
            "these routes have no `kvad` command, and no reason in NOT_COMMANDS: {missing:#?}"
        );
        let invented: Vec<_> = covered.difference(&described).collect();
        assert!(
            invented.is_empty(),
            "the CLI's table names routes this server does not have: {invented:#?}"
        );
    }

    #[test]
    fn path_parameters_are_read_out_of_the_path() {
        assert_eq!(path_params("/api/jobs/{id}/events"), ["id"]);
        assert_eq!(path_params("/api/health"), Vec::<&str>::new());
        assert_eq!(path_params("/a/{x}/b/{y}"), ["x", "y"]);
    }
}
