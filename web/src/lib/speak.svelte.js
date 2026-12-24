// Text to speech: a text, the voice to say it in, and the recordings made.
//
// The page talks to `/v1/audio/speech` as any OpenAI client does. The answer
// is the whole WAV, so there is no progress to show but the time gone by.
//
// The server keeps nothing and neither does this page: the recordings are in
// this tab until it is reloaded, and Save is how one is kept.

import { models } from "./models.svelte.js";
import { toasts } from "./toasts.svelte.js";
import { kept, keep } from "./kept.js";

/** `kvad::voice::MAX_TEXT`. */
export const MAX_TEXT = 4096;

/** The largest clip, which as base64 still fits the server's 32 MiB request
 *  (`voice::MAX_BODY`). A minute, the most it hears, is 11 MB of stereo WAV. */
const MAX_CLIP = 23 * 1024 * 1024;

/** The recordings held at once: ten seconds is a megabyte. */
const HELD = 30;

const dataUrl = (file) =>
  new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(r.result);
    r.onerror = () => reject(new Error(`The browser could not read ${file.name} (${r.error?.message}).`));
    r.readAsDataURL(file);
  });

class Speak {
  /** Which voice model: a repo id, or a resident's `repo@backend`. */
  #model = $state(kept("model.speak"));
  get model() {
    return this.#model;
  }
  set model(id) {
    this.#model = id;
    keep("model.speak", id);
  }
  text = $state("");
  /** The voice in words. */
  description = $state("");
  /** A recording of the voice, a `File`, and what is said in it. */
  clip = $state(null);
  transcript = $state("");

  running = $state(false);
  /** "loading" or "speaking" while running. */
  phase = $state(null);
  error = $state(null);
  startedAt = $state(null);
  /** The recordings made, newest first: `{ id, url, text, voice, took, finished }`. */
  made = $state([]);

  #controller = null;

  /** Voice models on this machine, in memory first. */
  get choices() {
    const here = models.residents
      .filter((r) => r.kind === "voice")
      .map((r) => ({ id: r.id, label: `${r.repo} · ${r.backend}`, resident: r }));
    const onDisk = models.all
      .filter((m) => m.kind === "voice" && m.runnable && !models.resident(m.id))
      .map((m) => ({ id: m.id, label: `${m.id} (not loaded)`, resident: null }));
    return [...here, ...onDisk];
  }

  get chosen() {
    return this.choices.find((c) => c.id === this.model) ?? this.choices[0] ?? null;
  }

  /** A clip with its transcript is gone on from as it is, and the server
   *  refuses a description beside it. */
  get continues() {
    return !!this.clip && !!this.transcript.trim();
  }

  choose(file) {
    if (!file) return;
    if (file.size > MAX_CLIP) {
      toasts.error(`${file.name} is ${(file.size / 2 ** 20).toFixed(0)} MiB, and at most 23 MiB is taken. A few seconds of clear speech is enough.`);
      return;
    }
    this.clip = file;
    // The old clip's words are not this one's.
    this.transcript = "";
  }

  async start() {
    const chosen = this.chosen;
    if (this.running || !chosen || !this.text.trim()) return;
    const controller = new AbortController();
    this.#controller = controller;
    this.running = true;
    this.error = null;
    this.startedAt = Date.now();
    const ask = { input: this.text, response_format: "wav" };
    if (!this.continues && this.description.trim()) ask.instructions = this.description.trim();
    const voice = [this.clip && `like ${this.clip.name}`, ask.instructions].filter(Boolean).join(", ") || "the model's own choice of voice";
    const clip = this.clip;
    if (this.continues) ask.reference_text = this.transcript.trim();
    try {
      // Loaded first where it is not, as the Transcribe page does, so that a
      // load shows as a load.
      ask.model = chosen.id;
      if (!chosen.resident) {
        this.phase = "loading";
        if (!(await models.load(chosen.id))) {
          this.error = `${chosen.id} did not load.`;
          return;
        }
        ask.model = models.residents.find((r) => r.kind === "voice" && r.repo === chosen.id)?.id ?? chosen.id;
        this.model = ask.model;
        controller.signal.throwIfAborted();
      }
      this.phase = "speaking";
      if (clip) ask.reference = await dataUrl(clip);
      const began = Date.now();
      const response = await fetch("/v1/audio/speech", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(ask),
        signal: controller.signal,
      });
      if (!response.ok) {
        let why = `${response.status} ${response.statusText}`;
        try {
          why = (await response.json())?.error ?? why;
        } catch {}
        throw new Error(`/v1/audio/speech failed: ${why}.`);
      }
      const url = URL.createObjectURL(await response.blob());
      const one = {
        id: began,
        url,
        text: ask.input.trim(),
        voice,
        took: (Date.now() - began) / 1000,
        finished: response.headers.get("x-kvad-finished") !== "false",
      };
      for (const old of this.made.slice(HELD - 1)) URL.revokeObjectURL(old.url);
      this.made = [one, ...this.made.slice(0, HELD - 1)];
    } catch (e) {
      if (e.name !== "AbortError") this.error = e.message;
    } finally {
      this.running = false;
      this.phase = null;
      this.#controller = null;
    }
  }

  /** Hang up, which stops the server after the patch it is on. */
  cancel() {
    this.#controller?.abort();
  }
}

export const speak = new Speak();

/** What a recording is saved as: its first words, `hei-dette-er-en.wav`. */
export function fileName(text) {
  const words = text.toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? [];
  return `${words.slice(0, 5).join("-").slice(0, 60) || "speech"}.wav`;
}
