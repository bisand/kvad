// What is on this machine, and what the engines are holding.
//
// One store rather than each page fetching for itself: the Models page, the
// Chat page's header and the navbar all want the same answer, and three
// copies of it would disagree the moment one of them loaded something.

import { api, sse } from "./api.js";
import { toasts } from "./toasts.svelte.js";
import { kept, keep } from "./kept.js";

class Models {
  /** The last listing, or null before the first one arrives. */
  listing = $state(null);
  loading = $state(false);
  /** Set while a load or a pull is running: `{ what, message, bytes, total }`. */
  busy = $state(null);
  error = $state(null);

  async refresh() {
    this.loading = true;
    try {
      this.listing = await api("/api/models");
      this.error = null;
    } catch (e) {
      this.error = e.message;
    } finally {
      this.loading = false;
    }
  }

  /** Every model in memory, in the order they were loaded. */
  get residents() {
    return this.listing?.residents ?? [];
  }

  /** The language models in memory: what Chat and the Playground can use. */
  get chatResidents() {
    return this.residents.filter((r) => r.kind === "chat");
  }

  /** The image models in memory: what the Images page can use. */
  get imageResidents() {
    return this.residents.filter((r) => r.kind === "image");
  }

  /** The video models in memory: what the Videos page can use. */
  get videoResidents() {
    return this.residents.filter((r) => r.kind === "video");
  }

  /** The budget the models in memory share: `{ total, left, context }`. */
  get memory() {
    return this.listing?.memory ?? null;
  }

  /**
   * The id (`repo@backend`) of the model the Chat page talks to, when
   * somebody picked one. Null means the server's own choice.
   */
  #picked = $state(kept("model.chat"));
  get picked() {
    return this.#picked;
  }
  set picked(id) {
    this.#picked = id;
    keep("model.chat", id);
  }

  /**
   * The model a page that names none talks to: the one picked, while it is
   * still in memory, or else the one the server used last.
   */
  get loaded() {
    // Language models only: every page that asks this is one that talks,
    // and an image, video or speech model in memory is not somebody to talk
    // to.
    const residents = this.chatResidents;
    const picked = residents.find((r) => r.id === this.picked);
    if (picked) return picked;
    const last = this.listing?.loaded;
    if (!last || last.kind !== "chat") return residents.at(-1) ?? null;
    return residents.find((r) => r.repo === last.repo && r.backend === last.backend) ?? last;
  }

  /** Whether `repo` is in memory on any backend. */
  resident(repo) {
    return this.residents.some((r) => r.repo === repo);
  }

  /** Every model on this machine, downloaded and trained, in one list. */
  get all() {
    if (!this.listing) return [];
    return [...this.listing.trained, ...this.listing.downloaded];
  }

  /** Watch a load or a pull, keeping `busy` up to date as it goes. */
  async #watch(what, path, body, finished) {
    if (this.busy) {
      toasts.warning(`Already ${this.busy.what}. Wait for it to finish.`);
      return false;
    }
    this.busy = { what, message: "starting", bytes: 0, total: 0, machines: [] };
    let ok = false;
    try {
      await sse(path, body, {
        progress: (data) => {
          const p = JSON.parse(data);
          const machines = this.busy?.machines ?? [];
          if (p.kind === "machine") {
            // A model across several machines: each loads its own layers
            // at once, and has a row of its own. A line that says nothing
            // new about a download leaves the bar where it was.
            const was = machines.find((m) => m.machine === p.machine && m.layers[0] === p.layers[0]);
            const now = { ...was, ...p, message: p.message ?? p.file ?? was?.message ?? "" };
            this.busy = { ...this.busy, machines: was ? machines.map((m) => (m === was ? now : m)) : [...machines, now] };
          } else if (p.kind === "download") {
            this.busy = { what, message: p.file, bytes: p.bytes, total: p.total, machines };
          } else if (p.kind === "fetched") {
            this.busy = { what, message: `fetched ${p.file}`, bytes: 0, total: 0, machines };
          } else {
            this.busy = { what, message: p.message, bytes: 0, total: 0, machines };
          }
        },
        [finished]: (data) => {
          ok = true;
          this.busy = null;
        },
        error: (data) => {
          throw new Error(JSON.parse(data).error);
        },
      });
    } catch (e) {
      toasts.error(e.message);
    } finally {
      this.busy = null;
      await this.refresh();
    }
    return ok;
  }

  async load(repo, backend) {
    const ok = await this.#watch("loading", "/api/models/load", { repo, backend }, "loaded");
    if (ok) toasts.success(`Loaded ${repo}.`);
    return ok;
  }

  /**
   * The pulls running on the server, whoever started them:
   * `{ id, repo, message, file, bytes, total, files }`, where `bytes` and
   * `total` are the file now arriving's and `files` maps every file seen so
   * far to the bytes it has, for the sum. Several may run at once.
   */
  pulls = $state([]);

  /** The running pull of `repo`, if there is one. */
  pulling(repo) {
    return this.pulls.find((p) => p.repo === repo) ?? null;
  }

  /**
   * Pull a model. Since Phase 4 this is a job, not a stream: a checkpoint of
   * several gigabytes outlasts a browser tab, and a download that died
   * because somebody navigated away is a download that has to start again.
   * Closing this page now only stops the watching, and `resume` picks it up.
   */
  async pull(repo) {
    if (this.pulling(repo)) {
      toasts.warning(`${repo} is already being pulled.`);
      return false;
    }
    let job;
    try {
      job = await api("/api/models/pull", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ repo }),
      });
    } catch (e) {
      toasts.error(e.message);
      return false;
    }
    return this.#follow(job);
  }

  /**
   * Follow every pull the server is running that this page is not, as a page
   * that has just been opened, or reloaded halfway through a download, is.
   */
  async resume() {
    let jobs;
    try {
      jobs = await api("/api/jobs?limit=50");
    } catch {
      return; // Signed out, or the server is down: the page says which.
    }
    for (const job of jobs) {
      const running = job.state === "running" || job.state === "queued";
      if (job.kind === "pull" && running && !this.pulls.some((p) => p.id === job.id)) this.#follow(job);
    }
  }

  /** Watch pull `job` until it ends, keeping its entry in `pulls` current. */
  async #follow(job) {
    if (this.pulls.some((p) => p.id === job.id)) return false;
    const repo = job.params?.repo ?? job.label;
    this.pulls = [...this.pulls, { id: job.id, repo, message: "starting", file: null, bytes: 0, total: 0, files: {} }];
    const update = (change) => {
      this.pulls = this.pulls.map((p) => (p.id === job.id ? { ...p, ...change(p) } : p));
    };
    let ok = false;
    try {
      await sse(
        `/api/jobs/${job.id}/events`,
        undefined,
        {
          update: (data) => {
            const u = JSON.parse(data);
            if (u.kind === "download") {
              update((p) => ({ message: u.file, file: u.file, bytes: u.bytes, total: u.total, files: { ...p.files, [u.file]: u.bytes } }));
            } else if (u.kind === "status") {
              // A line between files: the bar stays where the last file left it.
              update(() => ({ message: u.message }));
            } else if (u.kind === "ended") {
              ok = u.state === "done";
              if (!ok && u.error) throw new Error(u.error);
            }
          },
        },
        undefined,
        "GET",
      );
    } catch (e) {
      toasts.error(e.message);
    } finally {
      this.pulls = this.pulls.filter((p) => p.id !== job.id);
      await this.refresh();
    }
    if (ok) toasts.success(`Pulled ${repo}.`);
    return ok;
  }

  /** Unload one model in memory by its id, or every one with none. */
  async unload(id = null) {
    try {
      const { unloaded } = await api("/api/models/unload", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ id }),
      });
      toasts.info(unloaded.length ? `Unloaded ${unloaded.join(", ")}.` : "Nothing was loaded.");
    } catch (e) {
      toasts.error(e.message);
    }
    await this.refresh();
  }

  async setActive(repo) {
    try {
      await api("/api/models/active", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ repo }),
      });
      toasts.info(repo ? `${repo} is the default model.` : "No default model.");
    } catch (e) {
      toasts.error(e.message);
    }
    await this.refresh();
  }

  async remove(id) {
    try {
      await api(`/api/models?id=${encodeURIComponent(id)}`, { method: "DELETE" });
      toasts.success(`Deleted ${id}.`);
    } catch (e) {
      toasts.error(e.message);
    }
    await this.refresh();
  }

  /** One row of the quantised-weights table: this model at this precision. */
  async forgetQuantised(repo, precision) {
    const where = `repo=${encodeURIComponent(repo)}&precision=${encodeURIComponent(precision)}`;
    try {
      await api(`/api/qcache?${where}`, { method: "DELETE" });
      toasts.info(`Threw away the ${precision} weights for ${repo}.`);
    } catch (e) {
      toasts.error(e.message);
    }
    await this.refresh();
  }

  async search(query, kind = "text") {
    return await api(`/api/models/search?q=${encodeURIComponent(query)}&kind=${kind}`);
  }
}

export const models = new Models();

/** Bytes as something to read: "1.5 GB". Mirrors `hub::human_bytes`. */
export function humanBytes(b) {
  if (b == null) return "—";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let v = b;
  let u = 0;
  while (v >= 1024 && u < units.length - 1) {
    v /= 1024;
    u += 1;
  }
  return u === 0 ? `${b} B` : `${v.toFixed(1)} ${units[u]}`;
}
