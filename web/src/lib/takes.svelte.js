// Takes kept on the server (`crates/serve/src/takes.rs`): what was said into
// the microphone or sent as a recording, its sound and what was written of
// it. The phone keeps the same ones, so a take made on either is on both.
//
// A take is named by the millisecond it began, the phone's own name for it.
// Its text and its recording go up apart: a transcript written again sends
// the text alone.

import { api } from "./api.js";
import { toasts } from "./toasts.svelte.js";

const JSON_HEADERS = { accept: "application/json", "content-type": "application/json" };

class Takes {
  /** Newest first, each with a `preview` of its text. */
  list = $state([]);
  loaded = $state(false);
  /** The take open on the page, whole, or null. */
  open = $state(null);

  async refresh() {
    try {
      this.list = await api("/api/takes");
      this.loaded = true;
    } catch (e) {
      toasts.error(e.message);
    }
  }

  async show(id) {
    try {
      this.open = await api(`/api/takes/${id}`);
    } catch (e) {
      toasts.error(e.message);
    }
  }

  audioUrl(take) {
    return take?.audio ? `/api/takes/${take.id}/audio` : null;
  }

  /** The recording, as a `File`, to be heard again. */
  async recording(take) {
    const r = await fetch(this.audioUrl(take));
    if (!r.ok) throw new Error(`The recording of this take could not be fetched (${r.status}).`);
    const blob = await r.blob();
    const when = new Date(take.started * 1000).toISOString().slice(0, 16).replace("T", " ");
    return new File([blob], `Take ${when}.${take.audio}`, { type: blob.type });
  }

  /**
   * Keep take `id`: `meta` as its fields, and `audio`, a Blob, as its
   * recording if one is given. Says so if it could not, and does not throw:
   * the text is still on the page to copy.
   */
  async save(id, meta, audio) {
    try {
      let take = await api(`/api/takes/${id}`, { method: "PUT", headers: JSON_HEADERS, body: JSON.stringify({ ...meta, updated: Date.now() }) });
      if (audio) {
        take = await api(`/api/takes/${id}/audio`, {
          method: "PUT",
          headers: { accept: "application/json", "content-type": audio.type || "application/octet-stream" },
          body: audio,
        });
      }
      if (this.open?.id === id) this.open = { ...this.open, ...take };
      this.refresh();
      return take;
    } catch (e) {
      toasts.error(`The take was not kept: ${e.message}`);
      return null;
    }
  }

  async remove(id) {
    try {
      await api(`/api/takes/${id}`, { method: "DELETE" });
      if (this.open?.id === id) this.open = null;
      this.list = this.list.filter((t) => t.id !== id);
    } catch (e) {
      toasts.error(e.message);
    }
  }
}

export const takes = new Takes();
