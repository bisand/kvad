<script>
  // Text to speech: a text in, a recording of it out, in a voice described
  // in words or taken from a recording.
  import { speak, fileName, MAX_TEXT } from "../lib/speak.svelte.js";
  import { models, humanBytes } from "../lib/models.svelte.js";
  import Suggested from "../lib/components/Suggested.svelte";
  import { navigate } from "../lib/router.svelte.js";
  import Icon from "../lib/components/Icon.svelte";

  const WARN = "M12 9v4M12 17h.01M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z";
  const FILE = "M9 18V5l12-2v13M9 18a3 3 0 1 1-6 0 3 3 0 0 1 6 0zM21 16a3 3 0 1 1-6 0 3 3 0 0 1 6 0z";
  const DOWNLOAD = "M12 3v12M7 10l5 5 5-5M5 21h14";

  $effect(() => {
    models.refresh();
  });

  let now = $state(Date.now());
  $effect(() => {
    const tick = setInterval(() => (now = Date.now()), 500);
    return () => clearInterval(tick);
  });

  const s = $derived(speak);
  let dragging = $state(false);

  function dropped(e) {
    e.preventDefault();
    dragging = false;
    if (!s.running) s.choose(e.dataTransfer?.files?.[0]);
  }

  const where = $derived(
    s.phase === "loading"
      ? `Loading ${s.chosen?.id}${models.busy ? ` — ${models.busy.message}` : ""}`
      : `Speaking · ${Math.max(0, (now - s.startedAt) / 1000).toFixed(0)} s`,
  );
</script>

<div class="flex flex-col gap-6">
  {#if models.listing && s.choices.length === 0}
    <div role="alert" class="alert">
      <Icon path={WARN} />
      <span>
        There is no text-to-speech model on this machine that it can run. Pull the one suggested below, or see
        the <a href="/models" class="link" onclick={(e) => navigate(e, "/models")}>Models page</a>. It needs a GPU.
      </span>
    </div>
  {/if}
  <Suggested kind="voice" open={models.listing && s.choices.length === 0} />

  <div class="grid grid-cols-1 gap-6 lg:grid-cols-[minmax(0,2fr)_minmax(0,3fr)]">
    <!-- What to say, and in what voice. -->
    <section class="flex flex-col gap-3">
      <label class="flex flex-col gap-1">
        <span class="text-sm opacity-70">Model</span>
        <select class="select w-full" bind:value={() => s.chosen?.id, (id) => (s.model = id)} disabled={s.running}>
          {#each s.choices as c (c.id)}
            <option value={c.id}>{c.label}</option>
          {/each}
        </select>
      </label>

      <label class="flex flex-col gap-1">
        <span class="text-sm opacity-70">Text</span>
        <textarea
          class="textarea h-32 w-full"
          bind:value={s.text}
          maxlength={MAX_TEXT}
          disabled={s.running}
          placeholder="What to say, in Norwegian, English or another language"
        ></textarea>
        <span class="text-xs opacity-60">
          A line or a paragraph at a time is safest: a long text can lose a sentence without saying so.
        </span>
      </label>

      <label class="flex flex-col gap-1">
        <span class="text-sm opacity-70">Voice</span>
        <textarea
          class="textarea h-16 w-full"
          bind:value={s.description}
          disabled={s.running || s.continues}
          placeholder="Optional: an old fisherman, calm and hoarse"
        ></textarea>
        <span class="text-xs opacity-60">
          {#if s.continues}
            Not used: with what is said in the recording filled in, the voice goes on from it as it is.
          {:else}
            In words. The same description gives a similar voice each time, not the same one.
          {/if}
        </span>
      </label>

      <label
        class="rounded-box border-base-content/20 flex cursor-pointer flex-col items-center gap-2 border-2 border-dashed p-4 text-center transition-colors"
        class:bg-base-200={dragging}
        class:border-primary={dragging}
        ondragover={(e) => {
          e.preventDefault();
          dragging = true;
        }}
        ondragleave={() => (dragging = false)}
        ondrop={dropped}
      >
        <Icon path={FILE} size={24} class="opacity-60" />
        {#if s.clip}
          <span class="font-medium break-all">{s.clip.name}</span>
          <span class="text-xs opacity-60">{humanBytes(s.clip.size)} · drop another or click to change it</span>
        {:else}
          <span>Optional: a recording of the voice to speak in</span>
          <span class="text-xs opacity-60">A few seconds of clear speech, at most a minute. Use only a voice you have the right to use.</span>
        {/if}
        <input
          type="file"
          accept="audio/*,video/*"
          class="hidden"
          disabled={s.running}
          onchange={(e) => {
            s.choose(e.currentTarget.files?.[0]);
            e.currentTarget.value = "";
          }}
        />
      </label>

      {#if s.clip}
        <label class="flex flex-col gap-1">
          <span class="text-sm opacity-70">What is said in the recording</span>
          <textarea
            class="textarea h-16 w-full"
            bind:value={s.transcript}
            maxlength={MAX_TEXT}
            disabled={s.running}
            placeholder="Optional, word for word: gives the closest likeness"
          ></textarea>
        </label>
        <button class="btn btn-sm w-fit" onclick={() => (s.clip = null)} disabled={s.running}>Remove the recording</button>
      {/if}

      <div class="flex items-center gap-2">
        <button class="btn btn-primary" onclick={() => s.start()} disabled={s.running || !s.chosen || !s.text.trim()}>
          {#if s.running}<span class="loading loading-spinner loading-xs"></span>{/if}
          Speak
        </button>
        {#if s.running}
          <button class="btn" onclick={() => s.cancel()}>Cancel</button>
        {/if}
      </div>
    </section>

    <!-- What was made. -->
    <section class="bg-base-200 rounded-box flex min-h-80 flex-col gap-3 p-4">
      {#if s.running}
        <p class="text-sm opacity-70" role="status">{where}</p>
      {:else if s.error}
        <div role="alert" class="alert alert-error alert-soft">
          <Icon path={WARN} />
          <span>{s.error}</span>
        </div>
      {/if}

      {#each s.made as m (m.id)}
        <article class="rounded-box bg-base-100 flex flex-col gap-2 p-3">
          <p class="line-clamp-3 text-sm">{m.text}</p>
          <audio controls class="w-full" src={m.url} aria-label={m.text}></audio>
          {#if !m.finished}
            <p class="text-warning text-xs">The model never came to an end by itself, so listen to all of it before you use it.</p>
          {/if}
          <div class="flex items-center gap-2">
            <span class="min-w-0 grow truncate text-xs opacity-60" title={m.voice}>{m.voice} · made in {m.took.toFixed(1)} s</span>
            <a class="btn btn-sm" href={m.url} download={fileName(m.text)}>
              <Icon path={DOWNLOAD} size={14} /> Save
            </a>
          </div>
        </article>
      {:else}
        {#if !s.running && !s.error}
          <p class="m-auto text-sm opacity-60">The recordings appear here, to play and to save.</p>
        {/if}
      {/each}
      {#if s.made.length}
        <p class="mt-auto pt-2 text-xs opacity-60">Kept in this tab only: save the ones you want before you reload or close it.</p>
      {/if}
    </section>
  </div>
</div>
