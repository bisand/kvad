<script>
  // A short list of models to start with on a page that needs one: pull it
  // here, and once it has arrived the page's own model picker lists it.
  import { models, humanBytes } from "../models.svelte.js";
  import { SUGGESTED } from "../suggested.js";
  import { auth } from "../auth.svelte.js";

  /** `chat`, `image`, `video`, `speech` or `voice`. `open`: start unfolded. */
  let { kind, open = false } = $props();

  const onDisk = (repo) => models.all.some((m) => m.id === repo);

  // Its own state, set from `open` only when that flips: a plain `{open}` on
  // the element is put back on every render, so a click could not toggle it,
  // and every refresh of the listing re-runs this effect with the same answer.
  let unfolded = $state(false);
  let was;
  $effect(() => {
    const now = !!open;
    if (now !== was) unfolded = was = now;
  });
</script>

<!-- Pulling is an administrator's, so nobody else is offered it. -->
{#if auth.isAdmin}
<details class="collapse collapse-arrow rounded-box bg-base-200/40" bind:open={unfolded}>
  <summary class="collapse-title text-sm font-medium">Suggested models</summary>
  <div class="collapse-content">
    <ul class="flex flex-col gap-3">
      {#each SUGGESTED[kind] as s (s.repo)}
        {@const p = models.pulling(s.repo)}
        <li class="flex items-center gap-3">
          <div class="min-w-0 grow">
            <a
              class="link link-hover block truncate text-sm"
              href={`https://huggingface.co/${s.repo}`}
              target="_blank"
              rel="noreferrer">{s.repo}</a
            >
            <p class="text-xs opacity-60">
              {s.note}
              {#if s.gated}
                <span class="tooltip" data-tip="Needs an HF token, and the licence accepted on the model's page">
                  <span class="badge badge-xs badge-warning badge-soft">gated</span>
                </span>
              {/if}
            </p>
          </div>
          <span class="shrink-0 text-xs whitespace-nowrap opacity-60">{humanBytes(s.bytes)}</span>
          <div class="w-16 shrink-0 text-right">
            {#if onDisk(s.repo)}
              <span class="badge badge-sm badge-success badge-soft">here</span>
            {:else if p}
              {@const pct = p.total > 0 ? Math.round((100 * p.bytes) / p.total) : 0}
              <div
                class="radial-progress text-primary text-[0.6rem]"
                style={`--value:${pct}; --size:2rem; --thickness:3px`}
                role="progressbar"
                aria-valuenow={pct}
                aria-label={`Pulling ${s.repo}: ${p.message}`}
                title={p.message}
              >
                {pct}%
              </div>
            {:else}
              <button class="btn btn-sm" onclick={() => models.pull(s.repo)} disabled={!models.listing}>Pull</button>
            {/if}
          </div>
        </li>
      {/each}
    </ul>
  </div>
</details>
{/if}
