// What a page remembers between visits, in this browser's localStorage, as
// theme.svelte.js remembers the theme. Storage that is off (private browsing)
// remembers nothing, and the page falls back as it did before.

export function kept(key) {
  try {
    return localStorage.getItem(`kvad.${key}`);
  } catch {
    return null;
  }
}

export function keep(key, value) {
  try {
    if (value == null) localStorage.removeItem(`kvad.${key}`);
    else localStorage.setItem(`kvad.${key}`, value);
  } catch {}
}
