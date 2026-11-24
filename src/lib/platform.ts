const isMac = typeof navigator !== "undefined" && /Mac|iPhone|iPad/i.test(navigator.platform || navigator.userAgent);

/** Primary modifier glyph for the current OS. */
export const MOD = isMac ? "⌘" : "Ctrl ";
export const MOD_KEY = isMac ? "⌘" : "Ctrl";

export const prefersReducedMotion = () =>
  typeof window !== "undefined" && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

/** Tiny, defensive localStorage wrapper — preferences must never break the app. */
export function loadPref<T>(key: string, valid: (v: unknown) => v is T, fallback: T): T {
  try {
    const raw = window.localStorage.getItem(`audio-polish.${key}`);
    if (raw == null) return fallback;
    const v: unknown = JSON.parse(raw);
    return valid(v) ? v : fallback;
  } catch {
    return fallback;
  }
}
export function savePref(key: string, value: unknown) {
  try {
    window.localStorage.setItem(`audio-polish.${key}`, JSON.stringify(value));
  } catch {
    /* storage unavailable — ignore */
  }
}
