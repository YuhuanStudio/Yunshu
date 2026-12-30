/** What was typed as a web address, or null: only http and https are opened. */
export function toAddress(typed: string): string | null {
  const text = typed.trim();
  if (!text || /\s/.test(text)) return null;
  const local = /^(localhost|127\.0\.0\.1|\[::1\])(?=[:/]|$)/i.test(text);
  const full = /^[a-z][a-z0-9+.-]*:(?!\d)/i.test(text)
    ? text
    : `${local ? "http" : "https"}://${text}`;
  try {
    const url = new URL(full);
    const http = url.protocol === "http:" || url.protocol === "https:";
    return http && (local || /[.:]/.test(url.hostname)) ? url.href : null;
  } catch {
    return null;
  }
}
