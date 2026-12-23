/** The part of a conversation a search found, as [before, match, after]; null when the title, which
 *  is shown anyway, holds every word, or when no message holds any. */
export function searchSnippet(
  title: string,
  messages: readonly { content: string }[],
  query: string,
): [string, string, string] | null {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  if (words.every((word) => title.toLowerCase().includes(word))) return null;
  for (const m of messages) {
    const text = m.content.replace(/\s+/g, " ");
    const lower = text.toLowerCase();
    for (const word of words) {
      const at = lower.indexOf(word);
      if (at < 0) continue;
      const from = Math.max(0, at - 24);
      const end = at + word.length;
      return [
        (from > 0 ? "…" : "") + text.slice(from, at),
        text.slice(at, end),
        text.slice(end, end + 80),
      ];
    }
  }
  return null;
}
