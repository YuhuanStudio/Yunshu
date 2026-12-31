/** Words looked for in stored conversations, and the piece of a message that holds one. */

export type ChatHit = {
  id: string;
  title: string;
  /** Only when the name alone does not answer: the piece of the message, and which message it is. */
  snippet?: string;
  message?: number;
};

type Indexed = {
  id: string;
  title: string;
  name: string;
  said: { text: string; lower: string }[];
};

export const indexChats = (
  history: readonly {
    id: string;
    title: string;
    messages: readonly { content: string }[];
  }[],
): Indexed[] =>
  history.map((h) => ({
    id: h.id,
    title: h.title,
    name: h.title.toLowerCase(),
    said: h.messages.map((m) => ({
      text: m.content,
      lower: m.content.toLowerCase(),
    })),
  }));

/** One line around `at`: a few words before it, so that it shows without scrolling sideways. */
function piece(text: string, at: number) {
  const from = Math.max(0, at - 16);
  const cut = text
    .slice(from, at + 80)
    .replace(/\s+/g, " ")
    .trim();
  return `${from ? "…" : ""}${cut}${at + 80 < text.length ? "…" : ""}`;
}

/** Conversations whose name or words hold every word of the query, in the order given. */
export function searchChats(
  index: readonly Indexed[],
  query: string,
  limit = 8,
): ChatHit[] {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  const hits: ChatHit[] = [];
  if (!words.length) return hits;
  for (const c of index) {
    if (hits.length === limit) break;
    const unnamed = words.filter((w) => !c.name.includes(w));
    if (!unnamed.every((w) => c.said.some((s) => s.lower.includes(w))))
      continue;
    const hit: ChatHit = { id: c.id, title: c.title };
    if (unnamed.length) {
      const message = c.said.findIndex((s) => s.lower.includes(unnamed[0]!));
      const { text, lower } = c.said[message]!;
      hit.snippet = piece(text, lower.indexOf(unnamed[0]!));
      hit.message = message;
    }
    hits.push(hit);
  }
  return hits;
}
