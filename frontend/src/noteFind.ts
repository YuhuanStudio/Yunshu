/** The matching used by the list's search and by quick open. */
interface Text {
  id: string;
  title: string;
  body: string;
  tags: readonly string[];
}

const wordsOf = (query: string) =>
  query.toLowerCase().split(/\s+/).filter(Boolean);

/** The line of the text the search found, to show under a title. */
export function hitLine(body: string, query: string) {
  const [word] = wordsOf(query);
  const line = word
    ? body.split("\n").find((l) => l.toLowerCase().includes(word))
    : undefined;
  return line?.replace(/^[#>\s-]+/, "") ?? "";
}

/**
 * Notes holding every word of the query, a title match before a match in the text. With no
 * query: the recently opened first, then the rest.
 */
export function quickFind<T extends Text>(
  query: string,
  notes: readonly T[],
  recent: readonly string[] = [],
): { note: T; line: string }[] {
  const words = wordsOf(query);
  const rank = (n: T) => {
    const at = recent.indexOf(n.id);
    return at < 0 ? recent.length : at;
  };
  const inTitle = (n: T) =>
    words.every((w) => n.title.toLowerCase().includes(w)) ? 0 : 1;
  return notes
    .filter((n) => {
      const text =
        `${n.title}\n${n.body}\n${n.tags.map((tag) => `#${tag}`).join(" ")}`.toLowerCase();
      return words.every((w) => text.includes(w));
    })
    .sort((a, b) => inTitle(a) - inTitle(b) || rank(a) - rank(b))
    .slice(0, 50)
    .map((note) => ({ note, line: hitLine(note.body, query) }));
}
