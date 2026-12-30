interface Named {
  id: string;
  name: string;
}

/** The draft with `@name` added at its end, once. */
export function insertMention(draft: string, name: string): string {
  if (mentionsIn(draft, [{ id: name, name }]).length) return draft;
  const gap = draft && !/\s$/.test(draft) ? " " : "";
  return `${draft}${gap}@${name} `;
}

/** Who the words name with "@". The longest name wins, so "@Ann Lee" is not also "@Ann". */
export function mentionsIn(text: string, members: readonly Named[]): string[] {
  let rest = text.toLocaleLowerCase();
  const found = new Set<string>();
  for (const m of [...members].sort((a, b) => b.name.length - a.name.length)) {
    const needle = `@${m.name.toLocaleLowerCase()}`;
    let at = rest.indexOf(needle);
    while (at >= 0) {
      const next = rest[at + needle.length] ?? "";
      // a Latin name must end here; CJK text runs on without a space
      if (!(/[a-z0-9_]$/.test(needle) && /[a-z0-9_]/.test(next))) {
        found.add(m.id);
        rest = rest.slice(0, at) + " " + rest.slice(at + needle.length);
      }
      at = rest.indexOf(needle, at + 1);
    }
  }
  return members.filter((m) => found.has(m.id)).map((m) => m.id);
}
