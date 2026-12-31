/** A sent message handed back: as words to copy, or whole to the composer. */
import type { Attached, Mention } from "./attached.ts";

type Sent = {
  content: string;
  files?: Attached[];
  mentions?: Mention[];
};

/** The words as they were typed, every mention at its place as "@name". */
export const asTyped = (m: Sent) =>
  [...(m.mentions ?? [])]
    .reverse()
    .sort((a, b) => (b.at ?? 0) - (a.at ?? 0))
    .reduce((words, x) => {
      const at = Math.min(x.at ?? 0, words.length);
      return `${words.slice(0, at)}@${x.label}${words.slice(at)}`;
    }, m.content);

/**
 * What the composer held when `messages[i]` was sent. Files the send made itself (from a named note, skill or
 * earlier file, or a [[note]] in the words) are left out: sending again makes them again.
 */
export function composed(messages: readonly Sent[], i: number) {
  const m = messages[i]!;
  const mentions = m.mentions ?? [];
  const files = [...(m.files ?? [])];
  const takeOut = (made: (f: Attached) => boolean) => {
    for (let at = files.length - 1; at >= 0; at--)
      if (made(files[at]!)) return void files.splice(at, 1);
  };
  const note = (title: string) => (f: Attached) =>
    f.kind === "doc" && f.name === `${title.replace(/[/\\]/g, "-")}.md`;
  for (const x of mentions) {
    if (x.kind === "note" || x.kind === "skill") takeOut(note(x.label));
    else if (x.kind === "file") {
      const [row, at] = x.ref.split("/");
      const url = (messages as readonly (Sent & { id?: string })[]).find(
        (e) => e.id === row,
      )?.files?.[Number(at)]?.url;
      takeOut((f) => f.url === url);
    }
  }
  for (const [, title] of m.content.matchAll(/\[\[([^\]|#]+)[^\]]*\]\]/g))
    takeOut(note(title!.trim()));
  // a change asked of a picture from its menu: the picture goes back as what is being edited, not as a file
  const editing =
    !mentions.length && files.length === 1 && files[0]!.source
      ? { url: files[0]!.url, name: files[0]!.name }
      : null;
  return {
    words: m.content,
    mentions,
    files: editing ? [] : files,
    editing,
  };
}
