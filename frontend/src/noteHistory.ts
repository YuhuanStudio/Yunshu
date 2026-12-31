/**
 * Earlier versions of notes, kept in this browser apart from the notes themselves. They are the
 * first thing to go when storage is full: a note is never lost to keep its past.
 */
import { propsOf, type NoteProperty } from "./noteProps.ts";

export interface NoteVersion {
  at: number;
  title: string;
  body: string;
  tags: string[];
  properties: NoteProperty[];
}
export type History = Record<string, NoteVersion[]>;

export const VERSIONS_KEY = "yunshu.notes.versions";
export const MAX_VERSIONS = 30;
export const VERSION_GAP = 5 * 60_000;

export const versionOf = (
  note: {
    title: string;
    body: string;
    tags: readonly string[];
    properties?: unknown;
  },
  at: number,
): NoteVersion => ({
  at,
  title: note.title,
  body: note.body,
  tags: [...note.tags],
  properties: propsOf(note),
});

/** Whether two versions differ in more than blank space at the ends. */
export const changed = (a: NoteVersion, b: NoteVersion) =>
  a.title.trim() !== b.title.trim() ||
  a.body.trim() !== b.body.trim() ||
  JSON.stringify(a.tags) !== JSON.stringify(b.tags) ||
  JSON.stringify(a.properties) !== JSON.stringify(b.properties);

const empty = (v: NoteVersion) =>
  !v.body.trim() && !v.tags.length && !v.properties.length;

/** `list` (oldest first) with `next` added, if it says something new and `gap` has passed. */
export function addVersion(
  list: readonly NoteVersion[],
  next: NoteVersion,
  gap = 0,
): readonly NoteVersion[] {
  const last = list.at(-1);
  if (empty(next)) return list;
  if (last && (!changed(last, next) || next.at - last.at < gap)) return list;
  return [...list, next].slice(-MAX_VERSIONS);
}

/** Forget the oldest quarter of all versions, at least one. */
export function dropOldest(all: History): History {
  const times = Object.values(all)
    .flatMap((list) => list.map((v) => v.at))
    .sort((a, b) => a - b);
  if (!times.length) return {};
  let left = Math.ceil(times.length / 4);
  const cut = times[left - 1]!;
  const out: History = {};
  for (const [id, list] of Object.entries(all)) {
    const kept = list.filter(
      (v) => v.at > cut || (v.at === cut && left-- <= 0),
    );
    if (kept.length) out[id] = kept;
  }
  return out;
}

type Store = Pick<Storage, "getItem" | "setItem" | "removeItem">;
const browser = (): Store => localStorage;

const isVersion = (v: unknown): v is NoteVersion => {
  const x = v as NoteVersion | null;
  return (
    !!x &&
    typeof x.at === "number" &&
    typeof x.title === "string" &&
    typeof x.body === "string" &&
    Array.isArray(x.tags) &&
    Array.isArray(x.properties)
  );
};

export function readHistory(store: Store = browser()): History {
  try {
    const value: unknown = JSON.parse(store.getItem(VERSIONS_KEY) ?? "{}");
    const out: History = {};
    for (const [id, list] of Object.entries(value ?? {}))
      if (Array.isArray(list)) out[id] = list.filter(isVersion);
    return out;
  } catch {
    return {};
  }
}

/** Write, forgetting the oldest versions until it fits. False when nothing could be written. */
export function writeHistory(all: History, store: Store = browser()): boolean {
  for (let now = all; ; now = dropOldest(now)) {
    try {
      if (!Object.keys(now).length) {
        store.removeItem(VERSIONS_KEY);
        return !Object.keys(all).length;
      }
      store.setItem(VERSIONS_KEY, JSON.stringify(now));
      return true;
    } catch {
      if (!Object.keys(now).length) return false;
    }
  }
}

export const versionsOf = (id: string, store?: Store): NoteVersion[] =>
  readHistory(store)[id] ?? [];

export function keepVersion(
  id: string,
  next: NoteVersion,
  gap = 0,
  store: Store = browser(),
) {
  const all = readHistory(store);
  const list = all[id] ?? [];
  const added = addVersion(list, next, gap);
  if (added !== list) writeHistory({ ...all, [id]: [...added] }, store);
}

export function forgetVersions(id: string, store: Store = browser()) {
  const all = readHistory(store);
  if (!all[id]) return;
  delete all[id];
  writeHistory(all, store);
}

/** Give room back to the notes. False when there is no version left to forget. */
export function makeRoom(store: Store = browser()): boolean {
  const all = readHistory(store);
  if (!Object.keys(all).length) return false;
  writeHistory(dropOldest(all), store);
  return true;
}
