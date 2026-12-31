import { localStore } from "./local-store.ts";
import { quickFind } from "./noteFind.ts";
import { forgetVersions, makeRoom } from "./noteHistory.ts";
import type { NoteProperty } from "./noteProps.ts";
import { noteLinks, relink } from "./noteText.ts";

/** The notes kept in this browser. A chat can read them through `noteStore` and the helpers below. */

export interface Note {
  id: string;
  folder: string | null;
  title: string;
  body: string;
  tags: string[];
  updated: number;
  /** Absent in notes stored before properties; read it through `propsOf`. */
  properties?: NoteProperty[];
}
export interface NoteFolder {
  id: string;
  name: string;
}
export interface Notebook {
  folders: NoteFolder[];
  notes: Note[];
}
/** What is open on the Notes page, so it comes back as it was left. */
export interface NoteDesk {
  open: string[];
  active: string | null;
  expanded: string[];
  /** Note ids, the last opened first. */
  recent?: string[];
  /** The panel beside a note: shut or not, what it shows, how far its graph reaches. */
  side?: { open: boolean; tab: "outline" | "graph"; far: number };
  propsOpen?: boolean;
}

/** Tabs that are not a note: an empty one, and the graph of all notes. */
export const EMPTY_TAB = "";
export const GRAPH_TAB = "graph";

const KEY = "yunshu.notes";

const isObject = (v: unknown): v is Record<string, unknown> =>
  typeof v === "object" && v !== null;
const strings = (v: unknown): v is string[] =>
  Array.isArray(v) && v.every((x) => typeof x === "string");

const isNotebook = (v: unknown): v is Notebook =>
  isObject(v) &&
  Array.isArray(v.folders) &&
  v.folders.every(
    (f) =>
      isObject(f) && typeof f.id === "string" && typeof f.name === "string",
  ) &&
  Array.isArray(v.notes) &&
  v.notes.every(
    (n) =>
      isObject(n) &&
      typeof n.id === "string" &&
      typeof n.title === "string" &&
      typeof n.body === "string" &&
      strings(n.tags),
  );

const isDesk = (v: unknown): v is NoteDesk =>
  isObject(v) && strings(v.open) && strings(v.expanded);

export const noteStore = localStore<Notebook>(
  KEY,
  { folders: [], notes: [] },
  isNotebook,
);
export const noteDesk = localStore<NoteDesk>(
  `${KEY}.desk`,
  { open: [], active: null, expanded: [] },
  isDesk,
);

/** Whether what is shown is what the browser holds: false when storage is full or refused. */
export function notesKept(): boolean {
  try {
    return localStorage.getItem(KEY) === JSON.stringify(noteStore.get());
  } catch {
    return false;
  }
}

/** Storage is full: old versions give way before an edit is left only in memory. */
function keep() {
  while (!notesKept() && makeRoom()) noteStore.set((book) => book);
}

export const newId = () =>
  Date.now().toString(36) + Math.random().toString(36).slice(2, 8);

export const noteByTitle = (notes: readonly Note[], title: string) => {
  const want = title.trim().toLowerCase();
  return notes.find((n) => n.title.trim().toLowerCase() === want);
};

/** `base`, or `base 2`, `base 3` ... so two notes are never linked by one name by accident. */
export function freeTitle(notes: readonly Note[], base: string): string {
  let title = base;
  for (let i = 2; noteByTitle(notes, title); i++) title = `${base} ${i}`;
  return title;
}

/** Notes whose title, text or tags hold every word of the query. */
export function findNotes(query: string, notes = noteStore.get().notes) {
  return query.trim() ? quickFind(query, notes).map((x) => x.note) : [];
}

/** Pairs of note ids joined by a `[[link]]`, each pair once per direction. */
export function noteEdges(notes: readonly Note[]): [string, string][] {
  const out: [string, string][] = [];
  for (const from of notes) {
    const seen = new Set<string>();
    for (const link of noteLinks(from.body)) {
      const to = noteByTitle(notes, link.title);
      if (to && to.id !== from.id && !seen.has(to.id)) {
        seen.add(to.id);
        out.push([from.id, to.id]);
      }
    }
  }
  return out;
}

export function backlinks(notes: readonly Note[], note: Note): Note[] {
  return notes.filter(
    (other) =>
      other.id !== note.id &&
      noteLinks(other.body).some(
        (link) => noteByTitle(notes, link.title)?.id === note.id,
      ),
  );
}

/**
 * Show a note or the graph: in the tab it already has, else in the tab in front, or in a new
 * one when asked, when the graph is in front, or when nothing is open.
 */
export function openNote(id: string, { newTab = false } = {}) {
  noteDesk.set((d) => {
    const at = d.active === null ? -1 : d.open.indexOf(d.active);
    const open = d.open.includes(id)
      ? d.open
      : at < 0 || d.active === GRAPH_TAB || (newTab && d.active !== EMPTY_TAB)
        ? [...d.open, id]
        : d.open.map((x, i) => (i === at ? id : x));
    const note = id !== EMPTY_TAB && id !== GRAPH_TAB;
    return {
      ...d,
      open,
      active: id,
      recent: note
        ? [id, ...(d.recent ?? []).filter((x) => x !== id)].slice(0, 12)
        : d.recent,
    };
  });
}

export function closeOthers(id: string) {
  noteDesk.set((d) => ({ ...d, open: [id], active: id }));
}

export function closeNote(id: string) {
  noteDesk.set((d) => {
    const at = d.open.indexOf(id);
    const open = d.open.filter((x) => x !== id);
    return {
      ...d,
      open,
      active:
        d.active === id
          ? (open[Math.min(at, open.length - 1)] ?? null)
          : d.active,
    };
  });
}

export function addNote(
  title: string,
  fields: Partial<Pick<Note, "folder" | "body" | "tags" | "properties">> = {},
): Note {
  const { folder = null, body = "", tags = [], properties } = fields;
  const note: Note = {
    id: newId(),
    folder,
    title,
    body,
    tags,
    updated: Date.now(),
    ...(properties?.length ? { properties } : {}),
  };
  noteStore.set((book) => ({ ...book, notes: [...book.notes, note] }));
  keep();
  return note;
}

export function changeNote(id: string, patch: Partial<Omit<Note, "id">>) {
  noteStore.set((book) => ({
    ...book,
    notes: book.notes.map((n) =>
      n.id === id ? { ...n, ...patch, updated: Date.now() } : n,
    ),
  }));
  keep();
}

/** After a rename, links that named the old title name the new one. */
export function followRename(id: string, from: string) {
  const { notes } = noteStore.get();
  const to = notes.find((n) => n.id === id)?.title.trim();
  if (!to || !from.trim() || to === from.trim()) return;
  // another note still answers to the old name: its links stay
  if (noteByTitle(notes, from)) return;
  noteStore.set((book) => ({
    ...book,
    notes: book.notes.map((n) => {
      const body = relink(n.body, from.trim(), to);
      return body === n.body ? n : { ...n, body, updated: Date.now() };
    }),
  }));
}

export function removeNote(id: string) {
  closeNote(id);
  noteStore.set((book) => ({
    ...book,
    notes: book.notes.filter((n) => n.id !== id),
  }));
  forgetVersions(id);
}

export function addFolder(name: string): NoteFolder {
  const folder = { id: newId(), name };
  noteStore.set((book) => ({ ...book, folders: [...book.folders, folder] }));
  noteDesk.set((d) => ({ ...d, expanded: [...d.expanded, folder.id] }));
  return folder;
}

export function renameFolder(id: string, name: string) {
  noteStore.set((book) => ({
    ...book,
    folders: book.folders.map((f) => (f.id === id ? { ...f, name } : f)),
  }));
}

/** The folder goes; its notes move to the top level. */
export function removeFolder(id: string) {
  noteStore.set((book) => ({
    folders: book.folders.filter((f) => f.id !== id),
    notes: book.notes.map((n) =>
      n.folder === id ? { ...n, folder: null } : n,
    ),
  }));
}
