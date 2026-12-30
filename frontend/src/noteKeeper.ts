import { useEffect, useRef } from "react";
import {
  keepVersion,
  VERSION_GAP,
  versionOf,
  versionsOf,
  changed,
  type NoteVersion,
} from "./noteHistory.ts";
import { noteStore, type Note } from "./noteStore.ts";

/** How long the text must rest before it counts as settled. */
const SETTLE = 3000;

const current = (id: string) => noteStore.get().notes.find((n) => n.id === id);

/**
 * Keep versions of the open note: when its text has settled after a change (no more often than
 * every five minutes), and when the note or the page is left.
 */
export function useNoteVersions(note: Note | undefined) {
  const opened = useRef<NoteVersion | null>(null);
  const id = note?.id;
  const keep = useRef((noteId: string, gap: number) => {
    const now = current(noteId);
    const before = opened.current;
    if (!now || !before) return;
    const next = versionOf(now, Date.now());
    if (!changed(before, next)) return;
    // the first change of a note keeps what it said before it
    if (!versionsOf(noteId).length) keepVersion(noteId, before);
    keepVersion(noteId, next, gap);
  });
  useEffect(() => {
    if (!id) return;
    const now = current(id);
    opened.current = now ? versionOf(now, now.updated) : null;
    const leave = () => keep.current(id, 0);
    addEventListener("pagehide", leave);
    return () => {
      removeEventListener("pagehide", leave);
      leave();
    };
  }, [id]);
  useEffect(() => {
    if (!id) return;
    const timer = setTimeout(() => keep.current(id, VERSION_GAP), SETTLE);
    return () => clearTimeout(timer);
  }, [id, note?.title, note?.body, note?.tags, note?.properties]);
}
