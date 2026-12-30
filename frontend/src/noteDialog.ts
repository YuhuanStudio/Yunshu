import { localStore } from "./local-store.ts";

/** Which of the page's dialogs is up, so any menu can ask for one. */
export type NoteAsk =
  | { kind: "history"; id: string }
  | { kind: "move"; id: string }
  | { kind: "rename"; id: string }
  | { kind: "renameFolder"; id: string }
  | { kind: "newFolder" }
  | null;

let value: NoteAsk = null;
const listeners = new Set<() => void>();

export const noteDialog: ReturnType<typeof localStore<NoteAsk>> = {
  get: () => value,
  set: (next) => {
    value = typeof next === "function" ? next(value) : next;
    listeners.forEach((fn) => fn());
  },
  subscribe: (fn) => {
    listeners.add(fn);
    return () => void listeners.delete(fn);
  },
};
