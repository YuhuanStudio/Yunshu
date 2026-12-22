/**
 * Keeps one tab's Playground library and the stored one together. What the tab changed stays pending until a
 * write is known to have worked (and is retried); while it has not, a copy goes to localStorage and is merged
 * back at the next start. Loaded after the page, so none of it is in the Playground's first load.
 */
import {
  readStoredLibrary,
  writeLibraryChanges,
  type Fork,
} from "./library-store.ts";
import {
  diffLibrary,
  libraryKey,
  parseLibrary,
  type HistoryEntry,
  type Library,
  type Preset,
} from "./playground-library.ts";

export interface SyncEvents {
  /** The stored library (with anything not yet stored laid over it). */
  show: (library: Library) => void;
  /** False while a change is not stored. */
  stored: (ok: boolean) => void;
  /** The conversation `from` was changed elsewhere too; this tab's version now lives in `entry`. */
  forked: (fork: Fork) => void;
}
const RETRY_MS = 5000;

const readLocal = (key: string): Library => {
  try {
    return parseLibrary(localStorage.getItem(key));
  } catch {
    return { presets: [], history: [] };
  }
};

/** Union by id; of two conversations with one id the newer `at` wins. */
export function mergeNewer(stored: Library, other: Library): Library {
  const history = new Map(stored.history.map((h) => [h.id, h]));
  for (const h of other.history) {
    const there = history.get(h.id);
    if (!there || h.at > there.at) history.set(h.id, h);
  }
  const have = new Set(stored.presets.map((p) => p.id));
  return {
    presets: [...stored.presets, ...other.presets.filter((p) => !have.has(p.id))],
    history: [...history.values()].sort((a, b) => b.at - a.at),
  };
}

export function librarySync(baseUrl: string, events: SyncEvents) {
  const backupKey = `${libraryKey(baseUrl)}:unsaved`;
  const put = new Map<string, HistoryEntry>(),
    del = new Set<string>(),
    putPreset = new Map<string, Preset>(),
    delPreset = new Set<string>();
  // the stored version each open conversation is built on, and the ones this tab is writing
  const seen = new Map<string, number>(),
    chats = new Set<string>();
  let closed = false,
    retry: ReturnType<typeof setTimeout> | undefined,
    mine: Library = { presets: [], history: [] };
  const channel =
    typeof BroadcastChannel === "undefined"
      ? null
      : new BroadcastChannel(`yunshu-playground:${baseUrl}`);

  const dirty = () =>
    put.size + del.size + putPreset.size + delPreset.size > 0;
  /** What is stored, with this tab's unstored changes over it. */
  const overlay = (stored: Library): Library => {
    const history = new Map(stored.history.map((h) => [h.id, h]));
    for (const id of del) history.delete(id);
    for (const [id, h] of put) history.set(id, h);
    const presets = stored.presets.filter(
      (p) => !delPreset.has(p.id) && !putPreset.has(p.id),
    );
    return {
      presets: [...putPreset.values(), ...presets],
      history: [...history.values()].sort((a, b) => b.at - a.at),
    };
  };
  const show = (library: Library) => {
    mine = library;
    if (!closed) events.show(library);
  };
  const refresh = async () => {
    const stored = await readStoredLibrary(baseUrl);
    if (stored) show(overlay(stored));
  };

  let queue: Promise<unknown> = Promise.resolve();
  const enqueue = (job: () => Promise<unknown>) =>
    (queue = queue.then(job).catch(() => undefined));

  async function flush() {
    clearTimeout(retry);
    if (!dirty()) return;
    const batch = {
      putHistory: [...put.values()],
      deleteHistory: [...del],
      putPresets: [...putPreset.values()],
      deletePresets: [...delPreset],
    };
    const forks = await writeLibraryChanges(baseUrl, batch, seen);
    if (!forks) {
      try {
        localStorage.setItem(backupKey, JSON.stringify(mine));
      } catch {
        /* the page says the change is not stored either way */
      }
      events.stored(false);
      if (!closed) retry = setTimeout(() => void enqueue(flush), RETRY_MS);
      return;
    }
    // only what went out is done; anything changed meanwhile is still pending
    for (const h of batch.putHistory) {
      if (put.get(h.id) === h) put.delete(h.id);
      if (chats.has(h.id)) seen.set(h.id, h.at);
    }
    for (const id of batch.deleteHistory) del.delete(id);
    for (const p of batch.putPresets)
      if (putPreset.get(p.id) === p) putPreset.delete(p.id);
    for (const id of batch.deletePresets) delPreset.delete(id);
    for (const { from, entry } of forks) {
      const later = put.get(from);
      put.delete(from);
      if (later) put.set(entry.id, { ...later, id: entry.id });
      seen.delete(from);
      chats.delete(from);
      chats.add(entry.id);
      seen.set(entry.id, entry.at);
      if (!closed) events.forked({ from, entry });
    }
    try {
      localStorage.removeItem(backupKey);
      localStorage.removeItem(libraryKey(baseUrl));
    } catch {
      /* nothing to remove */
    }
    events.stored(!dirty());
    channel?.postMessage("changed");
    if (forks.length) await refresh();
  }

  function add(changes: ReturnType<typeof diffLibrary>) {
    for (const h of changes.putHistory) {
      put.set(h.id, h);
      del.delete(h.id);
    }
    for (const id of changes.deleteHistory) {
      del.add(id);
      put.delete(id);
    }
    for (const p of changes.putPresets) {
      putPreset.set(p.id, p);
      delPreset.delete(p.id);
    }
    for (const id of changes.deletePresets) {
      delPreset.add(id);
      putPreset.delete(id);
    }
  }

  void enqueue(async () => {
    const stored = await readStoredLibrary(baseUrl);
    // left by the console before IndexedDB, or by writes that failed
    const local = mergeNewer(
      readLocal(libraryKey(baseUrl)),
      readLocal(backupKey),
    );
    const base = stored ?? { presets: [], history: [] };
    const merged = mergeNewer(base, local);
    add(diffLibrary(base, merged));
    show(overlay(merged));
    await flush();
  });
  if (channel) channel.onmessage = () => void enqueue(refresh);

  return {
    /** The tab changed its library from `before` to `after`; `chat` is the conversation on screen. */
    save(before: Library, after: Library, chat?: string) {
      if (chat) chats.add(chat);
      mine = after;
      add(diffLibrary(before, after));
      void enqueue(flush);
    },
    /** This tab's chat is now built on this version of a conversation. */
    open(id: string, at: number) {
      chats.add(id);
      // a version still waiting to be written is not the stored one
      if (!put.has(id)) seen.set(id, at);
    },
    close() {
      closed = true;
      clearTimeout(retry);
      channel?.close();
    },
  };
}
export type LibrarySync = ReturnType<typeof librarySync>;
