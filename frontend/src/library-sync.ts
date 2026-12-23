/**
 * Keeps one tab's Playground library and the stored one together. What the tab changed stays pending until a
 * write is known to have worked (and is retried); while it has not, a copy of those changes alone goes to
 * localStorage under this tab's own key, and every such copy is merged back at the next start. Loaded after the page, so none of it is in the Playground's first load.
 */
import {
  readStoredLibrary,
  writeLibraryChanges,
  type Fork,
} from "./library-store.ts";
import {
  diffLibrary,
  libraryKey,
  newId,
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

/** One tab's unstored changes; `known` is the stored version each of its chats was built on. */
function readPending(key: string): {
  changes: Library;
  known: Record<string, number>;
} {
  let known: Record<string, number> = {};
  try {
    known = JSON.parse(localStorage.getItem(key) ?? "{}").known ?? {};
  } catch {
    /* an unreadable copy is an empty one */
  }
  return { changes: readLocal(key), known };
}

/** Union by id; of two conversations with one id the newer `at` wins. */
export function mergeNewer(stored: Library, other: Library): Library {
  const history = new Map(stored.history.map((h) => [h.id, h]));
  for (const h of other.history) {
    const there = history.get(h.id);
    if (!there || h.at > there.at) history.set(h.id, h);
  }
  const have = new Set(stored.presets.map((p) => p.id));
  return {
    presets: [
      ...stored.presets,
      ...other.presets.filter((p) => !have.has(p.id)),
    ],
    history: [...history.values()].sort((a, b) => b.at - a.at),
  };
}

export function librarySync(baseUrl: string, events: SyncEvents) {
  const backups = `${libraryKey(baseUrl)}:unsaved:`,
    backupKey = backups + newId();
  // copies left by other tabs as they were read, removed once what they held is stored or in this tab's own copy
  const recovered = new Map<string, string | null>();
  /** A tab that is still open may have written its copy again since: that one stays. */
  const dropRecovered = () => {
    for (const [key, was] of recovered)
      if (localStorage.getItem(key) === was) localStorage.removeItem(key);
    recovered.clear();
  };
  const put = new Map<string, HistoryEntry>(),
    del = new Set<string>(),
    putPreset = new Map<string, Preset>(),
    delPreset = new Set<string>();
  // the stored version each open conversation is built on, and the ones this tab is writing
  const seen = new Map<string, number>(),
    chats = new Set<string>();
  let closed = false,
    retry: ReturnType<typeof setTimeout> | undefined;
  const channel =
    typeof BroadcastChannel === "undefined"
      ? null
      : new BroadcastChannel(`yunshu-playground:${baseUrl}`);

  // the old record could not be moved into the new form: nothing is lost, but it is not stored there
  let unmoved = false;
  const report = () => events.stored(!dirty() && !unmoved);

  const dirty = () => put.size + del.size + putPreset.size + delPreset.size > 0;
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
    if (!closed) events.show(library);
  };
  const refresh = async () => {
    const found = await readStoredLibrary(baseUrl);
    if (!found) return;
    unmoved = !found.complete;
    show(overlay(found.library));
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
        localStorage.setItem(
          backupKey,
          JSON.stringify({
            history: batch.putHistory,
            presets: batch.putPresets,
            known: Object.fromEntries(seen),
          }),
        );
        dropRecovered();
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
      // what changed while this write ran is still only in memory, so the copy stays until it is stored too
      if (!dirty()) {
        localStorage.removeItem(backupKey);
        dropRecovered();
        localStorage.removeItem(libraryKey(baseUrl));
      }
    } catch {
      /* nothing to remove */
    }
    channel?.postMessage("changed");
    // there is room again: move what is left of the old record
    if (forks.length || unmoved) await refresh();
    report();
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

  /** Take the copies that writes left behind into this tab's pending changes. */
  function recover(stored: Library) {
    let keys: string[] = [];
    try {
      keys = Array.from(
        { length: localStorage.length },
        (_, i) => localStorage.key(i) ?? "",
      ).filter((k) => k.startsWith(backups));
    } catch {
      return;
    }
    for (const key of keys) {
      recovered.set(key, localStorage.getItem(key));
      const { changes, known } = readPending(key);
      for (let h of changes.history) {
        const there =
          put.get(h.id) ?? stored.history.find((x) => x.id === h.id);
        const base = known[h.id];
        if (there?.at === h.at) continue;
        // two tabs' copies of one chat, or one that was continued elsewhere since: keep both
        if (put.has(h.id)) h = { ...h, id: newId() };
        else if (base !== undefined) {
          chats.add(h.id);
          seen.set(h.id, base);
        } else if (there && there.at > h.at) continue;
        put.set(h.id, h);
      }
      for (const p of changes.presets)
        if (!stored.presets.some((x) => x.id === p.id)) putPreset.set(p.id, p);
    }
  }

  void enqueue(async () => {
    const found = await readStoredLibrary(baseUrl);
    unmoved = found !== undefined && !found.complete;
    const stored = found?.library;
    const base = stored ?? { presets: [], history: [] };
    // left by the console before IndexedDB
    add(diffLibrary(base, mergeNewer(base, readLocal(libraryKey(baseUrl)))));
    recover(base);
    show(overlay(base));
    // copies that held nothing new have done their job
    if (stored && !dirty()) dropRecovered();
    if (unmoved) report();
    await flush();
  });
  if (channel) channel.onmessage = () => void enqueue(refresh);

  return {
    /** The tab changed its library from `before` to `after`; `chat` is the conversation on screen. */
    save(before: Library, after: Library, chat?: string) {
      if (chat) chats.add(chat);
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
