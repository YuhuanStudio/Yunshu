import {
  newId,
  parseLibraryData,
  type HistoryEntry,
  type Library,
  type LibraryChanges,
  type Library,
} from "./playground-library.ts";

/**
 * IndexedDB home of the Playground library: one record per conversation and per preset, so a tab only
 * writes what it changed and cannot overwrite or delete what another tab saved. localStorage caps near
 * 5 MB, which a few long saved conversations exceed; IndexedDB does not. Every call is guarded:
 * `undefined` / `null` means the browser has no usable store (private mode, blocked site data, full
 * disk), and the caller keeps its own copy.
 */
const DB = "yunshu-playground";
const STORE = "library";

const open = () =>
  new Promise<IDBDatabase>((resolve, reject) => {
    const req = indexedDB.open(DB, 1);
    req.onupgradeneeded = () => req.result.createObjectStore(STORE);
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
    req.onblocked = () => reject(new Error("blocked"));
  });

/** Records of one service address are `<address>\n<h|p>\n<id>`. */
const recordKey = (baseUrl: string, kind: "h" | "p", id: string) =>
  `${baseUrl}\n${kind}\n${id}`;
const recordsOf = (baseUrl: string, kind: "h" | "p") =>
  IDBKeyRange.bound(`${baseUrl}\n${kind}\n`, `${baseUrl}\n${kind}\n￿`);

const result = <T>(request: IDBRequest<T>) =>
  new Promise<T>((resolve, reject) => {
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });

async function transaction<T>(
  run: (store: IDBObjectStore) => Promise<T>,
): Promise<T> {
  const db = await open();
  try {
    const tx = db.transaction(STORE, "readwrite");
    const done = new Promise<void>((resolve, reject) => {
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
      tx.onabort = () => reject(tx.error);
    });
    done.catch(() => undefined);
    const value = await run(tx.objectStore(STORE));
    await done;
    return value;
  } finally {
    db.close();
  }
}

type PresetRecord = { order?: number };
/** A conversation this tab had open or wrote: the `at` of the version its copy is built on. */
export type Seen = ReadonlyMap<string, number>;
/** The other side changed a conversation too: ours was stored under a new id. */
export type Fork = { from: string; entry: HistoryEntry };

async function apply(
  store: IDBObjectStore,
  baseUrl: string,
  changes: LibraryChanges,
  seen: Seen,
): Promise<Fork[]> {
  const forks: Fork[] = [];
  for (const h of changes.putHistory) {
    let entry = h;
    const known = seen.get(h.id);
    if (known !== undefined) {
      const there = (await result(store.get(recordKey(baseUrl, "h", h.id)))) as
        HistoryEntry | undefined;
      if (there && there.at !== known && there.at !== h.at) {
        entry = { ...h, id: newId() };
        forks.push({ from: h.id, entry });
      }
    }
    store.put(entry, recordKey(baseUrl, "h", entry.id));
  }
  for (const id of changes.deleteHistory)
    store.delete(recordKey(baseUrl, "h", id));
  for (const id of changes.deletePresets)
    store.delete(recordKey(baseUrl, "p", id));
  // newest first in the list; a preset keeps the place it was created at when it is edited
  let order = Date.now() + changes.putPresets.length;
  for (const p of changes.putPresets) {
    const key = recordKey(baseUrl, "p", p.id),
      mine = order--;
    const previous = (await result(store.get(key))) as PresetRecord | undefined;
    store.put({ ...p, order: previous?.order ?? mine }, key);
  }
  return forks;
}

export async function readStoredLibrary(
  baseUrl: string,
): Promise<Library | undefined> {
  try {
    if (typeof indexedDB === "undefined") return undefined;
    const [history, presets] = await transaction((s) =>
      Promise.all([
        result(s.getAll(recordsOf(baseUrl, "h"))) as Promise<HistoryEntry[]>,
        result(s.getAll(recordsOf(baseUrl, "p"))) as Promise<PresetRecord[]>,
      ]),
    );
    history.sort((a, b) => b.at - a.at);
    presets.sort((a, b) => (b.order ?? 0) - (a.order ?? 0));
    return parseLibraryData({ history, presets });
  } catch {
    return undefined;
  }
}

/** Write one tab's changes in one transaction; `null` when nothing was written. */
export async function writeLibraryChanges(
  baseUrl: string,
  changes: LibraryChanges,
  seen: Seen,
): Promise<Fork[] | null> {
  try {
    if (typeof indexedDB === "undefined") return null;
    return await transaction((s) => apply(s, baseUrl, changes, seen));
  } catch {
    return null;
  }
}

/** Add a handoff's missing records atomically; existing HTTPS edits always stay. */
export async function copyMissingLibrary(
  baseUrl: string,
  library: Library,
): Promise<boolean> {
  try {
    if (typeof indexedDB === "undefined") return false;
    await transaction(async (store) => {
      for (const [kind, entries] of [
        ["h", library.history],
        ["p", library.presets],
      ] as const)
        for (const entry of entries) {
          const key = recordKey(baseUrl, kind, entry.id);
          if ((await result(store.get(key))) === undefined)
            store.put(entry, key);
        }
    });
    return true;
  } catch {
    return false;
  }
}

/** Service identities that have persisted Playground records. */
export async function storedLibraryScopes(): Promise<string[]> {
  if (typeof indexedDB === "undefined")
    throw new Error("IndexedDB unavailable");
  return transaction(async (store) => {
    const keys = await result(store.getAllKeys());
    return [
      ...new Set(
        keys.flatMap((key) => {
          if (typeof key !== "string") return [];
          const [scope, kind] = key.split("\n");
          if (!kind) return [];
          try {
            const url = new URL(scope);
            return ["http:", "https:"].includes(url.protocol) &&
              !url.username &&
              !url.password &&
              !url.search &&
              !url.hash
              ? [scope]
              : [];
          } catch {
            return [];
          }
        }),
      ),
    ];
  });
}
