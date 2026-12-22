import {
  diffLibrary,
  parseLibraryData,
  type Library,
  type LibraryChanges,
} from "./playground-library.ts";

/**
 * IndexedDB home of the Playground library: one record per conversation and per preset, so a tab only
 * writes what it changed and cannot overwrite or delete what another tab saved. localStorage caps near
 * 5 MB, which a few long saved conversations exceed; IndexedDB does not. Every call is guarded:
 * `undefined` / `false` means the browser has no usable store (private mode, blocked site data), and the
 * caller keeps its other copy.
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

/** Records of one service address are `<address>\n<h|p>\n<id>`. Before 12-22 one record (the address) held everything. */
const recordKey = (baseUrl: string, kind: "h" | "p", id: string) =>
  `${baseUrl}\n${kind}\n${id}`;
const recordsOf = (baseUrl: string) =>
  IDBKeyRange.bound(`${baseUrl}\n`, `${baseUrl}\n￿`);

const result = <T>(request: IDBRequest<T>) =>
  new Promise<T>((resolve, reject) => {
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });

async function transaction<T>(
  mode: IDBTransactionMode,
  run: (store: IDBObjectStore) => Promise<T> | T,
): Promise<T> {
  const db = await open();
  try {
    const tx = db.transaction(STORE, mode);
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

function apply(
  store: IDBObjectStore,
  baseUrl: string,
  changes: LibraryChanges,
) {
  for (const h of changes.putHistory)
    store.put(h, recordKey(baseUrl, "h", h.id));
  for (const id of changes.deleteHistory)
    store.delete(recordKey(baseUrl, "h", id));
  for (const id of changes.deletePresets)
    store.delete(recordKey(baseUrl, "p", id));
  // newest first in the list; a preset keeps the place it was created at when it is edited
  let order = Date.now() + changes.putPresets.length;
  for (const p of changes.putPresets) {
    const key = recordKey(baseUrl, "p", p.id),
      mine = order--;
    const previous = store.get(key);
    previous.onsuccess = () =>
      store.put(
        { ...p, order: (previous.result as PresetRecord)?.order ?? mine },
        key,
      );
  }
}

export async function readStoredLibrary(
  baseUrl: string,
): Promise<Library | undefined> {
  try {
    if (typeof indexedDB === "undefined") return undefined;
    const legacy = await transaction("readonly", (s) => result(s.get(baseUrl)));
    if (legacy !== undefined) {
      const empty = { presets: [], history: [] };
      await transaction("readwrite", (s) => {
        apply(s, baseUrl, diffLibrary(empty, parseLibraryData(legacy)));
        s.delete(baseUrl);
      });
    }
    const [keys, values] = await transaction("readonly", (s) =>
      Promise.all([
        result(s.getAllKeys(recordsOf(baseUrl))),
        result(s.getAll(recordsOf(baseUrl))),
      ]),
    );
    const history: { at?: number }[] = [],
      presets: PresetRecord[] = [];
    keys.forEach((key, i) => {
      if (String(key).startsWith(`${baseUrl}\nh\n`)) history.push(values[i]);
      else presets.push(values[i]);
    });
    history.sort((a, b) => (b.at ?? 0) - (a.at ?? 0));
    presets.sort((a, b) => (b.order ?? 0) - (a.order ?? 0));
    return parseLibraryData({ history, presets });
  } catch {
    return undefined;
  }
}

/** Write one tab's changes; records it did not touch are left alone. */
export async function writeLibraryChanges(
  baseUrl: string,
  changes: LibraryChanges,
): Promise<boolean> {
  try {
    if (typeof indexedDB === "undefined") return false;
    await transaction("readwrite", (s) => apply(s, baseUrl, changes));
    return true;
  } catch {
    return false;
  }
}

/** Tells the other tabs of this browser that the stored library of an address changed. */
export function libraryChannel(baseUrl: string): BroadcastChannel | null {
  return typeof BroadcastChannel === "undefined"
    ? null
    : new BroadcastChannel(`yunshu-playground:${baseUrl}`);
}
