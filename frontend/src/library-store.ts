import {
  newId,
  parseLibraryData,
  type HistoryEntry,
  type Library,
  type LibraryChanges,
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

/**
 * Records of one service address are `<address>\n<h|p>\n<id>`. Before 12-22 one record under the address
 * held everything. A tab still running that console keeps writing it, so every read takes in what is newer than
 * the mark under `<address>\nv`: what was taken in already, and what was deleted since, is not read again.
 */
const recordKey = (baseUrl: string, kind: "h" | "p", id: string) =>
  `${baseUrl}\n${kind}\n${id}`;
const migratedKey = (baseUrl: string) => `${baseUrl}\nv`;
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

/**
 * How far the old record has been taken in: its newest conversation then, the version of each one written from
 * it (a record that still has that `at` was not changed here), and the presets it had.
 */
type Mark = { at: number; took: Record<string, number>; presets: string[] };

/**
 * Take what the old record holds beyond the mark. A conversation changed on both sides is kept twice: the
 * old side under its own id, the same one every time, so a tab that saves every second adds one copy.
 */
async function takeIn(store: IDBObjectStore, baseUrl: string) {
  const legacy: unknown = await result(store.get(baseUrl));
  if (legacy === undefined) return;
  const old = parseLibraryData(legacy);
  const stored: unknown = await result(store.get(migratedKey(baseUrl)));
  const mark: Mark =
    typeof stored === "object" && stored
      ? (stored as Mark)
      : { at: 0, took: {}, presets: [] };
  const read = (id: string) =>
    result(store.get(recordKey(baseUrl, "h", id))) as Promise<
      HistoryEntry | undefined
    >;
  const news: HistoryEntry[] = [],
    took = { ...mark.took };
  const take = (h: HistoryEntry) => {
    news.push(h);
    took[h.id] = h.at;
  };
  for (const h of old.history) {
    // already dealt with: at or before the mark and seen then (an old tab may import a chat with an old date)
    if (h.at <= mark.at && h.id in mark.took) continue;
    const there = await read(h.id);
    if (!there || there.at === mark.took[h.id]) take(h);
    else if (there.at !== h.at) {
      let id = `${h.id}~old`;
      const copy = await read(id);
      // the copy itself was continued here since: leave it and make another
      if (copy && copy.at !== mark.took[id]) id = newId();
      take({ ...h, id });
    }
  }
  for (const h of old.history) took[h.id] ??= h.at;
  const presets: Library["presets"] = [];
  for (const p of old.presets)
    if (
      !mark.presets.includes(p.id) &&
      (await result(store.get(recordKey(baseUrl, "p", p.id)))) === undefined
    )
      presets.push(p);
  const next: Mark = {
    at: Math.max(mark.at, ...old.history.map((h) => h.at)),
    took,
    presets: [...new Set([...mark.presets, ...old.presets.map((p) => p.id)])],
  };
  // nothing new: write nothing, so reading works on a full disk
  if (JSON.stringify(next) === JSON.stringify(mark)) return;
  await apply(
    store,
    baseUrl,
    {
      putHistory: news,
      deleteHistory: [],
      putPresets: presets,
      deletePresets: [],
    },
    new Map(),
  );
  store.put(next, migratedKey(baseUrl));
}

const records = async (s: IDBObjectStore, baseUrl: string) => {
  const [history, presets] = await Promise.all([
    result(s.getAll(recordsOf(baseUrl, "h"))) as Promise<HistoryEntry[]>,
    result(s.getAll(recordsOf(baseUrl, "p"))) as Promise<PresetRecord[]>,
  ]);
  return { history, presets };
};

/**
 * `complete` is false when the old record could not be moved (a full disk): it is then shown as it is, and
 * nothing of it is lost.
 */
export async function readStoredLibrary(
  baseUrl: string,
): Promise<{ library: Library; complete: boolean } | undefined> {
  const sorted = (found: {
    history: HistoryEntry[];
    presets: PresetRecord[];
  }) => {
    found.history.sort((a, b) => b.at - a.at);
    found.presets.sort((a, b) => (b.order ?? 0) - (a.order ?? 0));
    return parseLibraryData(found);
  };
  try {
    if (typeof indexedDB === "undefined") return undefined;
    try {
      // one transaction: two tabs cannot both move the old record
      const found = await transaction(async (s) => {
        await takeIn(s, baseUrl);
        return records(s, baseUrl);
      });
      return { library: sorted(found), complete: true };
    } catch {
      const [found, legacy] = await transaction(async (s) =>
        Promise.all([records(s, baseUrl), result(s.get(baseUrl))]),
      );
      const library = sorted(found),
        old = parseLibraryData(legacy);
      const have = new Set(library.history.map((h) => h.id)),
        named = new Set(library.presets.map((p) => p.id));
      return {
        library: {
          presets: [
            ...library.presets,
            ...old.presets.filter((p) => !named.has(p.id)),
          ],
          history: [
            ...library.history,
            ...old.history.filter((h) => !have.has(h.id)),
          ].sort((a, b) => b.at - a.at),
        },
        complete: false,
      };
    }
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
          const scope = key.split("\n")[0];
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
