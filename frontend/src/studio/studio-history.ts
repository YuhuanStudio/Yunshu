/**
 * What the Studio keeps across reloads: one metadata record and an optional media blob per result, in the
 * browser's IndexedDB. Every call is wrapped: without storage (a private window, blocked site data) the
 * page still works and history lasts until the tab closes.
 */
const KINDS = ["image", "video", "speech", "transcribe", "read"] as const;
export type StudioKind = (typeof KINDS)[number];

export interface StudioEntry {
  id: string;
  kind: StudioKind;
  createdAt: number;
  /** What the user typed or chose: prompt, text, file name. */
  title: string;
  model: string;
  /** Anything else worth showing or reusing (size, seed, steps, text, segments). */
  meta: Record<string, unknown>;
  blob?: Blob | null;
}

export interface HistoryBackend {
  put(entry: StudioEntry): Promise<void>;
  all(): Promise<StudioEntry[]>;
  remove(id: string): Promise<void>;
  clear(kind?: StudioKind): Promise<void>;
}

/** A backend that lives only in memory: the fallback and the test seam. */
export function memoryBackend(): HistoryBackend {
  const rows = new Map<string, StudioEntry>();
  return {
    put: async (e) => void rows.set(e.id, e),
    all: async () => [...rows.values()],
    remove: async (id) => void rows.delete(id),
    clear: async (kind) => {
      for (const [id, e] of rows) if (!kind || e.kind === kind) rows.delete(id);
    },
  };
}

const DB = "yunshu-studio";
const STORE = "entries";

function open(idb: IDBFactory): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const req = idb.open(DB, 1);
    req.onupgradeneeded = () =>
      req.result.createObjectStore(STORE, { keyPath: "id" });
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

function wrap<T>(req: IDBRequest<T>): Promise<T> {
  return new Promise((resolve, reject) => {
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

/** What is on disk: a private Safari window cannot store a Blob, there the media is kept as bytes. */
type StoredEntry = StudioEntry & { bytes?: ArrayBuffer; type?: string };
const restored = ({ bytes, type, ...e }: StoredEntry): StudioEntry =>
  bytes ? { ...e, blob: new Blob([bytes], { type }) } : e;

export function indexedDbBackend(idb: IDBFactory): HistoryBackend {
  const db = open(idb);
  const store = async (mode: IDBTransactionMode) =>
    (await db).transaction(STORE, mode).objectStore(STORE);
  return {
    put: async (e) => {
      const write = async (row: StoredEntry) =>
        void (await wrap((await store("readwrite")).put(row)));
      try {
        await write(e);
      } catch (error) {
        if (!e.blob) throw error;
        const { blob, ...rest } = e;
        await write({
          ...rest,
          bytes: await blob.arrayBuffer(),
          type: blob.type,
        });
      }
    },
    all: async () =>
      ((await wrap((await store("readonly")).getAll())) as StoredEntry[]).map(
        restored,
      ),
    remove: async (id) =>
      void (await wrap((await store("readwrite")).delete(id))),
    clear: async (kind) => {
      if (!kind) return void (await wrap((await store("readwrite")).clear()));
      const s = await store("readwrite");
      const all = (await wrap(s.getAll())) as StudioEntry[];
      await Promise.all(
        all.filter((e) => e.kind === kind).map((e) => wrap(s.delete(e.id))),
      );
    },
  };
}

/** History with a safety net: a failing backend degrades to memory and says so through `persistent`. */
export function createHistory(primary: HistoryBackend | null) {
  const fallback = memoryBackend();
  let persistent = primary !== null;
  const use = async <T>(
    f: (b: HistoryBackend) => Promise<T>,
    mem: (b: HistoryBackend) => Promise<T>,
  ): Promise<T> => {
    if (primary && persistent) {
      try {
        return await f(primary);
      } catch {
        persistent = false;
      }
    }
    return mem(fallback);
  };
  // several views read the same history at once (the create pages stay mounted beside "all works")
  const listeners = new Set<() => void>();
  const changed = async <T>(done: Promise<T>): Promise<T> => {
    const value = await done;
    listeners.forEach((l) => l());
    return value;
  };
  return {
    get persistent() {
      return persistent;
    },
    /** Called after every write; returns the way to stop. */
    subscribe: (listener: () => void) => {
      listeners.add(listener);
      return () => void listeners.delete(listener);
    },
    put: (e: StudioEntry) =>
      changed(
        use(
          (b) => b.put(e),
          (b) => b.put(e),
        ),
      ),
    list: async (kind?: StudioKind): Promise<StudioEntry[]> => {
      const all = await use(
        (b) => b.all(),
        (b) => b.all(),
      );
      return all
        .filter((e) =>
          kind ? e.kind === kind : KINDS.includes(e.kind as StudioKind),
        )
        .sort((a, b) => b.createdAt - a.createdAt);
    },
    remove: (id: string) =>
      changed(
        use(
          (b) => b.remove(id),
          (b) => b.remove(id),
        ),
      ),
    clear: (kind?: StudioKind) =>
      changed(
        use(
          (b) => b.clear(kind),
          (b) => b.clear(kind),
        ),
      ),
  };
}

let shared: ReturnType<typeof createHistory> | null = null;
/** The page's one history. */
export function studioHistory() {
  if (!shared) {
    let backend: HistoryBackend | null = null;
    try {
      if (typeof indexedDB !== "undefined")
        backend = indexedDbBackend(indexedDB);
    } catch {
      backend = null;
    }
    shared = createHistory(backend);
  }
  return shared;
}

export const newId = (prefix: string) =>
  `${prefix}_${Date.now().toString(36)}${Math.random().toString(36).slice(2, 8)}`;
