/**
 * In-memory IndexedDB and localStorage for the library tests: transactions are all or nothing, both
 * can be "full", and localStorage holds at most 5 MB as a browser does.
 */
type Records = Map<string, unknown>;
export const disk = { records: new Map() as Records, full: false };
export const local = new Map<string, string>();
const QUOTA = 5_000_000;

let running = 0;
/** One step of the fake disk, on the next turn of the event loop. */
const later = (run: () => void) => {
  running++;
  setTimeout(() => {
    running--;
    run();
  });
};
/** The disk has had nothing to do for a while. A fixed wait is too short on a busy machine. */
export async function settled(quietMs = 40) {
  for (let quiet = 0; quiet < quietMs; quiet += 5) {
    await new Promise((r) => setTimeout(r, 5));
    if (running) quiet = -5;
  }
}

const quota = () => new DOMException("full", "QuotaExceededError");

function transaction() {
  const writes = new Map<string, unknown>();
  let pending = 0,
    failed: unknown = null;
  const tx: Record<string, any> = {};
  const settle = () =>
    later(() => {
      if (pending) return;
      if (failed) {
        tx.error = failed;
        tx.onabort?.();
      } else {
        for (const [k, v] of writes)
          if (v === undefined) disk.records.delete(k);
          else disk.records.set(k, v);
        tx.oncomplete?.();
      }
    });
  const request = (run: () => unknown) => {
    const r: Record<string, any> = {};
    pending++;
    later(() => {
      r.result = run();
      pending--;
      r.onsuccess?.();
      settle();
    });
    return r;
  };
  const read = (k: string) =>
    structuredClone(writes.has(k) ? writes.get(k) : disk.records.get(k));
  const inRange = (range: { lower: string; upper: string }) =>
    [...new Set([...disk.records.keys(), ...writes.keys()])]
      .filter((k) => k >= range.lower && k <= range.upper)
      .sort()
      .map(read)
      .filter((v) => v !== undefined);
  tx.objectStore = () => ({
    get: (k: string) => request(() => read(k)),
    getAll: (range: { lower: string; upper: string }) =>
      request(() => inRange(range)),
    put: (v: unknown, k: string) =>
      request(() => {
        if (disk.full) failed = quota();
        else writes.set(k, structuredClone(v));
      }),
    delete: (k: string) => request(() => void writes.set(k, undefined)),
  });
  settle();
  return tx;
}

export function installStorage() {
  disk.records.clear();
  disk.full = false;
  local.clear();
  const g = globalThis as Record<string, unknown>;
  g.indexedDB = {
    open: () => {
      const r: Record<string, any> = {};
      later(() => {
        r.result = { transaction, close: () => {} };
        r.onsuccess?.();
      });
      return r;
    },
  };
  g.IDBKeyRange = {
    bound: (lower: string, upper: string) => ({ lower, upper }),
  };
  Object.defineProperty(globalThis, "localStorage", {
    configurable: true,
    value: {
      getItem: (k: string) => local.get(k) ?? null,
      setItem: (k: string, v: string) => {
        let used = k.length + v.length;
        for (const [key, value] of local)
          if (key !== k) used += key.length + value.length;
        if (used > QUOTA) throw quota();
        local.set(k, v);
      },
      removeItem: (k: string) => void local.delete(k),
      key: (i: number) => [...local.keys()][i] ?? null,
      get length() {
        return local.size;
      },
    },
  });
}
