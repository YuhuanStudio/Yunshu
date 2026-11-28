import { useSyncExternalStore } from "react";

/** How the library orders a group: the engine's own order, by display name, or the biggest checkpoint first. */
export const SORTS = ["default", "name", "size"] as const;
export type Sort = (typeof SORTS)[number];

/** Most models a comparison holds: more columns do not fit a screen. */
export const COMPARE_MAX = 4;

/** Pinned models first, then the chosen order; the sort is stable, so ties keep the engine's order. */
export function sortModels<T extends { id: string; size_gb?: number }>(
  rows: readonly T[],
  sort: Sort,
  pinned: ReadonlySet<string>,
  label: (id: string) => string,
): T[] {
  const key = (m: T) => (pinned.has(m.id) ? 0 : 1);
  return rows
    .map((m, i) => ({ m, i }))
    .sort((a, b) => {
      const p = key(a.m) - key(b.m);
      if (p) return p;
      if (sort === "name") {
        const n = label(a.m.id).localeCompare(label(b.m.id), undefined, {
          sensitivity: "base",
          numeric: true,
        });
        if (n) return n;
      } else if (sort === "size") {
        // unknown sizes go last
        const d = (b.m.size_gb ?? -1) - (a.m.size_gb ?? -1);
        if (d) return d;
      }
      return a.i - b.i;
    })
    .map((x) => x.m);
}

/** The compared ids after one is ticked or unticked: oldest drops out past the cap. */
export function toggleCompare(
  ids: readonly string[],
  id: string,
  max = COMPARE_MAX,
): string[] {
  if (ids.includes(id)) return ids.filter((x) => x !== id);
  return [...ids, id].slice(-max);
}

const PIN_KEY = "yunshu.console.models.pinned";
const listeners = new Set<() => void>();
let cachedRaw: string | null | undefined;
let cachedSet: ReadonlySet<string> = new Set();

function readRaw(): string | null {
  try {
    return localStorage.getItem(PIN_KEY);
  } catch {
    return null;
  }
}
export function parsePinned(raw: string | null): ReadonlySet<string> {
  try {
    const v: unknown = raw ? JSON.parse(raw) : [];
    return new Set(
      Array.isArray(v)
        ? v.filter((x): x is string => typeof x === "string")
        : [],
    );
  } catch {
    return new Set();
  }
}
function snapshot(): ReadonlySet<string> {
  const raw = readRaw();
  if (raw !== cachedRaw) {
    cachedRaw = raw;
    cachedSet = parsePinned(raw);
  }
  return cachedSet;
}
function subscribe(cb: () => void) {
  listeners.add(cb);
  const onStorage = (e: StorageEvent) => {
    if (e.key === PIN_KEY) cb();
  };
  window.addEventListener("storage", onStorage);
  return () => {
    listeners.delete(cb);
    window.removeEventListener("storage", onStorage);
  };
}

/** The models this browser pinned to the top of the library (a viewer convenience, kept in this browser only). */
export function usePinnedModels() {
  const pinned = useSyncExternalStore(subscribe, snapshot, () => cachedSet);
  const toggle = (id: string) => {
    const next = new Set(pinned);
    if (!next.delete(id)) next.add(id);
    try {
      localStorage.setItem(PIN_KEY, JSON.stringify([...next]));
    } catch {
      /* storage may be unavailable: the pin lasts until the page closes */
      cachedRaw = undefined;
      cachedSet = next;
    }
    listeners.forEach((l) => l());
  };
  return { pinned, toggle };
}
