import { useEffect, useState } from "react";
import { groupStore, type Group } from "./group-store.ts";

/**
 * The bytes of the files in rooms, as data URLs in IndexedDB: localStorage is too small for them. What is read
 * once stays in memory, which is also all there is where IndexedDB is not allowed.
 */
const STORE = "files";
const held = new Map<string, string>();

let db: Promise<IDBDatabase> | undefined;
function open() {
  return (db ??= new Promise((resolve, reject) => {
    const req = indexedDB.open("yunshu-groups", 1);
    req.onupgradeneeded = () => req.result.createObjectStore(STORE);
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  }));
}
async function run<T>(
  mode: IDBTransactionMode,
  act: (store: IDBObjectStore) => IDBRequest<T>,
): Promise<T | undefined> {
  try {
    const store = (await open()).transaction(STORE, mode).objectStore(STORE);
    return await new Promise<T>((resolve, reject) => {
      const req = act(store);
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });
  } catch {
    return undefined;
  }
}

/** Keep a file; it can be read at once, before the write is done. */
export function keepFile(id: string, url: string) {
  held.set(id, url);
  return run("readwrite", (s) => s.put(url, id));
}

export async function readFile(id: string): Promise<string | undefined> {
  const known = held.get(id);
  if (known) return known;
  const url = await run<unknown>("readonly", (s) => s.get(id));
  if (typeof url !== "string") return undefined;
  held.set(id, url);
  return url;
}

export function dropFile(id: string) {
  held.delete(id);
  return run("readwrite", (s) => s.delete(id));
}

const filesOf = (rooms: readonly Group[]) =>
  new Set(
    rooms.flatMap((g) =>
      g.messages.flatMap((m) => m.files?.map((f) => f.id) ?? []),
    ),
  );
// a cleared or deleted room takes its files with it
let used = filesOf(groupStore.get());
groupStore.subscribe(() => {
  const now = filesOf(groupStore.get());
  for (const id of used) if (!now.has(id)) void dropFile(id);
  used = now;
});

/** The files of a room that could be read, by id. */
export function useRoomFiles(ids: readonly string[]) {
  const [urls, setUrls] = useState<ReadonlyMap<string, string>>(new Map());
  const wanted = ids.join("\n");
  useEffect(() => {
    let live = true;
    const list = wanted ? wanted.split("\n") : [];
    void Promise.all(
      list.map(async (id) => [id, await readFile(id)] as const),
    ).then((read) => {
      if (live)
        setUrls(new Map(read.flatMap(([id, url]) => (url ? [[id, url]] : []))));
    });
    return () => {
      live = false;
    };
  }, [wanted]);
  return urls;
}
