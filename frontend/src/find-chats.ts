import type { ChatHit } from "./find-words.ts";

let worker: Worker | undefined;
let asked = 0;
const waiting = new Map<number, (hits: ChatHit[]) => void>();

/** Stored conversations whose name or words hold the query, newest first. */
export function findChats(baseUrl: string, query: string): Promise<ChatHit[]> {
  if (!worker) {
    worker = new Worker(new URL("./find-chats.worker.ts", import.meta.url), {
      type: "module",
    });
    worker.onmessage = (e: MessageEvent<{ n: number; hits: ChatHit[] }>) => {
      waiting.get(e.data.n)?.(e.data.hits);
      waiting.delete(e.data.n);
    };
  }
  const n = ++asked;
  worker.postMessage({ n, baseUrl, query });
  return new Promise((done) => waiting.set(n, done));
}

/** The palette is shut: what was read is dropped, so the next opening sees what was said since. */
export function closeChats() {
  worker?.terminate();
  worker = undefined;
  waiting.clear();
}
