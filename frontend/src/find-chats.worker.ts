/** Off the page's thread: the stored conversations are read once, then searched for each query. */
import { indexChats, searchChats } from "./find-words.ts";
import { readStoredLibrary } from "./library-store.ts";

let read: Promise<ReturnType<typeof indexChats>> | undefined;

addEventListener(
  "message",
  (e: MessageEvent<{ n: number; baseUrl: string; query: string }>) => {
    const { n, baseUrl, query } = e.data;
    read ??= readStoredLibrary(baseUrl).then((found) =>
      indexChats(found?.history ?? []),
    );
    void read.then((index) =>
      postMessage({ n, hits: searchChats(index, query) }),
    );
  },
);
