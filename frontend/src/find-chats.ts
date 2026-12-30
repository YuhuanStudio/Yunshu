import { readStoredLibrary } from "./library-store.ts";
import { searchHistory } from "./playground-library.ts";

/** Stored conversations whose name or words hold the query, newest first. */
export async function findChats(baseUrl: string, query: string) {
  const found = await readStoredLibrary(baseUrl);
  return searchHistory(found?.library.history ?? [], query)
    .slice(0, 8)
    .map(({ id, title }) => ({ id, title }));
}
