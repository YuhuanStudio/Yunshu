import type { SearchProgress, WebSource } from "./stream.ts";

/** Fold one progress event into a reply's searches: a query completes the search it belongs to, a new query starts another. */
export function mergeSearch(
  searches: readonly SearchProgress[] | undefined,
  next: SearchProgress,
): SearchProgress[] {
  const list = [...(searches ?? [])];
  const last = list[list.length - 1];
  const done = next.status !== "searching";
  if (last && last.status === "searching") {
    const sameQuery = !next.query || !last.query || next.query === last.query;
    const sameKind = !next.kind || !last.kind || next.kind === last.kind;
    if (sameQuery && sameKind) {
      const query = next.query ?? last.query;
      const kind = next.kind ?? last.kind;
      const count = next.count ?? last.count;
      list[list.length - 1] = {
        status: next.status,
        ...(kind ? { kind } : {}),
        ...(query ? { query } : {}),
        ...(count != null ? { count } : {}),
        ...(last.startedAt != null ? { startedAt: last.startedAt } : {}),
        ...(done && next.at != null ? { endedAt: next.at } : {}),
      };
      return list;
    }
  }
  if (done && !next.query && last) return list;
  const { at, ...rest } = next;
  list.push({
    ...rest,
    ...(at != null ? { startedAt: at } : {}),
    ...(done && at != null ? { endedAt: at } : {}),
  });
  return list;
}

/** Add cited pages, keeping the first of each URL. */
export function mergeSources(
  sources: readonly WebSource[] | undefined,
  next: readonly WebSource[],
): WebSource[] {
  const out = [...(sources ?? [])];
  for (const s of next) if (!out.some((o) => o.url === s.url)) out.push(s);
  return out;
}

/** The host of a page address, for the source line; the address itself when it does not parse. */
export function sourceHost(url: string): string {
  try {
    return new URL(url).hostname.replace(/^www\./, "");
  } catch {
    return url;
  }
}

/** The icon of a cited page. Undefined until the engine's favicon route lands (SPEC-53): the one place its URL plugs in. */
export function faviconUrl(_pageUrl: string): string | undefined {
  return undefined;
}
