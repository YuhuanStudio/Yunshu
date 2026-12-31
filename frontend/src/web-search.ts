import type { SearchProgress, WebSource } from "./stream.ts";

/**
 * Fold one progress event into a reply's searches. The call's id says which one it belongs to (a model may run several at
 * once); without one, a query completes the search before it and a new query starts another.
 */
export function mergeSearch(
  searches: readonly SearchProgress[] | undefined,
  next: SearchProgress,
): SearchProgress[] {
  const list = [...(searches ?? [])];
  const done = next.status !== "searching";
  const last = list[list.length - 1];
  const open = (one: SearchProgress) =>
    one.status === "searching" &&
    (!next.kind || !one.kind || next.kind === one.kind);
  const at = next.id
    ? list.findIndex((one) => one.id === next.id)
    : // the one with these words; else the newest that has none yet, or any when the news has none
      Math.max(
        list.findIndex((one) => open(one) && one.query === next.query),
        last && open(last) && (!next.query || !last.query)
          ? list.length - 1
          : -1,
      );
  const { at: now, ...news } = next;
  if (at >= 0) {
    const known = Object.entries(news).filter(([, v]) => v !== undefined);
    list[at] = {
      ...list[at]!,
      ...Object.fromEntries(known),
      ...(done && now != null ? { endedAt: now } : {}),
    };
    return list;
  }
  if (done && !next.query && !next.id && last) return list;
  list.push({
    ...news,
    ...(now != null ? { startedAt: now } : {}),
    ...(done && now != null ? { endedAt: now } : {}),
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
