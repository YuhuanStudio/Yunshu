import { t } from "./i18n/index.ts";
import { number, requestTime } from "./i18n/format.ts";

/** The slice of a finished request the prefix-reuse KPI reads (a `Row` and a recorded entry both fit). */
export interface HitSource {
  prompt_tokens?: number | null;
  cached_tokens?: number | null;
  /** Set for embedding / speech / image requests: their tokens are not text prompt tokens. */
  modality?: string;
  /** Our own probe, not traffic. */
  internal?: boolean;
}

export interface PrefixHit {
  /** Cached tokens over prompt tokens of every request in the window, 0-100; null with no prompt tokens. */
  pct: number | null;
  /** Finished requests in the window (with a prompt). */
  count: number;
  /** The newest request's own hit rate, 0-100; null when it had no prompt. */
  latest: number | null;
}

/**
 * The one definition of "prefix hit rate" every page uses: token-weighted over the finished requests
 * the console holds (the server's recorded ring and log), newest last. Different pages, same window.
 */
export function prefixHit(rows: readonly HitSource[]): PrefixHit {
  let prompt = 0,
    cached = 0,
    count = 0,
    latest: number | null = null;
  for (const r of rows) {
    if (r.modality || r.internal) continue;
    const p = r.prompt_tokens ?? 0;
    if (p <= 0) continue;
    count += 1;
    prompt += p;
    cached += r.cached_tokens ?? 0;
    latest = ((r.cached_tokens ?? 0) / p) * 100;
  }
  return { pct: prompt > 0 ? (cached / prompt) * 100 : null, count, latest };
}

/** The window line under the KPI: states what it is weighted over, identically on every page. */
export function prefixHitWindow(hit: PrefixHit, recorded: boolean): string {
  if (hit.pct == null) return t("requests.tile.noFinished");
  // Nothing reused: say what that means instead of leaving a bare 0%.
  if (hit.pct === 0)
    return t("requests.tile.hitNone", { count: number(hit.count, 0) });
  return (
    t(recorded ? "requests.tile.hitServer" : "requests.tile.hitPage", {
      count: number(hit.count, 0),
    }) +
    (hit.latest != null
      ? t("requests.tile.hitLatest", { value: number(hit.latest, 0) })
      : "")
  );
}

export interface TtftSource {
  ttft_ms?: number | null;
  /** When the request finished, epoch seconds. */
  t?: number;
  class?: string;
  modality?: string;
  internal?: boolean;
}

export interface TtftSummary {
  /** Median time to first token of the requests counted; null when there is none. */
  median: number | null;
  /** The counted times, oldest request first (the trend line). */
  values: number[];
  /** When the oldest counted request finished, epoch seconds. */
  since: number | null;
}

/**
 * The one definition of the TTFT figure on Overview and Requests: text requests a person waited for, over the
 * finished requests the console holds. Background requests queue on purpose and our probes are not traffic.
 */
export function ttftSummary(rows: readonly TtftSource[]): TtftSummary {
  const counted = rows
    .filter(
      (r) =>
        !r.modality &&
        !r.internal &&
        r.class !== "background" &&
        r.ttft_ms != null,
    )
    .sort((a, b) => (a.t ?? 0) - (b.t ?? 0));
  const values = counted.map((r) => r.ttft_ms as number);
  const sorted = [...values].sort((a, b) => a - b),
    mid = Math.floor(sorted.length / 2);
  return {
    median: !sorted.length
      ? null
      : sorted.length % 2
        ? sorted[mid]
        : (sorted[mid - 1] + sorted[mid]) / 2,
    values,
    since: counted.find((r) => r.t != null)?.t ?? null,
  };
}

/** The window line under the figure: how many requests, since when, and the newest one's time. */
export function ttftWindow(
  ttft: TtftSummary,
  recorded: boolean,
  formatMs: (ms: number) => string,
): string {
  if (ttft.median == null) return t("requests.tile.noFinished");
  return t(recorded ? "requests.tile.ttftServer" : "requests.tile.ttftPage", {
    count: number(ttft.values.length, 0),
    since: ttft.since == null ? "—" : requestTime(ttft.since * 1000),
    last: formatMs(ttft.values.at(-1) ?? 0),
  });
}
