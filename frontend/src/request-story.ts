import type { Row } from "./RequestTrace";

const count = (v: unknown): number | null =>
  typeof v === "number" && Number.isFinite(v) && v >= 0 ? v : null;

export interface CacheStory {
  prompt: number;
  hit: number;
  fresh: number;
  /** Share of the prompt served from the prefix cache, 0-100. */
  hitPercent: number;
  tier: string | null;
  reloadMs: number | null;
  device: string | null;
  /** The engine's own reason (`hit`, `no_reusable_prefix`), shown as reported. */
  reason: string | null;
}

/** Cached vs prefilled prompt tokens and where the hit came from; null without a prompt count. */
export function cacheStory(row: Row): CacheStory | null {
  const prompt = count(row.prompt_tokens);
  if (prompt == null || prompt <= 0) return null;
  const hit = Math.min(count(row.cached_tokens) ?? 0, prompt);
  return {
    prompt,
    hit,
    fresh: prompt - hit,
    hitPercent: (hit / prompt) * 100,
    tier: row.cache?.tier ?? null,
    reloadMs: count(row.cache?.reload_ms),
    device: row.cache?.device ?? null,
    reason: row.reasons?.cache ?? null,
  };
}

export interface ItlStory {
  maxMs: number;
  p95Ms: number | null;
  n: number | null;
}

/** Per-request gap numbers when the engine sends them (`itl_ms`); null for an older engine or under two tokens. */
export function itlStory(row: Row): ItlStory | null {
  const max = count(row.itl_ms?.max);
  return max == null
    ? null
    : { maxMs: max, p95Ms: count(row.itl_ms?.p95), n: count(row.itl_ms?.n) };
}

/** Engine stage order; lookup..window run inside `add`, the rest follow one after another. */
export const STAGE_ORDER = [
  "standing",
  "vocab",
  "add",
  "lookup",
  "plan",
  "boundaries",
  "hash",
  "window",
  "flush",
  "build",
  "admit",
  "salt",
  "tail",
  "wait_first",
  "emit",
  "other",
] as const;
export const STAGES_INSIDE_ADD = new Set([
  "lookup",
  "plan",
  "boundaries",
  "hash",
  "window",
]);

export interface StageRow {
  name: string;
  ms: number;
  inside: boolean;
}
export interface TurnStages {
  rows: StageRow[];
  totalMs: number | null;
}

/** The engine's turn stages in a fixed order (unknown names last); null when the engine sent none. */
export function turnStages(row: Row): TurnStages | null {
  const m = row.turn_stages_ms;
  if (!m || typeof m !== "object") return null;
  const names = Object.keys(m).filter(
    (k) => k !== "total" && count(m[k]) != null,
  );
  const rank = (n: string) => {
    const i = (STAGE_ORDER as readonly string[]).indexOf(n);
    return i < 0 ? STAGE_ORDER.length : i;
  };
  names.sort((a, b) => rank(a) - rank(b));
  if (!names.length) return null;
  return {
    rows: names.map((name) => ({
      name,
      ms: m[name] as number,
      inside: STAGES_INSIDE_ADD.has(name),
    })),
    totalMs: count(m.total),
  };
}

export interface PaceStory {
  /** Mean time between two consecutive generated tokens (first to last token / (n - 1)). */
  meanGapMs: number;
  tokens: number;
}

/**
 * Mean inter-token gap of a finished request, from its own first/last token offsets and token
 * count. The engine records no per-request longest gap, so this is a mean and says nothing about a
 * stall; null when fewer than two tokens or the offsets are missing.
 */
export function paceStory(row: Row): PaceStory | null {
  const o = row.offsets_ms,
    first = count(o?.first_token),
    last = count(o?.last_token),
    n = count(row.completion_tokens);
  if (first == null || last == null || n == null || n < 2 || last <= first)
    return null;
  return { meanGapMs: (last - first) / (n - 1), tokens: n };
}

/** Memory-admission wait the engine reported for a queued request, in ms. */
export const memoryWaitMs = (row: Row): number | null =>
  count(row.reasons?.queue?.waited_ms);
