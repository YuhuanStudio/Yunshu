import { unitRate } from "./model-activity.ts";
import type { Row } from "./RequestTrace.tsx";

export const when = (row: Row): number | null => row.t ?? row.t0_wall ?? null;

/** This model's finished requests from the engine's ring, newest first. */
export function modelRows(rows: readonly Row[], id: string): Row[] {
  return rows
    .filter((r) => r.model === id && r.phase === "complete")
    .sort((a, b) => (when(b) ?? 0) - (when(a) ?? 0));
}

/** The speed a request reports in its own unit: tokens/s for text, items/s, chars/s... for other families. */
export function rowSpeed(
  row: Row,
): { value: number; unit: string; digits: number } | null {
  if (row.modality) {
    const r = unitRate(row.modality, row.units);
    return r;
  }
  return row.decode_tps != null && row.decode_tps > 0
    ? { value: row.decode_tps, unit: "tps", digits: 1 }
    : null;
}

/** A request that only prefilled (max_tokens 1, a KLD capture, a warmup): it has a prefill speed and no decode speed. */
export const prefillOnly = (row: Row): boolean =>
  !row.modality &&
  !(row.decode_tps != null && row.decode_tps > 0) &&
  (row.completion_tokens ?? 0) <= 1 &&
  row.prefill_tps != null &&
  row.prefill_tps > 0;

export interface LastRate {
  /** Key of the activity rate it stands for: decode_tps or prefill_tps. */
  id: "decode_tps" | "prefill_tps";
  value: number;
  /** Epoch seconds the request finished (or arrived, when that is all the ring recorded). */
  t: number;
  /** Tokens that request generated: a handful makes its speed a poor sample (see SHORT_REPLY_TOKENS). */
  tokens: number | null;
}

/** A decode speed over this few tokens is an interval between a handful of steps, easily stretched by one stall: named a short reply. */
export const SHORT_REPLY_TOKENS = 16;
export const shortReply = (l: Pick<LastRate, "id" | "tokens">): boolean =>
  l.id === "decode_tps" && l.tokens != null && l.tokens <= SHORT_REPLY_TOKENS;

/**
 * The newest measured value of one rate for a model, from the finished-request ring. The activity window only counts
 * requests that finished in the last minute; a request that takes longer than that (a 73 s prefill) leaves the
 * window empty while the ring still holds its measurement.
 */
export function lastRate(
  rows: readonly Row[],
  id: string,
  rate: LastRate["id"],
): LastRate | null {
  for (const r of modelRows(rows, id)) {
    const v = rate === "decode_tps" ? r.decode_tps : r.prefill_tps;
    const at = when(r);
    if (v != null && v > 0 && at != null)
      return { id: rate, value: v, t: at, tokens: r.completion_tokens ?? null };
  }
  return null;
}

/** Cached share of the prompt tokens over this model's recent text requests; null when none carried a prompt. */
export function cacheHitShare(
  rows: readonly Row[],
  n = 20,
): { share: number; n: number } | null {
  let cached = 0,
    prompt = 0,
    used = 0;
  for (const r of rows.slice(0, n)) {
    if (r.modality || !r.prompt_tokens) continue;
    cached += Math.min(r.cached_tokens ?? 0, r.prompt_tokens);
    prompt += r.prompt_tokens;
    used++;
  }
  return prompt > 0 ? { share: cached / prompt, n: used } : null;
}
