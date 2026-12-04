import type { Timed } from "./request-insight.ts";

export const num = (v: unknown): number | null =>
  typeof v === "number" && Number.isFinite(v) ? v : null;

/**
 * How long a running request spent waiting and prefilling, from the server's phase timestamps. Agent
 * requests mostly hit the prefix cache, so their prefill lasts well under a second and a poll never lands
 * inside it: once the first token exists the row keeps showing what the prefill took.
 */
export function phaseDurations(
  r: Timed,
): { queueMs: number; prefillMs: number; cachedPct: number | null } | null {
  const o = r.offsets_ms ?? {},
    admit = num(o.prefill_start) ?? num(o.admit),
    first = num(o.first_token);
  if (admit == null || first == null || first < admit) return null;
  const prompt = num(r.prompt_tokens),
    cached = num(r.cached_tokens);
  return {
    queueMs: admit,
    prefillMs: first - admit,
    cachedPct:
      prompt != null && prompt > 0 && cached != null
        ? Math.round((cached / prompt) * 100)
        : null,
  };
}
