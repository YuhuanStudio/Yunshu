/** The sampling parameters beyond temperature. A missing one is not sent: the model's own default holds. */
export const SAMPLING_FIELDS = [
  { key: "topP", wire: "top_p", max: 1, step: 0.05, integer: false },
  { key: "topK", wire: "top_k", max: 1000, step: 1, integer: true },
  { key: "minP", wire: "min_p", max: 1, step: 0.01, integer: false },
  {
    key: "repetitionPenalty",
    wire: "repetition_penalty",
    max: 2,
    step: 0.05,
    integer: false,
  },
  {
    key: "seed",
    wire: "seed",
    max: Number.MAX_SAFE_INTEGER,
    step: 1,
    integer: true,
  },
] as const;

export type SamplingKey = (typeof SAMPLING_FIELDS)[number]["key"];
export type Sampling = Partial<Record<SamplingKey, number>>;
export type WireSampling = Partial<
  Record<(typeof SAMPLING_FIELDS)[number]["wire"], number>
>;

/** Stored or typed values, kept to what the engine accepts (every one starts at 0). */
export function parseSampling(v: unknown): Sampling {
  const out: Sampling = {};
  if (typeof v !== "object" || v === null) return out;
  for (const f of SAMPLING_FIELDS) {
    const raw = (v as Record<string, unknown>)[f.key];
    if (typeof raw !== "number" || !Number.isFinite(raw)) continue;
    const bounded = Math.max(0, Math.min(f.max, raw));
    out[f.key] = f.integer ? Math.round(bounded) : bounded;
  }
  return out;
}

export function wireSampling(s: Sampling): WireSampling {
  const out: WireSampling = {};
  for (const f of SAMPLING_FIELDS)
    if (s[f.key] !== undefined) out[f.wire] = s[f.key];
  return out;
}
