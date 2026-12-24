/**
 * What each loaded model is doing, read from the status `models[].activity` and `models[].memory` blocks.
 *
 * Every modality has its own unit (text: tokens/s, embeddings: items/s, speech: characters/s and real-time factor,
 * transcription: real-time factor, images: denoising steps/s), so a model's metrics are a short list chosen by its
 * family, never one number forced onto all of them. A value the engine did not measure in the window is `null` and
 * shown as unknown, not 0.
 */
import type { EngineModelStatus, EngineStatus } from "./api";
import { has, tr } from "./i18n/index.ts";

export type Modality = string;

export interface ModelMemoryView {
  weightsBytes: number | null;
  weightsEstimated: boolean;
  apcBytes: number | null;
  kvBytes: number | null;
  totalBytes: number | null;
}

export interface RateView {
  /** Key of the rate in the activity block, and of the i18n label `models.rate.<id>`. */
  id: string;
  value: number | null;
  /** i18n suffix of the unit: `models.unit.<unit>`. */
  unit: string;
  digits: number;
}

export interface ActivityView {
  modality: Modality;
  active: number;
  requests: number;
  totalRequests: number;
  lastT: number | null;
  windowS: number;
  rates: RateView[];
  /** The families this model actually served in the window (a text checkpoint can serve embeddings too). */
  served: Modality[];
}

const rec = (v: unknown): Record<string, unknown> =>
  v && typeof v === "object" && !Array.isArray(v)
    ? (v as Record<string, unknown>)
    : {};
const num = (v: unknown): number | null =>
  typeof v === "number" && Number.isFinite(v) ? v : null;

/** The rates each family reports, in display order: the first is the headline number. */
const FAMILY: Record<string, readonly (readonly [string, string, number])[]> = {
  text: [
    ["decode_tps", "tps", 1],
    ["prefill_tps", "tps", 0],
    ["ttft_p50_ms", "ms", 0],
  ],
  embedding: [
    ["items_per_s", "itemsPerS", 1],
    ["tokens_per_s", "tps", 0],
  ],
  asr: [
    ["realtime_factor", "x", 1],
    ["audio_s", "s", 1],
  ],
  tts: [
    ["chars_per_s", "charsPerS", 0],
    ["realtime_factor", "x", 1],
    ["audio_s", "s", 1],
  ],
  image: [
    ["steps_per_s", "stepsPerS", 2],
    ["s_per_image", "sPerImage", 1],
    ["images", "count", 0],
  ],
  rerank: [["docs_per_s", "docsPerS", 0]],
  ocr: [["pages_per_s", "pagesPerS", 2]],
};

export function familyRates(family: Modality): readonly string[] {
  return (FAMILY[family] ?? []).map(([id]) => id);
}

export function parseMemory(model: EngineModelStatus): ModelMemoryView | null {
  const m = rec(model.memory);
  if (Object.keys(m).length === 0) return null;
  return {
    weightsBytes: num(m.weights_bytes),
    weightsEstimated: m.weights_estimated === true,
    apcBytes: num(m.apc_bytes),
    kvBytes: num(m.kv_bytes),
    totalBytes: num(m.total_bytes),
  };
}

/**
 * The model's activity, or null on a server that does not report it. The rates shown are those of the family the
 * model served in the window when that differs from its kind (a text checkpoint answering embeddings shows
 * items/s), otherwise those of its kind with `null` for what was not measured.
 */
export function parseActivity(model: EngineModelStatus): ActivityView | null {
  const a = rec(model.activity);
  if (Object.keys(a).length === 0) return null;
  const kind = typeof a.modality === "string" ? a.modality : "text";
  const by = rec(a.by_modality);
  const served = Object.keys(by).filter((k) => num(rec(by[k]).requests));
  const family = served.length > 0 && !served.includes(kind) ? served[0] : kind;
  const src = family === kind ? rec(a.rates) : rec(rec(by[family]).rates);
  return {
    modality: family,
    active: num(a.active) ?? 0,
    requests: num(a.requests) ?? 0,
    totalRequests: num(a.total_requests) ?? 0,
    lastT: num(a.last_t),
    windowS: num(a.window_s) ?? 60,
    served,
    rates: (FAMILY[family] ?? []).map(([id, unit, digits]) => ({
      id,
      unit,
      digits,
      value: num(src[id]),
    })),
  };
}

/** The headline rate of a model for a chart or a ranking: its first family rate, or null. */
export function headline(view: ActivityView | null): RateView | null {
  return view?.rates[0] ?? null;
}

/** Loaded models first (busiest, then by memory), then the rest in their reported order. */
export function orderModels(
  models: readonly EngineModelStatus[],
): EngineModelStatus[] {
  const weight = (m: EngineModelStatus) =>
    (m.loaded ? 0 : m.loading ? 1 : 2) * 1e12 -
    (parseActivity(m)?.active ?? 0) * 1e9 -
    (parseMemory(m)?.totalBytes ?? 0) / 1e3;
  return models
    .map((m, i) => [m, i] as const)
    .sort((a, b) => weight(a[0]) - weight(b[0]) || a[1] - b[1])
    .map(([m]) => m);
}

/** Per-model point of the live series (see series.ts): what the multi-model chart plots. */
export interface ModelSample {
  active: number;
  /** Finished requests in the engine's window (about a minute). */
  requests: number;
  memGb: number | null;
}

export function modelSamples(
  status: EngineStatus,
): Record<string, ModelSample> | undefined {
  const out: Record<string, ModelSample> = {};
  for (const m of status.models ?? []) {
    if (!m.loaded) continue;
    const act = parseActivity(m);
    const mem = parseMemory(m);
    out[m.id] = {
      active: act?.active ?? 0,
      requests: act?.requests ?? 0,
      memGb:
        mem?.totalBytes != null
          ? mem.totalBytes / 2 ** 30
          : (m.size_gb ?? null),
    };
  }
  return Object.keys(out).length ? out : undefined;
}

export type ChartMetric = "requests" | "active" | "memory";

/** The loaded models' series: one line per model, from the per-model samples the poll keeps. */
export function modelSeriesData(
  points: readonly {
    at: number;
    gap?: true;
    models?: Record<string, ModelSample>;
  }[],
  ids: readonly string[],
  metric: ChartMetric,
) {
  return points
    .filter((p) => !p.gap)
    .map((p) => ({
      x: p.at,
      values: Object.fromEntries(
        ids.map((id) => {
          const m = p.models?.[id];
          const v = !m
            ? null
            : metric === "memory"
              ? m.memGb
              : metric === "active"
                ? m.active
                : m.requests;
          return [id, v];
        }),
      ),
    }));
}

/** What a non-text request measured, by counter name. */
export const UNIT_KEYS = [
  "items",
  "chars",
  "audio_s",
  "steps",
  "images",
  "docs",
  "pages",
] as const;

/** `{modality, units}` of a request entry that is not text; `{}` for text (or when nothing was measured). */
export function requestUnits(e: Record<string, unknown>): {
  modality?: string;
  units?: Record<string, number>;
} {
  const modality = typeof e.modality === "string" ? e.modality : null;
  if (!modality || modality === "text") return {};
  const units: Record<string, number> = {};
  for (const k of [...UNIT_KEYS, "duration_s"] as const) {
    const v = num(e[k]);
    if (v != null) units[k] = v;
  }
  return { modality, units };
}

/** The request's own speed in its family's unit: [i18n unit id, value], or null when it cannot be told. */
export function unitRate(
  modality: string | undefined,
  units: Record<string, number> | undefined,
): { unit: string; value: number; digits: number } | null {
  const d = units?.duration_s;
  if (!modality || !units || !d || d <= 0) return null;
  const per = (n: number | undefined, unit: string, digits: number) =>
    n != null && n > 0 ? { unit, value: n / d, digits } : null;
  switch (modality) {
    case "embedding":
      return per(units.items, "itemsPerS", 1);
    case "tts":
      return per(units.chars, "charsPerS", 0);
    case "asr":
      return per(units.audio_s, "x", 1);
    case "image":
      return per(units.steps, "stepsPerS", 2);
    case "rerank":
      return per(units.docs, "docsPerS", 0);
    case "ocr":
      return per(units.pages, "pagesPerS", 2);
    default:
      return null;
  }
}

const KIND_FAMILY: Record<string, string> = {
  llm: "text",
  vlm: "text",
  omni: "text",
  image_gen: "image",
  video: "image",
  embedding: "embedding",
  classifier: "rerank",
  reranker: "rerank",
};

/** The metric family of a model kind (tts / asr / ocr are their own). */
export const familyOfKind = (kind: string): string => KIND_FAMILY[kind] ?? kind;

/** The kind to show: a text checkpoint that actually served embeddings is shown as an embedding model. */
export function shownKind(model: EngineModelStatus): string {
  const a = parseActivity(model);
  return a && a.modality !== familyOfKind(model.kind) ? a.modality : model.kind;
}

/** A model kind in the page's language, the word the type filter uses. */
export const kindLabel = (kind: string): string =>
  // i18n-keys: models.kind.
  has(`models.kind.${kind}`) ? tr(`models.kind.${kind}`) : kind;
