import type { ConfigRow } from "./config-view.ts";

/**
 * What a model will do on this Mac, read only from fields the server reports:
 * the model card (`yunshu` block of GET /v1/models/{id}, derived from the checkpoint config, so
 * it is a PLAN, not proof of what a running engine chose) and the effective-config rows.
 * Support tier, serving layer, the drafter actually in use and the resident share of streamed
 * experts are not on the wire today; the page says "not reported" for them rather than guessing.
 */

const rec = (v: unknown): Record<string, unknown> =>
  v && typeof v === "object" && !Array.isArray(v)
    ? (v as Record<string, unknown>)
    : {};
const num = (v: unknown): number | null =>
  typeof v === "number" && Number.isFinite(v) ? v : null;
const str = (v: unknown): string | null =>
  typeof v === "string" && v ? v : null;

const strs = (v: unknown): string[] =>
  Array.isArray(v) ? v.filter((x): x is string => typeof x === "string") : [];

export type DrafterKind = "mtp" | "dflash" | "none";

export interface DrafterPlan {
  kind: DrafterKind;
  /** DFlash2 drafter checkpoint chosen at planning time (a path or repo id). */
  drafter: string | null;
  /** Why the planner chose this (server text, English). */
  reason: string | null;
  /** Batch-invariant verify: speculative on equals off. */
  lossless: boolean | null;
  blockSize: number | null;
  mtpHead: boolean;
}

export interface Profile {
  kind: string | null;
  family: string | null;
  architecture: string | null;
  parameters: number | null;
  quantBits: number | null;
  groupSize: number | null;
  contextLength: number | null;
  weightsBytes: number | null;
  /** Weights held at each width of a mixed-precision build, widest use first; empty when there is one width. */
  widths: number[];
  /** Float type of the weights that are not packed: "bf16". */
  dtype: string | null;
  /** From the checkpoint's own README; null / empty where it says nothing. */
  license: string | null;
  baseModel: string[];
  languages: string[];
  /** The repository the description was taken from; null for the checkpoint's own README. */
  descriptionFrom: string | null;
  /** The checkpoint has lookup tables, which `parameters` leaves out. */
  lookupTables: boolean;
  /** null: the card has no speculative block (not a text model, or an older server). */
  drafter: DrafterPlan | null;
  prefixCache: {
    supported: boolean;
    hybrid: boolean;
    reason: string | null;
  } | null;
  /** Support table row from the model card; null on a server that does not report it. */
  support: { tier: string; label: string; family: string | null } | null;
  /** What a loaded engine runs; null while the model is not loaded (or on an older server). */
  serving: {
    layer: string | null;
    drafter: { inUse: boolean; kind: string | null } | null;
    expertStreaming: {
      active: boolean;
      residentShare: number | null;
      residentExperts: number | null;
    } | null;
  } | null;
}

export function parseProfile(card: unknown): Profile | null {
  const y = rec(rec(card).yunshu);
  if (Object.keys(y).length === 0) return null;
  const q = y.quantization ? rec(y.quantization) : null;
  const from = rec(y.origin);
  const sp = y.speculative ? rec(y.speculative) : null;
  const pc = y.prefix_cache ? rec(y.prefix_cache) : null;
  const method = str(sp?.method);
  const sup = y.support ? rec(y.support) : null;
  const srv =
    y.serving && Object.keys(rec(y.serving)).length > 0 ? rec(y.serving) : null;
  const srvDraft = srv?.drafter ? rec(srv.drafter) : null;
  const srvEs = srv?.expert_streaming ? rec(srv.expert_streaming) : null;
  return {
    support:
      sup && str(sup.tier)
        ? {
            tier: str(sup.tier) as string,
            label: str(sup.label) ?? "",
            family: str(sup.family) ?? null,
          }
        : null,
    serving: srv
      ? {
          layer: str(srv.layer),
          drafter: srvDraft
            ? { inUse: srvDraft.in_use === true, kind: str(srvDraft.kind) }
            : null,
          expertStreaming: srvEs
            ? {
                active: srvEs.active === true,
                residentShare: num(srvEs.resident_share),
                residentExperts: num(srvEs.resident_experts),
              }
            : null,
        }
      : null,
    kind: str(y.kind),
    family: str(y.family),
    architecture: str(y.architecture),
    parameters: num(y.parameters),
    widths: Object.entries(rec(q?.weights_by_bits))
      .sort((a, b) => Number(b[1]) - Number(a[1]))
      .map(([bits]) => Number(bits)),
    dtype: str(y.dtype),
    license:
      str(from.license_name) ?? str(from.license) ?? str(from.license_file),
    baseModel: strs(from.base_model),
    languages: strs(from.languages),
    descriptionFrom: str(from.description_from),
    lookupTables: from.lookup_tables === true,
    quantBits: num(q?.bits),
    groupSize: num(q?.group_size),
    contextLength: num(rec(y.context).length),
    weightsBytes: num(rec(y.memory).weights_bytes),
    drafter: sp
      ? {
          kind:
            sp.available === true && method === "dflash2"
              ? "dflash"
              : sp.available === true && method === "mtp"
                ? "mtp"
                : "none",
          drafter: str(sp.drafter),
          reason: str(sp.reason),
          lossless: typeof sp.lossless === "boolean" ? sp.lossless : null,
          blockSize: num(sp.block_size),
          mtpHead: sp.mtp_head === true,
        }
      : null,
    prefixCache: pc
      ? {
          supported: pc.supported === true,
          hybrid: pc.hybrid_checkpoints === true,
          reason: str(pc.reason),
        }
      : null,
  };
}

/** Engine-wide options behind the lossless / quality-changing split. */
export const OPTION_NAMES = [
  "YUNSHU_KV_PRECISION",
  "YUNSHU_ESTREAM_RESIDENT",
  "YUNSHU_ESTREAM_PRUNE_COVERAGE",
] as const;
export type OptionName = (typeof OPTION_NAMES)[number];

/**
 * Options whose non-default values change output quality (stable user options with a lossless
 * default). The registry descriptions say so ("lossy"); the config rows carry no flag, so the set
 * is named here. Expert streaming share is lossless: tokens equal the fully resident run.
 */
const QUALITY_CHANGING: ReadonlySet<string> = new Set([
  "YUNSHU_KV_PRECISION",
  "YUNSHU_ESTREAM_PRUNE_COVERAGE",
]);

export interface EngineOption {
  name: OptionName;
  value: unknown;
  default: unknown;
  source: string;
  applies: string;
  /** Enumerated choices from the registry; [] for a numeric setting. */
  choices: string[];
  /** A non-default value of this option changes output quality. */
  qualityChanging: boolean;
  /** The active value is not the lossless default. */
  active: boolean;
  readOnly: boolean;
}

export function engineOptions(rows: readonly ConfigRow[]): EngineOption[] {
  const out: EngineOption[] = [];
  for (const name of OPTION_NAMES) {
    const r = rows.find((x) => x.name === name);
    if (!r) continue;
    const qualityChanging = QUALITY_CHANGING.has(name);
    out.push({
      name,
      value: r.value,
      default: r.default,
      source: r.source,
      applies: r.applies,
      choices: r.choices,
      qualityChanging,
      active:
        qualityChanging &&
        JSON.stringify(r.value) !== JSON.stringify(r.default),
      readOnly: r.readOnly,
    });
  }
  return out;
}

/** Expert streaming share setting: -1 automatic, 0 never, else a share of routed experts. */
export type StreamMode =
  { mode: "auto" } | { mode: "never" } | { mode: "share"; share: number };
export function streamMode(value: unknown): StreamMode | null {
  const n = typeof value === "number" ? value : Number(value);
  if (value == null || !Number.isFinite(n)) return null;
  if (n < 0) return { mode: "auto" };
  if (n === 0) return { mode: "never" };
  return { mode: "share", share: n };
}

/** Prune coverage setting: 0 is off. */
export const pruneCoverage = (value: unknown): number | null => {
  const n = typeof value === "number" ? value : Number(value);
  return value != null && Number.isFinite(n) && n > 0 ? n : null;
};
