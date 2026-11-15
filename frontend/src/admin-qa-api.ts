import { requestJson, type Connection } from "./api.ts";
import { orUnsupported } from "./admin-models-api.ts";

const rec = (v: unknown): Record<string, unknown> =>
  v && typeof v === "object" && !Array.isArray(v)
    ? (v as Record<string, unknown>)
    : {};
const num = (v: unknown): number | null =>
  typeof v === "number" && Number.isFinite(v) ? v : null;
const str = (v: unknown): string | null => (typeof v === "string" ? v : null);

/** Verdict vocabulary of the verification system; only PASS, N/A and EXCLUDED are green. */
export const GREEN = ["PASS", "N/A", "EXCLUDED"] as const;
export const isGreen = (status: string | null) =>
  status != null && (GREEN as readonly string[]).includes(status);

export type QaRun = {
  id: string;
  tier: string | null;
  device: string | null;
  /** Null while the run is still going. */
  verdict: string | null;
  commit: string | null;
  branch: string | null;
  startedAt: number | null;
  wallS: number | null;
  cells: Record<string, number>;
};
export type QaCell = {
  id: string;
  model: string;
  status: string;
  wallS: number | null;
  reasons: string[];
};
export type QaCoverage = {
  runs: number;
  items: number;
  byKind: Record<string, Record<string, number>>;
  totals: Record<string, number>;
};

export type QaTrend = {
  cell: string;
  metric: string;
  model: string;
  unit: string;
  /** Values over the recent runs, oldest first. */
  values: number[];
};

const counts = (v: unknown): Record<string, number> =>
  Object.fromEntries(
    Object.entries(rec(v)).flatMap(([k, n]) =>
      typeof n === "number" ? [[k, n]] : [],
    ),
  );

export function parseRuns(raw: unknown): QaRun[] {
  const data = rec(raw).data;
  return (Array.isArray(data) ? data : []).flatMap((r) => {
    const x = rec(r);
    const id = str(x.run_id);
    if (!id) return [];
    return [
      {
        id,
        tier: str(x.tier),
        device: str(x.device),
        verdict: str(x.verdict),
        commit: str(x.commit_sha),
        branch: str(x.branch),
        startedAt: num(x.started),
        wallS: num(x.wall_s),
        cells: counts(x.cells),
      },
    ];
  });
}

export function parseCells(raw: unknown): QaCell[] {
  const data = rec(raw).data;
  return (Array.isArray(data) ? data : []).flatMap((c) => {
    const x = rec(c);
    const id = str(x.cell_id),
      status = str(x.status);
    if (!id || !status) return [];
    const reasons = Array.isArray(x.reasons)
      ? x.reasons.filter((r): r is string => typeof r === "string")
      : [];
    return [
      { id, model: str(x.model) ?? "", status, wallS: num(x.wall_s), reasons },
    ];
  });
}

export function parseCoverage(raw: unknown): QaCoverage {
  const x = rec(raw);
  return {
    runs: num(x.runs_considered) ?? 0,
    items: num(x.items) ?? 0,
    byKind: Object.fromEntries(
      Object.entries(rec(x.by_kind)).map(([k, v]) => [k, counts(v)]),
    ),
    totals: counts(x.totals),
  };
}

export function parseTrends(raw: unknown): QaTrend[] {
  const data = rec(raw).data;
  return (Array.isArray(data) ? data : []).flatMap((t) => {
    const x = rec(t);
    const cell = str(x.cell_id),
      metric = str(x.metric);
    const points = Array.isArray(x.points) ? x.points : [];
    const values = points.flatMap((p) => {
      const v = num(rec(p).value);
      return v == null ? [] : [v];
    });
    if (!cell || !metric || values.length === 0) return [];
    return [
      { cell, metric, model: str(x.model) ?? "", unit: str(x.unit) ?? "", values },
    ];
  });
}

/** Change of the newest value against the one before it, as a fraction; null with fewer than two values or a zero base. */
export function trendDelta(values: number[]): number | null {
  if (values.length < 2) return null;
  const prev = values[values.length - 2];
  return prev === 0 ? null : (values[values.length - 1] - prev) / Math.abs(prev);
}

/** The status that says the most about a count table: red before green, never green while anything is not. */
export function worstStatus(table: Record<string, number>): string {
  for (const s of ["FAIL", "INFRA", "INCONCLUSIVE", "NOT_RUN"])
    if ((table[s] ?? 0) > 0) return s;
  return Object.keys(table).length ? "PASS" : "NOT_RUN";
}

/** Share of items that have a green result, 0 when there are none. */
export function greenShare(table: Record<string, number>): number {
  const all = Object.values(table).reduce((a, b) => a + b, 0);
  const green = GREEN.reduce((a, s) => a + (table[s] ?? 0), 0);
  return all ? green / all : 0;
}

export const getQaRuns = (c: Connection, signal?: AbortSignal) =>
  orUnsupported(async () =>
    parseRuns(
      await requestJson<unknown>(c, "/yunshu/qa/runs", {
        signal,
        search: { limit: "30" },
      }),
    ),
  );

export const getQaCells = (
  c: Connection,
  runId: string,
  signal?: AbortSignal,
) =>
  orUnsupported(async () =>
    parseCells(
      await requestJson<unknown>(
        c,
        `/yunshu/qa/runs/${encodeURIComponent(runId)}/cells`,
        { signal },
      ),
    ),
  );

export const getQaCoverage = (c: Connection, signal?: AbortSignal) =>
  orUnsupported(async () =>
    parseCoverage(
      await requestJson<unknown>(c, "/yunshu/qa/coverage", { signal }),
    ),
  );

export const getQaTrends = (c: Connection, signal?: AbortSignal) =>
  orUnsupported(async () =>
    parseTrends(
      await requestJson<unknown>(c, "/yunshu/qa/trends", {
        signal,
        search: { limit: "20" },
      }),
    ),
  );
