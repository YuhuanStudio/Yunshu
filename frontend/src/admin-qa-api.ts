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
  variant: string;
  status: string;
  wallS: number | null;
  reasons: string[];
  /** The raw probe summary the cell recorded; shown collapsed on the receipts view. */
  probes: unknown;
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
      {
        id,
        model: str(x.model) ?? "",
        variant: str(x.variant) ?? "",
        status,
        wallS: num(x.wall_s),
        reasons,
        probes: x.probes_json ?? null,
      },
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
      {
        cell,
        metric,
        model: str(x.model) ?? "",
        unit: str(x.unit) ?? "",
        values,
      },
    ];
  });
}

/** Change of the newest value against the one before it, as a fraction; null with fewer than two values or a zero base. */
export function trendDelta(values: number[]): number | null {
  if (values.length < 2) return null;
  const prev = values[values.length - 2];
  return prev === 0
    ? null
    : (values[values.length - 1] - prev) / Math.abs(prev);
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

// ── A/B runs, trends and coverage over runs ─────────────────────────────

export type QaAbRow = {
  metric: string;
  ctx: number | null;
  unit: string;
  n: number | null;
  /** Percent change of the candidate against the base (median of the paired rounds). */
  deltaPct: number | null;
  noisePct: number | null;
};
export type QaAbStage = {
  stage: string;
  status: string;
  reasons: string[];
  rows: QaAbRow[];
};
export type QaAbArm = {
  cell: string;
  arm: string;
  round: number | null;
  status: string;
  wallS: number | null;
  reasons: string[];
};
export type QaAb = {
  runId: string;
  verdict: string | null;
  device: string | null;
  startedAt: number | null;
  candidate: string | null;
  candidateBranch: string | null;
  base: string | null;
  label: string | null;
  suite: string | null;
  gpuS: number | null;
  loads: number | null;
  comparison: QaAbStage[];
  arms: QaAbArm[];
};

const strs = (v: unknown): string[] =>
  Array.isArray(v) ? v.filter((r): r is string => typeof r === "string") : [];

export function parseAb(raw: unknown, runId: string): QaAb {
  const x = rec(raw);
  const comparison = (Array.isArray(x.comparison) ? x.comparison : []).flatMap(
    (s) => {
      const y = rec(s);
      const stage = str(y.stage),
        status = str(y.status);
      if (!stage || !status) return [];
      const rows = (Array.isArray(y.rows) ? y.rows : []).flatMap((r) => {
        const z = rec(r);
        const metric = str(z.metric);
        if (!metric) return [];
        return [
          {
            metric,
            ctx: num(z.ctx),
            unit: str(z.unit) ?? "",
            n: num(z.n),
            deltaPct: num(z.delta_pct),
            noisePct: num(z.noise_pct),
          },
        ];
      });
      return [{ stage, status, reasons: strs(y.reasons), rows }];
    },
  );
  const arms = (Array.isArray(x.arms) ? x.arms : []).flatMap((a) => {
    const y = rec(a);
    const status = str(y.status);
    if (!status) return [];
    return [
      {
        cell: str(y.cell_id) ?? "",
        arm: str(y.arm) ?? "",
        round: num(y.round),
        status,
        wallS: num(y.wall_s),
        reasons: strs(y.reasons),
      },
    ];
  });
  const cand = rec(x.candidate),
    base = rec(x.base);
  return {
    runId: str(x.run_id) ?? runId,
    verdict: str(x.verdict),
    device: str(x.device),
    startedAt: num(x.started),
    candidate: str(cand.commit),
    candidateBranch: str(cand.branch),
    base: str(base.commit),
    label: str(x.label),
    suite: str(x.suite),
    gpuS: num(x.gpu_s),
    loads: num(x.loads),
    comparison,
    arms,
  };
}

export type QaTrendPoint = {
  runId: string;
  commit: string | null;
  time: number | null;
  value: number;
  samples: number;
  noise: number | null;
  ctx: number | null;
};
export type QaTrendSeries = {
  cell: string;
  metric: string;
  model: string;
  unit: string;
  contexts: number[];
  points: QaTrendPoint[];
};

export function parseTrend(
  raw: unknown,
  asked: { cell: string; metric: string; model: string },
): QaTrendSeries {
  const x = rec(raw);
  const points = (Array.isArray(x.points) ? x.points : []).flatMap((p) => {
    const y = rec(p);
    const runId = str(y.run_id),
      value = num(y.value);
    if (!runId || value == null) return [];
    return [
      {
        runId,
        commit: str(y.commit),
        time: num(y.time),
        value,
        samples: num(y.samples) ?? 1,
        noise: num(y.noise),
        ctx: num(y.ctx),
      },
    ];
  });
  return {
    cell: asked.cell,
    metric: asked.metric,
    model: asked.model,
    unit: str(x.unit) ?? "",
    contexts: (Array.isArray(x.contexts) ? x.contexts : []).flatMap((c) => {
      const n = num(c);
      return n == null ? [] : [n];
    }),
    points,
  };
}

export type QaCoverageRun = {
  runId: string;
  commit: string | null;
  startedAt: number | null;
  tier: string | null;
  counts: Record<string, number>;
  items: number;
};

export function parseCoverageTrend(raw: unknown): QaCoverageRun[] {
  const data = rec(raw).data;
  return (Array.isArray(data) ? data : []).flatMap((r) => {
    const x = rec(r);
    const runId = str(x.run_id);
    if (!runId) return [];
    const c = counts(x.counts);
    return [
      {
        runId,
        commit: str(x.commit),
        startedAt: num(x.started),
        tier: str(x.tier),
        counts: c,
        items: num(x.items) ?? Object.values(c).reduce((a, b) => a + b, 0),
      },
    ];
  });
}

/** Points of a line chart as SVG coordinates in a w x h box (padding p); a flat or single series sits mid-height. */
export function linePath(
  values: number[],
  w: number,
  h: number,
  p = 8,
): { d: string; xy: [number, number][]; min: number; max: number } {
  if (values.length === 0) return { d: "", xy: [], min: 0, max: 0 };
  const min = Math.min(...values),
    max = Math.max(...values);
  const span = max - min;
  const xy = values.map((v, i): [number, number] => [
    values.length === 1 ? w / 2 : p + (i * (w - 2 * p)) / (values.length - 1),
    span === 0 ? h / 2 : p + ((max - v) * (h - 2 * p)) / span,
  ]);
  const d = xy
    .map(([x, y], i) => `${i === 0 ? "M" : "L"}${x.toFixed(1)} ${y.toFixed(1)}`)
    .join(" ");
  return { d, xy, min, max };
}

/** The status columns of a coverage-over-runs table: every status seen, in verdict order, unknown ones last. */
export function coverageStatuses(runs: QaCoverageRun[]): string[] {
  const seen = new Set(runs.flatMap((r) => Object.keys(r.counts)));
  const order = [
    "PASS",
    "N/A",
    "EXCLUDED",
    "INCONCLUSIVE",
    "INFRA",
    "FAIL",
    "NOT_RUN",
  ];
  return [...seen].sort((a, b) => {
    const ia = order.indexOf(a),
      ib = order.indexOf(b);
    return (ia < 0 ? 99 : ia) - (ib < 0 ? 99 : ib) || a.localeCompare(b);
  });
}

export const getQaAb = (c: Connection, runId: string, signal?: AbortSignal) =>
  orUnsupported(async () =>
    parseAb(
      await requestJson<unknown>(
        c,
        `/yunshu/qa/ab/${encodeURIComponent(runId)}`,
        { signal },
      ),
      runId,
    ),
  );

export const getQaTrend = (
  c: Connection,
  q: { cell: string; metric: string; model: string },
  signal?: AbortSignal,
) =>
  orUnsupported(async () =>
    parseTrend(
      await requestJson<unknown>(c, "/yunshu/qa/trend", {
        signal,
        search: {
          cell: q.cell,
          metric: q.metric,
          ...(q.model ? { model: q.model } : {}),
          limit: "30",
        },
      }),
      q,
    ),
  );

export const getQaCoverageTrend = (c: Connection, signal?: AbortSignal) =>
  orUnsupported(async () =>
    parseCoverageTrend(
      await requestJson<unknown>(c, "/yunshu/qa/coverage/trend", {
        signal,
        search: { runs: "20" },
      }),
    ),
  );
