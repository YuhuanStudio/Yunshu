import assert from "node:assert/strict";
import test from "node:test";
import { UNSUPPORTED } from "../src/admin-models-api.ts";
import {
  GREEN,
  coverageStatuses,
  getQaAb,
  getQaCells,
  getQaCoverage,
  getQaCoverageTrend,
  getQaRuns,
  getQaTrend,
  greenShare,
  isGreen,
  linePath,
  parseAb,
  parseCells,
  parseCoverage,
  parseCoverageTrend,
  parseRuns,
  parseTrend,
  parseTrends,
  trendDelta,
  worstStatus,
} from "../src/admin-qa-api.ts";

test("only PASS, N/A and EXCLUDED are green; anything else, or no status, is not", () => {
  for (const s of GREEN) assert.ok(isGreen(s));
  for (const s of ["FAIL", "INFRA", "INCONCLUSIVE", "NOT_RUN", "weird", null])
    assert.ok(!isGreen(s), String(s));
});

test("runs: a malformed row is dropped, a running run has no verdict", () => {
  const runs = parseRuns({
    data: [
      {
        run_id: "r1",
        tier: "merge",
        verdict: "PASS",
        cells: { PASS: 3 },
        wall_s: 1.5,
      },
      { run_id: "r2", started: 5, commit_sha: "abc" },
      { tier: "no id" },
      "junk",
    ],
  });
  assert.deepEqual(
    runs.map((r) => r.id),
    ["r1", "r2"],
  );
  assert.equal(runs[0]?.cells.PASS, 3);
  assert.equal(runs[1]?.verdict, null);
  assert.deepEqual(parseRuns(null), []);
  assert.deepEqual(parseRuns({ data: "no" }), []);
});

test("cells: reasons keep strings only, rows without id or status are dropped", () => {
  const cells = parseCells({
    data: [
      { cell_id: "a", status: "FAIL", model: "m", reasons: ["x", 3, "y"] },
      { cell_id: "b" },
      { status: "PASS" },
    ],
  });
  assert.equal(cells.length, 1);
  assert.deepEqual(cells[0]?.reasons, ["x", "y"]);
  assert.equal(cells[0]?.wallS, null);
});

test("coverage: counts per kind are kept, non-numbers dropped", () => {
  const c = parseCoverage({
    runs_considered: 2,
    items: 4,
    by_kind: { route: { PASS: 2, FAIL: 1, bad: "x" }, cli: { PASS: 1 } },
    totals: { PASS: 3, FAIL: 1 },
  });
  assert.equal(c.byKind.route?.PASS, 2);
  assert.equal(c.byKind.route?.bad, undefined);
  assert.equal(c.runs, 2);
  assert.deepEqual(parseCoverage(undefined).byKind, {});
});

test("worstStatus names the reddest status; greenShare counts only green", () => {
  assert.equal(worstStatus({ PASS: 5, FAIL: 1 }), "FAIL");
  assert.equal(worstStatus({ PASS: 5, NOT_RUN: 1 }), "NOT_RUN");
  assert.equal(worstStatus({ PASS: 5, "N/A": 1 }), "PASS");
  assert.equal(worstStatus({}), "NOT_RUN");
  assert.equal(greenShare({ PASS: 1, FAIL: 1 }), 0.5);
  assert.equal(greenShare({ PASS: 1, EXCLUDED: 1, "N/A": 2 }), 1);
  assert.equal(greenShare({}), 0);
});

test("a 404 from an engine without the store is unsupported, not an error", async () => {
  const real = globalThis.fetch;
  const seen: string[] = [];
  globalThis.fetch = (async (url: URL | string) => {
    seen.push(String(url));
    return new Response(JSON.stringify({ error: { message: "x" } }), {
      status: 404,
      headers: { "content-type": "application/json" },
    });
  }) as typeof fetch;
  try {
    const c = { baseUrl: "http://127.0.0.1:8000", token: "" };
    for (const r of [
      await getQaRuns(c),
      await getQaCells(c, "run/1"),
      await getQaCoverage(c),
      await getQaAb(c, "ab/1"),
      await getQaTrend(c, { cell: "c", metric: "m", model: "" }),
      await getQaCoverageTrend(c),
    ])
      assert.equal(r, UNSUPPORTED);
    assert.ok(seen[0]?.includes("/v1/yunshu/qa/runs"));
    assert.ok(seen[1]?.includes("/runs/run%2F1/cells"));
    assert.ok(seen[2]?.includes("/v1/yunshu/qa/coverage"));
    assert.ok(seen[3]?.includes("/v1/yunshu/qa/ab/ab%2F1"));
    assert.ok(seen[4]?.includes("/v1/yunshu/qa/trend?"));
    assert.ok(seen[5]?.includes("/v1/yunshu/qa/coverage/trend"));
  } finally {
    globalThis.fetch = real;
  }
});

test("trends: a series keeps its numeric points oldest first and drops an empty one", () => {
  const t = parseTrends({
    data: [
      {
        cell_id: "speed_decode",
        metric: "decode_tps",
        model: "m",
        unit: "tok/s",
        points: [{ value: 10 }, { value: "x" }, { value: 12.5 }],
      },
      { cell_id: "empty", metric: "none", points: [] },
      { metric: "no_cell", points: [{ value: 1 }] },
    ],
  });
  assert.equal(t.length, 1);
  assert.deepEqual(t[0].values, [10, 12.5]);
  assert.equal(trendDelta(t[0].values), 0.25);
  assert.equal(trendDelta([5]), null);
  assert.equal(trendDelta([0, 3]), null);
});

test("ab: the comparison rows keep their numbers, the arms keep their round, a malformed stage is dropped", () => {
  const ab = parseAb(
    {
      run_id: "ab-1",
      verdict: "FAIL",
      candidate: { commit: "cand", branch: "ab:x" },
      base: { commit: "base" },
      label: "x",
      suite: "quick",
      gpu_s: 120,
      loads: 4,
      comparison: [
        {
          stage: "speed",
          status: "FAIL",
          reasons: ["slow", 3],
          rows: [
            {
              metric: "decode_tps",
              ctx: null,
              delta_pct: -4,
              noise_pct: 1,
              n: 3,
              unit: "%",
            },
            { ctx: 1 },
          ],
        },
        { stage: "no-status" },
      ],
      arms: [
        { cell_id: "c", arm: "base", round: 2, status: "PASS", wall_s: 1.5 },
        { cell_id: "c", arm: "cand", round: 2 },
      ],
    },
    "fallback",
  );
  assert.equal(ab.runId, "ab-1");
  assert.equal(ab.base, "base");
  assert.equal(ab.gpuS, 120);
  assert.equal(ab.comparison.length, 1);
  assert.deepEqual(ab.comparison[0]?.reasons, ["slow"]);
  assert.equal(ab.comparison[0]?.rows.length, 1);
  assert.equal(ab.comparison[0]?.rows[0]?.deltaPct, -4);
  assert.equal(ab.arms.length, 1);
  assert.equal(ab.arms[0]?.round, 2);
  const bare = parseAb({}, "asked");
  assert.equal(bare.runId, "asked");
  assert.equal(bare.base, null);
  assert.deepEqual(bare.comparison, []);
});

test("trend: points keep run, time and noise; the asked series names the answer", () => {
  const t = parseTrend(
    {
      unit: "tok/s",
      contexts: [32768, "x"],
      points: [
        {
          run_id: "r1",
          commit: "abc",
          time: 5,
          value: 10,
          samples: 2,
          noise: 0.5,
          ctx: 32768,
        },
        { run_id: "r2", value: "no" },
      ],
    },
    { cell: "c", metric: "m", model: "" },
  );
  assert.equal(t.cell, "c");
  assert.equal(t.unit, "tok/s");
  assert.deepEqual(t.contexts, [32768]);
  assert.equal(t.points.length, 1);
  assert.deepEqual(t.points[0], {
    runId: "r1",
    commit: "abc",
    time: 5,
    value: 10,
    samples: 2,
    noise: 0.5,
    ctx: 32768,
  });
});

test("coverage over runs: counts per run, statuses in verdict order", () => {
  const runs = parseCoverageTrend({
    data: [
      { run_id: "a", commit: "c1", started: 1, counts: { FAIL: 1, PASS: 2 } },
      { run_id: "b", counts: { NOT_RUN: 1, WEIRD: 1, "N/A": 1 } },
      { counts: {} },
    ],
  });
  assert.deepEqual(
    runs.map((r) => r.runId),
    ["a", "b"],
  );
  assert.equal(runs[0]?.items, 3);
  assert.deepEqual(coverageStatuses(runs), [
    "PASS",
    "N/A",
    "FAIL",
    "NOT_RUN",
    "WEIRD",
  ]);
  assert.deepEqual(parseCoverageTrend(null), []);
});

test("line geometry: x spans the box, a higher value is higher up, a flat series sits mid-height", () => {
  const g = linePath([1, 3, 2], 100, 50, 0);
  assert.deepEqual(
    g.xy.map(([x]) => x),
    [0, 50, 100],
  );
  assert.ok(g.xy[1]![1] < g.xy[2]![1] && g.xy[2]![1] < g.xy[0]![1]);
  assert.equal(g.min, 1);
  assert.equal(g.max, 3);
  assert.ok(g.d.startsWith("M0.0 50.0 L50.0 0.0"));
  assert.deepEqual(
    linePath([4, 4], 100, 50, 0).xy.map(([, y]) => y),
    [25, 25],
  );
  assert.deepEqual(linePath([7], 100, 50).xy, [[50, 25]]);
  assert.equal(linePath([], 100, 50).d, "");
});
