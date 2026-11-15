import assert from "node:assert/strict";
import test from "node:test";
import { UNSUPPORTED } from "../src/admin-models-api.ts";
import {
  GREEN,
  getQaCells,
  getQaCoverage,
  getQaRuns,
  greenShare,
  isGreen,
  parseCells,
  parseCoverage,
  parseRuns,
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
    ])
      assert.equal(r, UNSUPPORTED);
    assert.ok(seen[0]?.includes("/v1/yunshu/qa/runs"));
    assert.ok(seen[1]?.includes("/runs/run%2F1/cells"));
    assert.ok(seen[2]?.includes("/v1/yunshu/qa/coverage"));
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
