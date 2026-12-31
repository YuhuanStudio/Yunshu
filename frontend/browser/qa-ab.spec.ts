import { expect, test, type Page, type Route } from "@playwright/test";

// The A/B, receipts, trend and coverage-over-runs sections of the Verification page, on a mocked engine.
const QA_URL = "/console/#/qa";
const json = (route: Route, body: unknown, status = 200) =>
  route.fulfill({
    status,
    contentType: "application/json",
    body: JSON.stringify(body),
  });

const AB_RUN = {
  run_id: "20261116-090000-b1b2b3b4-m5",
  tier: "ab",
  device: "m5",
  verdict: "FAIL",
  commit_sha: "c5c6c7c8deadbeef",
  branch: "ab:decode-fix",
  started: 1_800_000_500,
  wall_s: 900,
  cells: { PASS: 3, FAIL: 1 },
};
const MERGE_RUN = {
  run_id: "20261115-120000-0123abcd-inproc",
  tier: "merge",
  device: "inproc",
  verdict: "PASS",
  commit_sha: "0123abcdcafe0000",
  started: 1_800_000_000,
  cells: { PASS: 2 },
};
const AB_DETAIL = {
  object: "yunshu.qa.ab",
  run_id: AB_RUN.run_id,
  verdict: "FAIL",
  device: "m5",
  started: 1_800_000_500,
  candidate: { commit: "c5c6c7c8deadbeef", branch: "ab:decode-fix" },
  base: { commit: "b1b2b3b4c5c6c7c8" },
  label: "decode-fix",
  suite: "decode",
  gpu_s: 900,
  loads: 4,
  comparison: [
    {
      stage: "speed",
      cell_id: "ab:speed",
      status: "FAIL",
      reasons: ["decode_tps regressed 4.00%"],
      rows: [
        {
          metric: "decode_tps",
          ctx: null,
          unit: "%",
          n: 3,
          delta_pct: -4,
          noise_pct: 1,
        },
        {
          metric: "prefill_tps",
          ctx: 32768,
          unit: "%",
          n: 3,
          delta_pct: 2.5,
          noise_pct: 0.5,
        },
      ],
    },
    {
      stage: "identity",
      cell_id: "ab:identity",
      status: "PASS",
      reasons: [],
      rows: [],
    },
  ],
  arms: [
    {
      cell_id: "speed_decode",
      arm: "base",
      round: 1,
      status: "PASS",
      wall_s: 2,
    },
    {
      cell_id: "speed_decode",
      arm: "cand",
      round: 1,
      status: "FAIL",
      wall_s: 2.5,
      reasons: ["slower"],
    },
    {
      cell_id: "speed_decode",
      arm: "base",
      round: 2,
      status: "PASS",
      wall_s: 2,
    },
    {
      cell_id: "speed_decode",
      arm: "cand",
      round: 2,
      status: "FAIL",
      wall_s: 2.4,
      reasons: ["slower"],
    },
  ],
};
const CELLS: Record<string, unknown[]> = {
  [AB_RUN.run_id]: [
    {
      cell_id: "ab:speed",
      model: "m",
      variant: "base-vs-cand",
      status: "FAIL",
      wall_s: 0,
      reasons: ["decode_tps regressed 4.00%"],
      probes_json: { n: 3 },
    },
    {
      cell_id: "ab:identity",
      model: "m",
      variant: "base-vs-cand",
      status: "PASS",
      wall_s: 0,
    },
    {
      cell_id: "speed_decode",
      model: "m",
      variant: "cand.r1",
      status: "FAIL",
      wall_s: 2.5,
      reasons: ["slower"],
    },
  ],
  [MERGE_RUN.run_id]: [
    {
      cell_id: "files_lifecycle",
      model: "inproc",
      variant: "default",
      status: "PASS",
      wall_s: 1,
    },
  ],
};
const TREND = {
  object: "yunshu.qa.trend",
  cell: "ab:speed",
  metric: "decode_tps.delta_pct",
  model: "",
  unit: "%",
  contexts: [],
  points: [
    {
      run_id: "r-1",
      commit: "aaaa1111",
      time: 1_800_000_100,
      value: -1,
      samples: 1,
      noise: 0.5,
      ctx: null,
    },
    {
      run_id: "r-2",
      commit: "bbbb2222",
      time: 1_800_000_300,
      value: 2,
      samples: 1,
      noise: 0.5,
      ctx: null,
    },
    {
      run_id: AB_RUN.run_id,
      commit: "c5c6c7c8",
      time: 1_800_000_500,
      value: -4,
      samples: 1,
      noise: 1,
      ctx: null,
    },
  ],
};

async function mock(page: Page) {
  const errors: string[] = [];
  const seen: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.route("**/v1/**", (route) => {
    const url = new URL(route.request().url());
    const path = url.pathname;
    if (!path.startsWith("/v1/yunshu/qa/"))
      return json(route, { detail: "nf" }, 404);
    seen.push(path + url.search);
    if (path === "/v1/yunshu/qa/runs")
      return json(route, { object: "list", data: [AB_RUN, MERGE_RUN] });
    if (path === "/v1/yunshu/qa/coverage")
      return json(route, {
        runs_considered: 2,
        items: 4,
        by_kind: { route: { PASS: 3, FAIL: 1 } },
        totals: { PASS: 3, FAIL: 1 },
      });
    if (path === "/v1/yunshu/qa/trends")
      return json(route, {
        object: "list",
        data: [
          {
            cell_id: "ab:speed",
            metric: "decode_tps.delta_pct",
            model: "",
            unit: "%",
            kind: "ab",
            points: TREND.points,
          },
        ],
      });
    if (path === "/v1/yunshu/qa/trend") return json(route, TREND);
    if (path === "/v1/yunshu/qa/coverage/trend")
      return json(route, {
        object: "list",
        data: [
          {
            run_id: MERGE_RUN.run_id,
            commit: "0123abcd",
            started: 1_800_000_000,
            tier: "merge",
            counts: { PASS: 4 },
            items: 4,
          },
          {
            run_id: AB_RUN.run_id,
            commit: "c5c6c7c8",
            started: 1_800_000_500,
            tier: "ab",
            counts: { PASS: 2, FAIL: 2 },
            items: 4,
          },
        ],
      });
    const ab = new RegExp(`^/v1/yunshu/qa/ab/([^/]+)$`).exec(path);
    if (ab) return json(route, AB_DETAIL);
    const m = /^\/v1\/yunshu\/qa\/runs\/([^/]+)\/cells$/.exec(path);
    if (m)
      return json(route, {
        object: "list",
        data: CELLS[decodeURIComponent(m[1]!)] ?? [],
      });
    return json(route, { detail: "nf" }, 404);
  });
  return { errors, seen };
}

test.describe("verification page: A/B, receipts, trend, coverage over runs", () => {
  test("an A/B run shows its commits, comparison rows, arm cells and receipts", async ({
    page,
  }) => {
    const { errors, seen } = await mock(page);
    await page.goto(QA_URL);
    const qa = page.getByTestId("qa");
    await expect(qa.getByTestId("qa-ab")).toBeVisible();
    await expect(qa.getByTestId("qa-ab-base")).toHaveText("b1b2b3b4");
    const rows = qa.getByTestId("qa-ab-row");
    await expect(rows).toHaveCount(2);
    await expect(rows.first()).toContainText("decode_tps");
    await expect(rows.first()).toContainText("-4 %");
    await expect(qa.getByTestId("qa-ab-stage")).toHaveCount(2);
    await expect(qa.getByTestId("qa-ab-arm")).toHaveCount(4);
    await expect(qa.getByTestId("qa-receipt")).toHaveCount(3);
    await expect(qa.getByTestId("qa-receipts")).toContainText("ab:speed");
    await expect(seen.some((p) => p.startsWith("/v1/yunshu/qa/ab/"))).toBe(
      true,
    );
    expect(errors).toEqual([]);
  });

  test("the trend chart draws the picked series; coverage over runs has a row per run", async ({
    page,
  }) => {
    const { errors, seen } = await mock(page);
    await page.goto(QA_URL);
    const qa = page.getByTestId("qa");
    await expect(qa.getByTestId("qa-chart").getByRole("img")).toBeVisible();
    // YunUI's SparklineTip: focusable, one sample per run; arrow keys read a run's label and value.
    const tip = qa
      .getByTestId("qa-chart")
      .locator("[data-yunui=sparkline-tip]");
    await expect(tip).toHaveCount(1);
    await tip.focus();
    await tip.press("ArrowLeft");
    await expect(tip.getByText(/ · /)).toBeVisible();
    expect(
      seen.some(
        (p) => p.includes("cell=ab%3Aspeed") || p.includes("cell=ab:speed"),
      ),
    ).toBe(true);
    await expect(qa.getByTestId("qa-coverage-run")).toHaveCount(2);
    await expect(
      qa.getByTestId("qa-coverage-trend").getByRole("img"),
    ).toBeVisible();
    expect(errors).toEqual([]);
  });
});
