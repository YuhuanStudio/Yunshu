import { expect, test, type Page, type Route } from "@playwright/test";

const QA_URL = "/console/#/qa";
const json = (route: Route, body: unknown, status = 200) =>
  route.fulfill({
    status,
    contentType: "application/json",
    body: JSON.stringify(body),
  });

const RUNS = [
  {
    run_id: "20261115-120000-abc12345-inproc",
    tier: "merge",
    device: "inproc",
    verdict: "FAIL",
    commit_sha: "abc12345deadbeef",
    started: 1_800_000_100,
    wall_s: 12.5,
    cells: { PASS: 7, FAIL: 1 },
  },
  {
    run_id: "20261115-110000-0123abcd-inproc",
    tier: "merge",
    device: "inproc",
    verdict: "PASS",
    commit_sha: "0123abcdcafe0000",
    started: 1_800_000_000,
    wall_s: 11,
    cells: { PASS: 8 },
  },
];
const CELLS: Record<string, unknown[]> = {
  [RUNS[0]!.run_id]: [
    { cell_id: "files_lifecycle", model: "inproc", status: "PASS", wall_s: 1 },
    {
      cell_id: "chat_wire",
      model: "m",
      status: "FAIL",
      wall_s: 2,
      reasons: ["step 0 POST /v1/chat/completions: status 500, expected [200]"],
    },
  ],
  [RUNS[1]!.run_id]: [
    { cell_id: "files_lifecycle", model: "inproc", status: "PASS", wall_s: 1 },
  ],
};

async function mock(page: Page, qa: "ok" | 404 = "ok") {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.route("**/v1/**", (route) => {
    const path = new URL(route.request().url()).pathname;
    if (!path.startsWith("/v1/yunshu/qa/"))
      return json(route, { detail: "nf" }, 404);
    if (qa === 404)
      return json(route, { error: { code: "qa_not_configured" } }, 404);
    if (path === "/v1/yunshu/qa/runs")
      return json(route, { object: "list", data: RUNS });
    if (path === "/v1/yunshu/qa/coverage")
      return json(route, {
        runs_considered: 2,
        items: 10,
        by_kind: { route: { PASS: 3, FAIL: 1 }, cli: { PASS: 5, EXCLUDED: 1 } },
        totals: { PASS: 8, FAIL: 1, EXCLUDED: 1 },
      });
    const m = /^\/v1\/yunshu\/qa\/runs\/([^/]+)\/cells$/.exec(path);
    if (m)
      return json(route, {
        object: "list",
        data: CELLS[decodeURIComponent(m[1]!)] ?? [],
      });
    return json(route, { detail: "nf" }, 404);
  });
  return errors;
}

test.describe("verification page", () => {
  test("shows the latest verdict, the failing cell with its reason, and coverage per kind", async ({
    page,
  }) => {
    const errors = await mock(page);
    await page.goto(QA_URL);
    const qa = page.getByTestId("qa");
    await expect(qa.getByTestId("qa-run")).toHaveCount(2);
    // The verdict is a status dot: its word is the accessible name, not cell text.
    await expect(
      qa.getByTestId("qa-run").first().getByRole("img", { name: "失敗" }),
    ).toBeVisible();
    await expect(qa.getByTestId("qa-run").first()).toContainText("abc12345");
    await expect(qa.getByTestId("qa-run").first()).toContainText("7 / 8");
    // the newest run is selected: only its non-green cell is listed, with the reason
    const failing = qa.getByTestId("qa-failing");
    await expect(failing).toContainText("chat_wire");
    await expect(failing).toContainText("status 500");
    await expect(failing).not.toContainText("files_lifecycle");
    // selecting the green run says so
    await qa.getByTestId("qa-run").nth(1).click();
    await expect(qa.getByTestId("qa-green")).toContainText("1");
    await expect(qa.getByTestId("qa-coverage-kind")).toHaveCount(2);
    await expect(qa.getByTestId("qa-coverage-kind").first()).toContainText(
      "cli",
    );
    expect(errors).toEqual([]);
  });

  test("a run with no recorded checks is not called passed", async ({
    page,
  }) => {
    await mock(page);
    await page.route("**/v1/yunshu/qa/runs/*/cells", (route) =>
      json(route, { object: "list", data: [] }),
    );
    await page.goto(QA_URL);
    await expect(page.getByTestId("qa-no-cells")).toContainText(
      "沒有記錄任何項目",
    );
    await expect(page.getByTestId("qa-green")).toHaveCount(0);
  });

  test("an engine without a result store shows the evaluations alone", async ({
    page,
  }) => {
    const errors = await mock(page, 404);
    await page.goto(QA_URL);
    await expect(page.getByTestId("quality-page")).toBeVisible();
    // a setting for developers is explained in the guide, not to everybody on this page
    await expect(page.getByTestId("qa")).not.toContainText("YUNSHU_");
    expect(errors).toEqual([]);
  });

  test("it is one of the engine's tabs", async ({ page }) => {
    await mock(page);
    await page.goto(QA_URL);
    await expect(
      page
        .getByTestId("engine-side")
        .getByRole("link", { name: "品質驗證", exact: true }),
    ).toHaveAttribute("aria-current", "page");
  });
});
