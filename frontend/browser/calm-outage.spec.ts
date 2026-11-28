import { expect, test, type Page } from "@playwright/test";

/**
 * An unreachable engine under `--engine auto` is routine (restart, switch, measurement pause): every page
 * reads it as waiting, never as a health fault. The console's own routes answer; the engine routes 502.
 */
async function away(page: Page, list: Record<string, unknown>) {
  const engines = {
    object: "yunshu.console.engines",
    mode: "auto",
    selected: null,
    pinned: null,
    waiting: true,
    data: [],
    ...list,
  };
  await page.route("**/v1/yunshu/console/engines", (r) =>
    r.fulfill({ json: engines }),
  );
  await page.route("**/console/api/engines", (r) =>
    r.fulfill({ json: engines }),
  );
  await page.route("**/v1/yunshu/console", (r) =>
    r.fulfill({
      json: {
        object: "yunshu.console",
        recording: true,
        up: false,
        since: (Date.now() - 5_000) / 1000,
        outages: { count: 3, median_down_s: 25 },
      },
    }),
  );
  await page.route(/\/v1\/(?!yunshu\/console).*/, (r) =>
    r.fulfill({
      status: 502,
      json: {
        error: { message: "engine_unreachable", code: "engine_unreachable" },
      },
    }),
  );
  await page.route("**/health", (r) => r.fulfill({ status: 502, body: "" }));
}

test("a measurement pause reads as paused: neutral banner, no health fault anywhere", async ({
  page,
}) => {
  await away(page, { pause: { reason: "speed job", until: null } });
  await page.goto("/console/#/diagnostics");
  const calm = page.getByTestId("outage-calm");
  await expect(calm).toBeVisible({ timeout: 25_000 });
  await expect(calm).toHaveAttribute("data-kind", "paused");
  await expect(calm).toContainText("speed job");
  await expect(page.getByTestId("health-verdict")).toHaveAttribute(
    "data-level",
    "waiting",
  );
  await expect(page.getByTestId("offline-line")).toHaveCount(0);
  // one calm state in the cards too: no "Cannot reach", no "Failed", no "did not respond" while paused
  const body = page.getByTestId("diagnostics");
  await expect(body).not.toContainText("無法連線到引擎");
  await expect(body).not.toContainText("沒有回應");
  await expect(body).not.toContainText("讀取失敗");
  await expect(body).toContainText("自動恢復");
  for (const hash of ["#/overview", "#/models", "#/cache", "#/settings"]) {
    await page.evaluate((h) => (location.hash = h), hash);
    await expect(page.getByTestId("outage-calm")).toBeVisible();
    await expect(page.getByTestId("outage-down")).toHaveCount(0);
  }
});

test("a restart reads as restarting, and only a long outage escalates", async ({
  page,
}) => {
  await away(page, {});
  await page.goto("/console/#/requests");
  const calm = page.getByTestId("outage-calm");
  await expect(calm).toBeVisible({ timeout: 25_000 });
  await expect(calm).toHaveAttribute("data-kind", "restarting");
  await expect(page.getByTestId("outage-down")).toHaveCount(0);
});

for (const [name, list] of [
  ["a measurement pause", { pause: { reason: "speed job", until: null } }],
  ["a restart", {}],
] as const)
  test(`${name}: one state is one alert, no toast, no second bar, and the overview does not say Healthy`, async ({
    page,
  }) => {
    await away(page, list);
    await page.goto("/console/#/overview");
    const calm = page.getByTestId("outage-calm");
    await expect(calm).toBeVisible({ timeout: 25_000 });
    // give a late "engine unreachable" toast every chance to show
    await page.waitForTimeout(4000);
    const layer = page.getByTestId("alert-layer");
    // exactly one alert in the layer (its direct children): the calm banner (the age of the data is inside it, not a bar under it)
    await expect(layer.locator(":scope > *")).toHaveCount(1);
    await expect(page.getByTestId("engine-needed")).toHaveCount(0);
    await expect(page.getByTestId("offline-line")).toHaveCount(0);
    await expect(
      page.locator("[data-sonner-toast], [data-yunui=toast]"),
    ).toHaveCount(0);
    // compact: one Banner, never a stack that can cover a details panel
    const box = await layer.boundingBox();
    expect(box!.height).toBeLessThan(150);
    // the health line is paused / reconnecting, not Healthy
    const health = page.getByTestId("health-verdict");
    await expect(health).toHaveAttribute("data-level", /away|waiting/);
    await expect(health).toHaveText(/^(已暫停|重新連線中)/);
    // and the Requests page keeps its bottom clear of the layer (nothing under it is hidden)
    await page.evaluate(() => (location.hash = "#/requests"));
    // its tiles say the state in words, never a dash, and the footer is not a fault (no HTTP code)
    await expect(page.getByTestId("requests")).toContainText(
      /暫停中|引擎重啟中/,
    );
    await expect(page.getByTestId("requests")).not.toContainText("HTTP 502");
    await expect(layer.locator(":scope > *")).toHaveCount(1);
  });
