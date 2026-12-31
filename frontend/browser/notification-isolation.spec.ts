import { expect, test, type Page } from "@playwright/test";

const status = {
  object: "yunshu.status",
  version: "fixture",
  state: "ready",
  uptime_s: 100,
  models: [],
  load_error: null,
  memory: { active_gb: 12, cache_gb: 0, peak_gb: 12, total_gb: 64 },
  requests: { active: 0, queued: 0, prefill: 0, decode: 0, items: [] },
  last: null,
  throughput: {
    window_s: 60,
    requests: 0,
    prompt_tokens: 0,
    completion_tokens: 0,
    live_decode_tps: null,
    cold_prefill_tps: null,
    window_decode_tps: null,
  },
};
async function switchConnection(page: Page, token = "") {
  await page.evaluate(() => (location.hash = "#/settings/connection"));
  await page
    .getByLabel("服務位址", { exact: true })
    .fill(`${new URL(page.url()).origin}/server-b`);
  await page.getByLabel("存取權杖", { exact: true }).fill(token);
  await page.getByRole("button", { name: "儲存並連線", exact: true }).click();
}

for (const kind of ["url", "token"] as const) {
  test(`switching ${kind} does not announce another service's restart or download`, async ({
    page,
  }) => {
    let aDownloads = 0,
      bDownloads = 0,
      bStatus = 0;
    await page.route("**/v1/**", (route) => {
      const req = route.request(),
        path = new URL(req.url()).pathname;
      const b =
        kind === "url"
          ? path.startsWith("/server-b/")
          : req.headers()["authorization"] === "Bearer service-b";
      if (path.endsWith("/status")) {
        if (b) bStatus++;
        return route.fulfill({ json: { ...status, uptime_s: b ? 2 : 100 } });
      }
      if (path.endsWith("/downloads")) {
        if (b) bDownloads++;
        else aDownloads++;
        return route.fulfill({
          json: {
            downloads: [
              {
                id: "same-id",
                repo: "org/model",
                state: b ? "done" : "running",
                error: null,
              },
            ],
          },
        });
      }
      return route.fulfill({ status: 404, json: { detail: "fixture" } });
    });
    await page.goto("/console/#/overview");
    await expect(page.getByTestId("health-verdict")).toHaveAttribute(
      "data-level",
      "ok",
    );
    await expect.poll(() => aDownloads).toBeGreaterThan(0);
    await expect(
      page.locator('[data-testid="bell"] button > span'),
    ).toBeHidden();
    if (kind === "url") await switchConnection(page);
    else {
      await page.evaluate(() => (location.hash = "#/settings/connection"));
      await page.getByLabel("存取權杖", { exact: true }).fill("service-b");
      await page
        .getByRole("button", { name: "儲存並連線", exact: true })
        .click();
    }
    await expect.poll(() => bDownloads).toBeGreaterThan(0);
    await page.evaluate(() => (location.hash = "#/overview"));
    await expect
      .poll(() => bStatus, { timeout: 8000 })
      .toBeGreaterThanOrEqual(2);
    await expect(
      page.locator('[data-testid="bell"] button > span'),
    ).toBeHidden();
    await expect(page.getByText(/引擎已重新啟動/)).toHaveCount(0);
  });
}

test("changing credentials does not inherit the previous unread list", async ({
  page,
}) => {
  let uptime = 100,
    bStatus = 0;
  await page.route("**/v1/**", (route) => {
    if (new URL(route.request().url()).pathname.endsWith("/status")) {
      if (route.request().headers()["authorization"] === "Bearer service-b")
        bStatus++;
      return route.fulfill({ json: { ...status, uptime_s: uptime } });
    }
    return route.fulfill({ status: 404, json: { detail: "fixture" } });
  });
  await page.goto("/console/#/overview");
  await expect(page.getByTestId("health-verdict")).toHaveAttribute(
    "data-level",
    "ok",
  );
  await page.getByRole("button", { name: "暫停更新", exact: true }).click();
  uptime = 2;
  await page.getByRole("button", { name: "重新整理", exact: true }).click();
  await expect(
    page.locator('[data-testid="bell"] button > span'),
  ).toBeVisible();
  await page.evaluate(() => (location.hash = "#/settings/connection"));
  const field = page.getByLabel("存取權杖", { exact: true });
  await expect(async () => {
    await field.fill("service-b");
    expect(await field.inputValue()).toBe("service-b");
  }).toPass();
  await page.getByRole("button", { name: "儲存並連線", exact: true }).click();
  await expect.poll(() => bStatus).toBeGreaterThan(0);
  await expect(page.locator('[data-testid="bell"] button > span')).toBeHidden();
});

test("the count at the bell's corner is whole", async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  let done = false;
  await page.route("**/v1/**", (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path.endsWith("/status")) return route.fulfill({ json: status });
    if (path.endsWith("/downloads"))
      return route.fulfill({
        json: {
          downloads: [
            {
              id: "a",
              repo: "org/model",
              state: done ? "done" : "running",
              error: null,
            },
          ],
        },
      });
    return route.fulfill({ status: 404, json: { detail: "fixture" } });
  });
  await page.goto("/console/#/downloads");
  await expect(page.getByText("org/model").first()).toBeVisible();
  done = true;
  const count = page.getByTestId("bell").locator("button > span");
  await expect(count).toHaveText("1", { timeout: 20_000 });
  if (process.env.OUT)
    await page.screenshot({
      path: `${process.env.OUT}/bell.png`,
      clip: { x: 1100, y: 0, width: 340, height: 60 },
    });
  // nothing between it and the window that cuts and is smaller than it
  const cut = await count.evaluate((el) => {
    const box = el.getBoundingClientRect();
    for (let p = el.parentElement; p; p = p.parentElement) {
      if (getComputedStyle(p).overflow === "visible") continue;
      const b = p.getBoundingClientRect();
      if (
        box.top < b.top - 0.5 ||
        box.right > b.right + 0.5 ||
        box.left < b.left - 0.5 ||
        box.bottom > b.bottom + 0.5
      )
        return p.className;
    }
    return null;
  });
  expect(cut).toBeNull();
});
