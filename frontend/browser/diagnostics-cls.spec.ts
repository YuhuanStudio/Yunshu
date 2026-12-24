import { expect, test, type Page } from "@playwright/test";
import { installTables, json } from "./support/tables-fixture";

// The Diagnostics page must not move under the person's eyes: not on the first load (the CPU row used to arrive with /debug/system and
// grow the health checks), and not when an offline engine comes back (the checks used to grow from two rows to seven and the order
// changed). Layout-shift score over the whole scenario, measured by the browser.
const REC = `(() => {
  window.__cls = 0;
  new PerformanceObserver((l) => { for (const e of l.getEntries()) if (!e.hadRecentInput) window.__cls += e.value; })
    .observe({ type: "layout-shift", buffered: true });
})()`;
const cls = (page: Page) => page.evaluate("window.__cls") as Promise<number>;
const SYSTEM = {
  cpu: { percent: 12.5, logical_cores: 12 },
  memory: { total_gb: 128, available_gb: 80 },
};

test("diagnostics: the first load, with /debug/system arriving late, does not shift", async ({
  page,
}) => {
  test.setTimeout(60_000);
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.addInitScript(REC);
  await installTables(page.context());
  await page.route("**/debug/system", async (route) => {
    await new Promise((r) => setTimeout(r, 1200));
    await route.fulfill(json(SYSTEM));
  });
  await page.goto("/console/#/diagnostics");
  await expect(page.getByTestId("health-checks")).toBeVisible();
  await page.waitForTimeout(500);
  const before = await cls(page);
  // the figure is a tile; a check row appears only when the CPU is busy
  await expect(page.getByTestId("resource-readouts")).toContainText("12.5", {
    timeout: 10_000,
  });
  await page.waitForTimeout(1500);
  expect((await cls(page)) - before, "the CPU figure arriving").toBeLessThan(
    0.005,
  );
  expect(await cls(page), "the whole first load").toBeLessThan(0.02);
});

test("diagnostics: an offline engine coming back does not shift the page", async ({
  page,
}) => {
  test.setTimeout(60_000);
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.addInitScript(REC);
  await installTables(page.context());
  let up = false;
  await page.route("**/v1/**", (route) =>
    up
      ? route.fallback()
      : route.fulfill({ status: 502, ...json({ detail: "down" }, 502) }),
  );
  await page.route("**/debug/system", (route) =>
    up
      ? route.fulfill(json(SYSTEM))
      : route.fulfill({ status: 502, ...json({ detail: "down" }, 502) }),
  );
  await page.goto("/console/#/diagnostics");
  await expect(page.getByTestId("health-checks")).toBeVisible();
  await page.waitForTimeout(6000);
  const rowsDown = await page
    .locator('[data-testid="health-checks"] li.py-3')
    .count();
  const before = await cls(page);
  up = true;
  await expect(page.getByTestId("health-verdict")).not.toHaveAttribute(
    "data-level",
    "abnormal",
    { timeout: 20_000 },
  );
  await page.waitForTimeout(4000);
  expect(
    await page.locator('[data-testid="health-checks"] li.py-3').count(),
    "the same rows offline and online",
  ).toBe(rowsDown);
  expect((await cls(page)) - before, "recovery").toBeLessThan(0.005);
});
