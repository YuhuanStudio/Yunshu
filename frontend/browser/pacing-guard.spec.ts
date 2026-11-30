import { devices, expect, test } from "@playwright/test";
import { storm } from "./support/storm";
import {
  expectPacing,
  paceStart,
  paceStop,
  pacingVerdict,
  referencePacing,
} from "./support/pacing";

// The frame-pacing check of live-jump / live-stability must tell a healthy page from a janky one on this host: the same scene passes
// as it is and fails when every frame also burns 50 ms (a test-only busy loop injected into the page, not a build change).
test("pacing guard: the storm overview passes as it is and fails with a 50 ms busy loop per frame", async ({
  browser,
}) => {
  test.setTimeout(90_000);
  const ctx = await browser.newContext({
    ...devices["Desktop Chrome"],
    viewport: { width: 1440, height: 900 },
  });
  const page = await ctx.newPage();
  const idle = await referencePacing(page);
  await storm(page, "");
  await page.goto("/console/#/overview", { waitUntil: "domcontentloaded" });
  await page.waitForTimeout(5000);
  await paceStart(page);
  await page.waitForTimeout(8000);
  const healthy = await paceStop(page);
  expectPacing(healthy, idle);
  // the janky page: a 50 ms busy loop in every animation frame
  await page.evaluate(() => {
    const burn = () => {
      const end = performance.now() + 50;
      while (performance.now() < end);
      requestAnimationFrame(burn);
    };
    requestAnimationFrame(burn);
  });
  await paceStart(page);
  await page.waitForTimeout(8000);
  const janky = await paceStop(page);
  const verdict = pacingVerdict(janky, idle);
  expect(verdict.failures.length, JSON.stringify(verdict)).toBeGreaterThan(0);
  expect(() => expectPacing(janky, idle)).toThrow();
  await ctx.close();
});
