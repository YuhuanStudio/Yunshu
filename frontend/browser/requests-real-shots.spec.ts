import { test } from "@playwright/test";
import { mkdirSync } from "node:fs";

// Screenshots of the Requests page against a running console (vite proxy to it): REAL_SHOTS=<dir> with
// PLAYWRIGHT_BASE_URL pointing at a vite that proxies to the real server. Not a gate.
const dir = process.env.REAL_SHOTS;
test.skip(!dir, "set REAL_SHOTS to take real-engine shots");
test.use({ launchOptions: { ignoreDefaultArgs: ["--hide-scrollbars"] } });

for (const width of [1024, 1440, 2000])
  test(`real requests at ${width}`, async ({ page, browserName }) => {
    mkdirSync(dir!, { recursive: true });
    await page.setViewportSize({ width, height: 1000 });
    await page.emulateMedia({ colorScheme: "dark" });
    await page.addInitScript(() => {
      localStorage.setItem("yunshu.console.url", location.origin);
      localStorage.setItem("yunshu.console.theme", "light");
    });
    await page.goto("/console/#/requests");
    await page.waitForTimeout(4000);
    await page
      .getByText("已結束", { exact: true })
      .first()
      .click()
      .catch(() => {});
    await page.waitForTimeout(1500);
    await page.screenshot({
      path: `${dir}/${browserName}-real-requests-${width}.png`,
    });
  });
