import { test } from "@playwright/test";
import { mkdirSync } from "node:fs";
import { installTables } from "./support/tables-fixture";

// Evidence shots of every table page with real-length names: TABLE_REAL_SHOTS=<dir>. Not a gate.
const dir = process.env.TABLE_REAL_SHOTS;
test.skip(!dir, "set TABLE_REAL_SHOTS to take evidence shots");
test.use({ launchOptions: { ignoreDefaultArgs: ["--hide-scrollbars"] } });
const PAGES = [
  "requests",
  "models",
  "downloads",
  "keys",
  "cache",
  "qa",
  "api",
  "diagnostics",
  "settings/config",
];
for (const name of PAGES)
  for (const [width, height] of [
    [390, 844],
    [1024, 800],
    [1440, 900],
    [2000, 1000],
  ])
    test(`shot ${name} ${width}`, async ({ page, browserName }) => {
      mkdirSync(dir!, { recursive: true });
      await page.setViewportSize({ width, height });
      await installTables(page.context(), {
        real: { model: "Qwen4-35B-A3B-oQ4e-mtp" },
      });
      await page.goto(`/console/#/${name}`);
      if (name === "diagnostics")
        await page
          .locator("button.nav-tab", { hasText: "快取" })
          .first()
          .dispatchEvent("click");
      await page.waitForTimeout(2000);
      const row = page.locator("table tbody tr").first();
      if (await row.count())
        await row.evaluate((el) => el.scrollIntoView({ block: "center" }));
      await page.waitForTimeout(300);
      await page.screenshot({
        path: `${dir}/${browserName}-${name.replace(/\W+/g, "-")}-${width}.png`,
      });
    });
