import { test } from "@playwright/test";
import { installTables } from "./support/tables-fixture";

// Evidence shots of every table page: TABLE_SHOTS=<dir> TABLE_SHOT_TAG=before|after. Not a gate (skipped without the dir).
const dir = process.env.TABLE_SHOTS;
const tag = process.env.TABLE_SHOT_TAG ?? "after";
const PAGES = [
  "requests",
  "cache",
  "keys",
  "logs",
  "downloads",
  "diagnostics",
  "models",
  "settings/config",
  "api",
  "qa",
  "models/org%2Fqwen-mlx",
];
test.skip(!dir, "set TABLE_SHOTS to take evidence shots");
for (const name of PAGES)
  for (const [width, height] of [
    [1440, 900],
    [390, 844],
  ])
    for (const scheme of ["light", "dark"] as const)
      test(`shot ${name} ${width} ${scheme}`, async ({ page }) => {
        await page.setViewportSize({ width, height });
        await page.emulateMedia({ colorScheme: scheme });
        await page.addInitScript(() =>
          localStorage.setItem("yunshu.console.url", location.origin),
        );
        await installTables(page.context());
        await page.goto(`/console/#/${name}`);
        if (name === "diagnostics")
          await page
            .locator("button.nav-tab", { hasText: "快取" })
            .first()
            .dispatchEvent("click");
        await page.waitForTimeout(1500);
        // bring the table into view (the page scrolls inside the shell, so fullPage would not)
        await page
          .locator("table.yunui-table tbody tr")
          .first()
          .evaluate((el) => el.scrollIntoView({ block: "center" }))
          .catch(() => {});
        await page.waitForTimeout(300);
        await page.screenshot({
          path: `${dir}/${name.replace(/\W+/g, "-")}-${tag}-${width}-${scheme}.png`,
        });
      });
