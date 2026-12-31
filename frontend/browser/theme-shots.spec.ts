import { test } from "@playwright/test";
import { mkdirSync } from "node:fs";
import { installTables } from "./support/tables-fixture";

// Evidence shots of the four theme choices: THEME_SHOTS=<dir>. Not a gate (skipped without the dir).
const dir = process.env.THEME_SHOTS;
test.skip(!dir, "set THEME_SHOTS to take evidence shots");
test.use({ launchOptions: { ignoreDefaultArgs: ["--hide-scrollbars"] } });

const CHOICES = ["light", "dark", "true-black", "system"] as const;
const CASES = [
  ["overview", "", 1440, 900],
  ["overview", "", 390, 844],
  ["requests", "requests", 1440, 900],
  ["requests", "requests", 2000, 1000],
  ["requests", "requests", 390, 844],
] as const;

for (const choice of CHOICES)
  for (const [name, hash, width, height] of CASES)
    test(`shot ${name} ${width} ${choice}`, async ({ page, browserName }) => {
      mkdirSync(dir!, { recursive: true });
      await page.setViewportSize({ width, height });
      // "system" follows the OS: shoot it under both.
      await page.emulateMedia({ colorScheme: "light" });
      await page.addInitScript((c) => {
        localStorage.setItem("yunshu.console.url", location.origin);
        localStorage.setItem("yunshu.console.theme", c);
      }, choice);
      await installTables(page.context());
      await page.goto(`/console/#/${hash}`);
      await page.waitForTimeout(1800);
      const base = `${dir}/${browserName}-${name}-${width}-${choice}`;
      await page.screenshot({ path: `${base}.png` });
      if (name === "overview" && width <= 1440) {
        if (width < 800)
          await page.getByRole("button", { name: "開啟導覽" }).click();
        await page
          .locator(
            width < 800
              ? "[data-theme-toggle] button"
              : "[data-yunui=app-shell] > header [data-theme-toggle] button",
          )
          .first()
          .click();
        await page.waitForTimeout(400);
        await page.screenshot({ path: `${base}-dropdown.png` });
      }
    });

test("shot system under an OS dark scheme", async ({ page, browserName }) => {
  mkdirSync(dir!, { recursive: true });
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.emulateMedia({ colorScheme: "dark" });
  await page.addInitScript(() => {
    localStorage.setItem("yunshu.console.url", location.origin);
    localStorage.setItem("yunshu.console.theme", "system");
  });
  await installTables(page.context());
  await page.goto("/console/#/requests");
  await page.waitForTimeout(1800);
  await page.screenshot({
    path: `${dir}/${browserName}-requests-1440-system-osdark.png`,
  });
});
