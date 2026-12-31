import { test } from "@playwright/test";
import { mkdirSync } from "node:fs";
import { installTables } from "./support/tables-fixture";

// Before/after evidence shots of the pages built from YunUI: YUNUI_SHOTS=<dir>. Not a gate (skipped without the dir).
const dir = process.env.YUNUI_SHOTS;
test.skip(!dir, "set YUNUI_SHOTS to take evidence shots");
test.use({ launchOptions: { ignoreDefaultArgs: ["--hide-scrollbars"] } });

const PAGES = [
  ["overview", ""],
  ["models", "models"],
  ["requests", "requests"],
  ["settings", "settings"],
  ["service", "service"],
  ["keys", "keys"],
  ["cache", "cache"],
  ["studio", "studio"],
] as const;

for (const theme of ["light", "dark"] as const)
  for (const [name, hash] of PAGES)
    test(`shot ${name} ${theme}`, async ({ page, browserName }) => {
      mkdirSync(dir!, { recursive: true });
      await page.setViewportSize({ width: 1440, height: 900 });
      await page.emulateMedia({ colorScheme: theme });
      await page.addInitScript((c) => {
        localStorage.setItem("yunshu.console.url", location.origin);
        localStorage.setItem("yunshu.console.theme", c);
      }, theme);
      await installTables(page.context());
      await page.goto(`/console/#/${hash}`);
      await page.waitForTimeout(2000);
      await page.screenshot({
        path: `${dir}/${browserName}-${name}-${theme}.png`,
      });
    });
