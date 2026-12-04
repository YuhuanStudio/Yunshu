import { expect, test, type Page } from "@playwright/test";
import { installTables } from "./support/tables-fixture";
import { AUDIT } from "./support/table-audit";

// Every table page with real-length names and ids (a 32-hex tail on each name / id / path, the checkpoint name of a
// real model) at 390 / 1024 / 1440 / 2000: no cell overlaps the next, no content leaves its cell, nothing is clipped at the
// right edge of its card and no table is wider than its card. The default fixtures' short strings hid the entity
// column's intrinsic width (name + id, wider than the card) on every page that used ENTITY_CELL.
test.use({ launchOptions: { ignoreDefaultArgs: ["--hide-scrollbars"] } });

const PAGES: [string, string][] = [
  ["requests", "requests"],
  ["models", "models"],
  ["downloads", "downloads"],
  ["keys", "keys"],
  ["cache", "cache"],
  ["qa", "qa"],
  ["api", "api"],
  ["diagnostics", "diagnostics"],
  ["config", "settings/config"],
];

async function open(page: Page, width: number, hash: string, name: string) {
  await page.setViewportSize({ width, height: 1000 });
  await installTables(page.context(), {
    real: { model: "Qwen4-35B-A3B-oQ4e-mtp" },
  });
  await page.goto(`/console/#/${hash}`);
  if (name === "diagnostics")
    await page
      .locator("button.nav-tab", { hasText: "快取" })
      .first()
      .dispatchEvent("click");
  await page.waitForTimeout(2200);
}

for (const width of [390, 1024, 1440, 2000])
  for (const [name, hash] of PAGES)
    test(`table page ${name} with real-length names at ${width}`, async ({
      page,
    }) => {
      await open(page, width, hash, name);
      // enter animations move cells for a moment: measure the settled layout
      await page.evaluate(() =>
        document.getAnimations().forEach((x) => {
          try {
            x.finish();
          } catch {}
        }),
      );
      await page.waitForTimeout(300);
      const a = await page.evaluate(AUDIT);
      // a phone shows cards instead of a table on some pages (models, keys)
      if (width >= 1024)
        expect(a.tables, "a table is rendered").toBeGreaterThan(0);
      expect(a.out).toEqual([]);
    });
