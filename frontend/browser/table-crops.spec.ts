import { mkdirSync } from "node:fs";
import { expect, test, type Page } from "@playwright/test";
import { installTables, json } from "./support/tables-fixture";
import { status } from "./support/audit-fixture";

/**
 * A crop of every console table at 1024 and 390 px (the evidence for a change to how table cells wrap). With TABLE_CROPS=<dir> the
 * crops are written there; without it each table is only checked to exist and to fit its column (no sideways overflow of the table
 * box itself).
 */
const DIR = process.env.TABLE_CROPS;
if (DIR) mkdirSync(DIR, { recursive: true });

interface Target {
  name: string;
  hash: string;
  table: string;
  before?: (page: Page) => Promise<void>;
}
const TARGETS: Target[] = [
  {
    name: "models",
    hash: "models",
    table:
      '[data-testid="models"] :is(table.yunui-table, [data-testid="model-rows-mobile"]):visible',
  },
  { name: "requests", hash: "requests", table: "table.yunui-table >> nth=0" },
  {
    name: "config",
    hash: "settings/config",
    table: "table.yunui-table >> nth=0",
  },
  {
    name: "api",
    hash: "api",
    table: '[data-testid="api-catalog"] table.yunui-table',
  },
  {
    name: "overview-samples",
    hash: "overview",
    table: "table.yunui-table >> nth=0",
    before: async (page) => {
      await page.getByRole("button", { name: "檢視採樣數值" }).click();
    },
  },
  { name: "qa", hash: "qa", table: "table.yunui-table >> nth=0" },
  { name: "cache", hash: "cache", table: "table.yunui-table >> nth=0" },
  {
    name: "keys",
    hash: "keys",
    table: "table.yunui-table:visible, main",
  },
  { name: "downloads", hash: "downloads", table: "table.yunui-table >> nth=0" },
  {
    name: "diagnostics-cache",
    hash: "diagnostics",
    table: "table.yunui-table >> nth=0",
    before: async (page) => {
      await page
        .locator("button.nav-tab", { hasText: "快取" })
        .first()
        .dispatchEvent("click");
    },
  },
];

for (const width of [1024, 390])
  for (const t of TARGETS)
    test(`table crop ${t.name} @${width}`, async ({ page }) => {
      test.setTimeout(60_000);
      test.skip(
        t.name === "overview-samples" && width < 640,
        "the sample table is a desktop view",
      );
      await page.setViewportSize({ width, height: 900 });
      await installTables(page.context());
      await page.route("**/v1/yunshu/status", (r) => r.fulfill(json(status)));
      await page.goto(`/console/#/${t.hash}`);
      await t.before?.(page);
      const table = page.locator(t.table).first();
      await expect(table).toBeVisible({ timeout: 25_000 });
      await page.waitForTimeout(800);
      await table.scrollIntoViewIfNeeded();
      if (DIR)
        await table.screenshot({ path: `${DIR}/${t.name}-${width}.png` });
      const box = await table.boundingBox();
      expect(
        box!.x + box!.width,
        "the table fits the window",
      ).toBeLessThanOrEqual(width + 1);
    });
