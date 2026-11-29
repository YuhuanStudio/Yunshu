import { expect, test, type Page } from "@playwright/test";
import { installTables } from "./support/tables-fixture";
import { centreOffsets } from "./support/row-align";

// Every cell of a table row centres on the row's middle line (user, 2026-11-29: 「你連高度中軸對齊都不對？？」, the
// Models state cell sat 4 px high). Measured on what the eye sees, text and icons, not boxes, so an empty progress
// track or a hanging sub-label cannot hide a misalignment. Runs on every console table page with fixture rows.
type Target = {
  name: string;
  hash: string;
  rows: string;
  cells: string;
  /** open the view that holds the table (a tab) */
  before?: (page: Page) => Promise<void>;
};
const PAGES: Target[] = [
  {
    name: "requests",
    hash: "requests",
    rows: "table.yunui-table tbody tr:not([aria-hidden=true])",
    cells: ":scope > td",
  },
  {
    name: "models",
    hash: "models",
    rows: '[data-testid="models"] table.yunui-table tbody tr',
    cells: ":scope > td",
  },
  {
    name: "observe",
    hash: "requests",
    rows: "[data-testid=observe-row]",
    cells: ":scope > td",
  },
  {
    name: "config",
    hash: "settings/config",
    rows: "table.yunui-table tbody tr",
    cells: ":scope > td",
  },
  {
    name: "api",
    hash: "api",
    rows: "table.yunui-table tbody tr",
    cells: ":scope > td",
  },
  {
    name: "overview",
    hash: "overview",
    rows: "table.yunui-table tbody tr",
    cells: ":scope > td",
    before: async (page) => {
      await page.getByRole("button", { name: "檢視採樣數值" }).click();
    },
  },
  {
    name: "model-detail",
    hash: "models/org%2Fqwen-mlx",
    rows: "[data-testid=model-recent] tbody tr",
    cells: ":scope > td",
  },
  {
    name: "qa",
    hash: "qa",
    rows: "table.yunui-table tbody tr",
    cells: ":scope > td",
  },
  {
    name: "cache",
    hash: "cache",
    rows: "table.yunui-table tbody tr",
    cells: ":scope > td",
  },
  {
    name: "keys",
    hash: "keys",
    rows: "table.yunui-table tbody tr",
    cells: ":scope > td",
  },
  {
    name: "logs",
    hash: "logs",
    rows: "[data-testid=logs-scroller] [data-row-actions]",
    cells: ":scope > *:not(button)",
  },
  {
    name: "downloads",
    hash: "downloads",
    rows: "table.yunui-table tbody tr",
    cells: ":scope > td",
  },
  {
    name: "diagnostics",
    hash: "diagnostics",
    rows: "table.yunui-table tbody tr",
    cells: ":scope > td",
    before: async (page) => {
      await page
        .locator("button.nav-tab", { hasText: "快取" })
        .first()
        .dispatchEvent("click");
    },
  },
];

for (const target of PAGES)
  for (const width of [1440, 1100])
    test(`${target.name} table cells share one centre line at ${width} px`, async ({
      page,
    }) => {
      await page.setViewportSize({ width, height: 900 });
      await page.addInitScript(() =>
        localStorage.setItem("yunshu.console.url", location.origin),
      );
      await installTables(page.context());
      await page.goto(`/console/#/${target.hash}`);
      await target.before?.(page);
      const rows = page.locator(target.rows);
      await expect(rows.first()).toBeVisible({ timeout: 25_000 });
      if (target.name === "requests")
        await page
          .getByRole("tab", { name: /^(全部|All)$/ })
          .first()
          .click()
          .catch(() => {});
      await page.waitForTimeout(600);
      const result = await centreOffsets(page, target);
      expect(result.seen).toBeGreaterThan(3);
      expect(result.off).toEqual([]);
    });
