import { expect, test, type Page } from "@playwright/test";
import { installTables } from "./support/tables-fixture";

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
      const result = await page.evaluate(
        ({ rows, cells }) => {
          const off: { row: number; cell: string; off: number }[] = [];
          let seen = 0;
          document.querySelectorAll(rows).forEach((tr, ri) => {
            const r = tr.getBoundingClientRect();
            if (r.height === 0 || getComputedStyle(tr).visibility === "hidden")
              return;
            const mid = r.top + r.height / 2;
            tr.querySelectorAll(cells).forEach((td) => {
              if (getComputedStyle(td).display === "none") return;
              const rects: DOMRect[] = [];
              const walk = document.createTreeWalker(
                td,
                NodeFilter.SHOW_TEXT | NodeFilter.SHOW_ELEMENT,
              );
              for (let n = walk.nextNode(); n; n = walk.nextNode()) {
                // a hanging secondary (absolute, under the figure) is not on the centre line by design
                let hung = false;
                for (
                  let e: Element | null =
                    n.nodeType === Node.TEXT_NODE
                      ? n.parentElement
                      : (n as Element);
                  e && e !== td;
                  e = e.parentElement
                )
                  if (getComputedStyle(e).position === "absolute") hung = true;
                if (hung) continue;
                if (n.nodeType === Node.TEXT_NODE) {
                  if (!n.textContent!.trim()) continue;
                  const range = document.createRange();
                  range.selectNodeContents(n);
                  rects.push(...range.getClientRects());
                } else if ((n as Element).matches("svg, img"))
                  rects.push((n as Element).getBoundingClientRect());
              }
              const vis = rects.filter((q) => q.height > 0 && q.width > 0);
              if (!vis.length) return;
              seen++;
              const top = Math.min(...vis.map((q) => q.top));
              const bottom = Math.max(...vis.map((q) => q.bottom));
              const d = Math.abs((top + bottom) / 2 - mid);
              if (d > 1.5)
                off.push({
                  row: ri,
                  cell: td.textContent!.trim().slice(0, 24),
                  off: Math.round(d * 10) / 10,
                });
            });
          });
          return { off, seen };
        },
        { rows: target.rows, cells: target.cells },
      );
      expect(result.seen).toBeGreaterThan(3);
      expect(result.off).toEqual([]);
    });
