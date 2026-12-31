import { expect, test } from "@playwright/test";
import { installTables } from "./support/tables-fixture";

// Phone: every console table fits 390 px without sideways scrolling, its row name truncates (never wraps to a
// tall cell or pushes the row wider), and the row's status stays visible. Yunxin's MobileProviderCard composition.
type Target = {
  name: string;
  hash?: string;
  /** the row's name element (one line, truncated with an ellipsis) */
  nameSel?: string;
  /** the row's status/primary-state element (must be inside the viewport) */
  statusSel?: string;
  before?: (page: import("@playwright/test").Page) => Promise<void>;
};
const PAGES: Target[] = [
  { name: "requests" },
  { name: "cache" },
  { name: "keys" },
  { name: "logs" },
  {
    name: "downloads",
    nameSel:
      "[data-testid=download-row] [data-yunui=model-entity] div.font-medium",
    statusSel: "[data-testid=download-row] [data-state-cell]",
  },
  {
    name: "diagnostics",
    nameSel: "table.yunui-table td [data-yunui=model-entity] div.font-medium",
    before: async (page) => {
      await page
        // the engine's own tab row has one of that name too
        .getByRole("navigation", { name: "診斷類別" })
        .locator("button.nav-tab", { hasText: "快取" })
        .dispatchEvent("click");
    },
  },
  { name: "models" },
  { name: "config", hash: "settings/config" },
  { name: "api" },
  { name: "qa" },
  { name: "model-detail", hash: "models/org%2Fqwen-mlx" },
];

for (const target of PAGES)
  test(`${target.name} fits a phone without sideways scroll`, async ({
    page,
  }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.addInitScript(() =>
      localStorage.setItem("yunshu.console.url", location.origin),
    );
    await installTables(page.context());
    await page.goto(`/console/#/${target.hash ?? target.name}`);
    await target.before?.(page);
    await page.waitForTimeout(1500);
    const g = await page.evaluate(
      ({ nameSel, statusSel }) => {
        const vw = window.innerWidth;
        const overflowing = [...document.querySelectorAll("table.yunui-table")]
          .filter((t) => (t as HTMLElement).offsetParent)
          .map((t) => {
            const box = (
              t.parentElement as HTMLElement
            ).getBoundingClientRect();
            return {
              wider: t.getBoundingClientRect().width - box.width,
              right: t.getBoundingClientRect().right,
            };
          })
          .filter((m) => m.wider > 1 || m.right > vw + 1);
        const name = nameSel
          ? [...document.querySelectorAll<HTMLElement>(nameSel)].filter(
              (e) => e.offsetParent,
            )
          : [];
        const status = statusSel
          ? [...document.querySelectorAll<HTMLElement>(statusSel)].filter(
              (e) => e.offsetParent,
            )
          : [];
        return {
          pageScroll: document.documentElement.scrollWidth - vw,
          overflowing,
          // a name stays on one line with an ellipsis (its full text is in the entity title), never a tall cell
          nameWraps: name.every(
            (e) =>
              getComputedStyle(e).whiteSpace === "nowrap" &&
              getComputedStyle(e).textOverflow === "ellipsis" &&
              e.getBoundingClientRect().height <= 24,
          ),
          names: name.length,
          statusInside: status.every((e) => {
            const r = e.getBoundingClientRect();
            return r.left >= 0 && r.right <= vw + 1;
          }),
          statuses: status.length,
        };
      },
      { nameSel: target.nameSel, statusSel: target.statusSel },
    );
    expect(g.pageScroll).toBeLessThanOrEqual(1);
    expect(g.overflowing).toEqual([]);
    if (target.nameSel) {
      expect(g.names).toBeGreaterThan(0);
      expect(g.nameWraps, "name one line + ellipsis").toBe(true);
    }
    if (target.statusSel) {
      expect(g.statuses).toBeGreaterThan(0);
      expect(g.statusInside).toBe(true);
    }
  });
