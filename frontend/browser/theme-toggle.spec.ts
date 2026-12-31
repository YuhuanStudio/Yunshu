import { expect, test } from "@playwright/test";
import { installTables } from "./support/tables-fixture";

// The theme toggle stands as far from the bar's right end as the left-most pill from its left end, and at the same place on
// every page: a scrollbar inside a page does not move it (user, 12-29: the bar jumped between the chat and the engine).
test.use({
  launchOptions: { ignoreDefaultArgs: ["--hide-scrollbars"] },
});

const TOGGLE = '[data-yunui=app-shell] > header button[aria-label^="切換"]';

// The phone header has no theme pill (it lives in the drawer), so the margin check covers the wide header only.
for (const width of [1440, 1280])
  for (const scheme of ["dark", "light"] as const)
    test(`theme toggle margins match at ${width} px, ${scheme}`, async ({
      page,
    }) => {
      await page.setViewportSize({ width, height: 900 });
      await page.emulateMedia({ colorScheme: scheme });
      await page.addInitScript(() =>
        localStorage.setItem("yunshu.console.url", location.origin),
      );
      await installTables(page.context());
      await page.goto("/console/#/requests");
      await expect(page.locator(TOGGLE)).toBeVisible({ timeout: 25_000 });
      await expect(
        page.locator("table.yunui-table tbody tr").first(),
      ).toBeVisible({ timeout: 25_000 });
      const m = await page.evaluate((toggleSel) => {
        const bar = document.querySelector(
          "[data-yunui=app-shell] > header",
        ) as HTMLElement;
        const toggle = bar.querySelector(toggleSel) as HTMLElement;
        // the control at the right edge is the capsule that holds the toggle
        const t = (
          toggle.closest("[data-toolbar-capsule]") ?? toggle
        ).getBoundingClientRect();
        // the left-most visible pill of the bar (breadcrumb or title) sets the left margin
        const lefts = Array.from(
          bar.querySelectorAll<HTMLElement>(
            ":scope > span, :scope > div:not([role=toolbar]) > div",
          ),
        )
          .map((el) => el.getBoundingClientRect())
          .filter((r) => r.width > 0);
        const l = lefts.reduce((a, b) => (b.left < a.left ? b : a));
        // measured on the bar, not the panel: YunUI's AppShell runs it to the window's edge, past the panel (DECISIONS 25b)
        const end = bar.getBoundingClientRect();
        return {
          rightMargin: end.right - t.right,
          leftMargin: l.left - end.left,
          pastWindow: end.right - window.innerWidth,
          toggleRight: t.right,
        };
      }, TOGGLE);
      expect(m.rightMargin, JSON.stringify(m)).toBeGreaterThan(0);
      expect(
        Math.abs(m.rightMargin - m.leftMargin),
        JSON.stringify(m),
      ).toBeLessThanOrEqual(1);
      expect(m.pastWindow, JSON.stringify(m)).toBe(0);
      // the chat keeps it where the engine page has it
      await page.goto("/console/#/playground");
      await expect(page.locator(TOGGLE)).toBeVisible();
      await expect
        .poll(() =>
          page
            .locator(TOGGLE)
            .evaluate(
              (e) =>
                (
                  e.closest("[data-toolbar-capsule]") ?? e
                ).getBoundingClientRect().right,
            ),
        )
        .toBe(m.toggleRight);
    });
