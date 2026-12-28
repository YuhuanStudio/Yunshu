import { expect, test } from "@playwright/test";
import { installTables } from "./support/tables-fixture";

// The theme toggle sits at the right edge of the floating top bar. With a visible classic scrollbar (about 15 px) its right margin
// must equal the left margin of the left-most pill, and it must not touch or overlap the scrollbar (user, 12-04: a full 38 px
// circle whose shadow looked cut at the right edge).
test.use({
  launchOptions: { ignoreDefaultArgs: ["--hide-scrollbars"] },
});

const TOGGLE = 'header.shell-bar button[aria-label^="切換"]';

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
        const bar = document.querySelector("header.shell-bar") as HTMLElement;
        const toggle = bar.querySelector(toggleSel) as HTMLElement;
        // the control at the right edge is the capsule that holds the toggle
        const t = (
          toggle.closest("[data-toolbar-capsule]") ?? toggle
        ).getBoundingClientRect();
        // the left-most visible pill of the bar (breadcrumb or title) sets the left margin
        const lefts = Array.from(bar.querySelectorAll<HTMLElement>(".bar-pill"))
          .map((el) => el.getBoundingClientRect())
          .filter((r) => r.width > 0);
        const l = lefts.reduce((a, b) => (b.left < a.left ? b : a));
        // the page scroller owns the visible classic scrollbar: its content edge is its border box minus the bar
        const scroller = document.querySelector<HTMLElement>(
          '[data-testid="page-scroll"]',
        )!;
        const sr = scroller.getBoundingClientRect();
        const scrollbar = scroller.offsetWidth - scroller.clientWidth;
        const contentRight = sr.right - scrollbar;
        return {
          scrollbar,
          contentRight,
          rightMargin: contentRight - t.right,
          leftMargin: l.left - sr.left,
          toggleRight: t.right,
        };
      }, TOGGLE);
      expect(m.scrollbar, "visible scrollbar").toBeGreaterThan(0);
      expect(
        Math.abs(m.rightMargin - m.leftMargin),
        JSON.stringify(m),
      ).toBeLessThanOrEqual(1);
      expect(m.toggleRight, JSON.stringify(m)).toBeLessThanOrEqual(
        m.contentRight,
      );
      expect(m.rightMargin, JSON.stringify(m)).toBeGreaterThanOrEqual(0);
    });
