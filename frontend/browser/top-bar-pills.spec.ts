import { expect, test, type Page } from "@playwright/test";
import { installEngine } from "./support/chat-fixture";

// Every pill in the top bar is one object: the same height, centred on one line (AppShell's capsules).

async function pills(page: Page) {
  return page.locator("header").evaluate((header) => {
    const all = [
      ...header.querySelectorAll<HTMLElement>(
        "[data-toolbar-capsule], :scope > span, :scope > div:not([role=toolbar]) > div",
      ),
    ].filter((e) => e.getBoundingClientRect().width > 0);
    // outermost only: a pill's inner controls are not pills
    const top = all.filter((e) => !all.some((o) => o !== e && o.contains(e)));
    return top.map((e) => {
      const r = e.getBoundingClientRect();
      const cs = getComputedStyle(e);
      return {
        surface: [cs.borderTopWidth, cs.boxShadow !== "none"].join("/"),
        name:
          e.getAttribute("data-testid") ??
          e.getAttribute("aria-label") ??
          e.tagName,
        h: r.height,
        mid: r.top + r.height / 2,
      };
    });
  });
}

for (const [w, h] of [
  [1440, 900],
  [390, 844],
] as const) {
  for (const hash of ["overview", "models", "docs"]) {
    test(`top-bar pills share one height and centre at ${w} (${hash})`, async ({
      page,
    }) => {
      await installEngine(page);
      await page.setViewportSize({ width: w, height: h });
      await page.goto(`/console/#/${hash}`, { waitUntil: "domcontentloaded" });
      // on a phone the status pill stands on the engine's pages only
      const phoneDocs = w < 640 && hash === "docs";
      await expect(
        page.getByTestId(
          w >= 640
            ? "live-phase"
            : phoneDocs
              ? "mobile-title"
              : "footer-compact",
        ),
      ).toBeVisible();
      await page.waitForTimeout(1500);
      const list = await pills(page);
      expect(list.length).toBeGreaterThanOrEqual(w < 640 ? 3 : 6);
      for (const p of list) {
        expect(
          Math.abs(p.h - list[0].h),
          `${p.name} height ${p.h}`,
          // (AppShell's menu capsule is its 36 px button and the border: 2 px over the others)
        ).toBeLessThanOrEqual(w < 640 ? 2 : 0.5);
        // the same card surface: a 1 px border and the bar's shadow
        expect(p.surface, `${p.name} surface`).toBe(list[0].surface);
        expect(
          Math.abs(p.mid - list[0].mid),
          `${p.name} centre ${p.mid}`,
        ).toBeLessThanOrEqual(0.5);
      }
    });
  }
}
