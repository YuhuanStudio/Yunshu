import { expect, test } from "@playwright/test";
import { replay } from "./support/real-load";

// A live lane keeps its height whether it holds a request or is vacant. Below 768 px a filled row is 76.5-77 px (two lines, padding,
// border) while the vacant slot was a fixed 72 px: a request that ended shrank its lane by 5 px and every row below it moved up
// (the phone Requests page under a burst; real-load-replay.spec.ts catches the visible result). Desktop rows are 60 px = the slot.
for (const width of [360, 390, 700, 767, 768, 1440])
  test(`requests at ${width} px: a vacant lane is as tall as a filled one`, async ({
    browser,
  }) => {
    test.setTimeout(60_000);
    const ctx = await browser.newContext({ viewport: { width, height: 900 } });
    const page = await ctx.newPage();
    await replay(page, "burst", 3);
    await page.goto("/console/#/requests", { waitUntil: "domcontentloaded" });
    const rows = new Set<number>();
    const slots = new Set<number>();
    for (let i = 0; i < 24; i++) {
      await page.waitForTimeout(500);
      const seen = await page.evaluate(() =>
        [...document.querySelectorAll<HTMLElement>("tr.live-request-slot")].map(
          (t) =>
            [
              t.hasAttribute("data-request-id"),
              t.getBoundingClientRect().height,
            ] as const,
        ),
      );
      for (const [filled, h] of seen)
        (filled ? rows : slots).add(Math.round(h * 2) / 2);
    }
    expect(rows.size, "filled lanes were observed").toBeGreaterThan(0);
    expect(slots.size, "vacant lanes were observed").toBeGreaterThan(0);
    const all = [...rows, ...slots];
    expect(
      Math.max(...all) - Math.min(...all),
      `filled ${[...rows]} vs vacant ${[...slots]} px`,
    ).toBeLessThanOrEqual(0.5);
    await ctx.close();
  });
