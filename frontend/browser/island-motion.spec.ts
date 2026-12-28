import { expect, test, type Page } from "@playwright/test";
import { installTables } from "./support/tables-fixture";

// The status island (YunUI StatusIsland, motion="morph") grows out of the capsule that was pressed and goes back into it.
// What holds on every frame, at every width: the first frame of the open is the capsule's rectangle, the settled card stands
// 8 px clear of it (under the pill in the top bar on a phone, above the band capsule on a wide screen), and no frame is
// larger than the settled card. With less motion asked for, nothing moves.
interface Rect {
  x: number;
  y: number;
  w: number;
  h: number;
}

const SAMPLE = `new Promise((resolve) => {
  const out = [];
  const t0 = performance.now();
  const rect = (el) => { const r = el.getBoundingClientRect(); return { x: r.x, y: r.y, w: r.width, h: r.height }; };
  const tick = () => {
    const frame = document.querySelector('[data-yunui="status-island-frame"]');
    if (frame) out.push(rect(frame));
    if (performance.now() - t0 < 700) requestAnimationFrame(tick); else resolve(out);
  };
  requestAnimationFrame(tick);
})`;

async function capsuleRect(page: Page, phone: boolean): Promise<Rect> {
  const b = (await page
    .getByTestId(phone ? "footer-compact" : "footer-trigger")
    .boundingBox())!;
  return { x: b.x, y: b.y, w: b.width, h: b.height };
}

for (const [w, h] of [
  [390, 844],
  [360, 740],
  [639, 800],
  [640, 800],
  [1024, 768],
  [1440, 900],
] as const)
  for (const dark of [false, true])
    test(`island motion starts and ends at the capsule: ${w} ${dark ? "dark" : "light"}`, async ({
      page,
    }) => {
      const phone = w < 640;
      await page.setViewportSize({ width: w, height: h });
      await page.addInitScript(
        (d) =>
          localStorage.setItem("yunshu.console.theme", d ? "dark" : "light"),
        dark,
      );
      await installTables(page.context());
      await page.goto("/console/#/overview");
      await page.waitForTimeout(2500);
      const capsule = await capsuleRect(page, phone);
      const trigger = page.getByTestId(
        phone ? "footer-compact" : "footer-trigger",
      );
      const opening = page.evaluate(SAMPLE) as Promise<Rect[]>;
      await trigger.click();
      const open = await opening;
      const settled = open.at(-1)!;
      const closing = page.evaluate(SAMPLE) as Promise<Rect[]>;
      await page.keyboard.press("Escape");
      const close = await closing;
      expect(open.length, "open frames").toBeGreaterThan(6);
      expect(close.length, "close frames").toBeGreaterThan(3);
      // it starts as the capsule: nowhere near the card's size, centred on the capsule
      const first = open[0];
      expect(first.h).toBeLessThan(settled.h / 2);
      expect(Math.abs(first.y - capsule.y)).toBeLessThanOrEqual(24);
      if (phone)
        expect(
          Math.abs(settled.y - (capsule.y + capsule.h + 8)),
          "the card hangs 8 px under the pill",
        ).toBeLessThanOrEqual(2);
      else
        expect(
          Math.abs(settled.y + settled.h - (capsule.y - 8)),
          "the card stands 8 px above the capsule",
        ).toBeLessThanOrEqual(2);
      // it goes back: the last frame is much smaller than the card, and nothing ever overshoots it
      expect(close.at(-1)!.h).toBeLessThan(settled.h / 2);
      for (const f of [...open, ...close]) {
        expect(f.w).toBeLessThanOrEqual(Math.max(settled.w, capsule.w) + 0.5);
        expect(f.h).toBeLessThanOrEqual(settled.h + 0.5);
      }
      await expect(
        page.locator('[data-yunui="status-island"]'),
      ).toHaveCount(0);
    });

test("with less motion asked for, the card only fades", async ({ page }) => {
  await page.emulateMedia({ reducedMotion: "reduce" });
  await page.setViewportSize({ width: 1440, height: 900 });
  await installTables(page.context());
  await page.goto("/console/#/overview");
  await page.waitForTimeout(2000);
  const opening = page.evaluate(SAMPLE) as Promise<Rect[]>;
  await page.getByTestId("footer-trigger").click();
  const open = await opening;
  expect(new Set(open.map((r) => `${r.y}|${r.h}`)).size).toBe(1);
});
