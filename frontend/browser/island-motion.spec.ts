import { expect, test, type Page } from "@playwright/test";
import { installTables } from "./support/tables-fixture";

// The status island is the capsule that was tapped, opened and closed (the user's Dynamic Island look), without ever being another shape.
// The card is the real box, never scaled; clip-path shows the capsule's own rectangle (a pill) that opens to the whole card, and closes
// back into it (the card settles 8 px clear of it and travels by translation alone). Wherever the capsule is (the pill in the top bar on a phone: the card hangs from it and grows downward; a capsule in the
// band at the bottom on a wide screen: the card grows upward from it), on every frame of the open and of the close:
//   - the first open frame and the last close frame are the capsule's bounding box (2 px),
//   - the surface is the final opaque colour and the card is not scaled,
//   - the shown part is never wider or taller than the settled card (no overshoot) and its radius never exceeds half its height,
//   - the content is there at full opacity as soon as the shown part is larger than the pill (no empty box that fills in),
//   - the scrim (on a phone) is visible whenever the card is, and fades with it.
const SAMPLE = `(() => new Promise((resolve) => {
  const out = [];
  const t0 = performance.now();
  const len = (s, ref) => Function("return " + s.replace(/(-?[\\d.]+(?:e-?\\d+)?)%/g, (_, n) => String(parseFloat(n) / 100 * ref)).replace(/calc/g, "").replace(/px/g, ""))();
  const tick = () => { try {
    const panel = document.querySelector('[data-yunui="status-island"] > div');
    if (panel) {
      const cs = getComputedStyle(panel);
      const box = panel.getBoundingClientRect();
      const W = panel.offsetWidth, H = panel.offsetHeight;
      const m = /inset\\((.*)\\)/.exec(cs.clipPath);
      let l = 0, t = 0, r = 0, b = 0, radius = 0, raw = [0, 0, 0, 0];
      if (m) {
        const [sides, round] = m[1].split(" round ");
        const parts = sides.match(/calc\\([^)]*\\)|[^\\s]+/g);
        const [pt, pr, pb, pl] = [parts[0], parts[1] ?? parts[0], parts[2] ?? parts[0], parts[3] ?? parts[1] ?? parts[0]];
        raw = [len(pt, H), len(pr, W), len(pb, H), len(pl, W)]; t = Math.max(0, raw[0]); r = Math.max(0, raw[1]); b = Math.max(0, raw[2]); l = Math.max(0, raw[3]);
        radius = round ? parseFloat(round) : 0;
      }
      const swap = panel.querySelector(".island-swap") || panel.querySelector("[data-yunui=scroll-fade] > *");
      const cap0 = document.querySelector(window.__capSel); const cap = cap0 && cap0.closest("li") ? cap0.closest("li") : cap0;
      const capText = cap ? (cap.textContent || "").trim().length : 0;
      const capShown = cap ? getComputedStyle(cap).visibility !== "hidden" && Number(getComputedStyle(cap).opacity) > 0 : false;
      const scrim = document.querySelector('[data-yunui="status-island-scrim"]');
      out.push({ t: Math.round(performance.now() - t0), bg: cs.backgroundColor, opacity: Number(cs.opacity), scale: cs.scale, W, H,
        shown: { x: box.left + l, y: box.top + t, w: W - l - r, h: H - t - b }, radius, raw,
        capText, capShown, content: swap ? Number(getComputedStyle(swap).opacity) : 0, scrim: scrim ? Number(getComputedStyle(scrim).opacity) : null, clip: cs.clipPath });
    }
    } catch (e) { out.push({ error: String(e) }); }
    if (performance.now() - t0 < 700) requestAnimationFrame(tick); else resolve(out);
  };
  requestAnimationFrame(tick);
}))()`;

interface Rect {
  x: number;
  y: number;
  w: number;
  h: number;
}
interface Frame {
  t: number;
  bg: string;
  opacity: number;
  scale: string;
  W: number;
  H: number;
  shown: Rect;
  radius: number;
  content: number;
  scrim: number | null;
  clip: string;
}

async function capsuleRect(page: Page, phone: boolean): Promise<Rect> {
  const el = phone
    ? page.getByTestId("footer-compact")
    : page.getByTestId("footer-trigger").locator("xpath=ancestor::li[1]");
  const b = (await el.boundingBox())!;
  return { x: b.x, y: b.y, w: b.width, h: b.height };
}

async function openAndClose(page: Page, phone: boolean) {
  await page.evaluate(
    `window.__capSel = ${JSON.stringify(phone ? '[data-testid="footer-compact"]' : '[data-testid="footer-trigger"]')}`,
  );
  const opening = page.evaluate(SAMPLE) as Promise<Frame[]>;
  await page.getByTestId(phone ? "footer-compact" : "footer-trigger").click();
  const open = await opening;
  await page.waitForTimeout(200);
  const closing = page.evaluate(SAMPLE) as Promise<Frame[]>;
  await page.keyboard.press("Escape");
  return { open, close: await closing };
}

const near = (a: Rect, b: Rect, tag: string) => {
  for (const k of ["x", "y", "w", "h"] as const)
    expect(
      Math.abs(a[k] - b[k]),
      `${tag}: ${k} ${a[k]} vs capsule ${b[k]}`,
    ).toBeLessThanOrEqual(2);
};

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
      test.setTimeout(60_000);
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
      const { open, close } = await openAndClose(page, phone);
      const err = [...open, ...close].find(
        (f) => (f as { error?: string }).error,
      );
      expect(err, JSON.stringify(err)).toBeUndefined();
      const settled = open.at(-1)!;
      expect(
        settled.shown.h,
        "the panel settled at its full size",
      ).toBeGreaterThan(settled.H - 1);
      // (1) where it starts and where it ends
      near(open[0].shown, capsule, "first open frame");
      near(close.at(-1)!.shown, capsule, "last close frame");
      // the card settles 8 px clear of its capsule: below the top bar pill on a phone, above the band capsule on a wide screen
      if (phone)
        expect(
          Math.abs(settled.shown.y - (capsule.y + capsule.h + 8)),
          "the card hangs 8 px under the pill",
        ).toBeLessThanOrEqual(2);
      else
        expect(
          Math.abs(settled.shown.y + settled.shown.h - (capsule.y - 8)),
          "the card stands 8 px above the capsule",
        ).toBeLessThanOrEqual(2);
      for (const [name, frames] of [
        ["open", open],
        ["close", close],
      ] as const) {
        expect(frames.length, `${name} frames`).toBeGreaterThan(6);
        for (const f of frames) {
          const tag = `${name} ${JSON.stringify(f)} settled ${JSON.stringify(settled)}`;
          expect(f.bg, `final surface colour ${tag}`).toBe(settled.bg);
          const pillSize =
            f.shown.w <= capsule.w + 4 && f.shown.h <= capsule.h + 4;
          // never translucent: the card is there (opaque) or not there at all, and not there only while it is no bigger than the pill
          expect([0, 1], `opacity is 0 or 1 ${tag}`).toContain(f.opacity);
          if (f.opacity === 0)
            expect(
              pillSize,
              `the card is hidden only at pill size ${tag}`,
            ).toBe(true);
          // the pill never reads empty: at pill size the capsule's own label shows under the card, or the card's content does
          if (pillSize) {
            const labelShown = f.opacity === 0 && f.capText > 0 && f.capShown;
            const contentShown = f.opacity === 1 && f.content >= 0.5;
            expect(
              labelShown || contentShown,
              `a pill-size box shows neither the capsule label nor card content ${tag}`,
            ).toBe(true);
          }
          expect(f.scale, `never scaled ${tag}`).toMatch(/^(none|1|1 1)$/);
          expect(
            f.shown.w,
            `no wider than the settled card ${tag}`,
          ).toBeLessThanOrEqual(settled.W + 0.5);
          expect(
            f.shown.h,
            `no taller than the settled card ${tag}`,
          ).toBeLessThanOrEqual(settled.H + 0.5);
          expect(
            f.radius,
            `radius at most half the shown height ${tag}`,
          ).toBeLessThanOrEqual(f.shown.h / 2 + 0.5);
          expect(f.clip, `a rounded clip on every frame ${tag}`).toContain(
            "round",
          );
          // a corner of the clip is round only when both of its edges are inside the card (the clip's radius) or both outside (the card's own);
          // one in and one out meets the card's straight edge in a sharp corner
          const sg = (x: number) => (x > 0.5 ? 1 : x < -0.5 ? -1 : 0);
          const [rt, rr, rb, rl] = f.raw.map(sg);
          for (const [a, b2, name2] of [
            [rt, rl, "top-left"],
            [rt, rr, "top-right"],
            [rb, rl, "bottom-left"],
            [rb, rr, "bottom-right"],
          ] as const)
            expect(a * b2, `no sharp ${name2} corner ${tag}`).not.toBe(-1);
          // (2) no empty box: once the shown part is larger than the pill its content is there
          const larger = f.shown.w > capsule.w + 4 || f.shown.h > capsule.h + 4;
          if (larger)
            expect(
              f.content,
              `content visible once larger than the pill ${tag}`,
            ).toBeGreaterThanOrEqual(0.5);
          // (3) the scrim goes with the card
          if (larger && f.scrim !== null)
            expect(
              f.scrim,
              `scrim visible while the card is ${tag}`,
            ).toBeGreaterThan(0);
        }
      }
    });
