import { expect, test } from "@playwright/test";
import { installEngine } from "./support/chat-fixture";

/** Fixed words of the interface that are cut off (model names and user text aside). */
for (const [w, h] of [
  [1440, 900],
  [1280, 800],
  [390, 844],
])
  for (const lang of ["en", "zh-TW", "zh-CN"])
    test(`${w} ${lang}`, async ({ page }) => {
      await page.setViewportSize({ width: w, height: h });
      await page.addInitScript(
        (l) => localStorage.setItem("yunshu.console.locale", l),
        lang,
      );
      await installEngine(page);
      for (const p of ["playground", "playground?mode=compare"]) {
        await page.goto(`/console/#/${p}`);
        await page.waitForTimeout(1500);
        const cut = await page.evaluate(() => {
          const out: string[] = [];
          for (const e of document.querySelectorAll<HTMLElement>(
            '[data-testid="playground"] *, [role="dialog"] *',
          )) {
            if (!e.offsetParent || e.closest("[data-model-trigger]")) continue;
            const own = [...e.childNodes].some(
              (n) => n.nodeType === 3 && n.textContent!.trim(),
            );
            const input = e as HTMLInputElement;
            if (input.placeholder && !input.value) {
              const c = document.createElement("canvas").getContext("2d")!;
              const s = getComputedStyle(input);
              c.font = `${s.fontSize} ${s.fontFamily}`;
              const room =
                input.clientWidth -
                parseFloat(s.paddingLeft) -
                parseFloat(s.paddingRight) -
                (input.type === "number" ? 16 : 0);
              if (c.measureText(input.placeholder).width > room + 1)
                out.push(`placeholder: ${input.placeholder}`);
            }
            if (own && e.scrollWidth > e.clientWidth + 1 && e.clientWidth > 1) {
              const s = getComputedStyle(e);
              if (s.overflow !== "visible")
                out.push(e.textContent!.slice(0, 50));
            }
          }
          return out;
        });
        expect(cut, p).toEqual([]);
      }
    });
