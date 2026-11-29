import { expect, test } from "@playwright/test";
import { MODELS, status } from "./support/chat-fixture";

// Every cell of a model row centres on the row's middle line: the state cell sat 4 px high because it reserved an
// empty progress row under "Loaded" (2026-11-29). Measured on what the eye sees: text and icons, not boxes.
for (const width of [1440, 1100])
  test(`model table cells share one centre line at ${width} px`, async ({
    page,
  }) => {
    await page.setViewportSize({ width, height: 900 });
    await page.addInitScript(() =>
      localStorage.setItem("yunshu.console.url", location.origin),
    );
    await page.route("**/v1/yunshu/status**", (r) =>
      r.fulfill({ json: { ...status, models: MODELS } }),
    );
    await page.goto("/console/#/models");
    const rows = page.locator('[data-testid="models"] tbody tr');
    await expect(rows.first()).toBeVisible({ timeout: 25_000 });
    const off = await rows.evaluateAll((trs) =>
      trs.flatMap((tr) => {
        const r = tr.getBoundingClientRect();
        const mid = r.top + r.height / 2;
        return [...tr.querySelectorAll(":scope > td")].flatMap((td) => {
          const rects: DOMRect[] = [];
          const walk = document.createTreeWalker(
            td,
            NodeFilter.SHOW_TEXT | NodeFilter.SHOW_ELEMENT,
          );
          for (let n = walk.nextNode(); n; n = walk.nextNode()) {
            if (n.nodeType === Node.TEXT_NODE) {
              if (!n.textContent!.trim()) continue;
              const range = document.createRange();
              range.selectNodeContents(n);
              rects.push(...range.getClientRects());
            } else if ((n as Element).matches("svg, img"))
              rects.push((n as Element).getBoundingClientRect());
          }
          const seen = rects.filter((q) => q.height > 0 && q.width > 0);
          if (!seen.length) return [];
          const top = Math.min(...seen.map((q) => q.top));
          const bottom = Math.max(...seen.map((q) => q.bottom));
          const d = Math.abs((top + bottom) / 2 - mid);
          return d > 1.5
            ? [{ cell: td.textContent!.trim().slice(0, 20), off: d }]
            : [];
        });
      }),
    );
    expect(off).toEqual([]);
  });
