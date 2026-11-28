// The model page against a live console: every given model, dark and light, 1440 and 390, with a layout-shift (CLS) figure.
//   node scripts/model-page-shots.mjs BASE OUTDIR TAG MODEL[,MODEL...] [LOCALE]
import { chromium } from "@playwright/test";
import { mkdirSync, writeFileSync } from "node:fs";
const [base, out, tag, models, locale = "zh-TW"] = process.argv.slice(2);
mkdirSync(out, { recursive: true });
const browser = await chromium.launch();
const log = [];
for (const id of models.split(",")) {
  for (const theme of ["dark", "light"]) {
    for (const [name, width, height] of [["1440", 1440, 2200], ["390", 390, 3800]]) {
      const ctx = await browser.newContext({ viewport: { width, height }, locale, deviceScaleFactor: 2 });
      await ctx.addInitScript(([th, lc]) => {
        try {
          localStorage.setItem("yunshu.console.theme", th);
          localStorage.setItem("yunshu.console.locale", lc);
        } catch {}
      }, [theme, locale]);
      const page = await ctx.newPage();
      await page.goto(`${base}/console/#/models/${encodeURIComponent(id)}`);
      await page.waitForTimeout(4500);
      const file = `${out}/${id.replace(/[^\w.-]/g, "_")}-${theme}-${name}-${tag}.png`;
      await page.screenshot({ path: file, fullPage: true });
      const cls = await page.evaluate(
        () =>
          new Promise((res) => {
            let v = 0;
            new PerformanceObserver((l) => {
              for (const e of l.getEntries()) if (!e.hadRecentInput) v += e.value;
            }).observe({ type: "layout-shift", buffered: true });
            setTimeout(() => res(v), 1500);
          }),
      );
      const line = `${id} ${theme} ${name} cls=${cls.toFixed(4)} -> ${file}`;
      console.log(line);
      log.push(line);
      await ctx.close();
    }
  }
}
writeFileSync(`${out}/cls-${tag}.txt`, log.join("\n") + "\n");
await browser.close();
