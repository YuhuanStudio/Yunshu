// Screenshots of the model detail page on a real engine (uncommitted evidence helper).
import { chromium } from "@playwright/test";
import { mkdirSync } from "node:fs";
const base = process.env.BASE, out = process.env.OUT, ids = process.env.IDS.split(",");
mkdirSync(out, { recursive: true });
const browser = await chromium.launch();
for (const id of ids)
  for (const [lang, theme, vw, vh, tag] of [
    ["en", "light", 1280, 1000, "desktop-light-en"],
    ["zh-TW", "dark", 1280, 1000, "desktop-dark-zh"],
    ["en", "dark", 390, 844, "mobile-dark-en"],
  ]) {
    const ctx = await browser.newContext({ viewport: { width: vw, height: vh }, locale: lang === "en" ? "en-US" : "zh-TW" });
    await ctx.addInitScript(([t, l]) => { localStorage.setItem("yunshu.console.theme", t); localStorage.setItem("yunshu.console.locale", l); }, [theme, lang]);
    const page = await ctx.newPage();
    await page.goto(`${base}/console/#/models/${encodeURIComponent(id)}?lang=${lang}`);
    await page.getByTestId("model-profile").waitFor({ timeout: 90000 });
    await page.getByTestId("engine-options").waitFor();
    await page.waitForTimeout(1500);
    await page.screenshot({ path: `${out}/${id}-${tag}.png`, fullPage: true });
    // layout shift: card must have settled
    const cls = await page.evaluate(() => new Promise((r) => { let s = 0; new PerformanceObserver((l) => { for (const e of l.getEntries()) if (!e.hadRecentInput) s += e.value; }).observe({ type: "layout-shift", buffered: true }); setTimeout(() => r(s), 500); }));
    console.log(id, tag, "CLS", cls);
    await ctx.close();
  }
await browser.close();
