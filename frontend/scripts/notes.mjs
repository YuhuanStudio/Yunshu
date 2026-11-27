// List every text on the console pages that says the engine does not record a field (real engine, real load).
import { chromium } from "@playwright/test";
const base = process.env.BASE, model = process.env.MODEL;
const re = /not reported|does not record|doesn't record|not recorded|reported no|no energy estimate|unavailable|unknown|未記錄|没有记录|未回報|未回报/i;
const browser = await chromium.launch();
const ctx = await browser.newContext({ viewport: { width: 1440, height: 1000 } });
await ctx.addInitScript(() => localStorage.setItem("yunshu.console.url", location.origin));
const page = await ctx.newPage();
const out = {};
for (const route of ["#/requests", `#/models/${encodeURIComponent(model)}`, "#/memory", "#/cache", "#/overview"]) {
  await page.goto(`${base}/console/${route}`, { waitUntil: "domcontentloaded" });
  await page.waitForTimeout(3000);
  if (route === "#/requests") {
    const b = page.getByRole("button", { name: /^(Details|詳情)/ });
    const n = Math.min(await b.count(), 6);
    const found = new Set();
    for (let i = 0; i < n; i++) {
      await b.nth(i).click(); await page.waitForTimeout(500);
      for (const l of (await page.getByTestId("request-cause").locator("xpath=ancestor::*[.//*[@data-testid='request-waterfall']][1]").innerText()).split("\n")) if (re.test(l)) found.add(l.trim());
      await page.keyboard.press("Escape"); await page.waitForTimeout(200);
    }
    out["requests-detail"] = [...found];
  }
  const text = await page.locator("body").innerText();
  out[route] = [...new Set(text.split("\n").filter((l) => re.test(l)).map((l) => l.trim()))];
}
await browser.close();
console.log(JSON.stringify(out, null, 1));
