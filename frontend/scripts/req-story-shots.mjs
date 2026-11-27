// Screenshots of the Requests detail sheet against a live console process.
//   node scripts/req-story-shots.mjs --base http://127.0.0.1:18993 --out DIR
// Opens the detail of finished requests and keeps one with speculation + a cache hit, one plain
// cache miss, in desktop / phone x light / dark x en / zh-TW. Also reports layout shift while the
// sheet opens (CLS).
import { mkdirSync, writeFileSync } from "node:fs";
import { parseArgs } from "node:util";
import { chromium, devices } from "@playwright/test";

const { values } = parseArgs({
  options: { base: { type: "string" }, out: { type: "string" } },
});
mkdirSync(values.out, { recursive: true });
const strip = ({ defaultBrowserType, ...rest }) => rest;
const combos = [
  [
    "desktop-en-dark",
    { viewport: { width: 1440, height: 2600 } },
    "en",
    "dark",
  ],
  [
    "desktop-zhTW-light",
    { viewport: { width: 1440, height: 2600 } },
    "zh-TW",
    "light",
  ],
  ["phone-en-light", { ...strip(devices["iPhone 15"]), viewport: { width: 393, height: 3000 } }, "en", "light"],
  ["phone-zhTW-dark", { ...strip(devices["iPhone 15"]), viewport: { width: 393, height: 3000 } }, "zh-TW", "dark"],
];
const report = [];
const browser = await chromium.launch();
for (const [name, ctxOpts, locale, scheme] of combos) {
  const ctx = await browser.newContext({
    locale,
    colorScheme: scheme,
    ...ctxOpts,
  });
  await ctx.addInitScript(() => {
    localStorage.setItem("yunshu.console.url", location.origin);
    window.__cls = 0;
    new PerformanceObserver((l) => {
      for (const e of l.getEntries())
        if (!e.hadRecentInput) window.__cls += e.value;
    }).observe({ type: "layout-shift", buffered: true });
  });
  const page = await ctx.newPage();
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message.slice(0, 200)));
  await page.goto(`${values.base}/console/#/requests`);
  const buttons = page.getByRole("button", {
    name: /^(Details|詳情|详情|明細|詳細)/,
  });
  await buttons.first().waitFor({ timeout: 60000 });
  const n = Math.min(await buttons.count(), 14);
  const seen = new Set();
  for (let i = 0; i < n; i++) {
    if (i >= (await buttons.count())) break; // the list re-renders as requests finish
    await buttons.nth(i).click({ timeout: 8000 }).catch(() => {});
    await page
      .getByTestId("request-cause")
      .waitFor({ timeout: 10000 })
      .catch(() => {});
    await page.waitForTimeout(600);
    const has = async (id) => (await page.getByTestId(id).count()) > 0;
    const kind = [
      (await has("request-speculation")) ? "spec" : "plain",
      (await has("request-cache")) ? "cache" : "nocache",
      (await has("request-waterfall")) ? "wf" : "nowf",
    ].join("-");
    if (!seen.has(kind) && seen.size < 3) {
      seen.add(kind);
      // a dialog on a phone, a side panel on desktop: the nearest container of the cause block that also has the heading
      const dialog = page.getByRole("dialog");
      const sheet = (await dialog.count()) > 0
        ? dialog.first()
        : page.getByText(/^(Request details|請求詳情|请求详情)/).first().locator("xpath=ancestor::*[.//*[@data-testid='request-cause']][1]");
      await sheet.screenshot({ path: `${values.out}/${name}-${kind}.png` });
      report.push({ name, kind, i });
    }
    await page.keyboard.press("Escape");
    await page.waitForTimeout(300);
  }
  const cls = await page.evaluate(() => window.__cls);
  report.push({ name, cls, errors, kinds: [...seen] });
  await ctx.close();
}
await browser.close();
writeFileSync(`${values.out}/shots.json`, JSON.stringify(report, null, 1));
console.log(JSON.stringify(report));
if (report.some((r) => r.errors?.length)) process.exit(1);
