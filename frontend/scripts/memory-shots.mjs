// Screenshots of the memory admission panel (model page) and the cache lifecycle card against a live engine, in
// light / dark and desktop / phone width, en and zh-TW. Also checks that the panel keeps its box across polls (no layout
// shift) and that the page does not scroll sideways.
//
//   node scripts/memory-shots.mjs --base http://127.0.0.1:18995 --model ID --out DIR [--polls 4]
//   --fixture  answers /v1/yunshu/memory and /debug/kv-cache with non-zero counters (a labelled mock, for states a
//              healthy engine does not produce: holds, refusals, memory_busy)
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { parseArgs } from "node:util";
import { chromium } from "@playwright/test";

const { values } = parseArgs({
  options: {
    base: { type: "string" },
    model: { type: "string" },
    out: { type: "string" },
    polls: { type: "string", default: "4" },
    fixture: { type: "boolean", default: false },
    tag: { type: "string", default: "live" },
  },
});
if (!values.base || !values.out || !values.model) throw new Error("--base --model --out required");
mkdirSync(values.out, { recursive: true });
const GiB = 2 ** 30;
const mock = async (page) => {
  await page.route("**/v1/yunshu/memory", async (route) => {
    const r = await route.fetch();
    const j = await r.json();
    j.admission = { admit: 412, hold: 9, refuse: 2 };
    j.memory_busy = { count: 3, last_reason: "rerank waited 120 s for memory held by running work (need 6.0 GiB, 4.1 GiB free); retry in 5 s", last_t: Date.now() / 1000 - 240 };
    j.unmaterialized_kv = { bytes: 3.5 * GiB, gb: 3.76 };
    j.idle.releasers = { "llm:Qwen2.5-3B": { count: 12, bytes: 96 * 2 ** 20, failures: 0 }, "image:z-image": { count: 2, bytes: 640 * 2 ** 20, failures: 1 } };
    await route.fulfill({ response: r, json: j });
  });
  await page.route("**/debug/kv-cache", async (route) => {
    const r = await route.fetch();
    const j = await r.json();
    for (const c of j.caches ?? []) if (c.apc) { c.apc.anchor_bytes = 1.2 * GiB; c.apc.anchor_budget_bytes = 4 * GiB; }
    await route.fulfill({ response: r, json: j });
  });
};

const browser = await chromium.launch();
const report = [];
const cases = [
  { name: "desktop-light", viewport: { width: 1440, height: 1000 }, colorScheme: "light", locale: "en-US" },
  { name: "desktop-dark", viewport: { width: 1440, height: 1000 }, colorScheme: "dark", locale: "en-US" },
  { name: "phone-light", viewport: { width: 390, height: 844 }, colorScheme: "light", locale: "en-US" },
  { name: "phone-dark-zh", viewport: { width: 390, height: 844 }, colorScheme: "dark", locale: "zh-TW" },
];
for (const c of cases) {
  const ctx = await browser.newContext({ viewport: c.viewport, colorScheme: c.colorScheme, locale: c.locale });
  const page = await ctx.newPage();
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  if (values.fixture) await mock(page);
  await page.goto(`${values.base}/console/#/models/${encodeURIComponent(values.model)}`, { waitUntil: "domcontentloaded" });
  const panel = page.getByTestId("memory-admission");
  await panel.waitFor({ timeout: 60000 });
  const boxes = [];
  for (let i = 0; i < Number(values.polls); i++) {
    boxes.push(await panel.boundingBox());
    if (i === 1) await panel.scrollIntoViewIfNeeded();
    await page.waitForTimeout(5500);
  }
  await panel.scrollIntoViewIfNeeded();
  await page.screenshot({ path: join(values.out, `${values.tag}-model-${c.name}.png`) });
  const text = await panel.innerText();
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
  report.push({
    case: c.name,
    heights: boxes.map((b) => Math.round(b.height)),
    stable: new Set(boxes.map((b) => Math.round(b.height))).size === 1,
    overflowPx: overflow,
    text,
    errors,
  });
  await page.goto(`${values.base}/console/#/cache`, { waitUntil: "domcontentloaded" });
  const life = page.getByTestId("cache-lifecycle");
  if (await life.waitFor({ timeout: 15000 }).then(() => true, () => false)) {
    await life.scrollIntoViewIfNeeded();
    await page.screenshot({ path: join(values.out, `${values.tag}-cache-${c.name}.png`) });
    report.at(-1).cacheLife = (await life.innerText()).slice(0, 400);
  }
  await ctx.close();
}
await browser.close();
writeFileSync(join(values.out, `${values.tag}-report.json`), JSON.stringify(report, null, 1));
const bad = report.filter((r) => !r.stable || r.overflowPx > 0 || r.errors.length);
console.log(JSON.stringify(report.map(({ text, cacheLife, ...r }) => r)));
if (bad.length) { console.error("FAIL", bad.map((b) => b.case)); process.exit(1); }
