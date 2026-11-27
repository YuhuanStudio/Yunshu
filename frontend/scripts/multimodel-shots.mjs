// Screenshots of every console page against a live multi-model engine, plus the raw API answers the pages are built from.
// Routes are the real PAGES in src/route.ts: overview requests logs qa diagnostics models downloads cache playground api
// docs keys settings. "memory", "analytics" and "config" are not routes (memory admission is on the model page and the
// cache lifecycle on #/cache; analytics is #/diagnostics; config is #/settings), so they are mapped to those.
//
//   node scripts/multimodel-shots.mjs --base http://127.0.0.1:18997 --out DIR [--tag before] [--models id1,id2,...]
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { parseArgs } from "node:util";
import { chromium } from "@playwright/test";

const { values } = parseArgs({
  options: {
    base: { type: "string" },
    out: { type: "string" },
    tag: { type: "string", default: "before" },
    models: { type: "string" },
  },
});
if (!values.base || !values.out) throw new Error("--base and --out required");
const base = values.base.replace(/\/$/, "");
const { out, tag } = values;
mkdirSync(out, { recursive: true });

const API = [
  "/v1/yunshu/status",
  "/v1/yunshu/memory",
  "/v1/yunshu/requests/recent?limit=100",
  "/v1/models",
  "/debug/kv-cache",
  "/v1/yunshu/cache/tiers",
  "/v1/yunshu/metrics/history",
];
const TOKENS = ["Unknown", "Not reported", "not reported", "No data", "—", "n/a", "N/A", "not recorded", "Not recorded"];
const sanitize = (s) => s.replace(/[^A-Za-z0-9._-]/g, "_");
const initScript = ([theme, locale]) => {
  try {
    localStorage.setItem("yunshu.console.theme", theme);
    localStorage.setItem("yunshu.console.locale", locale);
  } catch {}
};

// API dumps: name = last path segment (query stripped).
let status = null;
for (const p of API) {
  const name = p.split("?")[0].split("/").pop();
  let body;
  try {
    const r = await fetch(base + p);
    body = await r.text();
    if (!r.ok) body = `HTTP ${r.status}\n${body}`;
    else if (name === "status") status = JSON.parse(body);
  } catch (e) {
    body = `ERROR ${e}`;
  }
  writeFileSync(join(out, `api-${name}-${tag}.json`), body);
}

const loaded = Array.isArray(status?.models) ? status.models.filter((m) => m.loaded === true) : [];
const ids = values.models
  ? values.models.split(",").map((s) => s.trim()).filter(Boolean)
  : loaded.map((m) => m.id ?? m.model ?? m.name);
const pages = [
  ["overview", "#/overview"],
  ["models", "#/models"],
  ...ids.map((id) => [`model-${sanitize(id)}`, `#/models/${encodeURIComponent(id)}`]),
  ["requests", "#/requests"],
  ["cache", "#/cache"],
  ["logs", "#/logs"],
  ["qa", "#/qa"],
  ["diagnostics", "#/diagnostics"],
  ["downloads", "#/downloads"],
  ["playground", "#/playground"],
  ["api", "#/api"],
  ["docs", "#/docs"],
  ["keys", "#/keys"],
  ["settings", "#/settings"],
];

// The console scrolls inside its main column, so fullPage alone captures one viewport: grow the viewport to the
// tallest scroll container (capped) for the capture, then put it back.
async function shoot(page, file) {
  const size = page.viewportSize();
  const height = await page.evaluate(() => {
    let best = document.documentElement.scrollHeight;
    for (const el of document.querySelectorAll("*")) {
      const o = getComputedStyle(el).overflowY;
      if ((o === "auto" || o === "scroll") && el.scrollHeight > el.clientHeight)
        best = Math.max(best, el.scrollHeight + (window.innerHeight - el.clientHeight));
    }
    return best;
  });
  await page.setViewportSize({ width: size.width, height: Math.min(Math.max(height, size.height), 6000) });
  await page.waitForTimeout(700);
  await page.screenshot({ path: join(out, file), fullPage: true });
  await page.setViewportSize(size);
}

// Waits for polls to settle, then returns the empty/unknown lines of the visible page.
async function visit(page, hash, file) {
  await page.goto(`${base}/console/${hash}`);
  await page.waitForLoadState("networkidle", { timeout: 15000 }).catch(() => {});
  await page.waitForTimeout(6000);
  await shoot(page, file);
  const lines = await page.evaluate(() => document.body.innerText.split("\n").map((s) => s.trim()).filter(Boolean));
  return [...new Set(lines.filter((l) => TOKENS.some((t) => l.includes(t))))];
}

const browser = await chromium.launch();
const notes = {};
try {
  const ctx = await browser.newContext({ viewport: { width: 1440, height: 1000 }, locale: "en-US" });
  await ctx.addInitScript(initScript, ["light", "en"]);
  const page = await ctx.newPage();
  for (const [name, hash] of pages) {
    notes[name] = await visit(page, hash, `${name}-${tag}.png`);
    console.log(`${name}: ${notes[name].length} empty/unknown lines`);
    if (name === "requests") {
      // The default lane is the live one; finished requests of every modality are on "All".
      await page.getByRole("tab", { name: /^All$/ }).first().click().catch(() => {});
      await page.waitForTimeout(1500);
      await shoot(page, `requests-all-${tag}.png`);
    }
  }
  // The overview once more at the end: its per-model chart builds from live polls, which the first capture lacks.
  notes["overview-settled"] = await visit(page, "#/overview", `overview-settled-${tag}.png`);
  await page.waitForTimeout(20000);
  await shoot(page, `overview-settled-${tag}.png`);
  // The Performance section's other ranges: the per-model chart must be full on load, not only from this page's polls.
  for (const [label, file] of [["1 hour", "1h"], ["24 hours", "24h"]]) {
    await page.getByText(label, { exact: true }).first().click().catch(() => {});
    await page.waitForTimeout(4000);
    await shoot(page, `overview-range-${file}-${tag}.png`);
  }
  await ctx.close();

  const mctx = await browser.newContext({ viewport: { width: 390, height: 844 }, locale: "en-US" });
  await mctx.addInitScript(initScript, ["light", "en"]);
  const mpage = await mctx.newPage();
  for (const [name, hash] of pages.filter(([n]) => n === "overview" || n === "models")) {
    const lines = await visit(mpage, hash, `${name}-mobile-${tag}.png`);
    console.log(`${name} (mobile 390x844): ${lines.length} empty/unknown lines`);
  }
  await mctx.close();
} finally {
  writeFileSync(join(out, `notes-${tag}.json`), JSON.stringify(notes, null, 1));
  await browser.close();
}
