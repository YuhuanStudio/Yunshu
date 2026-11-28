// Model library / model page / pickers / every other page against a live multi-model console, with a layout-shift (CLS) figure per shot.
//   node scripts/model-pages-shots.mjs BASE OUTDIR TAG     (SEED_RAIL=1 emulates a returning visitor: the sidebar rail keeps its room)
import { chromium } from "@playwright/test";
import { mkdirSync, writeFileSync } from "node:fs";
const [base, out, tag] = process.argv.slice(2);
mkdirSync(out, { recursive: true });
const browser = await chromium.launch();
const log = [];
async function shot(name, hash, { theme = "light", width = 1440, height = 1000, act, full = true } = {}) {
  const ctx = await browser.newContext({ viewport: { width, height }, locale: "en" });
  await ctx.addInitScript(([th, process_seed]) => { try { localStorage.setItem("yunshu.console.theme", th); localStorage.setItem("yunshu.console.locale", "en"); if (process_seed) localStorage.setItem("yunshu.console.rail.count", "8"); } catch {} }, [theme, process.env.SEED_RAIL === "1"]);
  const page = await ctx.newPage();
  await page.goto(`${base}/console/#/${hash}`);
  await page.waitForTimeout(3500);
  if (act) await act(page);
  await page.waitForTimeout(600);
  await page.screenshot({ path: `${out}/${name}-${tag}.png`, fullPage: full });
  // CLS
  const cls = await page.evaluate(() => new Promise((res) => { let v = 0; new PerformanceObserver((l) => { for (const e of l.getEntries()) if (!e.hadRecentInput) v += e.value; }).observe({ type: "layout-shift", buffered: true }); setTimeout(() => res(v), 1500); }));
  log.push(`${name} cls=${cls.toFixed(4)}`);
  console.log(`${name} cls=${cls.toFixed(4)}`);
  await ctx.close();
}
const M = (id) => `models/${encodeURIComponent(id)}`;
await shot("models-library", "models");
await shot("models-library-dark", "models", { theme: "dark" });
await shot("models-library-mobile", "models", { width: 390, height: 844 });
await shot("model-gemma", M("gemma-4-e2b-it-4bit"));
await shot("model-gemma-dark", M("gemma-4-e2b-it-4bit"), { theme: "dark" });
await shot("model-qwen35", M("Qwen3.5-0.8B-MLX-bf16"));
await shot("model-kokoro", M("Kokoro-82M-bf16"));
await shot("model-embedding", M("Qwen3-Embedding-0.6B"));
await shot("model-unloaded-asr", M("Qwen3-ASR-1.7B-bf16"));
await shot("model-mobile", M("gemma-4-e2b-it-4bit"), { width: 390, height: 844 });
await shot("requests-picker-open", "requests", { full: false, act: async (p) => { const f = p.getByTestId("request-model-filter"); if (await f.count()) await f.getByRole("button").first().click().catch(() => {}); } });
await shot("playground-picker-open", "playground", { full: false, act: async (p) => { const b = p.getByRole("group", { name: /model/i }).getByRole("button").first(); await b.click().catch(() => {}); } });
await shot("overview", "overview");
await shot("overview-dark", "overview", { theme: "dark" });
await shot("settings", "settings");
await shot("keys", "keys");
await shot("logs", "logs");
await shot("cache", "cache");
await shot("diagnostics", "diagnostics");
await shot("qa", "qa");
await shot("downloads", "downloads");
await shot("playground", "playground");
await shot("api", "api");
writeFileSync(`${out}/cls-${tag}.txt`, log.join("\n") + "\n");
await browser.close();
