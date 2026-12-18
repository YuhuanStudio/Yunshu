// Studio (with a generated image) and Agent (with a live session) console shots, one browser context per language.
// Run only inside gpuq, through console_shots_content.py. usage: node console_shots_content.mjs <base-url> <out-dir>
// env: LOCALE (browser locale), STUDIO_PROMPT. The agent session is created by the runner; the page attaches to it.
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import { mkdirSync } from "node:fs";
const here = dirname(fileURLToPath(import.meta.url));
const require = createRequire(join(here, "../../frontend/package.json"));
const { chromium } = require("@playwright/test");
const [base = "http://127.0.0.1:18991", out = "docs/images/console"] = process.argv.slice(2);
mkdirSync(out, { recursive: true });
const b = await chromium.launch();
const ctx = await b.newContext({
  locale: process.env.LOCALE || "en", colorScheme: "light", deviceScaleFactor: 2, viewport: { width: 1440, height: 900 },
});
const pg = await ctx.newPage();
const top = () => pg.evaluate(() => {
  // the transcript opens on the request, not on the last diff
  window.scrollTo(0, 0);
  for (const el of document.querySelectorAll('[data-testid="agent-chat"], [data-testid="agent-chat"] *'))
    if (el.scrollHeight > el.clientHeight + 4) el.scrollTop = 0;
});
const shoot = async (name, before) => {
  for (const scheme of ["light", "dark"]) {
    await pg.emulateMedia({ colorScheme: scheme });
    await pg.waitForTimeout(800);
    if (before) { await before(); await pg.waitForTimeout(500); }
    await pg.screenshot({ path: `${out}/${name}-${scheme}.png` });
  }
};
const shots = (process.env.SHOTS || "studio,agent").split(",");
if (shots.includes("studio")) {
await pg.goto(`${base}/console/#/studio`);
await pg.waitForTimeout(4000);
await pg.getByTestId("image-prompt").fill(process.env.STUDIO_PROMPT || "An orange cat in the rain, cinematic light");
await pg.getByTestId("image-go").click();
await pg.getByTestId("image-shown").waitFor({ state: "visible", timeout: 420000 });
await pg.waitForTimeout(3000);
await shoot("studio");
}
await pg.goto(`${base}/console/#/agent`);
await pg.setViewportSize({ width: 1440, height: 1200 });
await pg.waitForTimeout(6000);
await top();
await shoot("agent", top);
await b.close();
console.log("done");
