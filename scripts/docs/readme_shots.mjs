// The pictures of the README: every feature at work, from a real engine with made-up content. No route mocks.
// usage: LOCALE=zh-TW node scripts/docs/readme_shots.mjs <base-url> <out-dir> [name,name]
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import { mkdirSync } from "node:fs";
const here = dirname(fileURLToPath(import.meta.url));
const require = createRequire(join(process.env.FRONTEND || join(here, "../../frontend"), "package.json"));
const { chromium, webkit, devices } = require("@playwright/test");
const [base = "http://127.0.0.1:18999", out = "docs/images/readme", only = ""] = process.argv.slice(2);
const locale = process.env.LOCALE || "en";
const CHAT = process.env.CHAT_MODEL || "Qwen4-35B-A3B-oQ4e-mtp";
const LIVE = process.env.LIVE_MODEL || "MiniCPM-o-5_5-4bit";
mkdirSync(out, { recursive: true });

const WORDS = {
  "zh-TW": {
    agent: "在 todo.py 加上 done 指令，可以把一項標成完成，並更新 README。", allow: "允許", edits: "本次允許編輯",
    ask: "第一張黑洞照片是怎麼拍到的？查一下，用三點簡單說明。",
    small: "陽台只有早上有太陽，適合種什麼？推薦三種，各一句話。",
    notes: [["台南三日", "爸媽同行，每天最多三個點。[[想吃的店]] [[老屋散步]] [[行李清單]] #旅行"], ["想吃的店", "牛肉湯要早起。[[台南三日]] #旅行"], ["老屋散步", "神農街、信義街。[[台南三日]] [[拍照筆記]] #旅行"], ["行李清單", "好走的鞋、外套。[[台南三日]]"], ["拍照筆記", "黃昏的光最好。[[老屋散步]] [[相簿整理]]"], ["相簿整理", "每次旅行挑三十張。[[拍照筆記]] [[家庭網站]]"], ["家庭網站", "首頁放最新的旅行。[[相簿整理]] [[部署步驟]] #專案"], ["部署步驟", "先在本機測過。[[家庭網站]] #專案"], ["讀書清單", "這一季讀三本。[[台灣建築史]]"], ["台灣建築史", "日治時期的街屋。[[讀書清單]] [[老屋散步]]"]],
    group: ["週末企劃", "幫社區規劃一場半天的二手市集。每個人只說兩句話。", [["企劃", "統整大家的意見，排出步驟"], ["財務", "只看預算和風險"], ["設計", "負責現場氣氛和海報"]]],
    picture: "清晨的台南老街，暖色陽光斜照在紅磚與木窗上，一隻橘貓坐在門口，底片質感",
    say: "跟我說說台南有什麼好吃的。",
  },
  "zh-CN": {
    agent: "在 todo.py 加上 done 命令，可以把一项标成完成，并更新 README。", allow: "允许", edits: "本次允许编辑",
    ask: "第一张黑洞照片是怎么拍到的？查一下，用三点简单说明。",
    notes: [["台南三日", "爸妈同行，每天最多三个点。[[想吃的店]] [[老屋散步]] [[行李清单]] #旅行"], ["想吃的店", "牛肉汤要早起。[[台南三日]] #旅行"], ["老屋散步", "神农街、信义街。[[台南三日]] [[拍照笔记]] #旅行"], ["行李清单", "好走的鞋、外套。[[台南三日]]"], ["拍照笔记", "黄昏的光最好。[[老屋散步]] [[相册整理]]"], ["相册整理", "每次旅行挑三十张。[[拍照笔记]] [[家庭网站]]"], ["家庭网站", "首页放最新的旅行。[[相册整理]] [[部署步骤]] #项目"], ["部署步骤", "先在本机测过。[[家庭网站]] #项目"], ["读书清单", "这一季读三本。[[台湾建筑史]]"], ["台湾建筑史", "日治时期的街屋。[[读书清单]] [[老屋散步]]"]],
    group: ["周末企划", "帮社区规划一场半天的二手市集。每个人只说两句话。", [["企划", "汇总大家的意见，排出步骤"], ["财务", "只看预算和风险"], ["设计", "负责现场气氛和海报"]]],
    picture: "清晨的台南老街，暖色阳光斜照在红砖与木窗上，一只橘猫坐在门口，胶片质感",
    say: "跟我说说台南有什么好吃的。",
  },
  en: {
    agent: "Add a done command to todo.py that marks an item as finished, and update the README.", allow: "Allow", edits: "Allow edits this session",
    ask: "How was the first photo of a black hole taken? Look it up and explain it in three short points.",
    notes: [["Tainan, three days", "With my parents, three stops a day at most. [[Places to eat]] [[Old houses]] [[Packing]] #travel"], ["Places to eat", "Beef soup is for early risers. [[Tainan, three days]] #travel"], ["Old houses", "Shennong Street. [[Tainan, three days]] [[Photo notes]] #travel"], ["Packing", "Good shoes, a jacket. [[Tainan, three days]]"], ["Photo notes", "The light is best at dusk. [[Old houses]] [[Albums]]"], ["Albums", "Thirty pictures a trip. [[Photo notes]] [[Family site]]"], ["Family site", "The newest trip comes first. [[Albums]] [[Deploying]] #project"], ["Deploying", "Try it here first. [[Family site]] #project"], ["Reading list", "Three books a season. [[Street houses]]"], ["Street houses", "Shop houses of the 1920s. [[Reading list]] [[Old houses]]"]],
    group: ["Weekend plan", "Plan a half-day flea market for our neighbourhood. Two sentences each, no more.", [["Planner", "Brings the views together and orders the steps"], ["Finance", "Looks at budget and risks only"], ["Design", "Mood on site and the poster"]]],
    picture: "An old street in Tainan at dawn, warm sunlight on red brick and wooden windows, an orange cat at the door, film look",
    say: "Tell me what is good to eat in Tainan.",
  },
}[locale];

const wants = (name) => !only || only.split(",").includes(name);
const errors = [];
async function open(engine, options) {
  const browser = await engine.launch(engine === chromium ? { args: ["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream", ...(process.env.SPOKEN ? [`--use-file-for-fake-audio-capture=${process.env.SPOKEN}%noloop`] : [])] } : {});
  const context = await browser.newContext({ locale, colorScheme: "light", deviceScaleFactor: 2, ignoreHTTPSErrors: true, ...options });
  const page = await context.newPage();
  page.on("pageerror", (e) => errors.push(String(e).slice(0, 200)));
  return { browser, page };
}
const desktop = { viewport: { width: 1440, height: 900 } };
const go = async (page, hash, wait = 2500) => { await page.goto(`${base}/console/#/${hash}`); await page.waitForTimeout(wait); };
/** Both themes of one state. */
async function shoot(page, name) {
  for (const scheme of ["light", "dark"]) {
    await page.emulateMedia({ colorScheme: scheme }); await page.waitForTimeout(700);
    await page.screenshot({ path: `${out}/${name}-${scheme}.png` });
  }
  await page.emulateMedia({ colorScheme: "light" }); console.log("shot", name);
}
/** The engine's page of the model picker is left alone: the chat opens on the model named here. */
const talkTo = (model, hash = "") => `playground?action=use&model=${encodeURIComponent(model)}${hash}`;
const quiet = async (page, most = 180_000) => {
  // a reply is over when its stop button has gone and stayed away
  for (let still = 0, t = 0; still < 4 && t < most; t += 500) {
    await page.waitForTimeout(500);
    still = (await page.locator('[data-yunui="chat-composer"] button svg.lucide-square, [data-yunui="chat-composer"] button svg rect').count()) ? 0 : still + 1;
  }
};
const ask = async (page, words) => {
  const box = page.locator('[data-yunui="chat-composer"] textarea:visible').first();
  await box.waitFor({ timeout: 60_000 });
  await box.fill(words); await box.press("Enter"); await page.waitForTimeout(2500); await quiet(page);
};

if (["chat", "notes", "groups", "engine", "voices", "studio"].some(wants)) {
  const { browser, page } = await open(chromium, desktop);
  await go(page, "notes", 5000);
  await page.evaluate(({ notes }) => {
    const now = Date.now();
    localStorage.setItem("yunshu.notes", JSON.stringify({ folders: [], notes: notes.map(([title, body], i) => ({ id: `n${i}`, folder: null, title, body, tags: [...body.matchAll(/#(\S+)/g)].map((m) => m[1]), updated: now - i * 7e6 })) }));
    localStorage.setItem("yunshu.notes.desk", JSON.stringify({ open: ["n0", "graph"], active: "graph", expanded: [] }));
  }, WORDS);
  if (wants("notes")) { await page.reload(); await page.waitForTimeout(6000); await shoot(page, "notes"); }
  if (wants("chat")) {
    await go(page, "playground", 4000); await go(page, talkTo(CHAT), 3000); await ask(page, WORDS.ask); await page.waitForTimeout(1500);
    // from the first line of the answer: the searches stand above it
    await page.evaluate(() => {
      const answer = [...document.querySelectorAll('[data-testid="playground"] :is(h1,h2,h3,ol,ul)')].at(0);
      answer?.scrollIntoView({ block: "center" });
    });
    await page.waitForTimeout(600); await shoot(page, "chat");
  }
  if (wants("groups")) {
    const [name, prompt, people] = WORDS.group;
    await page.evaluate(({ name, prompt, people, model }) => {
      const color = ["blue", "amber", "pink"], members = people.map(([n, role], i) => ({ id: `m${i}`, name: n, role, model, color: color[i], notes: "" }));
      localStorage.setItem("yunshu.console.groups", JSON.stringify([{ id: "g1", name, about: prompt.slice(0, 24), folder: "", answers: "all", lead: "m0", members, messages: [], createdAt: Date.now() }]));
    }, { name, prompt, people, model: CHAT });
    await go(page, "groups", 1500); await page.reload(); await page.waitForTimeout(3500);
    await ask(page, prompt); await page.waitForTimeout(6000); await quiet(page); await shoot(page, "groups");
  }
  if (wants("studio")) {
    await go(page, "studio/image", 4000);
    await page.getByTestId("image-prompt").fill(WORDS.picture); await page.getByTestId("image-go").click();
    await page.getByTestId("image-shown").waitFor({ state: "visible", timeout: 600_000 }); await page.waitForTimeout(3000); await shoot(page, "studio");
  }
  if (wants("voices")) {
    await go(page, "studio/speech", 3500); await page.getByTestId("speech-voice").getByTestId("voice-change").click(); await page.waitForTimeout(1500); await shoot(page, "voices");
  }
  if (wants("engine")) { await go(page, "overview", 9000); await shoot(page, "engine"); }
  await browser.close();
}
// every page of the guide, on an engine that has just answered: names as docs/CONSOLE.md uses them
if (wants("guide")) {
  const { browser, page } = await open(chromium, desktop);
  await go(page, "playground", 4000); await go(page, talkTo(CHAT), 3000); await ask(page, WORDS.agent); await shoot(page, "playground");
  for (const [hash, name, wait] of [["overview", "overview", 9000], ["models", "models"], ["requests", "requests"], ["cache", "cache"], ["downloads", "downloads"], ["logs", "logs"], ["diagnostics", "diagnostics", 6000], ["settings", "settings"], ["keys", "keys"], ["api", "api"], ["studio/image", "studio", 5000], ["agent", "agent", 6000]]) {
    if (process.env.PAGES && !process.env.PAGES.split(",").includes(name)) continue;
    await go(page, hash, wait ?? 4000);
    // the folder a person has, not this run's
    await page.evaluate(() => { const w = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT); for (let n; (n = w.nextNode()); ) if (/readme-shots-/.test(n.data)) n.data = n.data.replace(/\/\S*readme-shots-[^/]+/, "~/.yunshu"); });
    await shoot(page, name);
  }
  await go(page, "overview", 5000);
  for (const scheme of ["light", "dark"]) {
    await page.emulateMedia({ colorScheme: scheme }); await page.waitForTimeout(700);
    await page.getByTestId("status-band").screenshot({ path: `${out}/island-${scheme}.png` });
  }
  await browser.close();
  const phone = await open(webkit, { ...devices["iPhone 15 Pro"], colorScheme: "dark" });
  await go(phone.page, "overview", 6000); await phone.page.screenshot({ path: `${out}/mobile-overview-dark.png` });
  await go(phone.page, "requests", 5000); await phone.page.screenshot({ path: `${out}/mobile-requests-dark.png` });
  await phone.browser.close();
}
if (wants("agent")) {
  const { browser, page } = await open(chromium, desktop);
  await go(page, "agent", 6000);
  const box = page.locator('[data-yunui="chat-composer"] textarea:visible').first();
  await box.fill(WORDS.agent); await box.press("Enter");
  // look around is allowed; the picture is of the moment it asks before it changes a file, with the change
  const yes = page.getByRole("button", { name: WORDS.allow, exact: true });
  const edits = page.getByRole("button", { name: WORDS.edits, exact: true });  // only a change of a file has this answer
  for (let i = 0; i < 14; i++) {
    await yes.first().waitFor({ timeout: 300_000 }); await page.waitForTimeout(1200);
    if (await edits.count()) break;
    await yes.first().evaluate((b) => b.click()); await page.waitForTimeout(2500);
  }
  if (!(await edits.count())) throw new Error("the agent never asked to change a file");
  await edits.first().scrollIntoViewIfNeeded(); await page.waitForTimeout(1500); await shoot(page, "agent"); await browser.close();
}
if (wants("live")) {
  const { browser, page } = await open(chromium, desktop);
  await go(page, "playground", 4000);
  await go(page, talkTo(LIVE), 5000);
  await page.locator('[data-yunui="chat-composer"] button').last().click();
  await page.waitForFunction(() => !/ 0:0[0-9]/.test(document.body.innerText) && document.querySelector('[data-yunui="live-captions"], [data-testid*="caption"]')?.textContent.trim().length > 8, null, { timeout: 150_000 }).catch(() => console.log("no captions yet"));
  await page.waitForTimeout(1500);
  await shoot(page, "live"); await browser.close();
}
if (wants("phone")) {
  const { browser, page } = await open(webkit, { ...devices["iPhone 15 Pro"], colorScheme: "light" });
  await go(page, "playground", 5000); await go(page, talkTo(CHAT), 3000); await ask(page, WORDS.small ?? WORDS.ask); await shoot(page, "phone-chat");
  await go(page, "overview", 6000); await shoot(page, "phone-engine");
  await browser.close();
}
console.log("done", JSON.stringify(errors));
