import { readFileSync } from "node:fs";
import { expect, test, type Page } from "@playwright/test";
import { installEngine, status } from "./support/chat-fixture";

const fixture = (name: string) =>
  readFileSync(new URL(`./fixtures/omni-${name}`, import.meta.url));
const PNG = fixture("picture.png");
const WAV = fixture("voice.wav");
const WEBM = fixture("clip.webm");
const PIXEL = PNG.toString("base64");

const row = (
  id: string,
  kind: string,
  input: string[],
  output: string[],
  loaded = true,
) => ({
  id,
  kind,
  input_modalities: input,
  output_modalities: output,
  loaded,
  loading: false,
  pinned: false,
  size_gb: 4,
  idle_s: 0,
  keep_alive_s: null,
  expires_in_s: null,
});
const card = (id: string, endpoints: string[], tools = false, extra = {}) => ({
  id,
  yunshu: {
    api: { endpoints },
    tools: { supported: tools },
    request_parameters: {},
    ...extra,
  },
});
const CHAT = ["/v1/chat/completions", "/v1/responses", "/v1/messages"];

interface Sent {
  path: string;
  body: string;
}
interface Plan {
  painterLoaded?: boolean;
  evict?: string[];
  /** How many tool calls of a reply fail. */
  failures?: number;
  drawFails?: string;
  /** The chat model takes a video itself and hears it. */
  watches?: boolean;
}

async function open(page: Page, plan: Plan = {}) {
  const sent: Sent[] = [];
  const models = [
    row(
      "seer",
      "llm",
      ["text", "image", ...(plan.watches ? ["audio", "video"] : [])],
      ["text"],
    ),
    row(
      "painter",
      "image_gen",
      ["text", "image"],
      ["image"],
      plan.painterLoaded ?? true,
    ),
    row("broken-asr", "asr", ["audio"], ["text"]),
    row("good-asr", "asr", ["audio"], ["text"], false),
    row("voice", "tts", ["text"], ["audio"]),
  ];
  const cards = [
    card(
      "seer",
      CHAT,
      true,
      plan.watches ? { audio: { video_sound: true } } : {},
    ),
    card("painter", ["/v1/images/generations", "/v1/images/edits"], false, {
      request_parameters: { denoise_strength: {} },
    }),
    card("broken-asr", ["/v1/audio/transcriptions"]),
    card("good-asr", ["/v1/audio/transcriptions"]),
    card("voice", ["/v1/audio/speech"]),
  ];
  await installEngine(page, { current: { words: 6, every: 5 } });
  await page.route("**/v1/**", async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    if (request.method() === "POST")
      sent.push({
        path,
        body: request.postDataBuffer()?.toString("latin1") ?? "",
      });
    if (path === "/v1/yunshu/status")
      return route.fulfill({ json: { ...status, models } });
    if (path === "/v1/models") return route.fulfill({ json: { data: cards } });
    if (path.endsWith("/fit"))
      return route.fulfill({
        json: {
          model: "painter",
          verdict: "fits",
          would_evict: plan.evict ?? [],
          loaded: false,
          weights_bytes: 1,
          needed_bytes: 1,
          budget_bytes: 2,
          basis: {},
        },
      });
    if (path.startsWith("/v1/models/unload/"))
      return route.fulfill({ json: {} });
    if (path === "/v1/models/load") return route.fulfill({ json: {} });
    if (path === "/v1/audio/transcriptions") {
      const body = request.postDataBuffer()!.toString("latin1");
      if (body.includes("broken-asr"))
        return route.fulfill({
          status: 400,
          json: { detail: "Processor not found" },
        });
      return route.fulfill({
        json: { text: "这段软件内存测试 the number is 42" },
      });
    }
    if (path === "/v1/images/edits" || path === "/v1/images/generations") {
      if (plan.drawFails)
        return route.fulfill({ status: 507, json: { detail: plan.drawFails } });
      return route.fulfill({ json: { data: [{ b64_json: PIXEL }] } });
    }
    if (path === "/v1/audio/speech")
      return route.fulfill({ contentType: "audio/wav", body: WAV });
    if (path === "/v1/responses") {
      const events: unknown[] = [];
      for (let i = 0; i < (plan.failures ?? 0); i++) {
        const item = { id: `ig_${i}`, type: "image_generation_call" };
        events.push(
          {
            type: "response.output_item.added",
            item: { ...item, status: "in_progress" },
          },
          {
            type: "response.output_item.done",
            item: { ...item, status: "failed", result: null },
          },
        );
      }
      events.push(
        { type: "response.output_text.delta", delta: "word5 Done, I drew it." },
        { type: "response.completed", response: {} },
      );
      return route.fulfill({
        contentType: "text/event-stream",
        body: events.map((e) => `data: ${JSON.stringify(e)}\n\n`).join(""),
      });
    }
    return route.fulfill({ status: 404, json: { error: { message: "n/a" } } });
  });
  await page.goto("/console/#/playground");
  await expect(page.locator('[data-yunui="chat-composer"]')).toBeVisible();
  return sent;
}

const box = (page: Page) => page.getByRole("textbox", { name: "訊息" });
const send = (page: Page) =>
  page.getByRole("button", { name: "傳送", exact: true });
const attach = (page: Page, name: string, mimeType: string, buffer: Buffer) =>
  page
    .getByTestId("playground")
    .locator('input[type="file"]')
    .first()
    .setInputFiles({ name, mimeType, buffer });
/** The picture tool is on by itself once the picture model is known: its mark stands in the composer. */
const drawingReady = (page: Page) =>
  expect(
    page
      .locator('[data-yunui="chat-composer"]')
      .getByRole("button", { name: /圖片生成/ }),
  ).toBeVisible();

/** Pick from the "@" menu by typing part of a name. */
async function call(page: Page, typed: string) {
  await box(page).pressSequentially(`@${typed}`);
  // the list is filled once the engine's cards are read
  await expect(
    page
      .locator('[data-yunui="chat-composer-source-menu"]')
      .getByRole("option", { disabled: false })
      .first(),
  ).toBeVisible();
  await box(page).press("Enter");
  // the capsule stands in the box; what is sent never holds its name
  await expect(box(page)).toHaveValue(/^@\S+.* $/);
}
/** Words after what stands there: filling the box would take the capsules out. */
const type = (page: Page, words: string) => box(page).pressSequentially(words);

test("a picture that was not drawn is said to be so, and the retry says why", async ({
  page,
}) => {
  await open(page, {
    drawFails: "needs 7 GiB, 2 GiB free",
    failures: 1,
  });
  await drawingReady(page);
  await box(page).fill("a red fox");
  await send(page).click();
  const failed = page.getByTestId("image-failed");
  await expect(failed).toContainText("引擎沒有說明原因");
  await expect(page.getByTestId("playground")).toContainText(
    "沒有畫出任何圖片",
  );
  await failed.getByRole("button", { name: "再試一次" }).click();
  await expect(failed).toContainText("needs 7 GiB, 2 GiB free");
  await expect(page.getByTestId("generated-image").locator("img")).toHaveCount(
    0,
  );
  // and it is still said after a reload
  await page.reload();
  await expect(page.getByTestId("image-failed")).toContainText("needs 7 GiB");
});

test("a second failed drawing ends the reply", async ({ page }) => {
  await open(page);
  await page.evaluate(() => {
    const inner = window.fetch;
    window.fetch = (input, init) => {
      if (!String(input).endsWith("/v1/responses")) return inner(input, init);
      const enc = new TextEncoder();
      return Promise.resolve(
        new Response(
          new ReadableStream({
            async start(c) {
              for (let i = 0; i < 6 && !init?.signal?.aborted; i++) {
                const item = { id: `ig_${i}`, type: "image_generation_call" };
                for (const [type, status] of [
                  ["added", "in_progress"],
                  ["done", "failed"],
                ])
                  c.enqueue(
                    enc.encode(
                      `data: ${JSON.stringify({ type: `response.output_item.${type}`, item: { ...item, status } })}\n\n`,
                    ),
                  );
                await new Promise((r) => setTimeout(r, 300));
              }
              try {
                c.close();
              } catch {
                /* the reader went away */
              }
            },
          }),
        ),
      );
    };
  });
  await drawingReady(page);
  await box(page).fill("a red fox");
  await send(page).click();
  await expect(page.getByTestId("playground")).toContainText(
    "畫圖連續失敗兩次",
  );
  await page.waitForTimeout(1500);
  await expect(page.getByTestId("image-failed")).toHaveCount(2);
});

test("a picture is changed through the edit route, in the same conversation", async ({
  page,
}) => {
  const sent = await open(page);
  await attach(page, "pic.png", "image/png", PNG);
  await expect(page.getByTestId("edit-offer")).toHaveCount(0);
  await box(page).fill("make the square green");
  await expect(page.getByTestId("edit-offer")).toContainText("改不了你的圖");
  await page.getByRole("button", { name: "改這張圖" }).click();
  await expect(page.getByTestId("edit-source")).toBeVisible();
  await send(page).click();
  await expect(
    page.getByTestId("generated-image").locator("img"),
  ).toBeVisible();
  const edit = sent.find((s) => s.path === "/v1/images/edits")!;
  expect(edit.body).toContain('name="image"');
  expect(edit.body).toContain("make the square green");
  expect(sent.some((s) => s.path === "/v1/responses")).toBe(false);
  // every picture offers it, the drawn one too
  await page
    .getByTestId("generated-image")
    .getByTestId("continue-with")
    .click();
  await expect(page.getByRole("menuitem", { name: "改這張圖" })).toBeVisible();
});

test("a recording goes as words, a broken speech model is passed over", async ({
  page,
}) => {
  const sent = await open(page);
  await attach(page, "voice.wav", "audio/wav", WAV);
  const words = page.getByTestId("media-words");
  await expect(words).toHaveValue(/the number is 42/);
  await expect(page.getByTestId("media-skipped")).toContainText(
    "Processor not found",
  );
  await words.fill("corrected words");
  await box(page).fill("what was said?");
  await send(page).click();
  await expect(page.getByTestId("playground")).toContainText("word5");
  await expect(page.getByTestId("media-audio")).toContainText(
    "corrected words",
  );
  expect(
    sent.filter((s) => s.path === "/v1/audio/transcriptions"),
  ).toHaveLength(2);
});

test("a video goes as pictures and the words of its sound", async ({
  page,
}) => {
  const sent = await open(page);
  await attach(page, "clip.webm", "video/webm", WEBM);
  await expect(page.getByTestId("media-reach")).toContainText("8 張畫面");
  await expect(page.getByTestId("media-frames").locator("img")).toHaveCount(8);
  await box(page).fill("what is in it?");
  await send(page).click();
  await expect(page.getByTestId("playground")).toContainText("word5");
  const body = sent.find((s) => s.path === "/v1/responses")!.body;
  expect(body.match(/"input_image"/g)).toHaveLength(8);
  expect(body).toContain("Its sound track, written down");
});

test("a model that takes video is sent the video itself", async ({ page }) => {
  const sent = await open(page, { watches: true });
  await attach(page, "clip.webm", "video/webm", WEBM);
  await expect(page.getByTestId("media-reach")).toContainText("影片");
  await box(page).fill("what is in it?");
  await send(page).click();
  await expect(page.getByTestId("playground")).toContainText("word5");
  const body = sent.find((s) => s.path === "/v1/responses")!.body;
  expect(body.match(/"input_video"/g)).toHaveLength(1);
  expect(body).not.toContain('"input_image"');
});

test('"@read aloud" speaks with one request and the reply plays', async ({
  page,
}) => {
  const sent = await open(page);
  await call(page, "朗讀");
  await type(page, "你好");
  await send(page).click();
  await expect(page.getByTestId("reply-sound")).toBeVisible();
  expect(sent.filter((s) => s.path === "/v1/audio/speech")).toHaveLength(1);
  expect(sent.some((s) => s.path === "/v1/responses")).toBeFalsy();
  await page.reload();
  await expect(page.getByTestId("reply-sound")).toBeVisible();
});

test("no room for the picture model: nothing is sent until the person chooses", async ({
  page,
}) => {
  const sent = await open(page, { painterLoaded: false, evict: ["seer"] });
  await call(page, "圖");
  await type(page, "a red fox");
  await expect(page.getByTestId("playground")).toContainText("需要卸載");
  await expect(send(page)).toBeDisabled();
  expect(
    sent.some(
      (s) =>
        s.path.startsWith("/v1/models/") || s.path.startsWith("/v1/images/"),
    ),
  ).toBe(false);
  await page.getByRole("button", { name: "不畫圖" }).click();
});

test('"@image" draws with one call, the name is a chip and never a word', async ({
  page,
}) => {
  const sent = await open(page);
  await call(page, "圖");
  await expect(page.getByTestId("playground")).toContainText("圖片生成");
  await type(page, "雪山前的紅色小屋");
  await send(page).click();
  await expect(
    page.getByTestId("generated-image").locator("img"),
  ).toBeVisible();
  const draw = sent.filter((s) => s.path === "/v1/images/generations");
  expect(draw).toHaveLength(1);
  expect(
    JSON.parse(Buffer.from(draw[0].body, "latin1").toString()).prompt,
  ).toBe("雪山前的紅色小屋");
  expect(sent.some((s) => s.path === "/v1/responses")).toBe(false);
  await expect(
    page
      .getByTestId("playground")
      .locator('[data-yunui="chat-message"]')
      .first(),
  ).toContainText("圖片生成");
  await page.reload();
  await expect(
    page
      .getByTestId("playground")
      .locator('[data-yunui="chat-message"]')
      .first(),
  ).toContainText("圖片生成");
});

test('"@search" names the tool for that message only', async ({ page }) => {
  const sent = await open(page);
  await call(page, "搜");
  await type(page, "玉山");
  await send(page).click();
  await expect(page.getByTestId("playground")).toContainText("word5");
  const first = JSON.parse(
    sent.filter((s) => s.path === "/v1/responses").at(-1)!.body,
  );
  expect(first.tools).toEqual([{ type: "web_search" }]);
  expect(first.tool_choice).toEqual({ type: "web_search" });
  await type(page, "and a plain question");
  await send(page).click();
  await expect
    .poll(() => sent.filter((s) => s.path === "/v1/responses").length)
    .toBe(2);
  const next = JSON.parse(
    sent.filter((s) => s.path === "/v1/responses").at(-1)!.body,
  );
  expect(next.tool_choice).toBeUndefined();
});

test("a mention made after Chinese words stays in its place and out of the words", async ({
  page,
}) => {
  const sent = await open(page);
  await box(page).pressSequentially("幫我@圖");
  await page
    .locator('[data-yunui="chat-composer-source-menu"]')
    .getByRole("option", { name: "圖片生成" })
    .click();
  await box(page).pressSequentially("雪山");
  await send(page).click();
  await expect(
    page.getByTestId("generated-image").locator("img"),
  ).toBeVisible();
  const draw = sent.find((s) => s.path === "/v1/images/generations")!;
  const prompt = JSON.parse(Buffer.from(draw.body, "latin1").toString()).prompt;
  expect(prompt.replace(/\s/g, "")).toBe("幫我雪山");
});

test('"@edit" shows which picture before sending', async ({ page }) => {
  const sent = await open(page);
  await attach(page, "pic.png", "image/png", PNG);
  await call(page, "編輯");
  await expect(page.getByTestId("edit-source")).toBeVisible();
  await type(page, "改成夜晚");
  await send(page).click();
  await expect(
    page.getByTestId("generated-image").locator("img"),
  ).toBeVisible();
  expect(sent.filter((s) => s.path === "/v1/images/edits")).toHaveLength(1);
});

test("what cannot run is dimmed with the reason, and clashes are said first", async ({
  page,
}) => {
  await open(page);
  await box(page).pressSequentially("@");
  const menu = page.locator('[data-yunui="chat-composer-source-menu"]');
  const edit = menu.getByRole("option", { name: "編輯圖片" });
  await expect(edit).toHaveAttribute("aria-disabled", "true");
  await expect(edit).toContainText("這段對話沒有圖片");
  await expect(menu.getByRole("option", { name: "執行程式" })).toBeVisible();
  await box(page).fill("");
  await call(page, "圖片生成");
  await call(page, "搜");
  await type(page, "x");
  await expect(page.getByTestId("playground")).toContainText("無法一起做");
  await expect(send(page)).toBeDisabled();
});

test("Simplified answers are shown in Taiwan Traditional, code left alone", async ({
  page,
}) => {
  await page.addInitScript(() =>
    localStorage.setItem(
      "yunshu.console.chatPrefs",
      JSON.stringify({
        titles: false,
        notify: false,
        agentMode: "build",
        taiwan: true,
      }),
    ),
  );
  await installEngine(page, {
    current: {
      words: 0,
      every: 1,
      tail: "软件和内存设置。\n\n```\n软件内存\n```\n[链接](https://example.com/软件)",
    },
  });
  await page.goto("/console/#/playground");
  await box(page).fill("hi");
  await send(page).click();
  const chat = page.getByTestId("playground");
  await expect(chat).toContainText("軟體和記憶體設定");
  await expect(chat.locator("code").last()).toContainText("软件内存");
  await page.getByTestId("zh-original").click();
  await expect(chat).toContainText("软件和内存设置");
});

test("a long answer goes on to a note and to the speech page", async ({
  page,
}) => {
  await open(page);
  await box(page).fill("hi");
  await send(page).click();
  await expect(page.getByTestId("playground")).toContainText("word5");
  await page
    .getByTestId("playground")
    .getByRole("button", { name: "更多動作" })
    .click();
  await page.getByRole("menuitem", { name: "存成筆記" }).click();
  await page.getByRole("button", { name: "打開" }).click();
  await expect(page.locator("main")).toContainText(/已儲存編輯閱讀.*word5/);
  await page.evaluate(() => (location.hash = "#/playground"));
  await page
    .getByTestId("playground")
    .getByRole("button", { name: "更多動作" })
    .click();
  await page.getByRole("menuitem", { name: "到生成頁唸出來" }).click();
  await expect(
    page
      .getByTestId("speech-text")
      .locator("textarea")
      .or(page.locator("textarea[data-testid=speech-text]")),
  ).toHaveValue(/word5/);
});
