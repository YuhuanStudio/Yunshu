import { readFileSync } from "node:fs";
import { expect, test, type Page } from "@playwright/test";
import { installEngine, status } from "./support/chat-fixture";
import { quietFeed } from "./support/quiet-feed";

const CHAT = ["/v1/chat/completions", "/v1/responses"];
const row = (id: string, output: string[]) => ({
  id,
  kind: "vlm",
  input_modalities: ["text"],
  output_modalities: output,
  loaded: true,
  loading: false,
  pinned: false,
  size_gb: 4,
  idle_s: 0,
  keep_alive_s: null,
  expires_in_s: null,
});
const card = (id: string, extra: object) => ({
  id,
  yunshu: {
    api: { endpoints: CHAT },
    tools: { supported: true },
    request_parameters: {},
    ...extra,
  },
});

async function open(page: Page, output: string[]) {
  await installEngine(page, { current: { words: 4, every: 5 } });
  // a spoken request is answered with words and sound, as the engine streams them
  await page.addInitScript(() => {
    const next = window.fetch.bind(window);
    (window as unknown as { __sent: string[] }).__sent = [];
    window.fetch = async (input, init = {}) => {
      const body = typeof init.body === "string" ? init.body : "";
      if (!body.includes('"modalities"')) return next(input, init);
      (window as unknown as { __sent: string[] }).__sent.push(body);
      const event = (data: unknown) => `data: ${JSON.stringify(data)}\n\n`;
      const delta = (d: object) => event({ choices: [{ delta: d }] });
      const sound = btoa(String.fromCharCode(...new Uint8Array(4800)));
      return new Response(
        delta({ role: "assistant" }) +
          delta({ content: "Spoken words.", audio: { id: "a1" } }) +
          delta({ audio: { id: "a1", data: sound } }) +
          event({ choices: [{ delta: {}, finish_reason: "stop" }] }) +
          "data: [DONE]\n\n",
        { headers: { "Content-Type": "text/event-stream" } },
      );
    };
  });
  await page.route("**/v1/yunshu/status", (r) =>
    r.fulfill({ json: { ...status, models: [row("talker", output)] } }),
  );
  await page.route("**/v1/models", (r) =>
    r.fulfill({
      json: {
        data: [
          card("talker", {
            output_modalities: output,
            ...(output.includes("audio")
              ? { audio: { voices: ["default_female", "default_male"] } }
              : {}),
          }),
        ],
      },
    }),
  );
  await page.goto("/console/#/playground");
  // with the model's name the row of buttons has its place: a click before that lands beside it
  await expect(composer(page)).toContainText("talker");
}

const composer = (page: Page) => page.locator('[data-yunui="chat-composer"]');
const plus = (page: Page) =>
  composer(page).getByRole("button", { name: "加入檔案與工具" });

test("a model that speaks: the reply is heard, kept with its words, in the chosen voice", async ({
  page,
}) => {
  await open(page, ["text", "audio"]);
  await plus(page).click();
  await page.getByRole("menuitemcheckbox", { name: /朗讀回答/ }).click();
  await page.keyboard.press("Escape");
  await expect(page.getByRole("menu")).toHaveCount(0);
  // the voice's button stands right behind the chip and opens the sheet
  await composer(page).getByTestId("voice-change").click();
  const sheet = page.getByTestId("voice-sheet");
  await sheet.locator('[data-voice="default_male"]').click();
  await page.getByRole("button", { name: "完成" }).click();
  await page.getByRole("textbox", { name: "訊息" }).fill("hello");
  await page.getByRole("button", { name: "傳送", exact: true }).click();
  await expect(page.getByTestId("reply-sound")).toBeVisible();
  await expect(page.getByTestId("playground")).toContainText("Spoken words.");
  const sent = await page.evaluate(
    () => (window as unknown as { __sent: string[] }).__sent,
  );
  const body = JSON.parse(sent[0]);
  expect(body.modalities).toEqual(["text", "audio"]);
  expect(body.audio).toEqual({ voice: "default_male", format: "pcm16" });
  expect(body.tools).toBeUndefined();
  expect(body.web_search_options).toBeUndefined();
  await page.reload();
  await expect(page.getByTestId("reply-sound")).toBeVisible();
});

test("a model that cannot speak offers no spoken reply", async ({ page }) => {
  await open(page, ["text"]);
  await plus(page).click();
  await expect(page.getByRole("menu")).toBeVisible();
  await expect(
    page.getByRole("menuitemcheckbox", { name: /朗讀回答/ }),
  ).toHaveCount(0);
});

// Found on a real engine: with a quiet feed nothing redrew the page when the cards came after the status, and the
// controls that depend on a card were missing. The two answers are the gateway's own, for MiniCPM-o 5.5 not loaded.
const real = JSON.parse(
  readFileSync(
    new URL("./fixtures/real-speaking-model.json", import.meta.url),
    "utf8",
  ),
);

test("the switch is there although the cards come after the status and the engine is quiet", async ({
  page,
}) => {
  await page.addInitScript(() =>
    localStorage.setItem("yunshu.console.url", location.origin),
  );
  await page.route("**/v1/**", async (r) => {
    const path = new URL(r.request().url()).pathname;
    if (path === "/v1/yunshu/status") return r.fulfill({ json: real.status });
    if (path !== "/v1/models")
      return r.fulfill({ status: 404, json: { detail: "Not Found" } });
    await new Promise((later) => setTimeout(later, 1500));
    await r.fulfill({ json: real.models });
  });
  await quietFeed(page);
  await page.goto("/console/#/playground");
  await page.waitForTimeout(8000);
  await plus(page).click();
  await expect(
    page.getByRole("menuitemcheckbox", { name: /朗讀回答/ }),
  ).toBeVisible({ timeout: 3000 });
});
