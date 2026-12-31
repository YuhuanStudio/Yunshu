import { expect, test, type Page } from "@playwright/test";
import { installEngine, status } from "./support/chat-fixture";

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
  await expect(page.locator('[data-yunui="chat-composer"]')).toBeVisible();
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
  await plus(page).click();
  await page.getByRole("menuitem", { name: "聲音：default_male" }).click();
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
