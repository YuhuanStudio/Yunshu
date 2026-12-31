import { readFileSync } from "node:fs";
import { expect, test, type Page } from "@playwright/test";
import { installEngine, status } from "./support/chat-fixture";
import { openLibrary, openParams, closeParams } from "./support/playground-ui";

const composer = (page: Page) =>
  page.locator('[data-yunui="chat-composer"] textarea');

test("parameters kept for a model come back after a reload", async ({
  page,
}) => {
  await installEngine(page);
  await page.goto("/console/#/playground");
  await openParams(page);
  await page.getByRole("button", { name: /更多取樣參數/ }).click();
  await page.getByLabel("Top P").fill("0.8");
  await page.getByRole("button", { name: "設為此模型預設" }).click();
  await page.reload();
  await expect(page.getByLabel("Top P")).toHaveValue("0.8");
  await page.getByRole("button", { name: "清除預設" }).click();
  await page.reload();
  await expect(
    page.getByRole("button", { name: "更多取樣參數" }),
  ).toBeVisible();
});

test("a memory_busy refusal is waited out once", async ({ page }) => {
  await installEngine(page);
  await page.addInitScript(() => {
    const inner = window.fetch;
    const w = window as unknown as { __calls: number };
    w.__calls = 0;
    window.fetch = (input, init) => {
      if (String(input).endsWith("/v1/chat/completions") && ++w.__calls === 1) {
        const error = {
          message: "not enough memory yet",
          code: "memory_busy",
          x_yunshu: { reason: "memory_busy", retry_after_s: 2 },
        };
        return Promise.resolve(
          new Response(`data: ${JSON.stringify({ error })}\n\n`),
        );
      }
      return inner(input, init);
    };
  });
  await page.goto("/console/#/playground");
  await composer(page).fill("hello");
  await composer(page).press("Enter");
  await expect(page.getByTestId("memory-wait")).toContainText("正在等記憶體");
  await expect(page.getByTestId("playground")).toContainText("word39", {
    timeout: 25_000, // the wait and the answer take 4 s at best
  });
  await expect(page.getByTestId("memory-wait")).toHaveCount(0);
  expect(
    await page.evaluate(
      () => (window as unknown as { __calls: number }).__calls,
    ),
  ).toBe(2);
});

test("Anthropic memory refusal waits and retries once", async ({ page }) => {
  await installEngine(page);
  let calls = 0;
  await page.route("**/v1/messages", async (route) => {
    calls++;
    const event =
      calls === 1
        ? 'event: error\ndata: {"type":"error","error":{"type":"overloaded_error","message":"busy","x_yunshu":{"reason":"memory_busy","retry_after_s":1}}}\n\n'
        : 'event: message_start\ndata: {"type":"message_start","message":{"id":"m1","usage":{"input_tokens":1,"output_tokens":0}}}\n\nevent: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\nevent: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Recovered"}}\n\nevent: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":1}}\n\nevent: message_stop\ndata: {"type":"message_stop"}\n\n';
    await route.fulfill({
      status: 200,
      headers: { "Content-Type": "text/event-stream" },
      body: event,
    });
  });
  await page.goto("/console/#/playground");
  await openParams(page);
  await page
    .getByRole("group", { name: "API 格式" })
    .getByRole("button")
    .click();
  await page.getByRole("option", { name: "Anthropic Messages" }).click();
  await closeParams(page);
  await composer(page).fill("hello");
  await composer(page).press("Enter");
  await expect(page.getByTestId("memory-wait")).toBeVisible();
  await expect(page.getByTestId("playground")).toContainText("Recovered");
  expect(calls).toBe(2);
});

test("the exported file carries the per-model defaults and import restores them", async ({
  page,
}) => {
  await installEngine(page);
  await page.goto("/console/#/playground");
  await openParams(page);
  await page.getByRole("button", { name: /更多取樣參數/ }).click();
  await page.getByLabel("Top P").fill("0.8");
  await page.getByRole("button", { name: "設為此模型預設" }).click();
  await closeParams(page);
  await openLibrary(page);
  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: "匯出", exact: true }).click();
  const file = await (await download).path();
  await page.evaluate(() => localStorage.clear());
  await page.reload();
  await openLibrary(page);
  await page
    .getByTestId("library-transfer")
    .locator('input[type="file"]')
    .setInputFiles({
      name: "library.json",
      mimeType: "application/json",
      buffer: readFileSync(file!),
    });
  await expect
    .poll(() =>
      page.evaluate(() =>
        Object.entries(localStorage)
          .filter(([k]) => k.startsWith("yunshu.console.playground.defaults:"))
          .map(([, v]) => v)
          .join(),
      ),
    )
    .toContain('"topP":0.8');
});

test("with nothing loaded, a first chat starts on a model that can chat", async ({
  page,
}) => {
  await installEngine(page);
  const model = (id: string, kind: string) => ({
    ...status.models[0],
    id,
    kind,
    loaded: false,
  });
  await page.route("**/v1/yunshu/status", (route) =>
    route.fulfill({
      json: {
        ...status,
        models: [model("Z-Image-Turbo", "image"), model("Qwen3-4B", "llm")],
      },
    }),
  );
  await page.goto("/console/#/playground");
  await expect(
    page.locator('[data-yunui="chat-composer"]').getByText(/Qwen3/),
  ).toBeVisible();
  await expect(page.getByText("這個模型不能聊天")).toHaveCount(0);
});
