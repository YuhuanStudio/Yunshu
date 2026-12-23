import { expect, test, type Page } from "@playwright/test";
import { installEngine } from "./support/chat-fixture";

const composer = (page: Page) =>
  page.locator('[data-yunui="chat-composer"] textarea');

test("parameters kept for a model come back after a reload", async ({
  page,
}) => {
  await installEngine(page);
  await page.goto("/console/#/playground");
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
  await expect(page.getByTestId("playground")).toContainText("word39");
  await expect(page.getByTestId("memory-wait")).toHaveCount(0);
  expect(
    await page.evaluate(
      () => (window as unknown as { __calls: number }).__calls,
    ),
  ).toBe(2);
});

test("the exported file carries the per-model defaults and import restores them", async ({
  page,
}) => {
  await installEngine(page);
  await page.goto("/console/#/playground");
  await page.getByRole("button", { name: /更多取樣參數/ }).click();
  await page.getByLabel("Top P").fill("0.8");
  await page.getByRole("button", { name: "設為此模型預設" }).click();
  await page.getByRole("button", { name: "預設與紀錄" }).click();
  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: "匯出", exact: true }).click();
  const file = await (await download).path();
  await page.evaluate(() => localStorage.clear());
  await page.reload();
  await page.getByRole("button", { name: "預設與紀錄" }).click();
  await page
    .getByTestId("library-transfer")
    .locator('input[type="file"]')
    .setInputFiles(file);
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
