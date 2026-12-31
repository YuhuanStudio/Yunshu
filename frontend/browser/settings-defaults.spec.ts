import { expect, test, type Page } from "@playwright/test";
import { installStudio, MODELS } from "./support/studio-fixtures";
import { installEngine, status } from "./support/chat-fixture";

const stored = (page: Page) =>
  page.evaluate(() =>
    Object.entries(localStorage)
      .filter(([k]) => k.startsWith("yunshu.console.defaults:"))
      .map(([, v]) => JSON.parse(v as string)),
  );
const row = (page: Page, task: string) =>
  page
    .locator(".yunui-setting-row")
    .filter({ has: page.getByTestId(`default-${task}`) });
const picker = (page: Page, name: string) =>
  page.getByRole("group", { name, exact: true }).getByRole("button");
const open = async (page: Page) => {
  await page.goto("/console/#/settings/defaults", {
    waitUntil: "domcontentloaded",
  });
  await expect(page.getByTestId("settings-defaults")).toBeVisible();
};

test("one row per task in four groups, each naming one model", async ({
  page,
}) => {
  await installStudio(page);
  await open(page);
  for (const group of ["對話", "圖片與影片", "聲音", "文件與搜尋"])
    await expect(
      page.getByRole("heading", { name: group, exact: true }),
    ).toBeVisible();
  await expect(picker(page, "朗讀")).toContainText("Kokoro");
  await picker(page, "朗讀").click();
  // only models that can do it
  await expect(page.getByRole("option", { name: /Whisper/ })).toHaveCount(0);
  await expect(page.getByRole("option", { name: /自動/ })).toHaveCount(0);
});

test("every row is drawn alike", async ({ page }) => {
  await installStudio(page);
  await open(page);
  await expect(picker(page, "朗讀")).toContainText("Kokoro");
  const heights = await page
    .getByTestId("settings-defaults")
    .locator(".yunui-setting-row")
    .evaluateAll((rows) =>
      rows.map((r) => Math.round(r.getBoundingClientRect().height)),
    );
  expect(Math.max(...heights) - Math.min(...heights)).toBeLessThanOrEqual(2);
});

test("a choice is saved; a model that will need loading is said", async ({
  page,
}) => {
  await installStudio(page);
  await open(page);
  await expect(row(page, "video")).toContainText("尚未載入");
  await picker(page, "生成影片").click();
  await page.getByRole("option", { name: /MiniMax/ }).click();
  expect((await stored(page))[0].video).toBe("MiniMax-H3");
});

test("a chosen model that is gone is said and kept", async ({ page }) => {
  await installStudio(page);
  await page.addInitScript(() => {
    const at = `yunshu.console.defaults:${location.origin}`;
    localStorage.setItem(at, JSON.stringify({ speak: "Old-Voice" }));
  });
  await open(page);
  await expect(row(page, "speak")).toContainText("Old-Voice 已經不在了");
  await expect(picker(page, "朗讀")).not.toContainText("Kokoro");
  expect((await stored(page))[0].speak).toBe("Old-Voice");
});

test("no model can do it: said, with a search of the download page", async ({
  page,
}) => {
  await installStudio(page);
  await page.route("**/v1/yunshu/status", (route) =>
    route.fulfill({
      json: {
        object: "yunshu.status",
        version: "fixture",
        state: "ready",
        uptime_s: 1,
        load_error: null,
        models: MODELS.filter((m) => m.kind !== "embedding"),
        memory: { active_gb: 1, cache_gb: 0, peak_gb: 1, total_gb: 64 },
        requests: { active: 0, queued: 0, prefill: 0, decode: 0, items: [] },
        last: null,
        throughput: {
          window_s: 60,
          requests: 0,
          prompt_tokens: 0,
          completion_tokens: 0,
          live_decode_tps: null,
          cold_prefill_tps: null,
          window_decode_tps: null,
        },
      },
    }),
  );
  await open(page);
  await expect(row(page, "embed")).toContainText("沒有能做這件事的模型");
  await expect(
    row(page, "embed").getByRole("link", { name: "下載模型" }),
  ).toHaveAttribute("href", /downloads\?search=embedding/);
});

test("settings search finds a row", async ({ page }) => {
  await installStudio(page);
  await open(page);
  const search = page.getByPlaceholder("搜尋設定").first();
  await search.fill("重新排序");
  await expect(
    page.getByRole("button", { name: "預設模型" }).first(),
  ).toBeVisible();
  await search.fill("長期記憶");
  await expect(
    page.getByRole("button", { name: "即時對話" }).first(),
  ).toBeVisible();
});

test("a reply is translated under itself, and the original is a press away", async ({
  page,
}) => {
  await installEngine(page);
  // the fixture answers in the page; a translation is answered here and noted
  await page.addInitScript(() => {
    const inner = window.fetch;
    window.fetch = (input, init) => {
      const body = String(input).endsWith("/v1/chat/completions")
        ? JSON.parse(String(init?.body))
        : null;
      if (!body?.messages[0].content.startsWith("Translate"))
        return inner(input, init);
      (window as unknown as { __asked: unknown }).__asked = body.messages;
      return Promise.resolve(
        new Response(
          'data: {"choices":[{"delta":{"content":"Hello there."}}]}\n\ndata: [DONE]\n\n',
        ),
      );
    };
  });
  await page.goto("/console/#/playground", { waitUntil: "domcontentloaded" });
  const prompt = page.locator('[data-yunui="chat-composer"] textarea');
  await prompt.fill("hi");
  await prompt.press("Enter");
  await expect(page.getByTestId("playground")).toContainText("word39");
  await page.locator("[data-more]").last().click();
  await page.getByRole("menuitem", { name: "翻譯" }).click();
  const translation = page.getByTestId("translation");
  await expect(translation).toContainText("Hello there.");
  const asked = await page.evaluate(
    () => (window as unknown as { __asked: { content: string }[] }).__asked,
  );
  expect(asked[0].content).toContain("Traditional Chinese");
  expect(asked[1].content).toContain("word39");
  await translation.getByRole("button", { name: "看原文" }).click();
  await expect(translation).toHaveCount(0);
  await expect(page.getByTestId("playground")).toContainText("word39");
});
