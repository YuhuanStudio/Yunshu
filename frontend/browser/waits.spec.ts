import { expect, test } from "@playwright/test";
import { waitingEngine } from "./support/waits-fixture";
import { status } from "./support/chat-fixture";

test("background requests are marked and can be filtered out", async ({
  page,
}) => {
  await waitingEngine(page);
  await page.goto("/console/#/requests");
  await expect(page.getByRole("img", { name: /可以等/ }).filter({ visible: true })).toHaveCount(1);
  await page.getByRole("button", { name: "全部類別" }).click();
  await page.getByRole("option", { name: "一般" }).click();
  await expect(page.getByRole("img", { name: /可以等/ })).toHaveCount(0);
});

test("diagnostics reports long waits, slower paths and lent memory", async ({
  page,
}) => {
  await waitingEngine(page);
  await page.goto("/console/#/diagnostics");
  // slower paths are one health row, not a card for a label and a number
  const checks = page.getByTestId("health-checks");
  await expect(checks).toContainText("重用先前內容時走了慢的方式 3");
  await expect(checks).toContainText("沒有用推測解碼加速 1");
  await expect(checks.getByTitle(/apc_full_restore 3/)).toBeVisible();
  await expect(page.getByTitle("waits for quantize-qwen")).toContainText(
    "等待 quantize-qwen",
  );
  await expect(page.getByTitle("swap grew 1.2 GiB")).toContainText(
    "交換空間增加 1.2 GiB",
  );
  await expect(
    page.getByTitle("needs 10.0 GiB, 2.0 GiB is free for background work"),
  ).toContainText("背景工作可用 2.0 GiB");
  await expect(
    page.getByTitle(
      "needs 10.00 GiB, headroom 2.00 GiB (keeping 1.0 GiB free)",
    ),
  ).toContainText("保留 1.0 GiB");
  await expect(
    page.getByTitle(
      "needs 10.00 GiB, 2.00 GiB free; waiting up to 30 s for other programs",
    ),
  ).toContainText("等待其他程式最多 30 秒");
  await expect(
    page.getByTitle("host memory pressure is critical"),
  ).toContainText("主機記憶體壓力嚴重");
  await expect(page.getByTitle("unknown reason")).toContainText(
    "unknown reason",
  );
  await expect(page.getByTestId("lease-rows")).toContainText("quantize-qwen");
});

test("voice says what a text model lacks for a talk", async ({ page }) => {
  await waitingEngine(page);
  await page.goto("/console/#/studio/voice");
  await expect(page.getByTestId("voice-missing-asr")).toBeVisible();
  await expect(page.getByTestId("voice-missing-tts")).toBeVisible();
  await expect(page.getByTestId("voice-connect")).toBeDisabled();
});

test("a diagnostics row with a complaint links to where it is put right", async ({
  page,
}) => {
  await waitingEngine(page);
  await page.route("**/v1/yunshu/status", (route) =>
    route.fulfill({
      json: {
        ...status,
        models: status.models.map((m) => ({ ...m, loaded: false })),
        serving_paused: { reason: "upgrade", since: 1, retry_after_s: 60 },
        memory: { active_gb: 60, cache_gb: 1, peak_gb: 61, total_gb: 64 },
      },
    }),
  );
  await page.goto("/console/#/diagnostics");
  await expect(
    page.getByTestId("fix-memory").getByRole("link", { name: "清除前綴快取" }),
  ).toHaveAttribute("href", "#/cache?action=clear");
  await expect(
    page.getByTestId("fix-engine").getByRole("button"),
  ).toBeVisible();
});

for (const [locale, phrase] of [
  ["en", "Swap grew by 1.2 GiB"],
  ["zh-CN", "交换空间增加 1.2 GiB"],
  ["zh-TW", "交換空間增加 1.2 GiB"],
] as const) {
  test(`wait reasons in ${locale}`, async ({ page }) => {
    await page.addInitScript(
      (locale) => localStorage.setItem("yunshu.console.locale", locale),
      locale,
    );
    await waitingEngine(page);
    await page.goto("/console/#/diagnostics");
    await expect(page.getByTitle("swap grew 1.2 GiB")).toContainText(phrase);
  });
}
