import { expect, test } from "@playwright/test";
import { waitingEngine } from "./support/waits-fixture";
import { status } from "./support/chat-fixture";

test("background requests are marked and can be filtered out", async ({
  page,
}) => {
  await waitingEngine(page);
  await page.goto("/console/#/requests");
  await expect(page.getByTestId("request-class")).toContainText("背景");
  await page.getByRole("button", { name: "全部類別" }).click();
  await page.getByRole("option", { name: "有人在等" }).click();
  await expect(page.getByTestId("request-class")).toHaveCount(0);
});

test("diagnostics reports long waits, slower paths and lent memory", async ({
  page,
}) => {
  await waitingEngine(page);
  await page.goto("/console/#/diagnostics");
  await expect(page.getByTestId("engine-waits")).toContainText(
    "完整還原前綴快取",
  );
  await expect(page.getByTitle("apc_full_restore")).toBeVisible();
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
