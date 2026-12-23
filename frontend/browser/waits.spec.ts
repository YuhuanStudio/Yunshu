import { expect, test } from "@playwright/test";
import { waitingEngine } from "./support/waits-fixture";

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
  await expect(page.getByTestId("engine-waits")).toContainText("完整還原前綴快取");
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
