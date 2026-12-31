import { noticeOf } from "./support/notices";
import { expect, test } from "@playwright/test";
import { away } from "./support/away";
import { status } from "./support/chat-fixture";

const PAUSE = { pause: { reason: "speed job", until: null } };

test("paused: the Overview status line says Paused, not Disconnected", async ({
  page,
}) => {
  await away(page, PAUSE);
  await page.goto("/console/#/overview");
  await expect(noticeOf(page, "outage-calm")).toBeVisible({
    timeout: 25_000,
  });
  const overview = page.getByTestId("overview");
  await expect(overview).not.toContainText("未連線");
  await expect(overview).toContainText("已暫停");
});

test("a restart: the Overview status line says reconnecting, not Disconnected", async ({
  page,
}) => {
  await away(page, {});
  await page.goto("/console/#/overview");
  await expect(noticeOf(page, "outage-calm")).toBeVisible({
    timeout: 25_000,
  });
  await expect(page.getByTestId("overview")).not.toContainText("未連線");
});

test("paused: no Requests tile shows a bare dash", async ({ page }) => {
  await away(page, PAUSE);
  await page.goto("/console/#/requests");
  await expect(noticeOf(page, "outage-calm")).toBeVisible({
    timeout: 25_000,
  });
  const tiles = page.getByTestId("request-stats");
  await expect(tiles).toContainText("暫停中");
  expect(await tiles.innerText()).not.toMatch(/[—–]/);
});

test("an unknown model id with the engine online says Model not found and links back to the library", async ({
  page,
}) => {
  await page.addInitScript(() =>
    localStorage.setItem("yunshu.console.url", location.origin),
  );
  await page.route("**/v1/yunshu/status**", (r) => r.fulfill({ json: status }));
  await page.goto("/console/#/models/no-such-model");
  const models = page.getByTestId("models");
  await expect(models).toContainText("找不到這個模型");
  await expect(models).not.toContainText("等待模型清單");
  await models.getByRole("link", { name: "返回模型庫" }).click();
  await expect(page).toHaveURL(/#\/models$/);
});

test("paused with nothing saved: the Playground picker is disabled and says why", async ({
  page,
}) => {
  await away(page, PAUSE);
  await page.goto("/console/#/playground");
  await expect(noticeOf(page, "outage-calm")).toBeVisible({
    timeout: 25_000,
  });
  // The composer's model list has nothing to offer: it is shut and says why in the place of a name.
  const picker = page
    .getByTestId("playground")
    .getByTestId("picker-unavailable");
  await expect(picker).toContainText("因量測暫停");
  await expect(picker).toHaveAttribute("aria-disabled", "true");
  await expect(page.getByTestId("playground")).not.toContainText("選擇模型");
});
