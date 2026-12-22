import { expect, test, type Page } from "@playwright/test";
import { status } from "./support/chat-fixture";

/** States that used to show something false. Each test fails on the console before its fix. */

async function engine(
  page: Page,
  routes: Record<string, { status?: number; json: unknown }>,
) {
  await page.addInitScript(() =>
    localStorage.setItem("yunshu.console.url", location.origin),
  );
  await page.route(/\/(v1|debug|console\/api)\//, (route) => {
    const path = new URL(route.request().url()).pathname;
    const hit = routes[path];
    return route.fulfill(hit ?? { status: 404, json: { detail: "n/a" } });
  });
}
const ok = { "/v1/yunshu/status": { json: status } };
const refused = { status: 403, json: { detail: "needs the admin scope" } };

test("a paused engine is not reported healthy or waiting", async ({ page }) => {
  await engine(page, {
    "/v1/yunshu/status": {
      json: {
        ...status,
        serving_paused: { reason: "window", since: 1, retry_after_s: 60 },
      },
    },
  });
  await page.goto("/console/#/overview");
  const verdict = page.getByTestId("health-verdict");
  await expect(verdict).toContainText("已暫停");
  await expect(verdict).not.toContainText("健康");
  await expect(page.getByTestId("overview")).not.toContainText("等待請求");
  await expect(verdict.getByRole("button", { name: "恢復服務" })).toBeVisible();
});

test("a refused /debug read says so instead of showing zeros", async ({
  page,
}) => {
  await engine(page, { ...ok, "/debug/system": refused });
  await page.goto("/console/#/diagnostics");
  const tiles = page.getByTestId("resource-readouts");
  await expect(tiles).toContainText("無權限");
  await expect(tiles).not.toContainText("0 個邏輯核心");
});

test("refused key usage is not shown as no usage", async ({ page }) => {
  await engine(page, {
    ...ok,
    "/v1/yunshu/keys": { json: { object: "list", data: [] } },
    "/v1/yunshu/usage": refused,
  });
  await page.goto("/console/#/keys");
  const usage = page.getByTestId("keys-usage");
  await expect(usage).toContainText("需要管理員權杖");
  await expect(usage).not.toContainText("沒有用量紀錄");
});
