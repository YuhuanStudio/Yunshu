import { join } from "node:path";
import { expect, test } from "@playwright/test";
import { waitingEngine } from "./support/waits-fixture";

test("quality lists results and confirms destructive actions", async ({
  page,
}, testInfo) => {
  await waitingEngine(page);
  const actions: string[] = [];
  await page.route("**/v1/evals**", async (route) => {
    const req = route.request(),
      path = new URL(req.url()).pathname;
    if (req.method() !== "GET") {
      actions.push(`${req.method()} ${path}`);
      return route.fulfill({ json: { deleted: true } });
    }
    if (path === "/v1/evals")
      return route.fulfill({
        json: { data: [{ id: "e1", name: "Example" }], has_more: false },
      });
    if (path.endsWith("/runs"))
      return route.fulfill({
        json: {
          data: [
            {
              id: "r1",
              name: "Run",
              status: "in_progress",
              result_counts: { passed: 1, failed: 1, errored: 1 },
            },
          ],
          has_more: false,
        },
      });
    if (path.endsWith("/output_items"))
      return route.fulfill({
        json: {
          data: [
            { id: "bad-row", status: "fail", detail: "wrong" },
            { id: "error-row", status: "error" },
          ],
          has_more: false,
        },
      });
    return route.fulfill({ status: 404 });
  });
  await page.setViewportSize({ width: 390, height: 900 });
  await page.goto("/console/#/diagnostics");
  await page.getByRole("button", { name: "品質", exact: true }).first().click();
  await page.getByRole("button", { name: "Example" }).click();
  await page.getByRole("button", { name: "Run" }).click();
  await expect(page.getByTestId("quality-page")).toContainText("失敗：1");
  await expect(page.getByText("失敗: bad-row")).toBeVisible();
  for (const width of [390, 1440]) {
    await page.setViewportSize({ width, height: 900 });
    await page.screenshot({
      path: process.env.CODEX104_SHOTS
        ? join(process.env.CODEX104_SHOTS, `quality-${width}.png`)
        : testInfo.outputPath(`quality-${width}.png`),
      fullPage: true,
    });
  }
  await page.getByRole("button", { name: "取消執行" }).click();
  expect(actions).toEqual([]);
  await page.getByRole("button", { name: "確認", exact: true }).click();
  await expect.poll(() => actions.length).toBe(1);
  expect(actions[0]).toBe("POST /v1/evals/e1/runs/r1/cancel");
});

test("request list at phone and desktop widths", async ({ page }, testInfo) => {
  await waitingEngine(page);
  await page.setViewportSize({ width: 390, height: 900 });
  await page.goto("/console/#/requests");
  await expect(page.getByTestId("request-class").first()).toBeVisible();
  for (const width of [390, 1440]) {
    await page.setViewportSize({ width, height: 900 });
    if (width === 1440) {
      const name = page
        .locator("[data-testid=request-identity] [data-entity-name]")
        .first();
      await expect(name).toHaveText("Qwen3.8-27B");
      expect(
        await name.evaluate((el) => el.clientWidth >= el.scrollWidth),
      ).toBe(true);
    }
    await page.screenshot({
      path: process.env.CODEX104_SHOTS
        ? join(process.env.CODEX104_SHOTS, `requests-${width}.png`)
        : testInfo.outputPath(`requests-${width}.png`),
      fullPage: true,
    });
  }
});
