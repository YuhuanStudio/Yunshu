import { join } from "node:path";
import { expect, test } from "@playwright/test";
import { installEngine } from "./support/chat-fixture";

test("server history opens, continues, and confirms deletion", async ({
  page,
}, testInfo) => {
  await installEngine(page);
  const actions: string[] = [];
  await page.route("**/v1/chat/completions**", async (route) => {
    const req = route.request(),
      path = new URL(req.url()).pathname;
    if (req.method() === "DELETE") {
      actions.push(path);
      return route.fulfill({ json: { deleted: true } });
    }
    if (req.method() !== "GET") return route.fallback();
    if (path.endsWith("/messages"))
      return route.fulfill({
        json: {
          data: [{ id: "m1", role: "user", content: "stored question" }],
          has_more: false,
        },
      });
    const completion = {
      id: "c1",
      model: "Qwen",
      choices: [{ message: { role: "assistant", content: "stored answer" } }],
    };
    return route.fulfill({
      json: path.endsWith("/c1")
        ? completion
        : { data: [completion], has_more: false },
    });
  });
  await page.setViewportSize({ width: 390, height: 900 });
  await page.goto("/console/#/playground");
  await page.getByRole("button", { name: "更多操作" }).click();
  await page.getByText("預設與紀錄", { exact: true }).click();
  await page
    .getByTestId("playground-library")
    .getByText("紀錄", { exact: true })
    .click();
  await page.getByText("伺服器上儲存", { exact: true }).click();
  await expect(
    page.getByRole("button", { name: /stored question/ }),
  ).toBeVisible();
  for (const width of [390, 1440]) {
    await page.setViewportSize({ width, height: 900 });
    await page.screenshot({
      path: process.env.CODEX104_SHOTS
        ? join(process.env.CODEX104_SHOTS, `stored-${width}.png`)
        : testInfo.outputPath(`stored-${width}.png`),
      fullPage: true,
    });
  }
  await page.getByRole("button", { name: /stored question/ }).click();
  await expect(page.getByTestId("playground")).toContainText("stored question");
  await expect(page.getByTestId("playground")).toContainText("stored answer");
  await page.locator('[data-yunui="chat-composer"] textarea').fill("continue");
  await page.locator('[data-yunui="chat-composer"] textarea').press("Enter");
  await expect(page.getByTestId("playground")).toContainText("word39");
  await page.getByRole("button", { name: "預設與紀錄" }).click();
  await page
    .getByTestId("playground-library")
    .getByText("紀錄", { exact: true })
    .click();
  await page.getByText("伺服器上儲存", { exact: true }).click();
  await page
    .getByTestId("stored-chats")
    .getByRole("button", { name: "更多動作" })
    .click();
  await page.getByRole("menuitem", { name: "刪除" }).click();
  expect(actions).toEqual([]);
  await page
    .getByLabel("刪除已存聊天？")
    .getByRole("button", { name: "刪除" })
    .click();
  await expect.poll(() => actions.length).toBe(1);
});
