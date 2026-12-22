import { expect, test, type Page } from "@playwright/test";
import { installEngine, setPlan } from "./support/chat-fixture";

/** Conversations are never lost. Each test fails on the console before its fix. */

const PLAYGROUND = "/console/#/playground";
const composer = (page: Page) =>
  page.locator('[data-yunui="chat-composer"] textarea');

async function send(page: Page, text: string, last = "word39") {
  await composer(page).fill(text);
  await composer(page).press("Enter");
  await expect(
    page.getByTestId("playground").getByText(last).last(),
  ).toBeVisible();
}
async function history(page: Page) {
  await page.getByRole("button", { name: "預設與紀錄" }).click();
  await page
    .getByTestId("playground-library")
    .getByText("紀錄", { exact: true })
    .click();
  return page.getByTestId("history-list");
}

test("two tabs keep each other's conversations (FE-02)", async ({
  context,
}) => {
  const a = await context.newPage(),
    b = await context.newPage();
  for (const page of [a, b]) {
    await installEngine(page);
    await page.goto(PLAYGROUND);
    await expect(composer(page)).toBeVisible();
  }
  await send(a, "first tab question");
  await expect(a.getByRole("button", { name: "停止" })).toHaveCount(0);
  await send(b, "second tab question");
  await expect(b.getByRole("button", { name: "停止" })).toHaveCount(0);
  await a.reload();
  const list = await history(a);
  await expect(list).toContainText("first tab question");
  await expect(list).toContainText("second tab question");
});

test("a resumed conversation still has its long answer and its attachment (FE-03)", async ({
  page,
}) => {
  await installEngine(page, {
    current: { words: 5, every: 5, tail: ` ${"long ".repeat(5000)}ENDMARK` },
  });
  await page.goto(PLAYGROUND);
  await page.getByRole("button", { name: "加入文件" }).click();
  await page
    .locator('input[type="file"]')
    .last()
    .setInputFiles({
      name: "notes.txt",
      mimeType: "text/plain",
      buffer: Buffer.from("the secret is 42"),
    });
  await expect(page.getByTestId("doc-pending")).toContainText("notes.txt");
  await send(page, "read the notes", "ENDMARK");
  await expect(page.getByRole("button", { name: "停止" })).toHaveCount(0);
  await page.reload();
  const list = await history(page);
  await list.getByRole("button", { name: "繼續" }).click();
  await expect(page.getByTestId("playground")).toContainText("ENDMARK");
  await expect(page.getByTestId("playground")).toContainText("notes.txt");
});
