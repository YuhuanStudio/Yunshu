import { expect, test, type Page } from "@playwright/test";
import { installEngine, setPlan } from "./support/chat-fixture";
import { sample, seedChats } from "./support/seed-chats";

/** The person's own message: copy it, or take the conversation back to before it. */

const OPEN = "/console/#/playground?action=open&chat=seed";
const composer = (page: Page) =>
  page.locator('[data-yunui="chat-composer"] textarea');
const mine = (page: Page, words: string) =>
  page.locator("[data-message-id]").filter({ hasText: words }).first();

/** The same talk without its pictures: the fixture streams plain chat only. */
const words = () => ({
  ...sample(),
  messages: sample().messages.map(({ id, role, content }) => ({
    id,
    role,
    content,
  })),
});

async function open(page: Page, chat: object = sample()) {
  await installEngine(page, { current: { words: 3, every: 5 } });
  await seedChats(page, [chat]);
  await page.goto(OPEN);
  await expect(mine(page, "第二個問題")).toBeVisible({ timeout: 20_000 });
}

test("copy and rewind stand beside the pencil, the same size, shown on hover", async ({
  page,
}) => {
  await open(page);
  const row = mine(page, "第二個問題");
  const bar = row.locator('[data-yunui="message-actions"]');
  await expect(bar).toHaveCSS("opacity", "0");
  await row.hover();
  await expect(bar).toHaveCSS("opacity", "1");
  const boxes = [];
  for (const name of ["複製", "倒回到這裡", "編輯訊息"])
    boxes.push((await row.getByRole("button", { name }).boundingBox())!);
  expect(boxes[0]!.x).toBeLessThan(boxes[1]!.x);
  expect(boxes[1]!.x).toBeLessThan(boxes[2]!.x);
  for (const box of boxes) {
    expect(Math.round(box.width)).toBe(Math.round(boxes[2]!.width));
    expect(Math.round(box.height)).toBe(Math.round(boxes[2]!.height));
    expect(Math.round(box.y)).toBe(Math.round(boxes[2]!.y));
  }
});

test("copy takes the words as typed, a mention as @name", async ({ page }) => {
  await open(page);
  await page.evaluate(() => {
    navigator.clipboard.writeText = async (text) => {
      (window as unknown as { __copied: string }).__copied = text;
    };
  });
  const row = mine(page, "幫我看看這張");
  await row.hover();
  await row.getByRole("button", { name: "複製" }).click();
  await expect
    .poll(() => page.evaluate(() => (window as any).__copied))
    .toBe("@圖片生成幫我看看這張，畫一張類似的");
});

test("rewind puts words and attachments back, and undo restores the chat", async ({
  page,
}) => {
  await open(page);
  await composer(page).fill("還沒送出的字");
  const row = mine(page, "第二個問題");
  await row.hover();
  await row.getByRole("button", { name: "倒回到這裡" }).click();
  await expect(composer(page)).toHaveValue("第二個問題");
  await expect(page.getByText("第二個回答。")).toHaveCount(0);
  await expect(page.getByText("畫好了。海裡有珊瑚礁。")).toBeVisible();
  await expect(
    page.locator('[data-yunui="chat-composer"]').getByAltText("second.png"),
  ).toBeVisible();
  await page.getByRole("button", { name: "復原" }).click();
  await expect(page.getByText("第二個回答。")).toBeVisible();
  await expect(composer(page)).toHaveValue("還沒送出的字");
});

test("rewinding the first message brings its mention back, and it can be sent again", async ({
  page,
}) => {
  await open(page);
  const row = mine(page, "幫我看看這張");
  await row.hover();
  await row.getByRole("button", { name: "倒回到這裡" }).click();
  // a capsule is painted into the field's own text
  await expect(composer(page)).toHaveValue(
    "@圖片生成幫我看看這張，畫一張類似的",
  );
  await expect(page.getByText("第二個回答。")).toHaveCount(0);
  await expect(
    page.locator('[data-yunui="chat-composer"]').getByAltText("first.png"),
  ).toBeVisible();
});

test("no rewind while an answer is being written; versions survive one", async ({
  page,
}) => {
  await open(page, words());
  // a second version of the second prompt
  const row = mine(page, "第二個問題");
  await setPlan(page, { words: 200, every: 30 });
  await row.hover();
  await row.getByRole("button", { name: "編輯訊息" }).click();
  await page.getByRole("textbox", { name: "編輯訊息" }).fill("第二個問題改");
  await page.getByRole("button", { name: "儲存並送出" }).click();
  const edited = mine(page, "第二個問題改");
  await expect(page.getByRole("button", { name: "停止" })).toBeVisible();
  await edited.hover();
  await expect(
    edited.getByRole("button", { name: "倒回到這裡" }),
  ).toBeDisabled();
  await page.getByRole("button", { name: "停止" }).click();
  await expect(edited).toContainText("2 / 2");
  // rewinding takes the place and its versions; undo brings both back
  await edited.hover();
  await edited.getByRole("button", { name: "倒回到這裡" }).click();
  await expect(page.getByText("第二個問題改")).toHaveCount(1);
  await page.getByRole("button", { name: "復原" }).click();
  await expect(mine(page, "第二個問題改")).toContainText("2 / 2");
  await mine(page, "第二個問題改").hover();
  await mine(page, "第二個問題改")
    .getByRole("button", { name: /上一/ })
    .click();
  await expect(page.getByText("第二個回答。")).toBeVisible();
});
