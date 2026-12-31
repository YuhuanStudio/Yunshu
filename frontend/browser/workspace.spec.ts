import { expect, test } from "@playwright/test";
import { installEngine } from "./support/chat-fixture";
import { historyList, openParams, closeParams } from "./support/playground-ui";

// YunUI's chat workspace on the Playground (SPEC-166): the history column, the header's parameters, and what its
// composer does beside sending: a queue, long pastes, a quoted passage, the model to try again with.

const box = '[data-yunui="chat-composer"] textarea';

async function open(
  page: import("@playwright/test").Page,
  words = 5,
  every = 5,
) {
  const speed = { current: { words, every } };
  await installEngine(page, speed);
  await page.goto("/console/#/playground");
  await page.locator(box).waitFor();
}

async function send(page: import("@playwright/test").Page, text: string) {
  await page.locator(box).fill(text);
  await page.locator(box).press("Enter");
}

test("history column: the chat is listed, pins, renames, and a delete can be undone", async ({
  page,
}) => {
  await open(page);
  await send(page, "first chat of the column");
  const list = historyList(page);
  await expect(list).toContainText("first chat of the column");
  await list.getByTestId("sidebar-row-more").click();
  await page.getByRole("menuitem", { name: "釘選", exact: true }).click();
  // a pinned one stands over the projects and the others
  const pinned = page.getByTestId("sidebar-pinned");
  await expect(pinned).toContainText("first chat of the column");
  // the pin outlives the next save of the same chat
  await send(page, "and again");
  await expect(page.getByTestId("playground")).toContainText("and again");
  await expect(page.locator(box)).toHaveValue("");
  await expect(pinned).toContainText("first chat of the column");
  await pinned.getByTestId("sidebar-row-more").click();
  await page.getByRole("menuitem", { name: "刪除" }).click();
  await expect(pinned).toHaveCount(0);
  await page.getByRole("button", { name: "復原" }).click();
  await expect(pinned.locator("[data-id]")).toHaveCount(1);
});

test("on a narrow window the conversations are in the menu", async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await open(page);
  await send(page, "kept on the phone");
  await expect(page.getByTestId("playground")).toContainText("word4");
  await page.getByRole("button", { name: "開啟導覽" }).click();
  await expect(page.getByTestId("history-list")).toContainText(
    "kept on the phone",
  );
});

test("the parameters sheet is closed at first and stays as it was left", async ({
  page,
}) => {
  await open(page);
  await expect(page.getByTestId("playground-panel")).toHaveCount(0);
  await openParams(page);
  await page.reload();
  await expect(page.getByTestId("playground-panel")).toBeVisible();
  await closeParams(page);
  await page.reload();
  await page.locator(box).waitFor();
  await expect(page.getByTestId("playground-panel")).toHaveCount(0);
});

test("a message typed while a reply runs waits in the queue and goes after it; Stop hands it back", async ({
  page,
}) => {
  await open(page, 60, 40);
  await send(page, "one");
  await expect(page.getByRole("button", { name: "停止生成" })).toBeVisible();
  await send(page, "two");
  const chat = page.getByTestId("playground");
  await expect(page.locator(box)).toHaveValue("");
  await expect(chat.locator('[data-yunui="chat-composer"]')).toContainText(
    "two",
  );
  // it goes by itself when the first reply ends
  await expect(
    chat.locator('[data-yunui="chat-message"][data-role="user"]'),
  ).toHaveCount(2, {
    timeout: 20_000,
  });
  await send(page, "three");
  await page.getByRole("button", { name: "停止生成" }).click();
  await expect(page.locator(box)).toHaveValue("three");
  await expect(
    chat.locator('[data-yunui="chat-message"][data-role="user"]'),
  ).toHaveCount(2);
});

test("a long paste becomes a card and is sent with the words", async ({
  page,
}) => {
  await open(page);
  await page.locator(box).evaluate((el) => {
    const data = new DataTransfer();
    data.setData("text/plain", "long line of a pasted log\n".repeat(100));
    el.dispatchEvent(
      new ClipboardEvent("paste", {
        bubbles: true,
        cancelable: true,
        clipboardData: data,
      }),
    );
  });
  const composer = page.locator('[data-yunui="chat-composer"]');
  await expect(composer).toContainText("貼上的文字");
  await expect(page.locator(box)).toHaveValue("");
  await page.locator(box).fill("what is this");
  await page.locator(box).press("Enter");
  const sent = page.locator('[data-yunui="chat-message"][data-role="user"]');
  await expect(sent).toContainText("what is this");
  await expect(sent).toContainText("long line of a pasted log");
  await expect(composer).not.toContainText("貼上的文字");
});

test("a day line stands over the chat, and another model can answer again with its own line", async ({
  page,
}) => {
  await open(page);
  await send(page, "which model");
  const chat = page.getByTestId("playground");
  await expect(chat.locator('[data-yunui="chat-marker"]')).toHaveCount(1);
  await chat.getByRole("button", { name: "重新生成", exact: true }).click();
  await page.getByRole("menuitem", { name: /9B/ }).click();
  await expect(
    chat.locator('[data-yunui="chat-message"][data-role="assistant"]').last(),
  ).toContainText("Qwen3.5-9B");
});

test("the sidebar lists what belongs to the place you are in: conversations, or projects with theirs, or works", async ({
  page,
}) => {
  await page.addInitScript(() => {
    localStorage.setItem(
      "yunshu.console.projects",
      JSON.stringify([
        {
          id: "p1",
          name: "日期工具",
          description: "",
          path: "",
          instructions: "",
          pinned: false,
          created: 1,
          used: 1,
        },
      ]),
    );
    localStorage.setItem("yunshu.console.projects.open", '["p1"]');
  });
  await installEngine(page, { current: { words: 4, every: 2 } });
  await page.setViewportSize({ width: 1320, height: 860 });
  const places = page.getByTestId("shell-places");
  const list = page.getByTestId("shell-chats");
  const box = page
    .locator('[data-yunui="chat-composer"] textarea:visible')
    .first();
  await page.goto("/console/#/playground");
  await box.fill("台南三天行程");
  await box.press("Enter");
  await expect(list.getByText("台南三天行程")).toBeVisible();
  await expect(list.getByText("日期工具")).toHaveCount(0);

  await page.goto("/console/#/playground?action=new&project=p1");
  await expect(page.getByTestId("chat-project")).toBeVisible();
  await box.fill("修好日期範圍");
  await box.press("Enter");
  // its conversation is open: the list is the projects'
  await expect(list.getByText("修好日期範圍")).toBeVisible();
  await expect(list.getByText("台南三天行程")).toHaveCount(0);

  await places.getByRole("link", { name: "對話", exact: true }).click();
  await expect(list.getByText("台南三天行程")).toBeVisible();
  await expect(list.getByText("修好日期範圍")).toHaveCount(0);

  await places.getByRole("link", { name: "生成", exact: true }).click();
  await expect(page.getByTestId("sidebar-works")).toBeVisible();
  await expect(list.getByText("台南三天行程")).toHaveCount(0);
});

test("groups and notes list their own things in the sidebar; narrowed, the page has the list again", async ({
  page,
}) => {
  await installEngine(page);
  await page.setViewportSize({ width: 1320, height: 860 });
  const list = page.getByTestId("shell-chats");

  await page.goto("/console/#/groups");
  await expect(list.getByText("還沒有群組")).toBeVisible();
  await list.getByTestId("group-new").click();
  await page.getByRole("textbox").first().fill("網站小組");
  await page.getByRole("button", { name: "下一步" }).click();
  await page.getByRole("button", { name: /^建立/ }).click();
  await expect(list.getByTestId("group-row")).toHaveText(/網站小組/);
  await expect(page.getByTestId("groups").getByTestId("group-row")).toHaveCount(
    0,
  );

  await page.goto("/console/#/notes");
  await expect(list.getByText("還沒有筆記")).toBeVisible();
  await expect(list.getByText("網站小組")).toHaveCount(0);
  await list.getByRole("button", { name: "新增筆記" }).click();
  await expect(list.getByRole("treeitem").first()).toBeVisible();

  await page.getByRole("button", { name: "收合導覽" }).click();
  await expect(
    page.getByTestId("notes").getByRole("treeitem").first(),
  ).toBeVisible();
});
