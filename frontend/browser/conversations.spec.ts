import { expect, test, type Page } from "@playwright/test";
import { installEngine, setPlan } from "./support/chat-fixture";
import { historyList } from "./support/playground-ui";

/** Conversations are never lost. Each test fails on the console before its fix. */

const PLAYGROUND = "/console/#/playground";
const composer = (page: Page) =>
  page.locator('[data-yunui="chat-composer"] textarea');

async function send(page: Page, text: string, last = "word39") {
  await composer(page).fill(text);
  await composer(page).press("Enter");
  await expect(
    page.getByTestId("playground").getByText(last).last(),
    // the fixture streams a word every 30 ms or more; a throttled browser takes longer
  ).toBeVisible({ timeout: 20_000 });
}
async function history(page: Page) {
  return historyList(page);
}

test("two tabs keep each other's conversations (FE-02)", async ({
  context,
}) => {
  const a = await context.newPage(),
    b = await context.newPage();
  for (const page of [a, b]) {
    await installEngine(page);
    await page.goto(PLAYGROUND);
    // a cold dev server compiles the page on the first visit
    await expect(composer(page)).toBeVisible({ timeout: 20_000 });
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
  await page
    .locator('[data-yunui="chat-composer"] input[type="file"]')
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
  await list.locator("[data-row]").first().click();
  await expect(page.getByTestId("playground")).toContainText("ENDMARK");
  await expect(page.getByTestId("playground")).toContainText("notes.txt");
});

test("a stopped answer stays in the chat, in history and in the next request (FE-24)", async ({
  page,
}) => {
  const plan = { current: { words: 400, every: 30 } };
  await installEngine(page, plan);
  await page.addInitScript(() => {
    const w = window as unknown as { __sent: string[] };
    w.__sent = [];
    const inner = window.fetch.bind(window);
    window.fetch = (input, init) => {
      if (String(input).includes("/chat/completions"))
        w.__sent.push(String(init?.body));
      return inner(input, init);
    };
  });
  await page.goto(PLAYGROUND);
  await composer(page).fill("tell me a story");
  await composer(page).press("Enter");
  await expect(page.getByTestId("playground")).toContainText("word5");
  await page.getByRole("button", { name: "停止" }).click();
  await setPlan(page, { words: 3, every: 5 });
  await send(page, "continue", "word2");
  // "word2" is also in the first reply: wait for the second request itself
  await expect
    .poll(() =>
      page.evaluate(
        () => (window as unknown as { __sent: string[] }).__sent[1] ?? "",
      ),
    )
    .toContain("word5");
  await page.reload();
  const list = await history(page);
  await list.locator("[data-row]").first().click();
  await expect(page.getByTestId("playground")).toContainText("word5");
});

test("leaving the Playground keeps the answer running and the chat on screen (FE-01)", async ({
  page,
}) => {
  await installEngine(page, { current: { words: 150, every: 30 } });
  const deleted: string[] = [];
  page.on("request", (r) => {
    if (r.method() === "DELETE") deleted.push(r.url());
  });
  await page.goto(PLAYGROUND);
  await composer(page).fill("hello there");
  await composer(page).press("Enter");
  await expect(page.getByTestId("playground")).toContainText("word5");
  await page.evaluate(() => (location.hash = "#/overview"));
  await expect(page.getByTestId("overview")).toBeVisible();
  await page.evaluate(() => (location.hash = "#/playground"));
  await expect(page.getByTestId("playground")).toContainText("hello there");
  await expect(page.getByRole("button", { name: "停止" })).toBeVisible();
  // 150 words of 30 ms take 4.5 s at best
  await expect(page.getByTestId("playground")).toContainText("word149", {
    timeout: 25_000,
  });
  expect(deleted).toEqual([]);
  await expect(page.getByTestId("playground")).not.toContainText(
    "離開測試頁會停止生成",
  );
});

test("a reload comes back to the open chat, with the part that had arrived (FE-01)", async ({
  page,
}) => {
  await installEngine(page, { current: { words: 400, every: 30 } });
  await page.goto(PLAYGROUND);
  await composer(page).fill("hello again");
  await composer(page).press("Enter");
  // the sixtieth word of a stream that sends about thirty a second: longer than the default wait on a slow core
  await expect(page.getByTestId("playground")).toContainText("word60", {
    timeout: 20_000,
  });
  await page.reload();
  await expect(page.getByTestId("playground")).toContainText("hello again");
  await expect(page.getByTestId("playground")).toContainText("word20");
});

test("New test leaves the old chat's versions behind (FE-06)", async ({
  page,
}) => {
  await installEngine(page, { current: { words: 3, every: 5 } });
  await page.goto(PLAYGROUND);
  const chat = page.getByTestId("playground");
  await send(page, "first prompt", "word2");
  await chat.getByRole("button", { name: "編輯訊息" }).click();
  await chat.getByRole("textbox", { name: "編輯訊息" }).fill("edited prompt");
  await chat.getByRole("button", { name: "儲存並送出" }).click();
  await expect(chat.getByRole("group", { name: "提示版本" })).toBeVisible();
  await page.getByRole("link", { name: /^新對話/ }).click();
  await send(page, "unrelated chat", "word2");
  await expect(chat.getByRole("group", { name: "提示版本" })).toHaveCount(0);
});

/** Everything the library store holds, as one string. */
const dump = (page: Page) =>
  page.evaluate(
    () =>
      new Promise<string>((resolve) => {
        const open = indexedDB.open("yunshu-playground", 1);
        open.onsuccess = () => {
          const all = open.result
            .transaction("library")
            .objectStore("library")
            .getAll();
          all.onsuccess = () => resolve(JSON.stringify(all.result));
        };
      }),
  );
const finished = (page: Page) =>
  expect(page.getByRole("button", { name: "停止" })).toHaveCount(0);
const full = (page: Page, on: boolean) =>
  page.evaluate((v) => {
    const w = window as unknown as { __full: boolean; __patched?: boolean };
    if (!w.__patched) {
      const put = IDBObjectStore.prototype.put;
      IDBObjectStore.prototype.put = function (...a) {
        if (w.__full) throw new DOMException("full", "QuotaExceededError");
        return put.apply(this, a as Parameters<typeof put>);
      };
      w.__patched = true;
    }
    w.__full = v;
  }, on);

for (const after of ["a reload", "the next save"] as const)
  test(`a change the full store refused survives ${after} (H33 A)`, async ({
    page,
  }) => {
    await installEngine(page, { current: { words: 3, every: 5 } });
    await page.goto(PLAYGROUND);
    await send(page, "stored first", "word2");
    await finished(page);
    await full(page, true);
    await send(page, "during full", "word2");
    await finished(page);
    await expect(page.getByTestId("playground")).toContainText("尚未儲存");
    if (after === "the next save") {
      await full(page, false);
      await send(page, "after space", "word2");
      await finished(page);
      await expect(page.getByTestId("playground")).not.toContainText(
        "尚未儲存",
      );
    }
    await page.reload();
    await expect(page.getByTestId("playground")).toContainText("during full");
    await expect.poll(() => dump(page)).toContain("during full");
  });

test("two tabs continuing one conversation both keep their turns (H33 B)", async ({
  context,
}) => {
  const a = await context.newPage(),
    b = await context.newPage();
  for (const page of [a, b])
    await installEngine(page, { current: { words: 3, every: 5 } });
  await a.goto(PLAYGROUND);
  await send(a, "shared start", "word2");
  await finished(a);
  await b.goto(PLAYGROUND);
  await (await history(b)).locator("[data-row]").first().click();
  await send(a, "added by the first tab", "word2");
  await finished(a);
  await send(b, "added by the second tab", "word2");
  await finished(b);
  await expect.poll(() => dump(a)).toContain("added by the second tab");
  await expect.poll(() => dump(a)).toContain("added by the first tab");
});

test("an old console tab's whole-library record does not roll the new one back (H33 B)", async ({
  page,
}) => {
  await installEngine(page, { current: { words: 3, every: 5 } });
  await page.goto(PLAYGROUND);
  await send(page, "turn one", "word2");
  await finished(page);
  await send(page, "turn two", "word2");
  await finished(page);
  // what the old bundle writes: the whole library, shorter, under the address
  await page.evaluate(
    () =>
      new Promise<void>((resolve) => {
        const open = indexedDB.open("yunshu-playground", 1);
        open.onsuccess = () => {
          const tx = open.result.transaction("library", "readwrite");
          const store = tx.objectStore("library");
          const all = store.getAll();
          all.onsuccess = () => {
            const chat = all.result.find((r) => r?.messages);
            store.put(
              {
                presets: [],
                history: [{ ...chat, messages: chat.messages.slice(0, 2) }],
              },
              location.origin,
            );
          };
          tx.oncomplete = () => resolve();
        };
      }),
  );
  await page.reload();
  await expect(page.getByTestId("playground")).toContainText("turn two");
});

test("a store module that cannot load is not reported as saved (H41-5)", async ({
  page,
}) => {
  await installEngine(page, { current: { words: 3, every: 5 } });
  await page.route("**/library-sync*", (route) => route.abort());
  await page.goto(PLAYGROUND);
  await expect(page.getByTestId("playground")).toContainText("尚未儲存");
});

/** "New chat" and another conversation used to do nothing while a reply was being written, and the next message then went
 *  into the chat that was meant to be left. */
test("a new chat or another one can be opened while a reply is written; what was written stays with its own chat", async ({
  page,
}) => {
  await page.setViewportSize({ width: 1288, height: 668 });
  await installEngine(page, { current: { words: 60, every: 40 } });
  await page.goto(PLAYGROUND);
  const box = page.locator('[data-yunui="chat-composer"] textarea').first();
  const rows = historyList(page).locator("[data-id]");
  const asked = page.locator('[data-yunui="chat-message"][data-role="user"]');
  await box.fill("first question");
  await box.press("Enter");
  await expect(page.getByTestId("playground")).toContainText("word5");
  await page.getByRole("link", { name: /^新對話/ }).click();
  await expect(asked).toHaveCount(0);
  await box.fill("second question");
  await box.press("Enter");
  await expect(page.getByTestId("playground")).toContainText("word5");
  await expect(asked).toHaveText(["second question"]);
  await rows.filter({ hasText: "first question" }).click();
  await expect(asked).toHaveText(["first question"]);
  await expect(page.getByTestId("playground")).toContainText("word5");
  await expect(rows).toHaveCount(2);
});
