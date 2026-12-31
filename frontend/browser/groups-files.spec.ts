import { expect, test, type Page } from "@playwright/test";
import { installEngine, status } from "./support/chat-fixture";

// Files in a room, a member that draws and an icon by AI, with the engine played by mocks.

const box = '[data-yunui="chat-composer"] textarea';
const member = (id: string, name: string, model: string, kind?: string) => ({
  id,
  name,
  role: "",
  model,
  color: id === "a" ? "blue" : id === "b" ? "green" : "pink",
  notes: "",
  ...(kind ? { kind } : {}),
});
// a room as stored before files existed
const GROUP = {
  id: "g1",
  name: "網站小組",
  about: "改版網站",
  folder: "",
  answers: "all",
  lead: "a",
  members: [
    member("a", "Seer", "Seer-VL"),
    member("b", "Reader", "Qwen3.5-9B"),
    member("c", "Artist", "Flux", "image"),
  ],
  messages: [{ id: "old", at: 1, text: "舊訊息", to: [] }],
  createdAt: 1,
};
const card = (id: string, kind: string) => ({
  ...status.models[0]!,
  id,
  kind,
});

const PNG =
  "iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAIAAAAlC+aJAAAA2ElEQVR4nO3awRGDQAxDUcqhiNSUcypOHSmAALbXtsxIM7rvf1fMtr8+j94GLxAAXSAAukAAdIEA6IKhgO97P2464G/02WYBXOm5jFVAOD2LEQekpK8zgoD0+rAhAiiqjxncgNL6gMEHaKj3GhyAtnqXgQbQXG83cAAg9UYDAQBYbzEIIEAtAF5/axBAAAEEGA2YYLjOE0CAcgDWcNvGAUAZLGE0gH6DsYoJ0GmwJ5F9nW4weGMoLzRFhlgG8ZUyhbH+tC71HkzFQ/pbBT0B0BMAPQHQezzgBzidkyAiXVqhAAAAAElFTkSuQmCC";

async function open(
  page: Page,
  { images = true, fail = 0, delay = 0, words = 3, every = 10 } = {},
) {
  await installEngine(page, { current: { words, every } });
  await page.addInitScript((group) => {
    const w = window as unknown as { __sent: unknown[] };
    w.__sent = [];
    const under = window.fetch;
    window.fetch = (input, init) => {
      if (
        String(input instanceof Request ? input.url : input).includes(
          "/chat/completions",
        )
      )
        w.__sent.push(JSON.parse(String(init?.body)));
      return under(input, init);
    };
    if (!localStorage.getItem("yunshu.console.groups"))
      localStorage.setItem("yunshu.console.groups", JSON.stringify([group]));
  }, GROUP);
  const models = [
    card("Seer-VL", "vlm"),
    card("Qwen3.5-9B", "llm"),
    ...(images ? [card("Flux", "image_gen")] : []),
  ];
  await page.route("**/v1/yunshu/status", (r) =>
    r.fulfill({ json: { ...status, models } }),
  );
  const drawn: Record<string, unknown>[] = [];
  let failures = fail;
  await page.route("**/v1/images/generations/stream", async (r) => {
    drawn.push(r.request().postDataJSON() as Record<string, unknown>);
    await new Promise((done) => setTimeout(done, delay));
    if (failures-- > 0)
      return r.fulfill({ status: 500, json: { error: { message: "boom" } } });
    await r
      .fulfill({
        contentType: "text/event-stream",
        body: `data: ${JSON.stringify({ step: 4, image: PNG, is_final: true })}\n\ndata: [DONE]\n\n`,
      })
      .catch(() => {}); // stopped before it was answered
  });
  await page.goto("/console/#/groups");
  await expect(page.getByTestId("group-room")).toContainText("舊訊息");
  return drawn;
}
const sent = (page: Page) =>
  page.evaluate(
    () =>
      (
        window as unknown as {
          __sent: { model: string; messages: { content: unknown }[] }[];
        }
      ).__sent,
  );
const attach = (
  page: Page,
  files: { name: string; mimeType: string; buffer: Buffer }[],
) =>
  page
    .locator('[data-testid="group-room"] input[type="file"]')
    .setInputFiles(files);
const picture = {
  name: "shot.png",
  mimeType: "image/png",
  buffer: Buffer.from(PNG, "base64"),
};
const notes = {
  name: "notes.txt",
  mimeType: "text/plain",
  buffer: Buffer.from("hello"),
};

test("files are chosen, removed, sent to who can take them and kept out of localStorage", async ({
  page,
}) => {
  await open(page);
  const room = page.getByTestId("group-room");
  await attach(page, [
    picture,
    notes,
    { name: "a.zip", mimeType: "application/zip", buffer: Buffer.from("x") },
  ]);
  await expect(room.getByTestId("group-file-pending")).toHaveCount(2);
  await expect(page.getByText("文件限 PDF 或文字檔")).toBeVisible();
  await room.getByRole("button", { name: "移除 notes.txt" }).click();
  await expect(room.getByTestId("group-file-pending")).toHaveCount(1);
  await attach(page, [notes]);
  // no words: the files alone can be sent
  await room.getByRole("button", { name: "送出" }).click();
  await expect(room.getByTestId("group-file")).toHaveCount(2);
  await expect(room.getByText("word0 word1 word2")).toHaveCount(2);
  const [seer, reader] = await sent(page);
  const types = (b: typeof seer) =>
    (b!.messages.at(-1)!.content as { type: string }[]).map((p) => p.type);
  expect(types(seer)).toEqual(["text", "image_url", "file"]);
  expect(types(reader)).toEqual(["text", "file"]);
  expect(JSON.stringify(reader!.messages)).toContain("你看不到圖片");
  await expect(room.getByTestId("group-file-note")).toHaveText([
    "Reader 的模型看不了圖片，所以沒有傳給它。",
  ]);
  expect(
    await page.evaluate(() => localStorage.getItem("yunshu.console.groups")),
  ).not.toContain("base64");
  await page.reload();
  await expect(room.getByRole("img", { name: "shot.png" })).toBeVisible();
  await room.getByRole("button", { name: "打開圖片 shot.png" }).click();
  await expect(page.getByRole("dialog")).toBeVisible();
});

test("a named drawing member draws; an unnamed message does not reach it", async ({
  page,
}) => {
  const drawn = await open(page);
  const room = page.getByTestId("group-room");
  await page.locator(box).fill("大家好");
  await page.locator(box).press("Enter");
  await expect(room.getByText("word0 word1 word2")).toHaveCount(2);
  expect(drawn).toHaveLength(0);
  await page.locator(box).fill("@Artist 一隻紅色的狐狸");
  await page.locator(box).press("Enter");
  await expect(
    room.getByTestId("generated-image").locator("img").first(),
  ).toBeVisible();
  expect(drawn).toHaveLength(1);
  expect(drawn[0]).toMatchObject({
    model: "Flux",
    prompt: "一隻紅色的狐狸",
    n: 1,
  });
  await page.reload();
  await expect(
    room.getByTestId("generated-image").locator("img").first(),
  ).toBeVisible();
});

test("drawing can be stopped, and a failure can be tried again", async ({
  page,
}) => {
  const drawn = await open(page, { delay: 2500, fail: 0 });
  const room = page.getByTestId("group-room");
  await page.locator(box).fill("@Artist 狐狸");
  await page.locator(box).press("Enter");
  await expect(room).toContainText("畫圖中");
  await page.waitForTimeout(900);
  await page.getByRole("button", { name: "停止" }).click();
  await expect(room).not.toContainText("畫圖中");
  await page.waitForTimeout(2800);
  await expect(room.getByTestId("generated-image")).toHaveCount(0);
  expect(drawn).toHaveLength(1);
});

test("a drawing that fails says so and retries", async ({ page }) => {
  const drawn = await open(page, { fail: 1 });
  const room = page.getByTestId("group-room");
  await page.locator(box).fill("@Artist 狐狸");
  await page.locator(box).press("Enter");
  const retry = page.getByRole("button", { name: "重試" });
  await expect(retry).toBeVisible();
  await retry.click();
  await expect(
    room.getByTestId("generated-image").locator("img").first(),
  ).toBeVisible();
  expect(drawn).toHaveLength(2);
});

test("the icon is drawn by an image model", async ({ page }) => {
  const drawn = await open(page);
  await page.getByTestId("group-icon").click();
  await page.getByTestId("group-icon-ai").click();
  await expect(page.getByTestId("group-picture-face").first()).toBeVisible();
  expect(drawn[0]).toMatchObject({ model: "Flux", size: "512x512" });
  expect(String(drawn[0]!.prompt)).toContain("網站小組");
});

test("without an image model the item says why, and a drawer cannot draw", async ({
  page,
}) => {
  await open(page, { images: false });
  await page.getByTestId("group-icon").click();
  const item = page.getByTestId("group-icon-ai");
  await expect(item).toContainText("需要圖片模型");
  await expect(item).toHaveAttribute("aria-disabled", "true");
  await page.keyboard.press("Escape");
  await page.locator(box).fill("@Artist 狐狸");
  await page.locator(box).press("Enter");
  await expect(page.getByTestId("group-room")).toContainText("還沒有圖片模型");
});

test("on a phone", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await installEngine(page);
  await page.addInitScript((group) => {
    localStorage.setItem("yunshu.console.groups", JSON.stringify([group]));
  }, GROUP);
  await page.route("**/v1/yunshu/status", (r) =>
    r.fulfill({
      json: {
        ...status,
        models: [card("Seer-VL", "vlm"), card("Flux", "image_gen")],
      },
    }),
  );
  await page.route("**/v1/images/generations/stream", (r) =>
    r.fulfill({
      contentType: "text/event-stream",
      body: `data: ${JSON.stringify({ step: 4, image: PNG, is_final: true })}\n\ndata: [DONE]\n\n`,
    }),
  );
  await page.goto("/console/#/groups");
  await page.getByTestId("groups").getByText("網站小組").first().click();
  const room = page.getByTestId("group-room");
  await attach(page, [picture, notes]);
  await expect(room.getByTestId("group-file-pending")).toHaveCount(2);
  await page.locator(box).fill("@Artist 一隻狐狸");
  await page.locator(box).press("Enter");
  await expect(
    room.getByTestId("generated-image").locator("img").first(),
  ).toBeVisible();
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth - innerWidth,
    ),
  ).toBeLessThanOrEqual(0);
});

test("stopping a room tells the engine, which goes on writing for a dropped connection", async ({
  page,
}) => {
  await open(page, { words: 400, every: 50 });
  const room = page.getByTestId("group-room");
  await room.locator("textarea").fill("hello");
  await room.getByRole("button", { name: "送出" }).click();
  await expect(room.getByText(/word0 word1/).first()).toBeVisible();
  const told = page.waitForRequest(
    (r) => r.method() === "DELETE" && /\/v1\/requests\/./.test(r.url()),
  );
  await page.getByRole("button", { name: "停止" }).click();
  await told;
});
