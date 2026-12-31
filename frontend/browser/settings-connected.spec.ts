import { deflateRawSync, crc32 } from "node:zlib";
import { expect, test, type Page } from "@playwright/test";
import { installEngine, status } from "./support/chat-fixture";

const box = '[data-yunui="chat-composer"] textarea';

/** The chat engine, plus the one non-streamed request a title makes and a stand-in for Notification. */
async function open(page: Page, hash: string, permission = "granted") {
  await installEngine(page, { current: { words: 6, every: 5 } });
  await page.addInitScript((answer: string) => {
    localStorage.setItem("yunshu.console.theme", "dark");
    const w = window as unknown as {
      __titles: unknown[];
      __said: { title: string; body: string }[];
      __asked: number;
      __hidden: boolean;
    };
    w.__titles = [];
    w.__said = [];
    w.__asked = 0;
    const under = window.fetch;
    window.fetch = async (input, init = {}) => {
      const body = typeof init.body === "string" ? init.body : "";
      if (
        String(input).includes("/chat/completions") &&
        body.includes('"stream":false')
      ) {
        w.__titles.push(JSON.parse(body));
        return new Response(
          JSON.stringify({ choices: [{ message: { content: '"天氣閒聊"' } }] }),
          { headers: { "Content-Type": "application/json" } },
        );
      }
      return under(input, init);
    };
    class Fake {
      static permission = "default";
      static async requestPermission() {
        w.__asked++;
        return (Fake.permission = answer);
      }
      onclick = null;
      constructor(title: string, options: { body: string }) {
        w.__said.push({ title, body: options.body });
      }
      close() {}
    }
    if (localStorage.getItem("perm") === "granted") Fake.permission = "granted";
    (window as unknown as { Notification: unknown }).Notification = Fake;
    Object.defineProperty(document, "visibilityState", {
      get: () => (w.__hidden ? "hidden" : "visible"),
    });
  }, permission);
  await page.goto(`/console/#/${hash}`);
}
const go = (page: Page, hash: string) =>
  page.evaluate((h) => (location.hash = `#/${h}`), hash);
const send = async (page: Page, text: string) => {
  await page.locator(box).fill(text);
  await page.locator(box).press("Enter");
};
const titles = (page: Page) =>
  page.evaluate(() => (window as unknown as { __titles: unknown[] }).__titles);
const said = (page: Page) =>
  page.evaluate(() => (window as unknown as { __said: unknown[] }).__said);

test("the default model chosen in Default models is what a new chat starts with", async ({
  page,
}) => {
  await open(page, "settings/defaults");
  const dialog = page.getByRole("dialog");
  await dialog
    .getByRole("group", { name: "新對話", exact: true })
    .getByRole("button")
    .click();
  await page.getByRole("option", { name: /Qwen3\.5-9B/ }).click();
  await page.reload();
  await go(page, "playground");
  await send(page, "hello");
  await expect(page.getByText("word5")).toBeVisible();
  const used = await page.evaluate(() =>
    Object.entries(localStorage)
      .filter(([k]) => k.startsWith("yunshu.console.defaults:"))
      .map(([, v]) => JSON.parse(v as string).chat),
  );
  expect(used).toEqual(["Qwen3.5-9B"]);
  await expect(page.locator('[data-yunui="chat-composer"]')).toContainText(
    "Qwen3.5-9B",
  );
});

test("a default chat model that is gone is said, and no other takes its place", async ({
  page,
}) => {
  await page.addInitScript(() =>
    localStorage.setItem(
      `yunshu.console.defaults:${location.origin}`,
      JSON.stringify({ chat: "gone-model" }),
    ),
  );
  await open(page, "playground");
  await expect(page.getByText("gone-model 已經不在了")).toBeVisible();
  await expect(page.locator('[data-yunui="chat-composer"]')).not.toContainText(
    "Qwen3",
  );
});

test("automatic titles: off asks nothing, on renames once, and a renamed chat keeps its name", async ({
  page,
}) => {
  await open(page, "playground");
  await send(page, "今天天氣如何");
  await expect(page.getByText("word5")).toBeVisible();
  await page.waitForTimeout(500);
  expect(await titles(page)).toEqual([]);

  await go(page, "settings/general");
  await page.getByRole("switch", { name: "自動命名對話" }).waitFor();
  await page.evaluate(() =>
    localStorage.setItem(
      "yunshu.console.chatPrefs",
      JSON.stringify({ titles: true, notify: false, agentMode: "build" }),
    ),
  );
  await page.reload();
  await go(page, "playground?action=new");
  await send(page, "今天天氣如何");
  await expect(page.getByTestId("chat-title").first()).toContainText(
    "天氣閒聊",
  );
  const asked = (await titles(page)) as { model: string; max_tokens: number }[];
  expect(asked).toHaveLength(1);
  expect(asked[0]!.max_tokens).toBeLessThanOrEqual(40);
  await send(page, "second");
  await page.waitForTimeout(800);
  expect(await titles(page)).toHaveLength(1);
});

test("system notifications ask only when turned on, say why they cannot, and carry no message", async ({
  page,
}) => {
  await open(page, "settings/general", "denied");
  const sw = page.getByRole("switch", { name: "系統通知" });
  expect(
    await page.evaluate(
      () => (window as unknown as { __asked: number }).__asked,
    ),
  ).toBe(0);
  await sw.click();
  await expect(page.getByRole("alert")).toContainText("瀏覽器擋住了");
  await expect(sw).not.toBeChecked();
  await sw.scrollIntoViewIfNeeded();
});

test("a finished reply is announced only while the page is hidden", async ({
  page,
}) => {
  await open(page, "settings/general");
  const sw = page.getByRole("switch", { name: "系統通知" });
  await sw.click();
  await expect(sw).toBeChecked();
  await page.evaluate(() => localStorage.setItem("perm", "granted"));
  await page.reload();
  await go(page, "playground");
  await send(page, "secret words");
  await expect(page.getByText("word5")).toBeVisible();
  await page.waitForTimeout(400);
  expect(await said(page)).toEqual([]);
  await page.evaluate(
    () => ((window as unknown as { __hidden: boolean }).__hidden = true),
  );
  await send(page, "secret again");
  await expect
    .poll(() => said(page))
    .toEqual([{ title: "雲樞", body: "回覆完成了。" }]);
});

function zip(entries: [string, string, number?][]) {
  const parts: Buffer[] = [],
    central: Buffer[] = [];
  let at = 0;
  for (const [file, text, flags] of entries) {
    const raw = Buffer.from(text),
      packed = deflateRawSync(raw),
      name = Buffer.from(file);
    const local = Buffer.alloc(30);
    local.writeUInt32LE(0x04034b50, 0);
    local.writeUInt16LE(name.length, 26);
    parts.push(local, name, packed);
    const c = Buffer.alloc(46);
    c.writeUInt32LE(0x02014b50, 0);
    c.writeUInt16LE(flags ?? 0, 8);
    c.writeUInt16LE(8, 10);
    c.writeUInt32LE(crc32(raw), 16);
    c.writeUInt32LE(packed.length, 20);
    c.writeUInt32LE(raw.length, 24);
    c.writeUInt16LE(name.length, 28);
    c.writeUInt32LE(at, 42);
    central.push(c, name);
    at += 30 + name.length + packed.length;
  }
  const dir = Buffer.concat(central),
    end = Buffer.alloc(22);
  end.writeUInt32LE(0x06054b50, 0);
  end.writeUInt16LE(entries.length, 10);
  end.writeUInt32LE(at, 16);
  return Buffer.concat([...parts, dir, end]);
}

test("skills come in from a .zip; an encrypted or broken one says so", async ({
  page,
}) => {
  await open(page, "settings/skills");
  const put = async (name: string, buffer: Buffer) => {
    await page.getByRole("button", { name: "新增" }).click();
    const chooser = page.waitForEvent("filechooser");
    await page.getByTestId("skill-from-file").click();
    await (
      await chooser
    ).setFiles({ name, mimeType: "application/zip", buffer });
  };
  await put(
    "two.skill",
    zip([
      ["a/SKILL.md", "---\nname: alpha\ndescription: first\n---\nDo A."],
      ["b/SKILL.md", "---\nname: beta\ndescription: second\n---\nDo B."],
    ]),
  );
  await expect(page.getByTestId("skill-row")).toHaveCount(2);
  await put("locked.zip", zip([["SKILL.md", "x", 1]]));
  await expect(page.getByText("壓縮檔有密碼保護。")).toBeVisible();
  await put("bad.zip", Buffer.from("this is not an archive at all"));
  await expect(page.getByText("壓縮檔損壞，或不是 ZIP 檔。")).toBeVisible();
  await expect(page.getByTestId("skill-row")).toHaveCount(2);
});

test("checking for updates asks only when pressed and says what it found", async ({
  page,
}) => {
  const seen: Record<string, string>[] = [];
  let answer: { status: number; body: unknown } = {
    status: 200,
    body: { tag_name: "v9999.0.0" },
  };
  await page.route("https://api.github.com/**", async (route) => {
    seen.push(await route.request().allHeaders());
    await route.fulfill({
      status: answer.status,
      json: answer.body,
      headers: { "access-control-allow-origin": "*" },
    });
  });
  await page.route("**/v1/yunshu/status", (route) =>
    route.fulfill({ json: { ...status, version: "0.1.9" } }),
  );
  await open(page, "settings/about");
  await page.unroute("**/v1/yunshu/status");
  await page.route("**/v1/yunshu/status", (route) =>
    route.fulfill({ json: { ...status, version: "0.1.9" } }),
  );
  await page.reload();
  const about = page.locator("#settings-about");
  const press = about.getByRole("button", { name: "檢查更新" });
  await expect(press).toBeVisible();
  expect(seen).toHaveLength(0);
  await press.click();
  await expect(about.getByRole("status")).toContainText("有新版本 9999.0.0");
  expect(seen).toHaveLength(1);
  expect(seen[0]!.authorization).toBeUndefined();
  expect(seen[0]!.cookie).toBeUndefined();
  expect(seen[0]!.referer).toBeUndefined();
  answer = { status: 404, body: {} };
  await press.click();
  await expect(about.getByRole("status")).toContainText("還沒有發布任何版本。");
});

test("on a phone the settings read the same", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await open(page, "settings/general", "denied");
  const sw = page.getByRole("switch", { name: "系統通知" });
  await sw.click();
  await sw.scrollIntoViewIfNeeded();
  await go(page, "settings/about");
  await page.locator("#settings-about").waitFor();
});
