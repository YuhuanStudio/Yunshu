import { expect, test, type Page } from "@playwright/test";
import { installEngine } from "./support/chat-fixture";

const member = (model: string) => ({
  id: "a",
  name: "Lead",
  role: "",
  model,
  color: "blue",
  notes: "",
});
const room = (model: string) => [
  {
    id: "g1",
    name: "小組",
    about: "",
    folder: "",
    answers: "all",
    approval: "risky",
    keep: "needed",
    lead: "a",
    members: [member(model)],
    messages: [],
    createdAt: 1,
  },
];

async function open(page: Page, hash: string, groups?: unknown) {
  await installEngine(page, { current: { words: 400, every: 50 } });
  // the model cards: a default is written down only once they are read
  await page.route("**/v1/models", (route) =>
    route.fulfill({ json: { data: [{ id: "Qwen3.8-27B" }] } }),
  );
  await page.addInitScript((groups) => {
    if (groups && !localStorage.getItem("yunshu.console.groups"))
      localStorage.setItem("yunshu.console.groups", JSON.stringify(groups));
    localStorage.setItem(
      "yunshu.console.projects",
      JSON.stringify([
        {
          id: "p1",
          name: "空專案",
          description: "",
          path: "",
          instructions: "",
          pinned: false,
          created: 1,
          used: 1,
        },
      ]),
    );
  }, groups);
  await page.goto(`/console/#/${hash}`);
}

test("the workbench's four tabs stand whole in the pane", async ({ page }) => {
  await open(page, "playground");
  await page.getByTestId("workbench-toggle").click();
  const nav = page.getByTestId("workbench").locator("nav");
  for (const name of ["變更", "檔案", "瀏覽器", "輸出"])
    await expect(nav.getByRole("button", { name, exact: true })).toBeInViewport(
      { ratio: 1 },
    );
  await expect
    .poll(() => nav.evaluate((n) => n.scrollWidth - n.clientWidth))
    .toBeLessThanOrEqual(0);
});

test("the plan filters fit the panel", async ({ page }) => {
  await open(page, "playground");
  await page.getByTestId("inspector-toggle").click();
  const list = page.getByTestId("inspector").getByRole("tablist").nth(1);
  await expect(list.getByRole("tab")).toHaveCount(4);
  await expect
    .poll(() => list.evaluate((n) => n.scrollWidth - n.clientWidth))
    .toBeLessThanOrEqual(0);
});

test("a project without chats says so in the middle of its card", async ({
  page,
}) => {
  await open(page, "projects?action=open&id=p1");
  const words = page.locator("main").getByText("還沒有對話", { exact: true });
  await expect(words).toBeVisible();
  const [text, card] = await words.evaluate((n) => {
    const range = document.createRange();
    range.selectNodeContents(n);
    let card: Element = n;
    while (!parseFloat(getComputedStyle(card).borderTopWidth))
      card = card.parentElement!;
    return [range.getBoundingClientRect(), card.getBoundingClientRect()].map(
      (r) => r.x + r.width / 2,
    );
  });
  expect(Math.abs(text! - card!)).toBeLessThan(2);
});

async function agent(page: Page, calls: string[]) {
  await page.route("**/v1/yunshu/agent/**", (route) => {
    const path = new URL(route.request().url()).pathname;
    const session = {
      id: "s1",
      harness: "codex",
      project: "/p/demo",
      model: "m",
      state: "running",
      events: 1,
      pending: [],
      auto_approve_edits: false,
      error: null,
      mode: "build",
    };
    calls.push(path);
    if (path.endsWith("/harnesses"))
      return route.fulfill({
        json: {
          data: [
            {
              harness: "codex",
              label: "Codex",
              installed: true,
              version: "1",
              command: "x",
              via: "path",
              install: null,
              note: null,
              searched_path: "",
              modes: ["build"],
              honours: ["engine_tools"],
            },
          ],
        },
      });
    if (path.endsWith("/projects"))
      return route.fulfill({
        json: {
          roots: ["/p"],
          configured: ["/p"],
          projects: [{ path: "/p/demo", name: "demo", root: "/p" }],
        },
      });
    if (path.endsWith("/events"))
      return route.fulfill({
        contentType: "text/event-stream",
        body: `data: ${JSON.stringify({ seq: 1, ts: 0, type: "user", text: "go" })}\n\ndata: ${JSON.stringify({ seq: 2, ts: 0, type: "status", state: "running" })}\n\n`,
      });
    if (path.endsWith("/sessions") && route.request().method() === "POST")
      return route.fulfill({ json: session });
    return route.fulfill({ json: { data: [] } });
  });
}

test("the agent's + menu is worded, and Esc stops a run unless a dialog is open", async ({
  page,
}) => {
  const calls: string[] = [];
  await open(page, "playground");
  await agent(page, calls);
  await page.goto("/console/#/agent");
  // the row of the composer has its place once the agents are known
  await expect(page.getByTestId("agent-toolbar")).toContainText("Codex");
  // the row is drawn once more when the models of the agent arrive, which shuts a menu opened before: press again
  const item = page.getByRole("menuitem", { name: "加入檔案" });
  await expect(async () => {
    if (!(await item.isVisible()))
      await page.getByRole("button", { name: "加入檔案與工具" }).click();
    await expect(item).toBeVisible({ timeout: 1000 });
  }).toPass();
  await expect(page.getByText("Add files")).toHaveCount(0);
  await expect(page.getByText("持續工作")).toHaveCount(0);
  await page.keyboard.press("Escape");
  await page.getByRole("textbox").fill("go");
  await page.keyboard.press("Enter");
  await expect(page.getByRole("button", { name: "取消" })).toBeVisible();
  const cancelled = () => calls.filter((p) => p.endsWith("/cancel")).length;
  await page.keyboard.press("ControlOrMeta+k");
  await expect(page.getByRole("dialog")).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(page.getByRole("dialog")).toHaveCount(0);
  expect(cancelled()).toBe(0);
  await page.getByRole("textbox").click();
  await page.keyboard.press("Escape");
  await expect.poll(cancelled).toBe(1);
});

test("Esc stops a group's answer", async ({ page }) => {
  await open(page, "groups?action=open&id=g1", room(""));
  await page.getByRole("textbox").fill("哈囉");
  await page.keyboard.press("Enter");
  await expect(page.getByRole("button", { name: "停止" })).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(page.getByTestId("groups")).toContainText("已停止");
});

test("controls that only said 'not yet' are gone", async ({ page }) => {
  await open(page, "settings/general");
  await expect(page.getByText("在沙箱裡執行指令")).toBeVisible();
  for (const gone of ["修改前建立檢查點", "檢查點占用空間"])
    await expect(page.getByText(gone)).toHaveCount(0);
  await page.goto("/console/#/settings/skills");
  await expect(page.getByText("還沒有 Skill")).toBeVisible();
  for (const gone of ["自動使用", "其他 App 的 Skill"])
    await expect(page.getByText(gone)).toHaveCount(0);
});

test("a member always names a model, and says when it is gone", async ({
  page,
}) => {
  await open(page, "groups?action=open&id=g1", room(""));
  const stored = () =>
    page.evaluate(
      () =>
        JSON.parse(localStorage.getItem("yunshu.console.groups")!)[0].members[0]
          .model as string,
    );
  await expect.poll(stored).not.toBe("");
  await expect(page.getByText("已載入的模型")).toHaveCount(0);
  await page.evaluate((groups) => {
    localStorage.setItem("yunshu.console.groups", JSON.stringify(groups));
  }, room("no-such-model"));
  await page.reload();
  await expect(page.getByTestId("groups")).toContainText("no-such-model");
  await expect(page.getByTestId("groups")).toContainText("不在");
});
