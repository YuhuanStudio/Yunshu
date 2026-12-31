import { expect, test } from "@playwright/test";
import { installEngine } from "./support/chat-fixture";

// A group's room and a project: the main flows, with the engine played by the chat fixture.

const box = '[data-yunui="chat-composer"] textarea';
const member = (id: string, name: string, role: string, color: string) => ({
  id,
  name,
  role,
  model: "",
  color,
  notes: "",
});
const GROUP = {
  id: "g1",
  name: "網站小組",
  about: "改版網站",
  folder: "~/site",
  answers: "all",
  approval: "risky",
  keep: "needed",
  lead: "a",
  members: [
    member("a", "Lead", "負責人", "blue"),
    member("b", "Coder", "工程師", "green"),
  ],
  messages: [],
  createdAt: 1,
};

async function open(
  page: import("@playwright/test").Page,
  hash = "#/groups",
  plan = { words: 4, every: 10, reasoning: "想一下" },
) {
  await installEngine(page, { current: plan });
  await page.addInitScript((group) => {
    if (localStorage.getItem("yunshu.console.groups")) return;
    localStorage.setItem("yunshu.console.groups", JSON.stringify([group]));
    localStorage.setItem(
      "yunshu.console.projects",
      JSON.stringify([
        {
          id: "p1",
          name: "官網",
          description: "",
          path: "~/site",
          instructions: "",
          pinned: false,
          created: 1,
          used: 1,
        },
      ]),
    );
  }, GROUP);
  await page.goto(`/console/${hash}`);
}

test("every member answers once, with copy and figures; export and clear", async ({
  page,
}) => {
  await open(page);
  const room = page.getByTestId("group-room");
  await page.locator(box).fill("大家好");
  await page.locator(box).press("Enter");
  await expect(room.getByText("word0 word1 word2 word3")).toHaveCount(2);
  await expect(room.getByRole("button", { name: "複製" })).toHaveCount(2);
  await expect(room).not.toContainText("⟦");
  const download = page.waitForEvent("download");
  await page.getByTestId("group-export").click();
  expect((await download).suggestedFilename()).toBe("網站小組.md");
  await page.getByTestId("group-composer-more").click();
  await page.getByRole("menuitem", { name: "清除訊息" }).click();
  await page.getByRole("button", { name: "清除訊息" }).click();
  await expect(room.getByText("word0 word1")).toHaveCount(0);
});

test("leaving the page does not cut a reply off; stop keeps what was said", async ({
  page,
}) => {
  await open(page, "#/groups", { words: 40, every: 50, reasoning: "" });
  const room = page.getByTestId("group-room");
  await page.locator(box).fill("@Coder 開始");
  await page.locator(box).press("Enter");
  await expect(room).toContainText("word2");
  await page.evaluate(() => (location.hash = "#/projects"));
  await page.getByTestId("projects").waitFor();
  await page.evaluate(() => (location.hash = "#/groups"));
  await expect(room).toContainText("word9");
  await page.getByRole("button", { name: "停止" }).click();
  await expect(room).toContainText("已停止");
  await page.reload();
  await expect(room).toContainText("word9");
});

test("a project lists the groups in its folder and opens the room", async ({
  page,
}) => {
  await open(page, "#/projects?id=p1");
  await page.getByTestId("project-groups").getByText("網站小組").click();
  await expect(page.getByTestId("group-room")).toBeVisible();
});
