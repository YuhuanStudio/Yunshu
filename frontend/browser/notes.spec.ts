import { expect, test } from "@playwright/test";

// Notes: the tree of folders and notes, its menu and rename, properties and search.

const BOOK = {
  folders: [{ id: "f1", name: "研究" }],
  notes: [
    {
      id: "n1",
      folder: "f1",
      title: "快取",
      body: "# 重點\n\n前綴快取見 [[排程]]",
      tags: ["engine"],
      updated: 1,
    },
    {
      id: "n2",
      folder: null,
      title: "排程",
      body: "一個一個做",
      tags: [],
      updated: 1,
    },
  ],
};

test.beforeEach(async ({ page }) => {
  await page.addInitScript((book) => {
    if (!localStorage.getItem("yunshu.notes"))
      localStorage.setItem("yunshu.notes", JSON.stringify(book));
  }, BOOK);
  await page.goto("/console/#/notes");
});

const stored = (page: import("@playwright/test").Page) =>
  page.evaluate(() => JSON.parse(localStorage.getItem("yunshu.notes")!));

test("open from the tree, rename with F2, and the link follows", async ({
  page,
}) => {
  const tree = page.getByRole("tree", { name: "筆記清單" });
  await tree.getByRole("treeitem", { name: /研究/ }).click();
  await tree.getByRole("treeitem", { name: /快取/ }).click();
  await expect(page.getByRole("textbox", { name: "內容" })).toHaveValue(/排程/);
  await tree.getByRole("treeitem", { name: /排程/ }).focus();
  await page.keyboard.press("F2");
  const name = page.getByRole("textbox", { name: "「排程」的新名稱" });
  await expect(name).toBeFocused();
  await name.fill("排隊");
  await name.press("Enter");
  await expect
    .poll(async () => (await stored(page)).notes[0].body)
    .toContain("[[排隊]]");
});

test("a note moves by its menu, a folder's menu adds, delete key asks", async ({
  page,
}) => {
  const tree = page.getByRole("tree", { name: "筆記清單" });
  await tree.getByRole("treeitem", { name: /排程/ }).click({ button: "right" });
  await page.getByRole("menuitem", { name: "移到…" }).click();
  await page
    .getByTestId("note-move")
    .getByRole("button", { name: "研究" })
    .click();
  await expect
    .poll(async () => (await stored(page)).notes[1].folder)
    .toBe("f1");
  await tree.getByRole("treeitem", { name: /研究/ }).click({ button: "right" });
  await expect(page.getByRole("menuitem", { name: "新增筆記" })).toBeVisible();
  await page.keyboard.press("Escape");
  // the same menu from the row's own button
  const folder = tree.getByRole("treeitem", { name: /研究/ });
  await folder.getByRole("button", { name: "更多" }).click();
  await expect(page.getByRole("menuitem", { name: "重新命名" })).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(folder).toHaveAttribute("aria-expanded", "false");
  await tree.getByRole("treeitem", { name: /研究/ }).focus();
  await page.keyboard.press("Delete");
  await expect(page.getByRole("dialog")).toContainText("研究");
});

test("search, a tag added by the picker, and a property", async ({ page }) => {
  await page.getByRole("searchbox").fill("前綴");
  await page.locator("[data-note-hit]").click();
  await page.getByRole("button", { name: "加標籤" }).click();
  await page.getByRole("combobox", { name: "加標籤" }).fill("新標籤");
  await page.keyboard.press("Enter");
  await expect
    .poll(async () => (await stored(page)).notes[0].tags)
    .toContain("新標籤");
  await page.keyboard.press("Escape");
  await page.getByTestId("note-props").click();
  await page.getByRole("button", { name: "新增屬性" }).click();
  await page.getByRole("combobox", { name: "新增屬性" }).fill("作者");
  await page.keyboard.press("Enter");
  await expect
    .poll(async () => (await stored(page)).notes[0].properties?.[0]?.name)
    .toBe("作者");
});

test("the title is written on the page: no frame round it, also with the caret in it", async ({
  page,
}) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.getByRole("treeitem", { name: "排程" }).click();
  const title = page.getByRole("textbox", { name: "筆記標題", exact: true });
  await expect(title).toHaveValue("排程");
  await title.click();
  await title.hover();
  if (process.env.OUT)
    await page.screenshot({ path: `${process.env.OUT}/note.png` });
  const look = await title.evaluate((el) => {
    const s = getComputedStyle(el);
    return [s.borderTopColor, s.outlineStyle, s.boxShadow];
  });
  expect(look[0]).toBe("rgba(0, 0, 0, 0)");
  expect(look[1]).toBe("none");
  // a ring of no width is no ring
  expect(look[2]).not.toMatch(/ [1-9]\d*(\.\d+)?px/);
});
