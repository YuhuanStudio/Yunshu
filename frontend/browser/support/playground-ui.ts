import { expect, type Page } from "@playwright/test";

/** The header's "more" menu: the library, OCR, the tools tester and (on a phone) compare, code and parameters. */
export async function headerMenu(page: Page, item: string) {
  await page.getByRole("button", { name: "更多操作" }).click();
  await page.getByRole("menuitem", { name: item, exact: true }).click();
}

export const openLibrary = (page: Page) => headerMenu(page, "預設與紀錄");

/** The history column beside the chat (a wide window). */
export const historyList = (page: Page) => page.getByTestId("history-list");

async function phoneHeader(page: Page) {
  return (page.viewportSize()?.width ?? 1280) < 640;
}

export async function toCompare(page: Page) {
  if (await phoneHeader(page)) return headerMenu(page, "比較");
  await page.getByRole("button", { name: "比較", exact: true }).click();
}

/** The parameters sheet, opened from the header. */
export async function openParams(page: Page) {
  const panel = page.getByTestId("playground-panel");
  const remembered = await page.evaluate(
    () => localStorage.getItem("yunshu.console.playground.params") === "1",
  );
  if (!remembered) {
    if (await phoneHeader(page)) await headerMenu(page, "生成參數");
    else
      await page.getByRole("button", { name: "生成參數", exact: true }).click();
  }
  await expect(panel).toBeVisible();
  return panel;
}

export async function closeParams(page: Page) {
  await page.getByRole("dialog", { name: "生成參數" }).press("Escape");
  await expect(page.getByTestId("playground-panel")).toBeHidden();
}

/** "Try again" under the last reply: with another loaded model it is a menu, whose first row is the same model. */
export async function regenerate(page: Page) {
  await page.getByRole("button", { name: "重新生成" }).click();
  const again = page.getByRole("menuitem", { name: "重新生成" });
  await again
    .or(page.getByRole("button", { name: "停止" }))
    .first()
    .waitFor();
  if (await again.isVisible()) await again.click();
}
