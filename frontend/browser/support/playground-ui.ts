import { expect, type Page } from "@playwright/test";

/** The header's "more" menu: the library, OCR, the tools tester and (on a phone) compare, code and parameters. */
export async function headerMenu(page: Page, item: string) {
  await page.getByRole("button", { name: "更多操作" }).click();
  await page.getByRole("menuitem", { name: item, exact: true }).click();
}

export const openLibrary = (page: Page) => headerMenu(page, "預設與備份");

/** The history column beside the chat (a wide window). */
export const historyList = (page: Page) => page.getByTestId("history-list");

export const toCompare = (page: Page) => headerMenu(page, "比較");

/** The parameters sheet, opened from the header. */
export async function openParams(page: Page) {
  const panel = page.getByTestId("playground-panel");
  const remembered = await page.evaluate(
    () => localStorage.getItem("yunshu.console.playground.params") === "1",
  );
  if (!remembered) await headerMenu(page, "生成參數");
  await expect(panel).toBeVisible();
  return panel;
}

export async function closeParams(page: Page) {
  await page.getByRole("dialog", { name: "生成參數" }).press("Escape");
  await expect(page.getByTestId("playground-panel")).toBeHidden();
}

/** "Try again" under the last reply; the ways to ask differently and the other models are behind the arrow beside it. */
export async function regenerate(page: Page) {
  const key = page.getByRole("button", { name: "重新生成", exact: true });
  // with another chat model to try, the key opens a menu that begins with the same words
  // (read before pressing: an open menu hides the key from the page)
  const menu = (await key.getAttribute("aria-haspopup")) === "menu";
  await key.click();
  if (menu)
    await page.getByRole("menuitem", { name: "重新生成", exact: true }).click();
}
