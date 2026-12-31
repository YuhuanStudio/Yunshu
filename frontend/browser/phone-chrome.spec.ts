import { expect, test, type Page } from "@playwright/test";
import { installEngine } from "./support/chat-fixture";

// Phone chrome (under 640 px): the status pill is in the top bar beside the title, page headers are one
// row of actions, the Models filters sit behind one button.

test.use({ viewport: { width: 390, height: 844 } });

async function open(page: Page, hash: string) {
  await installEngine(page);
  await page.goto(`/console/#/${hash}`, { waitUntil: "domcontentloaded" });
}

test("the status pill is in the top bar and opens the detail card", async ({
  page,
}) => {
  await open(page, "overview");
  const pill = page.locator("header").getByTestId("footer-compact");
  await expect(pill).toBeVisible();
  await expect(
    page.getByTestId("status-band").getByTestId("footer-compact"),
  ).toHaveCount(0);
  const title = await page.getByTestId("mobile-title").boundingBox();
  const box = (await pill.boundingBox())!;
  // the same row as the title pill, right after it (as the live pill follows the breadcrumb on a desktop)
  expect(box.x).toBeGreaterThan(title!.x + title!.width);
  expect(
    Math.abs(box.y + box.height / 2 - (title!.y + title!.height / 2)),
  ).toBeLessThan(3);
  await pill.click();
  await expect(page.getByRole("dialog")).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(page.getByRole("dialog")).toHaveCount(0);
});

test("page actions are one row: the primary stays, the rest are in the more menu", async ({
  page,
}) => {
  await open(page, "overview");
  await expect(page.getByTestId("overview")).toBeVisible();
  const more = page
    .getByRole("button", { name: "更多操作", exact: true })
    .first();
  await expect(more).toBeVisible();
  const tops = await page
    .getByTestId("overview")
    .locator("button:visible")
    .evaluateAll((els) =>
      els.slice(0, 2).map((e) => {
        const r = e.getBoundingClientRect();
        return Math.round(r.top + r.height / 2);
      }),
    );
  expect(Math.abs(tops[0] - tops[1])).toBeLessThanOrEqual(2);
  // the menu itself is fetched after the button is drawn
  await expect(async () => {
    await more.click();
    await expect(page.getByRole("menuitem")).toHaveCount(2, { timeout: 1000 });
  }).toPass();
});

test("the Models filters sit behind one button", async ({ page }) => {
  await open(page, "models");
  await expect(page.getByTestId("models")).toBeVisible();
  await expect(page.getByTestId("models").getByText("服務順序")).toHaveCount(0);
  await page.getByTestId("models-filters").click();
  const sheet = page.getByRole("dialog", { name: "篩選" });
  await expect(sheet).toBeVisible();
  await expect(sheet.getByText("服務順序")).toBeVisible();
});

test("the page title is not said three times", async ({ page }) => {
  await open(page, "models");
  await expect(page.getByTestId("models")).toBeVisible();
  const h1 = page.getByTestId("models").locator("h1");
  await expect(h1).toHaveCount(1);
  const box = await h1.boundingBox();
  // screen-reader only: no visible heading box
  expect(!box || box.height <= 1).toBe(true);
});

test("resizing from a phone to a desktop keeps the page rendering", async ({
  page,
}) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await open(page, "models");
  await expect(page.getByTestId("models")).toBeVisible();
  await page.setViewportSize({ width: 1024, height: 900 });
  await expect(
    page.getByTestId("models").getByRole("button", { name: "試用" }).first(),
  ).toBeVisible();
  await page.setViewportSize({ width: 390, height: 844 });
  await expect(
    page.locator("header").getByTestId("footer-compact"),
  ).toBeVisible();
  expect(errors).toEqual([]);
});
