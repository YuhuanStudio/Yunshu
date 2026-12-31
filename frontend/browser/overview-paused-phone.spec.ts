import { noticeOf } from "./support/notices";
import { expect, test } from "@playwright/test";
import { away } from "./support/away";

// Overview while the engine is paused on purpose, at phone width.

test.use({ viewport: { width: 390, height: 844 } });

async function openPaused(page: import("@playwright/test").Page) {
  await away(page, { pause: { reason: "speed job", until: null } });
  await page.goto("/console/#/overview");
  await expect(noticeOf(page, "outage-calm")).toBeVisible({ timeout: 25_000 });
}

test("the empty active-requests line and the totals footnote do not overlap", async ({
  page,
}) => {
  await openPaused(page);
  const empty = page.getByText("沒有進行中的請求").first();
  const note = page.getByText("本頁開啟後尚未觀測到已結束的請求。");
  await expect(empty).toBeVisible();
  await expect(note).toBeVisible();
  const a = (await empty.boundingBox())!;
  const b = (await note.boundingBox())!;
  expect(
    a.y + a.height,
    "the empty-state line ends above the footnote",
  ).toBeLessThanOrEqual(b.y + 0.5);
});

test("a pause is said once in the health card on a phone", async ({ page }) => {
  await openPaused(page);
  const card = page.getByTestId("overview");
  await expect(
    card.getByText("已暫停", { exact: true }).filter({ visible: true }),
  ).toHaveCount(1);
});
