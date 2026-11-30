import { devices, expect, test } from "@playwright/test";
import { installTables } from "./support/tables-fixture";

// A setting's description is clamped to two lines (some are a dozen lines long); the full text opens in place on a tap and on Enter / Space
// and closes the same way. A short description is plain text, not a button.
test.use({ ...devices["iPhone 15"], viewport: { width: 390, height: 844 } });

const cell = (page: import("@playwright/test").Page, name: string) =>
  page
    .locator(
      `tr[data-name="${name}"] [data-clamped], tr[data-name="${name}"] span[aria-expanded]`,
    )
    .first();

test("a long config description opens and closes in place: tap and keyboard", async ({
  page,
}) => {
  await installTables(page.context());
  await page.goto("/console/#/settings/config");
  const long = cell(page, "YUNSHU_PREFILL_GDN");
  await expect(long).toBeVisible({ timeout: 25_000 });
  const height = () => long.evaluate((e) => e.getBoundingClientRect().height);
  const clamped = await height();
  expect(clamped, "two lines at 12 px / 16 px").toBeLessThan(40);
  await expect(long).toHaveAttribute("aria-expanded", "false");
  // a tap opens it: the whole text, many lines
  await long.tap();
  await expect(long).toHaveAttribute("aria-expanded", "true");
  const open = await height();
  expect(open, "the full text is taller than two lines").toBeGreaterThan(
    clamped * 2,
  );
  // a second tap closes it
  await long.tap();
  await expect(long).toHaveAttribute("aria-expanded", "false");
  expect(await height()).toBeLessThan(40);
  // the keyboard: focusable, Enter opens, Space closes
  await long.focus();
  await page.keyboard.press("Enter");
  await expect(long).toHaveAttribute("aria-expanded", "true");
  expect(await height()).toBeGreaterThan(clamped * 2);
  await page.keyboard.press(" ");
  await expect(long).toHaveAttribute("aria-expanded", "false");
  // the full text is always the tooltip
  expect(await long.getAttribute("title")).toContain("chunked GDN");
  // a short description is text, not a button
  const short = page
    .locator('tr[data-name="YUNSHU_PREFIX_MAX_ENTRIES"] span.line-clamp-2')
    .first();
  await expect(short).toBeVisible();
  await expect(short).not.toHaveAttribute("role", "button");
});
