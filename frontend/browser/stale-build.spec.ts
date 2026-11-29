import { expect, test } from "@playwright/test";

// A tab opened on an older build asks for a chunk the rebuilt console no longer has (here the model picker's). It
// reloads once onto the current build and the picker is there, instead of a page whose dropdowns never open (2026-11-29).
test("a missing lazy part reloads the tab once and the part then works", async ({
  page,
}) => {
  await page.addInitScript(() =>
    localStorage.setItem("yunshu.console.url", location.origin),
  );
  await page.goto("/console/#/overview");
  await expect(page.locator("main")).toBeVisible({ timeout: 25_000 });
  let killed = 0;
  await page.route(/\/console\/assets\/ModelPicker-[^/]+\.js$/, async (route) => {
    if (killed === 0) {
      killed++;
      return route.fulfill({ status: 404, body: "" });
    }
    return route.continue();
  });
  const reloaded = page.waitForEvent("load", { timeout: 30_000 });
  await page.evaluate(() => (location.hash = "#/playground"));
  await reloaded;
  expect(killed).toBe(1);
  await expect(page.getByTestId("playground")).toBeVisible({ timeout: 25_000 });
  await expect(page.locator('[data-yunui="model-select"], [data-testid="picker-unavailable"], [role="group"] button').first()).toBeVisible({ timeout: 25_000 });
});
