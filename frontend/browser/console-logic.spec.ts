import { expect, test } from "@playwright/test";
import { installEngine } from "./support/chat-fixture";

for (const width of [1440, 390]) {
  test(`page-action portals and handlers follow page changes at ${width}`, async ({
    page,
  }) => {
    await installEngine(page);
    await page.setViewportSize({ width, height: 900 });
    await page.goto("/console/#/overview");
    const actions = page.getByTestId("page-action").getByRole("button");
    const count = width < 640 ? 2 : 3;
    await expect(actions).toHaveCount(count);
    for (let i = 0; i < 3; i++) {
      await page.evaluate(() => {
        location.hash = "/requests";
      });
      await expect(actions).toHaveCount(1);
      await expect(actions).toHaveAccessibleName("匯出 CSV");
      await page.evaluate(() => {
        location.hash = "/overview";
      });
      await expect(actions).toHaveCount(count);
    }
    if (width < 640) {
      await actions.last().click();
      await page
        .getByRole("menuitem", { name: "暫停更新", exact: true })
        .click();
      await actions.last().click();
      await expect(
        page.getByRole("menuitem", { name: "恢復更新", exact: true }),
      ).toBeVisible();
      await page.keyboard.press("Escape");
    } else {
      await actions.filter({ hasText: "暫停更新" }).click();
      await expect(actions.filter({ hasText: "恢復更新" })).toHaveCount(1);
    }
    await page.evaluate(() => {
      location.hash = "/playground";
    });
    await expect(page.getByTestId("page-action")).toHaveCount(0);
    await page.evaluate(() => {
      location.hash = "/requests";
    });
    await expect(actions).toHaveCount(1);
  });
}

test("an invalid from hint is consumed without dropping other query switches", async ({
  page,
}) => {
  await installEngine(page);
  await page.goto(
    "/console/?push=0&from=http%3A%2F%2Funrelated.example#/requests",
  );
  await expect(
    page.getByTestId("page-action").getByRole("button"),
  ).toHaveAccessibleName("匯出 CSV");
  expect(new URL(page.url()).search).toBe("?push=0");
});
