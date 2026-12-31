import { expect, test } from "@playwright/test";
import { installEngine } from "./support/chat-fixture";
import { sample, seedChats } from "./support/seed-chats";

/** The viewer steps through every picture of the conversation: attached and drawn. */

test("opening a picture steps left and right through the conversation's pictures", async ({
  page,
}) => {
  await installEngine(page);
  await seedChats(page, [sample()]);
  await page.goto("/console/#/playground?action=open&chat=seed");
  const open = page.getByRole("button", { name: /second\.png/ });
  await expect(open).toBeVisible({ timeout: 20_000 });
  await open.click();
  const viewer = page.getByRole("dialog");
  await expect(viewer).toContainText("3 / 3");
  await page.keyboard.press("ArrowLeft");
  await expect(viewer).toContainText("2 / 3");
  await expect(viewer).toContainText("a coral reef");
  await page.keyboard.press("ArrowLeft");
  await expect(viewer).toContainText("first.png");
  await page.keyboard.press("ArrowRight");
  await expect(viewer).toContainText("2 / 3");
  await page.keyboard.press("Escape");
  await expect(viewer).toHaveCount(0);

  // a drawn picture opens the same viewer, and only one
  await page.getByTestId("generated-image").getByRole("button").first().click();
  await expect(page.getByRole("dialog")).toHaveCount(1);
  await expect(page.getByRole("dialog")).toContainText("2 / 3");
});
