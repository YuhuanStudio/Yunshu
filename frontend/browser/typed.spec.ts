import { expect, test } from "@playwright/test";
import { installEngine } from "./support/chat-fixture";

// A redraw in the same instant as a key press wrote the old words back before React had looked: the letter was gone
// (Safari, 1 in 100 letters while the engine's feed ran). The page's part of that is played here.
test("a redraw in the middle of a key press does not swallow the letter", async ({
  page,
}) => {
  await installEngine(page, { current: { words: 3, every: 5 } });
  await page.goto("/console/#/playground");
  const box = page
    .locator('[data-yunui="chat-composer"] textarea:visible')
    .first();
  await expect(box).toBeVisible();
  await page.evaluate(() => {
    const write = Object.getOwnPropertyDescriptor(
      HTMLTextAreaElement.prototype,
      "value",
    )!.set!;
    let before = "";
    addEventListener(
      "beforeinput",
      (e) => (before = (e.target as HTMLTextAreaElement).value),
      true,
    );
    // after the page's own first listener, before the rest: where Safari runs what was waiting
    addEventListener(
      "input",
      (e) => write.call(e.target as HTMLTextAreaElement, before),
      true,
    );
  });
  await box.click();
  await page.keyboard.insertText("hello");
  await expect(box).toHaveValue("hello");
  await page.keyboard.insertText(" there");
  await expect(box).toHaveValue("hello there");
});
