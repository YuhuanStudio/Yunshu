import type { Page } from "@playwright/test";

/**
 * A screenshot of the whole page without Playwright's fullPage mode: the console scrolls inside its own container, and fullPage left it
 * scrolled with a stale top fade (page text under the floating pills). Here the viewport is made as tall as the content, the container is
 * at the top, and a plain viewport shot is taken.
 */
export async function pageShot(page: Page, path: string, minHeight = 700) {
  const scroller = page.getByTestId("page-scroll");
  const full = await scroller.evaluate((e) => e.scrollHeight + 8);
  const width = page.viewportSize()?.width ?? 1440;
  await page.setViewportSize({
    width,
    height: Math.min(4000, Math.max(minHeight, full)),
  });
  await scroller.evaluate((e) => (e.scrollTop = 0));
  await page.waitForTimeout(400);
  await page.screenshot({ path });
}
