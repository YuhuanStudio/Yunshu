import { expect, test, type Page } from "@playwright/test";
import { installEngine } from "./support/chat-fixture";

// The docs are a section of the console, not a page inside a page: one navigation, no inner frame or
// header, the console scroller scrolls, Ask AI lives in the top bar.

async function open(page: Page, hash: string) {
  await installEngine(page);
  await page.goto(`/console/#/${hash}`, { waitUntil: "domcontentloaded" });
  await expect(page.getByTestId("docs-article")).toBeVisible();
}

test.describe("desktop", () => {
  test.use({ viewport: { width: 1440, height: 900 } });

  test("one navigation, no inner frame, the console scroller scrolls", async ({
    page,
  }) => {
    await open(page, "docs/api/chat-completions");
    // the docs tree is the console sidebar's content: no second sidebar, no fumadocs layout
    await expect(page.locator("#nd-docs-layout, #nd-sidebar")).toHaveCount(0);
    await expect(
      page.getByRole("navigation", { name: "文件" }).first(),
    ).toBeVisible();
    const inSidebar = await page
      .getByTestId("docs-nav")
      .evaluate((el) => !!el.closest("nav[aria-label]:not([data-testid])"));
    expect(inSidebar).toBe(true);
    // the generated reference sits in the API folder, named apart from the guides
    await expect(
      page
        .getByTestId("docs-nav")
        .getByRole("link", { name: "互動式 API 參考（OpenAPI）" }),
    ).toBeVisible();
    // no nested scroll container between the article and the console's page scroller
    const nested = await page.getByTestId("docs-article").evaluate((el) => {
      for (let n = el.parentElement; n; n = n.parentElement) {
        if (n.getAttribute("data-testid") === "page-scroll") return false;
        const o = getComputedStyle(n).overflowY;
        if (o === "auto" || o === "scroll") return true;
      }
      return true;
    });
    expect(nested).toBe(false);
    // Ask AI is a pill in the top bar
    await expect(
      page.locator("header").getByTestId("docs-ask-open"),
    ).toBeVisible();
    // the contents column is sticky like the model page's quick facts
    const toc = page.getByTestId("docs-toc");
    await expect(toc).toBeVisible();
    expect(await toc.evaluate((el) => getComputedStyle(el).position)).toBe(
      "sticky",
    );
  });

  test("the page title is the size of every other page's title", async ({
    page,
  }) => {
    await open(page, "docs");
    const size = (p: Page) =>
      p
        .locator("h1")
        .first()
        .evaluate((el) => getComputedStyle(el).fontSize);
    const docs = await size(page);
    await page.goto("/console/#/models");
    await expect(page.getByTestId("models")).toBeVisible();
    expect(docs).toBe(await size(page));
  });
});

test.describe("phone", () => {
  test.use({ viewport: { width: 390, height: 844 } });

  test("one menu button, Ask AI in the top bar, the contents as one compact control", async ({
    page,
  }) => {
    await open(page, "docs");
    await expect(page.getByRole("button", { name: "開啟導覽" })).toHaveCount(1);
    await expect(
      page.locator("header").getByTestId("docs-ask-open"),
    ).toBeVisible();
    // the article starts right under the console's bar: no second header row of its own
    const compact = page.getByTestId("docs-toc-compact");
    await expect(compact).toBeVisible();
    await compact.click();
    await expect(
      page.getByTestId("docs-article").getByRole("link").first(),
    ).toBeVisible();
    const over = await page.evaluate(
      () => document.documentElement.scrollWidth - innerWidth,
    );
    expect(over).toBeLessThanOrEqual(0);
  });
});
