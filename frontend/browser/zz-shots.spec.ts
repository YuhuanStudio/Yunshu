import { test, type Page } from "@playwright/test";
import { installEngine } from "./support/chat-fixture";

const tag = process.env.SHOT_TAG ?? "after";
const out = "/Volumes/P5Plus/yunshu-build/q-console-shots/b1";
const composer = (page: Page) =>
  page.locator('[data-yunui="chat-composer"] textarea');
const views = [
  ["desktop", { width: 1440, height: 900 }],
  ["phone", { width: 402, height: 874 }],
] as const;

for (const [vp, size] of views)
  for (const theme of ["light", "dark"] as const) {
    test.describe(`${vp} ${theme}`, () => {
      test.use({ viewport: size, colorScheme: theme });
      const shot = (page: Page, name: string) =>
        page.screenshot({
          path: `${out}/${name}-${vp}-${theme}-${tag}.png`,
        });
      async function send(page: Page, text: string) {
        await composer(page).fill(text);
        await composer(page).press("Enter");
      }
      test("return", async ({ page }) => {
        await installEngine(page, { current: { words: 60, every: 10 } });
        await page.goto("/console/#/playground");
        await send(page, "hello there");
        await page.waitForTimeout(250);
        await page.evaluate(() => (location.hash = "#/overview"));
        await page.waitForTimeout(1500);
        await page.evaluate(() => (location.hash = "#/playground"));
        await page.waitForTimeout(1000);
        await shot(page, "leave-and-return");
      });
      test("stopped then resumed", async ({ page }) => {
        await installEngine(page, { current: { words: 200, every: 30 } });
        await page.goto("/console/#/playground");
        await send(page, "tell me a story");
        await page.waitForTimeout(700);
        await page.getByRole("button", { name: "停止" }).click();
        await page.waitForTimeout(600);
        await page.reload();
        await page.waitForTimeout(1500);
        await shot(page, "stopped-after-reload");
      });
      test("failed with no text", async ({ page }) => {
        await installEngine(page);
        await page.addInitScript(() => {
          const inner = window.fetch.bind(window);
          window.fetch = (input, init) =>
            String(input).includes("/chat/completions")
              ? Promise.resolve(
                  new Response('{"error":{"message":"engine busy"}}', {
                    status: 503,
                  }),
                )
              : inner(input, init);
        });
        await page.goto("/console/#/playground");
        await send(page, "hello");
        await page.waitForTimeout(1500);
        await shot(page, "failed-retry");
      });
      test("list setting", async ({ page }) => {
        await installEngine(page);
        await page.route("**/v1/yunshu/config**", (route) =>
          route.fulfill({
            json: {
              settings: [
                {
                  name: "YUNSHU_ALLOWED_HOSTS",
                  value: ["mac.local", "studio.local"],
                  default: [],
                  source: "file",
                  stability: "stable",
                  category: "auth",
                  description: "Host names this server answers.",
                  type: "list",
                  applies: "live",
                },
              ],
              warnings: [],
            },
          }),
        );
        await page.goto("/console/#/settings/config");
        const box = page.getByRole("textbox", {
          name: /YUNSHU_ALLOWED_HOSTS/,
        });
        await box.first().scrollIntoViewIfNeeded();
        await page.waitForTimeout(800);
        await shot(page, "list-setting");
      });
    });
  }
