import { test, expect } from "@playwright/test";
import { waitingEngine } from "./support/waits-fixture";
import { installEngine } from "./support/chat-fixture";
const dir = process.env.CODEX105_SHOTS ?? "";
test.skip(!dir, "Set CODEX105_SHOTS to capture SPEC-105 evidence");
for (const locale of ["zh-TW", "en"])
  for (const theme of ["light", "dark"])
    for (const width of [390, 1440]) {
      test(`SPEC-105 ${locale} ${theme} ${width}`, async ({ page }) => {
        await page.addInitScript(
          ({ locale, theme }) => {
            localStorage.setItem("yunshu.console.locale", locale);
            localStorage.setItem("yunshu.console.theme", theme);
          },
          { locale, theme },
        );
        await waitingEngine(page);
        await page.route("**/v1/evals**", (route) => {
          const path = new URL(route.request().url()).pathname;
          if (path.endsWith("output_items"))
            return route.fulfill({
              json: {
                data: Array.from({ length: 20 }, (_, i) => ({
                  id: `item${i}`,
                  status: i % 3 === 0 ? "pass" : "fail",
                  datasource_item: {
                    question: `Question ${i + 1}: what is the answer?`,
                    answer: `Expected answer ${i + 1}`,
                  },
                  sample: {
                    input: `Question ${i + 1}: what is the answer?`,
                    output: `Actual answer ${i + 1}`,
                  },
                })),
                has_more: false,
              },
            });
          if (path.endsWith("/runs"))
            return route.fulfill({
              json: {
                data: Array.from({ length: 3 }, (_, i) => ({
                  id: `r${i}`,
                  name: `Run ${i + 1}`,
                  created_at: 1760000000 + i,
                  status: "completed",
                  result_counts: { passed: 7, failed: 10, errored: 3 },
                })),
                has_more: false,
              },
            });
          return route.fulfill({
            json: {
              data: Array.from({ length: 6 }, (_, i) => ({
                id: `e${i}`,
                name: `Evaluation ${i + 1}`,
                created_at: 1760000000 + i,
              })),
              has_more: false,
            },
          });
        });
        await page.setViewportSize({ width, height: 900 });
        await page.goto("/console/#/qa");
        await expect(
          page.getByRole("button", { name: /Evaluation 1/ }),
        ).toBeVisible();
        await page.screenshot({
          path: `${dir}/quality-list-${locale}-${theme}-${width}.png`,
          animations: "disabled",
        });
        await page.getByRole("button", { name: /Evaluation 1/ }).click();
        await page.getByRole("button", { name: "Run 1", exact: true }).click();
        await expect(
          page.getByText("Expected answer 2", { exact: true }),
        ).toBeVisible();
        await page.screenshot({
          path: `${dir}/quality-${locale}-${theme}-${width}.png`,
          fullPage: true,
          animations: "disabled",
        });
        await page.getByTestId("quality-results").scrollIntoViewIfNeeded();
        await page.screenshot({
          path: `${dir}/quality-results-${locale}-${theme}-${width}.png`,
          animations: "disabled",
        });
        await page.goto("/console/#/requests");
        await expect(page.getByTestId("request-class").first()).toBeVisible();
        await page.screenshot({
          path: `${dir}/requests-${locale}-${theme}-${width}.png`,
          fullPage: true,
          animations: "disabled",
        });
        await page.goto("/console/#/models");
        await expect(page.getByTestId("models")).toBeVisible();
        await expect(page.getByTestId("model-cards-loading")).toHaveCount(0);
        await page.screenshot({
          path: `${dir}/models-${locale}-${theme}-${width}.png`,
          fullPage: true,
          animations: "disabled",
        });
      });
      test(`SPEC-105 chats ${locale} ${theme} ${width}`, async ({ page }) => {
        await page.addInitScript(
          ({ locale, theme }) => {
            localStorage.setItem("yunshu.console.locale", locale);
            localStorage.setItem("yunshu.console.theme", theme);
          },
          { locale, theme },
        );
        await installEngine(page);
        await page.route("**/v1/chat/completions**", (route) => {
          const path = new URL(route.request().url()).pathname;
          if (path.endsWith("/messages"))
            return route.fulfill({
              json: {
                data: [
                  {
                    id: "m",
                    role: "user",
                    content: `Stored conversation ${path.split("/").at(-2)}`,
                  },
                ],
                has_more: false,
              },
            });
          return route.fulfill({
            json: {
              data: Array.from({ length: 12 }, (_, i) => ({
                id: `c${i}`,
                model: "Qwen3.8-27B",
                created: 1760000000 + i,
              })),
              has_more: false,
            },
          });
        });
        await page.setViewportSize({ width, height: 900 });
        await page.goto("/console/#/playground");
        if (width === 390) {
          await page
            .getByRole("button", {
              name: locale === "en" ? "More actions" : "更多操作",
            })
            .click();
          await page
            .getByText(locale === "en" ? "Presets and history" : "預設與紀錄", {
              exact: true,
            })
            .click();
        } else
          await page
            .getByRole("button", {
              name: locale === "en" ? "Presets and history" : "預設與紀錄",
            })
            .click();
        await page
          .getByTestId("playground-library")
          .getByText(locale === "en" ? "History" : "紀錄", { exact: true })
          .click();
        await page
          .getByText(
            locale === "en" ? "Stored on the server" : "伺服器上儲存",
            {
              exact: true,
            },
          )
          .click();
        await expect(
          page.getByTestId("stored-chats").getByText("Stored conversation c11"),
        ).toBeVisible();
        await page.screenshot({
          path: `${dir}/stored-${locale}-${theme}-${width}.png`,
          fullPage: true,
          animations: "disabled",
        });
      });
    }
