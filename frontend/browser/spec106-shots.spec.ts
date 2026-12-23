import { expect, test } from "@playwright/test";
import { busyEngine } from "./support/busy-fixture";
import { waitingEngine } from "./support/waits-fixture";
import { status } from "./support/chat-fixture";
const dir = process.env.CODEX106_SHOTS ?? "";
test.skip(!dir, "Set CODEX106_SHOTS to capture SPEC-106 evidence");
for (const locale of ["zh-TW", "zh-CN", "en"])
  for (const theme of ["light", "dark"])
    for (const width of [390, 1440]) {
      test(`SPEC-106 ${locale} ${theme} ${width}`, async ({ page }) => {
        await page.setViewportSize({ width, height: 900 });
        await page.addInitScript(
          ({ theme, locale }) => {
            localStorage.setItem("yunshu.console.theme", theme);
            localStorage.setItem("yunshu.console.locale", locale);
          },
          { theme, locale },
        );
        await busyEngine(page);
        await page.goto("/console/#/models?action=unload&model=Qwen3.8-27B");
        await expect(page.getByRole("dialog")).toBeVisible();
        await page.screenshot({
          path: `${dir}/unload-${width}-${theme}-${locale}.png`,
          fullPage: true,
          animations: "disabled",
        });
        await page.keyboard.press("Escape");
        await expect(page.getByRole("dialog")).toBeHidden();
        await page.goto("/console/#/models?model=Qwen3.5-9B");
        await page.goto("/console/#/models/Qwen3.5-9B");
        await page
          .getByRole("button", {
            name: /^(Load|載入|加载)$/,
          })
          .first()
          .click();
        await expect(page.getByTestId("load-running")).toBeVisible();
        await page.screenshot({
          path: `${dir}/load-${width}-${theme}-${locale}.png`,
          fullPage: true,
          animations: "disabled",
        });
        await waitingEngine(page);
        await page.goto("/console/#/diagnostics");
        await expect(page.getByTestId("engine-waits")).toBeVisible();
        await page.screenshot({
          path: `${dir}/waits-${width}-${theme}-${locale}.png`,
          fullPage: true,
          animations: "disabled",
        });
        await page.goto("/console/#/settings");
        await page.locator('input[type="file"]').setInputFiles({
          name: "backup.json",
          mimeType: "application/json",
          buffer: Buffer.from(
            JSON.stringify({
              kind: "yunshu.playground",
              schema: 1,
              presets: [
                {
                  id: "one",
                  name: "Example",
                  system: "",
                  temperature: 0.7,
                  maxTokens: null,
                  thinking: "auto",
                  format: "text",
                  model: "m",
                },
              ],
              history: [],
              modelDefaults: {},
            }),
          ),
        });
        const restore = page.getByRole("button", {
          name: /^(Restore|還原|还原|恢复)$/,
        });
        await restore.scrollIntoViewIfNeeded();
        await page.screenshot({
          path: `${dir}/backup-${width}-${theme}-${locale}.png`,
          fullPage: true,
          animations: "disabled",
        });
      });
    }

for (const locale of ["zh-TW", "zh-CN", "en"])
  for (const theme of ["light", "dark"])
    for (const width of [390, 1440]) {
      test(`SPEC-106 memory ${locale} ${theme} ${width}`, async ({ page }) => {
        await page.setViewportSize({ width, height: 900 });
        await page.addInitScript(
          ({ theme, locale }) => {
            localStorage.setItem("yunshu.console.theme", theme);
            localStorage.setItem("yunshu.console.locale", locale);
          },
          { theme, locale },
        );
        await waitingEngine(page);
        await page.route("**/v1/yunshu/status", (route) =>
          route.fulfill({
            json: {
              ...status,
              models: status.models.map((m, i) =>
                i === 0
                  ? {
                      ...m,
                      memory_taken: { at: 1, by: "job-42", bytes_at_most: 100 },
                    }
                  : m,
              ),
            },
          }),
        );
        for (const name of ["models", "diagnostics", "overview"]) {
          await page.goto(`/console/#/${name}`);
          // the page before stays up while the next one loads: wait for the new one
          if (name !== "overview")
            await expect(page.getByTestId(name)).toBeVisible();
          if (name === "overview") await page.waitForTimeout(1200);
          else
            await expect(
              page
                .getByTestId("memory-taken")
                .filter({ visible: true })
                .first(),
            ).toBeVisible();
          if (name === "diagnostics")
            await page
              .getByTestId("memory-taken")
              .filter({ visible: true })
              .first()
              .scrollIntoViewIfNeeded();
          await page.screenshot({
            path: `${dir}/memory-${name}-${width}-${theme}-${locale}.png`,
            animations: "disabled",
          });
        }
      });
    }
