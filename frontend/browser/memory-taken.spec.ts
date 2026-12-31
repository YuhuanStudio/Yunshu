import { expect, test } from "@playwright/test";
import { waitingEngine } from "./support/waits-fixture";
import { status } from "./support/chat-fixture";

for (const [locale, by, phrase] of [
  ["zh-TW", "a request", "這個模型的記憶體已讓給一個請求"],
  ["zh-CN", "loading org/big", "这个模型的内存已让给正在加载的 org/big"],
  ["en", "job-42", "Memory of this model was given up"],
] as const) {
  test(`model memory notice in ${locale}`, async ({ page }) => {
    await page.addInitScript(
      (l) => localStorage.setItem("yunshu.console.locale", l),
      locale,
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
                  memory_taken: { at: 1, by, bytes_at_most: 100 },
                }
              : m,
          ),
        },
      }),
    );
    await page.goto("/console/#/models");
    await expect(page.getByTestId("memory-taken").first()).toContainText(
      phrase,
    );
    await page.goto("/console/#/diagnostics");
    await expect(
      page.getByTestId("diagnostics").getByTestId("memory-taken"),
    ).toContainText(phrase);
  });
}
