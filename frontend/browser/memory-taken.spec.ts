import { expect, test } from "@playwright/test";
import { waitingEngine } from "./support/waits-fixture";
import { status } from "./support/chat-fixture";

for (const [locale, phrase] of [
  ["zh-TW", "這個模型的記憶體已讓給 job-42"],
  ["zh-CN", "这个模型的内存已让给 job-42"],
  ["en", "Memory of this model was given to job-42"],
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
                  memory_taken: { at: 1, by: "job-42", bytes_at_most: 100 },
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
