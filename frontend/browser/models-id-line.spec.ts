import { noticeOf } from "./support/notices";
import { expect, test, type Page } from "@playwright/test";
import { away } from "./support/away";
import { MODELS, status } from "./support/chat-fixture";

/** Every model row carries the entity block: icon, display name and the mono id under it. */
const NAMED = MODELS.map((m, i) => ({
  ...m,
  display_name: ["Qwen3.8 27B", "Qwen3.5 9B"][i],
  developer: "Qwen",
}));

async function seed(page: Page) {
  await page.addInitScript(
    (payload) => {
      localStorage.setItem("yunshu.console.url", location.origin);
      localStorage.setItem(
        "yunshu.console.lastKnownStatus",
        JSON.stringify({
          baseUrl: location.origin,
          at: Date.now() - 60_000,
          status: payload,
        }),
      );
    },
    { ...status, models: NAMED },
  );
}

async function ids(page: Page, scope: string) {
  const root = page.getByTestId(scope);
  for (const m of NAMED) {
    await expect(root).toContainText(m.display_name);
    await expect(root).toContainText(m.id);
  }
}

test("saved status (paused): the table shows name and id for every row", async ({
  page,
}) => {
  await seed(page);
  await away(page, { pause: { reason: "speed job", until: null } });
  await page.goto("/console/#/models");
  await expect(noticeOf(page, "outage-calm")).toBeVisible({
    timeout: 25_000,
  });
  await ids(page, "models");
});

test("live status: the table shows name and id for every row", async ({
  page,
}) => {
  await page.addInitScript(() =>
    localStorage.setItem("yunshu.console.url", location.origin),
  );
  await page.route("**/v1/yunshu/status**", (r) =>
    r.fulfill({ json: { ...status, models: NAMED } }),
  );
  await page.goto("/console/#/models");
  await ids(page, "models");
});

test.describe("phone", () => {
  test.use({ viewport: { width: 390, height: 844 } });
  test("phone rows show name and id", async ({ page }) => {
    await seed(page);
    await away(page, { pause: { reason: "speed job", until: null } });
    await page.goto("/console/#/models");
    await expect(page.locator("[data-model-row]").first()).toBeVisible({
      timeout: 25_000,
    });
    await ids(page, "models");
  });
});
