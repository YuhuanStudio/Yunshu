import { expect, test, type Page } from "@playwright/test";
import { away } from "./support/away";
import { MODELS, status } from "./support/chat-fixture";

/** A page opened while the console is paused for a measurement keeps what this device last saw, marked old. */
async function seed(page: Page, ageMs: number) {
  await page.addInitScript(
    ([payload, age]) => {
      localStorage.setItem("yunshu.console.url", location.origin);
      localStorage.setItem(
        "yunshu.console.lastKnownStatus",
        JSON.stringify({
          baseUrl: location.origin,
          at: Date.now() - (age as number),
          status: payload,
        }),
      );
    },
    [{ ...status, models: MODELS }, ageMs] as const,
  );
}

const PAUSE = { pause: { reason: "speed job", until: null } };

test("paused for a measurement: Models, the sidebar rail and the Playground keep the last known models", async ({
  page,
}) => {
  await seed(page, 90_000);
  await away(page, PAUSE);
  await page.goto("/console/#/models");
  await expect(page.getByTestId("outage-calm")).toBeVisible({
    timeout: 25_000,
  });
  const list = page.getByTestId("models");
  await expect(list).toContainText("Qwen3.8-27B");
  await expect(list).not.toContainText("等待模型清單");
  await expect(list.getByTestId("stale-stamp")).toContainText("因量測暫停");
  const rail = page.getByTestId("model-rail");
  await expect(rail).toContainText("Qwen3.8-27B");
  await expect(page.getByTestId("model-rail-note")).toContainText("截至");
  await expect(page.getByTestId("model-rail-note")).toContainText("截至");
  await page.evaluate(() => (location.hash = "#/playground"));
  const playground = page.getByTestId("playground");
  await expect(playground).toContainText("Qwen3.8-27B");
  await expect(playground).not.toContainText("選擇模型");
  await expect(playground).toContainText("因量測暫停中");
  await expect(playground).not.toContainText("連接引擎");
});

test("a restart without a saved list says so in words, not an empty picker", async ({
  page,
}) => {
  await away(page, {});
  await page.goto("/console/#/playground");
  await expect(page.getByTestId("outage-calm")).toBeVisible({
    timeout: 25_000,
  });
  await expect(page.getByTestId("playground")).not.toContainText("連接引擎");
});

test.describe("first load, engine not answering yet", () => {
  test.use({ viewport: { width: 1440, height: 1000 } });
  test("the Overview shows words, never dash glyphs, and the capsule does not cover page content", async ({
    page,
  }) => {
    // the engine routes hang: the console is connecting, nothing is known yet
    await page.route(/^[^?]*:\d+\/(v1\/|health)/, () => {});
    await page.goto("/console/#/overview");
    const overview = page.getByTestId("overview");
    await expect(overview).toBeVisible();
    await expect(page.getByTestId("health-verdict")).toContainText("檢查中");
    await expect(overview).toContainText("連線中");
    await expect(overview).not.toContainText("未連線");
    const text = await overview.innerText();
    expect(text).not.toMatch(/[—–]/);
    // the connection capsule sits on the island row below the page's content: scrolled to the end, the page stops above it
    const layer = page.getByTestId("alert-layer");
    // the connecting capsule shows after 3 s
    await expect(layer.locator("[data-alert-capsule]").first()).toBeVisible({
      timeout: 8000,
    });
    const capsule = (await layer
      .locator("[data-alert-capsule]")
      .first()
      .boundingBox())!;
    await expect
      .poll(async () => {
        await page
          .getByTestId("page-scroll")
          .evaluate((el) => (el.scrollTop = el.scrollHeight));
        return overview.evaluate((el) =>
          Math.max(
            ...[...el.querySelectorAll("*")].map(
              (k) => k.getBoundingClientRect().bottom,
            ),
          ),
        );
      })
      .toBeLessThanOrEqual(capsule.y + 1);
  });
});
