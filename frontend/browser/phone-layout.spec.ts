import { expect, test } from "@playwright/test";
import { installEngine, status } from "./support/chat-fixture";

/** Phone width: what a reader sees without scrolling sideways or finding things on top of each other. */
test.use({ viewport: { width: 390, height: 844 }, hasTouch: true });

test("the active tab of studio/voice is in view", async ({ page }) => {
  await installEngine(page);
  await page.goto("/console/#/studio/voice");
  const tab = page
    .locator("nav .nav-tab.active")
    .filter({ hasText: "語音對話" });
  // NavTabs centres the tab: a sub-pixel may stay outside
  await expect(tab).toBeInViewport({ ratio: 0.99 });
});

// the settings area has no strip: the shell's picker says which page this is, under the floating bar
for (const [hash, label] of [
  ["api", "API 接入"],
  ["keys", "金鑰"],
])
  test(`the settings picker names ${hash} and is in view`, async ({ page }) => {
    await installEngine(page);
    await page.goto(`/console/#/${hash}`);
    const picker = page
      .getByTestId("settings-frame")
      .getByRole("combobox")
      .first();
    await expect(picker).toContainText(label);
    await expect(picker).toBeInViewport({ ratio: 0.99 });
  });

test("the send button sits at the composer's right edge", async ({ page }) => {
  await installEngine(page);
  // a long name makes the toolbar wrap, which is when the button moved
  const long = "Qwen3.8-27B-Instruct-oQ4e-mtp-community";
  await page.route("**/v1/yunshu/status", (r) =>
    r.fulfill({
      json: { ...status, models: [{ ...status.models[0], id: long }] },
    }),
  );
  await page.goto("/console/#/playground");
  await expect(page.locator("[data-model-trigger]")).toContainText("oQ4e");
  const composer = page.locator('[data-yunui="chat-composer"]');
  await expect(composer).toBeVisible();
  const box = (await composer.boundingBox())!;
  const send = (await composer.locator("button").last().boundingBox())!;
  expect(box.x + box.width - (send.x + send.width)).toBeLessThan(24);
});

test("a prefilling row's cancel button stays clear of its cache line", async ({
  page,
}) => {
  await installEngine(page);
  const row = {
    request_id: "live_1",
    elapsed_s: 9,
    phase: "prefill",
    prompt_tokens: 44064,
    processed_tokens: 20000,
    cached_tokens: 42,
    percent: 45,
  };
  await page.route("**/v1/yunshu/status", (r) =>
    r.fulfill({
      json: {
        ...status,
        requests: { active: 1, queued: 0, prefill: 1, decode: 0, items: [row] },
      },
    }),
  );
  await page.goto("/console/#/overview");
  const lane = page.locator('[data-flip="live_1"]');
  const cancel = (await lane
    .getByRole("button", { name: "取消" })
    .boundingBox())!;
  const note = (await lane.getByText("42").last().boundingBox())!;
  expect(note.y - (cancel.y + cancel.height)).toBeGreaterThanOrEqual(2);
});
