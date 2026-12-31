import { expect, test, type Page } from "@playwright/test";
import { installEngine } from "./support/chat-fixture";
import { sample, seedChats } from "./support/seed-chats";

/** ⌘K finds a conversation by what was said in it and opens it at that message. */

const long = (id: number) => ({
  id: `long-${id}`,
  title: `對話 ${id}`,
  at: Date.now() - id * 1000,
  model: "chat-model",
  messages: Array.from({ length: 60 }, (_, n) => ({
    id: `m${id}-${n}`,
    role: n % 2 ? "assistant" : "user",
    content:
      `訊息 ${n}。` +
      "the quick brown fox jumps over the lazy dog ".repeat(12) +
      (id === 499 && n === 4 ? "唯一的燈塔座標" : ""),
    ...(n % 2 ? { model: "chat-model" } : {}),
  })),
});

async function palette(page: Page) {
  await page.keyboard.press("ControlOrMeta+k");
  const box = page.getByRole("combobox");
  await expect(box).toBeVisible();
  return box;
}

test("a word said in a conversation finds it, shows the piece and opens at that message", async ({
  page,
}) => {
  await installEngine(page);
  const chat = long(499);
  await seedChats(page, [chat, sample()]);
  // from another page: the conversation is not loaded yet when the row is pressed
  await page.goto("/console/#/models");
  await expect(page.getByRole("button", { name: /搜尋/ }).first()).toBeVisible({
    timeout: 20_000,
  });
  const box = await palette(page);
  await box.fill("燈塔座標");
  const row = page.getByRole("option", { name: /對話 499/ });
  await expect(row).toContainText("燈塔座標");
  await row.click();
  await expect(page.locator('[data-message-id="m499-4"]')).toBeInViewport();
  await expect(
    page.locator('[data-message-id="m499-59"]'),
  ).not.toBeInViewport();
  await expect(page).not.toHaveURL(/message=/);

  // a name is found as before, without a second line
  await (await palette(page)).fill("海邊");
  await expect(
    page.getByRole("option", { name: "海邊的計畫", exact: true }),
  ).toBeVisible();
});

test("500 long conversations are searched without holding up typing", async ({
  page,
  browserName,
}) => {
  test.setTimeout(120_000);
  await installEngine(page);
  await seedChats(
    page,
    Array.from({ length: 500 }, (_, i) => long(i)),
  );
  await page.goto("/console/#/playground");
  await expect(page.locator('[data-yunui="chat-composer"]')).toBeVisible({
    timeout: 20_000,
  });
  await page.waitForTimeout(3000);
  const box = await palette(page);
  // the longest the page's thread stood still while typing and answering
  await page.evaluate(() => {
    const w = window as unknown as { __gap: number };
    w.__gap = 0;
    let last = performance.now();
    const tick = () => {
      const now = performance.now();
      w.__gap = Math.max(w.__gap, now - last);
      last = now;
      setTimeout(tick, 0);
    };
    tick();
  });
  const from = Date.now();
  await box.pressSequentially("燈塔座標", { delay: 40 });
  await expect(page.getByRole("option", { name: /對話 499/ })).toBeVisible({
    timeout: 30_000,
  });
  const first = Date.now() - from;
  const gap = await page.evaluate(
    () => (window as unknown as { __gap: number }).__gap,
  );
  await box.fill("");
  const again = Date.now();
  await box.fill("lazy 燈塔");
  await expect(page.getByRole("option", { name: /對話 499/ })).toBeVisible();
  console.log(
    `${browserName}: first answer ${first} ms (typing included), next ${Date.now() - again} ms, longest stall ${gap.toFixed(0)} ms`,
  );
  expect(gap).toBeLessThan(150);
});
