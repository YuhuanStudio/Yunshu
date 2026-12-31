import { expect, test } from "@playwright/test";
import { installEngine } from "./support/chat-fixture";
import { historyList, openParams, closeParams } from "./support/playground-ui";

/** The rarer sampling parameters: folded, sent only when set, and back with the chat. */
test("a set parameter is sent and comes back with the chat", async ({
  page,
}) => {
  await installEngine(page);
  await page.addInitScript(() => {
    const inner = window.fetch;
    window.fetch = (input, init) => {
      if (String(input).endsWith("/v1/chat/completions"))
        (window as unknown as { __sent: string }).__sent = String(init?.body);
      return inner(input, init);
    };
  });
  await page.goto("/console/#/playground");
  await openParams(page);
  const more = page.getByRole("button", { name: /更多取樣參數/ });
  await more.click();
  await page.getByLabel("Top P").fill("0.9");
  await page.getByLabel("隨機種子").fill("7");
  await expect(more).toContainText("2");
  await closeParams(page);
  await page
    .locator('[data-yunui="chat-composer"] textarea')
    .fill("hello sampling");
  await page.getByRole("button", { name: "傳送", exact: true }).click();
  await expect(page.getByTestId("playground")).toContainText("word39", {
    timeout: 20_000,
  });
  const sent = await page.evaluate(() =>
    JSON.parse((window as unknown as { __sent: string }).__sent),
  );
  expect(sent).toMatchObject({ top_p: 0.9, seed: 7 });
  expect(sent).not.toHaveProperty("top_k");

  await page.getByRole("link", { name: /^新對話/ }).click();
  await openParams(page);
  await page.getByLabel("Top P").fill("");
  await closeParams(page);
  await historyList(page).locator("[data-row]").first().click();
  await openParams(page);
  await expect(page.getByLabel("Top P")).toHaveValue("0.9");
});
