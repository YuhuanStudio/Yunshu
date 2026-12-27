import { expect, test } from "@playwright/test";
import { installEngine } from "./support/chat-fixture";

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
  const more = page.getByRole("button", { name: /更多取樣參數/ });
  await more.click();
  await page.getByLabel("Top P").fill("0.9");
  await page.getByLabel("隨機種子").fill("7");
  await expect(more).toContainText("2");
  await page
    .locator('[data-yunui="chat-composer"] textarea')
    .fill("hello sampling");
  await page.getByRole("button", { name: "傳送測試", exact: true }).click();
  await expect(page.getByTestId("playground")).toContainText("word39", { timeout: 20_000 });
  const sent = await page.evaluate(() =>
    JSON.parse((window as unknown as { __sent: string }).__sent),
  );
  expect(sent).toMatchObject({ top_p: 0.9, seed: 7 });
  expect(sent).not.toHaveProperty("top_k");

  await page.getByRole("button", { name: "新測試" }).click();
  await page.getByLabel("Top P").fill("");
  await page.getByRole("button", { name: "預設與紀錄" }).click();
  const library = page.getByTestId("playground-library");
  await library.getByRole("tab", { name: "紀錄" }).click();
  await library.locator("[data-row]").first().click();
  await expect(page.getByLabel("Top P")).toHaveValue("0.9");
});
