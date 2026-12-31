import { expect, test } from "@playwright/test";
import { mkdirSync } from "node:fs";
import { pageShot } from "./support/studio-shot";

// Evidence against a REAL engine (no mocks): CAN_WAIT_REAL=<dir for shots>, CAN_WAIT_ENGINE=<its URL>, CAN_WAIT_CHAT=<a loaded chat
// model>, with VITE_CONSOLE_PROXY pointing at the engine, its picture model loaded (the engine refuses a load that comes through the
// development server). Not a gate (skipped without the dir).
const dir = process.env.CAN_WAIT_REAL ?? "";
const engine = process.env.CAN_WAIT_ENGINE ?? "";
test.skip(!dir, "set CAN_WAIT_REAL to run against a real engine");
test.setTimeout(6 * 60_000);

/** One chat of `n` tokens; ends with its text. */
async function chat(id: string, text: string, n: number): Promise<string> {
  const r = await fetch(`${engine}/v1/chat/completions`, {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-Request-Id": id },
    body: JSON.stringify({
      model: process.env.CAN_WAIT_CHAT,
      max_tokens: n,
      temperature: 0,
      ignore_eos: true,
      chat_template_kwargs: { enable_thinking: false },
      messages: [{ role: "user", content: text }],
    }),
  });
  expect(r.status).toBe(200);
  const body = (await r.json()) as {
    choices: { message: { content: string } }[];
  };
  return body.choices[0].message.content;
}

const STORY = "Write a long story about a lighthouse keeper who finds a map.";
const classOf = async (id: string) =>
  (
    (await (await fetch(`${engine}/v1/requests/${id}`)).json()) as {
      class?: string;
    }
  ).class;

test.beforeEach(async ({ page }) => {
  mkdirSync(dir, { recursive: true });
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.addInitScript(() =>
    localStorage.setItem("yunshu.console.url", location.origin),
  );
});

test("a running reply is told to wait on the requests page, says so, and goes on", async ({
  page,
}) => {
  const alone = await chat("alone", STORY, 1500);
  await page.goto("/console/#/requests", { waitUntil: "domcontentloaded" });
  const long = chat("long", STORY, 1500);
  await page
    .getByRole("tab", { name: "進行中" })
    .or(page.getByRole("radio", { name: "進行中" }))
    .first()
    .click();
  const row = page.locator('tr[data-request-id="long"]');
  await row.getByRole("button", { name: "更多動作" }).click();
  await page.getByTestId("request-can-wait").click();
  await expect.poll(() => classOf("long")).toBe("background");
  const other = chat(
    "other",
    "List a hundred animals with one sentence about each.",
    1500,
  );
  await expect(row.getByTestId("request-class")).toHaveText(
    "可以等 · 等其他請求先完成",
    { timeout: 15_000 },
  );
  await expect(page.locator('tr[data-request-id="other"]')).toBeVisible();
  await pageShot(page, `${dir}/requests-one-waits.png`);
  await row.getByRole("button", { name: "更多動作" }).click();
  await expect(page.getByTestId("request-can-wait")).toHaveText("改回一般");
  await page.getByTestId("request-can-wait").click();
  await expect.poll(() => classOf("long")).toBe("interactive");
  await other;
  expect(await long).toBe(alone);
});

test("a picture is told to wait while it is made, says so, and is finished", async ({
  page,
}) => {
  await page.goto("/console/#/studio/image", { waitUntil: "domcontentloaded" });
  await page.getByTestId("image-prompt").fill("a lighthouse at night");
  await page.getByTestId("image-go").click();
  // the first steps are made
  await expect(page.getByTestId("image-result")).toContainText(
    /第 \d+／\d+ 步/,
    { timeout: 120_000 },
  );
  await page.getByRole("switch", { name: "可以等" }).click();
  const other = chat(
    "other2",
    "List a hundred animals with one sentence about each.",
    1200,
  );
  await expect(page.getByTestId("image-result")).toContainText(
    "暫停中：其他請求先做",
    { timeout: 15_000 },
  );
  await pageShot(page, `${dir}/studio-image-waits.png`);
  await other;
  await expect(page.getByTestId("image-shown").locator("img")).toBeVisible({
    timeout: 120_000,
  });
  await pageShot(page, `${dir}/studio-image-done.png`);
});
