import { expect, test } from "@playwright/test";
import { installStudio } from "./support/studio-fixtures";
import { waitingEngine } from "./support/waits-fixture";

const shot = (page: import("@playwright/test").Page, name: string) =>
  process.env.CAN_WAIT_SHOTS
    ? page.screenshot({ path: `${process.env.CAN_WAIT_SHOTS}/${name}.png` })
    : undefined;

test("requests: a running request can wait, a waiting one is wanted again", async ({
  page,
}) => {
  await waitingEngine(page);
  const said: [string, string][] = [];
  await page.route("**/v1/requests/*", (route) => {
    const id = new URL(route.request().url()).pathname.split("/").pop() ?? "";
    if (route.request().method() !== "PATCH") return route.fallback();
    const value = (route.request().postDataJSON() as { class: string }).class;
    said.push([id, value]);
    return route.fulfill({ json: { id, class: value } });
  });
  await page.goto("/console/#/requests", { waitUntil: "domcontentloaded" });
  const row = (id: string) => page.locator(`tr[data-request-id="${id}"]`);
  // it stands still whatever its phase: a lamp of another form whose words say the class and why
  await expect(
    row("req_batch")
      .getByRole("img", { name: "等其他請求先完成 · 可以等" })
      .filter({ visible: true }),
  ).toHaveAttribute("data-shape", "paused");
  // it is not one of those that decode: its own number, in the card and in the footer
  await expect(page.getByTestId("request-stats")).toContainText(
    "排隊 0 · 預填 0 · 解碼 1 · 等待 1",
  );
  await expect(page.getByText("1 進行 0 排隊 1 等待").first()).toBeVisible();
  await row("req_person").getByRole("button", { name: "更多動作" }).click();
  await expect(page.getByTestId("request-can-wait")).toHaveText("設為可以等");
  await shot(page, "requests-menu");
  await page.getByTestId("request-can-wait").click();
  await row("req_batch").getByRole("button", { name: "更多動作" }).click();
  await expect(page.getByTestId("request-can-wait")).toHaveText("改回一般");
  await page.getByTestId("request-can-wait").click();
  await expect
    .poll(() => said)
    .toEqual([
      ["req_person", "background"],
      ["req_batch", "interactive"],
    ]);
});

test("studio: a picture is sent as one that can wait, says why it stands still, and is changed while it runs", async ({
  page,
}) => {
  const mock = await installStudio(page);
  mock.hangImages = true;
  await page.goto("/console/#/studio/image", { waitUntil: "domcontentloaded" });
  await page.getByTestId("image-prompt").fill("an orange cat");
  // set rarely: the switch stands under 更多選項
  await page.getByTestId("studio-more").click();
  const wait = page.getByRole("switch", { name: "可以等" });
  await wait.click();
  await page.getByTestId("image-go").click();
  await expect(page.getByTestId("image-result")).toContainText(
    "暫停中：其他請求先做",
  );
  // nothing moves while it stands still
  await expect(
    page.getByTestId("image-result").getByRole("progressbar"),
  ).not.toHaveAttribute("aria-busy", "true");
  await shot(page, "studio-image");
  const [id] = mock.classes[0];
  await wait.click();
  await expect(page.getByTestId("image-result")).not.toContainText("暫停中");
  await wait.click();
  await expect
    .poll(() => mock.classes)
    .toEqual([
      [id, "background"],
      [id, "interactive"],
      [id, "background"],
    ]);
});

test("studio: a clip in the queue can wait and is wanted again", async ({
  page,
}) => {
  const mock = await installStudio(page);
  mock.videoPolls = -1000;
  await page.goto("/console/#/studio/video", { waitUntil: "domcontentloaded" });
  await page.getByTestId("video-prompt").fill("waves");
  await page.getByTestId("video-go").click();
  const clip = page.getByTestId("video-job");
  await clip.getByRole("button", { name: "設為可以等" }).click();
  await expect(clip).toContainText("暫停中：其他請求先做");
  await expect(clip.getByRole("progressbar")).not.toHaveAttribute(
    "aria-busy",
    "true",
  );
  await shot(page, "studio-video");
  await clip.getByRole("button", { name: "改回一般" }).click();
  await expect(clip).not.toContainText("暫停中");
  expect(mock.classes.slice(-2)).toEqual([
    ["video_abc", "background"],
    ["video_abc", "interactive"],
  ]);
});
