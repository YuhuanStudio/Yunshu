import { expect, test } from "@playwright/test";
import { gradientPng, installStudio, sinePcm, wav } from "./support/studio-fixtures";

const open = (page: import("@playwright/test").Page, section: string) => page.goto(`/console/#/studio/${section}`, { waitUntil: "domcontentloaded" });

/** The gallery makes a tile's address when it comes near the view. */
const seeHistory = (page: import("@playwright/test").Page) =>
  page.getByTestId("studio-history").scrollIntoViewIfNeeded();

test("the sidebar opens the Studio and every section has a tab", async ({ page }) => {
  await installStudio(page);
  await page.goto("/console/#/notes", { waitUntil: "domcontentloaded" });
  await page.getByRole("link", { name: "生成" }).first().click();
  await expect(page.getByTestId("studio")).toBeVisible();
  for (const name of ["圖像", "影片", "語音合成", "轉錄", "辨識文字", "語音對話", "搜尋工具", "所有作品"]) await expect(page.getByRole("link", { name }).or(page.getByRole("button", { name })).first()).toBeVisible();
});

test("image: generate shows the picture, history survives a reload", async ({ page }) => {
  await installStudio(page);
  await open(page, "image");
  await page.getByTestId("image-prompt").fill("an orange cat");
  await page.getByTestId("image-go").click();
  await expect(page.getByTestId("image-shown").locator("img")).toBeVisible();
  await seeHistory(page);
  await expect(page.getByTestId("studio-history").locator("img, audio, video")).toHaveCount(1);
  await page.reload();
  await seeHistory(page);
  await expect(page.getByTestId("studio-history").locator("img, audio, video")).toHaveCount(1);
  await page.getByTestId("studio-clear").click();
  await expect(page.getByTestId("studio-history").locator("img, audio, video")).toHaveCount(0);
});

test("image: cancel while generating says so and frees the button", async ({ page }) => {
  const mock = await installStudio(page);
  mock.hangImages = true;
  await open(page, "image");
  await page.getByTestId("image-prompt").fill("slow one");
  await page.getByTestId("image-go").click();
  await page.getByTestId("studio-cancel").click();
  await expect(page.getByTestId("image-result")).toContainText("已取消");
  await expect(page.getByTestId("image-go")).toBeEnabled();
});

test("image: edit takes a dropped reference and a paste", async ({ page }) => {
  await installStudio(page);
  await open(page, "image");
  await page.getByRole("tab", { name: "編輯" }).click();
  await page.locator('input[type="file"]').setInputFiles({ name: "a.png", mimeType: "image/png", buffer: gradientPng(32, 32) });
  await expect(page.getByTestId("image-refs").locator("img")).toHaveCount(1);
  await page.getByTestId("image-prompt").fill("make it blue");
  await page.getByTestId("image-go").click();
  await expect(page.getByTestId("image-shown").locator("img")).toBeVisible();
});

test("speech: streamed synthesis ends with a waveform and a history entry", async ({ page }) => {
  await installStudio(page);
  await open(page, "speech");
  await page.getByTestId("speech-text").fill("你好");
  await page.getByTestId("speech-go").click();
  // the live waveform while it streams, then YunUI's player with the same peaks
  await expect(page.getByTestId("speech-result").locator("audio")).toBeAttached({ timeout: 20_000 });
  await seeHistory(page);
  await expect(page.getByTestId("studio-history").locator("img, audio, video")).toHaveCount(1);
});

test("speech: the voice list shows engine and custom voices", async ({ page }) => {
  await installStudio(page);
  await open(page, "speech");
  await page.getByTestId("speech-voice").getByRole("button").click();
  await expect(page.getByRole("option", { name: /我的聲音/ })).toBeVisible();
});

test("transcribe: segments, click to seek, SRT export", async ({ page }) => {
  await installStudio(page);
  await open(page, "transcribe");
  await page.locator('input[type="file"]').setInputFiles({ name: "clip.wav", mimeType: "audio/wav", buffer: wav(sinePcm(7)) });
  await page.getByTestId("transcribe-go").click();
  const segs = page.getByTestId("transcribe-segments").getByRole("button");
  await expect(segs).toHaveCount(2);
  await segs.nth(1).click();
  await expect.poll(() => page.getByTestId("transcribe-audio").locator("audio").evaluate((a: HTMLAudioElement) => a.currentTime)).toBeGreaterThanOrEqual(1.9);
  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: "SRT" }).click();
  expect((await download).suggestedFilename()).toBe("yunshu-transcript.srt");
});

test("read: text appears beside the picture", async ({ page }) => {
  await installStudio(page);
  await open(page, "read");
  await page.locator('input[type="file"]').setInputFiles({ name: "scan.png", mimeType: "image/png", buffer: gradientPng(64, 64) });
  await page.getByTestId("read-go").click();
  await expect(page.getByTestId("read-text")).toContainText("Total 128.00");
});

test("video: a queued job survives a reload and finishes", async ({ page }) => {
  const mock = await installStudio(page);
  await open(page, "video");
  await page.getByTestId("video-prompt").fill("sunset");
  await page.getByTestId("video-go").click();
  await expect(page.getByTestId("video-job")).toHaveCount(1);
  await page.reload();
  await expect(page.getByTestId("video-job")).toHaveCount(1);
  await expect(page.getByTestId("video-job")).toHaveAttribute("data-status", "completed", { timeout: 15_000 });
  expect(mock.videoPolls).toBeGreaterThan(3);
});

test("video: cancel asks the engine to stop the job", async ({ page }) => {
  const mock = await installStudio(page);
  await open(page, "video");
  await page.getByTestId("video-prompt").fill("sunset");
  await page.getByTestId("video-go").click();
  await page.getByTestId("studio-cancel").click();
  await expect.poll(() => mock.videoDeleted.length).toBe(1);
});

test("search: both rankings list the best document first", async ({ page }) => {
  await installStudio(page);
  await open(page, "search");
  await page.getByTestId("search-query").fill("reset password");
  await page.getByTestId("search-docs").fill("how to bake bread\nresetting your password");
  await page.getByTestId("search-rerank").click();
  await expect(page.getByTestId("rerank-rows").locator("li").first()).toContainText("resetting your password");
  await page.getByTestId("search-embed").click();
  await expect(page.getByTestId("embed-rows").locator("li").first()).toContainText("resetting your password");
});

test("voice: the probe reports availability and a session connects", async ({ page }) => {
  await installStudio(page);
  await open(page, "voice");
  await expect(page.getByTestId("voice-probe")).toContainText("可用");
  await page.getByTestId("voice-connect").click();
  await expect(page.getByTestId("voice-hangup")).toBeVisible();
  await expect(page.getByTestId("voice-talk")).toBeEnabled();
});

test("voice: letting go before the microphone prompt answers leaves it off (FE-05)", async ({
  page,
}) => {
  await installStudio(page);
  await page.addInitScript(() => {
    const w = window as unknown as { __stops: number; __grant: () => void };
    w.__stops = 0;
    // on the prototype: WebKit makes the mediaDevices object anew and forgets what was set on it
    MediaDevices.prototype.getUserMedia = () =>
      new Promise((resolve) => {
        w.__grant = () => {
          const stream = new AudioContext().createMediaStreamDestination().stream;
          for (const track of stream.getTracks()) {
            const stop = track.stop.bind(track);
            track.stop = () => {
              w.__stops++;
              stop();
            };
          }
          resolve(stream);
        };
      });
  });
  await open(page, "voice");
  await page.getByTestId("voice-connect").click();
  await expect(page.getByTestId("voice-hangup")).toBeVisible();
  await page.getByTestId("voice-talk").dispatchEvent("keydown", { key: " " });
  await page.getByTestId("voice-talk").dispatchEvent("keyup", { key: " " });
  await page.waitForFunction(() => "__grant" in window);
  await page.evaluate(() => (window as unknown as { __grant: () => void }).__grant());
  await expect
    .poll(() => page.evaluate(() => (window as unknown as { __stops: number }).__stops))
    .toBe(1);
});

test("changing the Studio tab keeps a generation in progress (FE-01)", async ({
  page,
}) => {
  const mock = await installStudio(page);
  mock.hangImages = true;
  await open(page, "image");
  await page.getByTestId("image-prompt").fill("still working");
  await page.getByTestId("image-go").click();
  await expect(page.getByTestId("studio-cancel")).toBeVisible();
  await page.evaluate(() => (location.hash = "#/studio/speech"));
  await expect(page.getByTestId("speech-text")).toBeVisible();
  await page.evaluate(() => (location.hash = "#/studio/image"));
  await expect(page.getByTestId("studio-cancel")).toBeVisible();
  await expect(page.getByTestId("image-result")).not.toContainText("已取消");
  await expect(page.getByTestId("image-prompt")).toHaveValue("still working");
});

test("leaving the Studio keeps a generation in progress", async ({ page }) => {
  const mock = await installStudio(page);
  mock.hangImages = true;
  await open(page, "image");
  await page.getByTestId("image-prompt").fill("keep going");
  await page.getByTestId("image-go").click();
  await expect(page.getByTestId("studio-cancel")).toBeVisible();
  await page.evaluate(() => (location.hash = "#/overview"));
  await expect(page.getByTestId("overview")).toBeVisible();
  await expect(page.getByTestId("studio")).toBeHidden();
  await page.evaluate(() => (location.hash = "#/studio/image"));
  await expect(page.getByTestId("studio-cancel")).toBeVisible();
  await expect(page.getByTestId("image-result")).not.toContainText("已取消");
});
