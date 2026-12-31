import { expect, test } from "@playwright/test";
import {
  gradientPng,
  installStudio,
  MODELS,
  sinePcm,
  wav,
} from "./support/studio-fixtures";

const open = (page: import("@playwright/test").Page, section: string) =>
  page.goto(`/console/#/studio/${section}`, { waitUntil: "domcontentloaded" });

/** The gallery makes a tile's address when it comes near the view. */
const seeHistory = (page: import("@playwright/test").Page) =>
  page.getByTestId("studio-history").scrollIntoViewIfNeeded();

test("the sidebar opens the Studio and every section has a tab", async ({
  page,
}) => {
  await installStudio(page);
  await page.goto("/console/#/notes", { waitUntil: "domcontentloaded" });
  await page.getByRole("link", { name: "生成" }).first().click();
  await expect(page.getByTestId("studio")).toBeVisible();
  for (const name of [
    "圖像",
    "影片",
    "語音合成",
    "轉錄",
    "辨識文字",
    "搜尋工具",
    "所有作品",
  ])
    await expect(
      page
        .getByRole("link", { name })
        .or(page.getByRole("button", { name }))
        .first(),
    ).toBeVisible();
});

test("image: generate shows the picture, history survives a reload", async ({
  page,
}) => {
  await installStudio(page);
  await open(page, "image");
  await page.getByTestId("image-prompt").fill("an orange cat");
  await page.getByTestId("image-go").click();
  await expect(page.getByTestId("image-shown").locator("img")).toBeVisible();
  await seeHistory(page);
  await expect(
    page.getByTestId("studio-history").locator("img, audio, video"),
  ).toHaveCount(1);
  await page.reload();
  await seeHistory(page);
  await expect(
    page.getByTestId("studio-history").locator("img, audio, video"),
  ).toHaveCount(1);
  await page.getByTestId("studio-clear").click();
  await expect(
    page.getByTestId("studio-history").locator("img, audio, video"),
  ).toHaveCount(0);
});

test("image: a style is chosen by its picture, and its words go into the description", async ({
  page,
}) => {
  await installStudio(page);
  await open(page, "image");
  const words = page.getByTestId("image-prompt");
  await words.fill("湖邊的小屋");
  await page.getByTestId("style-open").click();
  const poster = page.getByTestId("style-poster");
  await expect(poster.locator("img")).toHaveJSProperty("naturalWidth", 320);
  await poster.getByRole("button").or(poster).first().click();
  await expect(words).toHaveValue(/^湖邊的小屋, 復古旅遊海報插畫/);
  await expect(poster).toBeHidden();
});

test("image: cancel while generating says so and frees the button", async ({
  page,
}) => {
  const mock = await installStudio(page);
  mock.hangImages = true;
  await open(page, "image");
  await page.getByTestId("image-prompt").fill("slow one");
  await page.getByTestId("image-go").click();
  await page.getByRole("button", { name: "取消", exact: true }).click();
  await expect(page.getByTestId("image-result")).toContainText("已取消");
  await expect(page.getByTestId("image-go")).toBeEnabled();
});

test("image: edit takes a dropped reference and a paste", async ({ page }) => {
  await installStudio(page);
  await open(page, "image");
  await page.getByRole("tab", { name: "編輯" }).click();
  await page.locator('input[type="file"]').setInputFiles({
    name: "a.png",
    mimeType: "image/png",
    buffer: gradientPng(32, 32),
  });
  await expect(page.getByTestId("image-refs").locator("img")).toHaveCount(1);
  await page.getByTestId("image-prompt").fill("make it blue");
  await page.getByTestId("image-go").click();
  await expect(page.getByTestId("image-shown").locator("img")).toBeVisible();
});

test("speech: streamed synthesis ends with a waveform and a history entry", async ({
  page,
}) => {
  await installStudio(page);
  await open(page, "speech");
  await page.getByTestId("speech-text").fill("你好");
  await page.getByTestId("speech-go").click();
  // the live waveform while it streams, then YunUI's player with the same peaks
  await expect(page.getByTestId("speech-result").locator("audio")).toBeAttached(
    { timeout: 20_000 },
  );
  await seeHistory(page);
  await expect(
    page.getByTestId("studio-history").locator("img, audio, video"),
  ).toHaveCount(1);
});

test("speech: the voice list shows engine and custom voices", async ({
  page,
}) => {
  await installStudio(page);
  await open(page, "speech");
  await page.getByTestId("speech-voice").getByTestId("voice-change").click();
  const list = page.getByTestId("voice-sheet");
  await expect(list.locator('[data-voice="af_heart"]')).toBeVisible();
  await expect(list.locator('[data-voice="voice_ab12"]')).toContainText(
    "我的聲音",
  );
});

test("transcribe: segments, click to seek, SRT export", async ({ page }) => {
  await installStudio(page);
  await open(page, "transcribe");
  await page.locator('input[type="file"]').setInputFiles({
    name: "clip.wav",
    mimeType: "audio/wav",
    buffer: wav(sinePcm(7)),
  });
  await page.getByTestId("transcribe-go").click();
  const segs = page.getByTestId("transcribe-segments").getByRole("button");
  await expect(segs).toHaveCount(2);
  await segs.nth(1).click();
  await expect
    .poll(() =>
      page
        .getByTestId("transcribe-audio")
        .locator("audio")
        .evaluate((a: HTMLAudioElement) => a.currentTime),
    )
    .toBeGreaterThanOrEqual(1.9);
  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: "SRT" }).click();
  expect((await download).suggestedFilename()).toBe("yunshu-transcript.srt");
});

test("read: text appears beside the picture", async ({ page }) => {
  await installStudio(page);
  await open(page, "read");
  await page.locator('input[type="file"]').setInputFiles({
    name: "scan.png",
    mimeType: "image/png",
    buffer: gradientPng(64, 64),
  });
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
  await expect(page.getByTestId("video-job")).toHaveAttribute(
    "data-status",
    "completed",
    { timeout: 15_000 },
  );
  expect(mock.videoPolls).toBeGreaterThan(3);
});

test("video: cancel asks the engine to stop the job", async ({ page }) => {
  const mock = await installStudio(page);
  await open(page, "video");
  await page.getByTestId("video-prompt").fill("sunset");
  await page.getByTestId("video-go").click();
  await page.getByRole("button", { name: "取消", exact: true }).click();
  await expect.poll(() => mock.videoDeleted.length).toBe(1);
});

test("video: cancelled before the engine has answered, the job is stopped all the same", async ({
  page,
}) => {
  const mock = await installStudio(page);
  let answer = () => {};
  const held = new Promise<void>((go) => (answer = go));
  await page.route("**/v1/videos", async (route) => {
    await held;
    await route.fallback();
  });
  await open(page, "video");
  await page.getByTestId("video-prompt").fill("sunset");
  const sent = page.waitForRequest("**/v1/videos");
  await page.getByTestId("video-go").click();
  await sent;
  await page.getByRole("button", { name: "取消", exact: true }).click();
  answer();
  await expect.poll(() => mock.videoDeleted.length).toBe(1);
  await expect(page.getByTestId("video-job")).toHaveAttribute(
    "data-status",
    "failed",
  );
});

test("video: an answer that was on its way does not bring a stopped job back", async ({
  page,
}) => {
  await installStudio(page);
  let answer = () => {};
  let hold = false;
  const held = new Promise<void>((go) => (answer = go));
  await page.route("**/v1/videos/video_abc", async (route) => {
    if (hold && route.request().method() === "GET") await held;
    await route.fallback();
  });
  await open(page, "video");
  await page.getByTestId("video-prompt").fill("sunset");
  await page.getByTestId("video-go").click();
  const job = page.getByTestId("video-job");
  await expect(job).toHaveCount(1);
  hold = true;
  await page.waitForRequest("**/v1/videos/video_abc");
  await job.getByRole("button", { name: "取消", exact: true }).click();
  await expect(job).toHaveAttribute("data-status", "failed");
  answer();
  await page.waitForTimeout(1500);
  await expect(job).toHaveAttribute("data-status", "failed");
});

test("search: both rankings list the best document first", async ({ page }) => {
  await installStudio(page);
  await open(page, "search");
  await page.getByTestId("search-query").fill("reset password");
  await page
    .getByTestId("search-docs")
    .fill("how to bake bread\nresetting your password");
  await page.getByTestId("search-rerank").click();
  await expect(
    page.getByTestId("rerank-rows").locator("li").first(),
  ).toContainText("resetting your password");
  await page.getByTestId("search-embed").click();
  await expect(
    page.getByTestId("embed-rows").locator("li").first(),
  ).toContainText("resetting your password");
});

test("changing the Studio tab keeps a generation in progress (FE-01)", async ({
  page,
}) => {
  const mock = await installStudio(page);
  mock.hangImages = true;
  await open(page, "image");
  await page.getByTestId("image-prompt").fill("still working");
  await page.getByTestId("image-go").click();
  await expect(
    page.getByRole("button", { name: "取消", exact: true }),
  ).toBeVisible();
  await page.evaluate(() => (location.hash = "#/studio/speech"));
  await expect(page.getByTestId("speech-text")).toBeVisible();
  await page.evaluate(() => (location.hash = "#/studio/image"));
  await expect(
    page.getByRole("button", { name: "取消", exact: true }),
  ).toBeVisible();
  await expect(page.getByTestId("image-result")).not.toContainText("已取消");
  await expect(page.getByTestId("image-prompt")).toHaveValue("still working");
});

test("leaving the Studio keeps a generation in progress", async ({ page }) => {
  const mock = await installStudio(page);
  mock.hangImages = true;
  await open(page, "image");
  await page.getByTestId("image-prompt").fill("keep going");
  await page.getByTestId("image-go").click();
  await expect(
    page.getByRole("button", { name: "取消", exact: true }),
  ).toBeVisible();
  await page.evaluate(() => (location.hash = "#/overview"));
  await expect(page.getByTestId("overview")).toBeVisible();
  await expect(page.getByTestId("studio")).toBeHidden();
  await page.evaluate(() => (location.hash = "#/studio/image"));
  await expect(
    page.getByRole("button", { name: "取消", exact: true }),
  ).toBeVisible();
  await expect(page.getByTestId("image-result")).not.toContainText("已取消");
});

test("image: a model that only makes pictures bigger has its own place, with no words to write", async ({
  page,
}) => {
  await installStudio(page);
  const card = (id: string, endpoints: string[], takes: object) => ({
    id,
    yunshu: { api: { endpoints }, request_parameters: takes },
  });
  const cards = [
    card("Qwen-Image-2.1", ["/v1/images/generations", "/v1/images/edits"], {
      size: { min: 64, max: 1024 },
      input_references: { max: 3 },
    }),
    card("SeedVR2-3B", ["/v1/images/edits"], {
      size: { min: 64, max: 2048 },
      softness: { min: 0, max: 1, default: 0 },
      num_inference_steps: { min: 1, max: 1, default: 1 },
    }),
  ];
  await page.route("**/v1/yunshu/status", async (route) => {
    const row = (id: string) => ({
      id,
      kind: "image_gen",
      loaded: true,
      loading: false,
      pinned: false,
      size_gb: 3,
    });
    await route.fulfill({
      json: {
        object: "yunshu.status",
        version: "fixture",
        state: "ready",
        uptime_s: 9,
        load_error: null,
        models: cards.map((c) => row(c.id)),
        memory: { active_gb: 1, cache_gb: 0, peak_gb: 1, total_gb: 64 },
        requests: { active: 0, queued: 0, prefill: 0, decode: 0, items: [] },
        last: null,
        throughput: {
          window_s: 60,
          requests: 0,
          prompt_tokens: 0,
          completion_tokens: 0,
          live_decode_tps: null,
          cold_prefill_tps: null,
          window_decode_tps: null,
        },
      },
    });
  });
  await page.route("**/v1/models**", (route) => {
    const path = new URL(route.request().url()).pathname;
    const one = cards.find((c) => path.endsWith(`/${c.id}`));
    return route.fulfill({ json: one ?? { data: cards } });
  });
  let sent = "";
  await page.route("**/v1/images/edits", (route) => {
    sent = route.request().postData() ?? "";
    return route.fulfill({
      json: { data: [{ b64_json: gradientPng(512, 512).toString("base64") }] },
    });
  });
  await open(page, "image");
  await page.getByRole("tab", { name: "放大" }).click();
  await expect(page.getByTestId("image-prompt")).toHaveCount(0);
  await page
    .getByTestId("image-refs")
    .locator('input[type="file"]')
    .setInputFiles({
      name: "a.png",
      mimeType: "image/png",
      buffer: gradientPng(320, 200),
    });
  await page.getByTestId("image-go").click();
  await expect(page.getByTestId("image-shown").locator("img")).toBeVisible();
  const body = JSON.parse(sent);
  expect(body.model).toBe("SeedVR2-3B");
  expect(body.size).toBe("640x384");
  expect(body.prompt).toBeUndefined();
  // an enlarged picture has no description: nothing offers to reuse one or to draw it again
  await expect(page.getByText("放大到 640 × 384").first()).toBeVisible();
  await expect(
    page.getByRole("button", { name: "下載" }).first(),
  ).toBeVisible();
  await expect(
    page.getByRole("button", { name: /沿用這次的描述|產生變體/ }),
  ).toHaveCount(0);
  // the button's strip is the panel's own colour, not the window's grey
  const colours = await page.evaluate(() => [
    getComputedStyle(
      document.querySelector('[data-yunui="generation-action"]')!,
    ).backgroundColor,
    getComputedStyle(document.querySelector(".shell-panel")!).backgroundColor,
  ]);
  expect(colours[0]).toBe(colours[1]);
});

test("a model that cannot be loaded says why where the picture would be", async ({
  page,
}) => {
  await installStudio(page);
  const why =
    "Model 'Qwen-Image-2.1' failed to load: needs the mflux package. Install the extra: pip install yunshu[imagegen]";
  await page.route("**/v1/yunshu/status", (route) =>
    route.fulfill({
      json: {
        object: "yunshu.status",
        version: "fixture",
        state: "ready",
        uptime_s: 9,
        load_error: null,
        models: MODELS.map((m) => ({ ...m, loaded: false })),
        memory: { active_gb: 1, cache_gb: 0, peak_gb: 1, total_gb: 64 },
        requests: { active: 0, queued: 0, prefill: 0, decode: 0, items: [] },
        last: null,
        throughput: {
          window_s: 60,
          requests: 0,
          prompt_tokens: 0,
          completion_tokens: 0,
          live_decode_tps: null,
          cold_prefill_tps: null,
          window_decode_tps: null,
        },
      },
    }),
  );
  await page.route("**/v1/models/load", (route) =>
    route.fulfill({
      status: 503,
      json: { error: { message: why, type: "server_error" } },
    }),
  );
  await open(page, "image");
  await page.getByTestId("image-prompt").fill("x");
  await page.getByTestId("image-go").click();
  const result = page.getByTestId("image-result");
  await result.getByText("Details").click();
  await expect(result).toContainText("pip install yunshu[imagegen]");
});

test("image: a model with no halfway picture is drawn without the stream", async ({
  page,
}) => {
  await installStudio(page);
  const takes = { size: { min: 64, max: 2048 }, n: { min: 1, max: 10 } };
  await page.route("**/v1/models/**", (route) =>
    route.fulfill({
      json: { id: "Qwen-Image-2.1", yunshu: { request_parameters: takes } },
    }),
  );
  const asked: string[] = [];
  page.on("request", (r) => {
    if (r.method() === "POST" && r.url().includes("/images/generations"))
      asked.push(new URL(r.url()).pathname);
  });
  await open(page, "image");
  await page.getByTestId("image-prompt").fill("a cat");
  // the card is read after the page
  await page.waitForTimeout(2500);
  await page.getByTestId("image-go").click();
  await expect(page.getByTestId("image-shown").locator("img")).toBeVisible();
  expect(asked).toEqual(["/v1/images/generations"]);
});

test("image: a refused drawing names the value under Details", async ({
  page,
}) => {
  await installStudio(page);
  const why = "stream: flux2-klein has no halfway-picture decoder";
  await page.route("**/v1/images/generations**", (route) =>
    route.fulfill({
      status: 400,
      json: { error: { message: why, type: "invalid_request_error" } },
    }),
  );
  await open(page, "image");
  await page.getByTestId("image-prompt").fill("x");
  await page.getByTestId("image-go").click();
  const result = page.getByTestId("image-result");
  await result.getByText("Details").click();
  await expect(result).toContainText(why);
});
