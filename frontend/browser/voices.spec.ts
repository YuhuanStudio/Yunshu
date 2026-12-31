import { expect, test, type Page } from "@playwright/test";
import { installStudio, sinePcm, wav } from "./support/studio-fixtures";

const voice = (
  id: string,
  name: string,
  language: string,
  gender: string,
  extra: object = {},
) => ({
  id,
  object: "voice",
  name,
  kind: "builtin",
  languages: [language],
  gender,
  preview: true,
  ...extra,
});
const MANY = [
  voice("af_bella", "Bella", "en-US", "female", { grade: "C" }),
  voice("af_heart", "Heart", "en-US", "female", { grade: "A" }),
  voice("am_adam", "Adam", "en-US", "male"),
  voice("bf_emma", "Emma", "en-GB", "female"),
  voice("jf_alpha", "Alpha", "ja", "female"),
  voice("zf_xiaoni", "Xiaoni", "zh", "female", { grade: "D" }),
  voice("zm_yunxi", "Yunxi", "zh", "male", { grade: "C" }),
  voice("ef_dora", "Dora", "es", "female"),
  voice("ff_siwis", "Siwis", "fr", "female"),
  voice("if_sara", "Sara", "it", "female"),
  { id: "voice_ab12", object: "voice", name: "我的聲音", preview: true },
];

interface Asked {
  voice: string;
  language: string;
  load: boolean;
}

async function open(
  page: Page,
  voices: object[],
  answer: (asked: Asked) => { status: number; json: object } | null = () =>
    null,
) {
  await installStudio(page);
  const sent: Asked[] = [];
  await page.route(/\/v1\/audio\/voices(\?.*)?$/, (r) =>
    r.fulfill({ json: { object: "list", data: voices } }),
  );
  await page.route("**/v1/audio/voices/preview", (r) => {
    const asked = r.request().postDataJSON() as Asked;
    sent.push(asked);
    const refusal = answer(asked);
    return refusal
      ? r.fulfill(refusal)
      : r.fulfill({ contentType: "audio/wav", body: wav(sinePcm(20)) });
  });
  await page.goto("/console/#/studio/speech");
  return sent;
}

const field = (page: Page) => page.getByTestId("speech-voice");
const change = (page: Page) => field(page).getByTestId("voice-change").click();
const sheet = (page: Page) => page.getByTestId("voice-sheet");
const card = (page: Page, id: string) =>
  sheet(page).locator(`[data-voice="${id}"]`);
const play = (page: Page, id: string) =>
  sheet(page).locator(`[data-play="${id}"]`);

test("nobody chose: a voice of the page's language, the better one, shown by name", async ({
  page,
}) => {
  await open(page, MANY);
  await expect(field(page)).toContainText("Yunxi");
  await expect(field(page)).toContainText("中文男聲 · 音質普通");
});

test("a voice the person chose stays, and the sheet opens on its language", async ({
  page,
}) => {
  await page.addInitScript(() =>
    localStorage.setItem(
      `yunshu.console.defaults:${location.origin}`,
      JSON.stringify({ voice: "af_bella" }),
    ),
  );
  await open(page, MANY);
  await expect(field(page)).toContainText("Bella");
  await change(page);
  await expect(card(page, "af_bella")).toHaveAttribute("aria-pressed", "true");
  await expect(card(page, "af_bella")).toBeInViewport();
  await expect(card(page, "zm_yunxi")).toHaveCount(0);
});

test("own voices first, grades in words, better first, searched across languages", async ({
  page,
}) => {
  await open(page, MANY);
  await change(page);
  const headings = sheet(page).getByRole("heading");
  await expect(headings.first()).toHaveText("你的聲音");
  await expect(headings.nth(1)).toHaveText("中文");
  await expect(card(page, "zf_xiaoni")).toContainText("女聲 · 音質較粗糙");
  await expect(card(page, "zf_xiaoni")).not.toContainText("評級");
  await expect(card(page, "zf_xiaoni").getByTitle(/原廠評級 D/)).toBeVisible();
  await expect(
    sheet(page).getByRole("group", { name: "中文" }).locator("[data-voice]"),
  ).toHaveCount(2);
  // a card is not a button holding a button
  expect(await sheet(page).locator("button button").count()).toBe(0);
  // one left edge and one right edge with the title and "done"
  const done = page.getByRole("button", { name: "完成" });
  const search = sheet(page).getByRole("searchbox", { name: "搜尋聲音" });
  const edge = (await done.boundingBox())!;
  const box = (await sheet(page).boundingBox())!;
  expect(Math.abs(box.x - edge.x)).toBeLessThanOrEqual(1);
  expect(Math.abs(box.x + box.width - edge.x - edge.width)).toBeLessThanOrEqual(
    1,
  );
  await search.fill("siwis");
  await expect(sheet(page).locator("[data-voice]")).toHaveCount(1);
  await search.fill("");
  // nine languages: a picker
  await sheet(page).getByRole("button", { name: /^語言/ }).click();
  await page.getByRole("option", { name: "日文" }).click();
  await expect(card(page, "jf_alpha")).toBeVisible();
  await expect(card(page, "zm_yunxi")).toHaveCount(0);
});

test("choosing marks the card and keeps the sheet; done closes it", async ({
  page,
}) => {
  await open(page, MANY);
  await change(page);
  await card(page, "zf_xiaoni").click();
  await expect(card(page, "zf_xiaoni")).toHaveAttribute("aria-pressed", "true");
  await expect(sheet(page)).toBeVisible();
  await page.getByRole("button", { name: "完成" }).click();
  await expect(sheet(page)).toHaveCount(0);
  await expect(field(page)).toContainText("Xiaoni");
  await expect(field(page)).toContainText("中文女聲 · 音質較粗糙");
});

test("one sample sounds at a time; the same button and leaving stop it", async ({
  page,
}) => {
  const sent = await open(page, MANY);
  await change(page);
  await play(page, "zm_yunxi").click();
  await expect(play(page, "zm_yunxi")).toHaveAttribute("aria-pressed", "true");
  expect(sent[0]).toMatchObject({
    voice: "zm_yunxi",
    language: "zh-TW",
    load: false,
  });
  await play(page, "zf_xiaoni").click();
  await expect(play(page, "zf_xiaoni")).toHaveAttribute("aria-pressed", "true");
  await expect(play(page, "zm_yunxi")).toHaveAttribute("aria-pressed", "false");
  await play(page, "zf_xiaoni").click();
  await expect(play(page, "zf_xiaoni")).toHaveAttribute(
    "aria-pressed",
    "false",
  );
  expect(sent).toHaveLength(2);
  await play(page, "zf_xiaoni").click();
  await page.keyboard.press("Escape");
  await expect(sheet(page)).toHaveCount(0);
  await change(page);
  await expect(play(page, "zf_xiaoni")).toHaveAttribute(
    "aria-pressed",
    "false",
  );
});

test("a model that has to be loaded is asked first; a failure says why", async ({
  page,
}) => {
  const sent = await open(page, MANY, (asked) =>
    asked.voice === "zf_xiaoni"
      ? {
          status: 400,
          json: { error: { code: "preview_failed", message: "no sound card" } },
        }
      : asked.load
        ? null
        : {
            status: 409,
            json: {
              error: {
                code: "preview_needs_load",
                message: "not loaded",
                x_yunshu: {
                  needed_bytes: 3 * 1024 ** 3,
                  would_unload: ["Big-Chat"],
                },
              },
            },
          },
  );
  await change(page);
  await play(page, "zm_yunxi").click();
  await expect(sheet(page).getByTestId("voice-ask")).toContainText("約 3.0 GB");
  await expect(sheet(page).getByTestId("voice-ask")).toContainText("Big-Chat");
  await sheet(page).getByRole("button", { name: "載入並試聽" }).click();
  await expect(play(page, "zm_yunxi")).toHaveAttribute("aria-pressed", "true");
  expect(sent.map((s) => s.load)).toEqual([false, true]);
  await play(page, "zf_xiaoni").click();
  await expect(sheet(page).getByTestId("voice-failed")).toContainText(
    "no sound card",
  );
});

test("two voices: no search and no filter, in English too, on a phone", async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.addInitScript(() =>
    localStorage.setItem("yunshu.console.locale", "en"),
  );
  await open(page, [
    {
      id: "chelsie",
      object: "voice",
      name: "Chelsie",
      speaks: ["en", "zh"],
      description: { code: "qwen3_omni.chelsie", text: "raw" },
      preview: true,
    },
    voice("am_adam", "Adam", "en-US", "male"),
  ]);
  await change(page);
  await expect(sheet(page).locator("[data-voice]")).toHaveCount(2);
  await expect(sheet(page).getByRole("searchbox")).toHaveCount(0);
  await expect(card(page, "chelsie")).toContainText("A honeyed, velvety voice");
});
