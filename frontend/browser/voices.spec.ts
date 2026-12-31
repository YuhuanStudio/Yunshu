import { expect, test, type Page } from "@playwright/test";
import { installStudio } from "./support/studio-fixtures";
import { sinePcm, wav } from "./support/studio-fixtures";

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
  voice("am_adam", "Adam", "en-US", "male", {
    pitch: { band: "low", hz: 110, measured: true },
  }),
  voice("bf_emma", "Emma", "en-GB", "female"),
  voice("jf_alpha", "Alpha", "ja", "female"),
  voice("zf_xiaoni", "Xiaoni", "zh", "female"),
  voice("zm_yunxi", "Yunxi", "zh", "male"),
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
  await page.route("**/v1/audio/voices?*", (r) =>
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
  await page.getByTestId("speech-voice").getByRole("button").click();
  return sent;
}

const list = (page: Page) => page.getByTestId("voice-list");
const entry = (page: Page, id: string) =>
  list(page).locator(`[data-voice="${id}"]`);
const play = (page: Page, id: string) =>
  list(page).locator(`[data-play="${id}"]`);

test("a long list: the person's own, then the page's language, said by name, searched and filtered", async ({
  page,
}) => {
  await open(page, MANY);
  const headings = list(page).getByRole("heading");
  await expect(headings.first()).toHaveText("你的聲音");
  await expect(headings.nth(1)).toHaveText("中文");
  await expect(entry(page, "am_adam")).toContainText("男聲 · 音高偏低");
  await expect(entry(page, "af_heart")).toContainText("女聲 · 音質很好");
  // the maker's own letter is in the tooltip, not in the list
  await expect(entry(page, "af_heart")).not.toContainText("評級");
  await expect(entry(page, "af_heart").getByTitle(/原廠評級 A/)).toBeVisible();
  // no control inside a control
  expect(await list(page).locator("button button").count()).toBe(0);
  // within a language the better ones first
  const american = list(page).locator('section[aria-label="英文（美國）"]');
  await expect(american.locator("[data-voice]").first()).toHaveAttribute(
    "data-voice",
    "af_heart",
  );
  await list(page).getByRole("textbox", { name: "搜尋聲音" }).fill("siwis");
  await expect(list(page).locator("[data-voice]")).toHaveCount(1);
  await list(page).getByRole("textbox", { name: "搜尋聲音" }).fill("");
  await list(page).getByRole("button", { name: "語言" }).click();
  await page.getByRole("menuitemradio", { name: "日文" }).click();
  await expect(list(page).locator("[data-voice]")).toHaveCount(1);
  await entry(page, "jf_alpha").click();
  await expect(list(page)).toHaveCount(0);
  // closed, it says whose language and which gender beside the name
  await expect(page.getByTestId("speech-voice")).toContainText(
    "Alpha · 日文女聲",
  );
});

test("one sample sounds at a time, the same button stops it, and leaving the list does", async ({
  page,
}) => {
  const sent = await open(page, MANY);
  await play(page, "zm_yunxi").click();
  await expect(play(page, "zm_yunxi")).toHaveAttribute("aria-pressed", "true");
  expect(sent[0]).toMatchObject({
    voice: "zm_yunxi",
    language: "zh-TW",
    load: false,
  });
  await play(page, "af_bella").click();
  await expect(play(page, "af_bella")).toHaveAttribute("aria-pressed", "true");
  await expect(play(page, "zm_yunxi")).toHaveAttribute("aria-pressed", "false");
  expect(sent[1].language).toBe("en-US");
  await play(page, "af_bella").click();
  await expect(play(page, "af_bella")).toHaveAttribute("aria-pressed", "false");
  expect(sent).toHaveLength(2);
  await play(page, "af_heart").click();
  await page.keyboard.press("Escape");
  await page.getByTestId("speech-voice").getByRole("button").click();
  await expect(play(page, "af_heart")).toHaveAttribute("aria-pressed", "false");
});

test("the arrows go from voice to voice and to the play button", async ({
  page,
}) => {
  await open(page, MANY);
  await entry(page, "voice_ab12").focus();
  await page.keyboard.press("ArrowDown");
  await expect(entry(page, "zf_xiaoni")).toBeFocused();
  await page.keyboard.press("ArrowRight");
  await expect(play(page, "zf_xiaoni")).toBeFocused();
  await page.keyboard.press("ArrowLeft");
  await expect(entry(page, "zf_xiaoni")).toBeFocused();
  await page.keyboard.press("Enter");
  await expect(page.getByTestId("speech-voice")).toContainText("Xiaoni");
});

test("a model that has to be loaded is asked first; a failure says why", async ({
  page,
}) => {
  const sent = await open(page, MANY, (asked) =>
    asked.voice === "af_bella"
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
  await play(page, "af_heart").click();
  await expect(list(page).getByTestId("voice-ask")).toContainText("約 3.0 GB");
  await expect(list(page).getByTestId("voice-ask")).toContainText("Big-Chat");
  await list(page).getByRole("button", { name: "載入並試聽" }).click();
  await expect(play(page, "af_heart")).toHaveAttribute("aria-pressed", "true");
  expect(sent.map((s) => s.load)).toEqual([false, true]);
  await play(page, "af_bella").click();
  await expect(list(page).getByTestId("voice-failed")).toContainText(
    "no sound card",
  );
});

test("two voices are a short list without search or filter, in the other languages too", async ({
  page,
}) => {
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
  await expect(list(page).locator("[data-voice]")).toHaveCount(2);
  await expect(list(page).getByRole("textbox")).toHaveCount(0);
  await expect(list(page).getByRole("button", { name: "語言" })).toHaveCount(0);
  await expect(entry(page, "chelsie")).toContainText(
    "A honeyed, velvety voice",
  );
});
