import { test, type Page } from "@playwright/test";
import { mkdirSync } from "node:fs";
import { pageShot } from "./support/studio-shot";
import {
  gradientPng,
  installStudio,
  sinePcm,
  wav,
} from "./support/studio-fixtures";

// Evidence shots of every Studio section, light and dark, at three widths: STUDIO_SHOTS=<dir>. Not a gate.
const dir = process.env.STUDIO_SHOTS;
test.skip(!dir, "set STUDIO_SHOTS to take evidence shots");
test.use({ launchOptions: { ignoreDefaultArgs: ["--hide-scrollbars"] } });

const WIDTHS = [
  [1440, 900],
  [820, 1100],
  [390, 844],
] as const;

/** Fill the section so the shot shows a result, not an empty form. */
async function populate(page: Page, section: string) {
  const file = (name: string, mimeType: string, buffer: Buffer) =>
    page
      .locator('input[type="file"]')
      .first()
      .setInputFiles({ name, mimeType, buffer });
  if (section === "image") {
    await page
      .getByTestId("image-prompt")
      .fill("An orange cat on a rainy windowsill, cinematic light");
    await page.getByTestId("image-go").click();
    await page.getByTestId("image-shown").locator("img").waitFor();
  } else if (section === "speech") {
    await page.getByTestId("speech-text").fill("你好，歡迎使用雲舒語音合成。");
    await page.getByTestId("speech-go").click();
    await page
      .getByTestId("speech-result")
      .getByRole("button", { name: "播放" })
      .waitFor();
  } else if (section === "transcribe") {
    await file("meeting.wav", "audio/wav", wav(sinePcm(7)));
    await page.getByTestId("transcribe-go").click();
    await page.getByTestId("transcribe-segments").waitFor();
  } else if (section === "read") {
    await file("invoice.png", "image/png", gradientPng(240, 320));
    await page.getByTestId("read-go").click();
    await page.getByTestId("read-text").waitFor();
  } else if (section === "video") {
    await page
      .getByTestId("video-prompt")
      .fill("Sunset at the sea, waves and distant gulls");
    await page.getByTestId("video-go").click();
    await page.getByTestId("video-job").waitFor();
    await page.waitForTimeout(2500);
  } else if (section === "search") {
    await page.getByTestId("search-query").fill("reset password");
    await page
      .getByTestId("search-docs")
      .fill("how to bake bread\nresetting your password\nchanging your email");
    await page.getByTestId("search-rerank").click();
    await page.getByTestId("rerank-rows").waitFor();
    await page.getByTestId("search-embed").click();
    await page.getByTestId("embed-rows").waitFor();
  }
}

for (const section of [
  "image",
  "speech",
  "transcribe",
  "read",
  "video",
  "search",
])
  for (const theme of ["light", "dark"])
    for (const [width, height] of WIDTHS)
      test(`shot ${section} ${theme} ${width}`, async ({ page }) => {
        mkdirSync(dir!, { recursive: true });
        await page.setViewportSize({ width, height });
        await page.addInitScript(
          (c) => localStorage.setItem("yunshu.console.theme", c),
          theme,
        );
        await installStudio(page);
        await page.goto(`/console/#/studio/${section}`, {
          waitUntil: "domcontentloaded",
        });
        await page.getByTestId("studio").waitFor();
        await populate(page, section);
        await page.waitForTimeout(600);
        await pageShot(page, `${dir}/${section}-${theme}-${width}.png`, height);
      });
