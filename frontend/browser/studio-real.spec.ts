import { expect, test, type Page } from "@playwright/test";
import { pageShot } from "./support/studio-shot";
import { mkdirSync, readFileSync } from "node:fs";

// Evidence against a REAL engine (no mocks): STUDIO_REAL=<dir for shots> with VITE_CONSOLE_PROXY / PLAYWRIGHT_BASE_URL
// pointing at it, STUDIO_REAL_SECTIONS=image,speech,transcribe,read,search,video. Not a gate (skipped without the dir).
const dir = process.env.STUDIO_REAL;
test.skip(!dir, "set STUDIO_REAL to run against a real engine");
test.use({ launchOptions: { ignoreDefaultArgs: ["--hide-scrollbars"] } });
test.setTimeout(20 * 60_000);
const sections = (
  process.env.STUDIO_REAL_SECTIONS ?? "image,speech,transcribe,read,search"
).split(",");
const WIDTHS = [
  [1440, 900],
  [820, 1100],
  [390, 844],
] as const;

async function shoot(page: Page, name: string) {
  mkdirSync(dir!, { recursive: true });
  await pageShot(page, `${dir}/${name}.png`);
}
async function boot(
  page: Page,
  section: string,
  theme: string,
  width: number,
  height: number,
) {
  await page.setViewportSize({ width, height });
  await page.addInitScript((c) => {
    localStorage.setItem("yunshu.console.url", location.origin);
    localStorage.setItem("yunshu.console.theme", c);
  }, theme);
  await page.goto(`/console/#/studio/${section}`, {
    waitUntil: "domcontentloaded",
  });
  await page.getByTestId("studio").waitFor();
  await page.waitForTimeout(1500);
}

for (const theme of ["light", "dark"])
  for (const [w, h] of WIDTHS) {
    const tag = `${theme}-${w}`;
    if (sections.includes("image"))
      test(`real image ${tag}`, async ({ page }) => {
        await boot(page, "image", theme, w, h);
        await shoot(page, `image-empty-${tag}`);
        // 1024 x 1024 does not fit the 36 GB helper beside the other loaded models (the engine answers "Out of GPU memory"), so 512 x 512
        await page.getByRole("combobox", { name: "尺寸" }).click();
        await page.getByRole("option", { name: "512 × 512" }).click();
        await page
          .getByTestId("image-prompt")
          .fill("A red apple on a wooden table, soft window light");
        await page.getByTestId("image-go").click();
        await expect(
          page.getByTestId("image-shown").locator("img"),
        ).toBeVisible({ timeout: 600_000 });
        await shoot(page, `image-result-${tag}`);
        if (theme === "light" && w === 1440) {
          // a run cancelled half way: many steps, cancel once the engine is working
          await page.getByPlaceholder("引擎預設").first().fill("60");
          await page.getByTestId("image-go").click();
          await page.getByTestId("studio-cancel").waitFor({ timeout: 120_000 });
          await page.waitForTimeout(3000);
          await shoot(page, `image-running-${tag}`);
          await page.getByTestId("studio-cancel").click();
          await expect(page.getByTestId("image-result")).toContainText(
            "已取消",
          );
          await expect(page.getByTestId("image-go")).toBeEnabled();
          await shoot(page, `image-cancelled-${tag}`);
        }
      });
    if (sections.includes("speech") || sections.includes("transcribe"))
      test(`real speech then transcribe ${tag}`, async ({ page }) => {
        await boot(page, "speech", theme, w, h);
        await page
          .getByTestId("speech-text")
          .fill("Hello, this is a test of the Yunshu studio speech synthesis.");
        await page.getByTestId("speech-go").click();
        await expect(
          page.getByTestId("speech-result").getByRole("slider"),
        ).toBeVisible({ timeout: 300_000 });
        await expect(
          page.getByTestId("studio-history").locator("img, audio, video"),
        ).toHaveCount(1, { timeout: 60_000 });
        await shoot(page, `speech-result-${tag}`);
        if (!sections.includes("transcribe")) return;
        const dl = page.waitForEvent("download");
        await page.getByRole("button", { name: "下載" }).first().click();
        const path = await (await dl).path();
        await boot(page, "transcribe", theme, w, h);
        await page
          .locator('input[type="file"]')
          .setInputFiles({
            name: "speech.wav",
            mimeType: "audio/wav",
            buffer: readFileSync(path),
          });
        await page.getByTestId("transcribe-go").click();
        await expect(page.getByTestId("transcribe-result")).toContainText(
          /hello|test|studio/i,
          { timeout: 300_000 },
        );
        await shoot(page, `transcribe-result-${tag}`);
      });
    if (sections.includes("read"))
      test(`real read ${tag}`, async ({ page }) => {
        await boot(page, "read", theme, w, h);
        const b64 = await page.evaluate(() => {
          const c = document.createElement("canvas");
          c.width = 640;
          c.height = 220;
          const x = c.getContext("2d")!;
          x.fillStyle = "white";
          x.fillRect(0, 0, 640, 220);
          x.fillStyle = "black";
          x.font = "bold 36px sans-serif";
          x.fillText("INVOICE 0042", 30, 80);
          x.font = "28px sans-serif";
          x.fillText("Total due: 128.00 USD", 30, 140);
          return c.toDataURL("image/png").split(",")[1];
        });
        await page
          .locator('input[type="file"]')
          .setInputFiles({
            name: "invoice.png",
            mimeType: "image/png",
            buffer: Buffer.from(b64, "base64"),
          });
        await page.getByTestId("read-go").click();
        await expect(page.getByTestId("read-text")).toContainText(/0042|128/, {
          timeout: 300_000,
        });
        await shoot(page, `read-result-${tag}`);
      });
    if (sections.includes("search"))
      test(`real search ${tag}`, async ({ page }) => {
        await boot(page, "search", theme, w, h);
        await page
          .getByTestId("search-query")
          .fill("how do I reset my password");
        await page
          .getByTestId("search-docs")
          .fill(
            "How to bake sourdough bread\nResetting your account password step by step\nOur office opening hours",
          );
        await page.getByTestId("search-rerank").click();
        await expect(
          page.getByTestId("rerank-rows").locator("li").first(),
        ).toContainText("password", { timeout: 300_000 });
        await page.getByTestId("search-embed").click();
        await expect(
          page.getByTestId("embed-rows").locator("li").first(),
        ).toContainText("password", { timeout: 300_000 });
        await shoot(page, `search-result-${tag}`);
      });
    if (sections.includes("video") && w === 1440 && theme === "light")
      test(`real video ${tag}`, async ({ page }) => {
        await boot(page, "video", theme, w, h);
        await page
          .getByTestId("video-prompt")
          .fill(
            "A red fox walks through fresh snow in a pine forest, footsteps crunching.",
          );
        await page.locator('button[role="switch"]').click(); // Turbo
        await page.getByTestId("video-go").click();
        await expect(page.getByTestId("video-job")).toHaveCount(1, {
          timeout: 120_000,
        });
        // wait until the engine reports a percentage, so the shots show real progress
        await expect
          .poll(
            async () =>
              Number(
                await page
                  .getByTestId("video-job")
                  .getAttribute("data-progress"),
              ),
            { timeout: 300_000 },
          )
          .toBeGreaterThan(0);
        for (const [vw, vh] of WIDTHS) {
          await page.setViewportSize({ width: vw, height: vh });
          await shoot(page, `video-running-${theme}-${vw}`);
        }
        await page.setViewportSize({ width: w, height: h });
        await page.reload();
        await page.getByTestId("studio").waitFor();
        await expect(page.getByTestId("video-job")).toHaveCount(1);
        await shoot(page, `video-after-reload-${tag}`);
        await expect(page.getByTestId("video-job")).toHaveAttribute(
          "data-status",
          "completed",
          { timeout: 900_000 },
        );
        for (const th of ["light", "dark"]) {
          await page.evaluate(
            (c) => localStorage.setItem("yunshu.console.theme", c),
            th,
          );
          await page.reload();
          await page.getByTestId("studio").waitFor();
          await page.waitForTimeout(1500);
          for (const [vw, vh] of WIDTHS) {
            await page.setViewportSize({ width: vw, height: vh });
            await page.waitForTimeout(500);
            await shoot(page, `video-done-${th}-${vw}`);
          }
        }
      });
  }
