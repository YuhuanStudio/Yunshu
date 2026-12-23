import { expect, test } from "@playwright/test";
import { emptyMachine } from "./support/first-run-fixture";

test("with no model on disk the overview offers one to download", async ({
  page,
}) => {
  const seen = await emptyMachine(page);
  await page.goto("/console/#/overview");
  const list = page.getByTestId("starter-models");
  await expect(list.locator("li").first()).toContainText("Qwen3.5-9B");
  await list
    .getByRole("button", { name: /mlx-community\/Qwen3\.5-9B/ })
    .click();
  await expect(page).toHaveURL(/#\/downloads/);
  expect(seen.downloads).toEqual(["mlx-community/Qwen3.5-9B-MLX-4bit"]);
});

test("a typed repository says whether it fits, and one that does not asks first", async ({
  page,
}) => {
  const seen = await emptyMachine(page);
  await page.goto("/console/#/downloads");
  const repo = page.locator("#dl-repo");
  await repo.fill("mlx-community/Small-4bit");
  const fit = page.getByTestId("download-fit");
  await expect(fit.locator("[data-verdict=fits]")).toBeVisible();

  await repo.fill("mlx-community/Huge-4bit");
  await page.locator("#dl-patterns").fill("*.safetensors, *.json");
  // pressed before the debounce has asked: the submit asks itself
  await page.getByRole("button", { name: "開始下載" }).click();
  const dialog = page.getByRole("dialog");
  await expect(dialog).toContainText("超出這台 Mac 的容量");
  expect(seen.downloads).toEqual([]);
  expect(seen.fit.at(-1)).toContain("allow_patterns=*.json");
  await dialog.getByRole("button", { name: "仍要下載" }).click();
  await expect.poll(() => seen.downloads).toEqual(["mlx-community/Huge-4bit"]);
});
