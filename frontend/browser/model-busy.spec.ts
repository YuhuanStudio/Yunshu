import { expect, test } from "@playwright/test";
import { busyEngine } from "./support/busy-fixture";

test("unloading a busy model can wait for the answer to end", async ({
  page,
}) => {
  const state = await busyEngine(page);
  await page.goto("/console/#/models?action=unload&model=Qwen3.8-27B");
  const dialog = page.getByRole("dialog");
  await dialog.getByRole("button", { name: "完成後再卸載" }).click();
  await expect(dialog.getByTestId("drain-waiting")).toBeVisible();
  expect(state.log).toEqual([]);
  state.running = false;
  await expect
    .poll(() => state.log)
    .toEqual(["POST /v1/models/unload/Qwen3.8-27B"]);
});

test("a load that unloads a busy model says so and can stop it", async ({
  page,
}) => {
  const state = await busyEngine(page);
  await page.goto("/console/#/models?model=Qwen3.5-9B");
  await page.goto("/console/#/models/Qwen3.5-9B");
  await page.getByRole("button", { name: "載入", exact: true }).first().click();
  const dialog = page.getByRole("dialog");
  await expect(dialog.getByTestId("load-running")).toBeVisible();
  await dialog.getByRole("button", { name: "中斷並載入" }).click();
  await expect
    .poll(() => state.log)
    .toEqual(["DELETE /v1/requests/req_busy", "POST /v1/models/load"]);
});
