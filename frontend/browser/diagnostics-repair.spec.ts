import { expect, test } from "@playwright/test";
import { installTables, json } from "./support/tables-fixture";

test("a failed model reload requires confirmation", async ({ page }) => {
  await installTables(page.context());
  let reloads = 0;
  await page.route("**/v1/yunshu/status", (route) =>
    route.fulfill(
      json({
        object: "yunshu.status",
        version: "test",
        state: "ready",
        uptime_s: 1,
        load_error: null,
        models: [
          {
            id: "broken",
            kind: "llm",
            loaded: false,
            loading: false,
            pinned: false,
            error: "failed",
          },
        ],
        memory: {},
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
      }),
    ),
  );
  await page.route("**/v1/yunshu/models/broken/reload", (route) => {
    reloads++;
    return route.fulfill(json({}));
  });
  await page.goto("/console/#/diagnostics");
  await page.getByRole("button", { name: /重新載入模型.*broken/ }).click();
  expect(reloads).toBe(0);
  await page
    .getByRole("dialog")
    .getByRole("button", { name: "重新載入模型" })
    .click();
  await expect.poll(() => reloads).toBe(1);
});
