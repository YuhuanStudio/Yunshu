import type { Page } from "@playwright/test";

/**
 * An unreachable engine under `--engine auto` is routine (restart, switch, measurement pause): every page
 * reads it as waiting, never as a health fault. The console's own routes answer; the engine routes 502.
 */
export async function away(page: Page, list: Record<string, unknown>) {
  const engines = {
    object: "yunshu.console.engines",
    mode: "auto",
    selected: null,
    pinned: null,
    waiting: true,
    data: [],
    ...list,
  };
  await page.route("**/v1/yunshu/console/engines", (r) =>
    r.fulfill({ json: engines }),
  );
  await page.route("**/console/api/engines", (r) =>
    r.fulfill({ json: engines }),
  );
  await page.route("**/v1/yunshu/console", (r) =>
    r.fulfill({
      json: {
        object: "yunshu.console",
        recording: true,
        up: false,
        since: (Date.now() - 5_000) / 1000,
        outages: { count: 3, median_down_s: 25 },
      },
    }),
  );
  await page.route(/\/v1\/(?!yunshu\/console).*/, (r) =>
    r.fulfill({
      status: 502,
      json: {
        error: { message: "engine_unreachable", code: "engine_unreachable" },
      },
    }),
  );
  await page.route("**/health", (r) => r.fulfill({ status: 502, body: "" }));
}
