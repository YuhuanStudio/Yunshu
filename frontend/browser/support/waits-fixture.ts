import type { Page } from "@playwright/test";
import { status } from "./chat-fixture";

/** Background work, slower paths, a lease, and a text model with no speech helpers. */
export async function waitingEngine(page: Page) {
  await page.addInitScript(() =>
    localStorage.setItem("yunshu.console.url", location.origin),
  );
  const items = [
    {
      request_id: "req_person",
      model: "Qwen3.8-27B",
      class: "interactive",
      phase: "decode",
      elapsed_s: 3,
      completion_tokens: 120,
      tokens_per_second: 41,
    },
    {
      request_id: "req_batch",
      model: "Qwen3.8-27B",
      class: "background",
      phase: "queued",
      elapsed_s: 4000,
      queue_reason: "background",
    },
  ];
  await page.route("**/v1/**", (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path === "/v1/yunshu/status")
      return route.fulfill({
        json: {
          ...status,
          requests: { ...status.requests, active: 2, items },
          long_waits: [
            {
              kind: "request",
              id: "req_batch",
              label: "Qwen3.8-27B",
              waited_s: 4000,
              reason: "paused while requests are served",
            },
          ],
          fallbacks: { apc_full_restore: 3, spec_off_for_grammar: 1 },
        },
      });
    if (path === "/v1/yunshu/leases")
      return route.fulfill({
        json: {
          data: [
            {
              id: "1",
              label: "quantize-qwen",
              state: "granted",
              stopped: true,
              bytes: 2 ** 34,
              used_bytes: 2 ** 33,
            },
          ],
        },
      });
    return route.fulfill({ status: 404, json: { detail: "n/a" } });
  });
}
