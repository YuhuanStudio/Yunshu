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
          requests: {
            ...status.requests,
            active: 2,
            decode: 1,
            waiting: 1,
            items,
          },
          long_waits: [
            {
              kind: "request",
              id: "req_batch",
              label: "Qwen3.8-27B",
              waited_s: 4000,
              reason: "paused while requests are served",
            },
            ...[
              "waits for quantize-qwen",
              "swap grew 1.2 GiB",
              "needs 10.0 GiB, 2.0 GiB is free for background work",
              "needs 10.00 GiB, headroom 2.00 GiB (keeping 1.0 GiB free)",
              "needs 10.00 GiB, 2.00 GiB free; waiting up to 30 s for other programs",
              "host memory pressure is critical",
              "unknown reason",
            ].map((reason, i) => ({
              kind: "job",
              id: `job-${i}`,
              label: null,
              waited_s: 4000,
              reason,
            })),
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
