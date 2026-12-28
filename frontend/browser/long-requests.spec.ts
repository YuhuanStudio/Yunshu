import { expect, test, type Page } from "@playwright/test";

// A model whose requests take longer than the 60 s activity window (73 s prefill-only KLD captures,
// max_tokens 1): the window is empty, the ring still holds each measurement. The console must show the last
// measured value with its age, call prefill-only requests prefill only, and never say "nothing" next to a number.
type Json = Record<string, unknown>;
const ID = "org/long-prefill";
const NOW = () => Date.now() / 1000;

const status = (): Json => ({
  object: "yunshu.status",
  version: "fixture-1.0",
  state: "running",
  uptime_s: 5000,
  load_error: null,
  models: [
    {
      id: ID,
      kind: "llm",
      loaded: true,
      loading: false,
      pinned: false,
      size_gb: 8,
      memory: {
        weights_bytes: 8 * 2 ** 30,
        total_bytes: 9 * 2 ** 30,
        weights_estimated: false,
        apc_bytes: null,
        kv_bytes: null,
      },
      activity: {
        modality: "text",
        active: 0,
        window_s: 60,
        requests: 0,
        total_requests: 12,
        last_t: NOW() - 200,
        rates: { decode_tps: null, prefill_tps: null, ttft_p50_ms: null },
        by_modality: {},
        totals: {},
      },
    },
  ],
  memory: { active_gb: 9, cache_gb: 0, peak_gb: 9, total_gb: 128 },
  requests: { active: 0, queued: 0, prefill: 0, decode: 0, items: [] },
  last: null,
  throughput: {
    window_s: 60,
    requests: 0,
    prompt_tokens: 0,
    completion_tokens: 0,
    live_decode_tps: null,
    cold_prefill_tps: 111.9,
    window_decode_tps: null,
  },
});

const recent = (): Json => ({
  object: "list",
  count: 3,
  capacity: 512,
  dropped: 0,
  missed: 0,
  boot_id: "b",
  latest_seq: 3,
  data: [0, 1, 2].map((k) => ({
    request_id: `kld-${k}`,
    t: NOW() - 200 - k * 90,
    seq: 3 - k,
    model: ID,
    path: "/v1/chat/completions",
    status: 200,
    prompt_tokens: 8200,
    completion_tokens: 1,
    cached_tokens: 0,
    ttft_ms: 73000,
    prefill_tps: 111.9,
    decode_tps: null,
    offsets_ms: { done: 73100 },
  })),
});

async function install(page: Page) {
  await page.route("**/v1/**", (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path === "/v1/yunshu/status") return route.fulfill({ json: status() });
    if (path === "/v1/yunshu/requests/recent")
      return route.fulfill({ json: recent() });
    return route.fulfill({ status: 404, json: { detail: "fixture" } });
  });
  await page.addInitScript(() =>
    localStorage.setItem("yunshu.console.locale", "en"),
  );
}

test("the model page shows the last measured prefill with its age when the window is empty", async ({
  page,
}) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await install(page);
  await page.goto("/console/#/models/org%2Flong-prefill");
  const live = page.getByTestId("model-live");
  const prefill = page.getByTestId("stat-prefill_tps");
  await expect(prefill).toContainText("112");
  await expect(prefill).toContainText("tok/s");
  await expect(prefill).toContainText("ago");
  // the requests are prefill only: named, not a decode speed that went missing
  const rows = live.getByTestId("model-recent-row");
  await expect(rows).toHaveCount(3);
  await expect(rows.first()).toContainText("prefill only");
  await expect(rows.first()).toContainText("112 tok/s");
  await expect(rows.first()).toContainText("1m\u00a013s");
  await expect(rows.first()).not.toContainText("n/a");
});

test("the models list and the overview card carry the same prefill number as the engine, with its age", async ({
  page,
}) => {
  await install(page);
  await page.goto("/console/#/models");
  const cell = page.getByTestId("model-activity-cell");
  await expect(cell.getByTestId("rate-last-known").first()).toContainText(
    "Cold prefill 112 tok/s",
  );
  await expect(cell.first()).not.toContainText("No requests in 60 s");
  await page.goto("/console/#/overview");
  await expect(
    page.getByTestId("overview").getByTestId("rate-last-known").first(),
  ).toContainText("112 tok/s");
});
