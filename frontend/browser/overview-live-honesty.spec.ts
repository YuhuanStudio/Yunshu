import { expect, test, type Route } from "@playwright/test";

// Under agent load the Overview showed the client's model alias ("m"), a truncated prefill sentence, and
// divider lines for empty placeholder slots under the one real request.

function status(sample: number, alias: string) {
  return {
    object: "yunshu.status",
    version: "fixture-1.0",
    state: "ready",
    uptime_s: 3_600 + sample,
    load_error: null,
    models: [
      {
        id: "Qwen3.8-27B-oQ4e-mtp",
        type: "text",
        kind: "llm",
        loaded: true,
        loading: false,
        pinned: true,
        size_gb: 8,
        expires_in_s: null,
      },
    ],
    memory: {
      active_gb: 12,
      cache_gb: 2,
      peak_gb: 14,
      total_gb: 64,
      pressure: 0.2,
    },
    requests: {
      active: 1,
      queued: 0,
      prefill: 0,
      decode: 1,
      items: [
        {
          request_id: "req_live_decode_0001",
          phase: "decode",
          model: "Qwen3.8-27B-oQ4e-mtp",
          model_alias: alias,
          elapsed_s: 10 + sample,
          completion_tokens: 100 * sample,
          tokens_per_second: 40,
          offsets_ms: { arrive: 0, admit: 10, first_token: 200 },
        },
      ],
    },
    last: {
      request_id: "req_done_1",
      prompt_tokens: 1000,
      completion_tokens: 50,
      cached_tokens: 1000,
      prefill_tps: 5000,
      decode_tps: 40,
      ttft_ms: 200,
      t: Date.now() / 1000 - 5,
    },
    throughput: {
      window_s: 60,
      requests: 1,
      prompt_tokens: 1000,
      completion_tokens: 50,
      live_decode_tps: 40,
      cold_prefill_tps: 800,
      window_decode_tps: 35,
    },
  };
}

test("one live request: served model name, short prefill state, no fake rows", async ({
  page,
}) => {
  let n = 0;
  const json = (route: Route, body: unknown) =>
    route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify(body),
    });
  await page.route("**/v1/**", async (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path === "/v1/yunshu/status") return json(route, status(++n, "m"));
    return route.fulfill({
      status: 404,
      contentType: "application/json",
      body: "{}",
    });
  });
  await page.goto("/console/#/overview", { waitUntil: "domcontentloaded" });
  const list = page.locator("[data-live-list]");
  await expect(list).toContainText("req_live_decode");
  await expect(list).toContainText("Qwen3.8-27B-oQ4e-mtp");
  await expect(list).not.toContainText(/·\s*m\b/);
  // Prefill card: a short state, not a sentence the card cuts off.
  const label = page.getByTestId("speed-prefill-label");
  await expect(label).toBeVisible();
  const clipped = await label.evaluate(
    (el) =>
      el.scrollWidth > el.clientWidth + 1 ||
      (el.parentElement
        ? el.parentElement.scrollWidth > el.parentElement.clientWidth + 1
        : false),
  );
  expect(clipped).toBe(false);
  // Empty slots keep their height but draw no divider lines.
  const lines = await list.locator("> li").evaluateAll((els) =>
    els.map((el) => ({
      hidden: el.getAttribute("aria-hidden") === "true",
      border: parseFloat(getComputedStyle(el).borderBottomWidth),
    })),
  );
  expect(lines.some((l) => l.hidden)).toBe(true);
  for (const l of lines) expect(l.border).toBe(0);
});

test("a running request keeps its queue and prefill durations; a waiting one says where it is", async ({
  page,
}) => {
  const json = (route: Route, body: unknown) =>
    route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify(body),
    });
  await page.route("**/v1/**", async (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path === "/v1/yunshu/status") {
      const base = status(1, "m");
      base.requests.items = [
        {
          ...base.requests.items[0],
          prompt_tokens: 10000,
          cached_tokens: 9200,
          offsets_ms: { arrive: 0, admit: 40, first_token: 460 },
        } as never,
        {
          request_id: "req_waiting_0002",
          phase: "queued",
          model: "Qwen3.8-27B-oQ4e-mtp",
          elapsed_s: 3,
          queue_position: 1,
        } as never,
      ];
      base.requests.active = 2;
      base.requests.queued = 1;
      return json(route, base);
    }
    return route.fulfill({
      status: 404,
      contentType: "application/json",
      body: "{}",
    });
  });
  await page.goto("/console/#/overview", { waitUntil: "domcontentloaded" });
  const list = page.locator("[data-live-list]");
  await expect(list).toContainText("排隊 40 ms · 預填 420 ms");
  await expect(list).toContainText("快取 92%");
  await expect(list).toContainText("前面還有 1 個");
});

for (const width of [1440, 390]) {
  test(`cancel a live request at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 });
    let cancelled = "";
    await page.route("**/v1/**", async (route) => {
      const path = new URL(route.request().url()).pathname;
      if (path === "/v1/yunshu/status")
        return route.fulfill({ json: status(1, "m") });
      if (route.request().method() === "DELETE") {
        cancelled = path;
        return route.fulfill({ json: { status: "cancelled" } });
      }
      return route.fulfill({ status: 404, json: {} });
    });
    await page.goto("/console/#/overview", { waitUntil: "domcontentloaded" });
    const button = page
      .locator("[data-live-list]")
      .getByRole("button", { name: "取消" });
    await expect(button).toBeVisible();
    const box = await button.boundingBox();
    expect(box && box.x + box.width).toBeLessThanOrEqual(width);
    if (process.env.OVERVIEW_SHOTS)
      await page.screenshot({
        path: `${process.env.OVERVIEW_SHOTS}/overview-${width}.png`,
      });
    await button.click();
    await expect
      .poll(() => cancelled)
      .toBe("/v1/requests/req_live_decode_0001");
  });
}

test("requests of other keys: the count is not contradicted by 'none in progress'", async ({
  page,
}) => {
  await page.route("**/v1/**", (route: Route) => {
    if (new URL(route.request().url()).pathname !== "/v1/yunshu/status")
      return route.fulfill({ status: 404, json: {} });
    const s = status(1, "m");
    return route.fulfill({
      json: { ...s, requests: { ...s.requests, items: [] } },
    });
  });
  for (const at of ["overview", "requests"]) {
    await page.goto(`/console/#/${at}`, { waitUntil: "domcontentloaded" });
    await expect(page.getByText("屬於其他金鑰")).toBeVisible();
    await expect(page.getByText("沒有進行中的請求")).toHaveCount(0);
  }
});
