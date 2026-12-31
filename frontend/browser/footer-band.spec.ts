import { expect, test } from "@playwright/test";
import { status } from "./support/chat-fixture";

const loaded = [
  "Qwen4-35B-A3B-Instruct-oQ4e-mtp-community",
  "Gemma-4-31B-it-oQ4e",
  "Qwen3.8-27B-oQ4e-mtp",
].map((id) => ({
  id,
  kind: "vlm",
  loaded: true,
  loading: false,
  pinned: false,
}));

for (const width of [1024, 1280, 1440, 1920])
  test(`the footer band is one row and inside the window at ${width}`, async ({
    page,
  }) => {
    await page.setViewportSize({ width, height: 900 });
    await page.addInitScript(() =>
      localStorage.setItem("yunshu.console.url", location.origin),
    );
    await page.route("**/v1/**", (route) => {
      const path = new URL(route.request().url()).pathname;
      if (path === "/v1/yunshu/status")
        return route.fulfill({
          json: {
            ...status,
            models: loaded,
            memory: {
              active_gb: 108.4,
              cache_gb: 1,
              peak_gb: 120,
              total_gb: 128,
            },
            requests: {
              active: 12,
              queued: 28,
              prefill: 0,
              decode: 0,
              items: [],
            },
            last: {
              request_id: "r",
              prompt_tokens: 100,
              completion_tokens: 10,
              cached_tokens: 0,
              prefill_tps: 500,
              decode_tps: 254,
              ttft_ms: 100,
              t: 1,
            },
          },
        });
      if (path === "/v1/yunshu/memory")
        return route.fulfill({
          json: {
            object: "yunshu.memory",
            total_gb: 128,
            mlx: { active_gb: 108, cache_gb: 2, peak_gb: 120, limit_gb: 96 },
            host: {
              pressure_level: "warn",
              swap_used_gb: 12.4,
              available_gb: 6,
            },
            owners: [],
          },
        });
      return route.fulfill({ status: 404, json: {} });
    });
    await page.goto("/console/#/overview");
    await expect(page.getByTestId("footer-trigger")).toBeAttached();
    await page.waitForTimeout(1500);
    const boxes = await page
      .locator(
        '[data-testid="status-band"] li:visible, [data-testid="status-band"] ul > *:visible',
      )
      .evaluateAll((els) => els.map((e) => e.getBoundingClientRect().toJSON()));
    expect(boxes.length).toBeGreaterThan(2);
    // a reading's figure takes the colour of its state (memory over its limit here), and each island has an outline
    const inks = await page
      .locator('[data-testid="status-band"] li:visible .font-mono > span')
      .evaluateAll((els) => els.map((e) => getComputedStyle(e).color));
    expect(new Set(inks).size, inks.join(" ")).toBeGreaterThan(1);
    // (the outline is drawn inside, so that the pill keeps its size: in the island's own line colour)
    expect(
      await page
        .locator('[data-testid="status-band"] li:visible [data-island-capsule]')
        .first()
        .evaluate((e) => getComputedStyle(e).boxShadow),
    ).toMatch(/rgb\(228, 228, 231\).* 0px 0px 0px 1px inset/);
    expect(new Set(boxes.map((b) => Math.round(b.top))).size).toBe(1);
    expect(Math.max(...boxes.map((b) => b.right))).toBeLessThanOrEqual(width);
  });
