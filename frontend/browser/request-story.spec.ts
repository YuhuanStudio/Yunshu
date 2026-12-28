import { expect, test, type Page, type Route } from "@playwright/test";
import { mkdirSync } from "node:fs";

// One finished request in the exact shape the engine's ring sends (x_yunshu build_stats / record_done):
// stage latency, cache tier and reload, memory wait, MTP speculation with per-depth counts and copy drafts.
const ring = (i: number, extra: Record<string, unknown> = {}) => ({
  request_id: `story-req-0123456789abcdef-${i}`,
  t: 1_800_000_000 - i,
  path: "/v1/chat/completions",
  model: "org/qwen-mlx",
  status: 200,
  finish_reason: "stop",
  stream: true,
  t0_wall: 1_799_999_990 - i,
  offsets_ms: {
    arrive: 0,
    admit: 180,
    prefill_start: 210,
    first_token: 1450,
    last_token: 7450,
    done: 7470,
  },
  queue_wait_ms: 210,
  ttft_ms: 1450,
  prompt_tokens: 8200,
  cached_tokens: 7168,
  completion_tokens: 301,
  prefill_tps: 836,
  decode_tps: 50,
  cache: { tier: "ssd", reload_ms: 212.5, device: "P5Plus" },
  reasons: {
    cache: "hit",
    spec: null,
    queue: { reason: "memory", waited_ms: 130 },
  },
  speculative: {
    mode: "mtp",
    drafted: 600,
    accepted: 480,
    acceptance_rate: 0.8,
    rounds: 200,
    per_depth: [
      { position: 0, drafted: 200, accepted: 190, acceptance_rate: 0.95 },
      { position: 1, drafted: 200, accepted: 160, acceptance_rate: 0.8 },
      { position: 2, drafted: 200, accepted: 130, acceptance_rate: 0.65 },
    ],
    position_basis: "depth",
    copy: { rounds: 12, tokens: 70 },
  },
  turn_stages_ms: {
    standing: 0.4,
    vocab: 1.2,
    add: 205,
    lookup: 190,
    plan: 8,
    wait_first: 1210,
    emit: 0.3,
    other: 2.1,
    total: 1419,
  },
  itl_ms: { max: 412, p95: 24, n: 300 },
  cancelled: false,
  latency: {
    milestones_ms: {
      gateway_receive: 0,
      gateway_admit: 4,
      engine_submit: 20,
      engine_admit: 180,
      apc_start: 190,
      apc_end: 400,
      prefill_start: 410,
      prefill_end: 1380,
      first_decode: 1450,
      sse_first_flush: 1452,
    },
    durations_ms: {
      model_lease: null,
      gateway_admit: 4,
      engine_queue: 160,
      template_tokenize: null,
      apc_lookup_restore: 210,
      prefill: 970,
      first_decode: 70,
      sse_first_flush: 2,
    },
  },
  energy: { state: "unknown", reason: "telemetry disabled" },
  ...extra,
});

const json = (route: Route, body: unknown, status = 200) =>
  route.fulfill({
    status,
    contentType: "application/json",
    body: JSON.stringify(body),
  });

async function open(page: Page, rows: unknown[]) {
  await page.route("**/v1/**", (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path === "/v1/yunshu/requests/recent")
      return json(route, {
        object: "list",
        data: rows,
        count: rows.length,
        capacity: 512,
      });
    if (path === "/v1/yunshu/status")
      return json(route, {
        object: "yunshu.status",
        version: "fixture",
        state: "ready",
        uptime_s: 100,
        models: [],
        requests: { active: 0, queued: 0, prefill: 0, decode: 0, items: [] },
        last: null,
      });
    return json(route, { detail: "Not Found" }, 404);
  });
  await page.goto("/console/#/requests", { waitUntil: "domcontentloaded" });
}

const views = [
  ["desktop", { width: 1280, height: 2300 }],
  ["phone", { width: 390, height: 2900 }],
] as const;

for (const locale of ["en", "zh-TW"] as const)
  for (const scheme of ["light", "dark"] as const)
    for (const [view, viewport] of views)
      test(`request story ${locale} ${scheme} ${view}`, async ({
        browser,
      }, info) => {
        const ctx = await browser.newContext({
          locale,
          colorScheme: scheme,
          viewport,
        });
        const page = await ctx.newPage();
        const errors: string[] = [];
        page.on("pageerror", (e) => errors.push(e.message));
        await page.addInitScript(() => {
          (window as unknown as { __cls: number }).__cls = 0;
          new PerformanceObserver((l) => {
            for (const e of l.getEntries() as unknown as {
              hadRecentInput: boolean;
              value: number;
            }[])
              if (!e.hadRecentInput)
                (window as unknown as { __cls: number }).__cls += e.value;
          }).observe({ type: "layout-shift", buffered: true });
        });
        await open(page, [
          ring(1),
          ring(2, {
            speculative: null,
            turn_stages_ms: undefined,
            itl_ms: undefined,
            cache: { tier: "none", reload_ms: null },
            cached_tokens: 0,
            reasons: { cache: "no_reusable_prefix" },
          }),
        ]);
        await page
          .getByRole("button", { name: /^(Details|詳情)$/ })
          .first()
          .click();
        await expect(page.getByTestId("request-cache")).toBeVisible();
        await expect(page.getByTestId("request-speculation")).toBeVisible();
        await expect(page.getByTestId("spec-depth")).toHaveAttribute(
          "data-depths",
          "3",
        );
        await expect(page.getByTestId("request-pace")).toContainText(
          /20|20\.\d/,
        );
        await expect(page.getByTestId("request-itl")).toContainText(/412/);
        await expect(page.getByTestId("turn-stages")).toContainText(/1\.2\ss/);
        await expect(page.getByTestId("request-pace")).not.toContainText("NaN");
        // No horizontal page scroll at phone width.
        const wide = await page.evaluate(
          () =>
            document.documentElement.scrollWidth >
            document.documentElement.clientWidth,
        );
        expect(wide).toBe(false);
        await page.waitForTimeout(500);
        const dir = `evidence/req-story/fixture`;
        mkdirSync(dir, { recursive: true });
        await page.screenshot({
          path: `${dir}/${view}-${locale}-${scheme}-spec.png`,
        });
        // A plain request has no speculation block and no depth chart; the cache read says why.
        await page.keyboard.press("Escape");
        await page
          .getByRole("button", { name: /^(Details|詳情)$/ })
          .nth(1)
          .click();
        await expect(page.getByTestId("request-cache")).toBeVisible();
        await expect(page.getByTestId("request-speculation")).toHaveCount(0);
        await expect(page.getByTestId("turn-stages-none")).toBeVisible();
        await page.waitForTimeout(400);
        await page.screenshot({
          path: `${dir}/${view}-${locale}-${scheme}-plain.png`,
        });
        const cls = await page.evaluate(
          () => (window as unknown as { __cls: number }).__cls,
        );
        info.annotations.push({ type: "cls", description: String(cls) });
        expect(errors).toEqual([]);
        await ctx.close();
      });
