import { noticeOf } from "./support/notices";
import { expect, test, type Page } from "@playwright/test";

/**
 * The shell's floating layers: the top bar's pills float over the page (the page pads past them and scrolls under
 * them), every alert is YunUI's own Banner floating over the page without taking space, and the bell groups repeats. With OVERLAY_SHOTS=<dir>
 * the same scenes are saved as screenshots (the before/after evidence for the slice).
 */
type Json = Record<string, unknown>;
const GiB = 2 ** 30;
const model = (id: string, kind: string, rates: Json, mem: number): Json => ({
  id,
  kind,
  loaded: true,
  loading: false,
  pinned: false,
  size_gb: mem,
  memory: {
    weights_bytes: mem * GiB,
    total_bytes: mem * GiB,
    weights_estimated: false,
    apc_bytes: null,
    kv_bytes: null,
  },
  activity: {
    modality: "text",
    active: 0,
    window_s: 60,
    requests: 4,
    total_requests: 40,
    last_t: 1,
    rates,
    by_modality: {},
    totals: {},
  },
});
const MODELS = [
  model(
    "org/llm-small",
    "llm",
    { decode_tps: 88.5, prefill_tps: 1200, ttft_p50_ms: 95 },
    1.7,
  ),
  model(
    "org/vlm-small",
    "vlm",
    { decode_tps: 51, prefill_tps: 640, ttft_p50_ms: 310 },
    3.3,
  ),
];
const status = (extra: Json = {}): Json => ({
  object: "yunshu.status",
  version: "fixture-1.0",
  state: "running",
  uptime_s: 500,
  load_error: null,
  console_process: true,
  models: MODELS,
  memory: { active_gb: 13, cache_gb: 1, peak_gb: 14, total_gb: 128 },
  requests: { active: 0, queued: 0, prefill: 0, decode: 0, items: [] },
  last: null,
  throughput: {
    window_s: 60,
    requests: 6,
    prompt_tokens: 1,
    completion_tokens: 1,
    live_decode_tps: 60,
    cold_prefill_tps: 800,
    window_decode_tps: 48,
  },
  ...extra,
});
const WATCH = [
  "Footprint growth exceeds 1 GiB/h over the last 15–30 minutes",
  "Request error rate is at least 5% over the last minute",
];

async function install(
  page: Page,
  opts: {
    alerts?: string[];
    loadError?: string;
    notifications?: Json[];
    dark?: boolean;
  } = {},
) {
  await page.route("**/v1/**", (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path === "/v1/yunshu/status")
      return route.fulfill({
        json: status({ load_error: opts.loadError ?? null }),
      });
    if (path === "/v1/yunshu/console")
      return route.fulfill({
        json: {
          object: "yunshu.console",
          recording: true,
          up: true,
          since: Date.now() - 1e5,
          watch: { alerts: opts.alerts ?? [] },
          outages: null,
        },
      });
    return route.fulfill({ status: 404, json: { detail: "fixture" } });
  });
  await page.addInitScript(
    ([notifications, dark]) => {
      localStorage.setItem("yunshu.console.locale", "en");
      localStorage.setItem("yunshu.console.theme", dark ? "dark" : "light");
      if (notifications)
        sessionStorage.setItem(
          `yunshu.console.notifications:${location.origin}`,
          JSON.stringify(notifications),
        );
    },
    [opts.notifications ?? null, opts.dark ?? false] as const,
  );
}
const shot = async (page: Page, name: string) => {
  const dir = process.env.OVERLAY_SHOTS;
  if (dir) await page.screenshot({ path: `${dir}/${name}.png` });
};
const now = Date.now();
const repeats = (
  kind: string,
  key: string,
  n: number,
  vars: Json,
  unread = true,
): Json[] =>
  Array.from({ length: n }, (_, i) => ({
    id: `${kind}:${key}:${now - i * 600_000}`,
    kind,
    tone: kind.startsWith("model.failed") ? "error" : "warn",
    at: now - i * 600_000,
    vars,
    read: !unread,
  }));

test("the top bar's pills float over the page: nothing is hidden at rest and content passes under them", async ({
  page,
}) => {
  await page.setViewportSize({ width: 1440, height: 700 });
  await install(page);
  await page.goto("/console/#/overview");
  await expect(page.getByTestId("docs-link")).toBeVisible();
  const scroller = page.getByTestId("page-scroll");
  const geometry = () =>
    page.evaluate(() => {
      const rects = [...document.querySelectorAll("header > *")]
        .map((e) => e.getBoundingClientRect())
        .filter((r) => r.width > 0);
      const first = document
        .querySelector("[data-page-wrap]")!
        .getBoundingClientRect();
      return {
        barBottom: Math.max(...rects.map((r) => r.bottom)),
        barTop: Math.min(...rects.map((r) => r.top)),
        contentTop: first.top,
        position: getComputedStyle(document.querySelector("header")!).position,
      };
    });
  await page.waitForTimeout(600); // past the page fade-in
  const rest = await geometry();
  expect(rest.position).toBe("absolute");
  expect(
    rest.contentTop,
    "content starts below the pills at rest",
  ).toBeGreaterThanOrEqual(rest.barBottom);
  await shot(page, "bar-rest-1440");
  await scroller.evaluate((el) => (el.scrollTop = 300));
  await page.waitForTimeout(150);
  const scrolled = await geometry();
  expect(scrolled.barTop, "the pills do not move").toBe(rest.barTop);
  expect(scrolled.contentTop, "content moved up under the pills").toBeLessThan(
    scrolled.barBottom,
  );
  // each pill has its own opaque surface, so scrolled content never shows through it
  const surfaces = await page.evaluate(() =>
    [
      ...document.querySelectorAll(
        "header > span, header > div:not([role=toolbar]) > div, header [data-toolbar-capsule]",
      ),
    ].map((e) => getComputedStyle(e).backgroundColor),
  );
  expect(surfaces.length).toBeGreaterThan(0);
  for (const c of surfaces)
    expect(c, "an opaque surface").not.toMatch(/rgba\(.*, 0\)|transparent/);
  await shot(page, "bar-scrolled-1440");
});

test("alerts float: they take no page space and each says what, why and what to do", async ({
  page,
}) => {
  await page.setViewportSize({ width: 1440, height: 800 });
  await install(page, {
    alerts: WATCH,
    loadError: "Out of memory loading org/big-model",
  });
  await page.goto("/console/#/overview");
  const alerts = noticeOf(page, "watch-alert");
  const stack = page.locator('[data-yunui="notice-stack"]');
  // one notice on top; the others fold behind it, so a screen is never covered
  await expect(stack.locator("li")).toHaveCount(1);
  const more = stack.getByRole("button", { name: "Show 2 more alerts" });
  await expect(more).toBeVisible();
  // the most urgent is on top (a failed load and the watches are all warnings: the load leads)
  await expect(noticeOf(page, "load-error")).toContainText(
    "Out of memory loading org/big-model",
  );
  // it takes its own room under the page: nothing of the page is behind it
  const room = await page.evaluate(() => {
    const scroller = document.querySelector("[data-testid=page-scroll]")!;
    const said = document.querySelector("[data-yunui=notice-stack]")!;
    return [
      scroller.getBoundingClientRect().bottom,
      said.getBoundingClientRect().top,
    ];
  });
  expect(room[0]).toBeLessThanOrEqual(room[1]);
  const top = () =>
    page.evaluate(
      () =>
        document.querySelector("[data-page-wrap]")!.getBoundingClientRect().top,
    );
  await page.waitForTimeout(600); // past the page fade-in
  const withAlerts = await top();
  await shot(page, "alerts-1440");
  await more.click();
  await expect(stack.locator("li")).toHaveCount(3);
  await expect(alerts).toHaveCount(2);
  await expect(alerts.first()).toContainText("Engine memory is growing");
  await expect(alerts.first()).toContainText("Caches grow on purpose");
  await expect(
    alerts.first().getByRole("button", { name: "Open diagnostics" }),
  ).toBeVisible();
  await shot(page, "alerts-all-1440");
  await alerts
    .first()
    .getByRole("button", { name: /dismiss/i })
    .click();
  await expect(alerts).toHaveCount(1);
  await expect(stack.locator("li")).toHaveCount(2);
  expect(await top(), "dismissing an alert moves nothing above it").toBe(
    withAlerts,
  );
});

test("a phone gets the same floating layer, readable at 390 px", async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 800 });
  await install(page, { alerts: WATCH.slice(0, 1) });
  await page.goto("/console/#/overview");
  const alert = noticeOf(page, "watch-alert");
  await expect(alert).toBeVisible();
  const box = await alert.boundingBox();
  expect(box!.x).toBeGreaterThanOrEqual(0);
  expect(box!.x + box!.width).toBeLessThanOrEqual(390);
  // YunUI's Banner hides its description on a phone: the title and the action are what stays readable
  await expect(alert).toContainText("Engine memory is growing");
  await expect(
    alert.getByRole("button", { name: "Open diagnostics" }),
  ).toBeVisible();
  await shot(page, "alerts-390");
});

test("the bell groups repeats: one row with a count, one unread, marked read on selection", async ({
  page,
}) => {
  await page.setViewportSize({ width: 1440, height: 800 });
  const list = [
    ...repeats("memory.warn", "mem", 6, { pct: 91 }),
    ...repeats(
      "model.loaded",
      "org/llm-small",
      3,
      { model: "llm-small" },
      false,
    ),
    ...repeats("engine.offline", "off", 2, {}),
  ].sort((a, b) => (b.at as number) - (a.at as number));
  await install(page, { notifications: list });
  await page.goto("/console/#/overview");
  const badge = page.locator('[data-testid="bell"] button > span');
  await expect(
    badge,
    "three groups with something unread, not eleven events",
  ).toHaveText("2");
  await page.getByRole("button", { name: /Notifications/ }).click();
  const panel = page
    .getByRole("dialog")
    .or(page.locator("[data-radix-popper-content-wrapper]"));
  await expect(panel.getByText("×6")).toBeVisible();
  await expect(panel.getByText("×3")).toBeVisible();
  await expect(panel.getByText("Memory pressure is high")).toHaveCount(1);
  await shot(page, "bell-1440");
  await panel.getByRole("button", { name: "Mark all read" }).click();
  await page.keyboard.press("Escape");
  await expect(badge).toBeHidden();
});

test("shots: dark and phone scenes", async ({ page }) => {
  test.skip(!process.env.OVERLAY_SHOTS, "screenshots only with OVERLAY_SHOTS");
  const list = [
    ...repeats("memory.warn", "mem", 4, { pct: 91 }),
    ...repeats(
      "model.loaded",
      "org/llm-small",
      2,
      { model: "llm-small" },
      false,
    ),
  ].sort((a, b) => (b.at as number) - (a.at as number));
  await install(page, {
    alerts: WATCH,
    loadError: "Out of memory loading org/big-model",
    notifications: list,
    dark: true,
  });
  await page.setViewportSize({ width: 1440, height: 800 });
  await page.goto("/console/#/overview");
  await page.waitForTimeout(800);
  await shot(page, "alerts-dark-1440");
  await page.getByRole("button", { name: /Notifications/ }).click();
  await page.waitForTimeout(300);
  await shot(page, "bell-dark-1440");
  await page.keyboard.press("Escape");
  await page.setViewportSize({ width: 390, height: 800 });
  await page.waitForTimeout(500);
  await shot(page, "phone-390");
  await page.getByTestId("page-scroll").evaluate((el) => (el.scrollTop = 260));
  await page.waitForTimeout(200);
  await shot(page, "phone-scrolled-390");
});
