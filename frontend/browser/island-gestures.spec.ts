import { devices, expect, test, type Page } from "@playwright/test";

test.use({
  ...devices["iPhone 15 Pro"],
  viewport: { width: 402, height: 874 },
});

const status = {
  object: "yunshu.status",
  version: "fixture-1.0",
  state: "ready",
  uptime_s: 100,
  load_error: null,
  models: [
    {
      id: "Qwen-VL",
      kind: "vlm",
      loaded: true,
      loading: false,
      pinned: false,
      size_gb: 16,
    },
  ],
  memory: { active_gb: 12, cache_gb: 2, peak_gb: 14, total_gb: 64 },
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
};

async function open(page: Page) {
  await page.addInitScript(() =>
    localStorage.setItem("yunshu.console.url", location.origin),
  );
  await page.route("**/v1/**", (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path === "/v1/yunshu/status") return route.fulfill({ json: status });
    return route.fulfill({ status: 404, json: { detail: "Not Found" } });
  });
  await page.goto("/console/#/overview", { waitUntil: "domcontentloaded" });
  await page.getByTestId("footer-compact").click();
  await expect(page.getByRole("dialog", { name: "引擎狀態" })).toBeVisible();
}

/** The animation frame after a page's container mounts is when App's startAtTop resets the scroller once more: let it pass. */
const afterMountFrame = (page: Page) =>
  page.evaluate(
    () =>
      new Promise((r) =>
        requestAnimationFrame(() => requestAnimationFrame(() => r(null))),
      ),
  );

/** Dispatch a cancelable touchmove on `selector` and report whether the page may still react to it. */
const touchMoveIsPrevented = (page: Page, selector: string) =>
  page.evaluate((sel) => {
    const el = document.querySelector(sel)!;
    // Desktop WebKit has no Touch constructor; the guard listens for the event name, so a plain event does.
    const ev = new Event("touchmove", { cancelable: true, bubbles: true });
    el.dispatchEvent(ev);
    return ev.defaultPrevented;
  }, selector);

test("the document never rubber-bands or pulls to refresh", async ({
  page,
}) => {
  await open(page);
  const behavior = await page.evaluate(
    () => getComputedStyle(document.documentElement).overscrollBehaviorY,
  );
  expect(behavior).toBe("none");
});

test("a drag on the panel's grip or header, or on the scrim, cannot move the page", async ({
  page,
}) => {
  await open(page);
  expect(
    await touchMoveIsPrevented(
      page,
      '[data-yunui="status-island"] [data-island-drag]',
    ),
  ).toBe(true);
  expect(
    await touchMoveIsPrevented(page, '[data-yunui="status-island-scrim"]'),
  ).toBe(true);
});

test("the page scroller keeps its position and the body is pinned while the panel is open", async ({
  page,
}) => {
  await page.addInitScript(() =>
    localStorage.setItem("yunshu.console.url", location.origin),
  );
  await page.route("**/v1/**", (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path === "/v1/yunshu/status") return route.fulfill({ json: status });
    return route.fulfill({ status: 404, json: { detail: "Not Found" } });
  });
  await page.goto("/console/#/overview", { waitUntil: "domcontentloaded" });
  const scroller = page.getByTestId("page-scroll");
  // The page must be settled before it is scrolled: a new page starts at its top (App's startAtTop sets scrollTop = 0 when the page's
  // container mounts and again one animation frame later), and the overview mounts its loaded content after the first status arrives.
  await expect(page.getByTestId("health-verdict")).toHaveAttribute(
    "data-level",
    "ok",
  );
  await expect(page.getByTestId("overview-stats")).toBeVisible();
  await expect
    .poll(() => scroller.evaluate((e) => e.scrollHeight - e.clientHeight))
    .toBeGreaterThan(300);
  await afterMountFrame(page);
  await scroller.evaluate((e) => {
    e.scrollTop = 300;
  });
  const before = await scroller.evaluate((e) => e.scrollTop);
  expect(before).toBe(300);
  await page.getByTestId("footer-compact").click();
  await expect(page.getByRole("dialog", { name: "引擎狀態" })).toBeVisible();
  expect(await page.evaluate(() => document.body.style.position)).toBe("fixed");
  await page.evaluate(() => {
    const el = document.querySelector('[data-yunui="status-island-scrim"]')!;
    el.dispatchEvent(
      new Event("touchmove", { cancelable: true, bubbles: true }),
    );
  });
  expect(await scroller.evaluate((e) => e.scrollTop)).toBe(before);
  await page.keyboard.press("Escape");
  await expect(page.getByRole("dialog", { name: "引擎狀態" })).toBeHidden();
  expect(await page.evaluate(() => document.body.style.position)).toBe("");
  expect(await scroller.evaluate((e) => e.scrollTop)).toBe(before);
});

test("the panel's own scroll area contains its overscroll", async ({
  page,
}) => {
  await open(page);
  const contain = await page.evaluate(() => {
    const el = document.querySelector(
      '[data-yunui="status-island"] [data-yunui="scroll-fade"]',
    )!;
    return getComputedStyle(el).overscrollBehaviorY;
  });
  expect(contain).toBe("contain");
});

test("a new page opens at its top, not at the previous page's scroll offset", async ({
  page,
}) => {
  await page.addInitScript(() =>
    localStorage.setItem("yunshu.console.url", location.origin),
  );
  await page.route("**/v1/**", (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path === "/v1/yunshu/status") return route.fulfill({ json: status });
    return route.fulfill({ status: 404, json: { detail: "Not Found" } });
  });
  await page.goto("/console/#/overview", { waitUntil: "domcontentloaded" });
  const scroller = page.getByTestId("page-scroll");
  await expect(page.getByTestId("overview")).toBeVisible();
  await expect(page.getByTestId("overview-stats")).toBeVisible();
  await afterMountFrame(page);
  await scroller.evaluate((e) => {
    e.style.minHeight = "0";
    const filler = document.createElement("div");
    filler.style.height = "3000px";
    filler.dataset.filler = "1";
    e.appendChild(filler);
    e.scrollTop = 800;
  });
  expect(await scroller.evaluate((e) => e.scrollTop)).toBeGreaterThan(500);
  await page.evaluate(() => {
    location.hash = "#/diagnostics";
  });
  await expect(
    page.getByRole("heading", { level: 1, name: "引擎診斷" }),
  ).toBeVisible();
  // The filler is still there, so a clamped offset cannot hide the bug: the page itself must have reset it.
  await expect.poll(() => scroller.evaluate((e) => e.scrollTop)).toBe(0);
});

test("a person who scrolls the moment a page appears is not pulled back to the top", async ({
  page,
}) => {
  await page.addInitScript(() =>
    localStorage.setItem("yunshu.console.url", location.origin),
  );
  await page.route("**/v1/**", (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path === "/v1/yunshu/status") return route.fulfill({ json: status });
    return route.fulfill({ status: 404, json: { detail: "Not Found" } });
  });
  await page.goto("/console/#/overview", { waitUntil: "domcontentloaded" });
  const scroller = page.getByTestId("page-scroll");
  await expect(page.getByTestId("overview-stats")).toBeVisible();
  await afterMountFrame(page);
  // Go to another page and, in the same task the new page's container mounts (before the frame startAtTop resets in), scroll the way a
  // trackpad flick would: a wheel event and the offset it causes. startAtTop must leave that alone.
  const kept = await page.evaluate(
    () =>
      new Promise<number[]>((resolve) => {
        const sc = document.querySelector<HTMLElement>(
          '[data-testid="page-scroll"]',
        )!;
        const filler = document.createElement("div");
        filler.style.height = "3000px";
        sc.appendChild(filler);
        const seen: number[] = [];
        const observer = new MutationObserver(() => {
          const wrap = document.querySelector("[data-page-wrap]");
          if (!wrap || !wrap.querySelector('[data-testid="diagnostics"]'))
            return;
          observer.disconnect();
          sc.dispatchEvent(
            new WheelEvent("wheel", { deltaY: 200, bubbles: true }),
          );
          sc.scrollTop = 200;
          let frames = 0;
          const tick = () => {
            seen.push(sc.scrollTop);
            if (++frames < 4) requestAnimationFrame(tick);
            else resolve(seen);
          };
          requestAnimationFrame(tick);
        });
        observer.observe(document.body, { childList: true, subtree: true });
        location.hash = "#/diagnostics";
      }),
  );
  expect(kept.length).toBe(4);
  for (const top of kept) expect(top, `offsets ${kept}`).toBe(200);
  expect(await scroller.evaluate((e) => e.scrollTop)).toBe(200);
});
