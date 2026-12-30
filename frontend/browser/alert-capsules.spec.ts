import { expect, test, type Locator, type Page } from "@playwright/test";
import { mkdirSync } from "node:fs";
import { away } from "./support/away";

/**
 * Every shell alert is one capsule: the status band's own StatusPill shape, one line, the same height, the first one on the island row.
 * This drives every state the alert layer can be in, at 1440 and 390 px in light and dark, and asserts the shape of each.
 * With ALERT_SHOTS=<dir> the same scenes are saved as screenshots plus a zoomed crop of the bottom row (the evidence for the slice);
 * with ALERT_BEFORE=1 the shape assertions are skipped, so the same scenes can be captured on a build that has not got capsules yet.
 */
type Json = Record<string, unknown>;
const GiB = 2 ** 30;
const SHOTS = process.env.ALERT_SHOTS;
const BEFORE = process.env.ALERT_BEFORE === "1";
if (SHOTS) mkdirSync(SHOTS, { recursive: true });

const model = (id: string, loaded: boolean, mem: number): Json => ({
  id,
  type: "text",
  kind: "llm",
  loaded,
  loading: false,
  pinned: false,
  size_gb: mem,
  ...(loaded
    ? {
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
          rates: { decode_tps: 88.5, prefill_tps: 1200, ttft_p50_ms: 95 },
          by_modality: {},
          totals: {},
        },
      }
    : {}),
});
const WATCH = [
  "Footprint growth exceeds 1 GiB/h over the last 15–30 minutes",
  "Request error rate is at least 5% over the last minute",
];

interface World {
  /** the status request never answers (first connection) */
  hang: boolean;
  /** the engine is unreachable */
  fail: boolean;
  /** every request must carry `Bearer secret` */
  needToken: boolean;
  loadError: string | null;
  alerts: string[];
  /** what POST /v1/models/load does: wait for `release`, answer, or fail */
  load: "hold" | "ok" | "fail";
  release: (() => void) | null;
}
const world = (over: Partial<World> = {}): World => ({
  hang: false,
  fail: false,
  needToken: false,
  loadError: null,
  alerts: [],
  load: "ok",
  release: null,
  ...over,
});

async function install(page: Page, w: World, dark: boolean) {
  await page.addInitScript(
    ([d]) => {
      localStorage.setItem("yunshu.console.url", location.origin);
      localStorage.setItem("yunshu.console.theme", d ? "dark" : "light");
    },
    [dark] as const,
  );
  await page.route("**/v1/**", async (route) => {
    const req = route.request();
    const path = new URL(req.url()).pathname;
    if (w.hang) return new Promise(() => undefined);
    if (w.fail) return route.abort("connectionrefused");
    if (w.needToken && req.headers()["authorization"] !== "Bearer secret")
      return route.fulfill({ status: 401, json: { detail: "unauthorized" } });
    if (path === "/v1/yunshu/status")
      return route.fulfill({
        json: {
          object: "yunshu.status",
          version: "fixture-1.0",
          state: "running",
          uptime_s: 500,
          load_error: w.loadError,
          console_process: true,
          models: [
            model("org/llm-small", true, 1.7),
            model("org/idle-model", false, 3),
          ],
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
        },
      });
    if (path === "/v1/yunshu/console")
      return route.fulfill({
        json: {
          object: "yunshu.console",
          recording: true,
          up: true,
          since: Date.now() - 1e5,
          watch: { alerts: w.alerts },
          outages: null,
        },
      });
    if (path === "/v1/models/load") {
      if (w.load === "hold") await new Promise<void>((r) => (w.release = r));
      if (w.load === "fail")
        return route.fulfill({
          status: 500,
          json: { error: { message: "Out of memory loading org/idle-model" } },
        });
      return route.fulfill({ json: { status: "loaded" } });
    }
    return route.fulfill({ status: 404, json: { detail: "fixture" } });
  });
}

const layer = (page: Page) => page.getByTestId("alert-layer");
const capsules = (page: Page) => layer(page).locator("[data-alert-capsule]");

/** The status band's capsule box (desktop): the reference every alert capsule must match. */
async function bandCapsule(page: Page) {
  return (await page
    .getByTestId("footer-trigger")
    .locator("xpath=ancestor-or-self::*[contains(@class,'rounded-full')][1]")
    .boundingBox())!;
}

/** The colour of the first status dot inside an element (a StatusPill's or a StatusIndicator's), as the browser paints it. */
const dotColor = (el: Locator) =>
  el.evaluate((root) => {
    for (const d of root.querySelectorAll("*")) {
      const r = d.getBoundingClientRect();
      const bg = getComputedStyle(d).backgroundColor;
      if (
        r.width >= 4 &&
        r.width <= 12 &&
        Math.abs(r.width - r.height) < 1 &&
        !/rgba\(.*, 0\)|transparent/.test(bg)
      )
        return bg;
    }
    return null;
  });

/**
 * One state, one colour: the connection capsule, the status band's engine capsule (desktop) and the top-bar pill (desktop LivePill,
 * the phone's compact pill) all take their tone from connectionTone. Neutral is checked by tone name only (the pill's neutral dot is
 * YunUI's muted dot); an amber or red dot must be the same colour in all three.
 */
async function expectBandTone(page: Page, tone: string) {
  const capsule = page.locator("[data-alert-capsule]").first();
  await expect(capsule).toHaveAttribute("data-tone", tone);
  const wide = (page.viewportSize()?.width ?? 0) >= 640;
  if (wide)
    await expect(
      page.locator('[data-testid="status-band"] li').first(),
    ).toHaveAttribute("data-tone", tone);
  if (tone === "neutral") return;
  const mine = await dotColor(capsule);
  expect(mine, "the capsule has a dot").not.toBeNull();
  const top = page
    .locator(
      wide
        ? '[data-testid="live-phase"]'
        : 'header [data-testid="footer-compact"]',
    )
    .first();
  expect(await dotColor(top), "top-bar pill dot").toBe(mine);
  if (wide)
    expect(
      await dotColor(page.locator('[data-testid="status-band"] li').first()),
      "band capsule dot",
    ).toBe(mine);
}

async function shot(page: Page, name: string, vw: number, dark: boolean) {
  if (!SHOTS) return;
  const tag = `${name}-${vw}-${dark ? "dark" : "light"}`;
  await page.screenshot({ path: `${SHOTS}/${tag}.png` });
  const vh = page.viewportSize()!.height;
  await page.screenshot({
    path: `${SHOTS}/${tag}-crop.png`,
    clip: { x: 0, y: vh - 190, width: vw, height: 190 },
  });
}

/** The shape every state shares. `count` is how many capsules the layer holds. */
async function expectCapsules(
  page: Page,
  vw: number,
  count: number,
  name: string,
  dark: boolean,
) {
  await shot(page, name, vw, dark); // before the assertions, so a failing shape is seen
  if (BEFORE) return;
  await expect(capsules(page)).toHaveCount(count);
  const l = layer(page);
  // nothing in the layer but capsules (and the "+N" chip): no paragraph banner
  const kids = await l.locator(":scope > *").count();
  const chip = await page.getByTestId("alerts-more").count();
  expect(kids).toBe(count + chip);
  const boxes: { x: number; y: number; width: number; height: number }[] = [];
  for (let i = 0; i < count; i++)
    boxes.push(
      (await capsules(page)
        .nth(i)
        .locator(":scope > *")
        .first()
        .boundingBox())!,
    );
  const band = vw >= 640 ? await bandCapsule(page) : null;
  // all capsules are one line high: the band's height on a desktop, the same on a phone
  const ref = band ? band.height : boxes[0].height;
  for (const b of boxes) {
    expect(Math.abs(b.height - ref), "capsule height").toBeLessThanOrEqual(0.5);
    expect(b.x).toBeGreaterThanOrEqual(0);
    expect(b.x + b.width).toBeLessThanOrEqual(vw + 0.5);
  }
  if (!band) {
    // a phone has no bottom island (its status is a top-bar pill): a capsule is one line, above the bottom edge
    expect(ref, "a one-line capsule").toBeLessThanOrEqual(32);
    const vh = page.viewportSize()!.height;
    for (const b of boxes) expect(b.y + b.height).toBeLessThanOrEqual(vh - 8);
  }
  if (band) {
    // the first (most urgent) capsule is on the island row: same bottom edge as the band's capsules
    const first = boxes[0];
    expect(
      Math.abs(first.y + first.height - (band.y + band.height)),
    ).toBeLessThanOrEqual(0.5);
    // the others stack upward above it
    for (let i = 1; i < boxes.length; i++)
      expect(boxes[i].y + boxes[i].height).toBeLessThanOrEqual(boxes[i - 1].y);
  }
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= window.innerWidth,
    ),
    "no horizontal overflow",
  ).toBe(true);
}

for (const vw of [1440, 390])
  for (const dark of [false, true]) {
    const tag = `${vw} ${dark ? "dark" : "light"}`;
    const open = async (page: Page, hash = "overview") => {
      await page.setViewportSize({ width: vw, height: 800 });
      await page.goto(`/console/#/${hash}`);
    };
    test.describe(tag, () => {
      test("connecting", async ({ page }) => {
        const w = world({ hang: true });
        await install(page, w, dark);
        await open(page);
        const c = page.getByTestId("connection-state");
        // a cold load is connecting for a moment: no capsule until that has lasted 3 s (the band already says 連線中)
        if (!BEFORE) {
          await page.waitForTimeout(1500);
          await expect(c).toHaveCount(0);
          await expect(c).toBeVisible({ timeout: 4000 });
        } else await expect(page.getByText("正在連接引擎")).toBeVisible();
        await page.waitForTimeout(500);
        await expectCapsules(page, vw, 1, "connecting", dark);
        if (!BEFORE) await expectBandTone(page, "neutral");
        if (!BEFORE)
          await expect(c.getByRole("button", { name: "重試" })).toBeVisible();
      });

      test("offline: one phrase with how long and when the next try is, the engine's message in the tooltip", async ({
        page,
      }) => {
        const w = world();
        await install(page, w, dark);
        await open(page);
        await expect(page.getByTestId("health-verdict")).toHaveAttribute(
          "data-level",
          "ok",
        );
        w.fail = true;
        await expect(page.getByText("無法連接引擎").first()).toBeVisible({
          timeout: 25_000,
        });
        await page.waitForTimeout(500);
        // the connection state is said once, by the capsule: no "engine unreachable" toast beside it
        await expect(
          page.locator("[data-sonner-toast], [data-yunui=toast]"),
        ).toHaveCount(0);
        // one state, one capsule: the age of the page's data is in its tooltip, not a capsule of its own
        await expectCapsules(page, vw, 1, "offline", dark);
        if (!BEFORE) {
          const c = page.getByTestId("connection-state");
          await expect(page.getByTestId("offline-line")).toContainText(
            /已離線 .+ · (下次重試|重試中)/,
          );
          await expect(c).toHaveAttribute("title", /最後成功連線/);
          await expect(c).toHaveAttribute("title", /此頁需要引擎/);
          await expect(page.getByTestId("engine-needed")).toHaveCount(0);
          await expectBandTone(page, "danger");
          await c.getByRole("button", { name: "連線設定" }).click();
          await expect(page).toHaveURL(/#\/settings/);
          await page.evaluate(() => (location.hash = "#/overview"));
          await expect(
            page
              .getByTestId("connection-state")
              .getByRole("button", { name: "重試" }),
          ).toBeVisible();
        }
      });

      test("down: no engine at all, the known engines in the tooltip", async ({
        page,
      }) => {
        await page.clock.install();
        await away(page, { waiting: false });
        await open(page);
        await page.clock.runFor(1000);
        await expect(
          page.getByText(/這個頁面|正在連接引擎|重新啟動|無法連接引擎/).first(),
        ).toBeVisible({ timeout: 20_000 });
        await page.clock.fastForward(75_000);
        await page.clock.runFor(4000);
        await expect(page.getByText(/沒有任何引擎回應/).first()).toBeVisible({
          timeout: 20_000,
        });
        await expectCapsules(page, vw, 1, "down", dark);
        if (!BEFORE) {
          await expect(page.getByTestId("outage-down")).toHaveAttribute(
            "title",
            /找不到任何引擎|主控台已知的引擎/,
          );
          await expectBandTone(page, "danger");
        }
      });

      test("unauthorized: the token is entered in a popover on the capsule", async ({
        page,
      }) => {
        const w = world({ needToken: true });
        await install(page, w, dark);
        await open(page);
        await expect(page.getByText("需要有效的存取權杖").first()).toBeVisible({
          timeout: 15_000,
        });
        await expectCapsules(page, vw, 1, "unauthorized", dark);
        if (!BEFORE) await expectBandTone(page, "warning");
        if (BEFORE) return;
        const c = page.getByTestId("connection-state");
        await c.getByRole("button", { name: "輸入權杖" }).click();
        const field = page.getByLabel("解鎖金鑰").first();
        await expect(field).toBeVisible();
        const box = (await field.boundingBox())!;
        expect(box.x).toBeGreaterThanOrEqual(0);
        expect(box.x + box.width).toBeLessThanOrEqual(vw);
        await shot(page, "unauthorized-popover", vw, dark);
        await field.fill("secret");
        await page.getByRole("button", { name: "解鎖" }).click();
        await expect(page.getByTestId("health-verdict")).toHaveAttribute(
          "data-level",
          "ok",
          { timeout: 10_000 },
        );
        await expect(page.getByTestId("connection-state")).toHaveCount(0);
        await expect(page.getByLabel("解鎖金鑰")).toHaveCount(0);
      });

      for (const [name, list, text] of [
        ["paused", { pause: { reason: "speed job", until: null } }, "量測暫停"],
        ["restarting", {}, "重新啟動"],
      ] as const)
        test(name, async ({ page }) => {
          await away(page, list);
          await page.addInitScript(
            ([d]) =>
              localStorage.setItem(
                "yunshu.console.theme",
                d ? "dark" : "light",
              ),
            [dark] as const,
          );
          await open(page);
          await expect(page.getByText(text).first()).toBeVisible({
            timeout: 25_000,
          });
          await page.waitForTimeout(500);
          await expectCapsules(page, vw, 1, name, dark);
          // one state, one colour: amber like the band's engine capsule ("away")
          if (!BEFORE) await expectBandTone(page, "warning");
        });

      test("busy: a spinner capsule while the engine works, then the result", async ({
        page,
      }) => {
        const w = world({ load: "hold" });
        await install(page, w, dark);
        await open(page, "models");
        await page
          // the only unloaded model of the fixture: a table row on a desktop, a card on a phone
          .getByRole("button", { name: "載入", exact: true })
          .locator("visible=true")
          .first()
          .click();
        await expect(page.getByText(/正在載入模型/).first()).toBeVisible();
        await expectCapsules(page, vw, 1, "busy", dark);
        if (!BEFORE)
          await expect(
            capsules(page).first().locator("svg").first(),
          ).toBeVisible();
        w.load = "ok";
        w.release!();
        // a success notice: one capsule, dismissible, and it goes by itself
        const notice = page.getByTestId("notice");
        if (!BEFORE) {
          await expect(notice).toBeVisible();
          await expectCapsules(page, vw, 1, "notice-success", dark);
          await expect(notice).toHaveCount(0, { timeout: 10_000 });
        } else await page.waitForTimeout(800);
      });

      test("notice error: stays until dismissed", async ({ page }) => {
        const w = world({ load: "fail" });
        await install(page, w, dark);
        await open(page, "models");
        await page
          // the only unloaded model of the fixture: a table row on a desktop, a card on a phone
          .getByRole("button", { name: "載入", exact: true })
          .locator("visible=true")
          .first()
          .click();
        await expect(page.getByText(/HTTP 500/).first()).toBeVisible();
        await page.waitForTimeout(500);
        await expectCapsules(page, vw, 1, "notice-error", dark);
        if (BEFORE) return;
        await page.waitForTimeout(7000);
        await expect(page.getByTestId("notice")).toBeVisible();
        await page
          .getByTestId("notice")
          .getByRole("button", { name: /關閉/ })
          .click();
        await expect(page.getByTestId("notice")).toHaveCount(0);
      });

      test("load error: a warning capsule that leads to another model, and goes", async ({
        page,
      }) => {
        const w = world({ loadError: "Out of memory loading org/big-model" });
        await install(page, w, dark);
        await open(page);
        await expect(page.getByText("模型載入失敗").first()).toBeVisible({
          timeout: 15_000,
        });
        await page.waitForTimeout(500);
        await expectCapsules(page, vw, 1, "load-error", dark);
        if (BEFORE) return;
        const c = page.getByTestId("load-error");
        await expect(c).toContainText("Out of memory loading org/big-model");
        await c.getByRole("button", { name: "載入其他模型" }).click();
        await expect(page).toHaveURL(/#\/models/);
      });

      test("both watches: an action and a dismiss each, the second folds behind a +N", async ({
        page,
      }) => {
        const w = world({ alerts: WATCH });
        await install(page, w, dark);
        await open(page);
        await expect(page.getByText("引擎記憶體持續增加").first()).toBeVisible({
          timeout: 15_000,
        });
        await page.waitForTimeout(500);
        await expectCapsules(page, vw, 2, "watches", dark);
        if (BEFORE) return;
        const a = page.getByTestId("watch-alert").first();
        await a.getByRole("button", { name: "開啟診斷" }).click();
        await expect(page).toHaveURL(/#\/diagnostics/);
        await page.evaluate(() => (location.hash = "#/overview"));
        await page
          .getByTestId("watch-alert")
          .first()
          .getByRole("button", { name: /關閉/ })
          .click();
        await expect(page.getByTestId("watch-alert")).toHaveCount(1);
      });

      test("three or more alerts: two show, the rest fold behind +N", async ({
        page,
      }) => {
        const w = world({
          alerts: WATCH,
          loadError: "Out of memory loading org/big-model",
        });
        await install(page, w, dark);
        await open(page);
        await expect(page.getByText("引擎記憶體持續增加").first()).toBeVisible({
          timeout: 15_000,
        });
        await page.waitForTimeout(500);
        await expectCapsules(page, vw, 2, "plus-n", dark);
        if (!BEFORE) {
          const more = page.getByTestId("alerts-more");
          await expect(more).toHaveText("再顯示 1 則提醒");
          const chip = (await more.boundingBox())!;
          const top = (await capsules(page).nth(1).boundingBox())!;
          expect(chip.y + chip.height).toBeLessThanOrEqual(top.y);
          expect(Math.abs(chip.height - top.height)).toBeLessThanOrEqual(0.5);
        }
        if (BEFORE) return;
        await page.getByTestId("alerts-more").click();
        await expect(capsules(page)).toHaveCount(3);
        await expectCapsules(page, vw, 3, "plus-n-open", dark);
      });
    });
  }

for (const dark of [false, true])
  test(`alert measurements resize the shell after observer delivery (${dark ? "dark" : "light"})`, async ({
    page,
  }) => {
    await page.addInitScript(() => {
      const violations: string[] = [];
      Object.assign(window, { alertResizeWrites: violations });
      let delivering = 0;
      const Native = window.ResizeObserver;
      window.ResizeObserver = class extends Native {
        constructor(callback: ResizeObserverCallback) {
          super((entries, observer) => {
            delivering++;
            try {
              callback(entries, observer);
            } finally {
              delivering--;
            }
          });
        }
      };
      const set = CSSStyleDeclaration.prototype.setProperty;
      CSSStyleDeclaration.prototype.setProperty = function (
        name,
        value,
        priority,
      ) {
        if (delivering && name === "--alert-reserve") violations.push(name);
        return set.call(this, name, value, priority);
      };
    });
    const errors: string[] = [];
    page.on("pageerror", (error) => errors.push(error.message));
    await install(
      page,
      world({
        alerts: WATCH,
        loadError: "Out of memory loading org/big-model",
      }),
      dark,
    );
    await page.goto("/console/#/overview");
    await expect(page.getByText("引擎記憶體持續增加").first()).toBeVisible();
    for (const width of [1440, 820, 390, 1440]) {
      await page.setViewportSize({ width, height: 800 });
      await page.evaluate(
        () =>
          new Promise<void>((resolve) =>
            requestAnimationFrame(() => requestAnimationFrame(() => resolve())),
          ),
      );
      await expect
        .poll(() =>
          page
            .getByTestId("alert-layer")
            .evaluate((el) =>
              el.parentElement!.style.getPropertyValue("--alert-reserve"),
            ),
        )
        .not.toBe("");
      await shot(page, "observer", width, dark);
    }
    expect(
      await page.evaluate(
        () =>
          (window as Window & { alertResizeWrites: string[] })
            .alertResizeWrites,
      ),
    ).toEqual([]);
    expect(errors).toEqual([]);
  });

for (const vw of [640, 820, 1024, 1100, 1280])
  test(`${vw} px: an alert capsule never overlaps the status band's capsules`, async ({
    page,
  }) => {
    const w = world({
      alerts: WATCH,
      loadError: "Out of memory loading org/big-model",
    });
    await install(page, w, false);
    await page.setViewportSize({ width: vw, height: 800 });
    await page.goto("/console/#/overview");
    await expect(page.getByText("引擎記憶體持續增加").first()).toBeVisible({
      timeout: 15_000,
    });
    await page.waitForTimeout(600);
    await shot(page, "tablet", vw, false);
    const rects = async (sel: string) =>
      page.locator(sel).evaluateAll((els) =>
        els.map((e) => {
          const r = e.getBoundingClientRect();
          return { x: r.x, y: r.y, r: r.right, b: r.bottom };
        }),
      );
    const band = await rects('[data-testid="status-band"] li');
    const caps = await rects("[data-alert-capsule] > li");
    expect(caps.length).toBeGreaterThan(0);
    for (const c of caps) {
      expect(c.r, "inside the window").toBeLessThanOrEqual(vw + 0.5);
      for (const b of band)
        expect(
          c.x >= b.r || c.r <= b.x || c.y >= b.b || c.b <= b.y,
          `capsule ${JSON.stringify(c)} overlaps band pill ${JSON.stringify(b)}`,
        ).toBe(true);
    }
  });
