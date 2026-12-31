import { noticeOf } from "./support/notices";
import { expect, test, type Locator, type Page } from "@playwright/test";
import { mkdirSync } from "node:fs";
import { away } from "./support/away";
import { noticeStack } from "./support/notices";

/**
 * Every state the shell raises is a notice in YunUI's NoticeStack at the foot of the page's column: the most urgent on
 * top, the others behind it. This drives every state, at 1440 and 390 px in light and dark.
 * With ALERT_SHOTS=<dir> the same scenes are saved as screenshots.
 */
type Json = Record<string, unknown>;
const GiB = 2 ** 30;
const SHOTS = process.env.ALERT_SHOTS;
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

const layer = (page: Page) => noticeStack(page);
const notices = (page: Page) => layer(page).locator("li");
const more = (page: Page) =>
  layer(page).getByRole("button", { name: /^再顯示 \d+ 則提醒$/ });

/** The colour of the first status dot inside an element, as the browser paints it. */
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
 * One state, one colour: the connection notice, the status band's engine pill (desktop) and the top-bar pill (desktop
 * LivePill, the phone's compact pill) take their tone from connectionTone. Neutral is checked by tone name only.
 */
async function expectBandTone(
  page: Page,
  tone: "neutral" | "warning" | "danger",
) {
  const notice = notices(page).first();
  await expect(notice).toHaveAttribute(
    "data-tone",
    tone === "danger" ? "error" : tone,
  );
  const wide = (page.viewportSize()?.width ?? 0) >= 640;
  if (wide)
    await expect(
      page.locator('[data-testid="status-band"] li').first(),
    ).toHaveAttribute("data-tone", tone);
  if (tone === "neutral") return;
  const mine = await dotColor(notice);
  expect(mine, "the notice has a dot").not.toBeNull();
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
      "band pill dot",
    ).toBe(mine);
}

async function shot(page: Page, name: string, vw: number, dark: boolean) {
  if (!SHOTS) return;
  await page.screenshot({
    path: `${SHOTS}/${name}-${vw}-${dark ? "dark" : "light"}.png`,
  });
}

/** The shape every state shares. `count` is how many notices there are; one is drawn until the stack is opened. */
async function expectNotices(
  page: Page,
  vw: number,
  count: number,
  name: string,
  dark: boolean,
  open = false,
) {
  await shot(page, name, vw, dark); // before the assertions, so a failing shape is seen
  await expect(notices(page)).toHaveCount(open ? count : 1);
  if (!open && count > 1)
    await expect(more(page)).toHaveText(`再顯示 ${count - 1} 則提醒`);
  const box = (await layer(page).boundingBox())!;
  expect(box.x).toBeGreaterThanOrEqual(0);
  expect(box.x + box.width).toBeLessThanOrEqual(vw + 0.5);
  const vh = page.viewportSize()!.height;
  expect(box.y + box.height).toBeLessThanOrEqual(vh - 8);
  // above the status islands, never over them
  if (vw >= 640)
    for (const pill of await page
      .locator('[data-testid="status-band"] li')
      .all()) {
      const p = await pill.boundingBox();
      if (p) expect(box.y + box.height).toBeLessThanOrEqual(p.y + 0.5);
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
        const c = noticeOf(page, "connection-state");
        // a cold load is connecting for a moment: no capsule until that has lasted 3 s (the band already says 連線中)
        await page.waitForTimeout(1500);
        await expect(c).toHaveCount(0);
        await expect(c).toBeVisible({ timeout: 4000 });
        await page.waitForTimeout(500);
        await expectNotices(page, vw, 1, "connecting", dark);
        await expectBandTone(page, "neutral");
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
        await expectNotices(page, vw, 1, "offline", dark);
        {
          const c = noticeOf(page, "connection-state");
          await expect(page.getByTestId("offline-line")).toContainText(
            /已離線 .+ · (下次重試|重試中)/,
          );
          await expect(c.locator("[data-notice]")).toHaveAttribute(
            "title",
            /最後成功連線/,
          );
          await expect(c.locator("[data-notice]")).toHaveAttribute(
            "title",
            /此頁需要引擎/,
          );
          await expect(page.getByTestId("engine-needed")).toHaveCount(0);
          await expectBandTone(page, "danger");
          await c.getByRole("button", { name: "連線設定" }).click();
          await expect(page).toHaveURL(/#\/settings/);
          await page.evaluate(() => (location.hash = "#/overview"));
          await expect(
            noticeOf(page, "connection-state").getByRole("button", {
              name: "重試",
            }),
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
        await expectNotices(page, vw, 1, "down", dark);
        {
          await expect(
            noticeOf(page, "outage-down").locator("[data-notice]"),
          ).toHaveAttribute("title", /找不到任何引擎|主控台已知的引擎/);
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
        await expectNotices(page, vw, 1, "unauthorized", dark);
        await expectBandTone(page, "warning");
        const c = noticeOf(page, "connection-state");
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
        await expect(noticeOf(page, "connection-state")).toHaveCount(0);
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
          await expectNotices(page, vw, 1, name, dark);
          // one state, one colour: amber like the band's engine capsule ("away")
          await expectBandTone(page, "warning");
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
        await expectNotices(page, vw, 1, "busy", dark);
        await expect(
          notices(page).first().locator("svg").first(),
        ).toBeVisible();
        w.load = "ok";
        w.release!();
        // a success notice: one capsule, dismissible, and it goes by itself
        const notice = noticeOf(page, "notice");
        await expect(notice).toBeVisible();
        await expectNotices(page, vw, 1, "notice-success", dark);
        await expect(notice).toHaveCount(0, { timeout: 10_000 });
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
        await expectNotices(page, vw, 1, "notice-error", dark);
        await page.waitForTimeout(7000);
        await expect(noticeOf(page, "notice")).toBeVisible();
        await noticeOf(page, "notice")
          .getByRole("button", { name: /關閉/ })
          .click();
        await expect(noticeOf(page, "notice")).toHaveCount(0);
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
        await expectNotices(page, vw, 1, "load-error", dark);
        const c = noticeOf(page, "load-error");
        await expect(c).toContainText("Out of memory loading org/big-model");
        await c.getByRole("button", { name: "載入其他模型" }).click();
        await expect(page).toHaveURL(/#\/models/);
      });

      test("both watches: an action and a dismiss each, the second folds behind the first", async ({
        page,
      }) => {
        const w = world({ alerts: WATCH });
        await install(page, w, dark);
        await open(page);
        await expect(page.getByText("引擎記憶體持續增加").first()).toBeVisible({
          timeout: 15_000,
        });
        await page.waitForTimeout(500);
        await expectNotices(page, vw, 2, "watches", dark);
        const a = noticeOf(page, "watch-alert").first();
        await a.getByRole("button", { name: "開啟診斷" }).click();
        await expect(page).toHaveURL(/#\/diagnostics/);
        await page.evaluate(() => (location.hash = "#/overview"));
        await noticeOf(page, "watch-alert")
          .first()
          .getByRole("button", { name: /關閉/ })
          .click();
        await expect(notices(page)).toHaveCount(1);
        await expect(more(page)).toHaveCount(0);
      });

      test("three alerts: one shows, the rest open behind it", async ({
        page,
      }) => {
        const w = world({
          alerts: WATCH,
          loadError: "Out of memory loading org/big-model",
        });
        await install(page, w, dark);
        await open(page);
        await expect(page.getByText("模型載入失敗").first()).toBeVisible({
          timeout: 15_000,
        });
        await page.waitForTimeout(500);
        await expectNotices(page, vw, 3, "plus-n", dark);
        await more(page).click();
        await expect(notices(page)).toHaveCount(3);
        await expectNotices(page, vw, 3, "plus-n-open", dark, true);
        await layer(page).getByRole("button", { name: "收合" }).click();
        await expect(notices(page)).toHaveCount(1);
      });
    });
  }

for (const vw of [640, 820, 1024, 1100, 1280])
  test(`${vw} px: a notice never overlaps the status band's pills`, async ({
    page,
  }) => {
    const w = world({
      alerts: WATCH,
      loadError: "Out of memory loading org/big-model",
    });
    await install(page, w, false);
    await page.setViewportSize({ width: vw, height: 800 });
    await page.goto("/console/#/overview");
    await expect(page.getByText("模型載入失敗").first()).toBeVisible({
      timeout: 15_000,
    });
    await page.waitForTimeout(600);
    await expectNotices(page, vw, 3, "tablet", false);
  });
