import { installEngine } from "./support/chat-fixture";
import {
  expect,
  test,
  type Locator,
  type Page,
  type Route,
} from "@playwright/test";

type Win = { __copied: string[] };

const json = (route: Route, body: unknown, status = 200) =>
  route.fulfill({
    status,
    contentType: "application/json",
    body: JSON.stringify(body),
  });

async function install(page: Page, debug: boolean) {
  await page.addInitScript(() => {
    (window as unknown as Win).__copied = [];
    Object.defineProperty(navigator, "clipboard", {
      configurable: true,
      value: {
        writeText: async (text: string) => {
          (window as unknown as Win).__copied.push(text);
        },
      },
    });
  });
  await page.route("**/v1/yunshu/status", (route) =>
    json(route, {
      object: "yunshu.status",
      version: "t-1",
      state: "running",
      uptime_s: 90,
      load_error: null,
      models: [
        {
          id: "org/qwen-mlx",
          kind: "llm",
          loaded: true,
          loading: false,
          pinned: false,
          size_gb: 5,
          idle_s: 0,
          keep_alive_s: null,
          expires_in_s: null,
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
        window_decode_tps: 42,
      },
    }),
  );
  await page.route("**/debug/**", (route) => {
    const path = new URL(route.request().url()).pathname;
    if (!debug) return json(route, { detail: "off" }, 404);
    return json(
      route,
      path === "/debug/system"
        ? {
            cpu: { percent: 12, logical_cores: 16 },
            memory: { percent: 40, used_bytes: 2e10 },
            gpu: { active_bytes: 1.2e10 },
          }
        : {},
    );
  });
  await page.route("**/openapi.json", (route) => json(route, { paths: {} }));
}

test("diagnostics lists health checks, readouts and copies the bundle", async ({
  page,
}) => {
  await install(page, true);
  await page.goto("/console/#/diagnostics", { waitUntil: "domcontentloaded" });
  const health = page.getByTestId("health-checks");
  await expect(health.getByText("引擎狀態")).toBeVisible();
  // what is fine and stands in the tiles has no row of its own
  await expect(health.getByText("詳細診斷")).toHaveCount(0);
  await expect(health.getByText("主機 CPU")).toHaveCount(0);
  await expect(page.getByTestId("resource-readouts")).toContainText("16");
  await page.getByRole("button", { name: "複製診斷資料" }).click();
  await expect(page.getByRole("button", { name: "已複製" })).toBeVisible();
  const copied = await page.evaluate(
    () => (window as unknown as Win).__copied[0],
  );
  const bundle = JSON.parse(copied);
  expect(bundle.status.version).toBe("t-1");
  expect(bundle.debug_system.cpu.logical_cores).toBe(16);
});

test("api access generates commands for the base URL and model", async ({
  page,
}) => {
  await install(page, false);
  await page.goto("/console/#/api", { waitUntil: "domcontentloaded" });
  const origin = new URL(page.url()).origin;
  for (const id of [
    "claude-code",
    "codex",
    "opencode",
    "openai",
    "anthropic",
    "curl",
  ]) {
    const card = page.getByTestId(`integration-${id}`);
    await expect(card).toBeVisible();
    // opencode.json is long and collapsed by CodeBlock; the unit test covers its URL.
    if (id !== "opencode") await expect(card).toContainText(origin);
    await expect(card).toContainText("org/qwen-mlx");
    await expect(
      card.getByRole("button", { name: /複製/ }).first(),
    ).toBeVisible();
  }
  await expect(page.getByTestId("api-catalog")).toBeVisible();
  await expect(page.getByRole("searchbox", { name: "搜尋 API" })).toBeVisible();
});

test("settings groups connection, appearance, retention and shortcuts", async ({
  page,
}) => {
  await install(page, false);
  await page.goto("/console/#/settings/connection", {
    waitUntil: "domcontentloaded",
  });
  const settings = page.getByTestId("settings");
  await expect(settings.getByLabel("存取權杖")).toBeVisible();
  await expect(
    settings.getByRole("button", { name: "儲存並連線" }),
  ).toBeVisible();
  await page.goto("/console/#/settings/appearance");
  await expect(
    page.getByTestId("settings-dialog").locator("[aria-current]"),
  ).toHaveText("外觀");
  await page.goto("/console/#/settings/models");
  await expect(
    settings.getByRole("combobox", { name: "閒置保留時間" }),
  ).toBeVisible();
  await page.goto("/console/#/settings/shortcuts");
  await expect(settings.getByText("命令面板")).toBeVisible();
});

/** One tab strip: every tab switch keeps the scroll position, and exactly one tab looks selected (hover never does). */
async function checkStrip(
  page: Page,
  ariaLabel: string,
  limit = Infinity,
  offset = 160,
) {
  const strip = ariaLabel
    ? page.getByRole("navigation", { name: ariaLabel }).first()
    : page.getByTestId("page-tabs");
  const tabs = strip.locator(".nav-tab");
  await expect(tabs.first()).toBeVisible();
  // a new page is put at its top once more one frame after it appears (App's startAtTop); a scripted scroll before that is undone
  await page.evaluate(
    () =>
      new Promise((r) =>
        requestAnimationFrame(() => requestAnimationFrame(() => r(null))),
      ),
  );
  const n = Math.min(await tabs.count(), limit);
  expect(n).toBeGreaterThan(1);
  const scroller = () =>
    page.evaluate(() => {
      const el = document.querySelector("[data-testid=page-scroll]");
      return el ? el.scrollTop : -1;
    });
  for (let i = 0; i < n; i++) {
    // scroll so the strip sits `offset` px below the top edge (or as far as the page allows), then switch
    await strip.evaluate((nav, off) => {
      const el = document.querySelector("[data-testid=page-scroll]");
      if (el) el.scrollTop += nav.getBoundingClientRect().top - off;
    }, offset);
    const before = await scroller();
    // the page really scrolled (a page too short to scroll would pass this test for nothing)
    expect(before, `tab ${i}: the page is scrolled`).toBeGreaterThan(20);
    const top = await tabs
      .nth(i)
      .evaluate((el) => Math.round(el.getBoundingClientRect().top));
    expect(top, `tab ${i} is in view without scrolling`).toBeLessThan(700);
    // a DOM click: Playwright's own click scrolls the target into view, which would hide a jump of the page
    await tabs.nth(i).evaluate((el) => (el as HTMLElement).click());
    await page.waitForTimeout(700);
    expect(await scroller(), `tab ${i} keeps the scroll position`).toBe(before);
    await expect(strip.locator(".nav-tab.active")).toHaveCount(1);
    await expect(strip.locator("[aria-current]")).toHaveCount(1);
    // hovering another tab shows YunUI's small hover underline, never the active tab's full one
    const other = tabs.nth((i + 1) % n);
    await other.hover();
    await page.waitForTimeout(500); // past the underline's grow transition
    const width = (loc: Locator) =>
      loc.evaluate((el) => parseFloat(getComputedStyle(el, "::after").width));
    expect(
      await width(other),
      "a hovered tab shows YunUI's small hover underline (about a quarter of the tab), never a full one",
    ).toBeLessThanOrEqual(((await other.boundingBox())?.width ?? 0) * 0.3);
  }
}

test("diagnostics section tabs keep the scroll position and show one active tab", async ({
  page,
}) => {
  await page.setViewportSize({ width: 1280, height: 700 });
  await install(page, true);
  // tall panels in every section, so the page scrolls on each tab and a clamped scroll position would show
  // The first section is tall and the others short (answered after 300 ms, so a switch also shows the section loading):
  // switching to a shorter panel would clamp the scroll position and jump the tab strip away.
  await page.route("**/debug/**", async (route) => {
    await new Promise((resolve) => setTimeout(resolve, 300));
    const tall = /\/debug\/(system|engine)$/.test(
      new URL(route.request().url()).pathname,
    );
    await json(
      route,
      Object.fromEntries(
        Array.from({ length: tall ? 60 : 4 }, (_, i) => [`k${i}`, i]),
      ),
    );
  });
  await page.goto("/console/#/diagnostics", { waitUntil: "domcontentloaded" });
  await expect(page.getByTestId("health-checks")).toBeVisible();
  await page.waitForLoadState("networkidle");
  await page.waitForTimeout(1500);
  await checkStrip(page, "診斷類別");
});

test("the settings list shows one selected section, whichever is chosen", async ({
  page,
}) => {
  await page.setViewportSize({ width: 1280, height: 700 });
  await install(page, false);
  await page.goto("/console/#/settings/connection", {
    waitUntil: "domcontentloaded",
  });
  const dialog = page.getByTestId("settings-dialog");
  const chosen = dialog.locator("[aria-current]");
  await expect(chosen).toHaveText("引擎連線");
  for (const name of ["一般", "外觀", "服務", "網路"]) {
    await dialog.getByText(name, { exact: true }).first().click();
    await expect(chosen).toHaveCount(1);
    await expect(chosen).toHaveText(name);
  }
});

/** The smallest vertical gap between cards that sit one under another in the same box (null when none do). */
const cardGap = (page: Page) =>
  page.evaluate(() => {
    const cards = [
      ...document.querySelectorAll("[data-page-wrap] .card"),
    ].filter((c) => (c as HTMLElement).offsetHeight > 0);
    const byParent = new Map<Element, Element[]>();
    for (const c of cards)
      byParent.set(c.parentElement!, [
        ...(byParent.get(c.parentElement!) ?? []),
        c,
      ]);
    let min: number | null = null;
    for (const list of byParent.values()) {
      const rects = list
        .map((c) => c.getBoundingClientRect())
        .sort((a, b) => a.top - b.top);
      for (let i = 1; i < rects.length; i++) {
        // stacked, not side by side
        if (rects[i].top < rects[i - 1].bottom - 1) continue;
        const gap = rects[i].top - rects[i - 1].bottom;
        min = min == null ? gap : Math.min(min, gap);
      }
    }
    return min;
  });

test("diagnostics: cards one under another keep at least 16 px between them on every tab, and the last one clears the status capsules", async ({
  page,
}) => {
  await page.setViewportSize({ width: 1440, height: 1000 });
  await install(page, true);
  await page.goto("/console/#/diagnostics", { waitUntil: "domcontentloaded" });
  await expect(page.getByTestId("health-checks")).toBeVisible();
  await page.waitForLoadState("networkidle");
  const tabs = page
    .getByRole("navigation", { name: "診斷類別" })
    .first()
    .locator(".nav-tab");
  const n = await tabs.count();
  expect(n).toBeGreaterThan(1);
  for (let i = 0; i < n; i++) {
    await tabs.nth(i).evaluate((el) => (el as HTMLElement).click());
    await page.waitForTimeout(600);
    const gap = await cardGap(page);
    if (gap != null)
      expect(
        gap,
        `tab ${i}: cards are not glued together`,
      ).toBeGreaterThanOrEqual(16);
  }
  // at the end of the page the last card sits above the floating status capsules
  await page
    .getByTestId("page-scroll")
    .evaluate((el) => (el.scrollTop = el.scrollHeight));
  await page.waitForTimeout(300);
  const clear = await page.evaluate(() => {
    const bottoms = [...document.querySelectorAll("[data-page-wrap] .card")]
      .filter((c) => (c as HTMLElement).offsetHeight > 0)
      .map((c) => c.getBoundingClientRect().bottom);
    const caps = [
      ...document.querySelectorAll(
        "[data-testid=status-band] [data-island-capsule]",
      ),
    ].map((c) => c.getBoundingClientRect().top);
    return { last: Math.max(...bottoms), capsule: Math.min(...caps) };
  });
  expect(
    clear.last,
    "the last card ends above the capsules",
  ).toBeLessThanOrEqual(clear.capsule);
});

test("the engine's pages are the sidebar while one is open, and the way back leads where you were", async ({
  page,
}) => {
  await installEngine(page);
  await page.setViewportSize({ width: 1320, height: 860 });
  await page.goto("/console/#/notes");
  await page.getByTestId("shell-engine").click();
  const side = page.getByTestId("engine-side");
  await expect(side.locator("[aria-current=page]")).toHaveText("總覽");
  await expect(page.getByTestId("shell-places")).toHaveCount(0);
  await side.getByRole("link", { name: "下載", exact: true }).click();
  await expect(page).toHaveURL(/#\/downloads$/);
  await expect(side.locator("[aria-current=page]")).toHaveText("下載");
  await side.getByRole("link", { name: "返回", exact: true }).click();
  await expect(page).toHaveURL(/#\/notes$/);
  await expect(page.getByTestId("shell-places")).toBeVisible();
  // the drawer of a phone is the same sidebar
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/console/#/logs");
  const menu = page.getByRole("button", { name: "開啟導覽" });
  await menu.click();
  await expect(side.locator("[aria-current=page]")).toHaveText("日誌");
  await expect(page.getByTestId("shell-places")).toHaveCount(0);
  await side.getByRole("link", { name: "快取", exact: true }).click();
  await expect(page).toHaveURL(/#\/cache$/);
  await expect(side).toBeHidden();
});

test("nothing moves between pages: the bar, the panel and where the content starts are the same everywhere", async ({
  page,
}) => {
  await installEngine(page);
  await page.setViewportSize({ width: 1320, height: 860 });
  const frame = () =>
    page.evaluate(() =>
      [
        "[data-yunui=app-shell] > header",
        "[data-yunui=app-shell] > header [data-theme-toggle]",
        ".shell-panel",
      ].map((q) => {
        const r = document.querySelector(q)!.getBoundingClientRect();
        return [r.left, r.right, r.top, r.bottom].map(Math.round).join(" ");
      }),
    );
  await page.goto("/console/#/playground");
  await expect(page.locator(".shell-panel")).toBeVisible();
  const chat = await frame();
  for (const id of ["studio", "notes", "docs", "overview", "models", "logs"]) {
    await page.goto(`/console/#/${id}`);
    await expect.poll(frame, { message: id }).toEqual(chat);
  }
});

test("the overview's sample command is not refilled with every status: at the end of the page nothing pulls the reader up", async ({
  page,
}) => {
  await installEngine(page);
  await page.setViewportSize({ width: 1320, height: 860 });
  await page.goto("/console/#/overview");
  const code = page.getByTestId("page-scroll").locator("pre code").last();
  await expect(code).toContainText("curl");
  // the highlighter fills it once, when it has loaded
  await page.waitForTimeout(1500);
  const scroller = page.getByTestId("page-scroll");
  await scroller.evaluate((el) => (el.scrollTop = el.scrollHeight));
  await code.evaluate((el) => {
    const w = window as unknown as { refills: number };
    w.refills = 0;
    new MutationObserver((l) => (w.refills += l.length)).observe(el, {
      childList: true,
      subtree: true,
    });
  });
  const end = await scroller.evaluate((el) => el.scrollTop);
  await page.waitForTimeout(6000);
  expect(
    await page.evaluate(
      () => (window as unknown as { refills: number }).refills,
    ),
  ).toBe(0);
  expect(await scroller.evaluate((el) => el.scrollTop)).toBe(end);
});

test("the chosen tab keeps its underline under the pointer", async ({
  page,
}) => {
  await installEngine(page);
  await page.goto("/console/#/studio/image");
  const tab = page.locator(".yunui-nav-tabs-slide .nav-tab.active");
  await tab.hover();
  // the line is drawn above the tab's hover ground, not behind it
  const [line, ground] = await tab.evaluate((el) => {
    const pill = el.parentElement!.querySelector(".is-nav-underline")!;
    const z = (e: Element) => Number(getComputedStyle(e).zIndex) || 0;
    return [z(pill), z(el)];
  });
  expect(line).toBeGreaterThan(ground);
});

test("a phone's drawer lists the notes on the notes page and the groups on the groups page", async ({
  page,
}) => {
  await installEngine(page);
  await page.setViewportSize({ width: 390, height: 664 });
  await page.addInitScript(() =>
    localStorage.setItem(
      "yunshu.notes",
      JSON.stringify({
        folders: [],
        notes: [
          {
            id: "n1",
            folder: null,
            title: "台南行程",
            body: "x",
            tags: [],
            updated: 1,
          },
        ],
      }),
    ),
  );
  await page.goto("/console/#/notes");
  const menu = page.getByRole("button", { name: "開啟導覽" });
  const list = page.getByTestId("shell-chats");
  await menu.click();
  await expect(list).toContainText("台南行程");
  await page.goto("/console/#/groups");
  if (!(await list.isVisible())) await menu.click();
  await expect(list).toContainText("還沒有群組");
});
