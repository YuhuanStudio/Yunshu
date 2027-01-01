import { noticeOf } from "./support/notices";
import { expect, test, type Page, type Route } from "@playwright/test";
import { toCompare } from "./support/playground-ui";

type World = {
  uptime: number;
  fail: boolean;
  needToken: boolean;
  memory: { active_gb: number; total_gb: number };
  queued: number;
  oldestWait: number;
  models: {
    id: string;
    type: string;
    loaded: boolean;
    loading: boolean;
    pinned: boolean;
    size_gb: number;
  }[];
  loadCalls: string[];
  chatPending: boolean;
};
const world = (over: Partial<World> = {}): World => ({
  uptime: 5000,
  fail: false,
  needToken: false,
  memory: { active_gb: 30, total_gb: 137 },
  queued: 0,
  oldestWait: 0,
  models: [
    {
      id: "Qwen3.8-27B",
      kind: "llm",
      loaded: true,
      loading: false,
      pinned: false,
      size_gb: 17.6,
    },
  ],
  loadCalls: [],
  chatPending: false,
  ...over,
});

async function install(page: Page, w: World, { configured = true } = {}) {
  if (configured)
    await page.addInitScript(() =>
      localStorage.setItem("yunshu.console.url", location.origin),
    );
  await page.route("**/v1/**", async (route: Route) => {
    const req = route.request();
    const path = new URL(req.url()).pathname;
    const json = (status: number, body: unknown) =>
      route.fulfill({
        status,
        contentType: "application/json",
        body: JSON.stringify(body),
      });
    if (w.fail) return route.abort("connectionrefused");
    if (w.needToken && req.headers()["authorization"] !== "Bearer secret")
      return json(401, { detail: "unauthorized" });
    if (path === "/v1/yunshu/status")
      return json(200, {
        object: "yunshu.status",
        version: "fixture",
        state: "running",
        uptime_s: w.uptime,
        load_error: null,
        models: w.models,
        memory: { ...w.memory, cache_gb: 1, peak_gb: w.memory.active_gb },
        requests: {
          active: w.queued,
          queued: w.queued,
          prefill: 0,
          decode: 0,
          items: Array.from({ length: w.queued }, (_, i) => ({
            request_id: `q${i}`,
            elapsed_s: i === 0 ? w.oldestWait : 1,
            phase: "queued",
            model: "Qwen3.8-27B",
          })),
        },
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
      });
    if (path === "/v1/models/load") {
      w.loadCalls.push(JSON.parse(req.postData() ?? "{}").model);
      return json(200, { status: "loaded" });
    }
    if (path === "/v1/chat/completions") {
      w.chatPending = true;
      await new Promise(() => undefined); // never answers: the console must abort it itself
    }
    return json(404, { detail: "fixture endpoint not found" });
  });
}

test("health verdict: healthy, then attention with reasons worst first", async ({
  page,
}) => {
  const w = world();
  await install(page, w);
  await page.goto("/console/#/overview");
  const verdict = page.getByTestId("health-verdict");
  await expect(verdict).toHaveAttribute("data-level", "ok");
  await expect(verdict).toContainText("健康");
  w.memory = { active_gb: 125, total_gb: 137 };
  w.queued = 4;
  w.oldestWait = 43;
  await expect(verdict).toHaveAttribute("data-level", "bad", { timeout: 8000 });
  await expect(verdict).toContainText("異常");
  await expect(verdict).toContainText("記憶體 91%");
  await expect(verdict).toContainText("排隊");
});

test("a refused token keeps the overview and asks for the token in place", async ({
  page,
}) => {
  const w = world({ needToken: true });
  await install(page, w);
  await page.goto("/console/#/overview");
  await expect(page.getByRole("heading", { name: "引擎總覽" })).toBeVisible();
  await expect(page.getByText("連接本機推理引擎")).toHaveCount(0);
  // the token is entered in a popover on the connection capsule
  await noticeOf(page, "connection-state")
    .getByRole("button", { name: "輸入權杖" })
    .click();
  const field = page.getByLabel("解鎖金鑰").first();
  await expect(field).toBeVisible();
  await field.fill("secret");
  await page.getByRole("button", { name: "解鎖" }).click();
  await expect(page.getByTestId("health-verdict")).toHaveAttribute(
    "data-level",
    "ok",
    { timeout: 8000 },
  );
  await expect(page.getByRole("button", { name: "解鎖" })).toHaveCount(0);
});

test("a restart raises a toast and a bell entry; the bell is calm until then", async ({
  page,
}) => {
  const w = world();
  await install(page, w);
  await page.goto("/console/#/overview");
  await expect(page.getByTestId("health-verdict")).toHaveAttribute(
    "data-level",
    "ok",
  );
  await expect(page.locator('[data-testid="bell"] button > span')).toBeHidden();
  // an engine that started again has run for less time than has passed since its last answer
  w.uptime = 1;
  await expect(
    page.getByText(/引擎已重新啟動 · \d\d:\d\d/).first(),
  ).toBeVisible({ timeout: 9000 });
  await expect(
    page.locator('[data-testid="bell"] button > span'),
  ).toBeVisible();
  await page.getByRole("button", { name: /通知，1 則未讀/ }).click();
  await expect(
    page
      .getByRole("dialog")
      .or(page.locator("[data-radix-popper-content-wrapper]"))
      .getByText(/引擎已重新啟動/),
  ).toBeVisible();
});

test("offline: panels dim and say where the data stopped", async ({ page }) => {
  const w = world();
  await install(page, w);
  await page.goto("/console/#/overview");
  await expect(page.getByTestId("health-verdict")).toHaveAttribute(
    "data-level",
    "ok",
  );
  w.fail = true;
  await expect(page.getByTestId("stale-stamp")).toContainText(
    /資料停在 \d\d:\d\d/,
    { timeout: 20000 },
  );
  await expect(page.getByTestId("overview-stats")).toHaveClass(/opacity-60/);
  await expect(page.getByTestId("health-verdict")).toHaveAttribute(
    "data-level",
    "bad",
  );
  await expect(page).toHaveTitle(/離線/);
});

test("palette verbs deep-link into the page that owns the action", async ({
  page,
}) => {
  await install(page, world());
  await page.goto("/console/#/overview");
  await expect(page.getByTestId("overview")).toBeVisible();
  await page.keyboard.press("Control+k");
  await page
    .getByRole("combobox")
    .or(page.getByRole("textbox"))
    .first()
    .fill("清除快取");
  await page.keyboard.press("Enter");
  await expect(page).toHaveURL(/#\/cache\?action=clear/);
  await page.keyboard.press("Control+k");
  await page
    .getByRole("combobox")
    .or(page.getByRole("textbox"))
    .first()
    .fill("前往日誌");
  await page.keyboard.press("Enter");
  await expect(page).toHaveURL(/#\/logs$/);
  await page.keyboard.press("Control+k");
  await page
    .getByRole("combobox")
    .or(page.getByRole("textbox"))
    .first()
    .fill("切換語言");
  await expect(page.getByText("切換語言 · English")).toBeVisible();
});

test("after navigation focus is on the page heading", async ({ page }) => {
  await install(page, world());
  await page.goto("/console/#/overview");
  await expect(page.getByTestId("overview")).toBeVisible();
  await page.evaluate(() => (location.hash = "#/diagnostics"));
  await expect
    .poll(() => page.evaluate(() => document.activeElement?.tagName))
    .toBe("H1");
});

test("? opens the shortcuts sheet and g then r goes to requests", async ({
  page,
}) => {
  await install(page, world());
  await page.goto("/console/#/overview");
  await page.locator("body").click();
  await page.keyboard.press("?");
  await expect(
    page.getByRole("dialog").getByText("鍵盤快速鍵").first(),
  ).toBeVisible();
  await page.keyboard.press("Escape");
  await page.keyboard.press("g");
  await page.keyboard.press("r");
  await expect(page).toHaveURL(/#\/requests/);
});

test("the sidebar has the places to work in, the engine and the settings; on an engine page it lists those", async ({
  page,
}) => {
  await install(page, world());
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto("/console/#/playground");
  const nav = page.getByRole("navigation", { name: "主控台導覽" });
  for (const place of [
    "新對話",
    "生成",
    "專案",
    "代理",
    "群組",
    "筆記",
    "引擎",
  ])
    await expect(nav.getByText(place, { exact: true }).first()).toBeVisible();
  await page.goto("/console/#/overview");
  const side = page.getByTestId("engine-side");
  for (const [label, hash] of [
    ["模型", "models"],
    ["請求", "requests"],
    ["診斷", "diagnostics"],
    ["日誌", "logs"],
    ["快取", "cache"],
  ] as const) {
    await side.getByRole("link", { name: label, exact: true }).click();
    await expect(page).toHaveURL(new RegExp(`#/${hash}`));
  }
});

test("playground: Esc stops a running generation", async ({ page }) => {
  const w = world();
  await install(page, w);
  await page.goto("/console/#/playground");
  const box = page.getByPlaceholder("輸入訊息…");
  await box.fill("hello");
  await box.press("Enter");
  await expect.poll(() => w.chatPending).toBe(true);
  await page.keyboard.press("Escape");
  await expect(page.getByText(/已停止/).first()).toBeVisible();
});

const UNLOADED = {
  id: "Qwen3.5-9B",
  kind: "llm",
  loaded: false,
  loading: false,
  pinned: false,
  size_gb: 5.8,
};

test("playground: the first message can be sent to a model that is not loaded", async ({
  page,
}) => {
  const w = world({ models: [UNLOADED] });
  await install(page, w);
  await page.goto("/console/#/playground");
  // opening the page loads nothing; Load is offered, and a message can be sent without it
  const box = page.getByRole("textbox").first();
  await box.fill("哈囉");
  await expect(page.getByTestId("load-inline")).toContainText(
    "載入 Qwen3.5-9B",
  );
  expect(w.loadCalls).toEqual([]);
  const asked = page.waitForRequest(
    (r) =>
      r.method() === "POST" &&
      /\/v1\/(chat\/completions|responses)$/.test(r.url()),
  );
  await box.press("Enter");
  expect((await asked).postDataJSON().model).toBe("Qwen3.5-9B");
});

test("playground: Load under the message box loads the model", async ({
  page,
}) => {
  const w = world({ models: [UNLOADED] });
  await install(page, w);
  await page.goto("/console/#/playground");
  await page.getByTestId("load-inline").getByRole("button").click();
  await expect.poll(() => w.loadCalls).toEqual(["Qwen3.5-9B"]);
});

test("playground: a compare asks for each unloaded model; why there is no spec switch", async ({
  page,
}) => {
  const w = world({ models: [UNLOADED] });
  await install(page, w);
  await page.goto("/console/#/playground");
  await toCompare(page);
  await page.getByTestId("load-inline").getByRole("button").click();
  await expect.poll(() => w.loadCalls).toEqual(["Qwen3.5-9B"]);
  await expect(page.getByTestId("spec-note")).toContainText("沒有逐次開關");
});

test("loading model shows in the live pill, not idle", async ({ page }) => {
  const w = world({
    models: [
      {
        id: "Qwen3.5-9B",
        kind: "llm",
        loaded: false,
        loading: true,
        pinned: false,
        size_gb: 5.8,
      },
    ],
  });
  await install(page, w);
  await page.goto("/console/#/overview");
  await expect(page.getByTestId("live-phase")).toContainText("載入中");
});

test("delayed navigation focus preserves a settings field already being edited", async ({
  page,
}) => {
  await install(page, world());
  await page.goto("/console/#/overview");
  await page.clock.install();
  await page.clock.pauseAt(new Date(Date.now() + 1000));
  await page.evaluate(() => (location.hash = "#/settings/connection"));
  const field = page.getByLabel("服務位址", { exact: true });
  await field.fill(`${new URL(page.url()).origin}/server-b`);
  await page.clock.runFor(250);
  await expect(field).toBeFocused();
  await expect(field).toHaveValue(`${new URL(page.url()).origin}/server-b`);
});

test("reopening the palette cancels the previous close's deferred focus restoration", async ({
  page,
}) => {
  await install(page, world());
  await page.goto("/console/#/overview");
  await page.getByRole("button", { name: /搜尋/ }).first().focus();
  await page.keyboard.press("Control+k");
  await page.getByRole("combobox").fill("清除快取");
  // Hold only zero-delay callbacks, preserving the palette's own presence animation and polling.
  // This makes a slow close callback race deterministically with the next opening.
  await page.evaluate(() => {
    const native = window.setTimeout.bind(window);
    window.setTimeout = ((
      handler: TimerHandler,
      delay?: number,
      ...args: unknown[]
    ) =>
      native(
        handler,
        delay === 0 ? 500 : delay,
        ...args,
      )) as typeof window.setTimeout;
  });
  await page.keyboard.press("Enter");
  await page.keyboard.press("Control+k");
  await page.getByRole("combobox").fill("前往日誌");
  await page.waitForTimeout(650);
  await expect(page.getByRole("combobox")).toBeFocused();
  await page.keyboard.press("Enter");
  await expect(page).toHaveURL(/#\/logs$/);
});
