import { readFileSync } from "node:fs";
import { centreOffsets } from "./support/row-align";
import {
  expect,
  test,
  type Locator,
  type Page,
  type Route,
} from "@playwright/test";
import {
  headerMenu,
  openLibrary,
  historyList,
  toCompare,
  openParams,
  closeParams,
  regenerate,
} from "./support/playground-ui";

type ModelFixture = {
  id: string;
  type: string;
  loaded: boolean;
  loading: boolean;
  pinned: boolean;
  size_gb: number;
  idle_s: number | null;
  keep_alive_s: number | null;
  expires_in_s: number | null;
};
type RequestFixture = {
  request_id: string;
  elapsed_s: number;
  phase: string;
  model: string;
  prompt_tokens: number;
  cached_tokens: number;
  completion_tokens: number;
  tokens_per_second: number;
  percent?: number;
};

/** Engine routes the console treats as optional (history, memory ledger, effective config, recent requests). */
const OPTIONAL_ROUTE =
  /\/v1\/yunshu\/(history|memory|config|downloads|events|service|cors|keys|mcp\/servers|requests\/recent)(\?|$)/;

function createApiFixture() {
  const token = "playwright-only-token";
  const models: ModelFixture[] = [
    {
      id: "Qwen3.8-27B",
      kind: "llm",
      loaded: true,
      loading: false,
      pinned: true,
      size_gb: 17.6,
      idle_s: 0,
      keep_alive_s: null,
      expires_in_s: null,
    },
    {
      id: "Qwen3.5-9B",
      kind: "llm",
      loaded: true,
      loading: false,
      pinned: false,
      size_gb: 5.8,
      idle_s: null,
      keep_alive_s: 600,
      expires_in_s: null,
    },
  ];
  let requests: RequestFixture[] = [
    {
      request_id: "qa-active-1",
      elapsed_s: 2.4,
      phase: "decode",
      model: "Qwen3.8-27B",
      prompt_tokens: 128,
      cached_tokens: 64,
      completion_tokens: 12,
      tokens_per_second: 35.5,
    },
  ];
  const statusCalls: Array<{ sourcePath: string; sample: number }> = [];
  const apiCalls: Array<{
    method: string;
    path: string;
    sourcePath: string;
    authorized: boolean;
  }> = [];
  const expectedResponses: Array<{
    status: number;
    method: string;
    sourcePath: string;
  }> = [];
  let failNextLoad401 = false;
  let conflictNextUnloadId: string | null = null;
  let warmupCount = 0;
  let cancelCount = 0;

  const json = (route: Route, payload: unknown, status = 200) =>
    route.fulfill({
      status,
      contentType: "application/json",
      body: JSON.stringify(payload),
    });
  const statusBody = (sourcePath: string) => {
    const sample =
      statusCalls.filter((call) => call.sourcePath === sourcePath).length + 1;
    statusCalls.push({ sourcePath, sample });
    const count = (phase: string) =>
      requests.filter((row) => row.phase === phase).length;
    return {
      object: "yunshu.status",
      version: "playwright-fixture",
      state: "running",
      uptime_s: 3_600 + sample,
      load_error: null,
      models: models.map((model) => ({ ...model })),
      memory: {
        active_gb: 18 + sample / 10,
        cache_gb: 2.1,
        peak_gb: 20.5,
        total_gb: 64,
        pressure: 0.3,
      },
      requests: {
        active: requests.length,
        queued: count("queued"),
        prefill: count("prefill"),
        decode: count("decode"),
        items: requests.map((row) => ({ ...row })),
      },
      last: {
        request_id: "qa-last-1",
        prompt_tokens: 1_024,
        completion_tokens: 256,
        cached_tokens: 512,
        prefill_tps: 810 + sample,
        decode_tps: 41 + sample / 10,
        ttft_ms: 620,
        t: 1_710_000_000 + sample,
      },
      throughput: {
        window_s: 60,
        requests: 8 + sample,
        prompt_tokens: 8_400 + sample * 10,
        completion_tokens: 1_200 + sample * 3,
        live_decode_tps: 34 + sample / 10,
        cold_prefill_tps: 780 + sample,
        window_decode_tps: 39 + sample / 10,
      },
    };
  };

  async function routeApi(route: Route) {
    const request = route.request();
    const url = new URL(request.url());
    const marker = url.pathname.lastIndexOf("/v1/");
    const path = marker >= 0 ? url.pathname.slice(marker + 3) : url.pathname;
    const method = request.method();
    const authorized =
      (request.headers()["authorization"] ?? "") === `Bearer ${token}`;
    apiCalls.push({ method, path, sourcePath: url.pathname, authorized });

    if (!authorized) {
      expectedResponses.push({ status: 401, method, sourcePath: url.pathname });
      return json(
        route,
        { detail: "The Playwright auth fixture requires a bearer token." },
        401,
      );
    }
    // what each model can do: the chat asks once
    if (method === "GET" && path === "/models")
      return route.fulfill({ json: { object: "list", data: [] } });
    if (method === "GET" && path === "/yunshu/status")
      return json(route, statusBody(url.pathname));
    if (method === "GET" && path.startsWith("/models/")) {
      const id = decodeURIComponent(path.slice("/models/".length));
      const model = models.find((item) => item.id === id);
      return model
        ? json(route, {
            ...model,
            card: { capabilities: ["text"], fixture: true },
          })
        : json(route, { detail: `Unknown model ${id}` }, 404);
    }
    if (method === "POST" && path === "/models/load") {
      const input = JSON.parse(request.postData() ?? "{}");
      if (failNextLoad401) {
        failNextLoad401 = false;
        expectedResponses.push({
          status: 401,
          method,
          sourcePath: url.pathname,
        });
        return json(route, { detail: "Fixture rejected model load." }, 401);
      }
      const model = models.find((item) => item.id === input.model);
      if (!model)
        return json(route, { detail: `Unknown model ${input.model}` }, 404);
      model.loaded = true;
      return json(route, { status: "loaded", model: model.id });
    }
    if (method === "POST" && path.startsWith("/models/unload/")) {
      const id = decodeURIComponent(path.slice("/models/unload/".length));
      if (conflictNextUnloadId === id) {
        conflictNextUnloadId = null;
        expectedResponses.push({
          status: 409,
          method,
          sourcePath: url.pathname,
        });
        return json(
          route,
          { detail: `Model ${id} has an active Playwright fixture request.` },
          409,
        );
      }
      const model = models.find((item) => item.id === id);
      if (!model) return json(route, { detail: `Unknown model ${id}` }, 404);
      if (model.pinned)
        return json(
          route,
          { detail: "The fixture's single-model entry remains pinned." },
          409,
        );
      model.loaded = false;
      return json(route, { status: "unloaded", model: id });
    }
    if (method === "POST" && path === "/yunshu/warmup") {
      warmupCount += 1;
      const input = JSON.parse(request.postData() ?? "{}");
      return json(route, {
        object: "yunshu.warmup",
        model: input.model,
        generated: false,
        warmup_ms: 12,
        fixture: true,
      });
    }
    if (method === "DELETE" && path.startsWith("/requests/")) {
      const id = decodeURIComponent(path.slice("/requests/".length));
      cancelCount += 1;
      requests = requests.filter((row) => row.request_id !== id);
      return json(route, {
        object: "yunshu.request",
        id,
        status: "cancelling",
        fixture: true,
      });
    }
    if (method === "GET" && OPTIONAL_ROUTE.test(url.pathname))
      return json(route, { detail: "Not available on this fixture." }, 404);
    return json(
      route,
      { detail: `Unhandled Playwright fixture route: ${method} ${path}` },
      404,
    );
  }

  return {
    token,
    models,
    statusCalls,
    apiCalls,
    expectedResponses,
    attach: (page: Page) => page.route("**/v1/**", routeApi),
    requireNextLoad401: () => {
      failNextLoad401 = true;
    },
    conflictNextUnload: (id: string) => {
      conflictNextUnloadId = id;
    },
    get warmupCount() {
      return warmupCount;
    },
    get cancelCount() {
      return cancelCount;
    },
  };
}

async function installCompareSse(page: Page) {
  await page.addInitScript(() => {
    const state = ((
      window as unknown as {
        __cmp?: {
          calls: Array<{
            model: string;
            temperature: number;
            body: Record<string, unknown>;
          }>;
          active: number;
          maxActive: number;
        };
      }
    ).__cmp = { calls: [], active: 0, maxActive: 0 });
    const nativeFetch = window.fetch.bind(window);
    const encoder = new TextEncoder();
    const event = (data: unknown) => `data: ${JSON.stringify(data)}\n\n`;
    window.fetch = async (input, init = {}) => {
      const rawUrl =
        typeof input === "string"
          ? input
          : input instanceof URL
            ? input.toString()
            : input.url;
      const url = new URL(rawUrl, location.href);
      if (!url.pathname.endsWith("/v1/chat/completions"))
        return nativeFetch(input, init);
      const payload = JSON.parse(String(init.body ?? "{}"));
      state.calls.push({
        model: payload.model,
        temperature: payload.temperature,
        body: payload,
      });
      state.active += 1;
      state.maxActive = Math.max(state.maxActive, state.active);
      const big = payload.model === "Qwen3.8-27B";
      const diverge = String(payload.messages?.at(-1)?.content ?? "").includes(
        "DIVERGE",
      );
      const text =
        big || !diverge
          ? ["The answer ", "is four."]
          : ["The answer ", "is five."];
      return new Response(
        new ReadableStream({
          async start(controller) {
            const wait = (ms: number) => new Promise((r) => setTimeout(r, ms));
            await wait(big ? 60 : 120);
            for (const piece of text) {
              controller.enqueue(
                encoder.encode(
                  event({ choices: [{ delta: { content: piece } }] }),
                ),
              );
              await wait(40);
            }
            controller.enqueue(
              encoder.encode(
                event({ choices: [{ delta: {}, finish_reason: "stop" }] }),
              ),
            );
            controller.enqueue(
              encoder.encode(
                event({
                  choices: [],
                  usage: {
                    prompt_tokens: 1024,
                    completion_tokens: 20,
                    prompt_tokens_details: { cached_tokens: 512 },
                  },
                }),
              ),
            );
            controller.enqueue(encoder.encode("data: [DONE]\n\n"));
            controller.close();
            state.active -= 1;
          },
        }),
        { status: 200, headers: { "Content-Type": "text/event-stream" } },
      );
    };
  });
}

async function openPlayground(
  page: Page,
  api: ReturnType<typeof createApiFixture>,
) {
  await installCompareSse(page);
  // Web search is on by default; these specs start from the switch off and turn it on themselves.
  await page.addInitScript(() =>
    localStorage.setItem("yunshu.console.playground.webSearch", "0"),
  );
  // Hash navigation, not the nav labels: the phone layout has no left nav (the same helper serves 390 px).
  // The live pill only exists from 640 px up; narrower, the engine's own answer is the signal.
  const pill = (page.viewportSize()?.width ?? 1280) >= 640;
  await page.goto("/console/#/settings/connection");
  if (pill)
    await expect(page.getByTestId("live-phase")).toContainText("未授權");
  // The settings page is still hydrating its lazy sections right after navigation, and a controlled
  // field can drop a value typed in that window: type again until it sticks.
  const field = page.getByLabel("存取權杖");
  await expect(async () => {
    await field.fill(api.token);
    expect(await field.inputValue()).toBe(api.token);
  }).toPass();
  const accepted = pill
    ? null
    : page.waitForResponse(
        (r) => r.url().includes("/v1/yunshu/status") && r.status() === 200,
      );
  await page.getByRole("button", { name: "儲存並連線", exact: true }).click();
  // Wait for the engine to accept the token before leaving: navigating while the first
  // authorised poll is in flight is a race the test, not the user, creates.
  if (accepted) await accepted;
  else
    await expect(page.getByTestId("live-phase")).not.toContainText(
      /未授權|離線|連線中/,
    );
  await page.evaluate(() => {
    location.hash = "#/playground";
  });
  return page.getByTestId("playground");
}

/** The API format is a compact select (Chat Completions, Responses, Anthropic Messages). */
async function pickDialect(page: Page, playground: Locator, label: string) {
  const panel = await openParams(page);
  await panel
    .getByRole("group", { name: "API 格式" })
    .getByRole("button")
    .click();
  await page.getByRole("option", { name: label, exact: true }).click();
  await closeParams(page);
}

async function installDiagnostics(
  page: Page,
  expected: Array<{ status: number; method: string; sourcePath: string }>,
  label: string,
) {
  const unexpectedConsole: string[] = [];
  const unexpectedHttp: string[] = [];
  const failures: string[] = [];
  const external: string[] = [];
  const pageErrors: string[] = [];
  page.on("pageerror", (error) => pageErrors.push(error.message));
  page.on("console", (message) => {
    if (message.type() !== "error") return;
    if (/status of 401|status of 409/.test(message.text())) return;
    // Optional engine routes answer 404 on an older server.
    if (
      /status of 404/.test(message.text()) &&
      OPTIONAL_ROUTE.test(message.location().url)
    )
      return;
    unexpectedConsole.push(`${message.text()} ${message.location().url}`);
  });
  page.on("requestfailed", (request) => {
    const path = new URL(request.url()).pathname;
    if (
      /ERR_ABORTED|cancelled/i.test(request.failure()?.errorText ?? "") &&
      (path.endsWith("/v1/yunshu/status") || OPTIONAL_ROUTE.test(path))
    )
      return;
    failures.push(`${request.url()} ${request.failure()?.errorText}`);
  });
  page.on("request", (request) => {
    if (
      new URL(request.url()).origin !==
      new URL(String(test.info().project.use.baseURL)).origin
    )
      external.push(request.url());
  });
  page.on("response", (response) => {
    if (response.status() < 400) return;
    if (OPTIONAL_ROUTE.test(new URL(response.url()).pathname)) return;
    const index = expected.findIndex(
      (item) =>
        item.status === response.status() &&
        item.method === response.request().method() &&
        item.sourcePath === new URL(response.url()).pathname,
    );
    if (index >= 0) expected.splice(index, 1);
    else unexpectedHttp.push(`${response.status()} ${response.url()}`);
  });
  return async () => {
    expect(pageErrors, `${label} page errors`).toEqual([]);
    expect(unexpectedConsole, `${label} unexpected console errors`).toEqual([]);
    expect(failures, `${label} request failures`).toEqual([]);
    expect(external, `${label} external requests`).toEqual([]);
    expect(unexpectedHttp, `${label} unexpected HTTP errors`).toEqual([]);
    // React StrictMode can abort the first unauthenticated status request after
    // the route handler records its fixture response but before response delivery.
    // Authentication is separately asserted through the visible unauthorized UI.
    const remaining = expected.filter(
      (item) =>
        !(
          item.status === 401 &&
          item.method === "GET" &&
          (item.sourcePath.endsWith("/v1/yunshu/status") ||
            OPTIONAL_ROUTE.test(item.sourcePath))
        ),
    );
    expect(remaining, `${label} unobserved operation error responses`).toEqual(
      [],
    );
  };
}

test("chat reply shows per-reply stats with TTFT and cache badge", async ({
  page,
}) => {
  const api = createApiFixture();
  await api.attach(page);
  const verifyClean = await installDiagnostics(
    page,
    api.expectedResponses,
    "stats",
  );
  const playground = await openPlayground(page, api);
  await playground.locator("textarea").first().fill("stats please");
  await page.getByRole("button", { name: "傳送", exact: true }).click();
  await expect(playground).toContainText("is four.");
  const stats = playground.locator("[data-generation-stats]");
  await expect(stats).toContainText("20");
  await expect(stats).toContainText("tok/s");
  await expect(stats).toContainText(/首字 \d/);
  await expect(stats).not.toContainText("前綴命中");
  await stats.hover();
  const detail = page.getByRole("tooltip");
  await expect(detail).toContainText("前綴命中");
  await expect(detail).toContainText("512 / 1,024");
  await verifyClean();
});

test("a request page opens the Playground on the model that served it", async ({
  page,
}) => {
  const api = createApiFixture();
  await api.attach(page);
  const playground = await openPlayground(page, api);
  await expect(playground).toContainText("Qwen3.8-27B");
  await page.evaluate(() => {
    location.hash = "#/playground?action=use&model=Qwen3.5-9B";
  });
  await expect(
    playground.getByRole("button", { name: /^對話模型/ }),
  ).toContainText("Qwen3.5-9B");
  // the intent is consumed: a reload or Back does not repeat it
  await expect
    .poll(() => page.evaluate(() => location.hash))
    .toBe("#/playground");
});

test("reply stats sit in the action row under the answer, beside copy/regenerate", async ({
  page,
}) => {
  const api = createApiFixture();
  await api.attach(page);
  const verifyClean = await installDiagnostics(
    page,
    api.expectedResponses,
    "stats-header",
  );
  const playground = await openPlayground(page, api);
  await playground.locator("textarea").first().fill("stats please");
  await page.getByRole("button", { name: "傳送", exact: true }).click();
  await expect(playground).toContainText("is four.");
  const turn = playground
    .locator('[data-yunui="chat-message"][data-role="assistant"]')
    .last();
  const stats = turn.locator("[data-generation-stats]");
  const copy = turn.getByRole("button", { name: "複製回覆" });
  const [cb, sb] = await Promise.all([copy.boundingBox(), stats.boundingBox()]);
  expect(cb && sb).toBeTruthy();
  // Same line as the answer's buttons (the user's wish), to their right; no separate chip row under the text.
  expect(
    Math.abs(cb!.y + cb!.height / 2 - (sb!.y + sb!.height / 2)),
  ).toBeLessThan(12);
  expect(sb!.x).toBeGreaterThan(cb!.x + cb!.width - 1);
  await expect(turn.locator('[data-yunui="generation-stats"]')).toHaveCount(0);
  // YunUI's answer row: copy and retry are always there, under the answer (no hover reveal).
  await expect(turn.getByRole("button", { name: "複製回覆" })).toBeVisible();
  await verifyClean();
});

test("Stop cancels the in-flight request on the engine, not just the fetch", async ({
  page,
}) => {
  const api = createApiFixture();
  await api.attach(page);
  const verifyClean = await installDiagnostics(
    page,
    api.expectedResponses,
    "stop",
  );
  const playground = await openPlayground(page, api);
  // After the page is up: the shared SSE stub installed by openPlayground is replaced by one that never ends.
  await page.evaluate(() => {
    const nativeFetch = window.fetch.bind(window);
    const w = window as unknown as { __sentIds: string[] };
    w.__sentIds = [];
    window.fetch = async (input, init = {}) => {
      const raw =
        typeof input === "string"
          ? input
          : input instanceof URL
            ? input.toString()
            : input.url;
      if (
        !new URL(raw, location.href).pathname.endsWith("/v1/chat/completions")
      )
        return nativeFetch(input, init);
      w.__sentIds.push(new Headers(init.headers).get("x-request-id") ?? "");
      const encoder = new TextEncoder();
      // One chunk, then the stream stays open until the caller aborts it.
      return new Response(
        new ReadableStream({
          start(controller) {
            controller.enqueue(
              encoder.encode(
                `data: ${JSON.stringify({ choices: [{ delta: { content: "partial " } }] })}\n\n`,
              ),
            );
            init.signal?.addEventListener("abort", () =>
              controller.error(new DOMException("aborted", "AbortError")),
            );
          },
        }),
        { status: 200, headers: { "Content-Type": "text/event-stream" } },
      );
    };
  });
  await playground.locator("textarea").first().fill("long answer please");
  await page.getByRole("button", { name: "傳送", exact: true }).click();
  await expect(playground).toContainText("partial");
  expect(api.cancelCount).toBe(0);
  await page.getByRole("button", { name: "停止生成", exact: true }).click();
  await expect.poll(() => api.cancelCount).toBe(1);
  const ids = await page.evaluate(
    () => (window as unknown as { __sentIds: string[] }).__sentIds,
  );
  expect(ids).toHaveLength(1);
  expect(ids[0]).toMatch(/^[0-9a-f-]{36}$/i);
  await verifyClean();
});

test("compare mode runs sequentially and reports identical greedy output", async ({
  page,
}) => {
  const api = createApiFixture();
  await api.attach(page);
  const verifyClean = await installDiagnostics(
    page,
    api.expectedResponses,
    "compare",
  );
  const playground = await openPlayground(page, api);
  await toCompare(page);
  await playground.getByRole("tab", { name: "貪婪 T=0" }).nth(0).click();
  await playground.getByRole("tab", { name: "貪婪 T=0" }).nth(1).click();
  await playground.locator("textarea").first().fill("same prompt");
  await page.getByRole("button", { name: "傳送", exact: true }).click();
  const delta = playground.getByTestId("compare-delta");
  await expect(delta).toContainText("輸出完全一致");
  await expect(delta).toContainText("Δ tok/s");
  await expect(delta).toContainText("Δ 首 token 延遲");
  await expect(playground.getByTestId("compare-col-a")).toContainText(
    "is four.",
  );
  await expect(playground.getByTestId("compare-col-b")).toContainText("tok/s");
  await playground
    .getByTestId("compare-col-b")
    .locator("[data-generation-stats]")
    .hover();
  await expect(page.getByRole("tooltip")).toContainText("512 / 1,024");
  const cmp = await page.evaluate(
    () =>
      (
        window as unknown as {
          __cmp: {
            calls: Array<{ model: string; temperature: number }>;
            maxActive: number;
          };
        }
      ).__cmp,
  );
  expect(cmp.maxActive).toBe(1);
  expect(cmp.calls.map((c) => c.model)).toEqual(["Qwen3.8-27B", "Qwen3.5-9B"]);
  expect(cmp.calls.map((c) => c.temperature)).toEqual([0, 0]);
  await verifyClean();
});

test("compare can add a third and fourth column, runs them one after another and removes one again", async ({
  page,
}) => {
  const api = createApiFixture();
  await api.attach(page);
  await installDiagnostics(page, api.expectedResponses, "compare-n");
  const playground = await openPlayground(page, api);
  await toCompare(page);
  const add = page.getByTestId("compare-add-column").first();
  await add.click();
  await playground.locator("textarea").first().fill("same prompt");
  await page.getByRole("button", { name: "傳送", exact: true }).click();
  await expect(playground.getByTestId("compare-col-c")).toContainText("tok/s");
  const cmp = await page.evaluate(
    () =>
      (
        window as unknown as {
          __cmp: { calls: Array<{ model: string }>; maxActive: number };
        }
      ).__cmp,
  );
  // three requests, never overlapping
  expect(cmp.calls).toHaveLength(3);
  expect(cmp.maxActive).toBe(1);
  // the results table: one row per column, run order, deltas against A, and the honesty line
  const table = playground.getByTestId("compare-table");
  await expect(table).toBeVisible();
  await expect(table.getByTestId("compare-row-a")).toContainText("第 1 個");
  await expect(table.getByTestId("compare-row-c")).toContainText("第 3 個");
  await expect(playground.getByTestId("compare-verdict-b")).toBeVisible();
  await expect(playground.getByTestId("compare-verdict-c")).toBeVisible();
  await expect(playground.getByTestId("compare-honesty")).toContainText("A 欄");
  // every cell of a result row sits on the row's centre line (text and icons; the delta hangs under its figure)
  const aligned = await centreOffsets(page, {
    rows: '[data-testid^="compare-row-"]',
    cells: ":scope > td",
  });
  expect(aligned.seen).toBeGreaterThan(8);
  expect(aligned.off).toEqual([]);
  // a fourth column is the last: the add button goes away
  await add.click();
  await expect(page.getByTestId("compare-add-column")).toHaveCount(0);
  await page.getByRole("button", { name: "移除欄 D" }).first().click();
  await expect(page.getByTestId("compare-add-column").first()).toBeVisible();
});

test.describe("phone", () => {
  test.use({ viewport: { width: 390, height: 844 }, hasTouch: true });
  test("compare with four columns stacks them, without sideways scrolling", async ({
    page,
  }) => {
    const api = createApiFixture();
    await api.attach(page);
    await installDiagnostics(page, api.expectedResponses, "compare-phone");
    const playground = await openPlayground(page, api);
    await toCompare(page);
    const add = page.getByTestId("compare-add-column").first();
    await add.click();
    await add.click();
    await playground.locator("textarea").first().fill("same prompt");
    await page.getByRole("button", { name: "傳送", exact: true }).click();
    await expect(playground.getByTestId("compare-col-d")).toContainText(
      "tok/s",
    );
    // all four in one reading: the page may still scroll while the answers settle
    const boxes = await page.evaluate(() =>
      ["a", "b", "c", "d"].map((k) =>
        document
          .querySelector(`[data-testid="compare-col-${k}"]`)!
          .getBoundingClientRect()
          .toJSON(),
      ),
    );
    for (let i = 1; i < boxes.length; i += 1) {
      // one under the other, each as wide as the phone allows
      expect(boxes[i]!.y).toBeGreaterThan(boxes[i - 1]!.y);
      expect(boxes[i]!.x).toBeCloseTo(boxes[0]!.x, 0);
      expect(boxes[i]!.x + boxes[i]!.width).toBeLessThanOrEqual(390);
    }
    expect(
      await page.evaluate(
        () => document.documentElement.scrollWidth - innerWidth,
      ),
    ).toBe(0);
  });
});

test("the Models compare link opens the Playground in compare mode with those models", async ({
  page,
}) => {
  const api = createApiFixture();
  await api.attach(page);
  await installDiagnostics(page, api.expectedResponses, "compare-link");
  await openPlayground(page, api);
  await page.evaluate(() => {
    location.hash = "#/playground?action=compare&models=Qwen3.8-27B,Qwen3.5-9B";
  });
  await expect(page.getByTestId("compare-add-column").first()).toBeVisible();
});

test("compare mode shows the first divergence offset and never claims identity", async ({
  page,
}) => {
  const api = createApiFixture();
  await api.attach(page);
  const verifyClean = await installDiagnostics(
    page,
    api.expectedResponses,
    "diverge",
  );
  const playground = await openPlayground(page, api);
  await toCompare(page);
  await playground.getByRole("tab", { name: "貪婪 T=0" }).nth(0).click();
  await playground.getByRole("tab", { name: "貪婪 T=0" }).nth(1).click();
  await playground.locator("textarea").first().fill("DIVERGE now");
  await page.getByRole("button", { name: "傳送", exact: true }).click();
  const delta = playground.getByTestId("compare-delta");
  await expect(delta).toContainText("首次分歧於字元偏移 15");
  await expect(delta).not.toContainText("輸出完全一致");
  await verifyClean();
});

test("compare mode with sampling does not claim determinism", async ({
  page,
}) => {
  const api = createApiFixture();
  await api.attach(page);
  const verifyClean = await installDiagnostics(
    page,
    api.expectedResponses,
    "sampled",
  );
  const playground = await openPlayground(page, api);
  await toCompare(page);
  await playground.locator("textarea").first().fill("same prompt");
  await page.getByRole("button", { name: "傳送", exact: true }).click();
  const delta = playground.getByTestId("compare-delta");
  await expect(delta).toContainText("文字相同（取樣非貪婪");
  await expect(delta).not.toContainText("輸出完全一致");
  await verifyClean();
});

type Captured = { url: string; headers: Record<string, string>; body: any };

/** Mock one dialect's endpoint with a real-shaped SSE stream; returns what the page sent. */
async function mockDialect(
  page: Page,
  path: "/v1/responses" | "/v1/messages",
): Promise<Captured[]> {
  const captured: Captured[] = [];
  const sse = (events: Array<[string, unknown]>) =>
    events
      .map(
        ([name, data]) => `event: ${name}\ndata: ${JSON.stringify(data)}\n\n`,
      )
      .join("");
  const body =
    path === "/v1/responses"
      ? sse([
          [
            "response.reasoning_summary_text.delta",
            {
              type: "response.reasoning_summary_text.delta",
              delta: "thinking it over",
            },
          ],
          [
            "response.output_text.delta",
            { type: "response.output_text.delta", delta: "Responses says " },
          ],
          [
            "response.output_text.delta",
            { type: "response.output_text.delta", delta: "hello." },
          ],
          [
            "response.completed",
            {
              type: "response.completed",
              response: {
                usage: {
                  input_tokens: 1024,
                  output_tokens: 20,
                  input_tokens_details: { cached_tokens: 512 },
                  x_yunshu: { ttft_ms: 80 },
                },
              },
            },
          ],
        ])
      : sse([
          [
            "message_start",
            {
              type: "message_start",
              message: {
                usage: {
                  input_tokens: 512,
                  cache_read_input_tokens: 512,
                  output_tokens: 1,
                },
              },
            },
          ],
          [
            "content_block_delta",
            {
              type: "content_block_delta",
              index: 0,
              delta: { type: "thinking_delta", thinking: "thinking it over" },
            },
          ],
          [
            "content_block_delta",
            {
              type: "content_block_delta",
              index: 1,
              delta: { type: "text_delta", text: "Messages says " },
            },
          ],
          [
            "content_block_delta",
            {
              type: "content_block_delta",
              index: 1,
              delta: { type: "text_delta", text: "hello." },
            },
          ],
          [
            "message_delta",
            {
              type: "message_delta",
              delta: { stop_reason: "end_turn" },
              usage: { output_tokens: 20, x_yunshu: { ttft_ms: 80 } },
            },
          ],
          ["message_stop", { type: "message_stop" }],
        ]);
  await page.route(`**${path}`, async (route) => {
    const request = route.request();
    captured.push({
      url: request.url(),
      headers: request.headers(),
      body: JSON.parse(request.postData() ?? "{}"),
    });
    await route.fulfill({
      status: 200,
      headers: { "Content-Type": "text/event-stream" },
      body,
    });
  });
  return captured;
}

for (const [dialect, label, path, text] of [
  ["responses", "Responses", "/v1/responses", "Responses says hello."],
  ["messages", "Anthropic Messages", "/v1/messages", "Messages says hello."],
] as const) {
  test(`${dialect} dialect streams from its own endpoint with stats`, async ({
    page,
  }) => {
    const api = createApiFixture();
    await api.attach(page);
    const verifyClean = await installDiagnostics(
      page,
      api.expectedResponses,
      dialect,
    );
    const playground = await openPlayground(page, api);
    const captured = await mockDialect(page, path);
    await pickDialect(page, playground, label);
    await playground.locator("textarea").first().fill("dialect check");
    await page.getByRole("button", { name: "傳送", exact: true }).click();
    await expect(playground).toContainText(text);
    // YunUI folds the reasoning away once the answer is there: its row opens it
    await playground.getByRole("button", { name: /思考了/ }).click();
    await expect(playground).toContainText("thinking it over");
    const stats = playground.locator("[data-generation-stats]");
    await expect(stats).toContainText("tok/s");
    await expect(stats).toContainText("輸入 1,024");
    await expect(stats).toContainText("首字 80 ms");
    expect(captured).toHaveLength(1);
    expect(captured[0].url.endsWith(path)).toBe(true);
    expect(captured[0].headers["authorization"]).toBe(`Bearer ${api.token}`);
    expect(captured[0].body.model).toBe("Qwen3.8-27B");
    expect(captured[0].body.stream).toBe(true);
    if (dialect === "responses") {
      // no limit set: the model's own limit applies
      expect(captured[0].body).not.toHaveProperty("max_output_tokens");
      expect(JSON.stringify(captured[0].body.input)).toContain("dialect check");
      expect(captured[0].body.messages).toBeUndefined();
    } else {
      if (dialect === "messages")
        expect(captured[0].body.max_tokens).toBe(32768);
      else expect(captured[0].body).not.toHaveProperty("max_tokens");
      expect(captured[0].body.messages[0]).toEqual({
        role: "user",
        content: "dialect check",
      });
      expect(captured[0].body.input).toBeUndefined();
    }
    await verifyClean();
  });
}

test("view code reproduces the current request in curl, Python and JavaScript", async ({
  page,
}) => {
  const api = createApiFixture();
  await api.attach(page);
  const verifyClean = await installDiagnostics(
    page,
    api.expectedResponses,
    "code",
  );
  const playground = await openPlayground(page, api);
  await pickDialect(page, playground, "Responses");
  await playground.locator("textarea").first().fill("show me the code");
  await headerMenu(page, "檢視程式碼");
  const dialog = page.getByRole("dialog");
  await expect(dialog).toContainText("Responses");
  const curl = dialog.getByTestId("code-curl");
  await expect(curl).toContainText("/v1/responses");
  await expect(curl).toContainText("Qwen3.8-27B");
  await expect(curl).toContainText("show me the code");
  await expect(curl).toContainText("temperature");
  await expect(curl).not.toContainText("max_output_tokens");
  await expect(curl).not.toContainText(api.token);
  // CodeBlock must keep one line per source line (it flattened in the patterns build).
  await expect
    .poll(
      async () =>
        (await curl.locator("code, pre").first().innerText()).split("\n")
          .length,
    )
    .toBeGreaterThan(5);
  await dialog.getByRole("tab", { name: "Python" }).click();
  // Long snippets open fully (CodeBlock defaultExpanded): the whole request is readable at once.
  await expect(dialog.getByRole("button", { name: /顯示全部/ })).toHaveCount(0);
  await expect(dialog.getByTestId("code-python")).toContainText(
    "requests.post",
  );
  await expect(dialog.getByTestId("code-python")).toContainText(
    "/v1/responses",
  );
  await dialog.getByRole("tab", { name: "JavaScript" }).click();
  await expect(dialog.getByTestId("code-javascript")).toContainText(
    "await fetch",
  );
  await page.keyboard.press("Escape");
  await expect(dialog).toBeHidden();
  await pickDialect(page, playground, "Anthropic Messages");
  await headerMenu(page, "檢視程式碼");
  await expect(
    page.getByRole("dialog").getByTestId("code-javascript"),
  ).toContainText("/v1/messages");
  await verifyClean();
});

test("the composer model menu lists chat models under loaded and available, one row each", async ({
  page,
}) => {
  const api = createApiFixture();
  await api.attach(page);
  const verifyClean = await installDiagnostics(
    page,
    api.expectedResponses,
    "picker",
  );
  const playground = await openPlayground(page, api);
  // chat mode has no model picker in the header or the side panel: the composer's own menu is the one place
  await expect(playground.getByTestId("playground-pickers")).toHaveCount(0);
  await playground.getByRole("button", { name: /^對話模型/ }).click();
  // every model at once, with its search and its stars: the same ModelSelect as on every page
  const options = page.getByRole("option");
  const other = options.filter({ hasText: "Qwen3.5-9B" });
  await expect(other).toBeVisible();
  await page.getByPlaceholder("搜尋名稱或 ID").fill("9b");
  await expect(options).toHaveCount(1);
  await other.click();
  await expect(options).toHaveCount(0);
  await expect(
    playground.getByRole("button", { name: /^對話模型.*9B/ }),
  ).toBeVisible();
  await verifyClean();
});

test("presets: built-in applies, a saved preset persists per service address and can be deleted", async ({
  page,
}) => {
  const api = createApiFixture();
  await api.attach(page);
  const playground = await openPlayground(page, api);
  await openLibrary(page);
  const library = page.getByTestId("playground-library");
  await library.getByRole("button", { name: "套用" }).first().click();
  await expect(page.getByText(/已套用預設「精確」/).first()).toBeVisible();
  // Save the current settings under a name.
  await openLibrary(page);
  await library.getByLabel("預設名稱").fill("我的預設");
  await library.getByRole("button", { name: "儲存目前設定" }).click();
  await expect(library.getByTestId("saved-preset")).toContainText("我的預設");
  // The library lives in IndexedDB (no 5 MB cap), keyed by service address; never the token.
  await expect
    .poll(() =>
      page.evaluate(
        () =>
          new Promise<string>((resolve) => {
            const open = indexedDB.open("yunshu-playground", 1);
            open.onsuccess = () => {
              const db = open.result;
              const r = db
                .transaction("library")
                .objectStore("library")
                .getAll();
              r.onsuccess = () => {
                db.close();
                resolve(JSON.stringify(r.result));
              };
              r.onerror = () => resolve("");
            };
            open.onerror = () => resolve("");
          }),
      ),
    )
    .toContain("我的預設");
  const stored = await page.evaluate(
    () =>
      new Promise<string>((resolve) => {
        const open = indexedDB.open("yunshu-playground", 1);
        open.onsuccess = () => {
          const db = open.result;
          const r = db.transaction("library").objectStore("library").getAll();
          r.onsuccess = () => {
            db.close();
            resolve(JSON.stringify(r.result));
          };
        };
      }),
  );
  expect(stored).not.toContain(api.token);
  await page.reload();
  await page.getByRole("link", { name: /^新對話/ }).click();
  await openLibrary(page);
  await expect(library.getByTestId("saved-preset")).toContainText("我的預設");
  await library.getByRole("button", { name: "更多動作" }).first().click();
  await page.getByRole("menuitem", { name: "刪除" }).click();
  await expect(library.getByTestId("saved-preset")).toHaveCount(0);
  await expect(playground).toBeVisible();
});

test("history: a finished chat is kept locally, resumes after a new test, deletes and clears", async ({
  page,
}) => {
  const api = createApiFixture();
  await api.attach(page);
  const playground = await openPlayground(page, api);
  await playground.locator("textarea").first().fill("remember this chat");
  await page.getByRole("button", { name: "傳送", exact: true }).click();
  await expect(playground).toContainText("is four.");
  await page.getByRole("link", { name: /^新對話/ }).click();
  await expect(playground).not.toContainText("is four.");
  const list = historyList(page);
  await expect(list).toContainText("remember this chat");
  await list.locator("[data-row]").first().click();
  await expect(playground).toContainText("is four.");
  await list.getByTestId("sidebar-row-more").first().click();
  await page.getByRole("menuitem", { name: "刪除" }).click();
  await expect(list.locator("[data-id]")).toHaveCount(0);
  // the header menu clears the whole history, after asking
  await page.getByRole("link", { name: /^新對話/ }).click();
  // the new chat is on screen before words go into it
  await expect(page.getByTestId("chat-title")).toHaveText("新對話");
  await playground.locator("textarea").first().fill("one more chat");
  await page.getByRole("button", { name: "傳送", exact: true }).click();
  await expect(list).toContainText("one more chat");
  await headerMenu(page, "清除全部紀錄");
  await page
    .getByRole("dialog")
    .getByRole("button", { name: "清除全部紀錄" })
    .click();
  await expect(list.locator("[data-id]")).toHaveCount(0);
});

test("storage that throws never breaks the playground", async ({ page }) => {
  const api = createApiFixture();
  await api.attach(page);
  // Storage is broken from the first script on, not patched after the app has started. Patching the
  // factory's `open` after load was racy: WebKit keeps IndexedDB data between tests of one worker, so
  // a database an earlier test created made the late patch miss the app's write and the "browser
  // refused to save" notice never came.
  await page.addInitScript(() => {
    Storage.prototype.setItem = () => {
      throw new Error("quota");
    };
    Object.defineProperty(window, "indexedDB", {
      configurable: true,
      value: {
        open: () => {
          throw new Error("blocked");
        },
      },
    });
  });
  const playground = await openPlayground(page, api);
  await playground.locator("textarea").first().fill("no storage");
  await page.getByRole("button", { name: "傳送", exact: true }).click();
  await expect(playground).toContainText("is four.");
  await openLibrary(page);
  await expect(page.getByTestId("playground-library")).toContainText(
    "瀏覽器拒絕儲存",
  );
});

test("library: rename and overwrite a preset, branch a conversation, export and import with undo", async ({
  page,
}) => {
  const api = createApiFixture();
  await api.attach(page);
  const playground = await openPlayground(page, api);
  await playground.locator("textarea").first().fill("branch me");
  await page.getByRole("button", { name: "傳送", exact: true }).click();
  await expect(playground).toContainText("is four.");
  await openLibrary(page);
  const library = page.getByTestId("playground-library");
  // Preset: save, rename, overwrite.
  await library.getByLabel("預設名稱").fill("原名");
  await library.getByRole("button", { name: "儲存目前設定" }).click();
  await library.getByRole("button", { name: "更多動作" }).first().click();
  await page.getByRole("menuitem", { name: "編輯" }).click();
  const editor = library.getByTestId("preset-editor");
  await editor.getByLabel("預設名稱").fill("新名");
  await editor.getByRole("button", { name: "儲存名稱" }).click();
  await expect(library.getByTestId("saved-preset")).toContainText("新名");
  await library.getByRole("button", { name: "更多動作" }).first().click();
  await page.getByRole("menuitem", { name: "編輯" }).click();
  await library
    .getByTestId("preset-editor")
    .getByRole("button", { name: "以目前設定覆寫" })
    .click();
  await expect(library.getByTestId("saved-preset")).toContainText("新名");
  // History: branch makes a second entry.
  await page.keyboard.press("Escape");
  await expect(library).toBeHidden();
  await expect(historyList(page).locator("[data-id]")).toHaveCount(1);
  await historyList(page).getByTestId("sidebar-row-more").first().click();
  await page.getByRole("menuitem", { name: "從這裡分支" }).click();
  await expect(historyList(page).locator("[data-id]")).toHaveCount(2);
  await expect(historyList(page)).toContainText("（分支）");
  await openLibrary(page);
  // Export, then import a wrong file (refused) and a good one (merged, undoable).
  const download = page.waitForEvent("download");
  await library.getByRole("button", { name: "匯出" }).click();
  const file = await download;
  const path = await file.path();
  expect(path).toBeTruthy();
  await library.locator('input[type="file"]').setInputFiles({
    name: "bad.json",
    mimeType: "application/json",
    buffer: Buffer.from('{"schema":9}'),
  });
  await expect(page.getByText("不是對話的匯出檔").first()).toBeVisible();
  // a real download keeps its .json name; the temporary file Playwright saves has none, and the dropzone checks accept
  await library.locator('input[type="file"]').setInputFiles({
    name: "library.json",
    mimeType: "application/json",
    buffer: readFileSync(path!),
  });
  await expect(
    page.getByText(/已匯入 1 個預設、2 則紀錄/).first(),
  ).toBeVisible();
});

test.describe("phone compare layout", () => {
  test.use({ viewport: { width: 390, height: 844 }, hasTouch: true });
  test("the column pickers and sampling fold behind one summary line, and the results are cards, not a sideways table", async ({
    page,
  }) => {
    const api = createApiFixture();
    await api.attach(page);
    await installDiagnostics(
      page,
      api.expectedResponses,
      "compare-phone-cards",
    );
    const playground = await openPlayground(page, api);
    await toCompare(page);
    const columns = page.getByTestId("compare-columns");
    const toggle = page.getByTestId("compare-columns-toggle");
    await expect(toggle).toHaveAttribute("aria-expanded", "false");
    // folded: one summary row, not a stack of pickers and sampler rows
    expect((await columns.boundingBox())!.height).toBeLessThan(60);
    await expect(toggle).toContainText("A");
    await page.getByTestId("compare-add-column").first().click();
    await toggle.click();
    await expect(toggle).toHaveAttribute("aria-expanded", "true");
    await expect(columns.getByRole("tab", { name: "貪婪 T=0" })).toHaveCount(3);
    await toggle.click();
    await playground.locator("textarea").first().fill("same prompt");
    await page.getByRole("button", { name: "傳送", exact: true }).click();
    const table = playground.getByTestId("compare-table");
    // YunUI's table stacks into labelled cards: each cell says its column, nothing scrolls sideways
    await expect(
      table.getByTestId("compare-row-c").locator('[data-label="tok/s"]'),
    ).toBeVisible();
    for (const k of ["a", "b", "c"]) {
      const box = await table.getByTestId(`compare-row-${k}`).boundingBox();
      expect(box!.x + box!.width).toBeLessThanOrEqual(390);
    }
    expect(
      await page.evaluate(
        () => document.documentElement.scrollWidth - innerWidth,
      ),
    ).toBe(0);
  });
});

// A model dropdown of a compare column must stay inside the window and must not
// give the page a sideways scroll (it opened to the right and ran off the screen, 2026-11-29).
for (const width of [1440, 1100])
  test(`compare model pickers open inside the window at ${width} px`, async ({
    page,
  }) => {
    await page.setViewportSize({ width, height: 900 });
    const api = createApiFixture();
    await api.attach(page);
    await openPlayground(page, api);
    await toCompare(page);
    for (const name of ["對話模型", "比較模型"]) {
      const group = page.getByRole("group", { name, exact: true }).last();
      await group.locator("button").first().click();
      const panel = page.locator('[data-yunui="model-select-panel"]').last();
      await expect(panel).toBeVisible();
      const box = (await panel.boundingBox())!;
      expect(box.x).toBeGreaterThanOrEqual(0);
      expect(box.x + box.width).toBeLessThanOrEqual(width);
      // and nothing clips it: both edges of the panel are the panel itself, not whatever is behind it
      for (const x of [box.x + 6, box.x + box.width - 6]) {
        const inside = await page.evaluate(
          ([px, py]) =>
            !!document
              .elementFromPoint(px, py)
              ?.closest('[data-yunui="model-select-panel"]'),
          [x, box.y + 30],
        );
        expect(inside, `panel edge at x=${Math.round(x)} is visible`).toBe(
          true,
        );
      }
      const sideways = await page.evaluate(() =>
        [document.scrollingElement!, ...document.querySelectorAll("*")]
          .filter((el) => {
            const s = getComputedStyle(el);
            return (
              (s.overflowX === "auto" ||
                s.overflowX === "scroll" ||
                el === document.scrollingElement) &&
              el.scrollWidth > el.clientWidth + 1
            );
          })
          .map(
            (el) =>
              `${el.tagName}.${(el.className || "").toString().slice(0, 60)}`,
          ),
      );
      expect(sideways).toEqual([]);
      await page.keyboard.press("Escape");
    }
  });

// Height cap and flip, in a real layout (not mocked geometry): a long list in a short window is capped to the room
// below the trigger, and a select near the bottom edge flips above; neither moves between frames.
// Rects after the pop-in animation has finished (its scale would otherwise read as movement).
const frames = async (page: Page, selector: string, n = 10) => {
  await page.evaluate(() =>
    // a cancelled animation rejects its `finished` (AbortError): it is over either way
    Promise.all(
      document.getAnimations().map((a) => a.finished.catch(() => {})),
    ),
  );
  return page.evaluate(
    ([sel, count]) =>
      new Promise<
        Array<{ x: number; y: number; r: number; b: number; placement: string }>
      >((resolve) => {
        const out: Array<{
          x: number;
          y: number;
          r: number;
          b: number;
          placement: string;
        }> = [];
        const tick = () => {
          const el = document.querySelector<HTMLElement>(sel as string)!;
          const rect = el.getBoundingClientRect();
          out.push({
            x: rect.x,
            y: rect.y,
            r: rect.right,
            b: rect.bottom,
            placement: el.dataset.placement ?? "",
          });
          if (out.length >= (count as number)) resolve(out);
          else requestAnimationFrame(tick);
        };
        requestAnimationFrame(tick);
      }),
    [selector, n] as const,
  );
};

test("a long model list in a short window is capped to the room below the trigger and stays put", async ({
  page,
}) => {
  await page.setViewportSize({ width: 1440, height: 520 });
  const api = createApiFixture();
  for (let i = 0; i < 14; i++)
    api.models.push({
      id: `Fixture-Model-${i}`,
      kind: "llm",
      loaded: true,
      loading: false,
      pinned: false,
      size_gb: 3 + i,
      idle_s: null,
      keep_alive_s: null,
      expires_in_s: null,
    });
  await api.attach(page);
  await openPlayground(page, api);
  await toCompare(page);
  const trigger = page
    .getByRole("group", { name: "對話模型", exact: true })
    .last()
    .locator("button")
    .first();
  await trigger.click();
  const sel = '[data-yunui="model-select-panel"]';
  await expect(page.locator(sel)).toBeVisible();
  const samples = await frames(page, sel);
  const first = samples[0];
  for (const s of samples) {
    expect(Math.abs(s.y - first.y)).toBeLessThan(0.5);
    expect(Math.abs(s.b - first.b)).toBeLessThan(0.5);
  }
  const tb = (await trigger.boundingBox())!;
  expect(first.placement).toBe("bottom");
  expect(first.y).toBeGreaterThanOrEqual(tb.y + tb.height);
  expect(first.b).toBeLessThanOrEqual(520);
  expect(first.x).toBeGreaterThanOrEqual(0);
  expect(first.r).toBeLessThanOrEqual(1440);
  // the list scrolls inside the capped panel
  const scrolls = await page.locator(`${sel} [role="listbox"]`).evaluate((el) =>
    // the list or a box around it, within the panel
    [el, el.parentElement!, el.parentElement!.parentElement!].some(
      (box) => box.scrollHeight > box.clientHeight,
    ),
  );
  expect(scrolls).toBe(true);
});

test("a select near the bottom edge flips above its trigger and stays put", async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 });
  const api = createApiFixture();
  await api.attach(page);
  await openPlayground(page, api);
  await page.goto("/console/#/models");
  // on a phone the Models selects sit in the Filters sheet
  await page.getByTestId("models-filters").click();
  const trigger = page
    .getByRole("dialog", { name: "篩選" })
    .locator('button[aria-haspopup="listbox"]')
    .nth(1);
  await expect(trigger).toBeVisible();
  await trigger.scrollIntoViewIfNeeded();
  const tb = (await trigger.boundingBox())!;
  // leave 40 px under the trigger: too little for the three options, plenty above
  await page.setViewportSize({
    width: 390,
    height: Math.round(tb.y + tb.height + 40),
  });
  await trigger.click();
  const sel = "[data-yunui-floating]"; // YunUI's floating panel (in the dialog's top layer, not under body)
  await expect(page.locator(sel)).toBeVisible();
  const samples = await frames(page, sel);
  const first = samples[0];
  for (const s of samples) expect(Math.abs(s.y - first.y)).toBeLessThan(0.5);
  expect(first.placement).toBe("top");
  expect(first.b).toBeLessThanOrEqual(tb.y);
  expect(first.y).toBeGreaterThanOrEqual(0);
});

test("Tab leaves a ModelSelect panel for the control after the trigger, not the end of the page", async ({
  page,
}) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  const api = createApiFixture();
  await api.attach(page);
  await openPlayground(page, api);
  await toCompare(page);
  const trigger = page
    .getByRole("group", { name: "對話模型", exact: true })
    .last()
    .locator("button")
    .first();
  await trigger.click();
  await expect(page.getByRole("combobox")).toBeFocused();
  await page.keyboard.press("Shift+Tab");
  await expect(trigger).toBeFocused();
  await page.keyboard.press("Escape");
  await expect(trigger).toBeFocused();
  // Tab through the whole panel and out: focus never drops to the end of the page (the panel is the last child of body)
  await trigger.click();
  await expect(page.getByRole("combobox")).toBeFocused();
  for (let i = 0; i < 14; i++) {
    await page.keyboard.press("Tab");
    expect(await page.evaluate(() => document.activeElement?.tagName)).not.toBe(
      "BODY",
    );
  }
});

// A select inside the phone settings sheet floats above the sheet (portaled to body, not clipped by the sheet's
// scroll area), stays fully inside the window and still selects on a click without closing the sheet.
test("a select in the phone settings sheet floats inside the window and picks without closing the sheet", async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 });
  const api = createApiFixture();
  await api.attach(page);
  await openPlayground(page, api);
  await openParams(page);
  const trigger = page
    .getByRole("group", { name: "API 格式" })
    .locator("button")
    .first();
  await expect(trigger).toBeVisible();
  await trigger.click();
  const options = page.getByRole("listbox");
  await expect(options).toBeVisible();
  const box = (await options.boundingBox())!;
  expect(box.x).toBeGreaterThanOrEqual(0);
  expect(box.x + box.width).toBeLessThanOrEqual(390);
  expect(box.y + box.height).toBeLessThanOrEqual(844);
  const top = await page.evaluate(
    ([x, y]) => !!document.elementFromPoint(x, y)?.closest('[role="listbox"]'),
    [box.x + box.width / 2, box.y + box.height / 2],
  );
  expect(top, "the options are on top of the sheet").toBe(true);
  await options.getByRole("option", { name: "Responses" }).click();
  await expect(trigger).toContainText("Responses");
  await expect(page.getByRole("dialog")).toBeVisible();
});

// Compare mode puts one w-60 picker per column and the add button under the header's icon buttons; at
// tablet widths the row did not wrap and the add button ran under the tabs (2026-11-29, 1100 px).
for (const width of [1100, 1024, 820])
  test(`compare header: pickers, add button and the header buttons do not overlap at ${width} px`, async ({
    page,
  }) => {
    await page.setViewportSize({ width, height: 900 });
    const api = createApiFixture();
    await api.attach(page);
    await openPlayground(page, api);
    await toCompare(page);
    const add = page.getByTestId("compare-add-column");
    await expect(add).toBeVisible();
    // two columns, then three
    for (const columns of [2, 3]) {
      if (columns === 3) await add.click();
      await expect(
        page.getByTestId("playground-pickers").locator("> *"),
      ).toHaveCount(columns + 1);
      const boxes = await page.evaluate(() => {
        const rect = (el: Element) => {
          const r = el.getBoundingClientRect();
          return { x: r.x, y: r.y, w: r.width, h: r.height };
        };
        const toolbar = document.querySelector(
          '[data-testid="playground-toolbar"]',
        )!;
        return {
          tabs: [
            // the bar's own buttons, and the row the pickers stand under
            ...document.querySelectorAll(
              "[data-yunui=app-shell] > header button",
            ),
          ]
            .map(rect)
            .filter((r) => r.w > 0),
          // the picker wrappers, then the add button (the last child)
          pickers: [
            ...document.querySelectorAll(
              '[data-testid="playground-pickers"] > *',
            ),
          ].map(rect),
        };
      });
      const hit = (
        a: { x: number; y: number; w: number; h: number },
        b: typeof a,
      ) =>
        a.x < b.x + b.w - 1 &&
        b.x < a.x + a.w - 1 &&
        a.y < b.y + b.h - 1 &&
        b.y < a.y + a.h - 1;
      expect(boxes.tabs.length).toBeGreaterThanOrEqual(5);
      const row = boxes.pickers;
      for (const tab of boxes.tabs)
        for (const item of row)
          expect(
            hit(item, tab),
            `${columns} columns: item at x=${Math.round(item.x)} y=${Math.round(item.y)} under a header button`,
          ).toBe(false);
      for (let i = 0; i < row.length; i++)
        for (let j = i + 1; j < row.length; j++)
          expect(hit(row[i], row[j]), JSON.stringify(boxes)).toBe(false);
      for (const item of [...row, ...boxes.tabs]) {
        expect(item.x).toBeGreaterThanOrEqual(0);
        expect(item.x + item.w).toBeLessThanOrEqual(width + 0.5);
      }
    }
  });

// Web search switch: each dialect sends its own server tool, the reply shows the search and the pages it cites.
const searchSse = (events: Array<[string, unknown]>) =>
  events
    .map(([name, data]) => `event: ${name}\ndata: ${JSON.stringify(data)}\n\n`)
    .join("");

/** The composer's tools menu (YunUI ChatComposer sources): open it and switch the named tools on. */
async function chooseTools(page: Page, names: string[]) {
  // choosing an item closes the menu: open it again for each tool
  for (const name of names) {
    await page.getByRole("button", { name: /^(工具|加入檔案與工具)$/ }).click();
    await page
      .getByRole("dialog")
      .or(page.getByRole("listbox"))
      .or(page.getByRole("menu"))
      .getByText(name, { exact: true })
      .first()
      .click();
    await expect(page.getByRole("menu")).toHaveCount(0);
  }
}

async function openWebSearchPanel(page: Page) {
  await chooseTools(page, ["網路搜尋"]);
  await shotIf(
    page,
    `web-switch-${page.viewportSize()?.width ?? 0}-${process.env.S48_THEME ?? "default"}`,
  );
}

async function shotIf(page: Page, name: string, only?: Locator) {
  const dir = process.env.S48_SHOTS;
  if (!dir) return;
  const { mkdirSync } = await import("node:fs");
  mkdirSync(dir, { recursive: true });
  const path = `${dir}/${name}.png`;
  if (only) await only.screenshot({ path });
  else await page.screenshot({ path });
}

for (const [dialect, label, path] of [
  ["chat", "Chat Completions", "/v1/chat/completions"],
  ["responses", "Responses", "/v1/responses"],
  ["messages", "Anthropic Messages", "/v1/messages"],
] as const) {
  test(`web search switch on ${dialect}: sends the dialect's search tool, shows the search and the cited page`, async ({
    page,
  }) => {
    if (process.env.S48_WIDTH)
      await page.setViewportSize({
        width: Number(process.env.S48_WIDTH),
        height: 900,
      });
    if (process.env.S48_THEME)
      await page.addInitScript(
        (t) => localStorage.setItem("yunshu.console.theme", t),
        process.env.S48_THEME,
      );
    const api = createApiFixture();
    await api.attach(page);
    // cited pages get their site's icon from the engine (a 404 there means "no icon", not a failure here)
    await page.route("**/v1/yunshu/icons/site/**", (route) =>
      route.fulfill({
        contentType: "image/png",
        body: Buffer.from(
          "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==",
          "base64",
        ),
      }),
    );
    const verifyClean = await installDiagnostics(
      page,
      api.expectedResponses,
      `web-${dialect}`,
    );
    const playground = await openPlayground(page, api);
    const captured: Captured[] = [];
    const frames =
      dialect === "responses"
        ? searchSse([
            [
              "response.output_item.added",
              {
                type: "response.output_item.added",
                item: {
                  type: "web_search_call",
                  status: "in_progress",
                  action: { type: "search", query: "台北天氣" },
                },
              },
            ],
            [
              "response.output_item.done",
              {
                type: "response.output_item.done",
                item: {
                  type: "web_search_call",
                  status: "completed",
                  action: { type: "search", query: "台北天氣" },
                },
              },
            ],
            [
              "response.output_text.delta",
              {
                type: "response.output_text.delta",
                delta: "今天台北多雲 [1]。",
              },
            ],
            [
              "response.output_text.annotation.added",
              {
                type: "response.output_text.annotation.added",
                annotation: {
                  type: "url_citation",
                  url: "https://www.cwa.gov.tw/V8/C/W/Town/Town.html",
                  title: "中央氣象署 台北市",
                },
              },
            ],
            [
              "response.completed",
              { type: "response.completed", response: { output: [] } },
            ],
          ])
        : dialect === "messages"
          ? searchSse([
              [
                "content_block_start",
                {
                  type: "content_block_start",
                  index: 0,
                  content_block: {
                    type: "server_tool_use",
                    id: "s1",
                    name: "web_search",
                    input: {},
                  },
                },
              ],
              [
                "content_block_delta",
                {
                  type: "content_block_delta",
                  index: 0,
                  delta: {
                    type: "input_json_delta",
                    partial_json: '{"query": "台北天氣"}',
                  },
                },
              ],
              ["content_block_stop", { type: "content_block_stop", index: 0 }],
              [
                "content_block_start",
                {
                  type: "content_block_start",
                  index: 1,
                  content_block: {
                    type: "web_search_tool_result",
                    tool_use_id: "s1",
                    content: [],
                  },
                },
              ],
              [
                "content_block_delta",
                {
                  type: "content_block_delta",
                  index: 2,
                  delta: { type: "text_delta", text: "今天台北多雲 [1]。" },
                },
              ],
              [
                "content_block_delta",
                {
                  type: "content_block_delta",
                  index: 2,
                  delta: {
                    type: "citations_delta",
                    citation: {
                      type: "web_search_result_location",
                      url: "https://www.cwa.gov.tw/V8/C/W/Town/Town.html",
                      title: "中央氣象署 台北市",
                    },
                  },
                },
              ],
              [
                "message_delta",
                {
                  type: "message_delta",
                  delta: { stop_reason: "end_turn" },
                  usage: { output_tokens: 8 },
                },
              ],
              ["message_stop", { type: "message_stop" }],
            ])
          : "";
    if (dialect === "chat") {
      await page.evaluate(() => {
        const native = window.fetch.bind(window);
        const enc = new TextEncoder();
        const ev = (d: unknown) => enc.encode(`data: ${JSON.stringify(d)}\n\n`);
        const w = window as unknown as { __ws: unknown[] };
        w.__ws = [];
        window.fetch = async (input, init = {}) => {
          const url = new URL(
            typeof input === "string"
              ? input
              : input instanceof URL
                ? input.toString()
                : input.url,
            location.href,
          );
          if (!url.pathname.endsWith("/v1/chat/completions"))
            return native(input, init);
          w.__ws.push(JSON.parse(String(init.body ?? "{}")));
          const choice = (delta: object, finish: string | null = null) => ({
            choices: [{ index: 0, delta, finish_reason: finish }],
          });
          return new Response(
            new ReadableStream({
              start(c) {
                c.enqueue(
                  ev({
                    ...choice({ role: "assistant" }),
                    x_yunshu: {
                      web_search: { status: "searching", query: "台北天氣" },
                    },
                  }),
                );
                c.enqueue(
                  ev({
                    ...choice({}),
                    x_yunshu: {
                      web_search: { status: "completed", query: "台北天氣" },
                    },
                  }),
                );
                c.enqueue(ev(choice({ content: "今天台北多雲 [1]。" })));
                c.enqueue(
                  ev(
                    choice({
                      annotations: [
                        {
                          type: "url_citation",
                          url_citation: {
                            url: "https://www.cwa.gov.tw/V8/C/W/Town/Town.html",
                            title: "中央氣象署 台北市",
                            start_index: 7,
                            end_index: 10,
                          },
                        },
                      ],
                    }),
                  ),
                );
                c.enqueue(ev(choice({}, "stop")));
                c.enqueue(enc.encode("data: [DONE]\n\n"));
                c.close();
              },
            }),
            { status: 200, headers: { "Content-Type": "text/event-stream" } },
          );
        };
      });
    } else {
      await page.route(`**${path}`, async (route) => {
        const request = route.request();
        captured.push({
          url: request.url(),
          headers: request.headers(),
          body: JSON.parse(request.postData() ?? "{}"),
        });
        await route.fulfill({
          status: 200,
          headers: { "Content-Type": "text/event-stream" },
          body: frames,
        });
      });
    }
    if (dialect !== "chat") await pickDialect(page, playground, label);
    await openWebSearchPanel(page);
    await playground.locator("textarea").first().fill("查詢今日台北天氣");
    await page.getByRole("button", { name: "傳送", exact: true }).click();
    await expect(playground).toContainText("今天台北多雲");
    await expect(playground).toContainText(/搜尋\s*台北天氣/);
    const sources = playground.getByTestId("agent-reply-sources");
    await expect(sources).toContainText("中央氣象署 台北市");
    await expect(sources).toContainText("cwa.gov.tw");
    if (dialect === "chat") {
      const bodies = await page.evaluate(
        () =>
          (window as unknown as { __ws: Array<Record<string, unknown>> }).__ws,
      );
      expect(bodies).toHaveLength(1);
      expect(bodies[0].web_search_options).toEqual({});
      expect(bodies[0].webSearch).toBeUndefined();
    } else {
      expect(captured).toHaveLength(1);
      expect(captured[0].body.tools).toEqual(
        dialect === "responses"
          ? [{ type: "web_search" }]
          : [{ type: "web_search_20250305", name: "web_search" }],
      );
    }
    const widthTag = page.viewportSize()?.width ?? 0;
    await shotIf(
      page,
      `web-search-${dialect}-${widthTag}-${process.env.S48_THEME ?? "default"}`,
    );
    // the cited pages are one collapsed "N sources" control; it opens to a compact list
    const toggle = sources.getByRole("button", { name: /1 個來源/ });
    await expect(toggle).toHaveAttribute("aria-expanded", "false");
    await toggle.click();
    await expect(toggle).toHaveAttribute("aria-expanded", "true");
    await expect(
      sources.getByRole("link", { name: /中央氣象署 台北市/ }),
    ).toBeVisible();
    // Chat gives the span of the [n] mark; Responses and Messages get the chip at the end of a sentence
    await expect(playground.locator("[data-inline-citation]")).toHaveCount(1);
    // the site's icon is drawn, not only fetched: in the text and in the list
    for (const place of [
      playground.locator("[data-inline-citation]"),
      sources.getByRole("link", { name: /中央氣象署 台北市/ }),
    ])
      await expect
        .poll(() =>
          place
            .locator("img")
            .first()
            .evaluate((img: HTMLImageElement) => img.naturalWidth),
        )
        .toBeGreaterThan(0);
    await page.waitForTimeout(600);
    await shotIf(
      page,
      `web-search-open-${dialect}-${widthTag}-${process.env.S48_THEME ?? "default"}`,
    );
    await verifyClean();
  });
}

test("a PDF attached in the composer travels as a file part and shows as a chip on the prompt", async ({
  page,
}) => {
  if (process.env.S48_WIDTH)
    await page.setViewportSize({
      width: Number(process.env.S48_WIDTH),
      height: 900,
    });
  if (process.env.S48_THEME)
    await page.addInitScript(
      (t) => localStorage.setItem("yunshu.console.theme", t),
      process.env.S48_THEME,
    );
  const api = createApiFixture();
  await api.attach(page);
  const verifyClean = await installDiagnostics(
    page,
    api.expectedResponses,
    "doc-attach",
  );
  const playground = await openPlayground(page, api);
  await page.evaluate(() => {
    const native = window.fetch.bind(window);
    const enc = new TextEncoder();
    const w = window as unknown as { __docs: unknown[] };
    w.__docs = [];
    window.fetch = async (input, init = {}) => {
      const url = new URL(
        typeof input === "string"
          ? input
          : input instanceof URL
            ? input.toString()
            : input.url,
        location.href,
      );
      if (!url.pathname.endsWith("/v1/chat/completions"))
        return native(input, init);
      w.__docs.push(JSON.parse(String(init.body ?? "{}")));
      const ev = (d: unknown) => enc.encode(`data: ${JSON.stringify(d)}\n\n`);
      return new Response(
        new ReadableStream({
          start(c) {
            c.enqueue(
              ev({ choices: [{ index: 0, delta: { content: "文件說明。" } }] }),
            );
            c.enqueue(
              ev({ choices: [{ index: 0, delta: {}, finish_reason: "stop" }] }),
            );
            c.enqueue(enc.encode("data: [DONE]\n\n"));
            c.close();
          },
        }),
        { status: 200, headers: { "Content-Type": "text/event-stream" } },
      );
    };
  });
  await page
    .locator('[data-yunui="chat-composer"] input[type="file"]')
    .setInputFiles({
      name: "report.pdf",
      mimeType: "application/pdf",
      buffer: Buffer.from("%PDF-1.4 fake"),
    });
  await expect(playground.getByTestId("doc-pending")).toContainText(
    "report.pdf",
  );
  await playground.locator("textarea").first().fill("摘要這份文件");
  await page.getByRole("button", { name: "傳送", exact: true }).click();
  await expect(playground.getByTestId("doc-chip")).toContainText("report.pdf");
  await expect(playground).toContainText("文件說明。");
  const bodies = await page.evaluate(
    () => (window as unknown as { __docs: Array<Record<string, any>> }).__docs,
  );
  expect(bodies).toHaveLength(1);
  const parts = bodies[0].messages[0].content;
  expect(parts[0]).toEqual({ type: "text", text: "摘要這份文件" });
  expect(parts[1].type).toBe("file");
  expect(parts[1].file.filename).toBe("report.pdf");
  expect(
    parts[1].file.file_data.startsWith("data:application/pdf;base64,"),
  ).toBe(true);
  await shotIf(
    page,
    `doc-attach-${page.viewportSize()?.width ?? 0}-${process.env.S48_THEME ?? "default"}`,
  );
  await verifyClean();
});

test("web fetch and code interpreter switches: Messages sends all three tools, Chat disables the two", async ({
  page,
}) => {
  const api = createApiFixture();
  await api.attach(page);
  const playground = await openPlayground(page, api);
  // Chat Completions: neither is available
  await page.getByRole("button", { name: "加入檔案與工具" }).click();
  await expect(
    page.getByText("網頁擷取", { exact: true }).first(),
  ).toBeVisible();
  await page.keyboard.press("Escape");
  await pickDialect(page, playground, "Anthropic Messages");
  const captured: Captured[] = [];
  await page.route("**/v1/messages", async (route) => {
    const request = route.request();
    captured.push({
      url: request.url(),
      headers: request.headers(),
      body: JSON.parse(request.postData() ?? "{}"),
    });
    await route.fulfill({
      status: 200,
      headers: { "Content-Type": "text/event-stream" },
      body: searchSse([
        [
          "content_block_start",
          {
            type: "content_block_start",
            index: 0,
            content_block: {
              type: "server_tool_use",
              id: "f1",
              name: "web_fetch",
              input: {},
            },
          },
        ],
        [
          "content_block_delta",
          {
            type: "content_block_delta",
            index: 0,
            delta: {
              type: "input_json_delta",
              partial_json: '{"url": "https://example.com/doc"}',
            },
          },
        ],
        ["content_block_stop", { type: "content_block_stop", index: 0 }],
        [
          "content_block_start",
          {
            type: "content_block_start",
            index: 1,
            content_block: {
              type: "web_fetch_tool_result",
              tool_use_id: "f1",
              content: {},
            },
          },
        ],
        [
          "content_block_delta",
          {
            type: "content_block_delta",
            index: 2,
            delta: { type: "text_delta", text: "已讀取頁面。" },
          },
        ],
        [
          "message_delta",
          {
            type: "message_delta",
            delta: { stop_reason: "end_turn" },
            usage: { output_tokens: 4 },
          },
        ],
        ["message_stop", { type: "message_stop" }],
      ]),
    });
  });
  await chooseTools(page, ["網路搜尋", "網頁擷取", "程式碼直譯器"]);
  await shotIf(
    page,
    `tool-switches-${page.viewportSize()?.width ?? 0}-${process.env.S48_THEME ?? "default"}`,
  );
  await playground
    .locator("textarea")
    .first()
    .fill("讀取 https://example.com/doc");
  await page.getByRole("button", { name: "傳送", exact: true }).click();
  await expect(playground).toContainText("已讀取頁面。");
  await expect(playground).toContainText("https://example.com/doc");
  expect(captured[0].body.tools).toEqual([
    { type: "web_search_20250305", name: "web_search" },
    { type: "web_fetch_20250910", name: "web_fetch" },
    { type: "code_execution_20250522", name: "code_execution" },
  ]);
});

test("picking tools leaves the prompt as the user typed it: chips are the state, the request carries only the words", async ({
  page,
}) => {
  const api = createApiFixture();
  await api.attach(page);
  const playground = await openPlayground(page, api);
  await page.evaluate(() => {
    const native = window.fetch.bind(window);
    const enc = new TextEncoder();
    const w = window as unknown as { __mention: unknown[] };
    w.__mention = [];
    window.fetch = async (input, init = {}) => {
      const url = new URL(
        typeof input === "string"
          ? input
          : input instanceof URL
            ? input.toString()
            : input.url,
        location.href,
      );
      if (!url.pathname.endsWith("/v1/chat/completions"))
        return native(input, init);
      w.__mention.push(JSON.parse(String(init.body ?? "{}")));
      return new Response(
        new ReadableStream({
          start(c) {
            c.enqueue(
              enc.encode(
                `data: ${JSON.stringify({ choices: [{ index: 0, delta: { content: "好" }, finish_reason: "stop" }] })}\n\ndata: [DONE]\n\n`,
              ),
            );
            c.close();
          },
        }),
        { status: 200, headers: { "Content-Type": "text/event-stream" } },
      );
    };
  });
  const box = playground.locator("textarea").first();
  await box.fill("查詢今日台北天氣");
  await chooseTools(page, ["網路搜尋"]);
  await expect(box).toHaveValue("查詢今日台北天氣");
  await page.getByRole("button", { name: "傳送", exact: true }).click();
  await expect(playground).toContainText("好");
  const bodies = await page.evaluate(
    () =>
      (window as unknown as { __mention: Array<Record<string, any>> })
        .__mention,
  );
  expect(bodies[0].messages.at(-1).content).toBe("查詢今日台北天氣");
  expect(bodies[0].web_search_options).toEqual({});
});

// Design-review shots (off unless S48_SHOTS=<dir>): the composer's model menu open, and the compare mode.
test("shots: the model menu and compare mode", async ({ page }) => {
  test.skip(!process.env.S48_SHOTS, "set S48_SHOTS=<dir> to take the shots");
  const width = Number(process.env.S48_WIDTH ?? 1440);
  await page.setViewportSize({ width, height: 900 });
  if (process.env.S48_THEME)
    await page.addInitScript(
      (t) => localStorage.setItem("yunshu.console.theme", t),
      process.env.S48_THEME,
    );
  const api = createApiFixture();
  for (const [id, gb] of [
    ["Qwen3.5-35B-A3B", 19.4],
    ["Gemma-4-12B", 7.2],
  ] as const)
    api.models.push({
      id,
      kind: "llm",
      loaded: false,
      loading: false,
      pinned: false,
      size_gb: gb,
      idle_s: null,
      keep_alive_s: null,
      expires_in_s: null,
    });
  await api.attach(page);
  const playground = await openPlayground(page, api);
  const tag = `${width}-${process.env.S48_THEME ?? "default"}`;
  await playground.getByRole("button", { name: /^對話模型/ }).click();
  await page.getByRole("option").first().waitFor();
  // the model icons are a lazy chunk: wait until the menu shows real icons, not the placeholder
  await page.waitForTimeout(800);
  await shotIf(page, `ui-model-menu-${tag}`);
  await page.keyboard.press("Escape");
  await toCompare(page);
  await playground.locator("textarea").first().fill("比較這兩個模型");
  await page.getByRole("button", { name: "傳送", exact: true }).click();
  await expect(playground.getByTestId("compare-col-b")).toContainText("tok/s");
  await shotIf(page, `ui-compare-${tag}`);
});

test("the Playground sends no max_tokens until the user sets one", async ({
  page,
}) => {
  const api = createApiFixture();
  await api.attach(page);
  const playground = await openPlayground(page, api);
  await playground.locator("textarea").first().fill("hello");
  await page.getByRole("button", { name: "傳送", exact: true }).click();
  await expect(playground).toContainText("The answer is four.");
  const calls = await page.evaluate(
    () =>
      (window as unknown as { __cmp: { calls: Array<{ body: object }> } }).__cmp
        .calls,
  );
  expect(calls).toHaveLength(1);
  expect(calls[0].body).not.toHaveProperty("max_tokens");
});

/** Chat states for the side-by-side with YunUI's /docs/chat demo: the same 768 px column, light and dark. */
for (const theme of ["light", "dark"] as const)
  for (const state of ["idle", "streaming", "tool", "sources"] as const)
    test(`shots: Playground chat ${state} (${theme})`, async ({ page }) => {
      test.skip(
        !process.env.S48_SHOTS,
        "set S48_SHOTS=<dir> to take the shots",
      );
      await page.setViewportSize({ width: 1344, height: 900 });
      await page.addInitScript(
        (t) => localStorage.setItem("yunshu.console.theme", t),
        theme,
      );
      const api = createApiFixture();
      await api.attach(page);
      const playground = await openPlayground(page, api);
      await page.evaluate((mode) => {
        const native = window.fetch.bind(window);
        const enc = new TextEncoder();
        const frame = (delta: unknown, extra: object = {}, finish?: string) =>
          enc.encode(
            `data: ${JSON.stringify({ choices: [{ delta, finish_reason: finish ?? null }], ...extra })}\n\n`,
          );
        window.fetch = async (input, init) => {
          const url = String(input instanceof Request ? input.url : input);
          if (!url.endsWith("/v1/chat/completions")) return native(input, init);
          const reasoning =
            "The user asks for Taipei's weather today. I should check the Central Weather Administration page and keep the answer to one sentence.";
          const body = new ReadableStream({
            start(c) {
              if (mode === "streaming") {
                c.enqueue(frame({ reasoning_content: reasoning }));
                return; // never closes: the shot is taken mid-stream
              }
              c.enqueue(
                frame(
                  {},
                  {
                    x_yunshu: {
                      web_search: { status: "searching", query: "台北天氣" },
                    },
                  },
                ),
              );
              if (mode === "tool") return;
              c.enqueue(frame({ reasoning_content: reasoning }));
              c.enqueue(
                frame(
                  {},
                  {
                    x_yunshu: {
                      web_search: { status: "completed", query: "台北天氣" },
                    },
                  },
                ),
              );
              c.enqueue(
                frame({
                  content:
                    "今天台北多雲，氣溫約 24 到 28 度，傍晚有短暫陣雨 [1]。",
                }),
              );
              c.enqueue(
                frame({
                  annotations: [
                    {
                      type: "url_citation",
                      url_citation: {
                        url: "https://www.cwa.gov.tw/V8/C/W/Town/Town.html",
                        title: "中央氣象署 台北市",
                        start_index: 29,
                        end_index: 32,
                      },
                    },
                  ],
                }),
              );
              c.enqueue(frame({}, {}, "stop"));
              c.enqueue(
                enc.encode(
                  'data: {"choices":[],"usage":{"prompt_tokens":24,"completion_tokens":58}}\n\ndata: [DONE]\n\n',
                ),
              );
              c.close();
            },
          });
          return new Response(body, {
            status: 200,
            headers: { "Content-Type": "text/event-stream" },
          });
        };
      }, state);
      const chat = playground.getByTestId("playground-chat");
      if (state !== "idle") {
        await playground.locator("textarea").first().fill("今天台北天氣如何？");
        await page.getByRole("button", { name: "傳送", exact: true }).click();
        if (state === "sources") {
          await expect(playground).toContainText("今天台北多雲");
          await page.waitForTimeout(900);
        } else await page.waitForTimeout(1500);
      } else await page.waitForTimeout(600);
      await shotIf(page, `pg-${state}-${theme}`, chat);
    });

test("a prompt can be edited and resent, regenerated replies and edited prompts keep versions, Up Arrow opens the last prompt", async ({
  page,
}) => {
  const api = createApiFixture();
  await api.attach(page);
  const verifyClean = await installDiagnostics(
    page,
    api.expectedResponses,
    "edit-versions",
  );
  const playground = await openPlayground(page, api);
  await page.evaluate(() => {
    const nativeFetch = window.fetch.bind(window);
    const w = window as unknown as { __bodies: unknown[] };
    w.__bodies = [];
    window.fetch = async (input, init = {}) => {
      const raw =
        typeof input === "string"
          ? input
          : input instanceof URL
            ? input.toString()
            : input.url;
      if (new URL(raw, location.href).pathname.endsWith("/v1/chat/completions"))
        w.__bodies.push(JSON.parse(String(init.body ?? "{}")));
      return nativeFetch(input, init);
    };
  });
  const lastPrompt = () =>
    page.evaluate(() => {
      const bodies = (window as unknown as { __bodies: any[] }).__bodies;
      const msgs = bodies.at(-1)?.messages ?? [];
      return msgs
        .filter((m: any) => m.role === "user")
        .map((m: any) => m.content);
    });
  await playground.locator("textarea").first().fill("first prompt");
  await page.getByRole("button", { name: "傳送", exact: true }).click();
  await expect(playground).toContainText("is four.");
  // No versions yet: no switcher.
  await expect(playground.getByRole("group", { name: "回覆版本" })).toHaveCount(
    0,
  );
  // Regenerate keeps the first reply as version 1 of 2.
  await regenerate(page);
  const replies = playground.getByRole("group", { name: "回覆版本" });
  await expect(replies).toContainText("2 / 2");
  await replies.getByRole("button", { name: "上一個版本" }).click();
  await expect(replies).toContainText("1 / 2");
  // Up Arrow in the empty composer opens the editor on the last prompt.
  await playground.locator("textarea").first().click();
  await page.keyboard.press("ArrowUp");
  const editor = playground.getByRole("textbox", { name: "編輯訊息" });
  await expect(editor).toHaveValue("first prompt");
  await expect(
    playground.getByRole("button", { name: "儲存並送出" }),
  ).toBeDisabled();
  // Escape cancels the editor and does nothing else.
  await page.keyboard.press("Escape");
  await expect(editor).toHaveCount(0);
  // Edit and resend: the edited text is what the engine receives.
  await playground.getByRole("button", { name: "編輯訊息" }).click();
  await playground
    .getByRole("textbox", { name: "編輯訊息" })
    .fill("second prompt");
  await playground.getByRole("button", { name: "儲存並送出" }).click();
  await expect.poll(lastPrompt).toEqual(["second prompt"]);
  const prompts = playground.getByRole("group", { name: "提示版本" });
  await expect(prompts).toContainText("2 / 2");
  await expect(playground).not.toContainText("first prompt");
  // Back to the first prompt: its reply versions return with it.
  await prompts.getByRole("button", { name: "上一個版本" }).click();
  await expect(prompts).toContainText("1 / 2");
  await expect(playground).toContainText("first prompt");
  await expect(replies).toContainText("1 / 2");
  await verifyClean();
});

test("a pasted or dropped image attaches to the prompt", async ({ page }) => {
  const api = createApiFixture();
  await api.attach(page);
  const playground = await openPlayground(page, api);
  await expect(playground.locator("textarea").first()).toBeVisible();
  const png =
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==";
  const attachVia = async (kind: "paste" | "drop") => {
    await page.evaluate(
      ({ kind, png }) => {
        const bytes = Uint8Array.from(atob(png), (c) => c.charCodeAt(0));
        const dt = new DataTransfer();
        dt.items.add(new File([bytes], "pixel.png", { type: "image/png" }));
        const target =
          kind === "paste"
            ? document.querySelector('[data-testid="playground"] textarea')!
            : document.querySelector('[data-yunui="chat-composer"]')!;
        const init = { bubbles: true, cancelable: true };
        if (kind === "paste")
          target.dispatchEvent(
            Object.assign(new Event("paste", init), { clipboardData: dt }),
          );
        else {
          target.dispatchEvent(
            Object.assign(new Event("dragenter", init), { dataTransfer: dt }),
          );
          target.dispatchEvent(
            Object.assign(new Event("drop", init), { dataTransfer: dt }),
          );
        }
      },
      { kind, png },
    );
  };
  await attachVia("paste");
  await expect(playground.getByTestId("image-pending")).toBeVisible();
  await playground.getByRole("button", { name: "移除圖片" }).click();
  await expect(playground.getByTestId("image-pending")).toHaveCount(0);
  await attachVia("drop");
  await expect(playground.getByTestId("image-pending")).toBeVisible();
});

// Design-review shots (off unless S48_SHOTS=<dir>): reply versions, the open editor, the drop hint.
test("shots: edit, versions and drop hint", async ({ page }) => {
  test.skip(!process.env.S48_SHOTS, "set S48_SHOTS=<dir> to take the shots");
  const width = Number(process.env.S48_WIDTH ?? 1344);
  const theme = process.env.S48_THEME ?? "light";
  await page.setViewportSize({ width, height: 900 });
  await page.addInitScript(
    (t) => localStorage.setItem("yunshu.console.theme", t),
    theme,
  );
  const api = createApiFixture();
  await api.attach(page);
  const playground = await openPlayground(page, api);
  const tag = `parity-${theme}-${width}`;
  await playground
    .locator("textarea")
    .first()
    .fill("Summarise the release notes.");
  await page.getByRole("button", { name: "傳送", exact: true }).click();
  await expect(playground).toContainText("is four.");
  await regenerate(page);
  await expect(
    playground.getByRole("group", { name: "回覆版本" }),
  ).toContainText("2 / 2");
  await shotIf(page, `${tag}-versions`);
  await playground.getByRole("button", { name: "編輯訊息" }).click();
  await playground
    .getByRole("textbox", { name: "編輯訊息" })
    .fill("Summarise the release notes in one line.");
  await shotIf(page, `${tag}-editing`);
  await playground.getByRole("button", { name: "儲存並送出" }).click();
  await expect(
    playground.getByRole("group", { name: "提示版本" }),
  ).toContainText("2 / 2");
  await page.evaluate(() => {
    const dt = new DataTransfer();
    dt.items.add(new File(["x"], "notes.png", { type: "image/png" }));
    document.querySelector('[data-yunui="chat-composer"]')!.dispatchEvent(
      Object.assign(
        new Event("dragenter", { bubbles: true, cancelable: true }),
        {
          dataTransfer: dt,
        },
      ),
    );
  });
  await shotIf(page, `${tag}-drop`);
});

test("history: search, rename (kept after resume), export Markdown and JSON, versions saved with the conversation", async ({
  page,
}) => {
  const api = createApiFixture();
  await api.attach(page);
  const playground = await openPlayground(page, api);
  await playground.locator("textarea").first().fill("alpha question");
  await page.getByRole("button", { name: "傳送", exact: true }).click();
  await expect(playground).toContainText("is four.");
  await regenerate(page);
  await expect(
    playground.getByRole("group", { name: "回覆版本" }),
  ).toContainText("2 / 2");
  // the second version is written before the chat is left: one with no words yet is not a version to keep
  await expect(page.getByRole("button", { name: "停止生成" })).toHaveCount(0);
  await expect(playground).toContainText("is four.");
  await page.getByRole("link", { name: /^新對話/ }).click();
  // the new chat is on screen (and has restored its own empty draft) before words go into it
  await expect(page.getByTestId("chat-title")).toHaveText("新對話");
  await playground.locator("textarea").first().fill("beta question");
  await page.getByRole("button", { name: "傳送", exact: true }).click();
  await expect(playground).toContainText("is four.");
  const list = historyList(page);
  await expect(list.locator("[data-id]")).toHaveCount(2);
  // Search: ⌘K finds a conversation by what it is about.
  await page.keyboard.press("ControlOrMeta+k");
  await page.getByRole("dialog").getByRole("combobox").fill("alpha");
  await expect(
    page.getByRole("option", { name: /alpha question/ }),
  ).toBeVisible();
  await expect(page.getByRole("option", { name: /beta question/ })).toHaveCount(
    0,
  );
  await page.keyboard.press("Escape");
  // Rename, then export both formats.
  await list
    .locator("[data-id]")
    .filter({ hasText: "alpha" })
    .getByTestId("sidebar-row-more")
    .click();
  await page.getByRole("menuitem", { name: "重新命名" }).click();
  await page
    .getByRole("dialog", { name: "重新命名" })
    .getByRole("textbox", { name: "對話名稱" })
    .fill("Renamed alpha");
  await page.keyboard.press("Enter");
  await expect(list).toContainText("Renamed alpha");
  await list
    .locator("[data-id]")
    .filter({ hasText: "alpha" })
    .getByTestId("sidebar-row-more")
    .click();
  const md = page.waitForEvent("download");
  await page.getByRole("menuitem", { name: "匯出 Markdown" }).click();
  const mdFile = await md;
  expect(mdFile.suggestedFilename()).toMatch(/\.md$/);
  const mdText = readFileSync((await mdFile.path())!, "utf8");
  expect(mdText).toContain("# Renamed alpha");
  expect(mdText).toContain("alpha question");
  const js = page.waitForEvent("download");
  // the first menu is gone before the key is pressed again
  await expect(page.getByRole("menu")).toHaveCount(0);
  await list
    .locator("[data-id]")
    .filter({ hasText: "alpha" })
    .getByTestId("sidebar-row-more")
    .click();
  await page.getByRole("menuitem", { name: "匯出 JSON" }).click();
  const jsFile = await js;
  const exported = JSON.parse(readFileSync((await jsFile.path())!, "utf8"));
  expect(exported.kind).toBe("yunshu.conversation");
  expect(Object.keys(exported.conversation.branches ?? {})).toHaveLength(1);
  // Resume: the version switcher and the typed title come back.
  await list.locator("[data-row]").filter({ hasText: "alpha" }).first().click();
  await expect(
    playground.getByRole("group", { name: "回覆版本" }),
  ).toContainText(/\d \/ 2/);
  await page.getByRole("link", { name: /^新對話/ }).click();
  await expect(list).toContainText("Renamed alpha");
});

test("several files attach to one prompt: images and documents, each removable, sent together", async ({
  page,
}) => {
  const api = createApiFixture();
  for (const m of api.models)
    Object.assign(m, { kind: "vlm", input_modalities: ["text", "image"] });
  await api.attach(page);
  const playground = await openPlayground(page, api);
  await expect(playground.locator("textarea").first()).toBeVisible();
  await page.evaluate(() => {
    const w = window as unknown as { __bodies: unknown[] };
    w.__bodies = [];
    const nativeFetch = window.fetch.bind(window);
    window.fetch = async (input, init = {}) => {
      const raw =
        typeof input === "string"
          ? input
          : input instanceof URL
            ? input.toString()
            : input.url;
      if (new URL(raw, location.href).pathname.endsWith("/v1/chat/completions"))
        w.__bodies.push(JSON.parse(String(init.body ?? "{}")));
      return nativeFetch(input, init);
    };
    const png = Uint8Array.from(
      atob(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==",
      ),
      (c) => c.charCodeAt(0),
    );
    const dt = new DataTransfer();
    dt.items.add(new File([png], "one.png", { type: "image/png" }));
    dt.items.add(new File([png], "two.png", { type: "image/png" }));
    dt.items.add(new File(["hello"], "notes.txt", { type: "text/plain" }));
    dt.items.add(
      new File(["x"], "tool.exe", { type: "application/x-msdownload" }),
    );
    document
      .querySelector('[data-testid="playground"] textarea')!
      .dispatchEvent(
        Object.assign(new Event("paste", { bubbles: true, cancelable: true }), {
          clipboardData: dt,
        }),
      );
  });
  const pending = playground.getByRole("list", { name: "待傳送的檔案" });
  await expect(pending.getByRole("listitem")).toHaveCount(3);
  // The unsupported file is reported, the rest attached.
  await expect(playground).toContainText("PDF、TXT");
  await pending.getByRole("button", { name: "移除圖片" }).first().click();
  await expect(pending.getByRole("listitem")).toHaveCount(2);
  await playground.locator("textarea").first().fill("look at these");
  await page.getByRole("button", { name: "傳送", exact: true }).click();
  await expect(playground).toContainText("is four.");
  const parts = await page.evaluate(() => {
    const b = (window as unknown as { __bodies: any[] }).__bodies.at(-1);
    return b.messages.at(-1).content.map((p: any) => p.type);
  });
  expect(parts.sort()).toEqual(["file", "image_url", "text"]);
});

test("a long paste stays with the chat it was made in", async ({ page }) => {
  const api = createApiFixture();
  await api.attach(page);
  const playground = await openPlayground(page, api);
  await playground.locator("textarea").first().fill("two and two");
  await page.getByRole("button", { name: "傳送", exact: true }).click();
  await expect(playground).toContainText("is four.");
  await page.evaluate(() => {
    const dt = new DataTransfer();
    dt.setData("text/plain", "long words ".repeat(300));
    document
      .querySelector('[data-testid="playground"] textarea')!
      .dispatchEvent(
        Object.assign(new Event("paste", { bubbles: true, cancelable: true }), {
          clipboardData: dt,
        }),
      );
  });
  const card = playground.getByText("貼上的文字", { exact: true });
  await expect(card).toBeVisible();
  await page.evaluate(() => (location.hash = "#/playground?action=new"));
  await expect(playground).not.toContainText("is four.");
  await expect(card).toHaveCount(0);
  await historyList(page).locator("[data-id]").first().click();
  await expect(playground).toContainText("is four.");
  await expect(card).toBeVisible();
});

test("the shortcuts sheet lists the Playground's editing keys", async ({
  page,
}) => {
  const api = createApiFixture();
  await api.attach(page);
  const playground = await openPlayground(page, api);
  await expect(playground.locator("textarea").first()).toBeVisible();
  await page.evaluate(() =>
    (document.activeElement as HTMLElement | null)?.blur(),
  );
  await page.keyboard.press("?");
  const sheet = page.getByRole("dialog");
  await expect(sheet).toContainText("在空輸入框編輯上一則提示");
  await expect(sheet).toContainText("儲存編輯後的提示並重新送出");
  await expect(sheet).toContainText("提示換行");
});

// Design-review shots (off unless S48_SHOTS=<dir>): history library with search and rename, several files, the shortcuts sheet.
test("shots: history library, several files, shortcuts", async ({ page }) => {
  test.skip(!process.env.S48_SHOTS, "set S48_SHOTS=<dir> to take the shots");
  const width = Number(process.env.S48_WIDTH ?? 1344);
  const theme = process.env.S48_THEME ?? "light";
  await page.setViewportSize({ width, height: 900 });
  await page.addInitScript(
    (t) => localStorage.setItem("yunshu.console.theme", t),
    theme,
  );
  const api = createApiFixture();
  for (const m of api.models)
    Object.assign(m, { kind: "vlm", input_modalities: ["text", "image"] });
  await api.attach(page);
  const playground = await openPlayground(page, api);
  const tag = `parity2-${theme}-${width}`;
  for (const q of ["alpha question", "beta question"]) {
    await playground.locator("textarea").first().fill(q);
    await page.getByRole("button", { name: "傳送", exact: true }).click();
    await expect(playground).toContainText("is four.");
    await page.getByRole("link", { name: /^新對話/ }).click();
  }
  const library = historyList(page);
  await library.getByRole("searchbox", { name: "搜尋對話" }).fill("question");
  await library.getByRole("button", { name: "更多動作" }).first().click();
  await page.getByRole("menuitem", { name: "重新命名" }).click();
  await shotIf(page, `${tag}-library`);
  await page.keyboard.press("Escape");
  await page.evaluate(() => {
    const png = Uint8Array.from(
      atob(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==",
      ),
      (c) => c.charCodeAt(0),
    );
    const dt = new DataTransfer();
    dt.items.add(new File([png], "diagram.png", { type: "image/png" }));
    dt.items.add(new File(["x"], "notes.txt", { type: "text/plain" }));
    dt.items.add(new File(["x"], "report.pdf", { type: "application/pdf" }));
    document
      .querySelector('[data-testid="playground"] textarea')!
      .dispatchEvent(
        Object.assign(new Event("paste", { bubbles: true, cancelable: true }), {
          clipboardData: dt,
        }),
      );
  });
  await expect(
    playground
      .getByRole("list", { name: "待傳送的檔案" })
      .getByRole("listitem"),
  ).toHaveCount(3);
  await shotIf(page, `${tag}-files`);
  await page.evaluate(() =>
    (document.activeElement as HTMLElement | null)?.blur(),
  );
  await page.keyboard.press("?");
  await expect(page.getByRole("dialog")).toBeVisible();
  await page.waitForTimeout(700);
  await shotIf(page, `${tag}-shortcuts`);
});

test("branch from an earlier reply: the chat ends there, the whole one stays in the history", async ({
  page,
}) => {
  const api = createApiFixture();
  await api.attach(page);
  const playground = await openPlayground(page, api);
  const box = playground.locator("textarea").first();
  for (const text of ["first turn", "second turn"]) {
    await box.fill(text);
    await page.getByRole("button", { name: "傳送", exact: true }).click();
    await expect(page.getByRole("button", { name: "停止生成" })).toHaveCount(
      0,
      { timeout: 20_000 },
    );
    await expect(playground).toContainText(text);
  }
  // only an earlier reply offers it: at the last one it would be the whole chat again
  const more = page
    .locator('[data-yunui="chat-message"]')
    .getByRole("button", { name: "更多動作" });
  const branch = page.getByRole("menuitem", { name: "建立分支" });
  await more.last().click();
  await expect(branch).toHaveCount(0);
  await page.keyboard.press("Escape");
  await expect(page.getByRole("menu")).toHaveCount(0);
  await more.first().click();
  await branch.click();
  await expect(playground).not.toContainText("second turn");
  await expect(playground).toContainText("first turn");
  await expect(historyList(page).locator("[data-id]")).toHaveCount(2);
});

for (const iconStatus of [200, 404])
  test(`a reply with more source sites than the icon cache does not refetch them forever (${iconStatus})`, async ({
    page,
  }) => {
    const api = createApiFixture();
    await api.attach(page);
    let icons = 0;
    await page.route("**/v1/yunshu/icons/site/**", (route) => {
      icons += 1;
      return route.fulfill({
        status: iconStatus,
        contentType: "image/png",
        body:
          iconStatus === 200
            ? Buffer.from(
                "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==",
                "base64",
              )
            : "",
      });
    });
    const playground = await openPlayground(page, api);
    await pickDialect(page, playground, "Responses");
    await openWebSearchPanel(page);
    const annotations = Array.from(
      { length: 205 },
      (_, i) =>
        [
          "response.output_text.annotation.added",
          {
            type: "response.output_text.annotation.added",
            annotation: {
              type: "url_citation",
              url: `https://site-${i}.example.com/page`,
              title: `Source ${i}`,
            },
          },
        ] as const,
    );
    await page.route("**/v1/responses", (route) =>
      route.fulfill({
        status: 200,
        contentType: "text/event-stream",
        body: searchSse([
          [
            "response.output_text.delta",
            {
              type: "response.output_text.delta",
              delta: "A many-source reply.",
            },
          ],
          ...annotations,
          [
            "response.completed",
            { type: "response.completed", response: { output: [] } },
          ],
        ]),
      }),
    );
    await playground.locator("textarea").first().fill("Compare these sources");
    await page.getByRole("button", { name: "傳送", exact: true }).click();
    await expect(playground).toContainText("A many-source reply.");
    await expect(playground.getByTestId("agent-reply-sources")).toContainText(
      "205",
    );
    await expect.poll(() => icons).toBeGreaterThanOrEqual(200);
    // A suspended initial tree may remount and retry evicted sites. Once mounted, both successful and failed lookups
    // must settle, rather than each new paint starting the same 205 requests again.
    await page.waitForTimeout(1000);
    // the last sites may still be tried once more: wait until a whole second passes without a request
    let settled = -1;
    await expect
      .poll(
        () => {
          const quiet = icons === settled;
          settled = icons;
          return quiet;
        },
        { intervals: [1000], timeout: 15000 },
      )
      .toBe(true);
    await page.waitForTimeout(1000);
    expect(icons).toBe(settled);
    expect(icons).toBeLessThanOrEqual(2 * 205);
  });
