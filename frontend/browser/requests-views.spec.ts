import { expect, test, type Page } from "@playwright/test";
import { installTables, json } from "./support/tables-fixture";

// The three views of the request list (進行中 / 已結束 / 全部) are one layout: the toolbar, every control in it, the
// column heads and the first cell stand in the same place with no rows, one row and many, and while live rows come and
// go. A row is one height whatever it holds, and a row without a model lines up like one with a model.
test.use({ launchOptions: { ignoreDefaultArgs: ["--hide-scrollbars"] } });

const VIEWS = ["進行中", "已結束", "全部"] as const;

const live = (i: number, extra: Record<string, unknown> = {}) => ({
  request_id: `req_live${String(i).padStart(20, "0")}`,
  elapsed_s: 3 + i,
  phase: "decode",
  model: "org/qwen-mlx",
  class: "interactive",
  prompt_tokens: 600,
  cached_tokens: 200,
  completion_tokens: 42,
  tokens_per_second: 28.5,
  ...extra,
});
const many = [
  live(1),
  live(2, {
    phase: "queued",
    class: "background",
    queue_reason: "background",
  }),
  live(3, { phase: "queued", queue_reason: "memory", model: undefined }),
  live(4, { phase: "prefill", class: "background", percent: 62 }),
];
const done = (i: number) => ({
  request_id: `req_done${String(i).padStart(20, "0")}`,
  // finished a minute ago and earlier: a live row that has waited an hour is older than all of them
  t: Date.now() / 1000 - 60 - i * 7,
  t0_wall: Date.now() / 1000 - 70 - i * 7,
  path: "/v1/chat/completions",
  model: i % 3 === 1 ? undefined : "org/qwen-mlx",
  class: i % 4 === 0 ? "background" : "interactive",
  status: i % 5 === 0 ? 500 : 200,
  finish_reason: "stop",
  offsets_ms: { arrive: 0, admit: 40, first_token: 340, done: 2360 },
  ttft_ms: 300 + i,
  prompt_tokens: 4000,
  cached_tokens: 1000,
  completion_tokens: 80,
  decode_tps: 40,
  cancelled: i % 7 === 0,
});

async function open(
  page: Page,
  width: number,
  items: () => unknown[],
  finished: number,
) {
  await page.setViewportSize({ width, height: 900 });
  await installTables(page.context());
  await page.route("**/v1/yunshu/status", (r) => {
    const rows = items() as { phase: string }[];
    const count = (p: string) => rows.filter((x) => x.phase === p).length;
    return r.fulfill(
      json({
        object: "yunshu.status",
        version: "fixture-1.0",
        state: "ready",
        observe: true,
        uptime_s: 93_784,
        load_error: null,
        last: null,
        models: [],
        memory: { active_gb: 25, cache_gb: 2, peak_gb: 30, total_gb: 64 },
        requests: {
          active: rows.length,
          queued: count("queued"),
          prefill: count("prefill"),
          decode: count("decode"),
          items: rows,
        },
        throughput: {
          window_s: 60,
          requests: 4,
          prompt_tokens: 4000,
          completion_tokens: 800,
          live_decode_tps: null,
          cold_prefill_tps: null,
          window_decode_tps: 35,
        },
      }),
    );
  });
  await page.route("**/v1/yunshu/requests/recent*", (r) =>
    r.fulfill(
      json({
        object: "list",
        data: Array.from({ length: finished }, (_, i) => done(i + 1)),
        count: finished,
        capacity: 512,
      }),
    ),
  );
  await page.goto("/console/#/requests");
  await expect(page.getByTestId("requests-toolbar")).toBeVisible({
    timeout: 25_000,
  });
}

/** Boxes of everything that must stand still between the views. */
const boxes = (page: Page) =>
  page.evaluate(() => {
    const box = (el: Element) => {
      const r = el.getBoundingClientRect();
      return [r.x, r.y, r.width, r.height].map((v) => Math.round(v * 10) / 10);
    };
    const toolbar = document.querySelector('[data-testid="requests-toolbar"]')!;
    const list = document.querySelector("[data-live-list]")!;
    const shown = (el: Element) => (el as HTMLElement).offsetWidth > 0;
    const first = list.querySelector("tbody tr[data-request-id]");
    return {
      search: box(document.querySelector('[data-testid="requests"] input')!),
      toolbar: box(toolbar),
      controls: [...toolbar.querySelectorAll("button")].filter(shown).map(box),
      heads: [...list.querySelectorAll("thead th")].filter(shown).map(box),
      first: first ? box([...first.children].filter(shown)[0]) : null,
    };
  });

async function view(page: Page, name: string) {
  await page.getByRole("tab", { name, exact: true }).click();
  await page.waitForTimeout(500);
}

const DATA = {
  "no rows": { items: [], finished: 0 },
  "one row": { items: [live(1)], finished: 1 },
  "many rows": { items: many, finished: 14 },
};

for (const width of [1440, 1024, 390])
  for (const [name, data] of Object.entries(DATA))
    test(`the three views are one layout, ${name} at ${width}`, async ({
      page,
    }) => {
      await open(page, width, () => data.items, data.finished);
      await view(page, "進行中");
      if (data.items.length)
        await expect(
          page.locator(`tr[data-request-id="${data.items[0].request_id}"]`),
        ).toBeVisible();
      await page.waitForTimeout(1000);
      const seen = [];
      const heights = new Set<number>();
      for (const v of VIEWS) {
        await view(page, v);
        seen.push(await boxes(page));
        for (const h of await page
          .locator("tr[data-request-id]")
          .evaluateAll((rows) =>
            rows.map((r) => Math.round(r.getBoundingClientRect().height)),
          ))
          heights.add(h);
      }
      const [active, complete, all] = seen;
      // the rows were really there: running ones and finished ones
      expect(!!active.first).toBe(data.items.length > 0);
      expect(!!complete.first).toBe(data.finished > 0);
      // the first row is there only where the view has rows
      const still = ({ first: _, ...rest }: (typeof seen)[number]) => rest;
      expect(still(complete)).toEqual(still(active));
      expect(still(all)).toEqual(still(active));
      const firsts = seen.map((s) => s.first).filter(Boolean);
      for (const f of firsts) expect(f).toEqual(firsts[0]);
      expect([...heights].length, `row heights ${[...heights]}`).toBeLessThan(
        2,
      );
    });

test("live rows come and go and nothing in the toolbar or the heads moves", async ({
  page,
}) => {
  let n = 0;
  // 4, then 2, then none, then 3 rows
  const sizes = [4, 2, 0, 3];
  let size = 4;
  await open(page, 1440, () => many.slice(0, size), 6);
  await view(page, "進行中");
  await page.waitForTimeout(1000);
  const before = await boxes(page);
  // The web's CLS over the page itself. The shell's status band is left out: its words change with the engine's state.
  await page.evaluate(() => {
    const w = window as unknown as { cls: number };
    w.cls = 0;
    if (!PerformanceObserver.supportedEntryTypes.includes("layout-shift"))
      return;
    const band = document.querySelector('[data-testid="status-band"]');
    new PerformanceObserver((list) => {
      for (const e of list.getEntries() as unknown as {
        value: number;
        hadRecentInput: boolean;
        sources: {
          node?: Node;
          previousRect: DOMRect;
          currentRect: DOMRect;
        }[];
      }[]) {
        // a source that did not move (text changed in place) or lives in the shell's band
        const moved = e.sources.filter(
          (s) =>
            !(s.node && band?.contains(s.node)) &&
            (s.previousRect.x !== s.currentRect.x ||
              s.previousRect.y !== s.currentRect.y),
        );
        if (!e.hadRecentInput && moved.length) w.cls += e.value;
      }
    }).observe({ type: "layout-shift" });
  });
  while (n < sizes.length) {
    size = sizes[n++];
    await page.waitForTimeout(2200);
    const now = await boxes(page);
    const { first: a, ...was } = before;
    const { first: b, ...is } = now;
    expect(is).toEqual(was);
    if (a && b) expect(b).toEqual(a);
  }
  expect(
    await page.evaluate(() => (window as unknown as { cls: number }).cls),
  ).toBe(0);
});

test("全部 holds the running and the finished rows, the running ones on top", async ({
  page,
}) => {
  // one of them has waited longer than every finished request is old
  const items = [...many, live(5, { elapsed_s: 3966 })];
  await open(page, 1440, () => items, 60);
  await view(page, "全部");
  const ids = () =>
    page
      .locator("tr[data-request-id]")
      .evaluateAll((rows) =>
        rows.map((r) => r.getAttribute("data-request-id")!),
      );
  await expect.poll(async () => (await ids()).length).toBeGreaterThan(5);
  const shown = await ids();
  expect(new Set(shown.slice(0, items.length))).toEqual(
    new Set(items.map((i) => i.request_id)),
  );
  expect(shown.slice(items.length).every((i) => i.startsWith("req_done"))).toBe(
    true,
  );
  // one format for a duration, live or finished, and it stays inside its column
  const row = page.locator(`tr[data-request-id="${items[4].request_id}"]`);
  await expect(row).toContainText("1h\u00a06m");
  await expect(page.locator("[data-live-list]")).not.toContainText(
    /[0-9] ?(秒|分鐘|小時)/,
  );
  for (const width of [1024, 1440]) {
    await page.setViewportSize({ width, height: 900 });
    const spill = await page.evaluate(
      () =>
        [...document.querySelectorAll("tr[data-request-id] td")].filter(
          (td) => td.scrollWidth > td.clientWidth + 1 && td.clientWidth > 0,
        ).length,
    );
    expect(spill, `cells that spill at ${width}`).toBe(0);
  }
});

test("on a phone the lamp is first, readings are whole and rows are one height", async ({
  page,
}) => {
  await open(page, 390, () => many, 14);
  await view(page, "全部");
  await expect(page.locator("tr[data-request-id]").first()).toBeVisible();
  const rows = await page.locator("tr[data-request-id]").evaluateAll((all) =>
    all.map((tr) => {
      const x = (q: string) => tr.querySelector(q)!.getBoundingClientRect();
      const line = [...tr.querySelectorAll("p")].find((p) => p.offsetHeight)!;
      const box = line.getBoundingClientRect();
      // a reading is either on the line or wholly on the hidden one below it: never cut
      const cut = [...line.children].some((c) => {
        const r = c.getBoundingClientRect();
        return (
          r.width > 0 && r.top < box.bottom - 1 && r.right > box.right + 0.5
        );
      });
      return {
        lampFirst:
          x("[data-state-cell] [role=img]").right <= x("[data-icon-slot]").left,
        cut,
        height: Math.round(tr.getBoundingClientRect().height),
        gap: Math.round(x("[data-open-detail]").left - box.right),
      };
    }),
  );
  expect(rows.every((r) => r.lampFirst)).toBe(true);
  expect(rows.some((r) => r.cut)).toBe(false);
  expect(new Set(rows.map((r) => r.height)).size).toBe(1);
  // the text runs up to the detail button
  for (const r of rows) expect(r.gap).toBeLessThanOrEqual(20); // the two cells' padding
});

test("the lamp says state and class; rows are one line and line up", async ({
  page,
}) => {
  await open(page, 1440, () => many, 14);
  await view(page, "進行中");
  const row = (i: number) =>
    page.locator(`tr[data-request-id="${many[i].request_id}"]`);
  const lamp = (i: number) => row(i).locator("[data-state-cell] [role=img]");
  await expect(lamp(0)).toHaveAttribute("aria-label", "解碼");
  await expect(lamp(0)).toHaveAttribute("data-shape", "solid");
  await expect(lamp(1)).toHaveAttribute(
    "aria-label",
    "等其他請求先完成 · 可以等",
  );
  await expect(lamp(1)).toHaveAttribute("data-shape", "paused");
  await expect(lamp(2)).toHaveAttribute("aria-label", "排隊 · 等記憶體");
  await expect(lamp(2)).toHaveAttribute("data-shape", "paused");
  await expect(lamp(3)).toHaveAttribute("aria-label", "預填 · 可以等");
  await expect(lamp(3)).toHaveAttribute("data-shape", "ring");
  await lamp(1).hover();
  // Under React StrictMode (the dev server) YunUI's resting tooltip drops the first hover; a built console opens on it.
  await page.mouse.move(0, 0);
  await lamp(1).hover();
  await expect(page.getByRole("tooltip")).toHaveText(
    "等其他請求先完成 · 可以等",
  );
  // no second text line under a name
  await expect(
    page.getByTestId("request-identity").getByText("可以等"),
  ).toHaveCount(0);
  const place = (i: number) =>
    row(i).evaluate((tr) => {
      const icon = tr.querySelector(
        "[data-testid=request-identity] [data-icon-slot]",
      )!;
      const name = tr.querySelector("[data-entity-name]")!;
      const a = icon.getBoundingClientRect(),
        b = name.getBoundingClientRect(),
        r = tr.getBoundingClientRect();
      return [a.x, a.width, a.height, a.y - r.y, b.x, b.y - r.y, r.height];
    });
  // row 2 has no reported model
  await expect(row(2)).toContainText("模型未回報");
  await expect.poll(() => place(2)).toEqual(await place(0));
  // the detail keeps the words
  await row(1).getByRole("button", { name: "詳情" }).click();
  await expect(page.getByTestId("request-state")).toContainText("可以等");
});
