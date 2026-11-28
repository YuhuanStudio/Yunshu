import { expect, test, type Page, type Route } from "@playwright/test";

// `#/logs` once the shell routes it; R63_LOGS_URL points at a standalone mount while it does not.
const LOGS_URL = process.env.R63_LOGS_URL ?? "/console/#/logs";

const json = (route: Route, body: unknown, status = 200) =>
  route.fulfill({
    status,
    contentType: "application/json",
    body: JSON.stringify(body),
  });

const T = 1_800_000_000;
const rec = (id: number, level: string, msg: string) => ({
  id,
  t: T + id,
  level,
  logger: id % 2 ? "yunshu.engine" : "uvicorn.access",
  msg,
});
const base = [
  ...Array.from({ length: 700 }, (_, i) =>
    rec(100 + i, "INFO", `warm ${i} ` + "x".repeat((i * 37) % 260)),
  ),
  rec(1, "INFO", "model loaded org/qwen-mlx"),
  rec(2, "WARNING", "memory pressure 0.91"),
  rec(3, "ERROR", "request failed: Authorization: [redacted]"),
  ...Array.from({ length: 60 }, (_, i) => rec(4 + i, "INFO", `step ${i}`)),
];

async function mock(
  page: Page,
  opts: { logs?: "ok" | 404 | 403; rows?: ReturnType<typeof rec>[] } = {},
) {
  const rowsAll = opts.rows ?? base;
  // The ring's newest id, as the real server reports it (the live batches below raise it).
  const state = { high: rowsAll.length };
  const calls: string[] = [];
  const queue: ReturnType<typeof rec>[] = [];
  const pageErrors: string[] = [];
  page.on("pageerror", (e) => pageErrors.push(e.message));
  await page.addInitScript(() => {
    (window as unknown as { __copied: string[] }).__copied = [];
    Object.defineProperty(navigator, "clipboard", {
      configurable: true,
      value: {
        writeText: async (v: string) =>
          (window as unknown as { __copied: string[] }).__copied.push(v),
      },
    });
  });
  await page.route("**/v1/**", (route) => {
    const url = new URL(route.request().url());
    if (url.pathname === "/v1/yunshu/logs/stream") {
      calls.push(`stream ${url.search}`);
      if (opts.logs === 404) return json(route, { detail: "nf" }, 404);
      const body =
        ": keepalive\n\n" +
        queue
          .splice(0)
          .map((r) => (state.high = Math.max(state.high, r.id)) && r)
          .map((r) => `id: ${r.id}\ndata: ${JSON.stringify(r)}\n\n`)
          .join("");
      return route.fulfill({
        status: 200,
        contentType: "text/event-stream",
        body,
      });
    }
    if (url.pathname === "/v1/yunshu/logs") {
      calls.push(`logs ${url.search}`);
      if (opts.logs === 404) return json(route, { detail: "nf" }, 404);
      if (opts.logs === 403) return json(route, { detail: "admin" }, 403);
      const level = url.searchParams.get("level");
      const q = url.searchParams.get("q");
      const rank: Record<string, number> = { INFO: 20, WARNING: 30, ERROR: 40 };
      const rows = rowsAll.filter(
        (r) =>
          (!level || rank[r.level] >= rank[level]) && (!q || r.msg.includes(q)),
      );
      return json(route, {
        records: rows,
        next_id: state.high,
        dropped: 0,
        capacity: 2000,
        server_time: T + 70,
      });
    }
    return json(route, { detail: "nf" }, 404);
  });
  return { calls, queue, pageErrors, state };
}

test("a live tail does not move the rows above it (layout shift stays near zero, also across the window trim)", async ({
  page,
}) => {
  await page.setViewportSize({ width: 1440, height: 1000 });
  await page.addInitScript(() => {
    (window as any).__ls = [];
    new PerformanceObserver((l) => {
      for (const e of l.getEntries() as any[])
        if (!e.hadRecentInput)
          (window as any).__ls.push({
            v: e.value,
            t: Math.round(e.startTime),
            s: e.sources.map(
              (x: any) =>
                `${x.node?.nodeName}.${String(x.node?.className || "").slice(0, 28)} y${Math.round(x.previousRect.y)}->${Math.round(x.currentRect.y)} h${Math.round(x.previousRect.height)}->${Math.round(x.currentRect.height)}`,
            ),
          });
    }).observe({ type: "layout-shift", buffered: true });
  });
  const m = await mock(page);
  await page.goto(LOGS_URL);
  await expect(page.getByTestId("logs").getByText("step 59")).toBeVisible();
  await page.waitForTimeout(1500);
  const before = await page.evaluate(() => (window as any).__ls.length);
  for (let i = 0; i < 24; i++) {
    m.queue.push(
      rec(1000 + i, "INFO", `live ${i} ` + "y".repeat((i * 53) % 240)),
    );
    await page.waitForTimeout(500);
  }
  await page.waitForTimeout(1500);
  const ls = await page.evaluate((b) => (window as any).__ls.slice(b), before);
  const cls = ls.reduce((a: number, e: any) => a + e.v, 0);
  const rowShifts = ls.filter((e: any) =>
    e.s.some((x: string) => x.startsWith("DIV.group")),
  );
  expect(
    rowShifts,
    `rows moved: ${JSON.stringify(rowShifts.slice(0, 2))}`,
  ).toEqual([]);
  expect(cls).toBeLessThan(0.02);
  // enough appended rows to pass the trim point (3 x the window): still no row moves
  const mark = await page.evaluate(() => (window as any).__ls.length);
  for (let b = 0; b < 14; b++) {
    for (let i = 0; i < 50; i++)
      m.queue.push(
        rec(
          2000 + b * 50 + i,
          "INFO",
          `burst ${b}-${i} ` + "z".repeat((i * 41) % 200),
        ),
      );
    await page.waitForTimeout(450);
  }
  await page.waitForTimeout(1500);
  const more = await page.evaluate((b) => (window as any).__ls.slice(b), mark);
  const moved = more.filter((e: any) =>
    e.s.some((x: string) => x.startsWith("DIV.group")),
  );
  expect(
    moved,
    `rows moved across the trim: ${JSON.stringify(moved.slice(0, 2))}`,
  ).toEqual([]);
});
