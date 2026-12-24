import { expect, test } from "@playwright/test";
import { installEngine, status } from "./support/chat-fixture";

// Thirty arrivals in ten seconds, a model load, and one lost event connection. Chromium
// exposes the Layout Instability API; WebKit does not expose layout-shift entries.
for (const width of [390, 820, 1440])
  for (const route of ["overview", "requests", "playground"]) {
    test(`${width} ${route}: burst traffic stays below 0.05 CLS`, async ({
      page,
      browserName,
    }) => {
      test.skip(
        browserName !== "chromium",
        "Layout Instability API is unavailable in WebKit",
      );
      test.setTimeout(45_000);
      await page.setViewportSize({ width, height: 900 });
      await installEngine(page, { current: { words: 150, every: 100 } });
      await page.addInitScript((initial) => {
        const w = window as any;
        w.__burst = false;
        w.__shifts = 0;
        w.__moves = [];
        w.__opens = 0;
        w.__arrivals = 0;
        new PerformanceObserver((list) => {
          for (const e of list.getEntries() as any)
            if (!e.hadRecentInput) {
              w.__shifts += e.value;
              w.__moves.push({
                value: e.value,
                sources: e.sources?.map((s: any) => ({
                  tag: s.node?.tagName,
                  cls: s.node?.className,
                  before: s.previousRect,
                  after: s.currentRect,
                })),
              });
            }
        }).observe({ type: "layout-shift", buffered: true });
        const original = window.fetch.bind(window),
          encoder = new TextEncoder();
        window.fetch = async (input, init) => {
          const url = new URL(
            typeof input === "string"
              ? input
              : input instanceof URL
                ? input.href
                : input.url,
            location.href,
          );
          if (url.pathname !== "/v1/yunshu/events")
            return original(input, init);
          w.__opens++;
          const connection = w.__opens;
          return new Response(
            new ReadableStream({
              async start(controller) {
                const send = (event: string, data: unknown) =>
                  controller.enqueue(
                    encoder.encode(
                      `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`,
                    ),
                  );
                send("hello", { boot_id: "burst" });
                while (!w.__burst) await new Promise((r) => setTimeout(r, 50));
                let previous = 0;
                while (w.__arrivals < 30) {
                  await new Promise((r) => setTimeout(r, 100));
                  const n = Math.min(
                    30,
                    Math.floor((Date.now() - w.__burstAt) / 333) + 1,
                  );
                  if (n === previous) continue;
                  previous = w.__arrivals = n;
                  const items = Array.from(
                    { length: Math.min(n, 6) },
                    (_, i) => ({
                      request_id: `burst-${n - i}`,
                      model: initial.models[0].id,
                      phase: "decode",
                      elapsed_s: i,
                      completion_tokens: i * 10,
                      tokens_per_second: 40,
                    }),
                  );
                  send("status", {
                    d: {
                      ...initial,
                      models: initial.models.map((m, i) =>
                        i === 1
                          ? { ...m, loaded: n > 18, loading: n <= 18 }
                          : m,
                      ),
                      requests: {
                        ...initial.requests,
                        active: items.length,
                        decode: items.length,
                        items,
                      },
                    },
                  });
                  const rows = Array.from({ length: n }, (_, i) => ({
                    request_id: `finished-${i}`,
                    model: initial.models[0].id,
                    path: "/v1/chat/completions",
                    status: 200,
                    t: Date.now() / 1000,
                    t0_wall: Date.now() / 1000 - 1,
                    prompt_tokens: 20,
                    completion_tokens: 30,
                    ttft_ms: 100,
                  }));
                  send("requests", {
                    d: {
                      object: "list",
                      data: rows,
                      count: n,
                      capacity: 512,
                      boot_id: "burst",
                      latest_seq: n,
                    },
                  });
                  if (connection === 1 && n >= 12) {
                    controller.close();
                    return;
                  }
                }
                controller.close();
              },
            }),
            { headers: { "Content-Type": "text/event-stream" } },
          );
        };
      }, status);
      await page.goto(`/console/#/${route}`);
      if (route === "playground") {
        await page.locator("textarea").first().fill("Hello");
        await page
          .getByRole("button", { name: "傳送測試", exact: true })
          .click();
      }
      await page.waitForTimeout(2000);
      await page.evaluate(() => {
        const w = window as any;
        w.__shifts = 0;
        w.__burstAt = Date.now();
        w.__burst = true;
      });
      await expect
        .poll(() => page.evaluate(() => (window as any).__arrivals), {
          timeout: 25_000,
        })
        .toBe(30);
      const result = await page.evaluate(() => ({
        cls: (window as any).__shifts,
        moves: (window as any).__moves,
        opens: (window as any).__opens,
      }));
      console.log(
        JSON.stringify({ width, route, cls: result.cls, opens: result.opens }),
      );
      expect(result.opens).toBeGreaterThanOrEqual(2);
      expect(
        result.cls,
        `${width} ${route}: ${JSON.stringify(result.moves)}`,
      ).toBeLessThan(0.05);
    });
  }
