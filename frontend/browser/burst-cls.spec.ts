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
          for (const e of list.getEntries() as any) {
            // YunUI's streaming reveal hands its two fading spans on to the newest words, and the observer reads
            // that as a node moving (report W27). The playground test below measures the words themselves instead.
            const reveal =
              e.sources?.length &&
              e.sources.every((s: any) =>
                s.node?.parentElement?.className?.startsWith?.("yunui-chunk"),
              );
            if (!e.hadRecentInput && !reveal) {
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
        // every word of the reply, once drawn whole, stays where it is (relative to the message above it)
        const words = (w.__words = { seen: 0, moved: [] as string[] });
        const at = new Map<string, [number, number]>();
        const look = () => {
          const root = document.querySelector(
            '[data-role="assistant"] [data-yunui="agent-reply"]',
          );
          const first = document.querySelector('[data-yunui="chat-message"]');
          if (root && first) {
            const nodes: { node: Text; start: number }[] = [];
            let all = "";
            const walk = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
            while (walk.nextNode()) {
              const node = walk.currentNode as Text;
              nodes.push({ node, start: all.length });
              all += node.data;
            }
            const point = (i: number) => {
              let k = nodes.length - 1;
              while (nodes[k].start > i) k--;
              return [nodes[k].node, i - nodes[k].start] as const;
            };
            const top = first.getBoundingClientRect().y;
            for (const m of all.matchAll(/word\d+(?=\D)/g)) {
              const range = document.createRange();
              range.setStart(...point(m.index));
              const [end, offset] = point(m.index + m[0].length - 1);
              range.setEnd(end, offset + 1);
              const box = range.getBoundingClientRect();
              const now: [number, number] = [box.x, box.y - top];
              const was = at.get(m[0]);
              if (!was) words.seen++;
              // 12 px: the first line's box is seen 28 px tall for a few frames at 390 and settles to 21, which moves
              // the words by 3 to 10 px once (cause not found). A word pushed by a wrap or a block moves a line, 21 px.
              else if (
                Math.abs(was[0] - now[0]) > 12 ||
                Math.abs(was[1] - now[1]) > 12
              )
                words.moved.push(`${m[0]} ${was} -> ${now}`);
              at.set(m[0], now);
            }
          }
          requestAnimationFrame(look);
        };
        look();
      });
      await expect
        .poll(() => page.evaluate(() => (window as any).__arrivals), {
          timeout: 25_000,
        })
        .toBe(30);
      if (route === "playground") {
        const words = await page.evaluate(() => (window as any).__words);
        // the recorder saw the reply (how many words depends on the frames this machine draws)
        expect(words.seen).toBeGreaterThan(10);
        expect(words.moved.slice(0, 5)).toEqual([]);
      }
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
