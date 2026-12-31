import { expect, test, type Page } from "@playwright/test";
import { status } from "./support/chat-fixture";

// The Requests page with little to show stays small, and requests that come and go move nothing on it.
const ID = "req_bde399bedaeb4c589b0808a0f1e2d3c4";
const finished = (n: number) =>
  Array.from({ length: n }, (_, i) => ({
    seq: i + 1,
    request_id: i === n - 1 ? ID : `req_${i}aaaaaaaaaaaaaaaaaaaaaaaa`,
    model: "Qwen3.8-27B",
    path: "/v1/chat/completions",
    status: 200,
    outcome: "completed",
    finish_reason: "stop",
    t: 1_800_000_000 + i,
    t0_wall: 1_799_999_999 + i,
    prompt_tokens: 100,
    completion_tokens: 20,
    ttft_ms: 31.5,
    total_ms: 900,
    offsets_ms: {
      admit: 5,
      prefill_start: 10,
      first_token: 31.5,
      last_token: 890,
      done: 900,
    },
  }));

async function open(page: Page, state: { running: number; done: number }) {
  await page.route("**/v1/**", (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path === "/v1/yunshu/status")
      return route.fulfill({
        json: {
          ...status,
          observe: true,
          requests: {
            ...status.requests,
            active: state.running,
            decode: state.running,
            items: Array.from({ length: state.running }, (_, k) => ({
              request_id: `req_run_${k}`,
              model: "Qwen3.8-27B",
              phase: "decode",
              elapsed_s: 3,
              completion_tokens: 80,
              tokens_per_second: 40,
            })),
          },
        },
      });
    if (path === "/v1/yunshu/requests/recent") {
      const data = finished(state.done);
      return route.fulfill({
        json: {
          object: "list",
          data: [...data].reverse(),
          count: data.length,
          capacity: 512,
          boot_id: "b",
          latest_seq: data.length,
        },
      });
    }
    return route.fulfill({ status: 404, json: { detail: "fixture" } });
  });
  await page.route("**/debug/**", (route) =>
    route.fulfill({ json: { active: 0, in_flight: [] } }),
  );
  await page.goto("/console/#/requests");
}

test("two finished requests: a short list, one line of debug data, no chart of two bars", async ({
  page,
}) => {
  await page.setViewportSize({ width: 1440, height: 1200 });
  await open(page, { running: 0, done: 2 });
  await expect(page.locator("tr[data-request-id]")).toHaveCount(2);
  const box = async (sel: string) =>
    (await page.locator(sel).first().boundingBox())!;
  expect((await box("[data-live-list]")).height).toBeLessThan(230);
  const debug = page.getByTestId("observe-panel");
  await expect(debug).toContainText("沒有進行中的請求");
  await expect(debug.getByTestId("observe-toggle")).toBeVisible();
  expect((await debug.boundingBox())!.height).toBeLessThan(70);
  await expect(page.getByTestId("latency-distribution")).toHaveCount(0);
  // the rest of the footer is behind its control
  await expect(page.getByTestId("archive-controls")).toBeHidden();
  await page.getByRole("button", { name: "關於這份紀錄" }).click();
  await expect(page.getByTestId("archive-controls")).toBeVisible();
});

for (const width of [390, 1440])
  test(`the detail says the state once and the id on one line at ${width} px`, async ({
    page,
  }) => {
    await page.setViewportSize({ width, height: 900 });
    await open(page, { running: 0, done: 2 });
    await page.getByRole("button", { name: "詳情" }).first().click();
    const state = page.getByTestId("request-state");
    await expect(state).toHaveText("自然結束");
    await expect(state).toHaveCount(1);
    const id = page.locator(
      "[data-yunui=trace-inspector] [data-yunui=id-badge]",
    );
    await expect(id).toContainText(ID.slice(-6));
    expect((await id.boundingBox())!.height).toBeLessThan(22);
  });

for (const width of [1100, 1440])
  test(`a request of an earlier day: its date, its model and its whole timeline fit at ${width} px`, async ({
    page,
  }) => {
    await page.setViewportSize({ width, height: 1200 });
    await open(page, { running: 0, done: 2 });
    const row = page.locator("tr[data-request-id]").first();
    const time = row.locator("td").nth(1).locator("span").first();
    await expect(time).toContainText("/");
    const at = (await time.boundingBox())!;
    const next = (await row.locator("td").nth(2).boundingBox())!;
    expect(at.x + at.width).toBeLessThan(next.x);
    const name = row.locator("[data-entity-name]");
    expect(
      await name.evaluate((e) => e.scrollWidth - e.clientWidth),
    ).toBeLessThanOrEqual(1);
    await page.getByRole("button", { name: "詳情" }).first().click();
    const axis = page.locator(".request-trace .overflow-x-auto").first();
    await expect(axis).toBeVisible();
    expect(
      await axis.evaluate((e) => e.scrollWidth - e.clientWidth),
    ).toBeLessThanOrEqual(1);
  });

for (const width of [390, 1440])
  test(`under load, requests that come and go move nothing at ${width} px`, async ({
    page,
    browserName,
  }) => {
    test.skip(browserName !== "chromium", "layout-shift is Chromium's");
    test.setTimeout(60_000);
    await page.setViewportSize({ width, height: 1600 });
    await page.addInitScript(() => {
      const w = window as unknown as { __cls: number; __moved: string[] };
      w.__cls = 0;
      w.__moved = [];
      new PerformanceObserver((l) => {
        for (const e of l.getEntries() as unknown as {
          value: number;
          sources: {
            node?: Element;
            previousRect: DOMRect;
            currentRect: DOMRect;
          }[];
        }[]) {
          w.__cls += e.value;
          for (const x of e.sources)
            w.__moved.push(
              `${x.node?.textContent?.slice(0, 40)} ${x.previousRect.y}->${x.currentRect.y}`,
            );
        }
      }).observe({ type: "layout-shift", buffered: true });
    });
    // a request runs already: from then on the list has its full room, however many come
    const state = { running: 1, done: 5 };
    await open(page, state);
    await page.getByRole("tab", { name: "進行中", exact: true }).click();
    await expect(page.locator("tr[data-request-id]")).toHaveCount(1);
    await page.waitForTimeout(1500);
    // the room the list keeps holds eight of the phone's taller rows
    for (const running of [6, 2, width < 768 ? 8 : 9, 0]) {
      await page.evaluate(() => {
        (window as unknown as { __cls: number; __moved: string[] }).__cls = 0;
      });
      state.running = running;
      await expect(page.locator("tr[data-request-id]")).toHaveCount(running, {
        timeout: 15_000,
      });
      await page.waitForTimeout(1500);
      const [cls, moved] = await page.evaluate(() => {
        const w = window as unknown as { __cls: number; __moved: string[] };
        return [w.__cls, w.__moved.splice(0)] as const;
      });
      expect(cls, `${running} running: ${moved.join(" | ")}`).toBeLessThan(
        0.01,
      );
    }
  });
