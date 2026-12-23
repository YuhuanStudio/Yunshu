import type { Page } from "@playwright/test";
import { status } from "./chat-fixture";

/** One model answering; a second one whose load would unload it. */
export async function busyEngine(page: Page) {
  const state = { running: true, log: [] as string[] };
  const models = [
    status.models[0],
    { ...status.models[1], loaded: false, id: "Qwen3.5-9B" },
  ];
  await page.addInitScript(() =>
    localStorage.setItem("yunshu.console.url", location.origin),
  );
  await page.route("**/v1/**", (route) => {
    const path = new URL(route.request().url()).pathname;
    const method = route.request().method();
    if (method !== "GET") state.log.push(`${method} ${path}`);
    if (path === "/v1/yunshu/status") {
      const items = state.running
        ? [
            {
              request_id: "req_busy",
              model: models[0].id,
              phase: "decode",
              elapsed_s: 4,
            },
          ]
        : [];
      return route.fulfill({
        json: {
          ...status,
          models,
          requests: { ...status.requests, active: items.length, items },
        },
      });
    }
    if (path.endsWith("/fit"))
      return route.fulfill({
        json: {
          model: models[1].id,
          verdict: "fits",
          would_evict: [models[0].id],
          loaded: false,
          needed_bytes: 6e9,
          free_bytes: 2e9,
        },
      });
    if (path === "/v1/requests/req_busy") {
      state.running = false;
      return route.fulfill({ json: {} });
    }
    if (method === "POST") return route.fulfill({ json: {} });
    return route.fulfill({ status: 404, json: { detail: "n/a" } });
  });
  return state;
}
