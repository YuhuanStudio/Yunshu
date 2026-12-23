import { expect, test, type Page } from "@playwright/test";
import { status } from "./support/chat-fixture";

/** Downloads can be paused, resumed and put first in the queue. */
const job = (id: string, state: string, position: number | null) => ({
  id,
  repo: `mlx-community/model-${id}`,
  revision: null,
  allow_patterns: null,
  state,
  error: null,
  path: null,
  bytes_total: 8e9,
  bytes_done: state === "queued" ? 0 : 3e9,
  files_total: 4,
  files_done: 1,
  active_files: [],
  rate_bps: state === "running" ? 4e7 : null,
  eta_s: state === "running" ? 125 : null,
  queue_position: position,
  registered: false,
  already_present: false,
});

export async function downloadsEngine(page: Page) {
  const state = {
    jobs: [
      job("a", "running", null),
      job("b", "queued", 0),
      job("c", "queued", 1),
    ],
    calls: [] as string[],
  };
  await page.addInitScript(() =>
    localStorage.setItem("yunshu.console.url", location.origin),
  );
  await page.route("**/v1/**", (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path === "/v1/yunshu/status") return route.fulfill({ json: status });
    if (path === "/v1/yunshu/downloads")
      return route.fulfill({
        json: {
          downloads: state.jobs,
          active: 3,
          free_bytes: 2e11,
          models_dir: "/models",
        },
      });
    const action = path.match(/downloads\/(\w)\/(pause|resume|first)$/);
    if (action) {
      const [, id, verb] = action;
      state.calls.push(`${verb} ${id}`);
      const found = state.jobs.find((j) => j.id === id)!;
      if (verb === "pause") found.state = "paused";
      if (verb === "resume") found.state = "queued";
      if (verb === "first") {
        state.jobs.forEach((j) => {
          if (j.queue_position != null) j.queue_position = j.id === id ? 0 : 1;
        });
      }
      return route.fulfill({ json: found });
    }
    return route.fulfill({ status: 404, json: { detail: "n/a" } });
  });
  return state;
}

test("pause, resume and download-next reach the engine", async ({ page }) => {
  const state = await downloadsEngine(page);
  await page.goto("/console/#/downloads");
  const row = (id: string) =>
    page.getByTestId("download-row").filter({ hasText: `model-${id}` });
  await row("c")
    .getByRole("button", { name: /下一個下載/ })
    .click();
  await row("a").getByRole("button", { name: /暫停/ }).click();
  await expect(row("a")).toHaveAttribute("data-state", "paused");
  await row("a")
    .getByRole("button", { name: /繼續下載/ })
    .click();
  await expect(row("a")).toHaveAttribute("data-state", "queued");
  expect(state.calls).toEqual(["first c", "pause a", "resume a"]);
});
