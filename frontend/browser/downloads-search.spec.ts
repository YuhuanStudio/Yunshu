import { expect, test, type Page, type Route } from "@playwright/test";

// Downloads: a search of the Hugging Face hub (the engine's GET /v1/yunshu/downloads/search) fills the repository field.

const status = {
  object: "yunshu.status",
  version: "fixture",
  state: "running",
  uptime_s: 5000,
  load_error: null,
  models: [],
  memory: { active_gb: 1, cache_gb: 0, peak_gb: 1, total_gb: 64 },
  requests: { active: 0, queued: 0, prefill: 0, decode: 0, items: [] },
  last: null,
  throughput: {
    window_s: 60,
    requests: 0,
    prompt_tokens: 0,
    completion_tokens: 0,
    live_decode_tps: 0,
    cold_prefill_tps: 0,
    window_decode_tps: 0,
  },
};

async function install(
  page: Page,
  calls: string[],
  search: "ok" | 404 | 502 = "ok",
) {
  await page.addInitScript(() =>
    localStorage.setItem("yunshu.console.url", location.origin),
  );
  await page.route("**/v1/**", async (route: Route) => {
    const url = new URL(route.request().url());
    const json = (code: number, body: unknown) =>
      route.fulfill({
        status: code,
        contentType: "application/json",
        body: JSON.stringify(body),
      });
    if (url.pathname === "/v1/yunshu/status") return json(200, status);
    if (url.pathname === "/v1/yunshu/downloads")
      return json(200, {
        downloads: [],
        active: 0,
        free_bytes: 2e11,
        models_dir: "/models",
      });
    if (url.pathname === "/v1/yunshu/downloads/search") {
      calls.push(url.search);
      if (search === 404) return json(404, { detail: "not found" });
      if (search === 502)
        return json(502, { detail: "cannot search the hub: hub unreachable" });
      return json(200, {
        object: "list",
        query: url.searchParams.get("q"),
        data: [
          {
            repo: "mlx-community/Qwen3-4B-4bit",
            downloads: 12345,
            likes: 7,
            pipeline: "text-generation",
          },
          {
            repo: "mlx-community/Qwen3-8B-4bit",
            downloads: 900,
            likes: null,
            pipeline: null,
          },
        ],
      });
    }
    if (url.pathname === "/v1/yunshu/console")
      return json(404, { detail: "none" });
    return json(404, { detail: "fixture endpoint not found" });
  });
}

test("searching the hub lists repositories and picking one fills the repository field", async ({
  page,
}) => {
  const calls: string[] = [];
  await install(page, calls);
  await page.goto("/console/#/downloads");
  const search = page.getByTestId("hub-search");
  await search.getByRole("textbox").fill("qwen3");
  await expect(search.getByText("mlx-community/Qwen3-4B-4bit")).toBeVisible();
  await expect(search.getByText(/12,345/)).toBeVisible();
  expect(calls.at(-1)).toContain("q=qwen3");
  await search.getByRole("button", { name: /Qwen3-8B/ }).click();
  await expect(page.locator("#dl-repo")).toHaveValue(
    "mlx-community/Qwen3-8B-4bit",
  );
  await expect(search.getByRole("textbox")).toHaveValue("");
});

test("a hub failure is said, and an engine without the route shows no search", async ({
  page,
}) => {
  const calls: string[] = [];
  await install(page, calls, 502);
  await page.goto("/console/#/downloads");
  await page.getByTestId("hub-search").getByRole("textbox").fill("qwen3");
  await expect(page.getByTestId("hub-search")).toContainText(
    "cannot search the hub",
  );
  await page.unrouteAll();
  const calls404: string[] = [];
  await install(page, calls404, 404);
  await page.reload();
  await page
    .getByTestId("hub-search")
    .getByRole("textbox")
    .fill("qwen3")
    .catch(() => undefined);
  await expect(page.getByTestId("hub-search")).toHaveCount(0, {
    timeout: 5000,
  });
});
