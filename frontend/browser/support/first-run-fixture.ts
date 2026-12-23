import type { Page } from "@playwright/test";
import { status } from "./chat-fixture";

const GIB = 2 ** 30;
const starter = (
  repo: string,
  weights_gb: number,
  verdict: string,
  recommended = false,
) => ({ repo: `mlx-community/${repo}`, weights_gb, verdict, recommended });

/** A machine with no model on disk, and a hub that answers the fit of two repositories. */
export async function emptyMachine(page: Page) {
  const seen = { downloads: [] as string[], fit: [] as string[] };
  await page.addInitScript(() =>
    localStorage.setItem("yunshu.console.url", location.origin),
  );
  await page.route("**/v1/**", (route) => {
    const url = new URL(route.request().url());
    const path = url.pathname;
    if (path === "/v1/yunshu/status")
      return route.fulfill({ json: { ...status, models: [] } });
    if (path === "/v1/yunshu/models/local")
      return route.fulfill({ json: { models: [] } });
    if (path === "/v1/yunshu/starters")
      return route.fulfill({
        json: {
          data: [
            starter("Qwen3.5-0.8B-MLX-bf16", 1.6, "fits"),
            starter("Qwen2.5-3B-Instruct-4bit", 1.8, "fits"),
            starter("Qwen3.5-9B-MLX-4bit", 5.5, "fits", true),
          ],
        },
      });
    if (path === "/v1/yunshu/downloads/fit") {
      seen.fit.push(url.search);
      const big = url.searchParams.get("repo")!.includes("Huge");
      return route.fulfill({
        json: {
          download_bytes: (big ? 190 : 5.2) * GIB,
          disk_free_bytes: 400 * GIB,
          disk_needed_bytes: (big ? 200 : 6) * GIB,
          disk_ok: true,
          memory: {
            verdict: big ? "wont_fit" : "fits",
            reason: big ? "weights 190.0 GiB exceed the 64 GiB available" : "",
            notes: [],
            weights_bytes: (big ? 190 : 5) * GIB,
            memory_bytes: 64 * GIB,
          },
        },
      });
    }
    if (path === "/v1/yunshu/downloads") {
      if (route.request().method() === "POST")
        seen.downloads.push(route.request().postDataJSON().repo);
      return route.fulfill({
        json:
          route.request().method() === "POST"
            ? { id: "1", repo: "x/y", state: "queued" }
            : { downloads: [], free_bytes: 400 * GIB, models_dir: "/models" },
      });
    }
    return route.fulfill({ status: 404, json: { detail: "n/a" } });
  });
  return seen;
}
