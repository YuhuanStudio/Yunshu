import { expect, test, type Page } from "@playwright/test";
import { status } from "./support/chat-fixture";

/** The model page says where a build comes from, from GET /v1/yunshu/models/{id}/hub. */
const ID = "Qwen3-8B-4bit";
const INTRO =
  "Qwen3-8B is the latest large language model in the Qwen series. It offers a suite of dense and mixture-of-experts models, with advances in reasoning, instruction following, agent capabilities and multilingual support.";
const HUB = {
  known: true,
  repository: { repo: "mlx-community/Qwen3-8B-4bit", author: "mlx-community" },
  build: {
    kind: "quantized",
    by: "mlx-community",
    date: "2026-04-29T10:00:00.000Z",
    method: null,
    tool: { name: "mlx-lm", version: "0.24.0" },
  },
  finetuned_from: ["Qwen/Qwen3-8B-Base"],
  upstream: {
    repo: "Qwen/Qwen3-8B",
    author: "Qwen",
    created: "2026-04-28T00:00:00.000Z",
    license: "apache-2.0",
    license_link: "https://huggingface.co/Qwen/Qwen3-8B/blob/main/LICENSE",
    languages: ["en", "zh"],
    parameters: 8.19e9,
    description: INTRO,
  },
};

async function install(
  page: Page,
  hub: { status: number; json?: unknown },
  support?: { tier: string },
) {
  await page.addInitScript(() =>
    localStorage.setItem("yunshu.console.url", location.origin),
  );
  await page.route("**/v1/yunshu/status**", (r) =>
    r.fulfill({
      json: {
        ...status,
        models: [
          {
            id: ID,
            kind: "llm",
            display_name: "Qwen3 8B",
            developer: "Qwen",
            loaded: false,
            loading: false,
            pinned: false,
            size_gb: 4.3,
            support,
          },
        ],
      },
    }),
  );
  await page.route(`**/v1/models/${ID}*`, (r) =>
    r.fulfill({
      json: {
        id: ID,
        yunshu: {
          kind: "chat",
          quantization: { bits: 4, group_size: 64 },
          context: { length: 131072 },
          origin: {
            license: "apache-2.0",
            base_model: ["Qwen/Qwen3-8B"],
            languages: ["en"],
          },
        },
      },
    }),
  );
  await page.route(`**/v1/yunshu/models/${ID}/hub`, (r) => r.fulfill(hub));
}

const shot = async (page: Page, name: string) => {
  const dir = process.env.SHOT_DIR;
  if (!dir) return;
  for (const width of [1440, 1100])
    for (const scheme of ["light", "dark"] as const) {
      await page.setViewportSize({ width, height: 900 });
      await page.emulateMedia({ colorScheme: scheme });
      await page.evaluate((s) => {
        document.documentElement.classList.toggle("dark", s === "dark");
      }, scheme);
      await page.waitForTimeout(700);
      await page.screenshot({
        path: `${dir}/${name}-${width}-${scheme}.png`,
      });
      // the page scrolls inside its own frame, so the section is brought up for a second look
      await page.getByTestId("model-origin").scrollIntoViewIfNeeded();
      await page.screenshot({
        path: `${dir}/${name}-section-${width}-${scheme}.png`,
      });
      await page.getByTestId("model-header").scrollIntoViewIfNeeded();
    }
};

test("the build and the original are listed with links, and the introduction names its source", async ({
  page,
}) => {
  await install(page, { status: 200, json: HUB });
  await page.goto(`/console/#/models/${ID}`);
  const section = page.getByTestId("model-origin");
  await expect(section).toContainText("mlx-lm 0.24.0");
  await expect(section).toContainText("apache-2.0");
  await expect(section).toContainText("4 位元");
  const link = section.getByRole("link", {
    name: "Qwen/Qwen3-8B",
    exact: true,
  });
  await expect(link).toHaveAttribute(
    "href",
    "https://huggingface.co/Qwen/Qwen3-8B",
  );
  await expect(link).toHaveAttribute("target", "_blank");
  await expect(link).toHaveAttribute("rel", "noopener noreferrer");
  const about = page.getByTestId("model-description");
  await expect(about).toContainText("Qwen3-8B is the latest");
  await expect(about).toContainText("Qwen/Qwen3-8B 的 README");
  // right after Performance, ahead of Memory
  const order = await page
    .locator(
      '[data-testid="model-performance"], [data-testid="model-origin"], [data-testid="model-memory-section"]',
    )
    .evaluateAll((els) => els.map((e) => e.getAttribute("data-testid")));
  expect(order).toEqual([
    "model-performance",
    "model-origin",
    "model-memory-section",
  ]);
  // what the origin section says is not said twice
  const facts = page.getByTestId("model-facts");
  await expect(facts).not.toContainText("授權");
  await expect(facts).not.toContainText("原始模型");
  await shot(page, "origin");
});

test("an older engine shows nothing", async ({ page }) => {
  await install(page, { status: 404, json: { detail: "Not Found" } });
  await page.goto(`/console/#/models/${ID}`);
  await expect(page.getByTestId("model-facts")).toContainText("4");
  await expect(page.getByTestId("model-origin")).toHaveCount(0);
  await expect(page.getByTestId("model-description")).toHaveCount(0);
  // without the Hub's facts the quick facts keep what the card says
  await expect(page.getByTestId("model-facts")).toContainText("授權");
});

test("a model the engine cannot load has its Load button off", async ({
  page,
}) => {
  await install(
    page,
    { status: 200, json: { known: false } },
    { tier: "not_supported" },
  );
  await page.goto(`/console/#/models/${ID}`);
  const load = page
    .getByTestId("model-header")
    .getByRole("button", { name: "載入" });
  await expect(load).toBeDisabled();
});
