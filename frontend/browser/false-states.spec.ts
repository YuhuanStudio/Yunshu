import { expect, test, type Page } from "@playwright/test";
import { status } from "./support/chat-fixture";

/** States that used to show something false. Each test fails on the console before its fix. */

async function engine(
  page: Page,
  routes: Record<string, { status?: number; json: unknown }>,
) {
  await page.addInitScript(() =>
    localStorage.setItem("yunshu.console.url", location.origin),
  );
  await page.route(/\/(v1|debug|console\/api)\//, (route) => {
    const path = new URL(route.request().url()).pathname;
    const hit = routes[path];
    return route.fulfill(hit ?? { status: 404, json: { detail: "n/a" } });
  });
}
const ok = { "/v1/yunshu/status": { json: status } };
const refused = { status: 403, json: { detail: "needs the admin scope" } };

test("a paused engine is not reported healthy or waiting", async ({ page }) => {
  await engine(page, {
    "/v1/yunshu/status": {
      json: {
        ...status,
        serving_paused: { reason: "window", since: 1, retry_after_s: 60 },
      },
    },
  });
  await page.goto("/console/#/overview");
  const verdict = page.getByTestId("health-verdict");
  await expect(verdict).toContainText("已暫停");
  await expect(verdict).not.toContainText("健康");
  await expect(page.getByTestId("overview")).not.toContainText("等待請求");
  await expect(verdict.getByRole("button", { name: "恢復服務" })).toBeVisible();
});

test("a refused /debug read says so instead of showing zeros", async ({
  page,
}) => {
  await engine(page, { ...ok, "/debug/system": refused });
  await page.goto("/console/#/diagnostics");
  const tiles = page.getByTestId("resource-readouts");
  await expect(tiles).toContainText("無權限");
  await expect(tiles).not.toContainText("0 個邏輯核心");
});

test("refused key usage is not shown as no usage", async ({ page }) => {
  await engine(page, {
    ...ok,
    "/v1/yunshu/keys": { json: { object: "list", data: [] } },
    "/v1/yunshu/usage": refused,
  });
  await page.goto("/console/#/keys");
  const usage = page.getByTestId("keys-usage");
  await expect(usage).toContainText("需要管理員金鑰");
  await expect(usage).not.toContainText("沒有用量紀錄");
});

test("an ended request is not shown as decoding", async ({ page }) => {
  const row = {
    request_id: "live_1",
    elapsed_s: 2,
    phase: "decode",
    completion_tokens: 12,
  };
  await engine(page, {
    "/v1/yunshu/status": {
      json: {
        ...status,
        requests: { active: 1, queued: 0, prefill: 0, decode: 1, items: [row] },
      },
    },
    "/v1/requests/live_1": { json: { ...row, phase: "done" } },
  });
  await page.goto("/console/#/requests");
  await page.getByRole("button", { name: "詳情" }).first().click();
  const panel = page.getByRole("complementary").or(page.getByRole("dialog"));
  await expect(panel.first()).toContainText("已結束");
  await expect(page.getByRole("list", { name: "請求階段" })).toHaveCount(0);
});

test("a 503 reply says why and that it can be retried", async ({ page }) => {
  await engine(page, ok);
  await page.route("**/v1/chat/completions", (route) =>
    route.fulfill({
      status: 503,
      headers: { "retry-after": "60" },
      json: { error: { message: "Serving is paused for maintenance" } },
    }),
  );
  await page.goto("/console/#/playground");
  const box = page.locator('[data-yunui="chat-composer"] textarea');
  await box.fill("hi");
  await box.press("Enter");
  const view = page.getByTestId("playground");
  await expect(view).toContainText("Serving is paused for maintenance");
  await expect(view).toContainText("60 秒後可重試");
  await expect(view).not.toContainText("引擎內部錯誤");
});

test("the Resume button follows the reason, at the end of the line", async ({
  page,
}) => {
  await engine(page, {
    "/v1/yunshu/status": {
      json: {
        ...status,
        serving_paused: { reason: "window", since: 1, retry_after_s: 60 },
      },
    },
  });
  await page.goto("/console/#/overview");
  const verdict = page.getByTestId("health-verdict");
  const reason = await verdict.getByText("維護中").boundingBox();
  const button = await verdict
    .getByRole("button", { name: "恢復服務" })
    .boundingBox();
  expect(button!.x).toBeGreaterThan(reason!.x);
});

test("a setting's value can be read and edited on a phone", async ({
  page,
}) => {
  await page.setViewportSize({ width: 402, height: 874 });
  await engine(page, {
    ...ok,
    "/v1/yunshu/config": {
      json: {
        settings: [
          {
            name: "YUNSHU_ALLOWED_HOSTS",
            value: ["mac.local", "studio.local"],
            default: [],
            source: "file",
            stability: "stable",
            category: "auth",
            type: "list",
            applies: "live",
          },
        ],
        warnings: [],
      },
    },
  });
  await page.goto("/console/#/settings/config");
  const box = page.getByRole("textbox", { name: /YUNSHU_ALLOWED_HOSTS/ });
  await expect(box.first()).toBeVisible();
  expect((await box.first().boundingBox())!.width).toBeGreaterThan(200);
});

test("client setup is never written for a model that cannot chat (B-037)", async ({
  page,
}) => {
  const model = (id: string, kind: string) => ({
    id,
    kind,
    loaded: false,
    loading: false,
    pinned: false,
  });
  await engine(page, {
    "/v1/yunshu/status": {
      json: {
        ...status,
        models: [model("speech-asr", "asr"), model("chat-model", "vlm")],
      },
    },
  });
  await page.goto("/console/#/api");
  const view = page.getByTestId("api");
  await expect(view).toContainText("ANTHROPIC_MODEL=chat-model");
  await expect(view).not.toContainText("speech-asr");
});

test("phone setting cards are alike and left-aligned (H41 visual)", async ({
  page,
}) => {
  await page.setViewportSize({ width: 402, height: 874 });
  const row = (name: string) => ({
    name,
    type: "int",
    value: 1,
    default: null,
    source: "file",
    stability: "stable",
    category: "auth",
    applies: "live",
  });
  await engine(page, {
    ...ok,
    "/v1/yunshu/config": {
      json: { settings: [row("A_ONE"), row("B_TWO")], warnings: [] },
    },
  });
  await page.goto("/console/#/settings/config");
  const cards = page.getByTestId("config-view").locator("tbody tr");
  await expect(cards).toHaveCount(2);
  const widths = await cards.evaluateAll((rows) =>
    rows.map((r) => getComputedStyle(r).borderTopWidth),
  );
  expect(widths).toEqual(["1px", "1px"]);
  const aligns = await cards
    .first()
    .locator("td")
    .nth(2)
    .evaluate((td) => getComputedStyle(td).textAlign);
  expect(["left", "start"]).toContain(aligns);
});

test("a refused change asks for an admin key and is sent again (B-521)", async ({
  page,
}) => {
  await engine(page, {
    "/v1/yunshu/status": {
      json: {
        ...status,
        serving_paused: { reason: "window", since: 1, retry_after_s: 60 },
      },
    },
  });
  const sent: (string | undefined)[] = [];
  await page.route("**/v1/yunshu/maintenance", (route) => {
    const auth = route.request().headers()["authorization"];
    sent.push(auth);
    return auth === "Bearer admin-key"
      ? route.fulfill({ json: { paused: null } })
      : route.fulfill(refused);
  });
  await page.goto("/console/#/overview");
  await page
    .getByTestId("health-verdict")
    .getByRole("button", { name: "恢復服務" })
    .click();
  await page
    .getByRole("dialog")
    .getByRole("button", { name: "恢復服務" })
    .click();
  const dialog = page.getByTestId("admin-key-dialog");
  // no key-help on this server: the dialog shows the command it falls back to
  await expect(dialog).toContainText(
    "yunshu keys create console --scope admin",
  );
  await dialog.getByLabel("管理員金鑰", { exact: true }).fill("admin-key");
  await dialog.getByRole("button", { name: "送出", exact: true }).click();
  await expect(dialog).toHaveCount(0);
  expect(sent).toEqual([undefined, "Bearer admin-key"]);
});

test("the server address can be read whole", async ({ page }) => {
  await engine(page, ok);
  await page.goto("/console/#/api");
  // YunUI's CopyField cuts the middle of a value that does not fit: at this width nothing is cut
  const box = page
    .getByTestId("api")
    .locator('[data-yunui="copy-field"]')
    .first();
  await expect(box).toContainText("/v1");
  await expect(box).not.toContainText("…");
});
