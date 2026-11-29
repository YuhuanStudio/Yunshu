import { expect, test } from "@playwright/test";
import { installTables } from "./support/tables-fixture";

// The shell breadcrumb names where you are (user, 2026-11-29: it read 雲樞 > 設定 > config). Every settings tab,
// every page that lives under another, a model page and a docs page.
const SETTINGS: [string, string][] = [
  ["connection", "引擎連線"],
  ["appearance", "外觀"],
  ["models", "模型保留"],
  ["config", "有效設定"],
  ["service", "服務"],
  ["network", "網路與 CORS"],
  ["shortcuts", "鍵盤快速鍵"],
];
const UNDER: [string, string, string][] = [
  ["downloads", "模型庫", "下載"],
  ["cache", "模型庫", "快取"],
  ["logs", "引擎診斷", "日誌"],
  ["qa", "引擎診斷", "品質驗證"],
  ["keys", "設定", "金鑰"],
  ["api", "設定", "API 接入"],
];

async function crumbs(page: import("@playwright/test").Page, hash: string) {
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.addInitScript(() =>
    localStorage.setItem("yunshu.console.url", location.origin),
  );
  await installTables(page.context());
  await page.goto(`/console/#/${hash}`);
  const nav = page.getByRole("navigation", { name: "目前位置" });
  await expect(nav).toBeVisible();
  return nav;
}

for (const [section, label] of SETTINGS)
  test(`settings/${section} breadcrumb ends on ${label}`, async ({ page }) => {
    const nav = await crumbs(page, `settings/${section}`);
    await expect(nav.locator("li").last()).toHaveText(label);
    await expect(nav).not.toContainText(new RegExp(`\\b${section}\\b`));
    await expect(nav.getByRole("link", { name: "設定" })).toHaveAttribute(
      "href",
      "#/settings",
    );
  });

for (const [hash, parent, label] of UNDER)
  test(`${hash} breadcrumb is ${parent} > ${label}`, async ({ page }) => {
    const nav = await crumbs(page, hash);
    await expect(nav.locator("li").last()).toHaveText(label);
    await expect(nav.getByRole("link", { name: parent })).toBeVisible();
  });

test("a model page ends on the display name, not the encoded id", async ({
  page,
}) => {
  const nav = await crumbs(page, "models/org%2Fqwen-mlx");
  await expect(nav.locator("li").last()).toHaveText("qwen-mlx");
  await expect(nav).not.toContainText("%2F");
});

test("a docs page ends on its title, not its path", async ({ page }) => {
  const nav = await crumbs(page, "docs/getting-started/install");
  await expect(nav.locator("li").last()).not.toHaveText(/getting-started|^…$/, {
    timeout: 15_000,
  });
  await expect(nav).not.toContainText("getting-started");
});
