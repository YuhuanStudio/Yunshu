import { expect, test } from "@playwright/test";
import { installTables } from "./support/tables-fixture";

// The shell breadcrumb names where you are, in words (user, 2026-11-29: it read 雲樞 > 設定 > config): every page that lives
// under another, a model page and a docs page. The settings say their section in their own window.
const SETTINGS: [string, string][] = [
  ["connection", "引擎連線"],
  ["appearance", "外觀"],
  ["models", "模型保留"],
  ["config", "有效設定"],
  ["service", "服務"],
  ["network", "網路"],
  ["shortcuts", "鍵盤快速鍵"],
];
const UNDER: [string, string, string][] = [
  ["downloads", "引擎", "下載"],
  ["requests", "引擎", "請求與效能"],
  ["cache", "引擎", "快取"],
  ["logs", "引擎", "日誌"],
  ["qa", "引擎", "品質驗證"],
];

async function crumbs(
  page: import("@playwright/test").Page,
  hash: string,
  over?: "playground",
) {
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.addInitScript(() =>
    localStorage.setItem("yunshu.console.url", location.origin),
  );
  await installTables(page.context());
  await page.goto(`/console/#/${hash}`);
  const nav = page.getByRole("navigation", { name: "目前位置" });
  // a chat names itself in the bar instead of a trail
  if (!over) await expect(nav).toBeVisible();
  return nav;
}

// The settings are a window over the page that was open: the trail stays the page's, and the window names the section.
for (const [section, label] of SETTINGS)
  test(`settings/${section} opens the settings on ${label}`, async ({
    page,
  }) => {
    const nav = await crumbs(page, `settings/${section}`, "playground");
    const dialog = page.getByTestId("settings-dialog");
    await expect(dialog).toBeVisible();
    await expect(dialog.locator("[aria-current]")).toHaveText(label);
    await expect(nav).toHaveCount(0);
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
