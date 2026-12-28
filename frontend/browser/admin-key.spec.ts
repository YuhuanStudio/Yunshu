import { expect, test, type Page } from "@playwright/test";
import { status } from "./support/chat-fixture";

/** With an admin key on the server the console asks once per browser tab, and survives its rotation (B-521, H69). */

const setting = {
  name: "YUNSHU_JUMP_FORWARD",
  value: false,
  default: false,
  source: "default",
  stability: "stable",
  category: "decode",
  description: "Jump forward",
  type: "bool",
};
const row = {
  id: "k1",
  name: "root",
  prefix: "sk-abc",
  created: 1_700_000_000,
  enabled: true,
  scopes: ["admin"],
};

/** A server whose writes take the current admin key; reads need none, and a wrong key is refused. */
async function server(page: Page) {
  const state = { key: "admin-key", writes: [] as (string | undefined)[] };
  const shots = process.env.ADMIN_KEY_SHOTS;
  await page.addInitScript(() =>
    localStorage.setItem("yunshu.console.url", location.origin),
  );
  await page.route(/\/(v1|debug|console\/api)\//, (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    const auth = request.headers()["authorization"];
    const read = request.method() === "GET";
    if (!read) state.writes.push(auth);
    if (auth !== (read && !auth ? undefined : `Bearer ${state.key}`))
      return route.fulfill({ status: 401, json: { detail: "no" } });
    if (path === "/v1/yunshu/status") return route.fulfill({ json: status });
    if (path === "/v1/yunshu/config")
      return route.fulfill({
        json: read
          ? { object: "yunshu.config", include: "stable", settings: [setting] }
          : {
              results: {
                YUNSHU_JUMP_FORWARD: { status: "applied", applies: "live" },
              },
            },
      });
    if (path === "/v1/yunshu/keys/k1/rotate") {
      state.key = "rotated-key";
      return route.fulfill({ json: { ...row, secret: state.key } });
    }
    if (path === "/v1/yunshu/keys")
      return route.fulfill({
        json: read
          ? { object: "list", data: [row] }
          : { ...row, secret: state.key },
      });
    return route.fulfill({ status: 404, json: { detail: "n/a" } });
  });
  return { state, shots };
}

async function changeSetting(page: Page) {
  await page
    .getByTestId("config-view")
    .getByRole("switch", { name: "YUNSHU_JUMP_FORWARD" })
    .click();
  await page
    .getByTestId("config-actions")
    .getByRole("button", { name: "儲存", exact: true })
    .click();
}

const saved = (page: Page) => page.getByTestId("config-summary");

test("asked once per tab, and a rotated key does not break the reads", async ({
  page,
}, info) => {
  const { state, shots } = await server(page);
  await page.goto("/console/#/settings/config");
  await changeSetting(page);
  const dialog = page.getByTestId("admin-key-dialog");
  await expect(dialog).toBeVisible();
  if (shots)
    await page.screenshot({
      path: `${shots}/admin-key-dialog-${info.project.name}.png`,
    });
  await dialog.getByLabel("管理員金鑰", { exact: true }).fill("admin-key");
  await dialog.getByRole("button", { name: "送出", exact: true }).click();
  await expect(saved(page)).toBeVisible();
  expect(state.writes).toEqual([undefined, "Bearer admin-key"]);

  await page.reload();
  await changeSetting(page);
  await expect(saved(page)).toBeVisible();
  await expect(dialog).toHaveCount(0);
  expect(state.writes.at(-1)).toBe("Bearer admin-key");

  await page.goto("/console/#/keys");
  await page.getByRole("button", { name: "root 的更多動作" }).click();
  await page.getByRole("menuitem", { name: "輪替" }).click();
  await page.getByRole("button", { name: "輪替", exact: true }).click();
  await expect(page.getByTestId("key-secret")).toBeVisible();
  // the rotated secret is the tab's key from then on: reads and the next change go through
  await page.reload();
  await expect(page.getByText("sk-abc").first()).toBeVisible();
  await page.goto("/console/#/settings/config");
  await changeSetting(page);
  await expect(saved(page)).toBeVisible();
  await expect(dialog).toHaveCount(0);
  expect(state.writes.at(-1)).toBe("Bearer rotated-key");
  // rotated elsewhere: the dead key is dropped by a refused read, which still answers
  state.key = "rotated-elsewhere";
  await page.goto("/console/#/keys");
  await page.reload();
  await expect(page.getByText("sk-abc").first()).toBeVisible();
  expect(
    await page.evaluate(() => Object.keys(sessionStorage).join()),
  ).not.toContain("adminKey");
});

test("the admin key just made here is not asked for", async ({ page }) => {
  const { state } = await server(page);
  // no key yet: the first create goes through without one, as on a fresh server
  await page.route("**/v1/yunshu/keys", (route) =>
    route.request().method() === "POST"
      ? route.fulfill({ json: { ...row, secret: state.key } })
      : route.fallback(),
  );
  await page.goto("/console/#/keys");
  await page.getByRole("button", { name: "建立金鑰" }).first().click();
  await page.getByLabel("名稱", { exact: true }).fill("root");
  await page.getByRole("checkbox", { name: /管理/ }).check();
  await page.getByRole("button", { name: "建立", exact: true }).click();
  await expect(page.getByTestId("key-secret")).toBeVisible();
  await page.goto("/console/#/settings/config");
  await changeSetting(page);
  await expect(saved(page)).toBeVisible();
  await expect(page.getByTestId("admin-key-dialog")).toHaveCount(0);
  expect(state.writes.at(-1)).toBe("Bearer admin-key");
});
