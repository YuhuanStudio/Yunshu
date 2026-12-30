import { expect, test } from "@playwright/test";
import { away } from "./support/away";

test("a measurement pause reads as paused: neutral banner, no health fault anywhere", async ({
  page,
}) => {
  await away(page, { pause: { reason: "speed job", until: null } });
  await page.goto("/console/#/diagnostics");
  const calm = page.getByTestId("outage-calm");
  await expect(calm).toBeVisible({ timeout: 25_000 });
  await expect(calm).toHaveAttribute("data-kind", "paused");
  await expect(calm).toContainText("speed job");
  await expect(page.getByTestId("health-verdict")).toHaveAttribute(
    "data-level",
    "waiting",
  );
  await expect(page.getByTestId("offline-line")).toHaveCount(0);
  // one calm state in the cards too: no "Cannot reach", no "Failed", no "did not respond" while paused
  const body = page.getByTestId("diagnostics");
  await expect(body).not.toContainText("無法連線到引擎");
  await expect(body).not.toContainText("沒有回應");
  await expect(body).not.toContainText("讀取失敗");
  await expect(body).toContainText("自動恢復");
  for (const hash of ["#/overview", "#/models", "#/cache", "#/settings"]) {
    await page.evaluate((h) => (location.hash = h), hash);
    await expect(page.getByTestId("outage-calm")).toBeVisible();
    await expect(page.getByTestId("outage-down")).toHaveCount(0);
  }
});

test("a restart reads as restarting, and only a long outage escalates", async ({
  page,
}) => {
  await away(page, {});
  await page.goto("/console/#/requests");
  const calm = page.getByTestId("outage-calm");
  await expect(calm).toBeVisible({ timeout: 25_000 });
  await expect(calm).toHaveAttribute("data-kind", "restarting");
  await expect(page.getByTestId("outage-down")).toHaveCount(0);
});

for (const [name, list] of [
  ["a measurement pause", { pause: { reason: "speed job", until: null } }],
  ["a restart", {}],
] as const)
  test(`${name}: one state is one alert, no toast, no second bar, and the overview does not say Healthy`, async ({
    page,
  }) => {
    await away(page, list);
    await page.goto("/console/#/overview");
    const calm = page.getByTestId("outage-calm");
    await expect(calm).toBeVisible({ timeout: 25_000 });
    // give a late "engine unreachable" toast every chance to show
    await page.waitForTimeout(4000);
    const layer = page.getByTestId("alert-layer");
    // exactly one alert: the calm capsule, alone in the alert layer, on the island row
    await expect(calm).toHaveCount(1);
    await expect(layer.locator(":scope > *")).toHaveCount(1);
    await expect(layer.getByTestId("outage-calm")).toHaveCount(1);
    await expect(page.getByTestId("engine-needed")).toHaveCount(0);
    await expect(page.getByTestId("offline-line")).toHaveCount(0);
    await expect(
      page.locator("[data-sonner-toast], [data-yunui=toast]"),
    ).toHaveCount(0);
    // the same capsule as the status band: same height, same bottom edge (it was a smaller chip floating above the row)
    const pill = (await calm.locator(":scope > *").first().boundingBox())!;
    // the trigger button is inset inside the capsule's border: measure the capsule itself
    const capsule = (await page
      .getByTestId("footer-trigger")
      .locator("xpath=ancestor-or-self::*[contains(@class,'rounded-full')][1]")
      .boundingBox())!;
    expect(Math.abs(pill.height - capsule.height)).toBeLessThanOrEqual(0.5);
    expect(
      Math.abs(pill.y + pill.height - (capsule.y + capsule.height)),
    ).toBeLessThanOrEqual(0.5);
    // the health line is paused / reconnecting, not Healthy
    const health = page.getByTestId("health-verdict");
    await expect(health).toHaveAttribute("data-level", /away|waiting/);
    await expect(health).toHaveText(/^(已暫停|重新連線中)/);
    // and the Requests page keeps its bottom clear of the layer (nothing under it is hidden)
    await page.evaluate(() => (location.hash = "#/requests"));
    // its tiles say the state in words, never a dash, and the footer is not a fault (no HTTP code)
    await expect(page.getByTestId("requests")).toContainText(
      /暫停中|引擎重啟中/,
    );
    await expect(page.getByTestId("requests")).not.toContainText("HTTP 502");
    await expect(page.getByTestId("outage-calm")).toHaveCount(1);
  });
