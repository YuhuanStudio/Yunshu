import { expect, test, type Page } from "@playwright/test";
import { installTables } from "./support/tables-fixture";

// The theme is one choice (light / dark / true-black / system) in next-themes; the class on <html> and the declared
// color-scheme follow the console's choice, not the OS, except for "system".
const open = async (
  page: Page,
  stored: string | null,
  os: "light" | "dark",
) => {
  await page.emulateMedia({ colorScheme: os });
  await page.addInitScript((c) => {
    localStorage.setItem("yunshu.console.url", location.origin);
    if (c) localStorage.setItem("yunshu.console.theme", c);
  }, stored);
  await installTables(page.context());
  await page.goto("/console/#/requests");
  await expect(
    page.locator("header.shell-bar [data-theme-toggle] button"),
  ).toBeVisible({
    timeout: 25_000,
  });
};
const state = (page: Page) =>
  page.evaluate(() => {
    const r = document.documentElement;
    return {
      cls: ["light", "dark", "true-black"].find((c) => r.classList.contains(c)),
      scheme: getComputedStyle(r).colorScheme,
      meta: document.querySelector<HTMLMetaElement>('meta[name="theme-color"]')
        ?.content,
    };
  });

const CASES: [string | null, "light" | "dark", string, string, string][] = [
  ["light", "dark", "light", "light", "#f7f7f8"],
  ["dark", "light", "dark", "dark", "#0b0b0d"],
  ["true-black", "light", "true-black", "dark", "#000000"],
  ["true-black", "dark", "true-black", "dark", "#000000"],
  ["system", "dark", "dark", "dark", "#0b0b0d"],
  ["system", "light", "light", "light", "#f7f7f8"],
  [null, "dark", "dark", "dark", "#0b0b0d"],
];
for (const [stored, os, cls, scheme, meta] of CASES)
  test(`stored ${stored} under OS ${os}: ${cls}`, async ({ page }) => {
    await open(page, stored, os);
    expect(await state(page)).toEqual({ cls, scheme, meta });
  });

test("the stock dropdown switches among all choices and remembers it", async ({
  page,
}) => {
  await open(page, "light", "light");
  const trigger = page.locator("header.shell-bar [data-theme-toggle] button");
  // The cross-fade must take its new snapshot after the class changed (not before): record the class at the end of
  // each transition's update callback.
  await page.evaluate(() => {
    const w = window as unknown as { vt: string[] };
    w.vt = [];
    const orig = document.startViewTransition.bind(document);
    document.startViewTransition = ((cb: () => Promise<void> | void) =>
      orig(async () => {
        await cb();
        w.vt.push(document.documentElement.className);
      })) as typeof document.startViewTransition;
  });
  for (const [label, cls, scheme] of [
    ["純黑", "true-black", "dark"],
    ["Zinc 深色", "dark", "dark"],
    ["淺色", "light", "light"],
  ] as const) {
    await trigger.click();
    await page.locator(".dropdown-item", { hasText: label }).click();
    await expect.poll(async () => (await state(page)).cls).toBe(cls);
    expect((await state(page)).scheme).toBe(scheme);
  }
  expect(
    await page.evaluate(() => (window as unknown as { vt: string[] }).vt),
  ).toEqual(["true-black", "dark", "light"]);
  await trigger.click();
  await page.locator(".dropdown-item", { hasText: "系統" }).click();
  await expect
    .poll(() =>
      page.evaluate(() => localStorage.getItem("yunshu.console.theme")),
    )
    .toBe("system");
});
