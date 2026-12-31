import { appendFileSync } from "node:fs";
import { expect, test, type Page } from "@playwright/test";
import { installTables, json } from "./support/tables-fixture";
import { AUDIT_SCRIPT } from "./support/audit-checks";
import { MODELS, status } from "./support/audit-fixture";

/**
 * The page-by-page audit: every console page and dialog at 1440 / 1024 / 390, light and dark, on real multi-model data (eight
 * models of different developers and kinds, some loaded, some not). The checks (support/audit-checks.ts) are the rows of
 * docs/research/console/AUDIT_1130.md: overflow, truncation, overlapping controls, same-row controls identical, a model is icon +
 * display name + mono id, free-text model ids, raw i18n keys, English left in Chinese pages. With AUDIT_REPORT=<file> every finding is
 * written there as JSON lines and nothing fails (the table is built from it); otherwise a finding fails unless EXPECTED lists it with
 * its reason.
 */
interface Target {
  name: string;
  hash: string;
  /** open a dialog / panel on top of the page; the audit then runs on `scope` */
  open?: (page: Page) => Promise<void>;
  scope?: string;
}
const PAGES: Target[] = [
  { name: "overview", hash: "overview" },
  { name: "requests", hash: "requests" },
  { name: "logs", hash: "logs" },
  { name: "diagnostics", hash: "diagnostics" },
  { name: "models", hash: "models" },
  { name: "model-detail", hash: `models/${encodeURIComponent(MODELS[0][0])}` },
  { name: "downloads", hash: "downloads" },
  { name: "cache", hash: "cache" },
  { name: "playground", hash: "playground" },
  { name: "api", hash: "api" },
  { name: "studio-image", hash: "studio/image" },
  { name: "studio-video", hash: "studio/video" },
  { name: "studio-speech", hash: "studio/speech" },
  { name: "agent", hash: "agent" },
  { name: "keys", hash: "keys" },
  { name: "settings", hash: "settings" },
  { name: "settings-config", hash: "settings/config" },
  { name: "qa", hash: "qa" },
  { name: "docs", hash: "docs/getting-started/install" },
  { name: "docs-reference", hash: "docs/api/reference" },
  {
    name: "dialog-unload-confirm",
    hash: `models?action=unload&model=${encodeURIComponent(MODELS[1][0])}`,
    scope: "[role=dialog]",
  },
  {
    name: "popover-notifications",
    hash: "overview",
    scope: "[data-radix-popper-content-wrapper]",
    open: async (page) => {
      // on a phone the bell lives in the menu drawer, which its own spec covers
      test.skip(
        page.viewportSize()!.width < 640,
        "the bell is in the phone menu",
      );
      await page.getByRole("button", { name: /通知/ }).first().click();
      await page
        .locator("[data-radix-popper-content-wrapper]")
        .first()
        .waitFor();
    },
  },
  { name: "keys-create-form", hash: "keys?action=create" },
  {
    name: "dialog-status-island",
    hash: "overview",
    scope: "[data-yunui=status-island]",
    open: async (page) => {
      await page
        .locator(
          '[data-testid="footer-trigger"], [data-testid="footer-compact"]',
        )
        .first()
        .click();
      await page.locator("[data-yunui=status-island]").waitFor();
    },
  },
  {
    name: "dialog-command-palette",
    hash: "overview",
    scope: "[role=dialog]",
    open: async (page) => {
      await page.keyboard.press("Control+k");
      await page.getByRole("dialog").first().waitFor();
    },
  },
];

const VIEWPORTS = [
  [1440, 900],
  [1024, 768],
  [390, 844],
] as const;

/** Findings that are right as they are, with the reason. A finding matches when check and where/detail contain the strings. */
const EXPECTED: { page?: string; check: string; match: string; why: string }[] =
  [
    {
      check: "truncated",
      match: "[has title]",
      why: "a mono id keeps one line: the full id is its tooltip, a click copies it, and the model page shows it whole",
    },
    {
      page: "overview",
      check: "model-inline",
      match: "live-panel",
      why: "a dense live lane: icon + display name, the id in the tooltip; the model cards on the same page carry icon + name + id",
    },
    // YunUI's own, each pinned by page, element and measure so that anything else still fails.
    {
      page: "settings-config",
      check: "row-height",
      match: "config-view > button.inline-flex.shrink-0=24, =34, =24",
      why: "YunUI NumberInput is one bordered field: its 24 px steppers stand inside it, beside the 34 px input",
    },
    {
      page: "dialog-command-palette",
      check: "row-height",
      match: "input.h-full.min-w-0=36, =28",
      why: "YunUI CommandPalette: the search line is as tall as its bar, its close button is a 28 px IconButton in it",
    },
    {
      page: "studio-image",
      check: "overlap",
      match: "studio-more > button.btn.btn-ghost x image-go",
      why: "YunUI GenerationWorkspace keeps the action in view and the settings scroll under it; the test below holds that they scroll clear",
    },
    {
      page: "studio-image",
      check: "overlap",
      match: "image-go > button.btn.btn-primary x studio > a.btn.btn-ghost",
      why: "the same fixed action over the history's 所有作品 as it scrolls past; the test below holds that it scrolls clear",
    },
    {
      page: "requests",
      check: "entity-id",
      match: "request-identity",
      why: "a request row is one line: the model's name, its id in the row's tooltip and on the model page",
    },
  ];

const REPORT = process.env.AUDIT_REPORT;

for (const [width, height] of VIEWPORTS)
  for (const dark of [false, true])
    for (const target of PAGES)
      test(`audit ${target.name} @${width} ${dark ? "dark" : "light"}`, async ({
        page,
      }) => {
        test.setTimeout(60_000);
        await page.setViewportSize({ width, height });
        await page.addInitScript(
          (d) =>
            localStorage.setItem("yunshu.console.theme", d ? "dark" : "light"),
          dark,
        );
        await installTables(page.context());
        await page.route("**/v1/yunshu/status", (r) => r.fulfill(json(status)));
        await page.goto(`/console/#/${target.hash}`);
        await page.waitForTimeout(1800);
        await target.open?.(page);
        await page.waitForTimeout(700);
        if (process.env.AUDIT_SHOTS)
          await page.screenshot({
            path: `${process.env.AUDIT_SHOTS}/${target.name}-${width}-${dark ? "dark" : "light"}.png`,
          });
        const findings = (await page.evaluate(
          `${AUDIT_SCRIPT}(${JSON.stringify(target.scope ?? "main")})`,
        )) as { check: string; where: string; detail: string }[];
        const tag = `${target.name} @${width} ${dark ? "dark" : "light"}`;
        if (REPORT)
          for (const f of findings)
            appendFileSync(
              REPORT,
              JSON.stringify({ page: target.name, width, dark, ...f }) + "\n",
            );
        else {
          const open = findings.filter(
            (f) =>
              !EXPECTED.some(
                (e) =>
                  (!e.page || e.page === target.name) &&
                  e.check === f.check &&
                  (f.where + f.detail).includes(e.match),
              ),
          );
          expect(open, tag).toEqual([]);
        }
      });

test("the API reference has one name: the nav, the breadcrumb and the page title agree", async ({
  page,
}) => {
  await installTables(page.context());
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto("/console/#/docs/api/reference");
  const name = "互動式 API 參考（OpenAPI）";
  await expect(page.getByRole("heading", { level: 1 }).first()).toHaveText(
    name,
  );
  // the nav entry, the breadcrumb and the page title are the same words: the name is on the page more than once, nowhere under another name
  expect(await page.getByText(name).count()).toBeGreaterThanOrEqual(2);
  await expect(page.getByText(/自動產生的|Generated API/)).toHaveCount(0);
});

for (const width of [1024, 1100, 1280, 1366, 1440])
  test(`the overview's live rows keep their words apart @${width}`, async ({
    page,
  }) => {
    await page.setViewportSize({ width, height: 900 });
    await installTables(page.context());
    await page.route("**/v1/yunshu/status", (r) => r.fulfill(json(status)));
    await page.goto("/console/#/overview");
    const rows = page.locator(".live-row-inner > .grid");
    await rows.first().waitFor();
    const spill = await rows.evaluateAll((all) =>
      all.flatMap((row) => {
        const [left, right] = [...row.children].map((c) =>
          c.getBoundingClientRect(),
        );
        const last = Math.max(
          ...[...row.children[0].children].map(
            (c) => c.getBoundingClientRect().right,
          ),
        );
        return last > right.left || left.right > right.left
          ? [`${last} > ${right.left}`]
          : [];
      }),
    );
    expect(spill).toEqual([]);
  });

for (const width of [1024, 390])
  test(`studio: what scrolls under the fixed action button scrolls clear of it @${width}`, async ({
    page,
  }) => {
    await page.setViewportSize({ width, height: 760 });
    await installTables(page.context());
    await page.goto("/console/#/studio/image");
    const more = page.getByTestId("studio-more");
    for (const one of [
      page.getByRole("link", { name: "所有作品" }).last(),
      more,
    ]) {
      await one.evaluate((e) => e.scrollIntoView({ block: "center" }));
      await expect
        .poll(() =>
          one.evaluate((e) => {
            const b = e.getBoundingClientRect();
            return [b.top + 1, b.bottom - 1].every((y) =>
              e.contains(document.elementFromPoint(b.left + b.width / 2, y)),
            );
          }),
        )
        .toBe(true);
    }
    await more.click();
    await expect(more).toHaveAttribute("aria-expanded", "true");
  });
