import { expect, test } from "@playwright/test";
import { installTables } from "./support/tables-fixture";

// The table rules every console table follows (one rule set in table-parts.tsx and TABLE_CLASS): an entity name stays on one
// line with an ellipsis, a compact column (th class w-[1%]) is no wider than its content + 8 px, and a status column shows a
// coloured dot with its word in aria-label / tooltip, never as in-flow text. Walks every table page with fixture rows at 1440 px.
const PAGES = [
  "requests",
  "models",
  "config",
  "api",
  "cache",
  "keys",
  "downloads",
  "diagnostics",
  "logs",
  "qa",
];
// Pages whose compact columns are checked for width (the 12-04b list: every table with content-sized columns).
const COMPACT_PAGES = PAGES;

for (const hash of PAGES)
  test(`table rules hold on #/${hash}`, async ({ page }) => {
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.addInitScript(() =>
      localStorage.setItem("yunshu.console.url", location.origin),
    );
    await installTables(page.context());
    await page.goto(`/console/#/${hash}`);
    await page.waitForTimeout(1500);
    const report = await page.evaluate(() => {
      const visible = (e: Element) => (e as HTMLElement).offsetParent !== null;
      const names = [
        ...document.querySelectorAll<HTMLElement>("[data-entity-name]"),
      ].filter(visible);
      const wrapped = names.filter(
        (e) =>
          getComputedStyle(e).whiteSpace !== "nowrap" ||
          e.getBoundingClientRect().height > 24,
      ).length;
      // In-flow text of a status cell: text outside any absolutely positioned hint and outside data-state-keep (a time).
      const flowText = (td: HTMLElement) => {
        let text = "";
        const walker = document.createTreeWalker(td, NodeFilter.SHOW_TEXT);
        for (let n = walker.nextNode(); n; n = walker.nextNode()) {
          const el = n.parentElement!;
          if (el.closest("[data-state-keep]")) continue;
          let hidden = false;
          for (let a: Element | null = el; a && a !== td; a = a.parentElement)
            if (["absolute", "fixed"].includes(getComputedStyle(a).position))
              hidden = true;
          if (!hidden) text += n.textContent ?? "";
        }
        return text.trim();
      };
      const statusText = [
        ...document.querySelectorAll<HTMLElement>("[data-state-cell]"),
      ]
        .filter(visible)
        .map(flowText)
        .filter((t) => t.length > 0).length;
      return { names: names.length, wrapped, statusText };
    });
    expect(report.wrapped, `wrapped entity names on #/${hash}`).toBe(0);
    expect(report.statusText, `status words in status cells on #/${hash}`).toBe(
      0,
    );
  });

for (const hash of COMPACT_PAGES)
  test(`compact columns are no wider than content on #/${hash}`, async ({
    page,
  }) => {
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.addInitScript(() =>
      localStorage.setItem("yunshu.console.url", location.origin),
    );
    await installTables(page.context());
    await page.goto(`/console/#/${hash}`);
    await page.waitForTimeout(1500);
    const bad = await page.evaluate(() => {
      const visible = (e: Element) => (e as HTMLElement).offsetParent !== null;
      // The natural (unclipped) width of a cell's content plus its horizontal padding.
      const need = (td: HTMLElement) => {
        const r = document.createRange();
        r.selectNodeContents(td);
        const cs = getComputedStyle(td);
        return (
          r.getBoundingClientRect().width +
          parseFloat(cs.paddingLeft) +
          parseFloat(cs.paddingRight)
        );
      };
      const out: string[] = [];
      for (const table of document.querySelectorAll<HTMLTableElement>(
        "table",
      )) {
        if (!visible(table)) continue;
        [...table.querySelectorAll<HTMLElement>("thead th")].forEach(
          (th, i) => {
            if (!/w-\[1%\]/.test(th.className) || !visible(th)) return;
            const cells = [
              ...table.querySelectorAll<HTMLElement>(
                `tbody tr:not([aria-hidden="true"]) > td:nth-child(${i + 1})`,
              ),
            ].filter(visible);
            const content = Math.max(need(th), ...cells.map(need));
            const width = th.getBoundingClientRect().width;
            if (width > content + 8)
              out.push(
                `${th.textContent?.trim() || `col ${i}`}: ${Math.round(width)} px > ${Math.round(content)} + 8`,
              );
          },
        );
      }
      return out;
    });
    expect(bad, `compact columns wider than content on #/${hash}`).toEqual([]);
  });

// A table fits its scroller at 1024 px: no sideways scroll from one wide column (the Keys name cell did, 728 > 712).
for (const hash of PAGES)
  test(`tables fit their scroller at 1024 px on #/${hash}`, async ({
    page,
  }) => {
    await page.setViewportSize({ width: 1024, height: 900 });
    await page.addInitScript(() =>
      localStorage.setItem("yunshu.console.url", location.origin),
    );
    await installTables(page.context());
    await page.goto(`/console/#/${hash}`);
    await page.waitForTimeout(1500);
    const wide = await page.evaluate(() => {
      const out: string[] = [];
      for (const table of document.querySelectorAll<HTMLElement>("table")) {
        if (table.offsetParent === null) continue;
        let box: HTMLElement | null = table.parentElement;
        while (
          box &&
          !["auto", "scroll", "hidden"].includes(
            getComputedStyle(box).overflowX,
          )
        )
          box = box.parentElement;
        if (!box) continue;
        const over = table.getBoundingClientRect().width - box.clientWidth;
        if (over > 1) out.push(`${Math.round(over)} px over`);
      }
      return out;
    });
    expect(wide, `tables wider than their scroller on #/${hash}`).toEqual([]);
  });
