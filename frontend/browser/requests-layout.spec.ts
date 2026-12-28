import { expect, test, type Page } from "@playwright/test";
import { installTables } from "./support/tables-fixture";

// The Requests table with real-shaped data (a 28-char `req_` + 24 hex id, a long checkpoint name, five-digit token
// counts) and every status the row can show (queued / prefill / decode live; done / failed / cancelled finished):
// no cell may overlap another, the id badge stays inside its cell, every status dot is visible, and the row
// actions stay inside the card. The default fixture's short ids hid all of this (the real console showed the
// full id over the usage column, empty status cells and clipped actions).
test.use({ launchOptions: { ignoreDefaultArgs: ["--hide-scrollbars"] } });

const MODEL = "Qwen4-35B-A3B-oQ4e-mtp";
const WIDTHS = [1024, 1280, 1440, 2000];

async function open(
  page: Page,
  width: number,
  filter: string,
  model = MODEL,
) {
  await page.setViewportSize({ width, height: 1000 });
  await installTables(page.context(), { real: { model } });
  await page.goto("/console/#/requests");
  await expect(page.getByTestId("request-identity").first()).toBeVisible({
    timeout: 25_000,
  });
  if (filter) await page.getByText(filter, { exact: true }).first().click();
  await page.waitForTimeout(600);
}

async function audit(page: Page) {
  return page.evaluate(() => {
    const out: string[] = [];
    const card = document.querySelector("[data-live-list]")!;
    const cardBox = card.getBoundingClientRect();
    const rows = [
      ...card.querySelectorAll<HTMLElement>("tbody tr[data-request-id]"),
    ];
    const tones = new Set<string>();
    for (const tr of rows) {
      const id = tr.dataset.requestId!;
      const cells = [...tr.children].filter(
        (c) => (c as HTMLElement).offsetWidth > 0,
      ) as HTMLElement[];
      // every cell's content box must not overlap the next cell's
      for (let i = 0; i + 1 < cells.length; i++) {
        const a = cells[i].getBoundingClientRect(),
          b = cells[i + 1].getBoundingClientRect();
        if (a.right > b.left + 0.5)
          out.push(
            `${id}: cell ${i} overlaps cell ${i + 1} (${a.right} > ${b.left})`,
          );
      }
      // text/badge content must stay inside its own cell
      for (const [i, c] of cells.entries()) {
        const cb = c.getBoundingClientRect();
        for (const el of c.querySelectorAll<HTMLElement>("*")) {
          const r = el.getBoundingClientRect();
          // the sizer of YunUI's middle cut is clipped by its own box; that box is checked
          if (r.width === 0 || el.closest("[aria-hidden=true],.sr-only"))
            continue;
          if (r.right > cb.right + 1 || r.left < cb.left - 1)
            out.push(
              `${id}: cell ${i} content ${el.tagName}.${String(el.className).slice(0, 30)} leaves the cell (${r.left}-${r.right} vs ${cb.left}-${cb.right})`,
            );
        }
      }
      const dot = tr.querySelector<HTMLElement>("[data-state-cell] [role=img]");
      if (dot) {
        const r = dot.getBoundingClientRect();
        if (r.width < 6 || r.height < 6)
          out.push(`${id}: status dot is ${r.width}x${r.height}`);
        tones.add(dot.getAttribute("aria-label") ?? "");
      } else if (
        tr.querySelector("[data-state-cell]") &&
        getComputedStyle(tr.querySelector("[data-state-cell]")!).display !==
          "none"
      )
        out.push(`${id}: no status dot`);
      // the figures and a name of usual length are read whole
      for (const el of tr.querySelectorAll<HTMLElement>(
        "td .truncate, [data-entity-name]",
      ))
        if (
          el.offsetWidth &&
          el.scrollWidth > el.clientWidth + 1 &&
          (el.dataset.entityName === undefined || el.textContent!.length < 16)
        )
          out.push(`${id}: "${el.textContent}" is cut`);
      const last = cells[cells.length - 1].getBoundingClientRect();
      if (last.right > cardBox.right + 0.5)
        out.push(
          `${id}: actions end at ${last.right}, past the card ${cardBox.right}`,
        );
      const btn = cells[cells.length - 1].querySelector("button");
      if (btn) {
        const r = btn.getBoundingClientRect();
        if (r.right > cardBox.right + 0.5 || r.width < 14)
          out.push(
            `${id}: action button clipped (${r.left}-${r.right}, card ends ${cardBox.right})`,
          );
      }
    }
    const scroller = card.querySelector<HTMLElement>("[class*=overflow]");
    return {
      out,
      tones: [...tones],
      rows: rows.length,
      overflow: card.scrollWidth - card.clientWidth,
      scroller: scroller ? scroller.scrollWidth - scroller.clientWidth : 0,
    };
  });
}

for (const width of WIDTHS)
  for (const [filter, label] of [
    ["進行中", "live"],
    ["已結束", "finished"],
  ] as const)
    test(`requests table, real ids, ${label} rows at ${width}`, async ({
      page,
    }) => {
      await open(page, width, filter);
      const a = await audit(page);
      expect(a.rows, "rows rendered").toBeGreaterThan(2);
      expect(a.out).toEqual([]);
      expect(a.overflow, "the card scrolls sideways").toBeLessThanOrEqual(0);
      if (width >= 1440 && label === "live")
        expect(a.tones.sort()).toEqual(["排隊", "預填", "解碼"].sort());
      if (width >= 1440 && label === "finished")
        expect(a.tones.length).toBeGreaterThanOrEqual(3);
    });

test("at 1440 a name of usual length is whole beside long conversations", async ({
  page,
}) => {
  await open(page, 1440, "已結束", "Qwen4-35B-A3B");
  await expect(page.locator("[data-entity-name]").first()).toHaveText(
    /^Qwen4.35B.A3B/,
  );
  expect((await audit(page)).out).toEqual([]);
  if (process.env.AUDIT_SHOTS)
    await page.screenshot({ path: `${process.env.AUDIT_SHOTS}/req1440.png` });
});
