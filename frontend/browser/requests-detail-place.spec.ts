import { expect, test } from "@playwright/test";
import { mkdirSync } from "node:fs";
import { installTables } from "./support/tables-fixture";

// A click on a row shows its detail where the eye is: beside the list on a wide window, in a sheet over the page on a
// narrower one. It once stood under the whole list up to 1600 px, out of sight (12-23 to 12-24).
const shots = process.env.SHOTS;

for (const width of [1100, 1280, 1366, 1440, 1512, 1728])
  test(`a clicked request shows its detail in view at ${width} px`, async ({
    page,
  }) => {
    await page.setViewportSize({ width, height: 900 });
    await installTables(page.context(), {
      real: { model: "Qwen4-35B-A3B-oQ4e-mtp" },
    });
    await page.goto("/console/#/requests");
    await page.getByText("已結束", { exact: true }).first().click();
    // the live rows are gone when only ended ones are listed
    await expect(page.locator("tr[data-live-request]")).toHaveCount(0);
    const row = page.locator("tr[data-request-id]").nth(1);
    await row.scrollIntoViewIfNeeded();
    await row.locator("td").first().click(); // not the id: a click there copies it
    const list = (await page.locator("[data-live-list]").boundingBox())!;
    // the model can be told from its name: not squeezed to a letter
    const name = row.getByText(/^Qwen4-35B/).first();
    expect((await name.boundingBox())!.width).toBeGreaterThan(70);
    // the state is a dot at the head of the row, left of the time
    const dot = (await row
      .locator("[data-state-cell] [role=img]")
      .boundingBox())!;
    const first = (await row.locator("td").nth(1).boundingBox())!;
    expect(dot.x + dot.width).toBeLessThanOrEqual(first.x);
    expect(dot.x - list.x).toBeLessThan(28);
    const id = (await row.getAttribute("data-request-id"))!;
    const copy = page
      .locator("[data-yunui=trace-inspector] [data-yunui=id-badge]")
      .last();
    await expect(copy).toBeInViewport();
    await page.waitForTimeout(500); // the sheet's slide
    if (shots) {
      mkdirSync(shots, { recursive: true });
      await page.screenshot({ path: `${shots}/${width}.png` });
    }
    await expect(row).toHaveAttribute("data-state", "selected");
    const at = (await copy.boundingBox())!;
    expect(at.y).toBeLessThan(900);
    if (width >= 1440) {
      expect(at.x).toBeGreaterThan(list.x + list.width);
      await expect(page.getByRole("dialog")).toHaveCount(0);
    } else {
      await expect(page.getByRole("dialog")).toBeVisible();
      // no empty column is kept beside the list
      // measured against the content panel: <main> now holds the sidebar too
      const panel = (await page.locator(".shell-panel").boundingBox())!;
      expect(list.width).toBeGreaterThan(panel.width * 0.85);
    }
    expect(id).toBeTruthy();
    await page.keyboard.press("Escape");
    await expect(page.getByRole("dialog")).toHaveCount(0);
  });
