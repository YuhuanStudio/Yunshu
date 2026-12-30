import { expect, test } from "@playwright/test";

// A tab opened on an older build asks for a chunk the rebuilt console no longer has. It reloads once onto the current
// build and the part is there, instead of a page whose dropdowns and dialogs never open (2026-11-29). The part here is
// the Playground's code dialog: its own lazy file, asked for only by the click, on the dev server as in a build.
test("a missing lazy part reloads the tab once and the part then works", async ({
  page,
}) => {
  await page.addInitScript(() =>
    localStorage.setItem("yunshu.console.url", location.origin),
  );
  let killed = 0;
  await page.route(
    /\/console\/(assets\/PlaygroundCodeDialog-[^/]+\.js|src\/PlaygroundCodeDialog\.tsx)(\?.*)?$/,
    async (route) => {
      if (killed === 0) {
        killed++;
        return route.fulfill({ status: 404, body: "" });
      }
      return route.continue();
    },
  );
  await page.goto("/console/#/playground");
  const more = page.getByRole("button", { name: "更多操作" });
  await expect(more).toBeVisible({ timeout: 25_000 });
  const open = async () => {
    await more.click();
    await page.getByRole("menuitem", { name: "檢視程式碼" }).click();
  };
  const reloaded = page.waitForEvent("load", { timeout: 25_000 });
  await open();
  await reloaded;
  expect(killed).toBe(1);
  await open();
  await expect(page.getByTestId("code-curl")).toBeVisible({ timeout: 25_000 });
});
