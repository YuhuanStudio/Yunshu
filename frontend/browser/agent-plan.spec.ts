import { expect, test, type Page } from "@playwright/test";
import { installEngine } from "./support/chat-fixture";

type Call = { url: string; body: Record<string, unknown> };

async function mock(page: Page, harness: "codex" | "dsh", calls: Call[]) {
  await installEngine(page, { current: { words: 5, every: 5 } });
  await page.addInitScript(() =>
    localStorage.setItem("yunshu.console.theme", "dark"),
  );
  let made: Record<string, unknown> | null = null;
  const events: Record<string, unknown>[] = [];
  await page.route("**/v1/yunshu/agent/**", async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname.replace(
      /^.*\/v1\/yunshu\/agent/,
      "",
    );
    const json = (body: unknown, status = 200) =>
      route.fulfill({ status, json: body });
    if (path === "/harnesses")
      return json({
        data: [
          {
            harness,
            label: harness === "codex" ? "Codex" : "DeepSeek Harness",
            installed: true,
            version: "1",
            command: "x",
            via: "path",
            install: null,
            note: null,
            searched_path: "",
            modes: harness === "codex" ? ["build", "plan"] : ["build"],
          },
        ],
      });
    if (path === "/projects")
      return json({
        roots: ["/p"],
        configured: ["/p"],
        projects: [{ path: "/p/demo", name: "demo", root: "/p" }],
      });
    if (path === "/sessions" && request.method() === "GET")
      return json({ data: [] });
    if (path === "/sessions") {
      const body = request.postDataJSON();
      calls.push({ url: path, body });
      made = {
        id: "s1",
        harness,
        project: "/p/demo",
        model: "m",
        state: "idle",
        events: 0,
        pending: [],
        auto_approve_edits: false,
        error: null,
        mode: body.mode ?? "build",
      };
      return json(made);
    }
    if (path.endsWith("/events")) {
      const after = Number(
        new URL(request.url()).searchParams.get("after") ?? 0,
      );
      return route.fulfill({
        contentType: "text/event-stream",
        body: events
          .filter((e) => (e.seq as number) > after)
          .map((e) => `data: ${JSON.stringify(e)}\n\n`)
          .join(""),
      });
    }
    if (path.endsWith("/messages")) {
      const body = request.postDataJSON();
      calls.push({ url: path, body });
      const seq = events.length + 1;
      events.push(
        { seq, ts: 0, type: "user", text: body.text, mode: body.mode },
        { seq: seq + 1, ts: 0, type: "text", id: `t${seq}`, delta: "好的" },
        { seq: seq + 2, ts: 0, type: "status", state: "idle" },
      );
      return json({ accepted: true }, 202);
    }
    return json({ closed: true });
  });
}
const send = async (page: Page, text: string) => {
  const box = page.getByTestId("agent").locator("textarea");
  await box.fill(text);
  await box.press("Enter");
};
const tray = (page: Page) => page.getByTestId("agent-mode");

test("plan is sent with the session and each message, and can be switched between messages", async ({
  page,
}) => {
  const calls: Call[] = [];
  await mock(page, "codex", calls);
  await page.goto("/console/#/agent");
  await expect(tray(page)).toBeEnabled();
  await tray(page).getByRole("tab", { name: "規劃" }).click();
  await expect(tray(page).getByRole("tab", { name: "規劃" })).toHaveAttribute(
    "aria-selected",
    "true",
  );
  await send(page, "look around");
  await expect.poll(() => calls.length).toBe(2);
  expect(calls[0]!.body.mode).toBe("plan");
  expect(calls[1]!.body).toEqual({ text: "look around", mode: "plan" });
  await expect(page.getByTestId("agent-chat")).toContainText("好的");
  await tray(page).getByRole("tab", { name: "實作" }).click();
  await send(page, "now do it");
  await expect.poll(() => calls.length).toBe(3);
  expect(calls[2]!.body).toEqual({ text: "now do it", mode: "build" });
  await page.setViewportSize({ width: 390, height: 844 });
});

test("the default mode from General is where a new session starts", async ({
  page,
}) => {
  const calls: Call[] = [];
  await mock(page, "codex", calls);
  await page.addInitScript(() =>
    localStorage.setItem(
      "yunshu.console.chatPrefs",
      JSON.stringify({ titles: false, notify: false, agentMode: "plan" }),
    ),
  );
  await page.goto("/console/#/agent");
  await expect(tray(page)).toBeEnabled();
  await send(page, "look");
  await expect.poll(() => calls.length).toBe(2);
  expect(calls[0]!.body.mode).toBe("plan");
  expect(calls[1]!.body.mode).toBe("plan");
});

test("a harness without a plan mode has the control disabled with the reason", async ({
  page,
}) => {
  const calls: Call[] = [];
  await mock(page, "dsh", calls);
  await page.goto("/console/#/agent");
  await expect(tray(page).getByRole("tab", { name: "規劃" })).toBeDisabled();
  await expect(tray(page).getByRole("tab", { name: "實作" })).toHaveAttribute(
    "aria-selected",
    "true",
  );
  await page.getByTestId("reasoned").hover();
  await expect(page.getByRole("tooltip")).toContainText(
    "這個代理無法限制為只讀取。",
  );
  await page.setViewportSize({ width: 390, height: 844 });
  await send(page, "hi");
  await expect.poll(() => calls.length).toBe(2);
  expect("mode" in calls[0]!.body).toBe(false);
  expect("mode" in calls[1]!.body).toBe(false);
});

for (const harness of ["codex", "dsh"] as const)
  test(`phone width from the start: ${harness}`, async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    const calls: Call[] = [];
    await mock(page, harness, calls);
    await page.goto("/console/#/agent");
    await expect(page.getByTestId("agent-mode")).toBeVisible();
    await page.waitForTimeout(600);
  });
