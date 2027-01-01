import { readFileSync } from "node:fs";
import { expect, test, type Page } from "@playwright/test";
import { installEngine } from "./support/chat-fixture";

// The Agent page, with the console's agent API mocked. The events are the normalized events of a real opencode session
// (tests/fixtures/agent/session_opencode_real.jsonl) against a Qwen3.5-9B-4bit engine.
const events = readFileSync(
  new URL(
    "../../tests/fixtures/agent/session_opencode_real.jsonl",
    import.meta.url,
  ),
  "utf8",
)
  .trim()
  .split("\n")
  .map(
    (l) => JSON.parse(l) as { seq: number; type: string; [k: string]: unknown },
  );

const harnesses = [
  {
    harness: "opencode",
    label: "opencode",
    installed: true,
    version: "1.18.34",
    command: "/bin/opencode",
    via: "path",
    install: null,
    note: null,
  },
  {
    harness: "pi",
    label: "pi",
    installed: false,
    version: null,
    command: "npx pi",
    via: "npx",
    install: "npm install -g @earendil-works/pi-coding-agent",
    note: "Not installed.",
  },
];
const projects = {
  roots: ["/p"],
  configured: ["/p"],
  projects: [
    { path: "/p", name: "p", root: "/p" },
    { path: "/p/calc-demo", name: "calc-demo", root: "/p" },
  ],
};
const summary = (extra = {}) => ({
  id: "s1",
  harness: "opencode",
  project: "/p/calc-demo",
  model: "qwen",
  state: "idle",
  events: 0,
  pending: [],
  auto_approve_edits: false,
  error: null,
  ...extra,
});

async function mockAgent(
  page: Page,
  stream: typeof events,
  calls: Array<{ url: string; body: unknown }>,
  forbidden = false,
) {
  await installEngine(page, { current: { words: 5, every: 5 } });
  await page.route("**/v1/yunshu/agent/**", async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    const path = url.pathname.replace(/^.*\/v1\/yunshu\/agent/, "");
    const json = (body: unknown, status = 200) =>
      route.fulfill({
        status,
        contentType: "application/json",
        body: JSON.stringify(body),
      });
    if (forbidden)
      return json(
        {
          detail:
            "The agent needs the admin token or an API key with the admin scope.",
        },
        403,
      );
    if (path === "/harnesses") return json({ data: harnesses });
    if (path === "/projects" && request.method() === "POST") {
      const { name } = request.postDataJSON() as { name: string };
      calls.push({ url: path, body: { name } });
      return name === "calc-demo"
        ? json({ detail: "calc-demo exists already." }, 400)
        : json({ path: `/p/${name}`, name, root: "/p" });
    }
    if (path === "/projects") return json(projects);
    if (path === "/sessions" && request.method() === "GET")
      return json({ data: [] });
    if (path === "/sessions" && request.method() === "POST") {
      calls.push({ url: path, body: request.postDataJSON() });
      return json(summary());
    }
    if (path.endsWith("/events")) {
      const body = stream
        .map((e) => `id: ${e.seq}\ndata: ${JSON.stringify(e)}\n\n`)
        .join("");
      return route.fulfill({
        status: 200,
        contentType: "text/event-stream",
        body,
      });
    }
    if (
      path.includes("/approvals/") ||
      path.endsWith("/messages") ||
      path.endsWith("/cancel")
    ) {
      calls.push({ url: path, body: request.postDataJSON() });
      return json(
        { answered: true, accepted: true, cancelled: true },
        path.endsWith("/messages") ? 202 : 200,
      );
    }
    return json({ closed: true });
  });
}

/** AGENT_SHOTS=<dir> (and AGENT_THEME=dark) write screenshots of the states below. */
const shot = async (page: Page, name: string) => {
  const dir = process.env.AGENT_SHOTS;
  if (!dir) return;
  await page.waitForTimeout(500);
  await page.screenshot({
    path: `${dir}/${name}-${process.env.AGENT_THEME ?? "light"}.png`,
  });
};

const open = async (page: Page) => {
  if (process.env.AGENT_THEME)
    await page.addInitScript(
      (t) => localStorage.setItem("yunshu.console.theme", t),
      process.env.AGENT_THEME,
    );
  await page.goto("/console/#/agent");
  await page.getByTestId("agent").waitFor();
};

/** The first message starts the session. */
const begin = async (page: Page) => {
  const box = page.getByTestId("agent").locator("textarea");
  await box.fill("fix the calculator");
  await box.press("Enter");
};

test("start a session on an installed harness and read a finished one: tool rows, answered approvals and the answer", async ({
  page,
}) => {
  const calls: Array<{ url: string; body: unknown }> = [];
  await mockAgent(page, events, calls);
  await open(page);
  await expect(page.getByTestId("agent-toolbar")).toContainText("opencode");
  await begin(page);
  // the session is made first, then takes what was typed
  await expect
    .poll(() => calls.map((c) => c.url))
    .toEqual(["/sessions", "/sessions/s1/messages"]);
  const chat = page.getByTestId("agent-chat");
  await expect(chat).toContainText("Fixed and verified");
  await expect(chat.getByText(/^Allowed$|^已允許$/)).toHaveCount(2);
  await shot(page, "fold-finished");
  await expect(chat).toContainText("calc.py");
  expect(calls[0]).toEqual({
    url: "/sessions",
    body: expect.objectContaining({
      harness: "opencode",
      project: "/p/calc-demo",
      auto_approve_edits: false,
    }),
  });
});

test("a pending edit asks with its diff and the three answers; one click sends the decision", async ({
  page,
}) => {
  const calls: Array<{ url: string; body: unknown }> = [];
  const ask = events.findIndex((e) => e.type === "approval");
  await mockAgent(page, events.slice(0, ask + 2), calls);
  await open(page);
  await begin(page);
  const chat = page.getByTestId("agent-chat");
  await expect(
    chat.getByRole("button", { name: /^Allow$|^允許$/ }),
  ).toBeVisible();
  await expect(
    chat.getByRole("button", { name: /Allow edits this session|本次允許編輯/ }),
  ).toBeVisible();
  await expect(
    chat.getByRole("button", { name: /^Deny$|^拒絕$/ }),
  ).toBeVisible();
  await expect(chat).toContainText("return a + b");
  await shot(page, "fold-pending-edit");
  await chat.getByRole("button", { name: /^Allow$|^允許$/ }).click();
  await expect
    .poll(() => calls.find((c) => c.url.includes("/approvals/"))?.body)
    .toEqual({ decision: "once" });
  await chat
    .getByRole("button", { name: /^Deny$|^拒絕$/ })
    .click()
    .catch(() => {});
});

for (const held of [false, true])
  test(`a session that needs its secret is ${held ? "approved by a browser that holds it" : "only watched by one that does not"}`, async ({
    page,
  }) => {
    const ask = events.findIndex((e) => e.type === "approval");
    await mockAgent(page, events.slice(0, ask + 2), []);
    await page.route("**/v1/yunshu/agent/sessions", (route) =>
      route.fulfill({
        contentType: "application/json",
        body: JSON.stringify({
          data: [
            summary({
              state: "waiting_approval",
              approval_needs_secret: true,
            }),
          ],
        }),
      }),
    );
    if (held)
      await page.addInitScript(() =>
        localStorage.setItem("yunshu.agent.secrets", '{"s1":"kept-secret"}'),
      );
    const sent: Array<string | undefined> = [];
    page.on("request", (r) => {
      if (r.url().includes("/approvals/"))
        sent.push(r.headers()["x-yunshu-approval-secret"]);
    });
    await open(page);
    const chat = page.getByTestId("agent-chat");
    await expect(chat).toContainText("return a + b");
    const allow = chat.getByRole("button", { name: /^Allow$|^允許$/ });
    if (!held) {
      await expect(page.getByTestId("agent-watching")).toBeVisible();
      // shown, and not answerable
      await expect(allow).toBeDisabled();
      await expect(
        chat.getByRole("button", { name: /^Deny$|^拒絕$/ }),
      ).toBeDisabled();
      await shot(page, "watching");
      return;
    }
    await expect(page.getByTestId("agent-watching")).toHaveCount(0);
    await allow.click();
    await expect.poll(() => sent).toEqual(["kept-secret"]);
  });

test("a session the console no longer knows is said to have ended, and is not asked for again", async ({
  page,
}) => {
  await mockAgent(page, events, []);
  let asked = 0;
  await page.route("**/v1/yunshu/agent/sessions", (route) =>
    route.fulfill({
      contentType: "application/json",
      body: JSON.stringify({ data: [summary()] }),
    }),
  );
  await page.route("**/v1/yunshu/agent/sessions/s1/events**", (route) => {
    asked += 1;
    return route.fulfill({ status: 404, body: "{}" });
  });
  await open(page);
  await expect(page.getByRole("alert")).toContainText(
    /已經結束|已经结束|has ended/,
  );
  await page.waitForTimeout(2500);
  expect(asked).toBe(1);
  await shot(page, "gone");
});

test("a harness that is not installed shows how to install it and cannot start", async ({
  page,
}) => {
  await mockAgent(page, events, []);
  await open(page);
  await page
    .getByRole("group", { name: /^Agent$|^代理$|^代理程式$/ })
    .locator("button")
    .first()
    .click();
  await page.getByRole("option", { name: /^pi/ }).click();
  await expect(page.getByTestId("agent-install")).toContainText(
    "npm install -g @earendil-works/pi-coding-agent",
  );
  await expect(page.getByTestId("agent").locator("textarea")).toBeDisabled();
});

test("a new folder is made from the folder picker and chosen; a taken name is said under the field", async ({
  page,
}) => {
  const calls: Array<{ url: string; body: unknown }> = [];
  await mockAgent(page, events, calls);
  await open(page);
  await page.getByTestId("composer-folder").click();
  await page
    .getByRole("menuitem", { name: /^New folder$|^新增資料夾$|^新建文件夹$/ })
    .click();
  const dialog = page.getByRole("dialog");
  await dialog.getByRole("textbox").fill("calc-demo");
  await dialog.getByRole("textbox").press("Enter");
  await expect(dialog).toContainText(/exists already|已經存在|已经存在/);
  await dialog.getByRole("textbox").fill("fresh");
  await dialog.getByRole("textbox").press("Enter");
  await expect(dialog).toBeHidden();
  await expect(page.getByTestId("composer-folder")).toContainText("fresh");
  await begin(page);
  await expect
    .poll(() => calls.find((c) => c.url === "/sessions")?.body)
    .toMatchObject({ project: "/p/fresh" });
});

test("without the admin scope the agent API answers 403 and the page says why", async ({
  page,
}) => {
  await mockAgent(page, events, [], true);
  await open(page);
  await expect(page.getByRole("alert")).toBeVisible();
});

test("sessions stand in the left column; the permission is a composer mode; closing removes the session", async ({
  page,
}) => {
  const calls: Array<{ url: string; body: unknown }> = [];
  await mockAgent(page, events, calls);
  await open(page);
  const list = page.getByTestId("agent-sessions");
  await expect(list.locator("[data-id]")).toHaveCount(0);
  // the row of the composer has its place once the agents are known
  await expect(page.getByTestId("agent-toolbar")).toContainText("opencode");
  await page
    .getByRole("button", { name: /修改前先問|Ask before edits/ })
    .click();
  await page
    .getByRole("menuitemradio", { name: /本次自動允許編輯|Auto-allow/ })
    .or(page.getByRole("menuitem", { name: /本次自動允許編輯|Auto-allow/ }))
    .click();
  await begin(page);
  await expect(list).toContainText("calc-demo · opencode");
  expect(calls[0].body).toEqual(
    expect.objectContaining({ auto_approve_edits: true }),
  );
  await page
    .getByRole("button", { name: /^新工作階段$|^New session$/ })
    .click();
  await expect(page.getByTestId("agent-toolbar")).toBeVisible();
  await list.locator("[data-row]").click();
  await expect(page.getByTestId("agent-chat")).toContainText(
    "Fixed and verified",
  );
  await page
    .getByRole("button", { name: /^結束$|^End$|^End session$/ })
    .first()
    .click();
  await expect(list.locator("[data-id]")).toHaveCount(0);
});

test("an agent default that the cards say cannot call tools is named once they arrive", async ({
  page,
}) => {
  await mockAgent(page, events, []);
  await page.route("**/v1/models", (route) =>
    route.fulfill({
      contentType: "application/json",
      body: JSON.stringify({
        data: ["Qwen3.8-27B", "Qwen3.5-9B"].map((id) => ({
          id,
          yunshu: {
            api: { endpoints: ["/v1/chat/completions"] },
            tools: { supported: id !== "Qwen3.5-9B" },
          },
        })),
      }),
    }),
  );
  await page.addInitScript(() =>
    localStorage.setItem(
      `yunshu.console.defaults:${location.origin}`,
      JSON.stringify({ agent: "Qwen3.5-9B" }),
    ),
  );
  await open(page);
  // before the cards, the default stands
  await expect(
    page.getByRole("button", { name: /模型: Qwen3\.5-9B|Model: Qwen3\.5-9B/ }),
  ).toBeVisible();
  await expect(
    page.locator("[data-sonner-toast], [role=status], [role=alert]", {
      hasText: /9B/,
    }),
  ).toBeVisible({ timeout: 8000 });
});

test("a picture given to an agent is shown before it is sent and in the message", async ({
  page,
}) => {
  const data =
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==";
  await mockAgent(
    page,
    events.map((e) =>
      e.type === "user"
        ? {
            ...e,
            attachments: [
              { name: "bug.png", mime: "image/png", sent: "inline", data },
              { name: "log.txt", mime: "text/plain", sent: "link" },
            ],
          }
        : e,
    ) as typeof events,
    [],
  );
  await open(page);
  await page
    .getByTestId("agent")
    .locator('input[type="file"]')
    .setInputFiles({
      name: "bug.png",
      mimeType: "image/png",
      buffer: Buffer.from(data, "base64"),
    });
  const drawn = (place: ReturnType<Page["locator"]>) =>
    expect
      .poll(() =>
        place
          .locator('img[alt="bug.png"]')
          .first()
          .evaluate((img: HTMLImageElement) => img.naturalWidth),
      )
      .toBeGreaterThan(0);
  await drawn(page.getByTestId("agent-files"));
  await shot(page, "picture-pending");
  await begin(page);
  await drawn(page.getByTestId("agent-chat"));
  await expect(page.getByTestId("agent-chat")).toContainText("log.txt");
  // every file is the same square, a picture or not
  const sizes = await page
    .getByTestId("agent-chat")
    .locator('[data-size="lg"]')
    .evaluateAll((all) =>
      all.map((x) => {
        const r = x.getBoundingClientRect();
        return [Math.round(r.width), Math.round(r.height)];
      }),
    );
  expect(sizes).toEqual([
    [64, 64],
    [64, 64],
  ]);
  await shot(page, "picture-sent");
});

test("what waits for one session never goes to another that is opened meanwhile", async ({
  page,
}) => {
  const calls: Array<{ url: string; body: unknown }> = [];
  await mockAgent(page, events, calls);
  let busy = true;
  await page.route("**/v1/yunshu/agent/sessions", (route) =>
    route.request().method() === "GET"
      ? route.fulfill({
          json: {
            data: [
              summary({ state: "running" }),
              summary({ id: "s2", project: "/p" }),
            ],
          },
        })
      : route.fallback(),
  );
  await page.route("**/v1/yunshu/agent/sessions/*/events*", (route) => {
    const one = route.request().url().includes("/s1/");
    const states = one ? (busy ? ["running"] : ["running", "idle"]) : ["idle"];
    const told = [
      { seq: 1, type: "user", text: one ? "first" : "second" },
      ...states.map((state, i) => ({ seq: i + 2, type: "status", state })),
    ];
    return route.fulfill({
      contentType: "text/event-stream",
      body: told
        .map((e) => `id: ${e.seq}\ndata: ${JSON.stringify(e)}\n\n`)
        .join(""),
    });
  });
  await open(page);
  const sent = () => calls.filter((c) => c.url.endsWith("/messages"));
  const chat = page.getByTestId("agent-chat");
  await expect(chat).toContainText("first");
  const box = page.getByTestId("agent").locator("textarea").first();
  await box.fill("only for the first");
  await box.press("Enter");
  await expect(page.getByText("only for the first")).toBeVisible();
  const list = page.getByTestId("agent-sessions");
  await list.locator('[data-id="s2"]').click();
  await expect(chat).toContainText("second");
  await expect(page.getByText("only for the first")).toHaveCount(0);
  await page.waitForTimeout(1500);
  expect(sent()).toEqual([]);
  busy = false;
  await list.locator('[data-id="s1"]').click();
  await expect
    .poll(() => sent().map((c) => c.url))
    .toEqual(["/sessions/s1/messages"]);
});

test("stopped before the session was made, the agent is asked nothing", async ({
  page,
}) => {
  const calls: Array<{ url: string; body: unknown }> = [];
  await mockAgent(page, events, calls);
  let made = () => {};
  const held = new Promise<void>((go) => (made = go));
  const closed: string[] = [];
  page.on("request", (r) => {
    if (r.method() === "DELETE") closed.push(new URL(r.url()).pathname);
  });
  await page.route("**/v1/yunshu/agent/sessions", async (route) => {
    if (route.request().method() === "POST") await held;
    await route.fallback();
  });
  await open(page);
  await begin(page);
  const box = page.getByTestId("agent").locator("textarea").first();
  await expect(box).toHaveValue("");
  await page.keyboard.press("Escape");
  made();
  await expect(box).toHaveValue("fix the calculator");
  await expect.poll(() => closed.length).toBe(1);
  expect(calls.filter((c) => c.url.endsWith("/messages"))).toEqual([]);
});

test("approval previews retain each file and lines that resemble diff headers", async ({
  page,
}) => {
  const diff =
    "--- /p/calc-demo/first.txt\n+++ /p/calc-demo/first.txt\n@@ -1 +1 @@\n--- old\n+++ new\n" +
    "--- /p/calc-demo/second.txt\n+++ /p/calc-demo/second.txt\n@@ -1 +1 @@\n-before two\n+after two\n";
  const stream = [
    { type: "user", text: "edit both" },
    {
      type: "tool",
      id: "multi",
      name: "edit",
      title: "Edit files",
      status: "running",
      file: "/p/calc-demo/first.txt",
      diff,
    },
    {
      type: "approval",
      id: "a",
      tool: "multi",
      kind: "edit",
      title: "Edit files",
      file: "/p/calc-demo/first.txt",
      diff,
    },
    { type: "status", state: "waiting_approval" },
  ].map((e, i) => ({ ...e, seq: i + 1 }));
  await mockAgent(page, stream, []);
  await open(page);
  await begin(page);
  const chat = page.getByTestId("agent-chat");
  await expect(
    chat.getByRole("button", { name: /^Allow$|^允許$/ }),
  ).toBeVisible();
  await expect(chat).toContainText("first.txt");
  await expect(chat).toContainText("second.txt");
  await expect(chat).toContainText("-- old");
  await expect(chat).toContainText("++ new");
  await expect(chat).toContainText("after two");
});
