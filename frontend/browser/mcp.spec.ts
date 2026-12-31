import { expect, test, type Page, type Route } from "@playwright/test";
import { installTables, json } from "./support/tables-fixture";
import { status } from "./support/chat-fixture";
import { closeParams, openParams } from "./support/playground-ui";

// Settings > MCP servers and the Playground's connectors, against a fixture of the engine's admin routes and streams.
// No MCP server is contacted: every answer is made here.

type Row = Record<string, unknown> & { name: string };
const row = (name: string, over: Record<string, unknown> = {}): Row => ({
  name,
  transport: "streamable_http",
  enabled: true,
  state: "connected",
  tools: 2,
  sign_in: "signed_in",
  url: `https://${name}.example.com/mcp`,
  allowed_tools: null,
  auto_approve: ["who_am_i"],
  tool_names: [
    { name: "who_am_i", read_only: true },
    { name: "text_to_image", read_only: false },
  ],
  editable: true,
  ...over,
});

async function engine(page: Page) {
  const state = {
    rows: [
      row("design"),
      row("locked", {
        state: "auth_required",
        sign_in: "none",
        tools: 0,
        tool_names: [],
      }),
      row("local", {
        transport: "stdio",
        url: "",
        sign_in: "none",
        editable: false,
      }),
    ],
    calls: [] as { method: string; path: string; body: unknown }[],
    attempt: "waiting",
  };
  await installTables(page.context());
  await page.route("**/v1/yunshu/status", (r) => r.fulfill(json(status)));
  const handle = async (route: Route) => {
    const request = route.request();
    const url = new URL(request.url());
    const path = url.pathname.replace(/^.*\/v1\/yunshu\/mcp\/servers/, "");
    const method = request.method();
    const body = request.postData() ? JSON.parse(request.postData()!) : null;
    state.calls.push({ method, path, body });
    const [name, action, attempt, finish] = path.split("/").filter(Boolean);
    const found = state.rows.find(
      (s) => s.name === decodeURIComponent(name ?? ""),
    );
    if (!name && method === "GET")
      return route.fulfill(json({ servers: state.rows }));
    if (!name && method === "POST") {
      state.rows.push(
        row(body.name, { url: body.config.url, sign_in: "none" }),
      );
      return route.fulfill(json(state.rows.at(-1)!));
    }
    if (!found) return route.fulfill({ status: 404, json: { detail: "none" } });
    if (method === "PATCH") {
      // the engine refuses to carry a saved key to another origin
      if (found.name === "design" && body.url)
        return route.fulfill({ status: 409, json: { detail: "refused" } });
      Object.assign(found, body);
      return route.fulfill(json(found));
    }
    if (method === "DELETE" && !action) {
      state.rows.splice(state.rows.indexOf(found), 1);
      return route.fulfill(json({ removed: true }));
    }
    if (action === "login" && method === "POST" && !attempt)
      return route.fulfill(
        json({
          id: "a1",
          url: "https://sign-in.example.com/authorize?state=a1",
          state: "waiting",
          expires_in: 600,
        }),
      );
    if (action === "login" && finish === "finish") {
      if (!String(body.callback_url).includes("code="))
        return route.fulfill({ status: 400, json: { detail: "bad" } });
      Object.assign(found, {
        sign_in: "signed_in",
        state: "connected",
        tools: 2,
      });
      return route.fulfill(
        json({ id: "a1", state: "completed", server: found }),
      );
    }
    if (action === "login" && method === "GET")
      return route.fulfill(json({ id: "a1", state: state.attempt }));
    return route.fulfill(json(found));
  };
  await page.route("**/v1/yunshu/mcp/servers", handle);
  await page.route("**/v1/yunshu/mcp/servers/**", handle);
  return state;
}

const settings = async (page: Page) => {
  await page.goto("/console/#/settings/mcp");
  await expect(page.getByTestId("mcp-server-design")).toBeVisible();
};

for (const width of [1440, 390])
  test(`settings: the servers, their state, and no sideways scroll @${width}`, async ({
    page,
  }) => {
    await page.setViewportSize({ width, height: 900 });
    await engine(page);
    await settings(page);
    const design = page.getByTestId("mcp-server-design");
    await expect(design).toContainText("已連線");
    await expect(design).toContainText("2 個工具");
    await expect(design).toContainText("https://design.example.com/mcp");
    await expect(page.getByTestId("mcp-server-locked")).toContainText(
      "需要登入",
    );
    // a program on the engine's machine is shown and cannot be changed
    const local = page.getByTestId("mcp-server-local");
    await expect(local).toContainText("YUNSHU_ADMIN_WRITE_EXEC_SETTINGS");
    await expect(local.getByRole("switch")).toBeDisabled();
    expect(
      await page.evaluate(
        () => document.documentElement.scrollWidth - innerWidth,
      ),
    ).toBeLessThanOrEqual(0);
  });

test("settings: add, switch off, tools and permission, remove", async ({
  page,
}) => {
  const state = await engine(page);
  await settings(page);
  await page.getByTestId("mcp-add").click();
  const form = page.getByTestId("mcp-form");
  await form.getByRole("button", { name: "儲存" }).click();
  await expect(form).toContainText("請輸入名稱");
  await form.getByLabel("名稱").fill("video");
  await form.getByLabel("位址").fill("https://video.example.com/mcp");
  await form.getByLabel("要求的權限（可留空）").fill("files:read, files:write");
  await form.getByRole("button", { name: "儲存" }).click();
  await expect(page.getByTestId("mcp-server-video")).toBeVisible();
  expect(state.calls.find((c) => c.method === "POST")?.body).toEqual({
    name: "video",
    config: {
      url: "https://video.example.com/mcp",
      auth: { type: "oauth", scopes: ["files:read", "files:write"] },
    },
  });

  await page.getByRole("switch", { name: "使用 video" }).click();
  await expect
    .poll(() => state.calls.find((c) => c.method === "PATCH")?.body)
    .toEqual({ enabled: false });

  await page.getByRole("button", { name: "design 的更多操作" }).click();
  await page.getByRole("menuitem", { name: "工具與授權" }).click();
  const tools = page.getByTestId("mcp-tools");
  await expect(tools).toContainText("花掉你在那個服務帳號上的錢");
  await tools.getByRole("switch", { name: "提供全部工具給模型" }).click();
  await tools
    .getByRole("checkbox", { name: "把 text_to_image 提供給模型" })
    .click();
  await tools.getByRole("button", { name: "儲存" }).click();
  await expect(tools).toHaveCount(0);
  expect(state.calls.filter((c) => c.method === "PATCH").at(-1)?.body).toEqual({
    allowed_tools: ["who_am_i"],
    auto_approve: ["who_am_i"],
  });

  await page.getByRole("button", { name: "video 的更多操作" }).click();
  await page.getByRole("menuitem", { name: "移除" }).click();
  await page.getByRole("button", { name: "移除", exact: true }).click();
  await expect(page.getByTestId("mcp-server-video")).toHaveCount(0);
});

test("settings: a saved key keeps an address from moving, said in the console's words", async ({
  page,
}) => {
  await engine(page);
  await settings(page);
  await page.getByRole("button", { name: "design 的更多操作" }).click();
  await page.getByRole("menuitem", { name: "修改位址" }).click();
  const form = page.getByTestId("mcp-form");
  await form.getByLabel("位址").fill("https://elsewhere.example.com/mcp");
  await form.getByRole("button", { name: "儲存" }).click();
  await expect(form).toContainText("這個伺服器存有金鑰");
});

test("settings: sign in with the address the browser ended on", async ({
  page,
}) => {
  const state = await engine(page);
  await settings(page);
  await page
    .getByTestId("mcp-server-locked")
    .getByRole("button", { name: "登入", exact: true })
    .click();
  const login = page.getByTestId("mcp-login");
  const link = login.getByRole("link", { name: "開啟登入頁面" });
  await expect(link).toHaveAttribute("target", "_blank");
  await expect(link).toHaveAttribute("href", /sign-in\.example\.com/);
  await expect(login.getByText("等待登入完成")).toBeVisible();
  await login.getByLabel("瀏覽器最後停在的網址").fill("http://127.0.0.1/x");
  await login.getByRole("button", { name: "完成登入" }).click();
  await expect(login).toContainText("不是這次登入的結果");
  await login
    .getByLabel("瀏覽器最後停在的網址")
    .fill("http://127.0.0.1:5000/callback?code=c&state=a1");
  await login.getByRole("button", { name: "完成登入" }).click();
  await expect(login).toContainText("已登入");
  await login.getByRole("button", { name: "關閉" }).last().click();
  await expect(page.getByTestId("mcp-server-locked")).toContainText("已連線");
  expect(state.calls.some((c) => c.method === "DELETE")).toBe(false);
});

test("settings: closing a waiting sign-in cancels it, signing out is asked of the engine", async ({
  page,
}) => {
  const state = await engine(page);
  await settings(page);
  await page
    .getByTestId("mcp-server-locked")
    .getByRole("button", { name: "登入", exact: true })
    .click();
  await page
    .getByTestId("mcp-login")
    .getByRole("button", { name: "取消" })
    .click();
  await expect
    .poll(() =>
      state.calls.some(
        (c) => c.method === "DELETE" && c.path === "/locked/login/a1",
      ),
    )
    .toBe(true);
  await page.getByRole("button", { name: "design 的更多操作" }).click();
  await page.getByRole("menuitem", { name: "登出" }).click();
  await expect
    .poll(() => state.calls.some((c) => c.path === "/design/logout"))
    .toBe(true);
});

const sse = (events: unknown[], done = true) =>
  events.map((e) => `data: ${JSON.stringify(e)}\n\n`).join("") +
  (done ? "data: [DONE]\n\n" : "");
const stream = (route: Route, body: string) =>
  route.fulfill({
    status: 200,
    headers: { "content-type": "text/event-stream" },
    body,
  });

async function chooseServer(page: Page) {
  await page.goto("/console/#/playground");
  await page.getByRole("button", { name: /^MCP 伺服器/ }).click();
  await expect(page.getByRole("switch", { name: /design/ })).toBeVisible();
  // a program or a server that needs a sign-in cannot be switched on
  await expect(page.getByRole("switch", { name: /locked/ })).toHaveCount(0);
  await page.getByRole("switch", { name: /design/ }).click();
  await page.keyboard.press("Escape");
}
async function pickDialect(page: Page, label: string) {
  const panel = await openParams(page);
  await panel
    .getByRole("group", { name: "API 格式" })
    .getByRole("button")
    .click();
  await page.getByRole("option", { name: label, exact: true }).click();
  await closeParams(page);
}
const say = async (page: Page, text: string) => {
  await page.getByRole("textbox").last().fill(text);
  await page.getByRole("button", { name: "傳送", exact: true }).click();
};

test("playground: a chosen server goes with the request and its call is drawn", async ({
  page,
}) => {
  await engine(page);
  const bodies: Record<string, unknown>[] = [];
  await page.route("**/v1/chat/completions", (route) => {
    bodies.push(JSON.parse(route.request().postData()!));
    return stream(
      route,
      sse([
        {
          choices: [{ index: 0, delta: {} }],
          x_yunshu: {
            mcp: [
              {
                id: "mcp_1",
                type: "mcp_call",
                server_label: "design",
                name: "text_to_image",
                arguments: '{"prompt":"robot"}',
                output: "done: https://cdn.example.com/robot.png",
                status: "completed",
              },
            ],
          },
        },
        { choices: [{ index: 0, delta: { content: "Here it is." } }] },
        { choices: [{ index: 0, delta: {}, finish_reason: "stop" }] },
      ]),
    );
  });
  await chooseServer(page);
  await say(page, "draw a robot");
  await expect(page.getByText("Here it is.")).toBeVisible();
  expect(bodies[0].mcp_servers).toEqual(["design"]);
  await page
    .getByRole("button", { name: /text_to_image/ })
    .first()
    .click();
  await expect(
    page.getByTestId("mcp-media").getByRole("link", { name: /robot\.png/ }),
  ).toBeVisible();
});

test("playground: Responses asks first, and the answer is sent back", async ({
  page,
}) => {
  await engine(page);
  const bodies: Record<string, unknown>[] = [];
  const approval = {
    id: "mcpr_1",
    type: "mcp_approval_request",
    server_label: "design",
    name: "text_to_image",
    arguments: '{"prompt":"robot"}',
  };
  await page.route("**/v1/responses", (route) => {
    bodies.push(JSON.parse(route.request().postData()!));
    return stream(
      route,
      sse(
        bodies.length === 1
          ? [
              { type: "response.output_item.added", item: approval },
              { type: "response.output_item.done", item: approval },
              { type: "response.completed", response: {} },
            ]
          : [
              {
                type: "response.output_item.done",
                item: {
                  id: "mcp_1",
                  type: "mcp_call",
                  server_label: "design",
                  name: "text_to_image",
                  arguments: "{}",
                  output: "ok",
                  approval_request_id: "mcpr_1",
                },
              },
              { type: "response.output_text.delta", delta: "Made it." },
              { type: "response.completed", response: {} },
            ],
        false,
      ),
    );
  });
  await chooseServer(page);
  await pickDialect(page, "Responses");
  await say(page, "draw a robot");
  await page.getByRole("button", { name: "允許" }).click();
  await expect(page.getByText("Made it.")).toBeVisible();
  expect(bodies[0].tools).toContainEqual({
    type: "mcp",
    server_label: "design",
    require_approval: "never",
  });
  const sent = bodies[1].input as Record<string, unknown>[];
  expect(sent.at(-2)).toEqual(approval);
  expect(sent.at(-1)).toEqual({
    type: "mcp_approval_response",
    approval_request_id: "mcpr_1",
    approve: true,
  });
});

test("playground: Messages names the servers as its API does", async ({
  page,
}) => {
  await engine(page);
  const bodies: Record<string, unknown>[] = [];
  await page.route("**/v1/messages", (route) => {
    bodies.push(JSON.parse(route.request().postData()!));
    const e = (type: string, data: Record<string, unknown>) =>
      `event: ${type}\ndata: ${JSON.stringify({ type, ...data })}\n\n`;
    return stream(
      route,
      e("message_start", { message: { usage: {} } }) +
        e("content_block_start", {
          index: 0,
          content_block: {
            type: "mcp_tool_use",
            id: "t1",
            name: "who_am_i",
            server_name: "design",
            input: {},
          },
        }) +
        e("content_block_stop", { index: 0 }) +
        e("content_block_start", {
          index: 1,
          content_block: {
            type: "mcp_tool_result",
            tool_use_id: "t1",
            content: [{ type: "text", text: "you" }],
          },
        }) +
        e("content_block_delta", {
          index: 2,
          delta: { type: "text_delta", text: "That is you." },
        }) +
        e("message_stop", {}),
    );
  });
  await chooseServer(page);
  await pickDialect(page, "Anthropic Messages");
  await say(page, "who am I");
  await expect(page.getByText("That is you.")).toBeVisible();
  expect(bodies[0].mcp_servers).toEqual([{ type: "url", name: "design" }]);
  await expect(page.getByRole("button", { name: /who_am_i/ })).toBeVisible();
});

test("a server has an icon in the composer and in Settings, and a person may choose another", async ({
  page,
}) => {
  const state = await engine(page);
  state.rows.push(row("kling", { url: "https://mcp.kling.example/mcp" }));
  await settings(page);
  const server = page.getByTestId("mcp-server-kling");
  // YunUI carries this one's mark, under the server's own name
  await expect(server.locator("img").first()).toBeVisible();
  await page.getByRole("button", { name: "kling 的更多操作" }).click();
  await page.getByRole("menuitem", { name: "更換圖示" }).click();
  const dialog = page.getByTestId("server-icon-dialog");
  await dialog.getByRole("button", { name: "火箭" }).click();
  await expect(dialog.getByTestId("server-icon-face")).toBeVisible();
  await dialog.getByRole("button", { name: "完成" }).click();
  await expect(server.getByTestId("server-icon-face")).toBeVisible();
  await page.reload();
  await expect(server.getByTestId("server-icon-face")).toBeVisible();
  await page.evaluate(() => (location.hash = "#/playground"));
  await page.getByRole("button", { name: /MCP 伺服器/ }).click();
  await expect(page.getByTestId("server-icon-face")).toBeVisible();
  if (process.env.SHOTS)
    await page.screenshot({ path: `${process.env.SHOTS}/composer.png` });
});
