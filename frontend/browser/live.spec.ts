import { expect, test, type Page, type WebSocketRoute } from "@playwright/test";
import { quietFeed } from "./support/quiet-feed";
import { installStudio } from "./support/studio-fixtures";

type Event = Record<string, any>;

/** What the engine says a model of each kind takes and gives. */
const TAKES: Record<string, [string[], string[]]> = {
  llm: [["text"], ["text"]],
  vlm: [["text", "image"], ["text"]],
  omni: [
    ["text", "image", "audio"],
    ["text", "audio"],
  ],
  asr: [["audio"], ["text"]],
  tts: [["text"], ["audio"]],
  image_gen: [["text"], ["image"]],
};
const model = (id: string, kind: string, loaded = true) => ({
  id,
  input_modalities: TAKES[kind]![0],
  output_modalities: TAKES[kind]![1],
  kind,
  loaded,
  loading: false,
  pinned: false,
  size_gb: 3,
});
const COMBO = [
  model("Qwen3-4B-MLX-4bit", "llm"),
  model("Qwen3.5-9B-MLX-4bit", "vlm", false),
  model("cohere-transcribe-2.0", "asr"),
  model("Kokoro-82M-bf16", "tts"),
];

interface Mock {
  sent: Event[];
  calls: string[];
  models: ReturnType<typeof model>[];
  refuse?: boolean;
  ws?: WebSocketRoute;
  closed: number;
  say: (e: Event) => void;
  of: (type: string) => Event[];
}

async function live(
  page: Page,
  models = COMBO,
  created: object = {},
): Promise<Mock> {
  await installStudio(page);
  const mock: Mock = {
    sent: [],
    calls: [],
    models: structuredClone(models),
    closed: 0,
    say: (e) => mock.ws!.send(JSON.stringify(e)),
    of: (type) => mock.sent.filter((e) => e.type === type),
  };
  await page.route("**/v1/yunshu/status", (route) =>
    route.fulfill({
      json: {
        object: "yunshu.status",
        version: "fixture",
        state: "ready",
        uptime_s: 100,
        load_error: null,
        models: mock.models,
        memory: { active_gb: 12, cache_gb: 2, peak_gb: 14, total_gb: 64 },
        requests: { active: 0, queued: 0, prefill: 0, decode: 0, items: [] },
        last: null,
        throughput: {
          window_s: 60,
          requests: 0,
          prompt_tokens: 0,
          completion_tokens: 0,
          live_decode_tps: null,
          cold_prefill_tps: null,
          window_decode_tps: null,
        },
      },
    }),
  );
  await page.route("**/v1/models/{load,unload/*}", (route) => {
    const path = new URL(route.request().url()).pathname.replace(/^.*\/v1/, "");
    mock.calls.push(path);
    const id = path.split("/").pop()!;
    if (path.startsWith("/models/unload/")) {
      if (mock.refuse)
        return route.fulfill({
          status: 409,
          json: { detail: "active requests in progress" },
        });
      mock.models.find((m) => m.id === id)!.loaded = false;
    } else {
      const m = mock.models.find(
        (m) => m.id === route.request().postDataJSON().model,
      );
      if (m) m.loaded = true;
    }
    return route.fulfill({ json: { ok: true } });
  });
  await page.routeWebSocket(/\/v1\/realtime/, (ws) => {
    ws.send(JSON.stringify({ type: "session.created", session: created }));
    ws.onClose(() => mock.closed++);
    ws.onMessage((m) => {
      const e = JSON.parse(String(m)) as Event;
      if (e.type === "input_audio_buffer.append") return;
      mock.sent.push(e);
      mock.ws = ws;
      // the probe says nothing; a session does
      if (e.type === "session.update")
        ws.send(
          JSON.stringify({
            type: "session.updated",
            session: { output_modalities: ["audio"] },
          }),
        );
    });
  });
  // every track the page opens, so that a test can see them all stopped
  // a microphone, a camera and a screen made in the page: WebKit has no flag for pretend ones
  await page.addInitScript(() => {
    const w = window as any;
    w.__tracks = [];
    const give = (stream: MediaStream) => {
      w.__tracks.push(...stream.getTracks());
      return stream;
    };
    const picture = () => {
      const canvas = document.createElement("canvas");
      canvas.width = 640;
      canvas.height = 360;
      const ink = canvas.getContext("2d")!;
      let n = 0;
      setInterval(() => {
        ink.fillStyle = `hsl(${(n += 40) % 360} 60% 40%)`;
        ink.fillRect(0, 0, 640, 360);
      }, 100);
      ink.fillRect(0, 0, 640, 360);
      return canvas.captureStream(10).getVideoTracks();
    };
    const sound = () => {
      const audio = new AudioContext();
      const out = audio.createMediaStreamDestination();
      audio.createOscillator().connect(out);
      return out.stream.getAudioTracks();
    };
    MediaDevices.prototype.getUserMedia = async (c) =>
      give(
        new MediaStream([
          ...(c?.audio ? sound() : []),
          ...(c?.video ? picture() : []),
        ]),
      );
    MediaDevices.prototype.getDisplayMedia = async () =>
      give(new MediaStream(picture()));
  });
  return mock;
}

const liveTracks = (page: Page) =>
  page.evaluate(
    () =>
      (window as any).__tracks.filter(
        (t: MediaStreamTrack) => t.readyState === "live",
      ).length,
  );
const orb = (page: Page) =>
  page.getByTestId("live-call").locator('[data-yunui="agent-orb"]');
const captions = (page: Page) => page.locator('[data-yunui="live-captions"]');
/** A button of the call, by what it says it does. */
const press = (page: Page, name: string | RegExp) =>
  page.getByTestId("live-call").getByRole("button", { name, exact: true });
const chat = (page: Page) =>
  page.goto("/console/#/playground", { waitUntil: "domcontentloaded" });
const callButton = (page: Page) =>
  page.getByRole("button", { name: "即時對話", exact: true });
const settings = (page: Page) =>
  page.goto("/console/#/settings/live", { waitUntil: "domcontentloaded" });
/** Back to the chat from the settings window, and press its call button. */
async function callFromChat(page: Page) {
  await chat(page);
  await callButton(page).click();
}

async function start(page: Page) {
  await chat(page);
  await callButton(page).click();
  await expect(page.getByTestId("voice-state")).toHaveText("請說話");
}

const pcm = (seconds: number) =>
  Buffer.alloc(seconds * 48000).toString("base64");

function turn(mock: Mock, seconds = 4) {
  mock.say({
    type: "input_audio_buffer.speech_started",
    item_id: "u1",
    audio_start_ms: 0,
  });
  mock.say({
    type: "input_audio_buffer.speech_stopped",
    item_id: "u1",
    audio_end_ms: 1500,
  });
  mock.say({ type: "input_audio_buffer.committed", item_id: "u1" });
  mock.say({
    type: "conversation.item.input_audio_transcription.completed",
    item_id: "u1",
    transcript: "今天天氣怎麼樣？",
  });
  mock.say({ type: "response.created", response: { id: "r1" } });
  mock.say({
    type: "response.output_audio_transcript.delta",
    response_id: "r1",
    item_id: "a1",
    delta: "我這裡看不到即時天氣，不過你可以告訴我所在的城市。",
  });
  mock.say({
    type: "response.output_audio.delta",
    response_id: "r1",
    item_id: "a1",
    delta: pcm(seconds),
  });
}

test("a hands-free conversation: captions, states, interruption, hang up, history", async ({
  page,
}) => {
  const mock = await live(page);
  await start(page);
  const update = mock.of("session.update")[0].session;
  expect(update.enable_thinking).toBe(false);
  expect(update.audio.input.turn_detection).toMatchObject({
    type: "server_vad",
    interrupt_response: true,
    create_response: true,
  });
  expect(update.audio.input.transcription).toEqual({
    model: "cohere-transcribe-2.0",
  });
  turn(mock, 8);
  await expect(page.getByTestId("voice-state")).toHaveText("回答中");
  await expect(captions(page)).toContainText("今天天氣怎麼樣？");
  await expect(orb(page)).toHaveAttribute("data-state", "speaking");
  await orb(page).click();
  await expect.poll(() => mock.of("response.cancel").length).toBe(1);
  mock.say({
    type: "response.done",
    response: { id: "r1", status: "cancelled" },
  });
  await expect.poll(() => mock.of("conversation.item.truncate").length).toBe(1);
  await expect(captions(page)).toContainText("已打斷");
  await expect(page.getByTestId("voice-state")).toHaveText("請說話");
  await press(page, "靜音").click();
  await expect(page.getByTestId("voice-state")).toHaveText("已靜音");
  await expect(orb(page)).toHaveAttribute("data-state", "muted");
  await press(page, "隱藏字幕").click();
  await expect(captions(page)).toHaveCount(0);
  // all of it is in the transcript, over the call; Escape closes only that
  await press(page, "逐字稿").click();
  await expect(page.getByTestId("voice-transcript")).toContainText(
    "今天天氣怎麼樣？",
  );
  await page.keyboard.press("Escape");
  await expect(page.getByTestId("voice-transcript")).toHaveCount(0);
  await press(page, "結束對話").click();
  await expect(page.getByTestId("live-call")).toHaveCount(0);
  await expect.poll(() => liveTracks(page)).toBe(0);
  await expect.poll(() => mock.closed).toBeGreaterThan(0);
  await expect(page.getByText("今天天氣怎麼樣？").first()).toBeVisible();
  await expect(page.getByText("我這裡看不到即時天氣").first()).toBeVisible();
});

test("Escape hangs up and the focus goes back to the button", async ({
  page,
}) => {
  await live(page);
  await chat(page);
  // pressed from the keyboard: Safari does not focus a clicked button
  await callButton(page).press("Enter");
  await expect(page.getByTestId("voice-state")).toHaveText("請說話");
  await page.keyboard.press("Escape");
  await expect(page.getByTestId("live-call")).toHaveCount(0);
  await expect.poll(() => liveTracks(page)).toBe(0);
  await expect(callButton(page)).toBeFocused();
});

test("leaving the page releases the microphone", async ({ page }) => {
  const mock = await live(page);
  await start(page);
  await page.evaluate(() => (location.hash = "#/studio/speech"));
  await expect(page.getByTestId("live-call")).toHaveCount(0);
  await expect.poll(() => liveTracks(page)).toBe(0);
});

test("screen sharing: a sign, the newest frame with each turn, one press to stop", async ({
  page,
}) => {
  const mock = await live(page, [
    model("Qwen3.5-9B-MLX-4bit", "vlm"),
    ...COMBO.slice(2),
  ]);
  await start(page);
  await press(page, "分享螢幕").click();
  await expect(page.getByTestId("voice-sharing")).toContainText(
    "模型看得到你的螢幕",
  );
  await expect
    .poll(() =>
      page
        .locator('[data-yunui="camera-preview"] video')
        .evaluate((v: HTMLVideoElement) => v.videoWidth),
    )
    .toBeGreaterThan(0);
  mock.say({
    type: "input_audio_buffer.speech_started",
    item_id: "u1",
    audio_start_ms: 0,
  });
  await expect.poll(() => mock.of("conversation.item.create").length).toBe(1);
  expect(
    mock.of("conversation.item.create")[0].item.content[0].image_url,
  ).toMatch(/^data:image\/jpeg;base64,/);
  await expect(page.getByTestId("voice-seen")).toContainText(
    "模型看到的是這一張",
  );
  await press(page, "停止分享").click();
  await expect(page.getByTestId("voice-sharing")).toHaveCount(0);
  await expect.poll(() => mock.of("conversation.item.delete").length).toBe(1);
  await expect.poll(() => liveTracks(page)).toBe(1);
});

test("a model that cannot see keeps camera and screen off and says why", async ({
  page,
  browserName,
}) => {
  await live(page);
  await start(page);
  await expect(press(page, "分享螢幕")).toHaveAttribute(
    "aria-disabled",
    "true",
  );
  const camera = press(page, "開啟相機");
  await expect(camera).toHaveAccessibleDescription(/這個模型看不到畫面/);
  await press(page, "靜音").focus();
  // Safari's Tab goes past buttons unless Option is held
  await page.keyboard.press(browserName === "webkit" ? "Alt+Tab" : "Tab");
  await expect(camera).toBeFocused();
  await expect(page.getByText("這個模型看不到畫面").last()).toBeVisible();
});

test("hold to talk commits and asks for the reply", async ({ page }) => {
  const mock = await live(page);
  await settings(page);
  await page
    .getByRole("radio", { name: "按住說話" })
    .or(page.getByRole("button", { name: "按住說話" }))
    .or(page.getByRole("tab", { name: "按住說話" }))
    .first()
    .click();
  await callFromChat(page);
  await expect(page.getByTestId("voice-state")).toHaveText("按住按鈕說話");
  expect(
    mock.of("session.update")[0].session.audio.input.turn_detection,
  ).toBeNull();
  await expect(page.getByTestId("voice-talk")).toBeEnabled();
  await page.getByTestId("voice-talk").hover();
  await page.mouse.down();
  await page.waitForTimeout(700);
  await page.mouse.up();
  await expect.poll(() => mock.of("response.create").length).toBe(1);
  expect(mock.of("input_audio_buffer.commit").length).toBe(1);
});

test("a loaded model that speaks for itself is named and unloaded before another starts; a refusal is shown", async ({
  page,
}) => {
  const mock = await live(page, [...COMBO, model("Qwen3-Omni", "omni")]);
  await settings(page);
  await expect(page.getByTestId("voice-unload")).toContainText("Qwen3-Omni");
  mock.refuse = true;
  await callFromChat(page);
  // something will be unloaded: the call asks before it starts
  await page.getByTestId("live-call").getByTestId("voice-connect").click();
  await expect(page.getByTestId("live-call")).toContainText("使用中");
  mock.refuse = false;
  await page.getByTestId("live-call").getByTestId("voice-connect").click();
  await expect(page.getByTestId("voice-state")).toHaveText("請說話");
  expect(mock.calls).toContain("/models/unload/Qwen3-Omni");
});

test("what is missing is said over the chat, which leads to settings, not downloads", async ({
  page,
}) => {
  await live(page, [model("Qwen3-4B-MLX-4bit", "llm")]);
  await callFromChat(page);
  const sheet = page.getByTestId("live-call");
  await expect(sheet.getByTestId("voice-missing-asr")).toBeVisible();
  await expect(sheet.getByTestId("voice-connect")).toBeDisabled();
  await expect(sheet.locator('a[href="#/downloads"]')).toHaveCount(0);
  await expect(
    sheet.getByRole("link", { name: "即時對話設定" }),
  ).toHaveAttribute("href", "#/settings/live");
});

const chosen = (page: Page, choice: object) =>
  page.addInitScript(
    (c) => localStorage.setItem("yunshu.live.choice", JSON.stringify(c)),
    choice,
  );
const HEARS = {
  ...model("Some-Audio-Model", "vlm"),
  input_modalities: ["text", "image", "audio"],
} as any;

test("only what the main model lacks is asked for", async ({ page }) => {
  await chosen(page, { main: "Qwen3-4B-MLX-4bit" });
  await live(page);
  await settings(page);
  await expect(page.getByTestId("live-role-asr")).toBeVisible();
  await expect(page.getByTestId("live-role-tts")).toBeVisible();
  await expect(page.getByTestId("live-captions")).toHaveCount(0);
  await expect(page.locator('[data-testid^="voice-way-"]')).toHaveCount(0);
});

test("a model that hears gets the sound, with captions optional; a choice of the old ways is carried over", async ({
  page,
}) => {
  await chosen(page, { mode: "hear", hear: "Some-Audio-Model" });
  const mock = await live(page, [HEARS, ...COMBO.slice(2)]);
  await settings(page);
  await expect(page.getByTestId("live-role-asr")).toHaveCount(0);
  await expect(page.getByTestId("live-captions")).toBeVisible();
  expect(
    await page.evaluate(() => localStorage.getItem("yunshu.live.choice")),
  ).not.toContain("hear");
  await callFromChat(page);
  await expect(page.getByTestId("voice-state")).toHaveText("請說話");
  const session = mock.of("session.update")[0].session;
  expect(session.input_audio_mode).toBe("direct");
});

test("on a quiet engine the voices follow the model's card when it arrives", async ({
  page,
}) => {
  const talks = {
    ...model("Talking-Model", "vlm"),
    input_modalities: ["text", "image", "audio"],
    output_modalities: ["text", "audio"],
  } as any;
  await chosen(page, { main: "Talking-Model" });
  const mock = await live(page, [talks, ...COMBO.slice(2)]);
  await quietFeed(page, {
    object: "yunshu.status",
    version: "fixture",
    state: "ready",
    uptime_s: 100,
    load_error: null,
    models: mock.models,
    memory: { active_gb: 12, cache_gb: 2, peak_gb: 14, total_gb: 64 },
    requests: { active: 0, queued: 0, prefill: 0, decode: 0, items: [] },
    last: null,
    throughput: { window_s: 60, requests: 0 },
  });
  await page.route(/\/v1\/models$/, async (route) => {
    // late: the status is long drawn by then, and nothing else will redraw the page
    await new Promise((done) => setTimeout(done, 1500));
    await route.fulfill({
      json: {
        object: "list",
        data: [
          {
            id: "Talking-Model",
            yunshu: {
              input_modalities: talks.input_modalities,
              output_modalities: talks.output_modalities,
              audio: { task: "spoken_answers", voices: ["en", "zh"] },
            },
          },
        ],
      },
    });
  });
  await settings(page);
  await expect(page.getByTestId("voice-voice")).toContainText("英文");
  await expect(page.getByTestId("voice-own")).toContainText(
    "Talking-Model 自己開口說話",
  );
  await expect(page.getByTestId("voice-own")).toContainText("中文");
  await expect(page.getByTestId("live-role-tts")).toHaveCount(0);
});

test("a refused microphone is said in plain words", async ({ page }) => {
  await live(page);
  await page.addInitScript(() => {
    MediaDevices.prototype.getUserMedia = () =>
      Promise.reject(new DOMException("no", "NotAllowedError"));
  });
  await callFromChat(page);
  await expect(page.getByTestId("live-call")).toContainText(
    "沒有取得麥克風權限",
  );
  await page.waitForTimeout(500);
});

test("a lost connection releases the microphone and offers to reconnect", async ({
  page,
}) => {
  const mock = await live(page);
  await start(page);
  turn(mock);
  await expect(captions(page)).toContainText("今天天氣");
  await mock.ws!.close();
  // the orb goes on being drawn while the connection is taken up again
  await expect(orb(page)).toHaveAttribute("data-state", "offline");
  await expect
    .poll(() =>
      orb(page)
        .locator("canvas")
        .evaluate((c: HTMLCanvasElement) =>
          c
            .getContext("2d")!
            .getImageData(0, 0, c.width, c.height)
            .data.some((v) => v > 0),
        ),
    )
    .toBe(true);
  // taken up again by itself, after the old microphone was let go
  await expect.poll(() => mock.of("session.update").length).toBe(2);
  await expect.poll(() => liveTracks(page)).toBe(1);
  await expect(page.getByTestId("voice-state")).toHaveText("請說話");
  // what was said before is given to the new session
  await expect
    .poll(() => mock.of("conversation.item.create").length)
    .toBeGreaterThanOrEqual(2);
});

test("from the chat: the messages are the context and both sides join the conversation", async ({
  page,
}) => {
  const mock = await live(page);
  await page.route("**/v1/chat/completions", (route) =>
    route.fulfill({
      contentType: "text/event-stream",
      body: 'data: {"choices":[{"delta":{"content":"好的。"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n',
    }),
  );
  await page.goto("/console/#/playground", { waitUntil: "domcontentloaded" });
  const prompt = page.getByRole("textbox").first();
  await prompt.fill("記住，我叫小明。");
  await prompt.press("Enter");
  await expect(page.getByText("好的。")).toBeVisible();
  await page.getByRole("button", { name: "即時對話", exact: true }).click();
  await expect(page.getByTestId("voice-state")).toHaveText("請說話");
  const seeded = mock
    .of("conversation.item.create")
    .map((e) => e.item.content[0].text);
  expect(seeded).toEqual(["記住，我叫小明。", "好的。"]);
  turn(mock);
  await expect(captions(page)).toContainText("今天天氣");
  await press(page, "結束對話").click();
  await expect(page.getByTestId("live-call")).toHaveCount(0);
  await expect(page.getByText("今天天氣怎麼樣？")).toBeVisible();
  await expect(page.getByText("我這裡看不到即時天氣")).toBeVisible();
});

const sse = (events: unknown[]) =>
  events.map((e) => `data: ${JSON.stringify(e)}\n\n`).join("");
const reply = (text: string) =>
  sse([
    {
      type: "response.output_item.added",
      item: {
        id: "ws1",
        type: "web_search_call",
        action: { query: "weather" },
      },
    },
    { type: "response.output_text.delta", delta: text },
    {
      type: "response.output_item.done",
      item: { id: "ws1", type: "web_search_call", status: "completed" },
    },
    { type: "response.completed", response: {} },
  ]);
function call(mock: Mock, name: string, args: object) {
  mock.say({ type: "response.created", response: { id: "r9" } });
  mock.say({
    type: "response.function_call_arguments.done",
    response_id: "r9",
    call_id: "c1",
    name,
    arguments: JSON.stringify(args),
  });
  mock.say({
    type: "response.done",
    response: { id: "r9", status: "completed" },
  });
}
const items = (mock: Mock) =>
  mock.of("conversation.item.create").map((e) => JSON.stringify(e.item));

test("a delegated task runs beside the talk, can wait, and its result is said", async ({
  page,
}) => {
  const mock = await live(page);
  const asked: { headers: Record<string, string>; body: any }[] = [];
  let finish!: () => void;
  const gate = new Promise<void>((r) => (finish = r));
  await page.route("**/v1/responses", async (route) => {
    asked.push({
      headers: route.request().headers(),
      body: route.request().postDataJSON(),
    });
    await gate;
    await route.fulfill({
      contentType: "text/event-stream",
      body: reply("台北今天多雲，約 24 度。"),
    });
  });
  await start(page);
  const update = mock.of("session.update")[0].session;
  expect(update.tools.map((t: any) => t.name)).toContain("delegate_task");
  call(mock, "delegate_task", { request: "查台北今天的天氣", kind: "search" });
  await expect
    .poll(() => items(mock).some((x) => x.includes("started")))
    .toBe(true);
  await expect.poll(() => mock.of("response.create").length).toBe(1);
  await expect(page.getByTestId("voice-task")).toHaveAttribute(
    "data-state",
    "running",
  );
  expect(asked[0].headers["x-yunshu-class"]).toBe("background");
  expect(asked[0].body.tools).toContainEqual({ type: "web_search" });
  // the reply to "started" is over; the person is quiet
  mock.say({ type: "response.created", response: { id: "r10" } });
  mock.say({
    type: "response.done",
    response: { id: "r10", status: "completed" },
  });
  finish();
  await expect(page.getByTestId("voice-task")).toHaveAttribute(
    "data-state",
    "done",
  );
  await expect
    .poll(
      () =>
        items(mock).some(
          (x) => x.includes("[Task t1") && x.includes("台北今天多雲"),
        ),
      { timeout: 8000 },
    )
    .toBe(true);
  await page.getByRole("button", { name: "開啟結果" }).click();
  await expect(page.getByTestId("voice-task-result")).toContainText(
    "台北今天多雲",
  );
  await page.keyboard.press("Escape");
  await expect(page.getByTestId("live-call")).toBeVisible();
  // the list is there again after hanging up
  await press(page, "結束對話").click();
  await callButton(page).click();
  await expect(page.getByTestId("voice-task")).toContainText(
    "查台北今天的天氣",
  );
});

test("handing over by hand, on a phone: a pill opens the sheet, stop stops", async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await live(page);
  await page.route("**/v1/responses", () => new Promise(() => {}));
  await start(page);
  await page.getByTestId("voice-more").click();
  await page.getByRole("menuitem", { name: "交辦任務" }).click();
  await page
    .getByTestId("voice-handover")
    .getByRole("textbox")
    .fill("整理今天的重點");
  await page
    .getByTestId("voice-handover")
    .getByRole("button", { name: "交辦", exact: true })
    .click();
  // the transcript opened from the menu closes by Escape, and the call goes on
  await page.getByTestId("voice-more").click();
  await page.getByRole("menuitem", { name: "逐字稿" }).click();
  await expect(page.getByTestId("voice-transcript")).toBeAttached();
  await page.waitForTimeout(500);
  await page.keyboard.press("Escape");
  await expect(page.getByTestId("voice-transcript")).toHaveCount(0);
  await expect(page.getByTestId("live-call")).toBeVisible();
  await page.getByTestId("voice-tasks-pill").click();
  await expect(page.getByTestId("voice-task")).toContainText("整理今天的重點");
  await page.waitForTimeout(500);
  await page.getByTestId("voice-task-stop").click();
  await expect(page.getByTestId("voice-task")).toHaveAttribute(
    "data-state",
    "cancelled",
  );
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth),
  ).toBeLessThanOrEqual(390);
});

test("a coding agent's approval is answered only by the button", async ({
  page,
}) => {
  await page.addInitScript(() =>
    localStorage.setItem(
      "yunshu.live.choice",
      JSON.stringify({ harness: "codex", project: "/p/demo" }),
    ),
  );
  const mock = await live(page);
  const answers: any[] = [];
  const events = (list: any[]) =>
    list
      .map((e, i) => `data: ${JSON.stringify({ seq: i + 1, ts: 0, ...e })}\n\n`)
      .join("");
  await page.route("**/v1/yunshu/agent/**", async (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path.endsWith("/sessions"))
      return route.fulfill({ json: { id: "s1" } });
    if (path.includes("/approvals/")) {
      answers.push(route.request().postDataJSON());
      return route.fulfill({ json: { answered: true } });
    }
    if (path.endsWith("/events"))
      return route.fulfill({
        contentType: "text/event-stream",
        body:
          events([
            { type: "user", text: "fix" },
            { type: "status", state: "running" },
            { type: "approval", id: "a1", kind: "shell", title: "npm test" },
            { type: "status", state: "waiting_approval" },
          ]) + ": open\n\n",
      });
    return route.fulfill({ json: { accepted: true } });
  });
  await start(page);
  call(mock, "delegate_task", { request: "修測試", kind: "agent" });
  await expect(page.getByTestId("voice-task")).toContainText("npm test");
  await page.waitForTimeout(1500);
  expect(answers).toEqual([]);
  await page
    .getByTestId("voice-task")
    .getByRole("button", { name: "允許" })
    .click();
  await expect.poll(() => answers).toEqual([{ decision: "once" }]);
});

for (const width of [1440, 390])
  test(`a full-duplex call says under the orb that only the model is written down, over its words, at ${width}`, async ({
    page,
  }) => {
    await page.setViewportSize({ width, height: 900 });
    const mock = await live(page, COMBO, { x_yunshu_duplex: {} });
    await chat(page);
    await callButton(page).click();
    await expect
      .poll(() => mock.of("session.update").length)
      .toBeGreaterThan(0);
    mock.say({ type: "x_yunshu.duplex.ready" });
    mock.say({ type: "response.created", response: { id: "d1" } });
    mock.say({
      type: "response.output_audio_transcript.delta",
      response_id: "d1",
      item_id: "i1",
      delta: "好的，彩虹是陽光穿過水珠分開的顏色。",
    });
    const note = page.getByTestId("voice-duplex-captions");
    const said = page.getByText("彩虹是陽光").first();
    await expect(note).toBeVisible();
    await expect(said).toBeVisible();
    if (process.env.OUT)
      await page.screenshot({ path: `${process.env.OUT}/duplex-${width}.png` });
    const a = (await note.boundingBox())!,
      b = (await said.boundingBox())!;
    // one column: the note over the words, both on the middle line
    expect(a.y + a.height).toBeLessThanOrEqual(b.y);
    expect(
      Math.abs(a.x + a.width / 2 - (b.x + b.width / 2)),
    ).toBeLessThanOrEqual(2);
  });

for (const width of [1440, 1100, 390])
  test(`the task panel keeps one left edge and a margin at ${width}`, async ({
    page,
  }) => {
    await page.setViewportSize({ width, height: 900 });
    await page.addInitScript(() =>
      localStorage.setItem(
        "yunshu.live.choice",
        JSON.stringify({ draw: true }),
      ),
    );
    const mock = await live(page, [...COMBO, model("Z-Image", "image_gen")]);
    await page.route("**/v1/yunshu/models/*/fit", (route) =>
      route.fulfill({ json: { verdict: "fits", would_evict: [] } }),
    );
    await page.route("**/v1/images/generations", (route) =>
      route.fulfill({
        json: {
          data: [
            {
              b64_json:
                "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhWpXCQAAAABJRU5ErkJggg==",
            },
          ],
        },
      }),
    );
    await start(page);
    call(mock, "delegate_task", { request: "a red fox", kind: "picture" });
    const pill = page.getByTestId("voice-tasks-pill");
    const task = page.getByTestId("voice-task");
    await expect(task.or(pill).first()).toBeVisible();
    if (!(await task.count())) await pill.click();
    await expect(task).toHaveAttribute("data-state", "done");
    const left = async (what: import("@playwright/test").Locator) =>
      Math.round((await what.boundingBox())!.x);
    const words = await left(task.getByText("a red fox").first());
    const picture = await left(task.locator("img").first());
    expect(Math.abs(words - picture)).toBeLessThanOrEqual(1);
    // the picture is what was asked for: it is shown to be looked at, not as a stamp
    expect(
      (await task.locator("img").first().boundingBox())!.width,
    ).toBeGreaterThan(240);
    const panel = page.locator("aside").filter({ has: task });
    if (await panel.count()) {
      // where its words begin, not its box
      const heading = await panel
        .locator("h3")
        .evaluate((h) =>
          Math.round(
            h.getBoundingClientRect().x +
              parseFloat(getComputedStyle(h).paddingLeft),
          ),
        );
      expect(Math.abs(heading - words)).toBeLessThanOrEqual(1);
      expect(heading - (await left(panel))).toBeGreaterThanOrEqual(12);
      // one surface: the call has no fill of its own beside the window's, and the orb stays over the middle
      const call = page.locator('[data-yunui="live-call"]');
      expect(
        await call.evaluate((e) => getComputedStyle(e).backgroundColor),
      ).toBe("rgba(0, 0, 0, 0)");
      if (width === 1440) {
        const box = (await call.boundingBox())!;
        expect(Math.abs(box.x + box.width / 2 - width / 2)).toBeLessThanOrEqual(
          1,
        );
      }
    }
  });

test("a picture that was not made is a failed task, with the reason, and is not handed over again", async ({
  page,
}) => {
  await page.addInitScript(() =>
    localStorage.setItem("yunshu.live.choice", JSON.stringify({ draw: true })),
  );
  const mock = await live(page, [...COMBO, model("Z-Image", "image_gen")]);
  await page.route("**/v1/yunshu/models/*/fit", (route) =>
    route.fulfill({ json: { verdict: "fits", would_evict: [] } }),
  );
  await page.route("**/v1/images/generations", (route) =>
    route.fulfill({
      status: 503,
      json: {
        error: { message: "waited 120 s for room", code: "memory_busy" },
      },
    }),
  );
  await start(page);
  call(mock, "delegate_task", {
    request: "畫一隻雪地裡的紅狐狸",
    kind: "picture",
  });
  await expect(page.getByTestId("voice-task")).toHaveAttribute(
    "data-state",
    "failed",
  );
  await expect(page.getByTestId("voice-task")).toContainText(
    /沒有畫出圖片。 這台 Mac 的記憶體放不下/,
  );
  // the "started" reply is over
  mock.say({ type: "response.created", response: { id: "r10" } });
  mock.say({
    type: "response.done",
    response: { id: "r10", status: "completed" },
  });
  await expect
    .poll(
      () =>
        items(mock).some(
          (x) => x.includes("失敗了") && x.includes("沒要求就不要再交出去"),
        ),
      { timeout: 8000 },
    )
    .toBe(true);
  call(mock, "delegate_task", {
    request: "畫一隻雪地裡的紅狐狸。",
    kind: "picture",
  });
  await expect
    .poll(() => items(mock).some((x) => x.includes("already handed over")))
    .toBe(true);
  await expect(page.getByTestId("voice-task")).toHaveCount(1);
});

test("a drawing: the person allows the unload first; with a picture the task is done", async ({
  page,
}) => {
  await page.addInitScript(() =>
    localStorage.setItem("yunshu.live.choice", JSON.stringify({ draw: true })),
  );
  const mock = await live(page, [
    ...COMBO,
    model("Z-Image", "image_gen", false),
  ]);
  await page.route("**/v1/yunshu/models/*/fit", (route) =>
    route.fulfill({
      json: { verdict: "fits", would_evict: ["Qwen3.5-9B-MLX-4bit"] },
    }),
  );
  const png =
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhWpXqQAAAABJRU5ErkJggg==";
  let asked = 0;
  await page.route(
    "**/v1/images/generations",
    (route) => (
      asked++,
      route.fulfill({ json: { data: [{ b64_json: png }] } })
    ),
  );
  await start(page);
  call(mock, "delegate_task", {
    request: "畫一隻雪地裡的紅狐狸",
    kind: "picture",
  });
  await expect(page.getByTestId("voice-task")).toContainText("先卸載");
  expect(asked).toBe(0);
  await page.waitForTimeout(800);
  await page
    .getByTestId("voice-task")
    .getByRole("button", { name: "允許" })
    .click();
  await expect(page.getByTestId("voice-task")).toHaveAttribute(
    "data-state",
    "done",
  );
  await expect(page.getByTestId("voice-task").locator("img")).toBeVisible();
});

test("made small it goes on beside other pages, and can be opened or hung up", async ({
  page,
}) => {
  const mock = await live(page);
  await start(page);
  await press(page, "縮成小窗").click();
  const small = page.getByTestId("voice-mini");
  await expect(small).toContainText("請說話");
  await expect(page.getByTestId("live-call")).toHaveCount(0);
  await page.evaluate(() => (location.hash = "#/studio/speech"));
  await small.getByRole("button", { name: "靜音", exact: true }).click();
  await expect(small).toContainText("已靜音");
  await small.getByRole("button", { name: "放大" }).click();
  await expect(page.getByTestId("voice-state")).toHaveText("已靜音");
  await press(page, "縮成小窗").click();
  await small.getByRole("button", { name: "結束對話" }).click();
  await expect(small).toHaveCount(0);
  await expect.poll(() => liveTracks(page)).toBe(0);
  await expect.poll(() => mock.closed).toBeGreaterThan(0);
});

test("while a call runs the button brings it back instead of starting another", async ({
  page,
}) => {
  await live(page);
  await start(page);
  await press(page, "縮成小窗").click();
  await expect(page.getByTestId("voice-mini")).toBeVisible();
  const sessions = await page.evaluate(() => (window as any).__tracks.length);
  await callButton(page).click();
  await expect(page.getByTestId("live-call")).toBeVisible();
  await expect(page.getByTestId("voice-mini")).toHaveCount(0);
  expect(await page.evaluate(() => (window as any).__tracks.length)).toBe(
    sessions,
  );
});

test("the call button of the Agent page starts a call, kept as a chat", async ({
  page,
}) => {
  const mock = await live(page);
  // one installed agent and one project: the composer is there
  await page.route("**/v1/yunshu/agent/**", (route) => {
    const path = new URL(route.request().url()).pathname.split("/agent/")[1];
    return route.fulfill({
      json:
        path === "harnesses"
          ? {
              data: [
                {
                  harness: "codex",
                  label: "Codex",
                  installed: true,
                  modes: ["build"],
                },
              ],
            }
          : path === "projects"
            ? {
                roots: ["/p"],
                configured: ["/p"],
                projects: [{ path: "/p/demo", name: "demo", root: "/p" }],
              }
            : { data: [] },
    });
  });
  await page.goto("/console/#/agent", { waitUntil: "domcontentloaded" });
  await callButton(page).click();
  await expect(page.getByTestId("voice-state")).toHaveText("請說話");
  turn(mock);
  await expect(captions(page)).toContainText("今天天氣");
  await press(page, "結束對話").click();
  await expect(page.getByText("通話內容已存成一個對話。")).toBeVisible();
});

test("on a narrow window a waiting question stands in the call, answered only by its button", async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.addInitScript(() =>
    localStorage.setItem("yunshu.live.choice", JSON.stringify({ draw: true })),
  );
  const mock = await live(page, [
    ...COMBO,
    model("Z-Image", "image_gen", false),
  ]);
  await page.route("**/v1/yunshu/models/*/fit", (route) =>
    route.fulfill({
      json: { verdict: "fits", would_evict: ["Qwen3.5-9B-MLX-4bit"] },
    }),
  );
  await start(page);
  call(mock, "delegate_task", { request: "畫一隻紅狐狸", kind: "picture" });
  await expect(page.getByTestId("voice-task")).toContainText("先卸載");
  await expect(orb(page)).toHaveAttribute("data-state", "asking");
  await page.getByRole("button", { name: "拒絕" }).waitFor();
  await page.waitForTimeout(800);
  await page.getByRole("button", { name: "拒絕" }).click();
  await expect(page.getByRole("button", { name: "拒絕" })).toHaveCount(0);
});

test("the orb stands still for less motion, and rests while the page is hidden", async ({
  page,
}) => {
  await page.emulateMedia({ reducedMotion: "reduce" });
  await live(page);
  await start(page);
  await press(page, "靜音").click();
  const picture = () =>
    orb(page)
      .locator("canvas")
      .evaluate((c: HTMLCanvasElement) => c.toDataURL());
  // the passing over to the muted figure ends
  await page.waitForTimeout(3000);
  const first = await picture();
  await page.waitForTimeout(600);
  expect(await picture()).toBe(first);
  await page.emulateMedia({ reducedMotion: "no-preference" });
  await expect.poll(picture).not.toBe(first);
  await page.evaluate(() =>
    Object.defineProperty(document, "hidden", {
      configurable: true,
      get: () => true,
    }),
  );
  await page.waitForTimeout(200);
  const hidden = await picture();
  await page.waitForTimeout(600);
  expect(await picture()).toBe(hidden);
});

test("opened over plain HTTP from another device, the call offers the same console over HTTPS", async ({
  page,
}) => {
  await live(page);
  await page.route("**/console/https.json", (route) =>
    route.fulfill({ json: { port: 19443 } }),
  );
  // what such a page has: no microphone at all
  await page.addInitScript(() => {
    Object.defineProperty(navigator, "mediaDevices", { value: undefined });
    window.open = (url) => {
      document.documentElement.dataset.opened = String(url);
      return null;
    };
  });
  await chat(page);
  await callButton(page).click();
  const change = page.getByTestId("voice-https");
  await expect(change).toHaveText("用 HTTPS 開啟");
  await change.click();
  await expect(page.locator("html")).toHaveAttribute(
    "data-opened",
    /^https:\/\/[^/]+:19443\/console\/\?from=http/,
  );
});

test("the chat's voice button says why there is no microphone and leads to HTTPS", async ({
  page,
}) => {
  await live(page);
  await page.route("**/console/https.json", (route) =>
    route.fulfill({ json: { port: 19443 } }),
  );
  await page.addInitScript(() => {
    Object.defineProperty(navigator, "mediaDevices", { value: undefined });
    window.open = (url) => {
      document.documentElement.dataset.opened = String(url);
      return null;
    };
  });
  await chat(page);
  await page
    .getByRole("button", { name: /語音輸入|錄音/ })
    .first()
    .click();
  await page.getByRole("button", { name: "用 HTTPS 開啟" }).click();
  await expect(page.locator("html")).toHaveAttribute(
    "data-opened",
    /^https:\/\/[^/]+:19443\/console\//,
  );
});

test("on a page in Traditional Chinese what is spoken is written so, whatever the model wrote", async ({
  page,
}) => {
  const mock = await live(page);
  await start(page);
  mock.say({ type: "input_audio_buffer.committed", item_id: "u1" });
  mock.say({
    type: "conversation.item.input_audio_transcription.completed",
    item_id: "u1",
    // i18n-ignore
    transcript: "\u8ddf\u6211\u8bf4\u8bf4\u53f0\u5357\u7684\u7f8e\u98df", // Simplified, as a recognition model writes it
  });
  await expect(captions(page)).toContainText("跟我說說台南的美食");
  await page.getByTestId("voice-transcript-open").click();
  await expect(page.getByTestId("voice-transcript")).toContainText(
    "跟我說說台南的美食",
  );
});

test("hanging up while the browser grants the call lock releases the late grant", async ({
  page,
}) => {
  const mock = await live(page);
  await page.addInitScript(() => {
    const w = window as any;
    w.__callLocked = false;
    Object.defineProperty(navigator, "locks", {
      configurable: true,
      value: {
        request: (
          _name: string,
          _options: unknown,
          callback: (lock: object) => Promise<void>,
        ) =>
          new Promise<void>((resolve) => {
            w.__grantCall = () => {
              w.__callLocked = true;
              void callback({}).then(() => {
                w.__callLocked = false;
                resolve();
              });
            };
          }),
      },
    });
  });
  await chat(page);
  await callButton(page).click();
  await expect
    .poll(() => page.evaluate(() => typeof (window as any).__grantCall))
    .toBe("function");
  await press(page, "結束對話").click();
  await page.evaluate(() => (window as any).__grantCall());
  await expect
    .poll(() => page.evaluate(() => (window as any).__callLocked))
    .toBe(false);
  expect(mock.of("session.update")).toHaveLength(0);
});
