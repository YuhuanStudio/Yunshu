import assert from "node:assert/strict";
import test, { afterEach, mock } from "node:test";
import {
  BARGE_MS,
  IDLE_MS,
  QUIET_MS,
  LiveSession,
  type LiveConfig,
  type LiveIO,
  type SocketLike,
} from "../src/live/live-session.ts";
import {
  goneFor,
  resolveChoice,
  toUnload,
  missingRoles,
  needs,
  wantsCaptions,
  loadChoice,
} from "../src/live/live-models.ts";

type Event = Record<string, unknown>;

const open: LiveSession[] = [];
// a reply still "playing" on the fake clock would keep its timer, and the run, alive
afterEach(() => open.splice(0).forEach((s) => s.end()));

/** A socket, a microphone, a speaker and a camera that only write down what happens to them. */
function rig(options: Partial<LiveConfig> = {}, fail?: string) {
  const sent: Event[] = [];
  const done: string[] = [];
  let socket!: SocketLike;
  let chunk!: (s: Float32Array) => void;
  let clock = 0;
  let wall = 1000;
  let queuedUntil = 0;
  let gain = 1;
  let shot = 0;
  let same = false;
  const io: LiveIO = {
    socket: () =>
      (socket = {
        readyState: 1,
        send: (d: string) => sent.push(JSON.parse(d) as Event),
        close: () => done.push("socket"),
        onopen: null,
        onmessage: null,
        onerror: null,
        onclose: null,
      }),
    microphoneAvailable: () => fail !== "insecure",
    openMic: async (on) => {
      if (fail && fail !== "insecure")
        throw Object.assign(new Error(), { name: fail });
      chunk = on;
      return { stop: () => done.push("mic") };
    },
    openSpeaker: () => ({
      play(samples) {
        const start = Math.max(clock, queuedUntil);
        queuedUntil = start + samples.length / 24000;
        return { start, end: queuedUntil };
      },
      now: () => clock,
      duck: (g) => void (gain = g),
      hold: () => done.push("hold"),
      release: () => done.push("release"),
      flush: () => void (queuedUntil = 0),
      level: () => 0.5,
      resume: () => {},
      close: () => done.push("speaker"),
    }),
    openPicture: async () => ({
      grab: () => `data:image/jpeg;base64,${same ? "AAAA" : `A${++shot}`}`,
      stop: () => done.push("picture"),
      stream: {},
    }),
    now: () => wall,
  };
  const session = new LiveSession(
    {
      url: "ws://x/v1/realtime?model=m",
      protocols: ["realtime"],
      model: "m",
      omni: false,
      asr: "whisper",
      voice: "alloy",
      instructions: "be short",
      hold: false,
      ...options,
    },
    io,
  );
  open.push(session);
  const say = (event: Event) =>
    socket.onmessage?.({ data: JSON.stringify(event) });
  return {
    session,
    sent,
    done,
    say,
    socket: () => socket,
    types: () => sent.map((e) => e.type as string),
    of: (type: string) => sent.filter((e) => e.type === type),
    gain: () => gain,
    /** The playback clock, seconds. */
    at: (s: number) => void (clock = s),
    /** The wall clock, ms. */
    later: (ms: number) => void (wall += ms),
    /** Whether the shared picture stays as it is. */
    still: (v: boolean) => void (same = v),
    mic: (loud: boolean) => chunk(new Float32Array(960).fill(loud ? 0.3 : 0)),
    state: () => session.getSnapshot().state,
    async open() {
      await session.start();
      socket.onopen?.();
      say({ type: "session.created", session: {} });
      say({ type: "session.updated", session: {} });
    },
    /** A reply that has sent `seconds` of sound and, unless `over`, is still being made. */
    reply(seconds: number, over = false) {
      say({ type: "response.created", response: { id: "r1" } });
      say({
        type: "response.output_audio_transcript.delta",
        response_id: "r1",
        item_id: "a1",
        delta: "Hello there",
      });
      say({
        type: "response.output_audio.delta",
        response_id: "r1",
        item_id: "a1",
        delta: Buffer.alloc(seconds * 48000).toString("base64"),
      });
      if (over)
        say({
          type: "response.done",
          response: { id: "r1", status: "completed" },
        });
    },
    speech(type: "started" | "stopped", ms = 0) {
      say({
        type: `input_audio_buffer.speech_${type}`,
        item_id: "u1",
        ...(type === "started" ? { audio_start_ms: 0 } : { audio_end_ms: ms }),
      });
    },
  };
}

test("hands-free: the session asks for server voice detection, thinking off, and goes through its states", async () => {
  const r = rig({ context: [{ role: "user", text: "earlier" }] });
  assert.equal(r.state(), "connecting");
  await r.open();
  const update = r.sent[0] as {
    session: {
      enable_thinking: boolean;
      audio: { input: { turn_detection: Event; transcription: Event } };
    };
  };
  assert.equal(update.session.enable_thinking, false);
  assert.deepEqual(update.session.audio.input.turn_detection, {
    type: "server_vad",
    interrupt_response: true,
    create_response: true,
    barge_in_min_ms: BARGE_MS,
  });
  assert.deepEqual(update.session.audio.input.transcription, {
    model: "whisper",
  });
  assert.equal(r.of("conversation.item.create").length, 1);
  assert.equal(r.state(), "listening");
  r.mic(true);
  assert.equal(r.of("input_audio_buffer.append").length, 1);
  r.speech("started");
  assert.equal(r.state(), "hearing");
  r.speech("stopped", 900);
  r.say({ type: "input_audio_buffer.committed", item_id: "u1" });
  assert.equal(r.state(), "thinking");
  r.say({
    type: "conversation.item.input_audio_transcription.completed",
    item_id: "u1",
    transcript: "hi",
  });
  r.reply(2);
  assert.equal(r.state(), "speaking");
  assert.deepEqual(
    r.session.getSnapshot().turns.map((t) => [t.role, t.text]),
    [
      ["user", "hi"],
      ["assistant", "Hello there"],
    ],
  );
});

test("speech over the reply lowers it at once, and after a while cuts it and says how much was heard", async () => {
  mock.timers.enable({ apis: ["setTimeout"] });
  try {
    const r = rig();
    await r.open();
    r.reply(5);
    r.at(1.25);
    r.speech("started");
    assert.ok(r.gain() < 1);
    r.later(BARGE_MS);
    r.mic(true);
    mock.timers.tick(BARGE_MS);
    assert.equal(r.of("response.cancel").length, 1);
    assert.equal(r.of("conversation.item.truncate").length, 0);
    r.say({
      type: "response.done",
      response: { id: "r1", status: "cancelled" },
    });
    const [truncate] = r.of("conversation.item.truncate");
    assert.equal(truncate.item_id, "a1");
    assert.equal(truncate.audio_end_ms, 1250);
    assert.equal(r.gain(), 1);
    assert.equal(r.session.getSnapshot().turns[0].cut, true);
    // what was still on the way is not played
    r.say({
      type: "response.output_audio.delta",
      response_id: "r1",
      item_id: "a1",
      delta: Buffer.alloc(48000).toString("base64"),
    });
    assert.notEqual(r.state(), "speaking");
  } finally {
    mock.timers.reset();
  }
});

test("a short noise brings the voice back and cancels nothing", async () => {
  mock.timers.enable({ apis: ["setTimeout"] });
  try {
    const r = rig();
    await r.open();
    r.reply(5, true);
    r.speech("started");
    r.later(BARGE_MS);
    mock.timers.tick(BARGE_MS); // quiet by now
    r.speech("stopped", 100);
    assert.equal(r.gain(), 1);
    assert.equal(r.state(), "speaking");
    assert.equal(r.of("response.cancel").length, 0);
    assert.equal(r.of("conversation.item.truncate").length, 0);
  } finally {
    mock.timers.reset();
  }
});

test("a reply already made is truncated at once, with no cancel", async () => {
  const r = rig();
  await r.open();
  r.reply(5, true);
  r.at(2);
  r.session.tap();
  assert.equal(r.of("response.cancel").length, 0);
  assert.equal(r.of("conversation.item.truncate")[0].audio_end_ms, 2000);
});

test("the engine cutting the reply stops the playback; a late cancel error is nothing", async () => {
  const r = rig();
  await r.open();
  r.reply(5);
  r.at(0.5);
  r.say({ type: "output_audio_buffer.cleared", response_id: "r1" });
  assert.notEqual(r.state(), "speaking");
  r.say({ type: "error", error: { code: "response_cancel_not_active" } });
  assert.equal(r.session.getSnapshot().notice, null);
});

test("hold to talk: nothing is sent until the button is down; release commits and asks", async () => {
  const r = rig({ hold: true });
  await r.open();
  const update = r.sent[0] as {
    session: { audio: { input: { turn_detection: unknown } } };
  };
  assert.equal(update.session.audio.input.turn_detection, null);
  r.mic(true);
  assert.equal(r.of("input_audio_buffer.append").length, 0);
  r.session.press();
  assert.equal(r.state(), "hearing");
  for (let i = 0; i < 10; i++) r.mic(true);
  r.session.releaseTalk();
  assert.deepEqual(r.types().slice(-2), [
    "input_audio_buffer.commit",
    "response.create",
  ]);
  // a tap holds no words
  r.session.press();
  r.session.releaseTalk();
  assert.equal(r.types().at(-1), "input_audio_buffer.clear");
  assert.equal(r.of("input_audio_buffer.commit").length, 1);
});

test("the picture goes with each turn and the one before is taken out", async () => {
  const r = rig();
  await r.open();
  await r.session.setPicture("screen");
  r.speech("started");
  r.speech("stopped", 900);
  r.later(1500);
  r.speech("started");
  const kinds = r.types().filter((t) => t.startsWith("conversation.item."));
  assert.deepEqual(kinds, [
    "conversation.item.create",
    "conversation.item.delete",
    "conversation.item.create",
  ]);
  await r.session.setPicture(null);
  assert.equal(r.types().at(-1), "conversation.item.delete");
  assert.deepEqual(r.done, ["picture"]);
});

test("an omni model gets the picture after the words, then the reply is asked for", async () => {
  const r = rig({ omni: true, asr: "" });
  await r.open();
  await r.session.setPicture("camera");
  const detection = r.of("session.update").at(-1) as {
    session: { audio: { input: { turn_detection: Event } } };
  };
  assert.equal(
    detection.session.audio.input.turn_detection.create_response,
    false,
  );
  r.speech("started");
  assert.equal(r.of("conversation.item.create").length, 0);
  r.speech("stopped", 900);
  r.say({ type: "input_audio_buffer.committed", item_id: "u1" });
  r.say({ type: "conversation.item.added", item: { id: "u1" } });
  assert.deepEqual(r.types().slice(-2), [
    "conversation.item.create",
    "response.create",
  ]);
});

test("a function call is asked about, run, answered, and the model goes on", async () => {
  const ran: unknown[] = [];
  let allow = true;
  const r = rig({
    tools: [
      {
        name: "look",
        description: "",
        parameters: {},
        run: async (args) => (ran.push(args), "seen"),
      },
    ],
    approve: async () => allow,
  });
  await r.open();
  assert.equal(
    (r.sent[0] as { session: { tools: unknown[] } }).session.tools.length,
    1,
  );
  const call = () => {
    r.say({ type: "response.created", response: { id: "r1" } });
    r.say({
      type: "response.function_call_arguments.done",
      response_id: "r1",
      call_id: "c1",
      name: "look",
      arguments: '{"a":1}',
    });
    r.say({
      type: "response.done",
      response: { id: "r1", status: "completed" },
    });
  };
  call();
  await new Promise((done) => setImmediate(done));
  assert.deepEqual(ran, [{ a: 1 }]);
  assert.deepEqual(r.types().slice(-2), [
    "conversation.item.create",
    "response.create",
  ]);
  allow = false;
  call();
  await new Promise((done) => setImmediate(done));
  assert.equal(ran.length, 1);
  const out = r.of("conversation.item.create").at(-1) as {
    item: { output: string };
  };
  assert.match(out.item.output, /declined/);
});

test("hanging up and a lost socket release everything", async () => {
  const r = rig();
  await r.open();
  await r.session.setPicture("camera");
  r.session.end();
  assert.deepEqual(r.done.sort(), ["mic", "picture", "socket", "speaker"]);
  assert.equal(r.state(), "ended");

  const lost = rig();
  await lost.open();
  lost.socket().onclose?.();
  assert.equal(lost.session.getSnapshot().problem, "lost");
  assert.ok(lost.done.includes("mic"));
});

test("news from beside the conversation waits for a quiet moment", async () => {
  mock.timers.enable({ apis: ["setTimeout"] });
  try {
    const r = rig();
    await r.open();
    let said = 0;
    r.speech("started");
    r.session.tell("[Task t1 is finished.]", () => said++);
    r.later(QUIET_MS);
    mock.timers.tick(QUIET_MS);
    assert.equal(r.of("conversation.item.create").length, 0);
    r.speech("stopped", 900);
    r.later(QUIET_MS);
    mock.timers.tick(QUIET_MS);
    assert.deepEqual(r.types().slice(-2), [
      "conversation.item.create",
      "response.create",
    ]);
    // delivered once the reply is heard, not when it is asked for
    assert.equal(said, 0);
    r.say({ type: "response.created", response: { id: "n1" } });
    r.say({
      type: "response.done",
      response: { id: "n1", status: "completed" },
    });
    assert.equal(said, 1);
  } finally {
    mock.timers.reset();
  }
});

test("a picture that has not changed is not sent again", async () => {
  const r = rig();
  await r.open();
  await r.session.setPicture("screen");
  r.still(true);
  r.speech("started");
  r.later(1500);
  r.speech("started");
  assert.equal(r.of("conversation.item.create").length, 1);
  assert.equal(r.session.getSnapshot().seen, "data:image/jpeg;base64,AAAA");
});

test("after a long silence the microphone is let go, and waking takes it again", async () => {
  mock.timers.enable({ apis: ["setTimeout"] });
  try {
    const r = rig();
    await r.open();
    mock.timers.tick(IDLE_MS);
    assert.equal(r.session.getSnapshot().state, "idle");
    assert.equal(r.session.getSnapshot().mic, "off");
    assert.deepEqual(r.done, ["mic"]);
    await r.session.wake();
    assert.equal(r.session.getSnapshot().mic, "open");
  } finally {
    mock.timers.reset();
  }
});

test("typing during a conversation stops the reply and asks for the next", async () => {
  const r = rig();
  await r.open();
  r.reply(5);
  assert.equal(
    r.session.type("like this", ["data:image/png;base64,QQ=="]),
    true,
  );
  assert.deepEqual(r.types().slice(-3), [
    "response.cancel",
    "conversation.item.create",
    "response.create",
  ]);
  const item = r.of("conversation.item.create")[0] as {
    item: { content: { type: string }[] };
  };
  assert.deepEqual(
    item.item.content.map((c) => c.type),
    ["input_image", "input_text"],
  );
  assert.equal(r.session.getSnapshot().turns.at(-1)?.text, "like this");
});

test("why there is no microphone is told apart", async () => {
  for (const [fail, problem] of [
    ["insecure", "insecure"],
    ["NotAllowedError", "denied"],
    ["NotFoundError", "nomic"],
    ["NotReadableError", "micfailed"],
  ]) {
    const r = rig({}, fail);
    await r.session.start();
    assert.equal(r.session.getSnapshot().problem, problem);
  }
});

const card = (more: Record<string, unknown> = {}) => ({ ...more });
const chat = (
  id: string,
  input: string[],
  output: string[],
  more: Record<string, unknown> = {},
) => ({
  id,
  kind: "vlm",
  loaded: false,
  input_modalities: input,
  output_modalities: output,
  card: card(more),
});
const TEXT = chat("text", ["text", "image"], ["text"]);
const HEARS = chat("hears", ["text", "audio"], ["text"]);
const OMNI = chat("omni", ["text", "audio"], ["text", "audio"]);
const DUPLEX = chat("duplex", ["text", "audio"], ["text", "audio"], {
  duplex: true,
  voices: ["en", "zh"],
});
const ASR = { id: "asr", kind: "asr", loaded: false };
const TTS = { id: "kokoro", kind: "tts", loaded: true };

test("only what the main model lacks is asked of another, by what the engine reports", () => {
  assert.deepEqual(needs(TEXT), ["main", "asr", "tts"]);
  assert.deepEqual(needs(HEARS), ["main", "tts"]);
  assert.deepEqual(needs(OMNI), ["main"]);
  assert.deepEqual(needs(DUPLEX), ["main"]);
  assert.deepEqual(needs(undefined), ["main"]);
  // captions: from another model where the main one hears and writes none of its own
  assert.deepEqual(
    [TEXT, HEARS, OMNI, DUPLEX].map((m) => wantsCaptions(m)),
    [false, true, false, false],
  );
  const writes = chat("d2", ["text", "audio"], ["text", "audio"], {
    duplex: true,
    duplexCaptions: true,
  });
  assert.equal(wantsCaptions(writes), true);
});

test("default models fill what is missing; a voice the model has is used", () => {
  const models = [TEXT, HEARS, DUPLEX, ASR, TTS];
  const defaults = { chat: "text", speak: "kokoro", transcribe: "asr" };
  const c = resolveChoice({}, models, defaults);
  assert.deepEqual([c.main, c.asr, c.tts], ["text", "asr", "kokoro"]);
  assert.deepEqual(missingRoles(c, models), []);
  const d = resolveChoice({ main: "duplex" }, models, defaults);
  assert.deepEqual([d.voice, d.captions], ["en", ""]);
  // an engine that writes captions beside the talk: by the recognition model there is, unless that was turned off
  const writes = {
    ...DUPLEX,
    id: "writes",
    card: { ...DUPLEX.card, duplexCaptions: true },
  };
  const all = [...models, writes];
  assert.equal(
    resolveChoice({ main: "writes" }, all, defaults).captions,
    "asr",
  );
  assert.equal(
    resolveChoice({ main: "writes", captions: "" }, all, defaults).captions,
    "",
  );
  assert.equal(
    resolveChoice({ main: "duplex", voice: "zh" }, models).voice,
    "zh",
  );
  // what is loaded and speaks for itself would answer in its place
  const loaded = [{ ...OMNI, loaded: true }, ...models];
  assert.deepEqual(
    toUnload(c, loaded).map((m) => m.id),
    ["omni"],
  );
  const own = resolveChoice({ main: "omni" }, loaded);
  assert.deepEqual(toUnload(own, loaded), []);
  // a named model that is gone leaves its place empty and is said
  const lost = resolveChoice({ main: "text", tts: "old" }, models);
  assert.equal(lost.tts, "");
  assert.deepEqual(goneFor({ main: "text", tts: "old" }, models), ["old"]);
  assert.deepEqual(missingRoles(resolveChoice({}, []), []), ["main"]);
});

test("a choice saved with the three ways is carried over once, and the old words are gone", () => {
  const store = new Map<string, string>();
  const was = (globalThis as any).localStorage;
  (globalThis as any).localStorage = {
    getItem: (k: string) => store.get(k) ?? null,
    setItem: (k: string, v: string) => void store.set(k, v),
  };
  try {
    for (const [saved, main] of [
      [{ mode: "combo", think: "a", hear: "b", omni: "c" }, "a"],
      [{ mode: "hear", think: "a", hear: "b", omni: "c" }, "b"],
      [{ mode: "omni", think: "a", hear: "b", omni: "c" }, "c"],
      [{ omni: "c" }, "c"],
    ] as const) {
      store.set("yunshu.live.choice", JSON.stringify({ ...saved, voice: "x" }));
      assert.deepEqual(loadChoice(), { voice: "x", main });
      assert.deepEqual(JSON.parse(store.get("yunshu.live.choice")!), {
        voice: "x",
        main,
      });
    }
  } finally {
    (globalThis as any).localStorage = was;
  }
});

test("a model that hears is sent the sound; without a recognition model the turn is still shown", async () => {
  const r = rig({ hear: true, asr: "" });
  await r.open();
  const update = r.sent[0] as {
    session: {
      input_audio_mode: string;
      audio: { input: { transcription: unknown } };
    };
  };
  assert.equal(update.session.input_audio_mode, "direct");
  assert.equal(update.session.audio.input.transcription, null);
  r.speech("started");
  r.speech("stopped", 900);
  r.say({ type: "input_audio_buffer.committed", item_id: "u1" });
  assert.equal(r.session.getSnapshot().turns[0].spoken, true);
});

test("news cut before it sounded is said again; once it sounds it is delivered", async () => {
  mock.timers.enable({ apis: ["setTimeout"] });
  try {
    const r = rig();
    await r.open();
    let said = 0;
    const wait = () => {
      r.later(QUIET_MS);
      mock.timers.tick(QUIET_MS);
    };
    r.session.tell("[Task t1 is finished.]", () => said++);
    wait();
    r.say({ type: "response.created", response: { id: "n1" } });
    r.say({
      type: "response.done",
      response: { id: "n1", status: "cancelled" },
    });
    assert.equal(said, 0);
    assert.equal(r.types().at(-1), "conversation.item.delete");
    wait();
    r.say({ type: "response.created", response: { id: "n2" } });
    r.say({
      type: "response.output_audio.delta",
      response_id: "n2",
      item_id: "a2",
      delta: Buffer.alloc(4800).toString("base64"),
    });
    assert.equal(said, 1);
  } finally {
    mock.timers.reset();
  }
});

test("a session the engine calls full duplex is configured as one, with no voice detection, and no hold", async () => {
  const r = rig({ hold: true, context: [{ role: "user", text: "earlier" }] });
  await r.session.start();
  r.socket().onopen?.();
  assert.equal(r.sent.length, 0); // nothing before the engine has said which contract it speaks
  r.say({ type: "session.created", session: { x_yunshu_duplex: {} } });
  const update = r.sent[0] as {
    session: { instructions: string; audio: { input: Event } };
  };
  assert.equal(update.session.audio.input.turn_detection, null);
  assert.match(update.session.instructions, /earlier/);
  r.say({ type: "session.updated", session: {} });
  r.say({ type: "x_yunshu.duplex.ready" });
  const now = r.session.getSnapshot();
  assert.deepEqual(
    [now.duplex, now.hold, now.state, now.mic],
    [true, false, "listening", "open"],
  );
  r.session.setMuted(true);
  r.mic(true); // a muted microphone still sends its seconds, silent
  const sent = r.of("input_audio_buffer.append").at(-1) as { audio: string };
  assert.ok(Buffer.from(sent.audio, "base64").every((b) => b === 0));
  r.session.setMuted(false);
  r.reply(2);
  assert.equal(r.session.getSnapshot().activity, "speaking");
  r.session.tap();
  assert.equal(r.of("response.cancel").length, 1);
  r.say({
    type: "error",
    error: { code: "duplex_ended", message: "context is full" },
  });
  const ended = r.session.getSnapshot();
  assert.equal(ended.state, "error");
  assert.equal(ended.problem, "lost");
  assert.deepEqual(ended.notice, { kind: "engine", detail: "context is full" });
});

test("what the person says is counted without any caption: a task may then be asked for again", async () => {
  const r = rig();
  await r.open();
  assert.equal(r.session.spokenTimes(), 0);
  r.later(5000);
  r.mic(true);
  r.later(40);
  r.mic(true); // the same utterance
  assert.equal(r.session.spokenTimes(), 1);
  r.mic(false);
  r.later(QUIET_MS);
  r.mic(true);
  assert.equal(r.session.spokenTimes(), 2);
  r.session.type("and again");
  assert.equal(r.session.spokenTimes(), 3);
});

test("in a full-duplex talk, news from before the talk is ready is told later and counted when heard", async () => {
  const r = rig();
  await r.session.start();
  let told = 0;
  r.session.tell("the search is done", () => told++);
  r.say({ type: "session.created", session: { x_yunshu_duplex: {} } });
  r.say({ type: "session.updated", session: {} });
  assert.equal(r.of("x_yunshu.duplex.app_event").length, 0);
  r.say({ type: "x_yunshu.duplex.ready" });
  assert.equal(r.of("x_yunshu.duplex.app_event").length, 1);
  assert.equal(r.of("conversation.item.create").length, 0);
  r.say({ type: "x_yunshu.duplex.app_event.added", kind: "task" });
  assert.equal(told, 0);
  r.reply(1);
  assert.equal(told, 1);
});

test("the person's captions of a full-duplex talk are kept, for the eye and for a task", async () => {
  const r = rig();
  await r.session.start();
  r.say({ type: "session.created", session: { x_yunshu_duplex: {} } });
  r.say({ type: "session.updated", session: {} });
  r.say({ type: "x_yunshu.duplex.ready" });
  r.say({
    type: "conversation.item.input_audio_transcription.completed",
    item_id: "u1",
    transcript: "book a room for Thursday",
  });
  assert.deepEqual(
    r.session.getSnapshot().turns.map((x) => [x.role, x.text]),
    [["user", "book a room for Thursday"]],
  );
});

test("a full-duplex talk given a model for captions asks for them, and says so when it has none", async () => {
  for (const captions of ["asr", ""]) {
    const r = rig({ captions });
    await r.session.start();
    r.say({ type: "session.created", session: { x_yunshu_duplex: {} } });
    const update = r.sent[0] as {
      session: { audio: { input: { transcription: unknown } } };
    };
    assert.deepEqual(
      update.session.audio.input.transcription,
      captions ? { model: captions } : null,
    );
    assert.equal(r.session.getSnapshot().wordless, !captions);
  }
});

test("a search of the call always names a model", async () => {
  const { searchesWith } = await import("../src/live/live-models.ts");
  const call = { main: "duplex", task: "" };
  // nobody chose a helper and no default for searching: the model of the call; the name was empty (12-31)
  assert.equal(searchesWith({}, call), "duplex");
  assert.equal(searchesWith({ main: "old" }, call), "duplex");
  assert.equal(
    searchesWith({}, { main: "duplex", task: "default" }),
    "default",
  );
  assert.equal(searchesWith({ task: "chosen" }, call), "chosen");
});
