import assert from "node:assert/strict";
import { test } from "node:test";
import {
  DuplexWire,
  isDuplex,
  RATE,
  type DuplexHost,
} from "../src/live/duplex-wire.ts";

function rig(frames: (string | null)[] = []) {
  const sent: any[] = [];
  const log: string[] = [];
  let clock = 0;
  let cursor = 0;
  const host: DuplexHost = {
    send: (e) => sent.push(e),
    play: (s) => {
      const start = Math.max(clock, cursor);
      cursor = start + s.length / RATE;
      return { start, end: cursor };
    },
    now: () => clock,
    flush: () => {
      cursor = clock;
      log.push("flush");
    },
    duck: (g) => log.push(`duck ${g}`),
    hold: () => log.push("hold"),
    release: () => log.push("release"),
    caption: (id, delta) => log.push(`caption ${id} ${delta}`),
    markCut: (id) => log.push(`cut ${id}`),
    frame: () => frames.shift() ?? null,
    runTool: async (name, args) => `${name}:${JSON.stringify(args)}`,
    decode: (b) => new Float32Array(Number(b)),
    encode: (s) => String(s.length),
    changed: () => {},
    ended: (reason) => log.push(`ended ${reason}`),
  };
  const wire = new DuplexWire(
    { instructions: "hi", voice: "zh", tools: [] },
    host,
  );
  const go = () => {
    wire.configure();
    wire.event({ type: "session.updated" });
    wire.event({ type: "x_yunshu.duplex.ready" });
  };
  return { wire, sent, log, go, at: (t: number) => (clock = t) };
}

const speak = (wire: DuplexWire, rid = "r1", item = "i1") => {
  wire.event({ type: "response.created", response: { id: rid } });
  wire.event({
    type: "response.output_audio.delta",
    response_id: rid,
    item_id: item,
    delta: String(RATE),
  });
  wire.event({
    type: "response.output_audio_transcript.delta",
    response_id: rid,
    item_id: item,
    delta: "好",
  });
};

test("chosen by what the engine reports", () => {
  assert.equal(isDuplex({ session: { x_yunshu_duplex: {} } }), true);
  assert.equal(isDuplex({ session: { model: "MiniCPM-o" } }), false);
});

test("no sound before ready; no voice detection; at most two seconds ahead", () => {
  const r = rig();
  r.wire.mic(new Float32Array(960));
  assert.equal(r.sent.length, 0);
  r.go();
  assert.equal(r.sent[0].session.audio.input.turn_detection, null);
  assert.equal(r.sent[1].type, "response.create");
  for (let i = 0; i < 100; i++) r.wire.mic(new Float32Array(960));
  const appended = () =>
    r.sent.filter((e) => e.type === "input_audio_buffer.append").length;
  assert.ok((appended() * 960) / RATE <= 3 && r.wire.behind);
  r.wire.event({ type: "x_yunshu.duplex.step", index: 2 });
  r.wire.mic(new Float32Array(960));
  assert.equal(r.wire.behind, false);
});

test("a picture goes with every second, also when nothing changed: a second without one is not seen", () => {
  const r = rig(["a", "a", "b"]);
  r.go();
  for (let i = 0; i < 75; i++) r.wire.mic(new Float32Array(960)); // three seconds
  const pictures = r.sent.filter(
    (e) => e.item?.content?.[0]?.type === "input_image",
  );
  assert.deepEqual(
    pictures.map((p) => p.item.content[0].image_url),
    ["a", "a", "b"],
  );
});

test("playing and the model's activity are separate", () => {
  const r = rig();
  r.go();
  speak(r.wire);
  r.wire.event({ type: "response.done", response: { id: "r1" } });
  assert.equal(r.wire.playing(), true);
  r.at(2);
  assert.equal(r.wire.playing(), false);
  assert.equal(r.wire.activity(), "listening");
});

test("stop: speaker, then cancel, then the place that was heard after response.done", () => {
  const r = rig();
  r.go();
  speak(r.wire);
  r.at(0.4);
  assert.equal(r.wire.stop(), true);
  assert.equal(r.sent.at(-1).type, "response.cancel");
  speak(r.wire, "r1"); // late pieces of the stopped reply are not played
  assert.equal(r.log.filter((l) => l.startsWith("caption")).length, 1);
  r.wire.event({
    type: "response.done",
    response: { id: "r1", status: "cancelled" },
  });
  assert.deepEqual(r.sent.at(-1), {
    type: "conversation.item.truncate",
    item_id: "i1",
    content_index: 0,
    audio_end_ms: 400,
  });
  assert.ok(r.log.includes("cut i1"));
});

test("a tool call is answered at once, without asking for a reply", async () => {
  const r = rig();
  r.go();
  r.wire.event({
    type: "response.function_call_arguments.done",
    name: "clock",
    arguments: "{}",
    call_id: "c1",
  });
  await new Promise((done) => setTimeout(done, 0));
  assert.equal(r.sent.at(-1).item.type, "function_call_output");
  assert.equal(r.sent.at(-1).item.output, "clock:{}");
  assert.equal(r.sent.filter((e) => e.type === "response.create").length, 1);
});

test("the engine ends the talk: flushed, told, and nothing more is sent", () => {
  const r = rig();
  r.go();
  r.wire.event({
    type: "error",
    error: { code: "duplex_ended", message: "Duplex context is full" },
  });
  assert.ok(r.log.includes("ended Duplex context is full"));
  const n = r.sent.length;
  r.wire.mic(new Float32Array(RATE));
  assert.equal(r.sent.length, n);
});

/** 40 ms of voice or of silence, as the capture worklet hands them in. */
const chunk = (loud: boolean) => new Float32Array(960).fill(loud ? 0.1 : 0);
const say = (wire: DuplexWire, seconds: number, loud: boolean) => {
  for (let i = 0; i < Math.round(seconds / 0.04); i++) wire.mic(chunk(loud));
};

test("a short sound only lowers the voice, which comes back", () => {
  const r = rig();
  r.go();
  speak(r.wire);
  say(r.wire, 0.4, true);
  say(r.wire, 0.7, false);
  assert.deepEqual(
    r.log.filter((l) => l.startsWith("duck")),
    ["duck 0.2", "duck 1"],
  );
  assert.equal(r.log.includes("flush"), false);
});

const done = (wire: DuplexWire, id = "r1") =>
  wire.event({ type: "response.done", response: { id } });

test("a voice that goes on holds the speaker; the model ending its turn drops the queue", () => {
  const r = rig();
  r.go();
  speak(r.wire);
  r.at(0.3);
  say(r.wire, 0.3, true);
  say(r.wire, 0.4, false); // the pause after "Stop,"
  say(r.wire, 0.1, true);
  assert.ok(r.log.includes("hold"));
  assert.equal(r.log.includes("flush"), false); // nothing is dropped yet
  assert.equal(
    r.sent.some(
      (e) => e.type.includes("cancel") || e.type.includes("truncate"),
    ),
    false,
  );
  done(r.wire);
  assert.ok(
    r.log.includes("flush") &&
      r.log.includes("cut i1") &&
      r.log.includes("release"),
  );
  assert.equal(r.sent.at(-1).type, "conversation.item.truncate");
  assert.equal(r.sent.at(-1).audio_end_ms, 300);
  assert.equal(
    r.sent.some((e) => e.type === "response.cancel"),
    false,
  );
  speak(r.wire, "r2", "i2"); // the answer is heard
  assert.equal(r.wire.playing(), true);
});

test("the model going on was not interrupted: the reply goes on, and the same sound holds it no second time", () => {
  const r = rig();
  r.go();
  speak(r.wire);
  say(r.wire, 2.7, true); // a television
  assert.deepEqual(
    r.log.filter((l) => l === "hold" || l === "release"),
    ["hold", "release"],
  );
  assert.equal(r.log.includes("flush"), false);
  assert.equal(r.log.at(-1), "duck 1");
  say(r.wire, 5, true); // still on: neither held nor lowered again
  assert.equal(r.log.at(-1), "duck 1");
  say(r.wire, 0.6, false); // the level falls, then somebody speaks
  say(r.wire, 0.7, true);
  assert.equal(r.log.filter((l) => l === "hold").length, 2);
});

test("a new reply while held answers the person", () => {
  const r = rig();
  r.go();
  speak(r.wire);
  done(r.wire);
  say(r.wire, 0.7, true);
  speak(r.wire, "r2", "i2");
  assert.ok(r.log.includes("cut i1"));
});

test("typed words go only when the talk is ready", () => {
  const r = rig();
  assert.equal(r.wire.type("hello"), false);
  r.go();
  assert.equal(r.wire.type("hello"), true);
  assert.equal(r.sent.at(-1).item.content[0].type, "input_text");
});

test("news waits for the talk, is sent once, and is told when a later reply is heard", () => {
  const r = rig();
  let told = 0;
  const events = () =>
    r.sent.filter((e) => e.type === "x_yunshu.duplex.app_event");
  r.wire.tell("done", () => told++);
  assert.equal(events().length, 0);
  r.go();
  assert.deepEqual([events().length, events()[0].kind, told], [1, "task", 0]);
  speak(r.wire, "before", "i0"); // a reply already under way says nothing of it
  done(r.wire, "before");
  r.wire.event({ type: "x_yunshu.duplex.app_event.added" });
  r.wire.event({ type: "response.created", response: { id: "silent" } });
  done(r.wire, "silent");
  assert.equal(told, 0);
  speak(r.wire, "after", "i1");
  speak(r.wire, "after", "i1");
  assert.deepEqual([told, events().length], [1, 1]);
});
