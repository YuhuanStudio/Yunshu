import { test } from "node:test";
import assert from "node:assert/strict";
import { captionTail, orbStateOf } from "../src/live/live-orb.ts";
import type { LiveSnapshot } from "../src/live/live-session.ts";
import type { Task } from "../src/live/task-bus.ts";

const now = (patch: Partial<LiveSnapshot> = {}): LiveSnapshot => ({
  mic: "open",
  playing: false,
  activity: "listening",
  hearing: false,
  idle: false,
  seen: null,
  state: "listening",
  problem: null,
  notice: null,
  turns: [],
  muted: false,
  hold: false,
  picture: null,
  startedAt: 1,
  ...patch,
});
const task = (state: Task["state"], kind: Task["kind"] = "search") =>
  ({ state, kind }) as Task;

test("the orb shows one state for all that is so at once", () => {
  const of = (
    patch: Partial<LiveSnapshot>,
    tasks: Task[] = [],
    reconnecting = false,
  ) => orbStateOf(now(patch), tasks, reconnecting);
  assert.equal(of({ startedAt: null }), "connecting");
  assert.equal(of({}), "listening");
  assert.equal(of({ problem: "lost" }, [], true), "offline");
  assert.equal(of({ problem: "denied" }), "error");
  assert.equal(of({ hearing: true, playing: true }), "hearing");
  assert.equal(of({ playing: true }, [task("waiting")]), "speaking");
  assert.equal(of({ activity: "thinking" }, [task("waiting")]), "asking");
  assert.equal(of({ activity: "tool" }), "working");
  assert.equal(of({}, [task("running")]), "searching");
  assert.equal(of({}, [task("running", "agent")]), "working");
  // muted stays visible while work goes on beside it
  assert.equal(of({ muted: true }, [task("running")]), "muted");
  assert.equal(of({ idle: true }), "idle");
});

test("a long caption keeps its end, from a sentence where there is one", () => {
  assert.equal(captionTail("short", 20), "short");
  assert.equal(captionTail("第一句話很長很長。第二句話。", 16), "…第二句話。");
  assert.equal(captionTail("one two three. four five", 14), "…four five");
  // a full-width letter takes the room of two
  assert.equal(captionTail("一二三四五六", 6), "…四五六");
});
