import assert from "node:assert/strict";
import test from "node:test";
import { groupStore, type Group } from "../src/group-store.ts";
import {
  retryTalk,
  stopTalk,
  talk,
  talks,
  type TalkEnv,
} from "../src/group-talk-run.ts";
import { HEARD_CHARS, heardBy } from "../src/group-talk.ts";

const member = (id: string, name: string) => ({
  id,
  name,
  role: "",
  model: "",
  color: "blue" as const,
  notes: "",
});
const room = (id: string): Group => ({
  id,
  name: id,
  about: "",
  folder: "",
  answers: "all",
  approval: "risky",
  keep: "needed",
  members: [member("a", "Ann"), member("b", "Bo")],
  lead: "a",
  messages: [{ id: "u", at: 0, text: "hi", to: [] }],
  createdAt: 0,
});
const env = (reply: (n: number) => string | Error): TalkEnv => {
  let n = 0;
  return {
    pick: () => "m",
    mcp: [],
    async stream(_body, onDelta) {
      const out = reply(n++);
      if (out instanceof Error) throw out;
      onDelta({ content: out });
    },
    describe: (e) => ({ message: (e as Error).message }),
  };
};
const texts = (id: string) =>
  groupStore
    .get()
    .find((g) => g.id === id)!
    .messages.map((m) => `${m.from ?? "you"}:${m.text}`);

test("each member answers once, and a retry does not repeat those who had", async () => {
  groupStore.set([room("r")]);
  await talk(
    "r",
    env((n) => (n ? new Error("down") : "one")),
  );
  assert.equal(talks.get().r!.problem!.message, "down");
  assert.deepEqual(talks.get().r!.rest, ["b"]);
  assert.deepEqual(texts("r"), ["you:hi", "a:one"]);
  await retryTalk(
    "r",
    env(() => "two"),
  );
  assert.deepEqual(texts("r"), ["you:hi", "a:one", "b:two"]);
  assert.equal(talks.get().r, undefined);
});

test("stopping keeps what was said, two rooms answer apart, a deleted room stops", async () => {
  groupStore.set([room("x"), room("y"), room("z")]);
  const held: TalkEnv = {
    ...env(() => ""),
    stream: (_body, onDelta, signal) =>
      new Promise((_done, fail) => {
        onDelta({ content: "half" });
        signal.addEventListener("abort", () => fail(new Error("aborted")));
      }),
  };
  const runs = ["x", "y", "z"].map((id) => talk(id, held));
  await new Promise((r) => setTimeout(r, 10));
  assert.equal(talks.get().x!.live!.text, "half");
  assert.equal(talks.get().y!.live!.text, "half");
  stopTalk("x");
  groupStore.set((all) => all.filter((g) => g.id !== "z"));
  assert.deepEqual(texts("x"), ["you:hi", "a:half"]);
  assert.equal(groupStore.get()[0]!.messages[1]!.cut, "stopped");
  assert.equal(talks.get().z, undefined);
  stopTalk("y");
  await Promise.all(runs);
  assert.deepEqual(texts("x"), ["you:hi", "a:half"]);
});

test("a member who calls on another hands over, once, and a long room is cut to its newest words", async () => {
  const lead = { ...room("h"), answers: "lead" as const };
  groupStore.set([lead]);
  await talk(
    "h",
    env((n) => (n ? "done" : "@Bo your turn")),
  );
  const messages = groupStore.get()[0]!.messages;
  assert.deepEqual(messages[2]!.handoff, { from: "a", to: "b" });
  assert.equal(messages[3]!.text, "done");
  const long = "x".repeat(HEARD_CHARS);
  const heard = heardBy(
    lead,
    lead.members[0]!,
    [
      { id: "1", at: 0, text: "old", to: [] },
      { id: "2", at: 0, text: long, to: [] },
    ],
    "You",
  );
  assert.equal(heard.length, 1);
  assert.ok(!heard[0]!.content.includes("old"));
});

test("with no model to speak with, the room says so and nothing is added", async () => {
  groupStore.set([room("n")]);
  await talk("n", { ...env(() => "x"), pick: () => undefined });
  assert.equal(talks.get().n!.problem!.detail, undefined);
  assert.deepEqual(talks.get().n!.rest, ["a", "b"]);
  assert.deepEqual(texts("n"), ["you:hi"]);
});
