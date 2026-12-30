import assert from "node:assert/strict";
import test from "node:test";
import type { Group, GroupMessage } from "../src/group-store.ts";
import { calledOn, heardBy, whoAnswers } from "../src/group-talk.ts";

const member = (id: string, name: string, role: string) => ({
  id,
  name,
  role,
  model: "",
  color: "blue" as const,
  notes: "",
});
const group = (over: Partial<Group> = {}): Group => ({
  id: "g",
  name: "Site",
  about: "",
  folder: "",
  answers: "auto",
  approval: "risky",
  keep: "needed",
  members: [
    member("a", "Lead", "負責人"),
    member("b", "Coder", "後端工程師"),
    { ...member("c", "Artist", "畫圖"), kind: "image" as const },
  ],
  lead: "a",
  messages: [],
  createdAt: 0,
  ...over,
});
const said = (
  text: string,
  over: Partial<GroupMessage> = {},
): GroupMessage => ({
  id: text,
  at: 0,
  text,
  to: [],
  ...over,
});

test("a named member answers, whatever the room is set to", () => {
  assert.deepEqual(
    whoAnswers(group({ answers: "all" }), said("x", { to: ["b"] })),
    ["b"],
  );
});
test("auto picks the one whose role fits, else the lead; all puts the lead first", () => {
  assert.deepEqual(whoAnswers(group(), said("後端的錯誤怎麼修？")), ["b"]);
  assert.deepEqual(whoAnswers(group(), said("你好")), ["a"]);
  assert.deepEqual(whoAnswers(group({ answers: "all" }), said("你好")), [
    "a",
    "b",
  ]);
});
test("a member that draws does not talk, and nobody calls on themselves", () => {
  assert.deepEqual(calledOn(group(), "a", "@Artist @Coder @Lead"), ["b"]);
});
test("a member hears its own words as its own, the others by name, one turn a side", () => {
  const heard = heardBy(
    group(),
    group().members[1],
    [said("hi"), said("look", { from: "a" }), said("done", { from: "b" })],
    "You",
  );
  assert.deepEqual(heard, [
    { role: "user", content: "You: hi\n\nLead: look" },
    { role: "assistant", content: "done" },
    { role: "user", content: "…" },
  ]);
});
