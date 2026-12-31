import assert from "node:assert/strict";
import test from "node:test";
import {
  chatProjects,
  datedChats,
  partOfDay,
  readDraft,
  setChatProject,
  writeDraft,
} from "../src/chat-notes.ts";

test("a draft belongs to its conversation and an emptied one is forgotten", () => {
  writeDraft("a", "first");
  writeDraft("b", "second");
  assert.equal(readDraft("a"), "first");
  assert.equal(readDraft("b"), "second");
  writeDraft("a", "  ");
  assert.equal(readDraft("a"), "");
  assert.equal(readDraft("b"), "second");
});
test("only the newest drafts are kept", () => {
  for (let i = 0; i < 60; i++) writeDraft(`d${i}`, String(i));
  assert.equal(readDraft("d0"), "");
  assert.equal(readDraft("d59"), "59");
});
test("a conversation is in one project at a time and can leave it", () => {
  setChatProject("a", "p1");
  setChatProject("a", "p2");
  assert.deepEqual(chatProjects.get(), { a: "p2" });
  setChatProject("a", null);
  assert.deepEqual(chatProjects.get(), {});
});
test("the greeting follows the hour", () => {
  assert.deepEqual([3, 8, 13, 21].map(partOfDay), [
    "night",
    "morning",
    "afternoon",
    "evening",
  ]);
});

test("conversations stand in three runs, newest first", () => {
  const now = new Date(2026, 11, 29, 15).getTime(),
    h = 3_600_000;
  const at = (id: string, ago: number) => ({ id, at: now - ago * h });
  const runs = datedChats(
    [at("old", 24 * 9), at("a", 3), at("b", 1), at("yesterday", 20)],
    now,
  );
  assert.deepEqual(
    runs.map((r) => [r.span, r.rows.map((x) => x.id)]),
    [
      ["today", ["b", "a"]],
      ["week", ["yesterday"]],
      ["older", ["old"]],
    ],
  );
});
