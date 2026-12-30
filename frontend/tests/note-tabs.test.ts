import assert from "node:assert/strict";
import { test } from "node:test";
import { closeNote, noteDesk, openNote } from "../src/noteStore.ts";
import { linkLine, mentionLine } from "../src/noteText.ts";

test("a note opens in the tab in front, or a new one when asked", () => {
  openNote("a");
  openNote("b");
  assert.deepEqual(noteDesk.get().open, ["b"]);
  openNote("c", { newTab: true });
  openNote("b");
  assert.deepEqual(noteDesk.get().open, ["b", "c"]);
  assert.equal(noteDesk.get().active, "b");
  // the graph keeps its tab: what is opened from it stands beside it
  openNote("graph", { newTab: true });
  openNote("d");
  assert.deepEqual(noteDesk.get().open, ["b", "c", "graph", "d"]);
  // an empty tab is filled
  openNote("", { newTab: true });
  openNote("e", { newTab: true });
  assert.deepEqual(noteDesk.get().open, ["b", "c", "graph", "d", "e"]);
  assert.deepEqual(noteDesk.get().recent, ["e", "d", "b", "c", "a"]);
  closeNote("e");
  assert.equal(noteDesk.get().active, "d");
});

test("a mention is a name in plain words", () => {
  assert.equal(mentionLine("see [[Costs]] and `Costs`", "Costs"), null);
  assert.equal(
    mentionLine("a\nthe costs are low", "Costs"),
    "the costs are low",
  );
  assert.equal(
    linkLine("a\nsee [[costs|them]]", "Costs"),
    "see [[costs|them]]",
  );
});
