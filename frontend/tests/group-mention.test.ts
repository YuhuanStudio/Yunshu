import assert from "node:assert/strict";
import { test } from "node:test";
import { insertMention, mentionsIn } from "../src/group-mention.ts";

const members = [
  { id: "a", name: "Ann" },
  { id: "b", name: "Ann Lee" },
  { id: "c", name: "小安" },
];

test("a mention is added once, with a space where one is needed", () => {
  assert.equal(insertMention("", "Ann"), "@Ann ");
  assert.equal(insertMention("see", "Ann"), "see @Ann ");
  assert.equal(insertMention("@Ann ", "Ann"), "@Ann ");
  assert.equal(insertMention("@Anna ", "Ann"), "@Anna @Ann ");
});

test("the longest name wins, and a Latin name must end", () => {
  assert.deepEqual(mentionsIn("@Ann Lee hi", members), ["b"]);
  assert.deepEqual(mentionsIn("@ann and @Ann Lee", members), ["a", "b"]);
  assert.deepEqual(mentionsIn("@Annabel", members), []);
  assert.deepEqual(mentionsIn("@小安幫我看", members), ["c"]);
});
