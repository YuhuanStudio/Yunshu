import assert from "node:assert/strict";
import test from "node:test";
import { EMPTY, isEmptyValue, pairOf, pairText } from "../src/pair-text.ts";

test("nothing on either side is one dash, never `- / -`", () => {
  for (const a of [null, undefined, "", "-", "—", NaN])
    for (const b of [null, undefined, "", "-", "—", NaN])
      assert.equal(pairText(a, b), EMPTY, `${String(a)} / ${String(b)}`);
});

test("one side missing keeps the slash with a dash on that side", () => {
  assert.equal(pairText(null, 12), "— / 12");
  assert.equal(pairText("3", "—"), "3 / —");
  assert.equal(pairText(0, undefined), "0 / —");
  assert.equal(pairText("1.2", "128 GB"), "1.2 / 128 GB");
});

test("zero and the text 0 are values, not missing", () => {
  assert.equal(isEmptyValue(0), false);
  assert.equal(isEmptyValue("0"), false);
  assert.equal(pairText(0, 0), "0 / 0");
});

test("a sentence holding the pair gets the same rule", () => {
  const sentence = (a: string, b: string) => `命中 ${a} / ${b}`;
  assert.equal(pairOf(sentence, null, "—"), EMPTY);
  assert.equal(pairOf(sentence, 5, null), "命中 5 / —");
  assert.equal(pairOf(sentence, "5", "9"), "命中 5 / 9");
});

test("the separator is the caller's", () => {
  assert.equal(pairText(1, 2, " · "), "1 · 2");
  assert.equal(pairText(null, null, " · "), EMPTY);
});
