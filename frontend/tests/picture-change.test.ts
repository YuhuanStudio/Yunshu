import assert from "node:assert/strict";
import { test } from "node:test";
import { pictureDistance } from "../src/live/picture-change.ts";

// a white picture with a block of one colour over a quarter of it
const picture = (rgb: number[]) => {
  const out = new Uint8ClampedArray(64 * 4).fill(255);
  for (let i = 0; i < 16; i += 1) out.set(rgb, i * 4);
  return out;
};

test("a change of colour alone is a change", () => {
  assert.ok(pictureDistance(picture([0, 0, 255]), picture([255, 0, 0])) > 3);
});

test("the same picture is no change", () => {
  assert.equal(pictureDistance(picture([255, 0, 0]), picture([255, 0, 0])), 0);
});
