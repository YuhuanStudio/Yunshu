import assert from "node:assert/strict";
import test from "node:test";
import {
  SHRINK_AFTER_MS,
  initialAxis,
  nextAxis,
  niceCeil,
} from "../src/motion/axis-core.ts";

test("nice maxima are 1, 2, 2.5, 5 x 10^k", () => {
  assert.deepEqual(
    [0, 0.4, 1, 1.1, 2.2, 3, 7, 18, 51, 95, 120, 260, 2600].map(niceCeil),
    [1, 1, 1, 2, 2.5, 5, 10, 20, 100, 100, 200, 500, 5000],
  );
});

test("the axis grows at once and never ends below the data", () => {
  let a = initialAxis(40);
  assert.equal(a.max, 50);
  a = nextAxis(a, 95, 1000);
  assert.equal(a.max, 100);
  a = nextAxis(a, 400, 2000);
  assert.ok(a.max >= 400);
});

test("it shrinks only after the data stays under 60 percent of the axis for a while", () => {
  let a = initialAxis(95); // 100
  a = nextAxis(a, 30, 0);
  assert.equal(a.max, 100, "not at once");
  a = nextAxis(a, 31, SHRINK_AFTER_MS - 1);
  assert.equal(a.max, 100, "not yet");
  a = nextAxis(a, 32, SHRINK_AFTER_MS + 1);
  assert.equal(a.max, 50, "now, to a nice value that still fits");
});

test("a value back above the threshold cancels the shrink; in between values never trigger it", () => {
  let a = initialAxis(95);
  a = nextAxis(a, 30, 0);
  a = nextAxis(a, 70, 4000); // above 60 %: the timer resets
  a = nextAxis(a, 30, 5000);
  a = nextAxis(a, 30, 5000 + SHRINK_AFTER_MS - 1);
  assert.equal(a.max, 100);
  const flat = nextAxis(initialAxis(60), 55, 1e9);
  assert.equal(flat.max, 100);
});

test("a flat idle zero keeps a floor of 1 and never shrinks below it", () => {
  let a = initialAxis(0);
  assert.equal(a.max, 1);
  a = nextAxis(a, 0, 1e6);
  assert.equal(a.max, 1);
});
