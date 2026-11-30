import assert from "node:assert/strict";
import test from "node:test";
import { pacingVerdict } from "../browser/support/pacing-verdict.ts";

const frames = (ms: number, n: number, jitter = 0) =>
  Array.from({ length: n }, (_, i) => ms + (i % 7 === 0 ? jitter : 0));

test("a scene at the idle cadence passes, whatever the host's own speed", () => {
  assert.deepEqual(
    pacingVerdict(frames(16.7, 600), frames(16.7, 180)).failures,
    [],
  );
  // a slower host (30 fps idle): the scene keeps its share of that, not of 60
  assert.deepEqual(
    pacingVerdict(frames(33.4, 300), frames(33.4, 90)).failures,
    [],
  );
  assert.deepEqual(
    pacingVerdict(frames(40, 300), frames(33.4, 90)).failures,
    [],
  );
});

test("a 50 ms busy loop per frame fails", () => {
  const v = pacingVerdict(frames(16.7 + 50, 150), frames(16.7, 180));
  assert.ok(v.failures.length > 0, JSON.stringify(v));
});

test("stalls beyond the idle rate fail, an isolated pause does not", () => {
  const stalls = frames(16.7, 600).map((d, i) => (i % 20 === 0 ? 400 : d));
  assert.ok(pacingVerdict(stalls, frames(16.7, 180)).failures.length > 0);
  const one = frames(16.7, 600);
  one[300] = 400;
  assert.deepEqual(pacingVerdict(one, frames(16.7, 180)).failures, []);
});

test("a host that cannot render the idle page at 20 fps is not measured", () => {
  assert.throws(
    () => pacingVerdict(frames(200, 100), frames(200, 100)),
    /unusable/,
  );
  assert.throws(
    () => pacingVerdict(frames(16.7, 10), frames(16.7, 180)),
    /incomplete/,
  );
});
