import assert from "node:assert/strict";
import test from "node:test";
import {
  analyze,
  widthEvents,
  widthSeries,
} from "../scripts/stability-analyze.mjs";

// The width ratchet and the readout pacing tests live in YunUI with the code (src/__tests__/live-*-core.test.ts).

test("widthEvents counts an eased step once and spots A -> B -> A", () => {
  const eased = [100, 100, 103, 108, 112, 112, 112].map((w, i) => ({
    t: i * 50,
    w,
  }));
  const e = widthEvents(eased);
  assert.equal(e.steps, 1);
  assert.equal(e.flips, 0);
  const flip = [80, 80, 87, 87, 80, 80].map((w, i) => ({ t: i * 250, w }));
  assert.equal(widthEvents(flip).flips, 1);
  const spaced = [80, 87, 87, 87, 87, 87, 87, 87, 87, 87, 87, 87, 87, 80].map(
    (w, i) => ({ t: i * 500, w }),
  );
  assert.equal(
    widthEvents(spaced).flips,
    0,
    "going back after 3 s is a settled change",
  );
});

test("analyze separates a resized element from one that was only shoved", () => {
  const frames = [
    {
      t: 0,
      scrollTop: 0,
      boxes: { 1: [0, 0, 80, 20], 2: [88, 0, 50, 20] },
      dead: {},
    },
    {
      t: 50,
      scrollTop: 0,
      boxes: { 1: [0, 0, 87, 20], 2: [95, 0, 50, 20] },
      dead: { 1: 4 },
    },
    {
      t: 100,
      scrollTop: 0,
      boxes: { 1: [0, 0, 87, 20], 2: [95, 0, 50, 20] },
      dead: {},
    },
  ];
  const a = analyze(frames, { 1: "pill", 2: "next" });
  assert.equal(a.steps, 1);
  assert.equal(a.shoves, 1);
  assert.deepEqual(a.shoved, [["next", 1]]);
  assert.equal(a.dead[0].px, 4);
  assert.deepEqual(
    widthSeries(frames, "1").map((s) => s.w),
    [80, 87, 87],
  );
  const scrolled = [
    { t: 0, scrollTop: 0, boxes: { 1: [0, 100, 10, 10] }, dead: {} },
    { t: 50, scrollTop: 30, boxes: { 1: [0, 70, 10, 10] }, dead: {} },
  ];
  assert.equal(
    analyze(scrolled, { 1: "x" }).moved,
    0,
    "scroll is not movement",
  );
});
