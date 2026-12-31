import assert from "node:assert/strict";
import test from "node:test";
import {
  compareOutputs,
  firstDivergence,
  runStats,
  type RunTiming,
} from "../src/playground-metrics.ts";

test("runStats uses usage tokens and excludes TTFT from decode rate", () => {
  const s = runStats(
    {
      start: 0,
      firstAt: 500,
      endAt: 1500,
      chunks: 5,
      usage: { completionTokens: 41, cachedTokens: 512, promptTokens: 1024 },
    },
    9999,
  );
  assert.equal(s.tokens, 41);
  assert.equal(s.estimated, false);
  assert.equal(s.ttftMs, 500);
  assert.equal(s.tokensPerSecond, 40);
  assert.equal(s.latencyMs, 1500);
  assert.equal(s.cachedTokens, 512);
});

test("runStats estimates from chunks while streaming", () => {
  const s = runStats({ start: 100, firstAt: 200, chunks: 3 }, 400);
  assert.equal(s.estimated, true);
  assert.equal(s.tokens, 3);
  assert.equal(s.latencyMs, 300);
  assert.equal(s.tokensPerSecond, 10);
  assert.equal(runStats({ start: 0, chunks: 0 }, 50).ttftMs, undefined);
});

test("firstDivergence and compareOutputs are exact", () => {
  assert.equal(firstDivergence("abc", "abc"), null);
  assert.equal(firstDivergence("abcd", "abxd"), 2);
  assert.equal(firstDivergence("abc", "abcd"), 3);
  assert.deepEqual(
    compareOutputs(
      { text: "x", temperature: 0 },
      { text: "x", temperature: 0 },
    ),
    { kind: "identical", greedy: true },
  );
  assert.deepEqual(
    compareOutputs(
      { text: "x", temperature: 0 },
      { text: "x", temperature: 0.7 },
    ),
    { kind: "identical", greedy: false },
  );
  assert.deepEqual(
    compareOutputs(
      { text: "x ", temperature: 0 },
      { text: "x", temperature: 0 },
    ),
    { kind: "diverged", offset: 1 },
  );
});

test("the time a reply waits for a tool is neither thinking nor writing", async () => {
  const { noteTool, thinkTime } = await import("../src/playground-metrics.ts");
  const run: RunTiming = {
    start: 0,
    firstAt: 1000,
    thinkStart: 1000,
    chunks: 11,
  };
  noteTool(run, 3000, true);
  noteTool(run, 5000, true); // the call's own later events do not start it again
  noteTool(run, 93_000, false);
  run.thinkEnd = 95_000;
  run.endAt = 96_000;
  assert.equal(thinkTime(run), 4000);
  assert.equal(runStats(run, 96_000).tokensPerSecond, 2);
});

test("a finished reply shows the engine's own speed, as the engine's pages do", () => {
  const run: RunTiming = { start: 0, firstAt: 100, endAt: 10_100, chunks: 500 };
  assert.equal(Math.round(runStats(run, 10_100).tokensPerSecond!), 50);
  run.usage = {
    completionTokens: 501,
    decodeTokens: 500,
    decodeMs: 4000,
    ttftMs: 90,
  };
  assert.equal(runStats(run, 10_100).tokensPerSecond, 125);
  assert.equal(runStats(run, 10_100).ttftMs, 90);
});

test("a tool before the first token does not inflate decode speed", async () => {
  const { noteTool } = await import("../src/playground-metrics.ts");
  const run = { start: 0, chunks: 3 } as RunTiming;
  noteTool(run, 0, true);
  noteTool(run, 1000, false);
  run.firstAt = 1000;
  run.endAt = 3000;
  assert.equal(runStats(run, 3000).tokensPerSecond, 1);
});

test("tools after thinking ends do not reduce the thinking duration", async () => {
  const { noteTool, thinkTime } = await import("../src/playground-metrics.ts");
  const run = {
    start: 0,
    firstAt: 0,
    thinkStart: 0,
    thinkEnd: 1000,
    chunks: 4,
  } as RunTiming;
  noteTool(run, 1500, true);
  noteTool(run, 2500, false);
  assert.equal(thinkTime(run), 1000);
});

test("an ongoing tool wait does not lower the live decode rate", async () => {
  const { noteTool } = await import("../src/playground-metrics.ts");
  const run = { start: 0, firstAt: 0, chunks: 3 } as RunTiming;
  noteTool(run, 1000, true);
  assert.equal(runStats(run, 6000).tokensPerSecond, 2);
});
