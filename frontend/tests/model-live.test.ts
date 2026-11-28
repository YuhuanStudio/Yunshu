import assert from "node:assert/strict";
import test from "node:test";
import {
  cacheHitShare,
  lastRate,
  modelRows,
  rowSpeed,
  shortReply,
} from "../src/model-live.ts";
import { bytesText, rateText, splitBytes } from "../src/byte-format.ts";
import type { Row } from "../src/RequestTrace.tsx";

const row = (id: string, over: Partial<Row>): Row => ({
  id,
  phase: "complete",
  model: "m",
  ...over,
});

test("the Live tab lists this model's finished requests, newest first", () => {
  const rows = [
    row("a", { t: 10 }),
    row("b", { t: 30 }),
    row("c", { t: 20, model: "other" }),
    row("d", { t: 40, phase: "decode" }),
    row("e", { t: 20 }),
  ];
  assert.deepEqual(
    modelRows(rows, "m").map((r) => r.id),
    ["b", "e", "a"],
  );
});

test("a request's speed is in its own unit; a cancelled one has none", () => {
  assert.deepEqual(rowSpeed(row("t", { decode_tps: 27.8 })), {
    value: 27.8,
    unit: "tps",
    digits: 1,
  });
  assert.equal(rowSpeed(row("x", { decode_tps: null })), null);
  const emb = rowSpeed(
    row("e", { modality: "embedding", units: { items: 32, duration_s: 2 } }),
  );
  assert.equal(emb?.value, 16);
  assert.equal(emb?.unit, "itemsPerS");
});

test("every size is a number, a space and the unit", () => {
  assert.equal(bytesText(0), "0 B");
  assert.equal(bytesText(3.3 * 1024 ** 3), "3.3 GB");
  assert.equal(bytesText(396 * 1024), "396 KB");
  assert.equal(rateText(45 * 1024 ** 2), "45.0 MB/s");
  assert.equal(splitBytes(3.3 * 1024 ** 3).unit, "GB");
});

test("a decode speed over a handful of tokens is a short reply, a long reply is not", () => {
  const short = lastRate(
    [row("s", { t: 10, decode_tps: 0.4, completion_tokens: 7 })],
    "m",
    "decode_tps",
  );
  assert.equal(short?.value, 0.4);
  assert.equal(short?.tokens, 7);
  assert.equal(short && shortReply(short), true);
  const long = lastRate(
    [row("l", { t: 10, decode_tps: 52, completion_tokens: 400 })],
    "m",
    "decode_tps",
  );
  assert.equal(long && shortReply(long), false);
  // a prefill rate is never a short reply, and an unknown token count is not assumed short
  const pre = lastRate(
    [row("p", { t: 10, prefill_tps: 900, completion_tokens: 1 })],
    "m",
    "prefill_tps",
  );
  assert.equal(pre && shortReply(pre), false);
  const unknown = lastRate(
    [row("u", { t: 10, decode_tps: 30 })],
    "m",
    "decode_tps",
  );
  assert.equal(unknown && shortReply(unknown), false);
});

test("the cache-hit card is the cached share of the prompt tokens over this model's recent text requests", () => {
  const rows = [
    row("a", { prompt_tokens: 1000, cached_tokens: 750 }),
    row("b", { prompt_tokens: 1000, cached_tokens: 0 }),
    // a request of another modality carries no prompt: not counted
    row("c", { modality: "asr" }),
    // cached can never exceed the prompt
    row("d", { prompt_tokens: 10, cached_tokens: 99 }),
  ];
  const hit = cacheHitShare(rows);
  assert.equal(hit?.n, 3);
  assert.equal(
    Math.round((hit?.share ?? 0) * 1000),
    Math.round((760 / 2010) * 1000),
  );
  assert.equal(cacheHitShare([row("e", { modality: "asr" })]), null);
});
