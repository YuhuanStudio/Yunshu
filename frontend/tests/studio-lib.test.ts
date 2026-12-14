import assert from "node:assert/strict";
import test from "node:test";
import {
  clock,
  cosine,
  etaSeconds,
  floatToWav,
  imageStreamStep,
  parseRerank,
  parseSize,
  parseSse,
  parseTranscript,
  parseVideoJob,
  peaks,
  pcm16ToFloat,
  pngHasAlpha,
  segmentAt,
  timestamp,
  toSrt,
  toVtt,
} from "../src/studio/studio-lib.ts";

test("parseSize", () => {
  assert.deepEqual(parseSize("1024x768"), { w: 1024, h: 768 });
  assert.equal(parseSize("big"), null);
});

test("parseSse keeps an unfinished event for the next chunk", () => {
  const a = parseSse('data: {"step":1}\n\ndata: [DONE]\n\ndata: {"st');
  assert.equal(a.events.length, 2);
  assert.deepEqual(a.events[1], { done: true });
  assert.equal(a.rest, 'data: {"st');
});

test("imageStreamStep", () => {
  assert.deepEqual(imageStreamStep({ type: "cancelled" }), { kind: "cancelled" });
  assert.equal(imageStreamStep({ step: 2, total_steps: 4, image: "x" }).kind, "progress");
  assert.equal(imageStreamStep({ is_final: true, image: "x" }).kind, "final");
  assert.deepEqual(imageStreamStep({ error: { message: "oom" } }), { kind: "error", message: "oom" });
});

test("pcm16 and wav", () => {
  const b64 = btoa(String.fromCharCode(0, 0x40, 0, 0xc0));
  const f = pcm16ToFloat(b64);
  assert.equal(f.length, 2);
  assert.ok(Math.abs(f[0] - 0.5) < 1e-3 && Math.abs(f[1] + 0.5) < 1e-3);
  assert.equal(floatToWav([f], 24000).size, 44 + 4);
  const pk = peaks(new Float32Array([0.1, -0.9, 0.2, 0.3]), 2);
  assert.ok(Math.abs(pk[0] - 0.9) < 1e-6 && Math.abs(pk[1] - 0.3) < 1e-6);
});

test("subtitles", () => {
  assert.equal(timestamp(62.5), "00:01:02,500");
  const segs = [{ start: 0, end: 1.5, text: "hi" }];
  assert.equal(toSrt(segs), "1\n00:00:00,000 --> 00:00:01,500\nhi\n");
  assert.ok(toVtt(segs).startsWith("WEBVTT\n\n00:00:00.000 --> 00:00:01.500"));
  assert.equal(segmentAt(segs, 1), 0);
  assert.equal(segmentAt(segs, 2), -1);
  const p = parseTranscript({ text: "hi", language: "en", segments: [{ start: 0, end: 1, text: " hi " }] });
  assert.equal(p.segments[0].text, "hi");
  assert.equal(parseTranscript({ words: [{ word: " a ", start: 1, end: 2 }] }).words[0].text, "a");
});

test("video job and eta", () => {
  const j = parseVideoJob({ id: "v", status: "in_progress", progress: 40, created_at: 5, error: null });
  assert.equal(j.progress, 40);
  assert.equal(etaSeconds(40, 40), 60);
  assert.equal(etaSeconds(0, 0), null);
  assert.equal(clock(65), "1:05");
});

test("rerank and cosine", () => {
  const r = parseRerank({ results: [{ index: 1, relevance_score: 0.9 }, { index: 0, relevance_score: 0.1 }] }, ["a", "b"]);
  assert.equal(r[0].text, "b");
  assert.equal(cosine([1, 0], [1, 0]), 1);
  assert.equal(cosine([], [1]), 0);
});

test("pngHasAlpha reads colour type", () => {
  const hdr = new Uint8Array(33);
  hdr[25] = 6;
  assert.equal(pngHasAlpha(btoa(String.fromCharCode(...hdr))), true);
});

import { createHistory, memoryBackend, type HistoryBackend } from "../src/studio/studio-history.ts";

test("history lists one kind newest first and survives a broken backend", async () => {
  const h = createHistory(memoryBackend());
  await h.put({ id: "a", kind: "image", createdAt: 1, title: "a", model: "m", meta: {} });
  await h.put({ id: "b", kind: "image", createdAt: 2, title: "b", model: "m", meta: {} });
  await h.put({ id: "c", kind: "video", createdAt: 3, title: "c", model: "m", meta: {} });
  assert.deepEqual((await h.list("image")).map((e) => e.id), ["b", "a"]);
  await h.clear("image");
  assert.equal((await h.list("image")).length, 0);
  const broken: HistoryBackend = {
    put: async () => { throw new Error("blocked"); },
    all: async () => { throw new Error("blocked"); },
    remove: async () => { throw new Error("blocked"); },
    clear: async () => { throw new Error("blocked"); },
  };
  const g = createHistory(broken);
  await g.put({ id: "x", kind: "read", createdAt: 1, title: "x", model: "m", meta: {} });
  assert.equal(g.persistent, false);
  assert.equal((await g.list("read")).length, 1);
});

import { nextStart, parseVoices, voiceLabel } from "../src/studio/studio-lib.ts";

test("streamed chunks queue back to back and recover from a gap", () => {
  assert.equal(nextStart(1, 3), 3);
  assert.ok(Math.abs(nextStart(5, 3) - 5.05) < 1e-9);
});

test("voices: engine ids and named custom voices", () => {
  const v = parseVoices({ data: [{ id: "alloy" }, { id: "voice_ab", name: "Me" }, { nope: 1 }] });
  assert.equal(v.length, 2);
  assert.equal(v[1].custom, true);
  assert.equal(voiceLabel(v[1]), "Me");
  assert.equal(voiceLabel(v[0]), "alloy");
});

import { floatToPcm16B64, voiceEvent } from "../src/studio/studio-lib.ts";

test("pcm16 round trip through base64", () => {
  const f = pcm16ToFloat(floatToPcm16B64(new Float32Array([0.5, -0.5, 1])));
  assert.ok(Math.abs(f[0] - 0.5) < 1e-3 && Math.abs(f[1] + 0.5) < 1e-3 && f[2] > 0.99);
});

test("voice events in both dialects", () => {
  assert.equal(voiceEvent({ type: "response.output_audio.delta", delta: "x" }).kind, "audio");
  assert.equal(voiceEvent({ type: "response.audio_transcript.delta", delta: "x" }).kind, "assistantDelta");
  assert.deepEqual(voiceEvent({ type: "conversation.item.input_audio_transcription.completed", transcript: "hi" }), { kind: "user", text: "hi" });
  assert.deepEqual(voiceEvent({ type: "error", error: { message: "no" } }), { kind: "error", message: "no" });
  assert.equal(voiceEvent({ type: "x" }).kind, "ignore");
});
