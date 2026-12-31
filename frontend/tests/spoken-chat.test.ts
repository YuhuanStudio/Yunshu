import assert from "node:assert/strict";
import { test } from "node:test";
import { mediaParts } from "../src/chat/attached.ts";
import { speaks, voiceFor, wavOf } from "../src/chat/spoken.ts";
import { buildPayload } from "../src/stream.ts";

test("a spoken request asks for sound and carries no server tools", () => {
  const body = buildPayload("chat", {
    model: "m",
    messages: [{ role: "user", content: "hi" }],
    temperature: 0,
    speak: { voice: "a" },
    webSearch: true,
  });
  assert.deepEqual(body.modalities, ["text", "audio"]);
  assert.deepEqual(body.audio, { voice: "a", format: "pcm16" });
  assert.equal(body.web_search_options, undefined);
});

test("who speaks, and in which voice", () => {
  const row = { id: "m", kind: "vlm", loaded: true };
  const card = { output: ["text", "audio"], voices: ["a", "b"] };
  assert.equal(speaks(row, card), true);
  assert.equal(speaks(row, { output: ["text", "audio"] }), false);
  assert.equal(speaks(row, { output: ["text"], voices: ["a"] }), false);
  assert.equal(voiceFor("b", card.voices), "b");
  assert.equal(voiceFor("gone", card.voices), "a");
});

test("the pieces of a reply make one WAV file", () => {
  const wav = wavOf([new Uint8Array([1, 2]), new Uint8Array([3, 4])]);
  const view = new DataView(wav.buffer);
  assert.equal(String.fromCharCode(...wav.subarray(0, 4)), "RIFF");
  assert.equal(view.getUint32(24, true), 24000);
  assert.equal(view.getUint32(40, true), 4);
  assert.deepEqual([...wav.subarray(44)], [1, 2, 3, 4]);
});

test("a model that takes video gets the video; one that cannot hear it gets the words too", () => {
  const clip = {
    kind: "video" as const,
    name: "c.mp4",
    url: "data:video/mp4;base64,AAAA",
    transcript: "walnut",
  };
  assert.deepEqual(mediaParts(clip, true, true, true, true), [
    { type: "video_url", video_url: { url: clip.url } },
  ]);
  const silent = mediaParts(clip, false, true, true, false);
  assert.equal(silent.length, 2);
  assert.match((silent[1] as { text: string }).text, /walnut/);
});
