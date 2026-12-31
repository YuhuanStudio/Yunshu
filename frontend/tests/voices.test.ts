import assert from "node:assert/strict";
import { test } from "node:test";
import {
  chosen,
  grouped,
  byPage,
  ownVoices,
  parseVoices,
  qualityStep,
  sampleLanguage,
} from "../src/voice/voices.ts";

const listed = parseVoices({
  data: [
    { id: "en", kind: "reference", languages: ["en"], aliases: ["alloy"] },
    { id: "zh", kind: "reference", languages: ["zh"], speaks: ["zh", "en"] },
    { id: "jf_alpha", languages: ["ja"], pitch: { band: "high", hz: 230 } },
    { id: "chelsie", speaks: ["en", "zh"], preview: true, aliases: ["nova"] },
    { id: "voice_ab", name: "Mine" },
    { nothing: true },
  ],
});
const byId = (id: string) => listed.find((v) => v.id === id)!;

test("an entry without an id is dropped and a saved voice is custom", () => {
  assert.equal(listed.length, 5);
  assert.equal(byId("voice_ab").custom, true);
  assert.equal(byId("jf_alpha").pitch, "high");
});

test("another name of a voice stands for it", () => {
  assert.equal(chosen(listed, "alloy")?.id, "en");
  assert.equal(chosen(listed, "nova")?.id, "chelsie");
  assert.equal(chosen(listed, "nobody"), undefined);
});

test("where nobody chose, the page's language is first; else the engine's order", () => {
  assert.equal(byPage(listed, "ja-JP")[0]!.id, "jf_alpha");
  assert.equal(byPage(listed, "zh-TW")[0]!.id, "zh");
  assert.equal(byPage(listed, "ko")[0]!.id, "en");
});

test("saved voices first, then the page's language, unnamed languages last", () => {
  assert.deepEqual(
    grouped(listed, "zh-TW").map((g) => g.key),
    ["custom", "zh", "ja", "en", "multi"],
  );
});

test("a sample is in the voice's own language, else the page's", () => {
  assert.equal(sampleLanguage(byId("jf_alpha"), "zh-TW"), "ja");
  assert.equal(sampleLanguage(byId("zh"), "zh-TW"), "zh-TW");
  assert.equal(sampleLanguage(byId("chelsie"), "zh-CN"), "zh-CN");
  assert.equal(sampleLanguage(byId("chelsie"), "fr"), "en");
});

test("a speaking model's voices are its card's, described by the engine's list", () => {
  const own = ownVoices(listed, ["en", "new"]);
  assert.deepEqual(
    own.map((v) => [v.id, v.kind]),
    [
      ["en", "reference"],
      ["new", "builtin"],
    ],
  );
  assert.equal(ownVoices(listed, []).length, 4);
});

test("a letter grade is one of four steps, and the better voice of a language is first", () => {
  assert.deepEqual(
    ["A", "A-", "B-", "C+", "D-", "F+", undefined].map(qualityStep),
    [1, 1, 2, 3, 4, 4, 0],
  );
  const rows = parseVoices({
    data: ["C", "A-", undefined, "A", "C+"].map((grade, i) => ({
      id: `v${i}`,
      languages: ["en"],
      grade,
    })),
  });
  assert.deepEqual(
    grouped(rows, "en")[0]!.voices.map((v) => v.id),
    ["v3", "v1", "v4", "v0", "v2"],
  );
});
