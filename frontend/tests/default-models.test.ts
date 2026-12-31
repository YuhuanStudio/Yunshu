import { test } from "node:test";
import assert from "node:assert/strict";
import {
  candidates,
  defaultVoice,
  modelFor,
  resolveModel,
  savedDefault,
  saveDefault,
} from "../src/default-models.ts";

const kept = new Map<string, string>();
globalThis.localStorage = {
  getItem: (k: string) => kept.get(k) ?? null,
  setItem: (k: string, v: string) => void kept.set(k, v),
} as Storage;

const row = (id: string, kind: string, loaded = false) => ({
  id,
  kind,
  loaded,
});
const chat = "/v1/chat/completions";
const cards = new Map<string, any>([
  ["a", { endpoints: [chat], tools: false }],
  ["b", { endpoints: [chat], tools: true }],
  // the kind says nothing here: the endpoints do
  ["c", { endpoints: ["/v1/audio/speech"] }],
  ["draws", { endpoints: ["/v1/images/generations"] }],
  ["sees", { endpoints: [chat], input: ["text", "image", "video"] }],
  ["reads", { endpoints: ["/v1/ocr"] }],
]);
const models = [
  row("a", "llm"),
  row("b", "llm", true),
  row("c", "llm", true),
  row("draws", "image_gen"),
  row("sees", "vlm", true),
  row("reads", "ocr", true),
  row("d", "drafter", true),
];

test("abilities are what the engine states; what is loaded changes nothing", () => {
  const ids = (t: Parameters<typeof candidates>[0]) =>
    candidates(t, models, cards).map((m) => m.id);
  assert.deepEqual(ids("chat"), ["a", "b", "sees"]);
  assert.deepEqual(ids("speak"), ["c"]);
  assert.deepEqual(ids("agent"), ["b", "sees"]);
  assert.deepEqual(ids("ocr"), ["reads", "sees"]);
});

test("what was picked here, else the default", () => {
  const get = (o: object) => resolveModel("chat", models, cards, o).model!.id;
  assert.equal(get({ here: "b", saved: "sees" }), "b");
  assert.equal(get({ saved: "sees" }), "sees");
  assert.equal(get({}), "a");
});

test("the starting default is written down once and then stays", () => {
  // "b" stands loaded: it is not passed over for one that would have to be loaded
  assert.equal(modelFor("x", "chat", models, cards).model!.id, "b");
  assert.equal(savedDefault("x", "chat"), "b");
  const more = [row("new", "llm", true), ...models];
  const all = new Map([...cards, ["new", { endpoints: [chat] }]]);
  assert.equal(modelFor("x", "chat", more, all).model!.id, "b");
});

test("with nothing loaded the first that can is the starting default", () => {
  const cold = models.map((m) => ({ ...m, loaded: false }));
  assert.equal(modelFor("cold", "chat", cold, cards).model!.id, "a");
});

test("nothing is written before the cards are read", () => {
  modelFor("y", "chat", models, new Map());
  assert.equal(savedDefault("y", "chat"), "");
});

test("the title starts with the chat's model, the icon with the picture model", () => {
  saveDefault("z", "chat", "sees");
  assert.equal(modelFor("z", "title", models, cards).model!.id, "sees");
  assert.equal(modelFor("z", "icon", models, cards).model!.id, "draws");
  saveDefault("z", "chat", "b");
  assert.equal(modelFor("z", "title", models, cards).model!.id, "sees");
});

test("a default that is gone is named and nothing takes its place", () => {
  assert.deepEqual(resolveModel("chat", models, cards, { saved: "gone" }), {
    gone: "gone",
  });
  // one that cannot do the task counts as gone for it
  assert.equal(resolveModel("speak", models, cards, { saved: "a" }).gone, "a");
  // nothing listed yet is not a loss
  assert.equal(resolveModel("chat", [], cards, { saved: "a" }).gone, undefined);
});

test("nothing can do it", () => {
  assert.deepEqual(resolveModel("video", models, cards), { model: undefined });
});

test("the voice is one definite voice", () => {
  const voices = [{ id: "v1" }, { id: "v2" }];
  assert.equal(defaultVoice("x", voices).voice, "v1");
  assert.equal(savedDefault("x", "voice"), "v1");
  assert.deepEqual(defaultVoice("x", [{ id: "v2" }]), { gone: "v1" });
});
