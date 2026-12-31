import assert from "node:assert/strict";
import test from "node:test";
import {
  clearModelDirectory,
  identityFromStatus,
  identityOf,
  modalitiesOf,
  nameOf,
  updateModelDirectory,
} from "../src/model-directory.ts";
import type { EngineModelStatus } from "../src/api.ts";

const row = (extra: Partial<EngineModelStatus>): EngineModelStatus => ({
  id: "gemma-4-e2b-it-4bit",
  kind: "vlm",
  loaded: true,
  loading: false,
  pinned: false,
  ...extra,
});

test("the engine's display name is the name; an id the engine did not name stays the id", () => {
  clearModelDirectory();
  updateModelDirectory([
    identityFromStatus(
      row({ display_name: "Gemma 4 E2B IT", developer: "Google" }),
    ),
    identityFromStatus(row({ id: "old-engine-model" })),
  ]);
  assert.equal(nameOf("gemma-4-e2b-it-4bit"), "Gemma 4 E2B IT");
  assert.equal(identityOf("gemma-4-e2b-it-4bit").developer, "Google");
  assert.equal(nameOf("old-engine-model"), "old-engine-model");
  assert.equal(identityOf("old-engine-model").named, false);
  assert.equal(nameOf("never-seen"), "never-seen");
});

test("an org-prefixed alias resolves by its last segment", () => {
  clearModelDirectory();
  updateModelDirectory([
    identityFromStatus(
      row({ id: "Kokoro-82M-bf16", display_name: "Kokoro 82M" }),
    ),
  ]);
  assert.equal(nameOf("hexgrad/Kokoro-82M-bf16"), "Kokoro 82M");
});

test("a row without identity does not erase a name already known", () => {
  clearModelDirectory();
  updateModelDirectory([
    identityFromStatus(row({ display_name: "Gemma 4 E2B IT" })),
  ]);
  updateModelDirectory([identityFromStatus(row({}))]);
  assert.equal(nameOf("gemma-4-e2b-it-4bit"), "Gemma 4 E2B IT");
});

test("modalities: the engine's lists win, else the kind's shape; Gemma 4 takes audio in and answers in text", () => {
  const gemma = identityFromStatus(
    row({
      input_modalities: ["text", "image", "audio", "video"],
      output_modalities: ["text"],
    }),
  );
  assert.deepEqual(modalitiesOf(gemma), {
    inputs: ["text", "image", "audio", "video"],
    outputs: ["text"],
  });
  assert.deepEqual(modalitiesOf(identityFromStatus(row({ kind: "tts" }))), {
    inputs: ["text"],
    outputs: ["audio"],
  });
});
