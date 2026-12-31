import assert from "node:assert/strict";
import { test } from "node:test";
import { modelKind } from "../src/status-island.ts";

test("model kind", () => {
  assert.equal(modelKind({ kind: "vlm" } as never), "VLM");
  assert.equal(modelKind({ kind: "llm" } as never), "LLM");
  assert.equal(modelKind({ kind: "omni" } as never), "VLM");
  assert.equal(modelKind({ kind: "ocr" } as never), "LLM");
  assert.equal(modelKind(undefined), null);
});
