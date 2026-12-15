import assert from "node:assert/strict";
import test from "node:test";
import { twinIds, variantOf } from "../src/chat/model-variant.ts";

// 12-15: "d1-3B" and "d1-3B-MLX-8bit" both read "d1 3B" in the Playground's model menu.
test("variantOf names the quantization, else the id", () => {
  assert.equal(variantOf("d1-3B-MLX-8bit"), "8-bit");
  assert.equal(variantOf("Qwen4-35B-A3B-oQ4e-mtp"), "oQ4e");
  assert.equal(variantOf("d1-3B"), "d1-3B");
});

test("twinIds finds the rows that share a label", () => {
  const twins = twinIds([
    { id: "d1-3B", label: "d1 3B" },
    { id: "d1-3B-MLX-8bit", label: "d1 3B" },
    { id: "q", label: "Qwen4" },
  ]);
  assert.deepEqual([...twins].sort(), ["d1-3B", "d1-3B-MLX-8bit"]);
});
