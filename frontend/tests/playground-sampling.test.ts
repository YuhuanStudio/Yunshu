import assert from "node:assert/strict";
import { test } from "node:test";
import { parseSampling, wireSampling } from "../src/playground-sampling.ts";
import { buildPayload } from "../src/stream.ts";

test("unset sampling parameters are not sent; set ones are kept in range", () => {
  assert.deepEqual(wireSampling({}), {});
  assert.deepEqual(
    wireSampling(parseSampling({ topP: 3, topK: 2.6, seed: 7, minP: "x" })),
    { top_p: 1, top_k: 3, seed: 7 },
  );
});

test("every dialect sends the set parameters", () => {
  const body = {
    model: "m",
    messages: [{ role: "user" as const, content: "hi" }],
    temperature: 0.7,
    top_p: 0.9,
    seed: 0,
  };
  for (const dialect of ["chat", "responses", "messages"] as const) {
    const sent = buildPayload(dialect, body);
    assert.equal(sent.top_p, 0.9, dialect);
    assert.equal(sent.seed, 0, dialect);
    assert.ok(!("top_k" in sent), dialect);
  }
});
