import { strict as assert } from "node:assert";
import { test } from "node:test";
import { refusalWords } from "../src/refusal.ts";

test("a refused value is said with the setting's name and its limit", () => {
  // as the engine answers (400)
  const said = refusalWords({
    code: "validation_error",
    param: "top_p",
    message: "body.top_p: Input should be less than or equal to 1 (hint: ...)",
  });
  assert.ok(said?.includes("Top P") && said.includes("1"), String(said));
});

test("an unknown kind of content and running out of memory have words", () => {
  const part = refusalWords({
    message:
      "body.messages.0: Value error, messages: invalid content part type 'hologram'. Supported values are: 'text'",
  });
  assert.ok(part?.includes("hologram"), String(part));
  assert.ok(refusalWords({ code: "memory_oom", message: "x" }));
});

test("what is not known keeps the general sentence", () => {
  assert.equal(refusalWords({ message: "anything else" }), null);
  assert.equal(refusalWords("text"), null);
  assert.equal(refusalWords(undefined), null);
});
