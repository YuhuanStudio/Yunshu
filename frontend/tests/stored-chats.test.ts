import { test } from "node:test";
import assert from "node:assert/strict";
import { storedEntry } from "../src/stored-chats.ts";

test("stored chat restores the input and answer and preserves the system prompt", () => {
  const entry = storedEntry(
    {
      id: "c1",
      model: "model",
      choices: [{ message: { role: "assistant", content: "answer" } }],
    },
    [
      { role: "system", content: "rules" },
      { role: "user", content: "hello" },
    ],
  );
  assert.deepEqual(entry.messages, [
    { role: "user", content: "hello" },
    { role: "assistant", content: "answer" },
  ]);
  assert.equal(entry.settings?.system, "rules");
});
test("stored chat refuses unsupported content instead of dropping it", () => {
  assert.throws(() =>
    storedEntry(
      {
        id: "c1",
        choices: [{ message: { role: "assistant", content: "answer" } }],
      },
      [
        {
          role: "user",
          content: "hello",
          content_parts: [{ type: "image_url" }],
        },
      ],
    ),
  );
});
