import assert from "node:assert/strict";
import { test } from "node:test";
import { searchSnippet } from "../src/playground-snippet.ts";

test("the snippet shows where a message matched", () => {
  const messages = [
    { content: "nothing here" },
    { content: `${"x".repeat(40)}\nThe KV Cache is reused` },
  ];
  assert.deepEqual(searchSnippet("a title", messages, "kv"), [
    `…${"x".repeat(19)} The `,
    "KV",
    " Cache is reused",
  ]);
  assert.equal(searchSnippet("a title", messages, "absent"), null);
  assert.equal(searchSnippet("a title", messages, ""), null);
  assert.equal(searchSnippet("KV notes", messages, "kv"), null);
});
