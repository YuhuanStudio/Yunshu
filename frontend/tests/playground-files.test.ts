import assert from "node:assert/strict";
import { test } from "node:test";
import { buildPayload, documentBlock } from "../src/stream.ts";
import { documentMime, withMime } from "../src/playground-files.ts";

test("documentMime accepts a PDF and text files, by type or extension, nothing else", () => {
  assert.equal(
    documentMime({ name: "a.pdf", type: "application/pdf" }),
    "application/pdf",
  );
  assert.equal(documentMime({ name: "a.pdf", type: "" }), "application/pdf");
  assert.equal(documentMime({ name: "n.md", type: "" }), "text/markdown");
  assert.equal(
    documentMime({ name: "n.log", type: "text/plain" }),
    "text/plain",
  );
  assert.equal(
    documentMime({ name: "a.zip", type: "application/zip" }),
    undefined,
  );
});

test("withMime rewrites the type of a data URL", () => {
  assert.equal(
    withMime("data:application/octet-stream;base64,QUJD", "application/pdf"),
    "data:application/pdf;base64,QUJD",
  );
});

const file = {
  filename: "a.pdf",
  file_data: "data:application/pdf;base64,QUJD",
};
const body = {
  model: "m",
  messages: [
    {
      role: "user",
      content: [
        { type: "text" as const, text: "q" },
        { type: "file" as const, file },
      ],
    },
  ],
  temperature: 0.7,
  max_tokens: 8,
};

test("a document part goes out in each dialect's own shape", () => {
  const chat = buildPayload("chat", body) as {
    messages: { content: unknown[] }[];
  };
  assert.deepEqual(chat.messages[0].content[1], { type: "file", file });
  const resp = buildPayload("responses", body) as {
    input: { content: unknown[] }[];
  };
  assert.deepEqual(resp.input[0].content[1], {
    type: "input_file",
    filename: "a.pdf",
    file_data: file.file_data,
  });
  const msg = buildPayload("messages", body) as {
    messages: { content: unknown[] }[];
  };
  assert.deepEqual(msg.messages[0].content[1], {
    type: "document",
    title: "a.pdf",
    source: { type: "base64", media_type: "application/pdf", data: "QUJD" },
  });
});

test("a text document becomes a text source on Messages", () => {
  const block = documentBlock({
    filename: "n.txt",
    file_data: "data:text/plain;base64,aGVsbG8=",
  });
  assert.deepEqual(block.source, {
    type: "text",
    media_type: "text/plain",
    data: "hello",
  });
});
