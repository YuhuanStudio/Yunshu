import assert from "node:assert/strict";
import { test } from "node:test";
import { MemoryBusy, streamCompletion } from "../src/stream.ts";

const refusal = {
  error: {
    message: "not enough memory yet",
    code: "memory_busy",
    x_yunshu: { reason: "memory_busy", retry_after_s: 12 },
  },
};

async function answer(response: Response) {
  const real = globalThis.fetch;
  globalThis.fetch = async () => response;
  try {
    await streamCompletion(
      { baseUrl: "http://x", token: "" },
      { model: "m", messages: [], temperature: 0 },
      () => {},
      new AbortController().signal,
    );
  } finally {
    globalThis.fetch = real;
  }
}

test("memory_busy carries the engine's wait, in a stream and as a 503", async () => {
  for (const response of [
    new Response(`data: ${JSON.stringify(refusal)}\n\n`),
    new Response(JSON.stringify(refusal), { status: 503 }),
  ])
    await assert.rejects(
      answer(response),
      (e) => e instanceof MemoryBusy && e.retryAfterS === 12,
    );
});

test("Anthropic stream errors carry the retry delay", async () => {
  const event = {
    type: "error",
    error: {
      type: "overloaded_error",
      message: "busy",
      x_yunshu: { reason: "memory_busy", retry_after_s: 7 },
    },
  };
  await assert.rejects(
    answer(new Response(`event: error\ndata: ${JSON.stringify(event)}\n\n`)),
    (e) => e instanceof MemoryBusy && e.retryAfterS === 7,
  );
});
