import assert from "node:assert/strict";
import test from "node:test";
import { imageEvent } from "../src/stream.ts";
import { replayItems } from "../src/chat/generated-image.ts";
import {
  buildPayload,
  streamCompletion,
  type CompletionDelta,
} from "../src/stream.ts";

const connection = { baseUrl: "http://127.0.0.1:8000/", token: "local-token" };
const body = {
  model: "local-model",
  messages: [{ role: "user", content: "Hello" }],
  temperature: 0.7,
  max_tokens: 128,
};

function responseWithChunks(chunks: Uint8Array[], status = 200): Response {
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const chunk of chunks) controller.enqueue(chunk);
      controller.close();
    },
  });
  return new Response(stream, {
    status,
    headers: { "Content-Type": "text/event-stream" },
  });
}

function splitEveryByte(text: string): Uint8Array[] {
  const bytes = new TextEncoder().encode(text);
  return Array.from({ length: bytes.length }, (_, index) =>
    bytes.slice(index, index + 1),
  );
}

function installFetch(t: test.TestContext, implementation: typeof fetch): void {
  const original = globalThis.fetch;
  globalThis.fetch = implementation;
  t.after(() => {
    globalThis.fetch = original;
  });
}

test("parses fragmented UTF-8 SSE, CRLF, comments, content and reasoning deltas", async (t) => {
  let requestUrl = "";
  let requestInit: RequestInit | undefined;
  const events = [
    ": keepalive comment\r\n",
    "event: message\r\n",
    `data: ${JSON.stringify({ choices: [{ delta: { content: "你好🙂", reasoning_content: "先分析" } }] })}\r\n\r\n`,
    `data: ${JSON.stringify({ choices: [{ delta: { reasoning: "再檢查" } }] })}\r\n\r\n`,
    "data: [DONE]\r\n\r\n",
  ].join("");
  installFetch(t, (async (input, init) => {
    requestUrl = String(input);
    requestInit = init;
    return responseWithChunks(splitEveryByte(events));
  }) as typeof fetch);

  const deltas: Array<{ content?: string; reasoning?: string }> = [];
  const controller = new AbortController();
  await streamCompletion(
    connection,
    { ...body, stream: false },
    (delta) => deltas.push(delta),
    controller.signal,
  );

  assert.equal(requestUrl, "http://127.0.0.1:8000/v1/chat/completions");
  assert.equal(requestInit?.method, "POST");
  assert.equal(requestInit?.signal, controller.signal);
  const headers = new Headers(requestInit?.headers);
  assert.equal(headers.get("authorization"), "Bearer local-token");
  assert.equal(headers.get("accept"), "text/event-stream");
  assert.match(headers.get("x-request-id") ?? "", /^[0-9a-f-]{36}$/i);
  assert.equal(JSON.parse(String(requestInit?.body)).stream, true);
  assert.deepEqual(deltas, [
    { content: "你好🙂", reasoning: "先分析" },
    { reasoning: "再檢查" },
  ]);
});

test("sends the caller's request id as X-Request-ID so Stop can cancel it", async (t) => {
  let sent: string | null = null;
  installFetch(t, (async (_input, init) => {
    sent = new Headers(init?.headers).get("x-request-id");
    return responseWithChunks([new TextEncoder().encode("data: [DONE]\n\n")]);
  }) as typeof fetch);
  await streamCompletion(
    connection,
    body,
    () => {},
    new AbortController().signal,
    "chat",
    "req-from-the-playground",
  );
  assert.equal(sent, "req-from-the-playground");
});

test("surfaces structured HTTP errors", async (t) => {
  installFetch(
    t,
    (async () =>
      new Response(
        JSON.stringify({ error: { message: "invalid API token" } }),
        {
          status: 401,
          statusText: "Unauthorized",
          headers: { "Content-Type": "application/json" },
        },
      )) as typeof fetch,
  );

  await assert.rejects(
    streamCompletion(connection, body, () => {}, new AbortController().signal),
    (e: unknown) =>
      e instanceof Error &&
      /驗證失敗/.test(e.message) &&
      /invalid API token/.test((e as { detail?: string }).detail ?? ""),
  );
});

test("surfaces SSE error events and malformed event JSON", async (t) => {
  const cases = [
    {
      payload:
        'event: error\ndata: {"error":{"message":"model is unavailable"}}\n\n',
      message: /model is unavailable/,
    },
    {
      payload: "data: {not-json}\n\n",
      message: /Invalid JSON in OpenAI stream/,
    },
    {
      payload: 'data: {"error":"quota exceeded"}\n\n',
      message: /quota exceeded/,
    },
  ];

  const original = globalThis.fetch;
  try {
    for (const item of cases) {
      globalThis.fetch = (async () =>
        responseWithChunks([
          new TextEncoder().encode(item.payload),
        ])) as typeof fetch;
      await assert.rejects(
        streamCompletion(
          connection,
          body,
          () => {},
          new AbortController().signal,
        ),
        item.message,
      );
    }
  } finally {
    globalThis.fetch = original;
  }
});

test("rejects EOF before [DONE], including a finish_reason-only terminal event", async (t) => {
  const payload = `data: ${JSON.stringify({ choices: [{ delta: {}, finish_reason: "stop" }] })}\r\n\r\n`;
  installFetch(t, (async () =>
    responseWithChunks([new TextEncoder().encode(payload)])) as typeof fetch);
  await assert.rejects(
    streamCompletion(connection, body, () => {}, new AbortController().signal),
    /ended before the \[DONE\] event/,
  );
});

test("passes cancellation through the caller's AbortSignal", async (t) => {
  let startedResolve!: () => void;
  const started = new Promise<void>((resolve) => {
    startedResolve = resolve;
  });
  installFetch(t, (async (_input, init) => {
    const signal = init?.signal;
    startedResolve();
    return await new Promise<Response>((_resolve, reject) => {
      if (!signal) return reject(new Error("request signal was not passed"));
      signal.addEventListener(
        "abort",
        () => reject(new DOMException("Aborted", "AbortError")),
        { once: true },
      );
    });
  }) as typeof fetch);

  const controller = new AbortController();
  const pending = streamCompletion(
    connection,
    body,
    () => {},
    controller.signal,
  );
  await started;
  controller.abort();
  await assert.rejects(
    pending,
    (error) => (error as Error).name === "AbortError",
  );
});

test("cancels a pending stream reader when the caller aborts", async (t) => {
  let readStarted!: () => void;
  const started = new Promise<void>((resolve) => {
    readStarted = resolve;
  });
  let readerCancelled = false;
  const stream = new ReadableStream<Uint8Array>(
    {
      pull() {
        readStarted();
      },
      cancel() {
        readerCancelled = true;
      },
    },
    { highWaterMark: 0 },
  );
  installFetch(
    t,
    (async () =>
      new Response(stream, {
        headers: { "Content-Type": "text/event-stream" },
      })) as typeof fetch,
  );

  const controller = new AbortController();
  const pending = streamCompletion(
    connection,
    body,
    () => {},
    controller.signal,
  );
  await started;
  controller.abort();
  await assert.rejects(
    pending,
    (error) => (error as Error).name === "AbortError",
  );
  assert.equal(readerCancelled, true);
});

test("preserves VLM image parts and thinking/output options, and exposes length termination", async (t) => {
  let sent: Record<string, unknown> | undefined;
  installFetch(t, (async (_input, init) => {
    sent = JSON.parse(String(init?.body));
    return responseWithChunks([
      new TextEncoder().encode(
        'data: {"choices":[{"delta":{},"finish_reason":"length"}]}\n\ndata: [DONE]\n\n',
      ),
    ]);
  }) as typeof fetch);
  const deltas: unknown[] = [];
  const image = "data:image/png;base64,dGVzdA==";
  await streamCompletion(
    connection,
    {
      ...body,
      messages: [
        {
          role: "user",
          content: [
            { type: "text", text: "Describe this." },
            { type: "image_url", image_url: { url: image } },
          ],
        },
      ],
      enable_thinking: false,
      response_format: { type: "json_object" },
    },
    (delta) => deltas.push(delta),
    new AbortController().signal,
  );
  assert.equal(sent?.enable_thinking, false);
  assert.deepEqual(sent?.response_format, { type: "json_object" });
  assert.equal(
    (sent?.messages as { content: { image_url?: { url: string } }[] }[])[0]
      .content[1].image_url?.url,
    image,
  );
  assert.deepEqual(deltas, [{ finishReason: "length" }]);
});

function sse(events: Array<[string | null, unknown]>) {
  const text = events
    .map(
      ([name, data]) =>
        `${name ? `event: ${name}\n` : ""}data: ${JSON.stringify(data)}\n\n`,
    )
    .join("");
  return new Response(text, {
    status: 200,
    headers: { "Content-Type": "text/event-stream" },
  });
}

test("responses dialect posts /v1/responses and reads deltas, usage and x_yunshu", async (t) => {
  let seen: { url: string; body: Record<string, unknown> } | undefined;
  t.mock.method(globalThis, "fetch", async (url: string, init: RequestInit) => {
    seen = { url, body: JSON.parse(String(init.body)) };
    return sse([
      [
        "response.reasoning_summary_text.delta",
        { type: "response.reasoning_summary_text.delta", delta: "hm" },
      ],
      [
        "response.output_text.delta",
        { type: "response.output_text.delta", delta: "Hel" },
      ],
      [
        "response.output_text.delta",
        { type: "response.output_text.delta", delta: "lo" },
      ],
      [
        "response.completed",
        {
          type: "response.completed",
          response: {
            usage: {
              input_tokens: 10,
              output_tokens: 4,
              input_tokens_details: { cached_tokens: 6 },
              x_yunshu: { ttft_ms: 33 },
            },
          },
        },
      ],
    ]);
  });
  const deltas: CompletionDelta[] = [];
  await streamCompletion(
    { baseUrl: "http://h:1", token: "" },
    {
      model: "m",
      messages: [
        { role: "system", content: "S" },
        { role: "user", content: "U" },
      ],
      temperature: 0.2,
      max_tokens: 9,
      response_format: { type: "json_object" },
    },
    (d) => deltas.push(d),
    new AbortController().signal,
    "responses",
  );
  assert.equal(seen?.url, "http://h:1/v1/responses");
  assert.equal(seen?.body.instructions, "S");
  assert.equal(seen?.body.max_output_tokens, 9);
  assert.deepEqual(seen?.body.text, { format: { type: "json_object" } });
  assert.equal(
    deltas
      .filter((d) => d.content)
      .map((d) => d.content)
      .join(""),
    "Hello",
  );
  assert.equal(deltas.find((d) => d.reasoning)?.reasoning, "hm");
  const usage = deltas.find((d) => d.usage)?.usage;
  assert.equal(usage?.promptTokens, 10);
  assert.equal(usage?.completionTokens, 4);
  assert.equal(usage?.cachedTokens, 6);
  assert.equal(usage?.ttftMs, 33);
});

test("messages dialect posts /v1/messages and reads text, thinking and usage", async (t) => {
  let seen: { url: string; body: Record<string, any> } | undefined;
  t.mock.method(globalThis, "fetch", async (url: string, init: RequestInit) => {
    seen = { url, body: JSON.parse(String(init.body)) };
    return sse([
      [
        "message_start",
        {
          type: "message_start",
          message: {
            usage: {
              input_tokens: 4,
              cache_read_input_tokens: 6,
              output_tokens: 1,
            },
          },
        },
      ],
      [
        "content_block_delta",
        {
          type: "content_block_delta",
          index: 0,
          delta: { type: "thinking_delta", thinking: "t" },
        },
      ],
      [
        "content_block_delta",
        {
          type: "content_block_delta",
          index: 1,
          delta: { type: "text_delta", text: "ok" },
        },
      ],
      [
        "message_delta",
        {
          type: "message_delta",
          delta: { stop_reason: "max_tokens" },
          usage: { output_tokens: 7 },
        },
      ],
      ["message_stop", { type: "message_stop" }],
    ]);
  });
  const deltas: CompletionDelta[] = [];
  await streamCompletion(
    { baseUrl: "http://h:1/v1", token: "tok" },
    {
      model: "m",
      messages: [
        { role: "system", content: "S" },
        { role: "user", content: "U" },
      ],
      temperature: 0.2,
      max_tokens: 40,
      enable_thinking: true,
    },
    (d) => deltas.push(d),
    new AbortController().signal,
    "messages",
  );
  assert.equal(seen?.url, "http://h:1/v1/messages");
  assert.equal(seen?.body.system, "S");
  assert.equal(seen?.body.messages.length, 1);
  assert.equal(seen?.body.thinking.type, "enabled");
  assert.equal(deltas.find((d) => d.content)?.content, "ok");
  assert.equal(deltas.find((d) => d.reasoning)?.reasoning, "t");
  const usage = deltas.find((d) => d.usage)?.usage;
  assert.equal(usage?.promptTokens, 10);
  assert.equal(usage?.cachedTokens, 6);
  assert.equal(usage?.completionTokens, 7);
  assert.equal(deltas.find((d) => d.finishReason)?.finishReason, "length");
});

test("non-chat streams fail closed without a terminal event or on error events", async (t) => {
  t.mock.method(globalThis, "fetch", async () =>
    sse([["message_start", { type: "message_start", message: {} }]]),
  );
  await assert.rejects(
    streamCompletion(
      { baseUrl: "http://h:1", token: "" },
      { model: "m", messages: [], temperature: 0, max_tokens: 1 },
      () => {},
      new AbortController().signal,
      "messages",
    ),
    /message_stop/,
  );
  t.mock.method(globalThis, "fetch", async () =>
    sse([["error", { type: "error", error: { message: "boom" } }]]),
  );
  await assert.rejects(
    streamCompletion(
      { baseUrl: "http://h:1", token: "" },
      { model: "m", messages: [], temperature: 0, max_tokens: 1 },
      () => {},
      new AbortController().signal,
      "responses",
    ),
    /boom/,
  );
});

function tailStream(text: string, tailDelayMs: number, closes = true) {
  const state = { cancelled: false, pulledToEnd: false };
  const bytes = new TextEncoder().encode(text);
  let sent = false;
  const stream = new ReadableStream<Uint8Array>({
    async pull(controller) {
      if (!sent) {
        sent = true;
        controller.enqueue(bytes);
        return;
      }
      await new Promise((resolve) => setTimeout(resolve, tailDelayMs));
      if (!closes) return;
      state.pulledToEnd = true;
      controller.close();
    },
    cancel() {
      state.cancelled = true;
    },
  });
  return {
    state,
    response: new Response(stream, {
      headers: { "Content-Type": "text/event-stream" },
    }),
  };
}

test("a finished stream is read to its end, not cancelled after the done event", async (t) => {
  // Cancelling right after message_stop aborted a request that had succeeded (playground CI flake).
  const { state, response } = tailStream(
    'event: message_stop\ndata: {"type":"message_stop"}\n\n',
    50,
  );
  installFetch(t, (async () => response) as typeof fetch);
  await streamCompletion(
    connection,
    body,
    () => {},
    new AbortController().signal,
    "messages",
  );
  assert.equal(state.cancelled, false);
  assert.equal(state.pulledToEnd, true);
});

test("a server that keeps the body open after the done event is cancelled, not waited on", async (t) => {
  const { state, response } = tailStream("data: [DONE]\n\n", 5_000, false);
  installFetch(t, (async () => response) as typeof fetch);
  const started = Date.now();
  await streamCompletion(
    connection,
    body,
    () => {},
    new AbortController().signal,
  );
  assert.ok(Date.now() - started < 3_000);
  assert.equal(state.cancelled, true);
});

test("image generation is a Responses tool, and a drawn picture's call is sent back without the picture", () => {
  const request = {
    ...body,
    imageGeneration: { model: "z-image" },
    messages: [
      { role: "user", content: "Draw a cat" },
      {
        role: "assistant",
        content: "",
        items: replayItems([
          { id: "ig_1", status: "done", prompt: "a cat", url: "data:x" },
          { id: "ig_2", status: "failed" },
        ]),
      },
    ],
  };
  const responses = buildPayload("responses", request);
  assert.deepEqual(responses.tools, [
    { type: "image_generation", model: "z-image" },
  ]);
  assert.deepEqual(responses.input, [
    { role: "user", content: "Draw a cat" },
    {
      type: "image_generation_call",
      id: "ig_1",
      status: "completed",
      result: null,
      revised_prompt: "a cat",
    },
  ]);
  const chat = buildPayload("chat", request);
  assert.equal(chat.tools, undefined);
  assert.equal(chat.imageGeneration, undefined);
  assert.ok(!JSON.stringify(chat).includes("image_generation_call"));
});

test("the newest picture goes back with its call, so that it can be changed", () => {
  const [old, newest] = replayItems(
    [
      {
        id: "ig_1",
        status: "done",
        prompt: "a cat",
        url: "data:image/png;base64,AAA",
      },
      {
        id: "ig_2",
        status: "done",
        prompt: "a hat",
        url: "data:image/png;base64,BBB",
        edited: true,
      },
    ],
    true,
  );
  assert.equal(old!.result, null);
  assert.equal(newest!.result, "BBB");
  assert.equal(newest!.action, "edit");
});

test("a picture that was not drawn carries the engine's reason", () => {
  const event = imageEvent(
    {
      type: "image_generation_call",
      id: "ig_1",
      status: "failed",
      x_yunshu: {
        error: { code: "no_image_model", message: "no picture model" },
      },
    },
    true,
  );
  assert.equal(event?.status, "failed");
  assert.equal(event?.reason, "no picture model");
});

test("image_generation_call events become a running and then a finished picture", async (t) => {
  const item = { id: "ig_1", type: "image_generation_call" };
  const events = [
    {
      type: "response.output_item.added",
      item: { ...item, status: "in_progress", result: null },
    },
    { type: "response.image_generation_call.generating", item_id: "ig_1" },
    { type: "response.image_generation_call.completed", item_id: "ig_1" },
    {
      type: "response.output_item.done",
      item: {
        ...item,
        status: "completed",
        result: "aGk=",
        revised_prompt: "a cat",
        size: "1024x1024",
      },
    },
    {
      type: "response.output_item.done",
      item: { ...item, id: "ig_2", status: "failed", result: null },
    },
    { type: "response.completed", response: {} },
  ];
  installFetch(t, async () =>
    responseWithChunks([
      new TextEncoder().encode(
        events.map((e) => `data: ${JSON.stringify(e)}\n\n`).join(""),
      ),
    ]),
  );
  const pictures: unknown[] = [];
  await streamCompletion(
    connection,
    body,
    (delta) => delta.image && pictures.push(delta.image),
    new AbortController().signal,
    "responses",
  );
  assert.deepEqual(pictures, [
    { id: "ig_1", status: "running" },
    {
      id: "ig_1",
      status: "done",
      prompt: "a cat",
      size: "1024x1024",
      url: "data:image/png;base64,aGk=",
    },
    { id: "ig_2", status: "failed" },
  ]);
});
