import assert from "node:assert/strict";
import { test } from "node:test";
import {
  buildPayload,
  chatSearchDelta,
  streamCompletion,
  type CompletionBody,
  type CompletionDelta,
  type Dialect,
} from "../src/stream.ts";
import { mergeSearch, mergeSources, sourceHost } from "../src/web-search.ts";

const body: CompletionBody = {
  model: "m",
  messages: [{ role: "user", content: "查詢今日台北天氣" }],
  temperature: 0.7,
  max_tokens: 64,
  webSearch: true,
};

test("web search is the native switch of each dialect and never leaks the flag", () => {
  const chat = buildPayload("chat", body);
  assert.deepEqual(chat.web_search_options, {});
  assert.equal("webSearch" in chat, false);
  assert.deepEqual(buildPayload("responses", body).tools, [
    { type: "web_search" },
  ]);
  assert.deepEqual(buildPayload("messages", body).tools, [
    { type: "web_search_20250305", name: "web_search" },
  ]);
  for (const d of ["chat", "responses", "messages"] as Dialect[]) {
    const off = buildPayload(d, { ...body, webSearch: false });
    assert.equal("tools" in off || "web_search_options" in off, false, d);
  }
});

test("a page the search tool opened is a fetch of its address, not a search for nothing", () => {
  const url = "https://example.org/a";
  const of = (web_search: object) =>
    chatSearchDelta({ x_yunshu: { web_search } }, undefined)?.search;
  assert.deepEqual(of({ id: "1", status: "failed", query: null, url }), {
    id: "1",
    status: "failed",
    kind: "fetch",
    query: url,
  });
  assert.deepEqual(of({ id: "2", status: "searching", query: "q" }), {
    id: "2",
    status: "searching",
    query: "q",
  });
});

async function run(dialect: Dialect, frames: string[]) {
  const sse = frames.join("");
  const real = globalThis.fetch;
  globalThis.fetch = (async () =>
    new Response(sse, {
      status: 200,
      headers: { "Content-Type": "text/event-stream" },
    })) as typeof fetch;
  const deltas: CompletionDelta[] = [];
  try {
    await streamCompletion(
      { baseUrl: "http://x", token: "" },
      body,
      (d) => deltas.push(d),
      new AbortController().signal,
      dialect,
      "rid",
    );
  } finally {
    globalThis.fetch = real;
  }
  return deltas;
}

const data = (o: unknown, ev?: string) =>
  `${ev ? `event: ${ev}\n` : ""}data: ${JSON.stringify(o)}\n\n`;

test("chat stream: search progress and url_citation annotations", async () => {
  const chunk = (delta: object, extra: object = {}) =>
    data({ choices: [{ index: 0, delta, finish_reason: null }], ...extra });
  const d = await run("chat", [
    chunk(
      { role: "assistant" },
      { x_yunshu: { web_search: { status: "searching", query: "台北天氣" } } },
    ),
    chunk({ content: "晴 [1]" }),
    chunk({
      annotations: [
        {
          type: "url_citation",
          url_citation: {
            url: "https://w.example/a",
            title: "Weather",
            start_index: 2,
            end_index: 5,
          },
        },
      ],
    }),
    "data: [DONE]\n\n",
  ]);
  assert.deepEqual(d.find((x) => x.search)?.search, {
    status: "searching",
    query: "台北天氣",
  });
  assert.deepEqual(d.find((x) => x.sources)?.sources, [
    { url: "https://w.example/a", title: "Weather", start: 2, end: 5 },
  ]);
});

test("responses stream: web_search_call items and annotations", async () => {
  const d = await run("responses", [
    data(
      {
        type: "response.output_item.added",
        item: {
          type: "web_search_call",
          status: "in_progress",
          action: { type: "search", query: "q" },
        },
      },
      "response.output_item.added",
    ),
    data(
      {
        type: "response.output_item.done",
        item: {
          type: "web_search_call",
          status: "completed",
          action: { type: "search", query: "q" },
        },
      },
      "response.output_item.done",
    ),
    data(
      {
        type: "response.output_text.annotation.added",
        annotation: {
          type: "url_citation",
          url: "https://a.example",
          title: "A",
        },
      },
      "response.output_text.annotation.added",
    ),
    data(
      { type: "response.completed", response: { output: [] } },
      "response.completed",
    ),
  ]);
  assert.deepEqual(
    d.filter((x) => x.search).map((x) => x.search),
    [
      { status: "searching", query: "q" },
      { status: "completed", query: "q" },
    ],
  );
  assert.equal(d.find((x) => x.sources)?.sources?.[0].url, "https://a.example");
});

test("messages stream: server_tool_use query, result, citations_delta", async () => {
  const d = await run("messages", [
    data(
      {
        type: "content_block_start",
        index: 0,
        content_block: {
          type: "server_tool_use",
          id: "s",
          name: "web_search",
          input: {},
        },
      },
      "content_block_start",
    ),
    data(
      {
        type: "content_block_delta",
        index: 0,
        delta: { type: "input_json_delta", partial_json: '{"query": "tai' },
      },
      "content_block_delta",
    ),
    data(
      {
        type: "content_block_delta",
        index: 0,
        delta: { type: "input_json_delta", partial_json: 'pei"}' },
      },
      "content_block_delta",
    ),
    data({ type: "content_block_stop", index: 0 }, "content_block_stop"),
    data(
      {
        type: "content_block_start",
        index: 1,
        content_block: {
          type: "web_search_tool_result",
          tool_use_id: "s",
          content: [],
        },
      },
      "content_block_start",
    ),
    data(
      {
        type: "content_block_delta",
        index: 2,
        delta: {
          type: "citations_delta",
          citation: {
            type: "web_search_result_location",
            url: "https://b.example",
            title: "B",
          },
        },
      },
      "content_block_delta",
    ),
    data({ type: "message_stop" }, "message_stop"),
  ]);
  const searches = d.filter((x) => x.search).map((x) => x.search);
  assert.deepEqual(searches[0], {
    id: "s",
    status: "searching",
    kind: "search",
  });
  assert.deepEqual(searches[1], {
    id: "s",
    status: "searching",
    query: "taipei",
    kind: "search",
  });
  assert.deepEqual(searches[2], {
    id: "s",
    status: "completed",
    kind: "search",
    count: 0,
  });
  assert.equal(d.find((x) => x.sources)?.sources?.[0].title, "B");
});

test("mergeSearch pairs a query with its search; mergeSources dedupes", () => {
  let s = mergeSearch(undefined, { status: "searching" });
  s = mergeSearch(s, { status: "searching", query: "q" });
  s = mergeSearch(s, { status: "completed" });
  assert.deepEqual(s, [{ status: "completed", query: "q" }]);
  s = mergeSearch(s, { status: "searching", query: "r" });
  assert.deepEqual(
    s.map((x) => x.query),
    ["q", "r"],
  );
  const a = mergeSources(undefined, [{ url: "u", title: "t" }]);
  assert.equal(mergeSources(a, [{ url: "u", title: "x" }]).length, 1);
  assert.equal(sourceHost("https://www.cwa.gov.tw/V8"), "cwa.gov.tw");
});

test("web fetch and code interpreter go out as each dialect's own tools", () => {
  const all = { ...body, webFetch: true, codeInterpreter: true };
  assert.deepEqual(buildPayload("responses", all).tools, [
    { type: "web_search" },
    { type: "code_interpreter", container: { type: "auto" } },
  ]);
  assert.deepEqual(buildPayload("messages", all).tools, [
    { type: "web_search_20250305", name: "web_search" },
    { type: "web_fetch_20250910", name: "web_fetch" },
    { type: "code_execution_20250522", name: "code_execution" },
  ]);
  const chat = buildPayload("chat", all);
  assert.equal("webFetch" in chat || "codeInterpreter" in chat, false);
});

test("messages stream: a fetch shows its address, code execution its kind", async () => {
  const d = await run("messages", [
    data(
      {
        type: "content_block_start",
        index: 0,
        content_block: {
          type: "server_tool_use",
          id: "s",
          name: "web_fetch",
          input: {},
        },
      },
      "content_block_start",
    ),
    data(
      {
        type: "content_block_delta",
        index: 0,
        delta: {
          type: "input_json_delta",
          partial_json: '{"url": "https://a.example/p"}',
        },
      },
      "content_block_delta",
    ),
    data({ type: "content_block_stop", index: 0 }, "content_block_stop"),
    data(
      {
        type: "content_block_start",
        index: 1,
        content_block: {
          type: "web_fetch_tool_result",
          tool_use_id: "s",
          content: {},
        },
      },
      "content_block_start",
    ),
    data(
      {
        type: "content_block_start",
        index: 2,
        content_block: {
          type: "server_tool_use",
          id: "c",
          name: "code_execution",
          input: {},
        },
      },
      "content_block_start",
    ),
    data(
      {
        type: "content_block_start",
        index: 3,
        content_block: {
          type: "code_execution_tool_result",
          tool_use_id: "c",
          content: {},
        },
      },
      "content_block_start",
    ),
    data({ type: "message_stop" }, "message_stop"),
  ]);
  const s = d.filter((x) => x.search).map((x) => x.search);
  assert.partialDeepStrictEqual(s[1], {
    status: "searching",
    query: "https://a.example/p",
    kind: "fetch",
  });
  assert.partialDeepStrictEqual(s[2], { status: "completed", kind: "fetch" });
  assert.partialDeepStrictEqual(s[3], { status: "searching", kind: "code" });
  assert.partialDeepStrictEqual(s[4], { status: "completed", kind: "code" });
});

test("responses stream: a code_interpreter_call is progress of kind code", async () => {
  const d = await run("responses", [
    data(
      {
        type: "response.output_item.added",
        item: { type: "code_interpreter_call", status: "in_progress" },
      },
      "response.output_item.added",
    ),
    data(
      {
        type: "response.output_item.done",
        item: { type: "code_interpreter_call", status: "completed" },
      },
      "response.output_item.done",
    ),
    data(
      { type: "response.completed", response: { output: [] } },
      "response.completed",
    ),
  ]);
  assert.deepEqual(
    d.filter((x) => x.search).map((x) => x.search),
    [
      { status: "searching", kind: "code" },
      { status: "completed", kind: "code" },
    ],
  );
});

test("mergeSearch keeps the tool kind and does not pair different tools", () => {
  let s = mergeSearch(undefined, {
    status: "searching",
    kind: "fetch",
    query: "https://a.example",
  });
  s = mergeSearch(s, { status: "completed", kind: "fetch" });
  s = mergeSearch(s, { status: "searching", kind: "code" });
  assert.deepEqual(s, [
    { status: "completed", kind: "fetch", query: "https://a.example" },
    { status: "searching", kind: "code" },
  ]);
});

test("two searches at once are two rows, each ended by its own news", () => {
  // a model that sent two queries together was shown four rows, two of them running for ever (12-31)
  let s = mergeSearch(undefined, {
    id: "a",
    status: "searching",
    query: "x",
    at: 1,
  });
  s = mergeSearch(s, { id: "b", status: "searching", query: "y", at: 2 });
  s = mergeSearch(s, { id: "a", status: "completed", query: "x", at: 5 });
  s = mergeSearch(s, { id: "b", status: "failed", at: 7 });
  assert.deepEqual(s, [
    { id: "a", status: "completed", query: "x", startedAt: 1, endedAt: 5 },
    { id: "b", status: "failed", query: "y", startedAt: 2, endedAt: 7 },
  ]);
});

test("without ids, news of a search finds the one with its words", () => {
  let s = mergeSearch(undefined, { status: "searching", query: "x", at: 1 });
  s = mergeSearch(s, { status: "searching", query: "y", at: 2 });
  s = mergeSearch(s, { status: "completed", query: "x", at: 5 });
  s = mergeSearch(s, { status: "completed", query: "y", at: 7 });
  assert.deepEqual(
    s.map((x) => [x.query, x.status, x.startedAt, x.endedAt]),
    [
      ["x", "completed", 1, 5],
      ["y", "completed", 2, 7],
    ],
  );
});

test("query correlation takes precedence over the newest unnamed search", () => {
  const pending = [
    { status: "searching" as const, query: "first", startedAt: 1 },
    { status: "searching" as const, startedAt: 2 },
  ];
  const merged = mergeSearch(pending, {
    status: "completed",
    query: "first",
    at: 3,
  });
  assert.equal(merged[0].status, "completed");
  assert.equal(merged[0].endedAt, 3);
  assert.equal(merged[1].status, "searching");
  assert.equal(merged[1].query, undefined);
});

test("Messages tools can provide their input in the initial block", async () => {
  const d = await run("messages", [
    data(
      {
        type: "content_block_start",
        index: 0,
        content_block: {
          type: "server_tool_use",
          id: "s",
          name: "web_search",
          input: { query: "initial query" },
        },
      },
      "content_block_start",
    ),
    data({ type: "content_block_stop", index: 0 }, "content_block_stop"),
    data({ type: "message_stop" }, "message_stop"),
  ]);
  assert.ok(
    d.some((x) => x.search?.id === "s" && x.search.query === "initial query"),
  );
});
