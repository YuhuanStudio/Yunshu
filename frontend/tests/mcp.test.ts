import assert from "node:assert/strict";
import test from "node:test";
import {
  contentText,
  mcpItemEvent,
  mediaLinks,
  mergeMcp,
} from "../src/mcp-events.ts";
import { parseServer } from "../src/mcp-api.ts";

test("a Responses item becomes a call or a question", () => {
  assert.equal(
    mcpItemEvent({
      id: "mcpr_1",
      type: "mcp_approval_request",
      server_label: "s",
      name: "draw",
      arguments: "{}",
    })?.type,
    "approval",
  );
  const done = mcpItemEvent({
    id: "mcp_1",
    type: "mcp_call",
    server_label: "s",
    name: "draw",
    output: "ok",
    status: "completed",
  });
  assert.equal(done?.status, "done");
  assert.equal(
    mcpItemEvent({ id: "mcp_2", type: "mcp_call", error: "no" })?.status,
    "failed",
  );
  assert.equal(mcpItemEvent({ type: "message", id: "m" }), undefined);
});

test("a later event completes the call it belongs to", () => {
  const list = mergeMcp(
    mergeMcp([], { type: "call", id: "a", name: "draw", status: "running" }),
    { type: "call", id: "a", status: "done", output: "x", name: undefined },
  );
  assert.deepEqual(list, [
    { type: "call", id: "a", name: "draw", status: "done", output: "x" },
  ]);
});

test("picture and video addresses of a result, each once", () => {
  const text = contentText([
    {
      type: "text",
      text: "see https://x.test/a.png, and https://x.test/b.mp4?sig=1",
    },
    { type: "resource_link", uri: "https://x.test/a.png" },
    { type: "text", text: "https://x.test/page" },
  ]);
  assert.deepEqual(mediaLinks(text), [
    { url: "https://x.test/a.png", kind: "picture" },
    { url: "https://x.test/b.mp4?sig=1", kind: "video" },
  ]);
});

test("a stdio server is read only unless the engine says the console may change it", () => {
  assert.equal(parseServer({ name: "a", transport: "stdio" })?.editable, false);
  assert.equal(
    parseServer({ name: "a", transport: "stdio", editable: true })?.editable,
    true,
  );
  assert.equal(
    parseServer({ name: "a", transport: "streamable_http" })?.editable,
    true,
  );
});
