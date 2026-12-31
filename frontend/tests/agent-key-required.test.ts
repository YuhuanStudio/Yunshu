import assert from "node:assert/strict";
import test from "node:test";
import { ApiError, requestJson } from "../src/api.ts";
import { t } from "../src/i18n/index.ts";

test("a refusal for being behind a proxy is said in the reader's words", async () => {
  const real = globalThis.fetch;
  globalThis.fetch = async () =>
    new Response(
      JSON.stringify({
        detail: "the server's own sentence",
        code: "agent_key_required",
      }),
      { status: 403, headers: { "Content-Type": "application/json" } },
    );
  try {
    await assert.rejects(
      requestJson(
        { baseUrl: "http://localhost:8000", token: "" },
        "/yunshu/agent/harnesses",
      ),
      (e: unknown) =>
        e instanceof ApiError &&
        e.status === 403 &&
        e.message === t("errors.agentKeyRequired") &&
        e.detail === undefined,
    );
  } finally {
    globalThis.fetch = real;
  }
});
