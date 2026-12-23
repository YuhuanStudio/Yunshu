import assert from "node:assert/strict";
import { test } from "node:test";
import { drain } from "../src/drain.ts";

/** A status whose running rows come from `plan`, one entry per look. */
function engine(plan: string[][]) {
  const calls: string[] = [];
  globalThis.fetch = (async (input: unknown, init?: RequestInit) => {
    const url = String(input);
    calls.push(`${init?.method ?? "GET"} ${url.split("/v1")[1]}`);
    if (!url.endsWith("/yunshu/status")) return Response.json({});
    const ids = plan.shift() ?? [];
    return Response.json({
      object: "yunshu.status",
      version: "x",
      state: "ready",
      uptime_s: 1,
      models: [],
      memory: { active_gb: 1, cache_gb: 0, peak_gb: 1, total_gb: 8 },
      requests: {
        active: ids.length,
        queued: 0,
        prefill: 0,
        decode: ids.length,
        items: ids.map((id) => ({
          request_id: id,
          model: "m",
          phase: "decode",
          elapsed_s: 1,
        })),
      },
      load_error: null,
      last: null,
      throughput: {
        window_s: 60,
        requests: 0,
        prompt_tokens: 0,
        completion_tokens: 0,
        live_decode_tps: null,
        cold_prefill_tps: null,
        window_decode_tps: null,
      },
    });
  }) as typeof fetch;
  return calls;
}
const connection = { baseUrl: "http://x", token: "" };

test("waiting only watches; interrupting cancels what runs", async () => {
  for (const interrupt of [false, true]) {
    const calls = engine([["r1"], []]);
    const seen: number[] = [];
    await drain(
      connection,
      ["m"],
      interrupt,
      new AbortController().signal,
      (n) => seen.push(n),
      1,
    );
    assert.deepEqual(seen, [1]);
    assert.equal(
      calls.some((c) => c === "DELETE /requests/r1"),
      interrupt,
    );
  }
});
