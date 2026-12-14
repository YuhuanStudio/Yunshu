import assert from "node:assert/strict";
import { test } from "node:test";
import { disabledAfter, parseProviders } from "../src/search-providers-api.ts";

const sample = {
  providers: [
    {
      id: "ddg_html",
      label: "DuckDuckGo",
      keyless: true,
      key_setting: null,
      licence: "x",
      note: "",
      configured: true,
      enabled: true,
      disabled: false,
      active: true,
      health: {
        requests: 10,
        success_rate: 0.7,
        latency_ms: 800,
        last_error: "too_many_requests",
        backoff_seconds: 30,
      },
    },
    {
      id: "brave",
      label: "Brave",
      keyless: false,
      key_setting: "YUNSHU_BRAVE_API_KEY",
      licence: "y",
      note: "",
      configured: false,
      enabled: false,
      disabled: true,
      active: false,
      health: null,
    },
    { nope: true },
  ],
};

test("parseProviders keeps rows with an id and reads health", () => {
  const rows = parseProviders(sample)!;
  assert.equal(rows.length, 2);
  assert.equal(rows[0].health?.successRate, 0.7);
  assert.equal(rows[0].health?.lastError, "too_many_requests");
  assert.equal(rows[1].keySetting, "YUNSHU_BRAVE_API_KEY");
  assert.equal(rows[1].health, null);
  assert.equal(parseProviders({}), null);
});

test("disabledAfter builds the disabled list and resets when nothing is off", () => {
  const rows = parseProviders(sample)!;
  assert.equal(disabledAfter(rows, "ddg_html", false), "brave,ddg_html");
  assert.equal(disabledAfter(rows, "brave", true), null);
});
