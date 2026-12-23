import assert from "node:assert/strict";
import { test } from "node:test";
import {
  buildIntegrations,
  engineRoot,
  neverConfigured,
  serviceRoot,
} from "../src/integrations.ts";

test("every integration carries the base URL and model", () => {
  const rows = buildIntegrations("http://10.0.0.2:8000/", "Qwen3.8-27B");
  assert.deepEqual(
    rows.map((r) => r.id),
    ["claude-code", "codex", "opencode", "openai", "anthropic", "curl"],
  );
  for (const row of rows) {
    assert.ok(row.code.includes("http://10.0.0.2:8000"), row.id);
    assert.ok(row.code.includes("Qwen3.8-27B"), row.id);
    assert.ok(!row.code.includes("8000//"), row.id);
  }
});

test("Anthropic endpoints omit /v1 and OpenAI endpoints include it", () => {
  const by = Object.fromEntries(
    buildIntegrations("http://h:8000/v1", "m").map((r) => [r.id, r.code]),
  );
  assert.ok(by["claude-code"].includes("ANTHROPIC_BASE_URL=http://h:8000\n"));
  assert.ok(by.anthropic.includes('base_url="http://h:8000"'));
  assert.ok(by.codex.includes('base_url = "http://h:8000/v1"'));
  assert.ok(by.openai.includes('"http://h:8000/v1"'));
  assert.equal(serviceRoot("http://h:8000/v1/"), "http://h:8000");
});

test("tokens are referenced by environment variable, never embedded", () => {
  for (const row of buildIntegrations("http://h:8000", "")) {
    assert.ok(row.code.includes("local") || row.code.includes("YUNSHU_"));
  }
});

test("first run is only an unsaved address that is still the console's own origin", () => {
  const o = "http://127.0.0.1:8000";
  assert.equal(neverConfigured(null, o, o), true);
  assert.equal(neverConfigured(null, o + "/", o), true);
  assert.equal(neverConfigured(o, o, o), false);
  // typed but not saved (blocked storage): configured
  assert.equal(neverConfigured(null, "http://10.0.0.2:8000", o), false);
});

test("snippets point at the engine and tell Claude Code the real window", () => {
  assert.equal(
    engineRoot("http://127.0.0.1:8100", "http://127.0.0.1:8000"),
    "http://127.0.0.1:8000",
  );
  assert.equal(
    engineRoot("http://192.168.1.5:8100", "http://127.0.0.1:8000"),
    "http://192.168.1.5:8000",
  );
  assert.equal(engineRoot("http://h:8000/v1", null), "http://h:8000");
  const [claude] = buildIntegrations("http://h:8000", "m", 262144);
  assert.ok(claude.code.includes("CLAUDE_CODE_MAX_CONTEXT_TOKENS=262144"));
  for (const row of buildIntegrations("http://h:8000", "m")) {
    assert.ok(!row.code.includes("YUNSHU_AUTH_TOKEN"), row.id);
    assert.ok(row.code.includes("YUNSHU_API_KEY"), row.id);
  }
});

test("opencode receives the model limits", () => {
  const row = buildIntegrations("http://h:8000", "m", 262144, 16384).find(
    (r) => r.id === "opencode",
  )!;
  assert.deepEqual(JSON.parse(row.code).provider.yunshu.models.m.limit, {
    context: 262144,
    output: 16384,
  });
});
