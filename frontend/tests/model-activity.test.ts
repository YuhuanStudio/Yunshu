import assert from "node:assert/strict";
import test from "node:test";
import {
  headline,
  modelSamples,
  modelSeriesData,
  orderModels,
  parseActivity,
  parseMemory,
} from "../src/model-activity.ts";
import { pointFromStatus } from "../src/series.ts";
import type { EngineModelStatus, EngineStatus } from "../src/api.ts";

const GiB = 2 ** 30;
const model = (
  id: string,
  kind: string,
  modality: string,
  rates: Record<string, number | null>,
  extra: Partial<EngineModelStatus> = {},
): EngineModelStatus => ({
  id,
  kind,
  loaded: true,
  loading: false,
  pinned: false,
  memory: {
    weights_bytes: GiB,
    total_bytes: 2 * GiB,
    weights_estimated: false,
  },
  activity: {
    modality,
    active: 1,
    window_s: 60,
    requests: 3,
    total_requests: 9,
    last_t: 1,
    rates,
    by_modality: {},
  },
  ...extra,
});

const MODELS = [
  model("llm", "llm", "text", {
    decode_tps: 41.2,
    prefill_tps: 900,
    ttft_p50_ms: 120,
  }),
  model("emb", "embedding", "embedding", {
    items_per_s: 310.5,
    tokens_per_s: 4100,
  }),
  model("asr", "asr", "asr", { realtime_factor: 22.4, audio_s: 31 }),
  model("tts", "tts", "tts", {
    chars_per_s: 88,
    realtime_factor: 6.1,
    audio_s: 8,
  }),
  model("img", "image_gen", "image", {
    steps_per_s: 3.25,
    s_per_image: 1.2,
    images: 4,
  }),
];

const status = (models: EngineModelStatus[]): EngineStatus =>
  ({
    object: "yunshu.status",
    version: "t",
    state: "running",
    uptime_s: 1,
    load_error: null,
    models,
    memory: { active_gb: 8 },
    requests: { active: 0, queued: 0, prefill: 0, decode: 0, items: [] },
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
  }) as EngineStatus;

test("each family reports the rates of its own unit, headline first", () => {
  const heads = Object.fromEntries(
    MODELS.map((m) => [m.id, headline(parseActivity(m))]),
  );
  assert.deepEqual(heads.llm && [heads.llm.id, heads.llm.value], [
    "decode_tps",
    41.2,
  ]);
  assert.deepEqual(heads.emb && [heads.emb.id, heads.emb.unit], [
    "items_per_s",
    "itemsPerS",
  ]);
  assert.deepEqual(heads.asr && [heads.asr.id, heads.asr.value], [
    "realtime_factor",
    22.4,
  ]);
  assert.equal(heads.tts?.id, "chars_per_s");
  assert.deepEqual(heads.img && [heads.img.id, heads.img.value], [
    "steps_per_s",
    3.25,
  ]);
});

test("a rate the engine did not measure stays null, never 0", () => {
  const v = parseActivity(
    model("e", "embedding", "embedding", {
      items_per_s: null,
      tokens_per_s: null,
    }),
  );
  assert.ok(v);
  assert.deepEqual(
    v.rates.map((r) => r.value),
    [null, null],
  );
});

test("a text checkpoint that served embeddings shows the embedding rates", () => {
  const m = model("qwen-emb", "llm", "text", { decode_tps: null });
  (m.activity as Record<string, unknown>).by_modality = {
    embedding: { requests: 4, rates: { items_per_s: 55, tokens_per_s: 900 } },
  };
  const v = parseActivity(m);
  assert.equal(v?.modality, "embedding");
  assert.equal(v?.rates[0].value, 55);
});

test("memory per model is read from the status block", () => {
  const mem = parseMemory(MODELS[1]);
  assert.equal(mem?.totalBytes, 2 * GiB);
  assert.equal(
    parseMemory({
      id: "x",
      kind: "llm",
      loaded: true,
      loading: false,
      pinned: false,
    }),
    null,
  );
});

test("a server without the blocks gives null, not a crash", () => {
  const bare: EngineModelStatus = {
    id: "old",
    kind: "llm",
    loaded: true,
    loading: false,
    pinned: false,
  };
  assert.equal(parseActivity(bare), null);
});

test("loaded models sort before unloaded ones, busiest first", () => {
  const idle = model("idle", "llm", "text", {}, { loaded: false });
  const busy = model("busy", "llm", "text", {});
  (busy.activity as Record<string, unknown>).active = 5;
  const order = orderModels([idle, MODELS[0], busy]).map((m) => m.id);
  assert.deepEqual(order, ["busy", "llm", "idle"]);
});

test("every loaded model gets its own point in the live series, not just the first", () => {
  const point = pointFromStatus(1000, status(MODELS));
  assert.deepEqual(Object.keys(point.models ?? {}).sort(), [
    "asr",
    "emb",
    "img",
    "llm",
    "tts",
  ]);
  assert.equal(point.models?.emb.memGb, 2);
  assert.equal(modelSamples(status([])), undefined);
});

test("the multi-model chart has one line per selected model and one row per sample", () => {
  const points = [1000, 2000].map((at) => pointFromStatus(at, status(MODELS)));
  const rows = modelSeriesData(points, ["llm", "tts"], "active");
  assert.equal(rows.length, 2);
  assert.deepEqual(Object.keys(rows[0].values), ["llm", "tts"]);
  assert.equal(rows[0].values.llm, 1);
  const mem = modelSeriesData(points, ["emb"], "memory");
  assert.equal(mem[0].values.emb, 2);
});

test("embedding and speech requests do not move the text KPIs", async () => {
  const { prefixHit } = await import("../src/request-kpi.ts");
  const { isSlow, slowParts, slowRule } =
    await import("../src/request-insight.ts");
  const text = {
    prompt_tokens: 100,
    cached_tokens: 50,
    ttft_ms: 100,
    offsets_ms: { done: 500 },
  };
  const emb = {
    modality: "embedding",
    prompt_tokens: 5000,
    cached_tokens: 0,
    offsets_ms: { done: 90_000 },
  };
  assert.equal(prefixHit([text, emb]).pct, 50);
  assert.equal(prefixHit([text, emb]).count, 1);
  const rule = slowRule([text, emb]);
  assert.equal(rule.basis, "fixed");
  assert.equal(isSlow(emb, rule), false);
  assert.deepEqual(slowParts(emb, rule), { ttft: false, total: false });
});

test("a non-text request row carries its family and units, and its own speed", async () => {
  const { requestUnits, unitRate } = await import("../src/model-activity.ts");
  const u = requestUnits({
    modality: "embedding",
    items: 32,
    duration_s: 0.08,
    prompt_tokens: 640,
  });
  assert.equal(u.modality, "embedding");
  assert.deepEqual(u.units, { items: 32, duration_s: 0.08 });
  assert.equal(unitRate(u.modality, u.units)?.value, 400);
  assert.deepEqual(requestUnits({ modality: "text", items: 1 }), {});
  assert.equal(unitRate("tts", { duration_s: 0 }), null);
});

test("the TTFT figure leaves out probes, background and other modalities", async () => {
  const { ttftSummary, prefixHit } = await import("../src/request-kpi.ts");
  const rows = [
    { t: 30, ttft_ms: 90, prompt_tokens: 10, cached_tokens: 5 },
    { t: 10, ttft_ms: 70, class: "interactive" },
    { t: 40, ttft_ms: 9000, class: "background" },
    { t: 50, ttft_ms: 5000, internal: true, prompt_tokens: 15 },
    { t: 60, ttft_ms: 4000, modality: "asr" },
    { t: 70, ttft_ms: null },
  ];
  const ttft = ttftSummary(rows);
  assert.equal(ttft.median, 80);
  assert.deepEqual(ttft.values, [70, 90]);
  assert.equal(ttft.since, 10);
  assert.equal(prefixHit(rows).latest, 50);
});
