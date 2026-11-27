import assert from "node:assert/strict";
import test from "node:test";
import { parseMemory } from "../src/memory-api.ts";
import { parseLifecycle } from "../src/cache-lifecycle.ts";

const GiB = 2 ** 30;

test("admission verdicts, memory_busy, unmaterialized KV, idle counters and the restore pool are parsed exactly", () => {
  const m = parseMemory({
    admission: { admit: 52, hold: 2, refuse: 0 },
    memory_busy: { count: 3, last_reason: "rerank waited 120 s", last_t: 99.5 },
    unmaterialized_kv: { bytes: 2 * GiB, gb: 2.147 },
    idle: {
      collections: 4,
      trims: 5,
      beats: 6,
      releasers: { "b/x": { count: 2, bytes: 100, failures: 1 }, a: {} },
    },
    limits: { restore_pool_bytes: 4 * GiB, restore_pool_gb: 4.29 },
  });
  assert.deepEqual(m.admission, { admit: 52, hold: 2, refuse: 0 });
  assert.deepEqual(m.memoryBusy, {
    count: 3,
    lastReason: "rerank waited 120 s",
    lastT: 99.5,
  });
  assert.equal(m.unmaterializedKvGb, 2);
  assert.equal(m.limits.restore_pool_gb, 4);
  assert.deepEqual(
    m.idle?.releasers.map((r) => r.name),
    ["a", "b/x"],
  );
  assert.equal(m.idle?.releasers[1].failures, 1);
  assert.equal(m.idle?.releasers[0].count, 0);
});

test("an engine that does not report them gives null, never zero", () => {
  const m = parseMemory({ admission: { admit: 1 }, idle: { trims: 1 } });
  assert.equal(m.admission, null);
  assert.equal(m.memoryBusy, null);
  assert.equal(m.unmaterializedKvGb, null);
  assert.equal(m.idle, null);
  assert.equal(m.limits.restore_pool_gb, null);
  const z = parseMemory({
    admission: { admit: 0, hold: 0, refuse: 0 },
    memory_busy: { count: 0, last_reason: null, last_t: null },
  });
  assert.deepEqual(z.admission, { admit: 0, hold: 0, refuse: 0 });
  assert.equal(z.memoryBusy?.count, 0);
  assert.equal(z.memoryBusy?.lastReason, null);
});

test("anchor bytes and budget come from the APC snapshot", () => {
  const [m] = parseLifecycle({
    caches: [
      { model_id: "m", apc: { anchor_bytes: 10, anchor_budget_bytes: 40 } },
      { model_id: "old", apc: { entries: 1 } },
    ],
  });
  assert.equal(m.bytes.anchors, 10);
  assert.equal(m.bytes.anchorBudget, 40);
  const [, old] = parseLifecycle({
    caches: [
      { model_id: "m", apc: {} },
      { model_id: "old", apc: { entries: 1 } },
    ],
  });
  assert.equal(old.bytes.anchors, null);
});
