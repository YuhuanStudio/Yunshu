import assert from "node:assert/strict";
import test from "node:test";
import { summarizeSpeculation } from "../src/speculation.ts";

test("acceptance is token weighted over requests that reported both counters", () => {
  const s = summarizeSpeculation([
    { speculative: { mode: "mtp", drafted: 100, accepted: 80, rounds: 20 } },
    { speculative: { mode: "mtp", drafted: 10, accepted: 0, rounds: 2 } },
    { speculative: { mode: "mtp", acceptance_rate: 0.9 } },
    { speculative: null },
    {},
  ]);
  assert.equal(s.total, 5);
  assert.equal(s.engaged, 3);
  assert.equal(s.plain, 2);
  assert.equal(s.unattributed, 1);
  const m = s.modes[0];
  assert.equal(m.mode, "mtp");
  assert.equal(m.requests, 3);
  assert.equal(m.counted, 2);
  assert.equal(m.drafted, 110);
  assert.equal(m.accepted, 80);
  assert.ok(Math.abs(m.acceptance! - 80 / 110) < 1e-9);
  assert.equal(m.rounds, 22);
});

test("no drafted tokens means no acceptance figure, never zero", () => {
  const s = summarizeSpeculation([{ speculative: { mode: "ngram" } }]);
  assert.equal(s.modes[0].acceptance, null);
  assert.equal(s.unattributed, 1);
});

import { parseSpecCounters } from "../src/speculation.ts";

test("engine counters keep only what was sent, never a zero for a missing field", () => {
  const rows = parseSpecCounters({
    models: [
      {
        model_id: "a",
        mtp_stats: { accepts: 8, rejects: 2, total_cycles: 10, cooldowns: 1 },
      },
      { model_id: "b", mtp_stats: { accepts: 8 } },
      {
        model_id: "c",
        adaptive_spec: {
          current_k: 4,
          total_draft_tokens: 100,
          total_accepted_tokens: 60,
        },
      },
    ],
  });
  assert.deepEqual(
    rows.map((r) => r.model),
    ["a", "c"],
  );
  assert.equal(rows[0].mtp?.cycles, 10);
  assert.equal(rows[1].adaptive?.accepted, 60);
  assert.deepEqual(parseSpecCounters(null), []);
});

import { specStory } from "../src/speculation.ts";
import { cacheStory, memoryWaitMs, paceStory } from "../src/request-story.ts";

test("one request's speculation: tokens per round, per-depth acceptance, copy share", () => {
  const s = specStory({
    speculative: {
      mode: "dflash",
      drafted: 40,
      accepted: 30,
      rounds: 10,
      acceptance_rate: 0.75,
      copy: { rounds: 4, tokens: 12 },
      per_depth: [
        { drafted: 10, accepted: 9 },
        { drafted: 10, accepted: 8 },
        { drafted: 10, accepted: 7 },
        { drafted: 10, accepted: 6 },
      ],
    },
    reasons: { spec: "adaptive" },
  })!;
  assert.equal(s.acceptedPerRound, 3);
  assert.equal(s.tokensPerRound, 4);
  assert.deepEqual(
    s.depths.map((d) => d.rate),
    [0.9, 0.8, 0.7, 0.6],
  );
  assert.deepEqual(s.copy, { rounds: 4, tokens: 12, roundShare: 0.4 });
  assert.equal(s.reason, "adaptive");
});

test("missing counters stay null, a malformed depth list is dropped whole", () => {
  const s = specStory({
    speculative: { mode: "mtp", per_depth: [{ drafted: 3 }] },
  })!;
  assert.equal(s.tokensPerRound, null);
  assert.equal(s.acceptance, null);
  assert.deepEqual(s.depths, []);
  assert.equal(specStory({ speculative: null }), null);
});

test("depths sum across requests per mode", () => {
  const d = (a: number, n: number) => ({ drafted: n, accepted: a });
  const s = summarizeSpeculation([
    { speculative: { mode: "mtp", per_depth: [d(5, 10), d(2, 10)] } },
    { speculative: { mode: "mtp", per_depth: [d(10, 10)] } },
  ]);
  assert.deepEqual(
    s.modes[0].depths.map((x) => [x.drafted, x.accepted]),
    [
      [20, 15],
      [10, 2],
    ],
  );
});

test("cache story splits cached and prefilled and clamps a hit above the prompt", () => {
  const c = cacheStory({
    id: "a",
    phase: "complete",
    prompt_tokens: 1000,
    cached_tokens: 750,
    cache: { tier: "ssd", reload_ms: 42, device: "P5Plus" },
    reasons: { cache: "hit" },
  })!;
  assert.equal(c.fresh, 250);
  assert.equal(c.hitPercent, 75);
  assert.equal(c.tier, "ssd");
  assert.equal(c.reloadMs, 42);
  assert.equal(
    cacheStory({
      id: "b",
      phase: "complete",
      prompt_tokens: 10,
      cached_tokens: 99,
    })!.fresh,
    0,
  );
  assert.equal(cacheStory({ id: "c", phase: "complete" }), null);
});

test("pace is a mean gap and needs two tokens and both offsets", () => {
  const row = {
    id: "a",
    phase: "complete",
    completion_tokens: 101,
    offsets_ms: { first_token: 500, last_token: 2500 },
  };
  assert.equal(paceStory(row)!.meanGapMs, 20);
  assert.equal(paceStory({ ...row, completion_tokens: 1 }), null);
  assert.equal(paceStory({ ...row, offsets_ms: { first_token: 500 } }), null);
  assert.equal(
    memoryWaitMs({
      id: "a",
      phase: "queued",
      reasons: { queue: { waited_ms: 900 } },
    }),
    900,
  );
});

import { itlStory, turnStages } from "../src/request-story.ts";

test("turn stages come in engine order, totals separate, unknown names last, none for old engines", () => {
  const s = turnStages({
    id: "a",
    phase: "complete",
    turn_stages_ms: {
      total: 90,
      emit: 1,
      lookup: 5,
      add: 20,
      wait_first: 60,
      zzz: 2,
      plan: null,
    },
  })!;
  assert.deepEqual(
    s.rows.map((r) => [r.name, r.inside]),
    [
      ["add", false],
      ["lookup", true],
      ["wait_first", false],
      ["emit", false],
      ["zzz", false],
    ],
  );
  assert.equal(s.totalMs, 90);
  assert.equal(turnStages({ id: "a", phase: "complete" }), null);
  assert.equal(
    turnStages({ id: "a", phase: "complete", turn_stages_ms: null }),
    null,
  );
});

test("itl needs a max; p95 stays optional", () => {
  assert.deepEqual(
    itlStory({
      id: "a",
      phase: "complete",
      itl_ms: { max: 412, p95: 30, n: 200 },
    }),
    { maxMs: 412, p95Ms: 30, n: 200 },
  );
  assert.equal(itlStory({ id: "a", phase: "complete", itl_ms: null }), null);
  assert.equal(itlStory({ id: "a", phase: "complete" }), null);
  assert.equal(
    specStory({ speculative: { mode: "mtp", block_size: 4 } })!.blockSize,
    4,
  );
});
