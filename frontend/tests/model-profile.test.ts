import assert from "node:assert/strict";
import { test } from "node:test";
import type { ConfigRow } from "../src/config-view.ts";
import {
  engineOptions,
  parseProfile,
  pruneCoverage,
  streamMode,
} from "../src/model-profile.ts";

const row = (
  name: string,
  value: unknown,
  def: unknown,
  extra = {},
): ConfigRow => ({
  name,
  value,
  default: def,
  source: "default",
  stability: "stable",
  category: "",
  description: "",
  secret: false,
  type: "",
  choices: [],
  applies: "reload",
  minimum: null,
  readOnly: false,
  ...extra,
});

test("the drafter is read as a plan from the card's speculative block", () => {
  const p = parseProfile({
    yunshu: {
      family: "qwen3_5",
      quantization: { bits: 4, group_size: 64 },
      speculative: {
        available: true,
        method: "dflash2",
        drafter: "/m/d",
        reason: "found",
        lossless: true,
        block_size: 6,
        mtp_head: true,
      },
      prefix_cache: { supported: true, hybrid_checkpoints: true },
      memory: { weights_bytes: 100 },
    },
  });
  assert.equal(p?.drafter?.kind, "dflash");
  assert.equal(p?.drafter?.drafter, "/m/d");
  assert.equal(p?.drafter?.lossless, true);
  assert.equal(p?.quantBits, 4);
  assert.equal(p?.prefixCache?.hybrid, true);
  assert.equal(p?.weightsBytes, 100);
});

test("no speculative path reads as none; an absent block stays null, never none", () => {
  const none = parseProfile({
    yunshu: { speculative: { available: false, reason: "no head" } },
  });
  assert.equal(none?.drafter?.kind, "none");
  assert.equal(none?.drafter?.reason, "no head");
  assert.equal(parseProfile({ yunshu: { family: "x" } })?.drafter, null);
});

test("a card without a yunshu block is not a profile", () => {
  assert.equal(parseProfile({ id: "m" }), null);
  assert.equal(parseProfile(null), null);
});

test("quality-changing options are flagged active only off their lossless default", () => {
  const rows = [
    row("YUNSHU_KV_PRECISION", "bf16", "bf16", { choices: ["bf16", "int8"] }),
    row("YUNSHU_KV_QUANT_BITS", "8", "off"),
    row("YUNSHU_ESTREAM_RESIDENT", 0.5, -1),
    row("YUNSHU_ESTREAM_PRUNE_COVERAGE", 0, 0),
    row("YUNSHU_UNRELATED", 1, 1),
  ];
  const o = Object.fromEntries(engineOptions(rows).map((x) => [x.name, x]));
  assert.equal(Object.keys(o).length, 4);
  assert.equal(o.YUNSHU_KV_PRECISION.active, false);
  assert.equal(o.YUNSHU_KV_PRECISION.qualityChanging, true);
  assert.equal(o.YUNSHU_KV_QUANT_BITS.active, true);
  // streaming share is lossless: moving it never makes the page claim a quality change
  assert.equal(o.YUNSHU_ESTREAM_RESIDENT.qualityChanging, false);
  assert.equal(o.YUNSHU_ESTREAM_RESIDENT.active, false);
  assert.equal(o.YUNSHU_ESTREAM_PRUNE_COVERAGE.active, false);
});

test("stream mode and prune coverage read the registry's sentinel values", () => {
  assert.deepEqual(streamMode(-1), { mode: "auto" });
  assert.deepEqual(streamMode(0), { mode: "never" });
  assert.deepEqual(streamMode(0.25), { mode: "share", share: 0.25 });
  assert.equal(streamMode(null), null);
  assert.equal(pruneCoverage(0), null);
  assert.equal(pruneCoverage(0.97), 0.97);
});

test("the card's support tier and a loaded engine's serving facts reach the profile", () => {
  const loaded = parseProfile({
    yunshu: {
      support: { tier: "first_tier", label: "First tier" },
      serving: {
        layer: "qwen35",
        drafter: { in_use: true, kind: "dflash" },
        expert_streaming: { active: true, resident_share: 0.25, resident_experts: 21 },
      },
    },
  });
  assert.equal(loaded?.support?.tier, "first_tier");
  assert.equal(loaded?.serving?.layer, "qwen35");
  assert.deepEqual(loaded?.serving?.drafter, { inUse: true, kind: "dflash" });
  assert.equal(loaded?.serving?.expertStreaming?.residentShare, 0.25);
  // an unloaded model has no serving block: null, never an invented layer
  const idle = parseProfile({ yunshu: { support: { tier: "generic_text", label: "x" }, serving: {} } });
  assert.equal(idle?.serving, null);
  assert.equal(idle?.support?.tier, "generic_text");
  // a server that does not report support
  assert.equal(parseProfile({ yunshu: { kind: "chat" } })?.support, null);
});
