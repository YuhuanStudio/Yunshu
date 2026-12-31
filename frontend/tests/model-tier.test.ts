import assert from "node:assert/strict";
import test from "node:test";
import {
  engineChips,
  layerLabel,
  drafterKindLabel,
} from "../src/model-chips.ts";
import type { Profile } from "../src/model-profile.ts";
import {
  loadModelMessages,
  setLocale,
  t,
  type Locale,
} from "../src/i18n/index.ts";
import { tierText } from "../src/model-tier.ts";

await loadModelMessages(); // the model pages load them before they are shown

const LOCALES: Locale[] = ["zh-TW", "zh-CN", "en"];

// The Qwen4 card as the backend reports it (first tier, family named, flash_next layer, MTP drafter).
const qwen4: Profile = {
  kind: "text",
  family: "qwen4",
  architecture: "qwen4",
  parameters: null,
  quantBits: 4,
  groupSize: 64,
  contextLength: null,
  weightsBytes: null,
  drafter: {
    kind: "mtp",
    drafter: null,
    reason: null,
    lossless: true,
    blockSize: null,
    mtpHead: true,
  },
  prefixCache: { supported: true, hybrid: true, reason: null },
  support: {
    tier: "first_tier",
    label: "First tier: tuned and measured",
    family: "Qwen4",
  },
  serving: {
    layer: "flash_next",
    drafter: { inUse: true, kind: "mtp" },
    expertStreaming: null,
  },
};

test("tier text names the family when the card gives one", async () => {
  const want: Record<Locale, [string, string, string]> = {
    "zh-TW": [
      "第一梯隊：Qwen4 家族，已調校並實測",
      "Qwen4 調校家族",
      "第一梯隊：已調校並實測",
    ],
    "zh-CN": [
      "第一梯队：Qwen4 家族，已调校并实测",
      "Qwen4 调校家族",
      "第一梯队：已调校并实测",
    ],
    en: [
      "First tier: Qwen4 family, tuned and measured",
      "Tuned Qwen4 family",
      "First tier: tuned and measured",
    ],
  };
  for (const l of LOCALES) {
    await setLocale(l);
    const [withFamily, tunedFamily, withoutFamily] = want[l];
    assert.equal(tierText("first_tier", "x", "Qwen4"), withFamily, l);
    assert.equal(tierText("tuned_family", "x", "Qwen4"), tunedFamily, l);
    assert.equal(tierText("first_tier", "x"), withoutFamily, l);
    assert.equal(tierText("first_tier", "x", null), withoutFamily, l);
  }
  await setLocale("zh-TW");
});

test("generic and unknown tiers keep their own names; an unknown tier shows its label", async () => {
  await setLocale("en");
  assert.equal(tierText("generic_text", "x"), "Generic text path (mlx-lm)");
  assert.equal(
    tierText("generic_vision", "x"),
    "Generic vision-language path (mlx-vlm)",
  );
  assert.equal(tierText("some_future_tier", "Future label"), "Future label");
  assert.equal(tierText("some_future_tier", ""), "some_future_tier");
  await setLocale("zh-TW");
});

test("Qwen4 chips show human labels, never raw ids, and no Qwen3.5 tier text", async () => {
  for (const l of LOCALES) {
    await setLocale(l);
    for (const loaded of [true, false]) {
      const chips = engineChips(qwen4, loaded);
      for (const c of chips) {
        assert.notEqual(c.label, "flash_next", `${l} ${c.key} raw layer id`);
        assert.notEqual(c.label, "mtp", `${l} ${c.key} raw drafter id`);
        assert.doesNotMatch(
          c.label,
          /^[a-z_]+$/,
          `${l} ${c.key} raw id ${c.label}`,
        );
      }
      const tier = chips.find((c) => c.key === "tier");
      assert.ok(tier, `${l} tier chip present`);
      assert.doesNotMatch(
        tier.label,
        /Qwen3\.5/,
        `${l} tier chip ${tier.label}`,
      );
      assert.match(tier.label, /Qwen4/, `${l} tier chip names Qwen4`);
    }
    const loaded = engineChips(qwen4, true);
    assert.equal(
      loaded.find((c) => c.key === "layer")?.label,
      layerLabel("flash_next"),
    );
    assert.equal(
      loaded.find((c) => c.key === "drafter")?.label,
      t("models.detail.facts.drafter", { kind: "MTP" }),
    );
  }
  await setLocale("zh-TW");
});

test("layer and drafter labels fall back to the id only for unknown names", async () => {
  await setLocale("en");
  assert.equal(layerLabel("flash_next"), "Qwen4 layer (Flash-Next)");
  assert.equal(layerLabel("some_new_layer"), "some_new_layer");
  assert.equal(drafterKindLabel("mtp"), "MTP");
  assert.equal(drafterKindLabel("unknown_kind"), "unknown_kind");
  await setLocale("zh-TW");
});
