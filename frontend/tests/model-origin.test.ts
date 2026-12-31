import assert from "node:assert/strict";
import { test } from "node:test";
import {
  hubParameters,
  originalsIntroduction,
  parseHubFacts,
} from "../src/model-origin.ts";

const answer = {
  known: true,
  repository: { repo: "mlx-community/A-4bit", author: "mlx-community" },
  build: {
    kind: "quantized",
    by: "mlx-community",
    date: "2026-03-04T00:00:00.000Z",
    tool: { name: "mlx-vlm", version: "0.4.3" },
  },
  finetuned_from: ["org/base", "not a repository"],
  upstream: {
    repo: "Org/A",
    author: "Org",
    description: "A is a model.",
    license: "other",
    license_link: "LICENSE",
  },
};

test("links are web addresses of the Hub or of the card", () => {
  const facts = parseHubFacts(answer)!;
  assert.equal(facts.upstream.url, "https://huggingface.co/Org/A");
  assert.equal(
    facts.upstream.licenseUrl,
    "https://huggingface.co/Org/A/blob/main/LICENSE",
  );
  assert.deepEqual(facts.finetunedFrom, ["org/base"]);
  assert.equal(facts.build?.date, Date.parse("2026-03-04T00:00:00.000Z"));
  const hostile = parseHubFacts({
    ...answer,
    upstream: { ...answer.upstream, license_link: "javascript:alert(1)" },
  })!;
  assert.equal(hostile.upstream.licenseUrl, null);
});

test("nothing is shown for what is not known", () => {
  assert.equal(parseHubFacts({ known: false }), null);
  assert.equal(parseHubFacts({}), null);
  assert.equal(parseHubFacts({ known: true, upstream: { repo: "x" } }), null);
});

test("an introduction is the original's only when the folder is a copy", () => {
  const facts = parseHubFacts(answer)!;
  assert.equal(originalsIntroduction(facts, "A is a model."), "Org/A");
  assert.equal(originalsIntroduction(facts, "The card's own words."), null);
  const own = parseHubFacts({ ...answer, repository: answer.upstream })!;
  assert.equal(originalsIntroduction(own, "A is a model."), null);
});

test("the Hub's parameter count is shown only where it says something else", () => {
  assert.equal(hubParameters(36.5e9, 36.3e9, true), null);
  assert.deepEqual(hubParameters(56.8e9, 36.3e9, true), {
    count: 56.8e9,
    withTables: true,
  });
  assert.equal(hubParameters(7e9, 16e9, false)?.withTables, false);
  assert.equal(hubParameters(8e9, null, false)?.count, 8e9);
});
