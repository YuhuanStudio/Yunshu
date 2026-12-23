import { test } from "node:test";
import assert from "node:assert/strict";
import { parseQualityPage, qualityFileErrors } from "../src/quality-api.ts";

test("quality pages preserve valid rows and require a cursor for more", () => {
  assert.deepEqual(
    parseQualityPage({
      data: [{ id: "a" }, {}, null],
      has_more: true,
      last_id: "a",
    }),
    { data: [{ id: "a" }], next: "a" },
  );
  assert.throws(() => parseQualityPage({ data: [], has_more: true }));
  assert.throws(() => parseQualityPage({ data: "bad", has_more: false }));
  assert.equal(parseQualityPage({ data: [], has_more: false }).next, undefined);
});

test("quality reads use the connection key even when an admin key is saved", async () => {
  const { keepMadeKey, forgetAdminKeys } = await import("../src/admin-key.ts");
  const { listQuality } = await import("../src/quality-api.ts");
  const original = globalThis.fetch;
  let authorization = "";
  try {
    keepMadeKey("http://quality.test", {
      key: { scopes: ["admin"] },
      secret: "admin",
    });
    globalThis.fetch = async (_input, init) => {
      authorization = new Headers(init?.headers).get("Authorization") ?? "";
      return new Response(JSON.stringify({ data: [], has_more: false }), {
        status: 200,
      });
    };
    await listQuality(
      { baseUrl: "http://quality.test", token: "caller" },
      "/evals",
    );
    assert.equal(authorization, "Bearer caller");
  } finally {
    globalThis.fetch = original;
    forgetAdminKeys();
  }
});

test("quality upload checks the fields before submission", () => {
  assert.deepEqual(
    qualityFileErrors(
      { data_source_config: { type: "custom" }, testing_criteria: [{}] },
      false,
    ),
    [
      "data_source_config.item_schema",
      "testing_criteria[0].name",
      "testing_criteria[0].type",
    ],
  );
  assert.deepEqual(
    qualityFileErrors(
      {
        data_source: {
          type: "jsonl",
          source: { type: "file_content", content: [] },
        },
      },
      true,
    ),
    [],
  );
  assert.deepEqual(qualityFileErrors({ data_source: { type: "bad" } }, true), [
    "data_source.type",
    "data_source.source",
  ]);
});
