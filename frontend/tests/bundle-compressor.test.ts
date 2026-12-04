import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { gzipLength } from "../scripts/bundle-size.mjs";

// The budget gate must not move with the Node build: the compressor is pinned (pako, level 6).
const fixture = Array.from(
  { length: 200 },
  (_, i) => `export const v${i} = ${i * 7};`,
).join("\n");

test("the pinned compressor gives the same gzip length on every Node", () => {
  assert.equal(fixture.length, 4929);
  assert.equal(gzipLength(fixture), 983);
});

test("the pinned compressor is deterministic across calls", () => {
  assert.equal(gzipLength(fixture), gzipLength(fixture));
});

test("the bundle-size compressor does not use node:zlib", () => {
  const src = readFileSync(
    fileURLToPath(new URL("../scripts/bundle-size.mjs", import.meta.url)),
    "utf8",
  );
  assert.ok(!src.includes("node:zlib"));
  assert.ok(src.includes('from "pako"'));
});
