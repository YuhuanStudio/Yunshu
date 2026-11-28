import assert from "node:assert/strict";
import test from "node:test";
import {
  COMPARE_MAX,
  parsePinned,
  sortModels,
  toggleCompare,
} from "../src/model-library.ts";

const m = (id: string, size_gb?: number) => ({ id, size_gb });
const label = (id: string) => id.split("/").at(-1) ?? id;

test("default keeps the engine order", () => {
  const rows = [m("b"), m("a"), m("c")];
  assert.deepEqual(
    sortModels(rows, "default", new Set(), label).map((x) => x.id),
    ["b", "a", "c"],
  );
});

test("pinned models come first in every order, then the chosen order", () => {
  const rows = [m("org/zeta", 1), m("org/alpha", 9), m("org/mid", 5)];
  assert.deepEqual(
    sortModels(rows, "name", new Set(["org/zeta"]), label).map((x) => x.id),
    ["org/zeta", "org/alpha", "org/mid"],
  );
  assert.deepEqual(
    sortModels(rows, "size", new Set(["org/mid"]), label).map((x) => x.id),
    ["org/mid", "org/alpha", "org/zeta"],
  );
});

test("size puts unknown sizes last and ties keep the engine order", () => {
  const rows = [m("x"), m("y", 2), m("z", 2), m("w", 8)];
  assert.deepEqual(
    sortModels(rows, "size", new Set(), label).map((x) => x.id),
    ["w", "y", "z", "x"],
  );
});

test("name sorts by display label with numbers in order", () => {
  const rows = [m("Qwen3-10B"), m("Qwen3-2B"), m("gemma")];
  assert.deepEqual(
    sortModels(rows, "name", new Set(), label).map((x) => x.id),
    ["gemma", "Qwen3-2B", "Qwen3-10B"],
  );
});

test("comparison ticks toggle and the oldest drops past the cap", () => {
  let ids: string[] = [];
  for (const id of ["a", "b", "c", "d", "e"]) ids = toggleCompare(ids, id);
  assert.equal(ids.length, COMPARE_MAX);
  assert.deepEqual(ids, ["b", "c", "d", "e"]);
  assert.deepEqual(toggleCompare(ids, "c"), ["b", "d", "e"]);
});

test("a damaged pin list reads as none", () => {
  assert.equal(parsePinned("{oops").size, 0);
  assert.equal(parsePinned(null).size, 0);
  assert.deepEqual([...parsePinned('["a",3,"b"]')], ["a", "b"]);
});
