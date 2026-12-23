import assert from "node:assert/strict";
import test from "node:test";
import {
  disabledAfter,
  providerToggles,
  type SearchProviderRow,
} from "../src/search-providers-api.ts";

const row = (id: string) =>
  ({ id, enabled: true, disabled: false }) as unknown as SearchProviderRow;

test("two quick switches both stay off (FE-21)", async () => {
  const saved: (string | null)[] = [];
  const toggle = providerToggles(
    { baseUrl: "http://x", token: "" },
    [row("a"), row("b")],
    (async (
      _c: unknown,
      rows: SearchProviderRow[],
      id: string,
      on: boolean,
    ) => {
      // the first write is slower than the second is made
      await new Promise((r) => setTimeout(r, id === "a" ? 20 : 0));
      saved.push(disabledAfter(rows, id, on));
    }) as never,
  );
  await Promise.all([toggle("a", false), toggle("b", false)]);
  assert.deepEqual(saved, ["a", "a,b"]);
});
