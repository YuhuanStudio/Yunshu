import { test } from "node:test";
import assert from "node:assert/strict";
import { readdirSync, readFileSync, statSync } from "node:fs";
import { join } from "node:path";

// Every lazy import recovers from a rebuilt console (lazy-page.ts: lazyPage / lazyPart). A bare React.lazy would leave
// its part missing in a tab opened on an older build (pickers that never open, 2026-11-29).
function files(dir: string): string[] {
  return readdirSync(dir).flatMap((n) => {
    const p = join(dir, n);
    return statSync(p).isDirectory() ? files(p) : /\.tsx?$/.test(n) ? [p] : [];
  });
}

test("no module but lazy-page.ts calls React.lazy", () => {
  const bad = files(new URL("../src", import.meta.url).pathname).filter((f) => {
    if (f.endsWith("lazy-page.ts")) return false;
    const s = readFileSync(f, "utf8");
    return (
      /import\s*\{[^}]*\blazy\b[^}]*\}\s*from\s*"react"/.test(s) ||
      /React\.lazy\(/.test(s)
    );
  });
  assert.deepEqual(bad, []);
});
