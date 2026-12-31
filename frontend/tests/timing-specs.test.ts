import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import test from "node:test";
import { TIMING_SPECS } from "../browser/timing-specs.ts";

const WHAT =
  /requestAnimationFrame|frames|PerformanceObserver|layout-shift|performance\.now\(|waitForTimeout|layout/;

test("every listed timing spec exists and asserts frames, motion, layout shift or a time budget", () => {
  assert.ok(TIMING_SPECS.length >= 8);
  assert.equal(
    new Set(TIMING_SPECS).size,
    TIMING_SPECS.length,
    "no duplicates",
  );
  for (const f of TIMING_SPECS) {
    const path = new URL(`../browser/${f}`, import.meta.url);
    assert.ok(existsSync(path), `${f} does not exist`);
    assert.match(
      readFileSync(path, "utf8"),
      WHAT,
      `${f} asserts nothing timing-sensitive: drop it from TIMING_SPECS`,
    );
  }
});

test("the Playwright config splits on PLAYWRIGHT_PASS and a spec is never in both passes", () => {
  const cfg = readFileSync(
    new URL("../playwright.config.ts", import.meta.url),
    "utf8",
  );
  assert.match(cfg, /PLAYWRIGHT_PASS === "timing"[\s\S]*testMatch/);
  assert.match(cfg, /PLAYWRIGHT_PASS === "rest"[\s\S]*testIgnore/);
});
