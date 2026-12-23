import assert from "node:assert/strict";
import { test } from "node:test";
import {
  budgetForRoute,
  ENTRY_BUDGET_KB,
  closure,
  dynamicImports,
  staticImports,
} from "../scripts/bundle-size.mjs";

test("static and dynamic imports are told apart in minified output", () => {
  const code =
    'import{a as e}from"./a-1.js";import"./b-2.js";export{x}from"./c-3.js";const L=()=>import(`./Route-9.js`).then(m=>m);';
  assert.deepEqual(staticImports(code).sort(), ["a-1.js", "b-2.js", "c-3.js"]);
  assert.deepEqual(dynamicImports(code), ["Route-9.js"]);
});

test("the closure follows static edges only and survives cycles", () => {
  const files = {
    "e.js": 'import"./a.js";x=()=>import("./lazy.js")',
    "a.js": 'import{b}from"./b.js";',
    "b.js": 'import{a}from"./a.js";',
    "lazy.js": "",
  };
  assert.deepEqual([...closure(files, "e.js")].sort(), [
    "a.js",
    "b.js",
    "e.js",
  ]);
});

// A docs dependency must never silently relax the dashboard or shared entry.
test("only deferred docs routes have the Fumadocs size allowance", () => {
  assert.equal(ENTRY_BUDGET_KB, 281); // SPEC-55: +2 KB (feat/chat-sources merge, console components in YunUI); 273 + 4 KB YunUI MediaGallery (SPEC-43) + 1 KB YunUI chat composition (SPEC-48, 12-15)
  for (const name of ["Dashboard", "Requests", "orama", "data"])
    assert.equal(budgetForRoute(name), 318); // temporary: ThemeToggle (309), MediaGallery (313), YunUI main pin (314), chat composition (316); back to 305 with YunUI's per-module output
  assert.equal(budgetForRoute("Playground"), 342); // +2 KB several files / history library (335.4 KB, 12-18); +3 KB edit / versions / files (334.2 KB, 12-18); +2 KB AgentReply JsonView / confidence / AgentCompare (331.1 KB, 12-18); the whole YunUI chat composition (SPEC-48, 326.2 KB on 12-15) and AgentChat (measured 329.3 KB on 12-17)
  assert.equal(budgetForRoute("Docs"), 340); // fumadocs layout replaces the hand-written sidebar/TOC: 328 KB (2026-10-28)
  assert.equal(budgetForRoute("ApiReference"), 650);
});
