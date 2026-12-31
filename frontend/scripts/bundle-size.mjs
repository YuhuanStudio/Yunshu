// Per-route first-load size: the entry's static closure plus the route chunk's static closure,
// gzip-measured. Usage: node scripts/bundle-size.mjs <distDir> [--check]
// The budget (gzip KB per route) is checked with --check; `pnpm test` runs this on a fresh build.
import { readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { gzip } from "pako";

// Pinned compressor: Node's zlib builds differ by ~0.7 KB on the same bytes, so the size
// must not depend on the Node version. pako (pinned devDependency) at level 6, the level
// whose output is byte-identical to Node 22's zlib (the CI runtime) on every route.
export function gzipLength(text) {
  return gzip(new TextEncoder().encode(text), {
    level: 6,
    memLevel: 8,
    windowBits: 15,
    strategy: 0,
  }).length;
}

/** The goal for a route's first load (gzip KB); not met yet: the shared shell (React, YunUI, Radix) is ~250 KB. */
export const TARGET_KB = 250;
/** The regression guard `pnpm test` enforces today (gzip KB first load per route, and for the shared entry). */
// Measured with YunUI 0.3.0 (a chunk per component): entry 233.5 KB, the largest route (Settings) 314.1 KB. The entry's room
// for the shared parts that used to come in one library file is given back (281 -> 240).
export const BUDGET_KB = 318;
export const ENTRY_BUDGET_KB = 240;
// Playground: the whole YunUI chat composition (measured 326.2 KB on 12-15, user: 「playground直接整個都用yunui那邊的chat介面」).
// +2 KB (2026-12-17): YunUI's AgentChat / AgentReply / ChatSources replace the console's own chat layout (measured 329.3 KB, vendor fc6e72f).
// +2 KB (2026-12-18): AgentReply's JsonView / token confidence and AgentCompare replace the console's compare grid and confidence panel (measured 331.1 KB, vendor 60bac22).
// +3 KB (2026-12-18): edit and resend, version switcher, paste and drop (YunUI MessageEditor / MessageVersions / ChatComposer files) and the Playground's version state (measured 334.2 KB, vendor f87e737).
// +2 KB (2026-12-18): several files per prompt, history search / rename / export and the version restore (measured 335.4 KB, vendor f87e737).
// 342 since 12-23: stored chats, defaults per model and the wait after a memory refusal.
// 343 since YunUI 0.3.0: its file, confirm and capability words in the console's languages (measured 342.3 KB).
export const PLAYGROUND_BUDGET_KB = 343;
// The agent page: the pictures and files of a message are drawn as tiles (measured 318.8 KB, 2027-01-01).
export const AGENT_BUDGET_KB = 320;
// Fumadocs and the OpenAPI playground are only loaded inside Docs. The shell
// and all other routes retain their existing budgets. Docs carries fumadocs' own layout
// (sidebar drawer, page tree, table of contents, footer; 328 KB measured 2026-10-28)
// instead of the hand-written copies of them.
export const DOCS_BUDGET_KB = Object.freeze({ ApiReference: 650, Docs: 340 });
export const budgetForRoute = (name) =>
  DOCS_BUDGET_KB[name] ??
  (name === "Playground"
    ? PLAYGROUND_BUDGET_KB
    : name === "Agent"
      ? AGENT_BUDGET_KB
      : BUDGET_KB);

/** Static `import ... from "./x.js"` and `import "./x.js"` edges of one chunk (dynamic imports excluded). */
export function staticImports(code) {
  const out = new Set();
  for (const m of code.matchAll(
    /(?:^|[;\n}])\s*(?:import|export)\s*(?:[^'"`()]*?from\s*)?["'`](\.\/[^"'`]+\.js)["'`]/g,
  ))
    out.add(m[1].slice(2));
  return [...out];
}
export function dynamicImports(code) {
  const out = new Set();
  for (const m of code.matchAll(/import\(\s*["'`]\.\/([^"'`]+\.js)["'`]\s*\)/g))
    out.add(m[1]);
  return [...out];
}
export function closure(files, start) {
  const seen = new Set();
  const walk = (f) => {
    if (seen.has(f) || !(f in files)) return;
    seen.add(f);
    for (const d of staticImports(files[f])) walk(d);
  };
  walk(start);
  return seen;
}
export function routeSizes(dist) {
  const dir = join(dist, "assets");
  const files = Object.fromEntries(
    readdirSync(dir)
      .filter((n) => n.endsWith(".js"))
      .map((n) => [n, readFileSync(join(dir, n), "utf8")]),
  );
  const gz = (names) =>
    [...names].reduce((n, f) => n + gzipLength(files[f]), 0);
  const entry = Object.keys(files).find((n) => /^index-/.test(n));
  const base = closure(files, entry);
  const routes = {};
  for (const target of dynamicImports(files[entry])) {
    const name = target.replace(/-[A-Za-z0-9_-]{8}\.js$/, "");
    const all = new Set([...base, ...closure(files, target)]);
    routes[name] = gz(all);
    if (name === "Docs")
      for (const child of dynamicImports(files[target])) {
        if (!/^ApiReference-/.test(child)) continue;
        routes.ApiReference = gz(new Set([...all, ...closure(files, child)]));
      }
  }
  return { entry: gz(base), routes };
}
export function report(dist) {
  const { entry, routes } = routeSizes(dist);
  const kb = (n) => (n / 1024).toFixed(1);
  const lines = [
    `entry ${kb(entry)} KB gzip (budget ${ENTRY_BUDGET_KB}, target ${TARGET_KB})`,
  ];
  const problems = [];
  if (entry / 1024 > ENTRY_BUDGET_KB)
    problems.push(`entry ${kb(entry)} KB > ${ENTRY_BUDGET_KB} KB`);
  for (const [r, n] of Object.entries(routes).sort((a, b) => b[1] - a[1])) {
    const budget = budgetForRoute(r);
    const mark =
      n / 1024 > budget
        ? "OVER "
        : n / 1024 > TARGET_KB
          ? "above target "
          : "ok ";
    lines.push(
      `${mark}${r.padEnd(14)} ${kb(n)} KB gzip first load (budget ${budget})`,
    );
    if (n / 1024 > budget) problems.push(`${r} ${kb(n)} KB > ${budget} KB`);
  }
  if (!Object.keys(routes).length)
    problems.push(
      "no lazy routes found in the entry chunk (parser out of date?)",
    );
  return { lines, problems };
}
if (
  process.argv[1] &&
  process.argv[1].endsWith("bundle-size.mjs") &&
  process.argv[2]
) {
  const { lines, problems } = report(process.argv[2]);
  console.log(lines.join("\n"));
  if (problems.length && process.argv.includes("--check")) {
    console.error(problems.join("\n"));
    process.exit(1);
  }
}
