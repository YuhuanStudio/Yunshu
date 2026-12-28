// Lists the browser tests that failed, and those that failed first and passed on retry, as GitHub annotations
// and in the job summary: a retry never hides an unstable test, and a red run says why without its log. Exits 0: the test run itself decides pass/fail.
import { appendFileSync, existsSync, readFileSync } from "node:fs";

const file = process.argv[2] ?? "playwright-report.json";
if (!existsSync(file)) {
  console.log(`report-flaky: no ${file}`);
  process.exit(0);
}
const flaky = [];
const failed = [];
const walk = (suite, path) => {
  for (const s of suite.suites ?? []) walk(s, [...path, s.title]);
  for (const spec of suite.specs ?? [])
    for (const t of spec.tests ?? [])
      if (t.status === "flaky" || t.status === "unexpected") {
        const first = t.results.find((r) => r.status !== "passed");
        const msg = (first?.error?.message ?? "").split("\n")[0];
        (t.status === "flaky" ? flaky : failed).push({ name: `[${t.projectName}] ${spec.file}:${spec.line} › ${spec.title}`, msg });
      }
};
walk(JSON.parse(readFileSync(file, "utf8")), []);
for (const f of failed) console.log(`::error title=failed browser test::${f.name} -- ${f.msg}`);
for (const f of flaky) console.log(`::warning title=flaky browser test::${f.name} -- ${f.msg}`);
console.log(`report-flaky: ${failed.length} failed, ${flaky.length} flaky`);
if (process.env.GITHUB_STEP_SUMMARY && failed.length + flaky.length)
  appendFileSync(
    process.env.GITHUB_STEP_SUMMARY,
    [
      ["Failed browser tests", failed],
      ["Flaky browser tests (passed only on retry)", flaky],
    ]
      .filter(([, list]) => list.length)
      .map(([title, list]) => `### ${title}\n\n${list.map((f) => `- ${f.name}: ${f.msg}`).join("\n")}\n`)
      .join("\n"),
  );
