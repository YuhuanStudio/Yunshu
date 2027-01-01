import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import type { AgentEvent } from "../src/agent/api.ts";
import { parseDiff, replay, parseDiffs } from "../src/agent/view.ts";

const load = (name: string): AgentEvent[] =>
  readFileSync(
    new URL(`../../tests/fixtures/agent/${name}`, import.meta.url),
    "utf8",
  )
    .trim()
    .split("\n")
    .map((l) => JSON.parse(l));

test("a real opencode session folds into one turn: reasoning, text, an edit and a shell command, each asked first", () => {
  const view = replay(load("session_opencode_real.jsonl"));
  assert.equal(view.state, "idle");
  assert.equal(view.turns.length, 1);
  const turn = view.turns[0];
  assert.match(turn.user, /calc\.py has a bug/);
  assert.ok(turn.reasoning.length > 0);
  assert.match(turn.text, /Fixed and verified/);
  assert.deepEqual(
    turn.approvals.map((a) => a.kind),
    ["edit", "shell"],
  );
  assert.ok(turn.approvals.every((a) => a.decision === "once"));
  const edit = turn.tools.find((t) => t.name === "edit");
  assert.equal(edit?.status, "done");
  assert.match(edit?.diff ?? "", /\+\s*return a \+ b/);
  assert.equal(turn.tools.find((t) => t.name === "bash")?.status, "done");
  // rows keep the order they appeared in
  assert.equal(turn.order[0].kind, "tool");
});

test("the same view comes from a real pi session", () => {
  const view = replay(load("session_pi_real.jsonl"));
  assert.equal(view.state, "idle");
  assert.deepEqual(
    view.turns[0].approvals.map((a) => a.kind),
    ["edit", "shell"],
  );
  assert.match(view.turns[0].text, /calc\.add\(2, 3\)/);
});

test("events are applied once and in order; an old seq is ignored", () => {
  const events = load("session_pi_real.jsonl");
  const once = replay(events);
  const twice = replay([...events, ...events]);
  assert.equal(twice.turns[0].text, once.turns[0].text);
});

test("a unified diff becomes timeline lines with counts", () => {
  const d = parseDiff(
    "--- /dev/null\n+++ a.txt\n@@ -0,0 +1,2 @@\n+one\n+two\n",
    "a.txt",
  );
  assert.equal(d.file, "a.txt");
  assert.equal(d.additions, 2);
  assert.deepEqual(
    d.lines.map((l) => [l.tone, l.text]),
    [
      ["add", "one"],
      ["add", "two"],
    ],
  );
});

test("an approval tied to a tool call folds into that call's row; the path is relative to the project", async () => {
  const { relPath, timelineEntries } = await import("../src/agent/timeline.ts");
  const view = replay(load("session_opencode_real.jsonl"));
  const turn = view.turns[0];
  const entries = timelineEntries(
    turn,
    "/Volumes/P5Plus/yunshu-build/sonnet-agent-run/shots-root/calc-demo",
  );
  // no separate approval block: each tool row that needed a decision carries it
  assert.equal(entries.filter((e) => e.kind === "approval").length, 0);
  const rows = entries.filter((e) => e.kind === "tool");
  assert.equal(rows.filter((r) => "approval" in r && r.approval).length, 2);
  assert.equal(relPath("/a/b/calc.py", "/a/b"), "calc.py");
  assert.equal(relPath("/a/b/src/x.py", "/a/b/"), "src/x.py");
  assert.equal(relPath("/elsewhere/dir/x.py", "/a/b"), "dir/x.py");
});

test("an approval the harness does not tie to a call stays a block of its own", async () => {
  const { timelineEntries } = await import("../src/agent/timeline.ts");
  const events = load("session_pi_real.jsonl").map((e) =>
    e.type === "approval" ? { ...e, tool: undefined } : e,
  );
  const entries = timelineEntries(replay(events).turns[0]);
  assert.equal(entries.filter((e) => e.kind === "approval").length, 2);
});

test("a thought is going on only until something else comes: not while the person is asked for permission", () => {
  const seen = (types: string[]) =>
    replay(
      [
        { type: "user", text: "x" },
        ...types.map((type) => ({ type, id: "c1" })),
      ].map((e, i) => ({ ...e, seq: i + 1 }) as never),
    ).turns[0].thinking;
  assert.equal(seen(["reasoning"]), true);
  assert.equal(seen(["reasoning", "tool", "approval"]), false);
  assert.equal(seen(["reasoning", "tool", "reasoning"]), true);
});

test("changed lines resembling diff headers remain in the approval", () => {
  const d = parseDiff(
    "--- old.txt\n+++ old.txt\n@@ -1,2 +1,2 @@\n--- old\n+++ new\n same\n",
  );
  assert.equal(d.file, "old.txt");
  assert.equal(d.additions, 1);
  assert.equal(d.deletions, 1);
  assert.deepEqual(
    d.lines.map((l) => l.text),
    ["-- old", "++ new", " same"],
  );
});

test("an ACP edit of several files keeps each file and its changes together", async () => {
  const { timelineEntries } = await import("../src/agent/timeline.ts");
  const diff =
    "--- /p/first.txt\n+++ /p/first.txt\n@@ -1 +1 @@\n-old one\n+new one\n" +
    "--- /p/second.txt\n+++ /p/second.txt\n@@ -1 +1 @@\n-old two\n+new two\n";
  const turn = replay([
    { type: "user", seq: 1, text: "edit both" },
    { type: "tool", seq: 2, id: "t", name: "edit", diff, file: "/p/first.txt" },
    { type: "approval", seq: 3, id: "a", tool: "t", kind: "edit", diff },
  ] as AgentEvent[]).turns[0];
  const [entry] = timelineEntries(turn, "/p");
  assert.equal(entry.kind, "tool");
  if (entry.kind !== "tool") return;
  assert.deepEqual(
    entry.files?.map((f) => [f.file, f.additions, f.deletions]),
    [
      ["first.txt", 1, 1],
      ["second.txt", 1, 1],
    ],
  );
  assert.deepEqual(
    entry.files?.map((f) => f.lines?.map((l) => l.text)),
    [
      ["old one", "new one"],
      ["old two", "new two"],
    ],
  );
  assert.match(entry.approval?.argsText ?? "", /first.txt/);
  assert.match(entry.approval?.argsText ?? "", /second.txt/);
});

test("a trimmed empty line in a hunk does not swallow the next file", () => {
  const diff =
    "--- a/one.py\n+++ b/one.py\n@@ -1,3 +1,3 @@\n-a\n+b\n\n c\n--- a/two.py\n+++ b/two.py\n@@ -1 +1 @@\n-x\n+y\n";
  assert.deepEqual(
    parseDiffs(diff).map((d) => [d.file, d.additions, d.deletions]),
    [
      ["one.py", 1, 1],
      ["two.py", 1, 1],
    ],
  );
});
