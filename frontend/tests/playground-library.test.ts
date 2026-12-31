import {
  THINKING,
  THINKING_SWITCH,
  thinkingFields,
  thinkingIn,
} from "../src/playground-library.ts";
import assert from "node:assert/strict";
import { test } from "node:test";
import {
  branchEntry,
  conversationExport,
  conversationMarkdown,
  deleteHistory,
  deletePreset,
  exportLibrary,
  mergeLibraries,
  parseExport,
  renameHistory,
  savePreset,
  undoImport,
  updatePreset,
} from "../src/playground-transfer.ts";
import {
  MAX_HISTORY,
  diffLibrary,
  parseLibraryData,
  parseLibrary,
  sentHistory,
  titleOf,
  upsertHistory,
  type HistoryEntry,
  type Preset,
} from "../src/playground-library.ts";

const preset = (id: string, name = id): Preset => ({
  id,
  name,
  system: "",
  temperature: 0.7,
  maxTokens: 512,
  thinking: "auto",
  format: "text",
  model: "",
});
const entry = (id: string, at = 1): HistoryEntry => ({
  id,
  at,
  title: id,
  model: "m",
  messages: [{ role: "user", content: "hi" }],
});

test("unreadable storage is an empty library, bad rows are dropped, values are clamped", () => {
  assert.deepEqual(parseLibrary("{not json"), { presets: [], history: [] });
  assert.deepEqual(parseLibrary(null), { presets: [], history: [] });
  const lib = parseLibrary(
    JSON.stringify({
      presets: [
        { ...preset("a"), temperature: 99, maxTokens: -5, thinking: "weird" },
        { id: "x", name: "   " },
        7,
      ],
      history: [
        { id: "h", at: 1, messages: [{ role: "system", content: "no" }] },
      ],
    }),
  );
  assert.equal(lib.presets.length, 1);
  assert.equal(lib.presets[0].temperature, 2);
  assert.equal(lib.presets[0].maxTokens, 1);
  assert.equal(lib.presets[0].thinking, "auto");
  assert.equal(lib.history.length, 0);
});

test("saving a preset replaces the same id and puts it first; delete removes it", () => {
  let list = savePreset([], preset("a"));
  list = savePreset(list, preset("b"));
  list = savePreset(list, { ...preset("a"), name: "renamed" });
  assert.deepEqual(
    list.map((p) => p.id),
    ["a", "b"],
  );
  assert.equal(list[0].name, "renamed");
  assert.deepEqual(
    deletePreset(list, "a").map((p) => p.id),
    ["b"],
  );
});

test("history upserts by id, newest first, capped; an emptied conversation leaves the list", () => {
  let h: HistoryEntry[] = [];
  for (let i = 0; i < MAX_HISTORY + 5; i++)
    h = upsertHistory(h, entry(`c${i}`, i));
  assert.equal(h.length, MAX_HISTORY);
  assert.equal(h[0].id, `c${MAX_HISTORY + 4}`);
  h = upsertHistory(h, {
    ...entry("c10"),
    messages: [{ role: "user", content: "again" }],
  });
  assert.equal(h[0].id, "c10");
  assert.equal(h.filter((x) => x.id === "c10").length, 1);
  assert.equal(
    upsertHistory(h, { ...entry("c10"), messages: [] }).some(
      (x) => x.id === "c10",
    ),
    false,
  );
  assert.equal(
    deleteHistory(h, "c10").some((x) => x.id === "c10"),
    false,
  );
});

test("the title is the first user line, one line, shortened", () => {
  assert.equal(titleOf([{ role: "user", content: "  a\n\n b  " }]), "a b");
  assert.equal(
    titleOf([{ role: "user", content: "x".repeat(100) }]).length,
    60,
  );
  assert.equal(titleOf([]), "");
});

test("export round-trips through a schema check; another schema or kind is refused", () => {
  const lib = { presets: [preset("p")], history: [entry("h", 5)] };
  const round = parseExport(JSON.parse(JSON.stringify(exportLibrary(lib, 0))));
  assert.equal(round?.presets[0].id, "p");
  assert.equal(round?.history[0].id, "h");
  assert.equal(parseExport({ ...exportLibrary(lib), schema: 2 }), null);
  assert.equal(parseExport({ ...exportLibrary(lib), kind: "other" }), null);
  assert.equal(parseExport("nope"), null);
});

test("import merges by id with the imported copy winning, newest history first, within the caps", () => {
  const current = { presets: [preset("a", "old")], history: [entry("h1", 1)] };
  const imported = {
    presets: [preset("a", "new"), preset("b")],
    history: [entry("h2", 9)],
  };
  const merged = mergeLibraries(current, imported);
  assert.deepEqual(
    merged.presets.map((p) => p.name),
    ["new", "b"],
  );
  assert.deepEqual(
    merged.history.map((h) => h.id),
    ["h2", "h1"],
  );
});

test("a branch keeps the exchange up to the chosen point and gets its own id", () => {
  const e: HistoryEntry = {
    ...entry("h"),
    messages: [
      { role: "user", content: "1" },
      { role: "assistant", content: "a" },
      { role: "user", content: "2" },
      { role: "assistant", content: "b" },
    ],
  };
  const b = branchEntry(e, 3);
  assert.equal(b.messages.length, 2);
  assert.notEqual(b.id, e.id);
  assert.equal(e.messages.length, 4);
  assert.equal(branchEntry(e, 99).messages.length, 4);
});

test("renaming a preset trims, caps and never blanks the name", () => {
  const out = updatePreset([preset("a", "x")], "a", { name: "  " });
  assert.equal(out[0].name, "x");
  assert.equal(
    updatePreset([preset("a")], "a", { name: " Hi " })[0].name,
    "Hi",
  );
});

const fullEntry = (over: Partial<HistoryEntry> = {}): HistoryEntry => ({
  id: "c1",
  title: "Release notes",
  at: Date.UTC(2026, 11, 18),
  model: "Qwen3.8-27B",
  messages: [
    { id: "u1", role: "user", content: "Summarise the notes" },
    { id: "a1", role: "assistant", content: "Here is a summary." },
  ],
  ...over,
});

test("rename marks the title as typed so the next save keeps it", () => {
  const [renamed] = renameHistory([fullEntry()], "c1", "My title");
  assert.equal(renamed.title, "My title");
  assert.equal(renamed.custom, true);
});

test("a stored conversation keeps ids and versions; broken versions are dropped", () => {
  const withBranches = fullEntry({
    branches: {
      u1: {
        at: 1,
        list: [
          [{ id: "a1", role: "assistant", content: "one" }],
          [{ id: "a2", role: "assistant", content: "two" }],
        ],
      },
    },
  });
  const [back] = parseLibrary(
    JSON.stringify({ presets: [], history: [withBranches] }),
  ).history;
  assert.equal(back.messages[0].id, "u1");
  assert.equal(back.branches?.u1.at, 1);
  assert.equal(back.branches?.u1.list.length, 2);
  const bad = {
    ...withBranches,
    branches: { u1: { at: 5, list: [[], []] }, x: { at: 0, list: [] } },
  };
  assert.equal(
    parseLibrary(JSON.stringify({ history: [bad] })).history[0].branches,
    undefined,
  );
});

test("Markdown export has a heading and one section per turn", () => {
  const md = conversationMarkdown(fullEntry(), {
    you: "You",
    assistant: "Qwen3.8-27B",
  });
  assert.match(md, /^# Release notes/);
  assert.match(md, /Model: Qwen3.8-27B/);
  assert.match(md, /## You\n\nSummarise the notes/);
  assert.match(md, /## Qwen3.8-27B\n\nHere is a summary\./);
});

test("a single-conversation export imports back; another schema is refused", () => {
  const file = conversationExport(fullEntry(), 0);
  assert.equal(file.kind, "yunshu.conversation");
  const lib = parseExport(JSON.parse(JSON.stringify(file)));
  assert.equal(lib?.history[0].id, "c1");
  assert.equal(parseExport({ ...file, schema: 99 }), null);
});

test("a saved conversation is never cut: long replies, many turns, attachments and settings survive", () => {
  const messages = Array.from({ length: 80 }, (_, i) => ({
    id: `m${i}`,
    role: (i % 2 ? "assistant" : "user") as "user" | "assistant",
    content: i === 1 ? "x".repeat(25_000) : `message ${i}`,
    ...(i === 0
      ? {
          files: [
            { kind: "doc" as const, name: "a.txt", url: "data:text/plain,hi" },
          ],
        }
      : {}),
  }));
  const settings = {
    system: "be brief",
    temperature: 0.2,
    maxTokens: null,
    thinking: "off" as const,
    format: "text" as const,
  };
  const stored = upsertHistory([], {
    id: "c",
    at: 1,
    model: "m",
    messages,
    settings,
  });
  const back = parseLibraryData({ history: stored }).history[0];
  assert.equal(back.messages.length, 80);
  assert.equal(back.title, "message 0");
  assert.equal(back.messages[1].content.length, 25_000);
  assert.equal(back.messages[0].files?.[0].url, "data:text/plain,hi");
  assert.deepEqual(back.settings, settings);
});

test("a tab's changes name only what it touched; undoing an import keeps later work", () => {
  const entry = (id: string, at: number) => ({
    id,
    title: id,
    at,
    model: "m",
    messages: [{ role: "user" as const, content: id }],
  });
  const a = entry("a", 1),
    b = entry("b", 2);
  const before = { presets: [], history: [a] };
  assert.deepEqual(diffLibrary(before, { presets: [], history: [b, a] }), {
    putHistory: [b],
    deleteHistory: [],
    putPresets: [],
    deletePresets: [],
  });
  const imported = { presets: [], history: [entry("a", 5), entry("imp", 4)] };
  const merged = mergeLibraries(before, imported);
  const later = { presets: [], history: [entry("new", 9), ...merged.history] };
  assert.deepEqual(
    undoImport(later, before, merged).history.map((h) => [h.id, h.at]),
    [
      ["new", 9],
      ["a", 1],
    ],
  );
});

test("a stopped reply is sent on; a prompt that got nothing is not sent twice", () => {
  const m = (role: string, content: string, incomplete = false) => ({
    role,
    content,
    incomplete,
  });
  const partial = [m("user", "a"), m("assistant", "half", true)];
  assert.deepEqual(sentHistory([...partial, m("user", "go on")]), [
    ...partial,
    m("user", "go on"),
  ]);
  // a question that got no reply is kept, with its attachment, in one user turn
  assert.deepEqual(
    sentHistory([
      { ...m("user", "read this"), files: ["doc"] },
      m("assistant", "", true),
      m("user", "try again"),
    ]),
    [{ ...m("user", "read this\n\ntry again"), files: ["doc"] }],
  );
});

test("undoing an import keeps turns added after it, and an older copy is not imported over a newer one", () => {
  const entry = (at: number, content: string) => ({
    id: "a",
    title: "a",
    at,
    model: "m",
    messages: [{ role: "user" as const, content }],
  });
  const lib = (e: ReturnType<typeof entry>) => ({ presets: [], history: [e] });
  const before = lib(entry(1, "old"));
  const merged = mergeLibraries(before, lib(entry(2, "imported")));
  const continued = lib(entry(3, "continued"));
  assert.equal(
    undoImport(continued, before, merged).history[0].messages[0].content,
    "continued",
  );
  assert.equal(
    mergeLibraries(lib(entry(5, "newer")), lib(entry(2, "imported"))).history[0]
      .messages[0].content,
    "newer",
  );
});

test("undoing an import brings back what the limit pushed out", () => {
  const preset = (id: string) => ({
    id,
    name: id,
    system: "",
    temperature: 0.7,
    maxTokens: null,
    thinking: "auto" as const,
    format: "text" as const,
    model: "",
  });
  const own = Array.from({ length: 28 }, (_, i) => preset(`own${i}`));
  const before = { presets: own, history: [] };
  const merged = mergeLibraries(before, {
    presets: [1, 2, 3, 4, 5].map((i) => preset(`new${i}`)),
    history: [],
  });
  assert.equal(merged.presets.length, 30);
  assert.deepEqual(
    undoImport(merged, before, merged)
      .presets.map((p) => p.id)
      .sort(),
    own.map((p) => p.id).sort(),
  );
});

test("a model with a switch for thinking is never sent an effort it ignores", () => {
  // MiniCPM-o 5.5 (12-31): "high" was sent as an effort, and the model answered without a thought
  assert.deepEqual(thinkingFields("high", THINKING_SWITCH), {
    enable_thinking: true,
  });
  assert.deepEqual(thinkingFields("off", THINKING_SWITCH), {
    enable_thinking: false,
  });
  assert.deepEqual(thinkingFields("auto", THINKING_SWITCH), {});
  assert.deepEqual(thinkingFields("high"), { reasoning_effort: "high" });
  assert.deepEqual(thinkingFields("high", []), {});
  assert.equal(thinkingIn("on", THINKING), "medium");
  assert.equal(thinkingIn("low", THINKING_SWITCH), "on");
});

test("a saved thinking switch follows the selected model's available choices", () => {
  assert.deepEqual(thinkingFields("on", []), {});
  assert.deepEqual(thinkingFields("on", THINKING), {
    reasoning_effort: "medium",
  });
  assert.deepEqual(thinkingFields("on", THINKING_SWITCH), {
    enable_thinking: true,
  });
});
