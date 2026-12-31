import assert from "node:assert/strict";
import { test } from "node:test";
import {
  addVersion,
  dropOldest,
  keepVersion,
  makeRoom,
  MAX_VERSIONS,
  VERSION_GAP,
  versionOf,
  versionsOf,
} from "../src/noteHistory.ts";
import { quickFind } from "../src/noteFind.ts";
import { neighbourhood } from "../src/noteLayout.ts";
import { asType, propsOf, type NoteProperty } from "../src/noteProps.ts";
import {
  fromMarkdownFile,
  linkNotes,
  linkTarget,
  toggleTask,
  toMarkdownFile,
} from "../src/noteText.ts";

const at = (body: string, time: number) =>
  versionOf({ title: "T", body, tags: [] }, time);

/** A browser store that refuses more than `room` characters. */
function store(room = Infinity) {
  const kept = new Map<string, string>();
  return {
    getItem: (k: string) => kept.get(k) ?? null,
    setItem: (k: string, v: string) => {
      if (v.length > room) throw new Error("full");
      kept.set(k, v);
    },
    removeItem: (k: string) => void kept.delete(k),
  };
}

test("properties: old and damaged notes still read", () => {
  assert.deepEqual(propsOf({}), []);
  const good = { id: "a", name: "n", type: "text", value: "v" };
  assert.deepEqual(propsOf({ properties: [good, { id: "b" }, null] }), [good]);
});

test("properties: front matter goes out and comes back", () => {
  const props: NoteProperty[] = [
    { id: "p0", name: "Owner", type: "text", value: "Lin: the first" },
    { id: "p1", name: "Cups", type: "number", value: "120" },
    { id: "p2", name: "Opening", type: "date", value: "2027-01-15" },
    { id: "p3", name: "Done", type: "checkbox", value: true },
    { id: "p4", name: "With", type: "list", value: ["a, b", "c"] },
    { id: "p5", name: "Code", type: "text", value: "007" },
  ];
  const back = fromMarkdownFile(toMarkdownFile(["x"], "Body", props));
  assert.deepEqual(back, { tags: ["x"], properties: props, body: "Body" });
});

test("front matter this cannot read stays in the text", () => {
  const text = "---\nmap:\n  a: 1\n---\n\nBody";
  assert.deepEqual(fromMarkdownFile(text), {
    tags: [],
    properties: [],
    body: text,
  });
});

test("a type change keeps what still means something", () => {
  const p: NoteProperty = { id: "a", name: "n", type: "text", value: "3" };
  assert.equal(asType(p, "number").value, "3");
  assert.equal(asType(p, "date").value, "");
  assert.deepEqual(asType(p, "list").value, ["3"]);
});

test("versions: new content only, five minutes apart, thirty at most", () => {
  let list = addVersion([], at("one", 0), VERSION_GAP);
  assert.equal(addVersion(list, at("one ", VERSION_GAP), VERSION_GAP), list);
  assert.equal(addVersion(list, at("two", 1000), VERSION_GAP), list);
  assert.equal(addVersion(list, at("two", 1000)).length, 2);
  for (let i = 1; i <= 40; i++)
    list = addVersion(list, at(`v${i}`, i * VERSION_GAP), VERSION_GAP);
  assert.equal(list.length, MAX_VERSIONS);
  assert.equal(list.at(-1)!.body, "v40");
});

test("versions: the oldest go first when storage is full", () => {
  const all = { a: [at("1", 1), at("3", 3)], b: [at("2", 2), at("4", 4)] };
  assert.deepEqual(
    Object.values(dropOldest(all))
      .flat()
      .map((v) => v.body),
    ["3", "2", "4"],
  );
  const small = store(400);
  for (let i = 0; i < 10; i++) keepVersion("n", at(`text ${i}`, i), 0, small);
  const kept = versionsOf("n", small);
  assert.ok(kept.length >= 1 && kept.length < 10);
  assert.equal(kept.at(-1)!.body, "text 9");
  while (makeRoom(small));
  assert.deepEqual(versionsOf("n", small), []);
});

test("task boxes toggle by their order, not inside code", () => {
  const body = "```\n- [ ] code\n```\n- [ ] a\n> 1. [x] b";
  assert.equal(toggleTask(body, 0), body.replace("- [ ] a", "- [x] a"));
  assert.equal(toggleTask(body, 1), body.replace("[x] b", "[ ] b"));
});

test("a link keeps its heading", () => {
  const href = /\((#note-[^)]*)\)/.exec(linkNotes("[[A/B (c)#Cups]]"))![1]!;
  assert.deepEqual(linkTarget(href), { title: "A/B (c)", heading: "Cups" });
});

test("quick open puts titles first and recent ones before the rest", () => {
  const n = (id: string, title: string, body: string) => ({
    id,
    title,
    body,
    tags: [],
  });
  const notes = [
    n("a", "Alpha", "beans"),
    n("b", "Beans", ""),
    n("c", "C", ""),
  ];
  assert.deepEqual(
    quickFind("beans", notes).map((x) => x.note.id),
    ["b", "a"],
  );
  assert.deepEqual(
    quickFind("", notes, ["c"]).map((x) => x.note.id),
    ["c", "a", "b"],
  );
});

test("the graph reaches the asked distance, links either way", () => {
  const edges = [
    ["a", "b"],
    ["c", "b"],
    ["c", "d"],
  ] as const;
  assert.deepEqual([...neighbourhood("a", edges, 1)], ["a", "b"]);
  assert.equal(neighbourhood("a", edges, 3).size, 4);
});
