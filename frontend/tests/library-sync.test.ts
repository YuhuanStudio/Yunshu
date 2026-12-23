import assert from "node:assert/strict";
import test from "node:test";
import { librarySync, type LibrarySync } from "../src/library-sync.ts";
import type { HistoryEntry, Library } from "../src/playground-library.ts";
import { disk, installStorage, local } from "./support/fake-storage.ts";

const BASE = "http://engine.test";
const sleep = (ms = 40) => new Promise((r) => setTimeout(r, ms));
const chat = (id: string, at: number, text = id): HistoryEntry => ({
  id,
  title: id,
  at,
  model: "m",
  messages: [{ role: "user", content: text }],
});
const empty: Library = { presets: [], history: [] };

const tabs: LibrarySync[] = [];
/** One browser tab: its store object and what its page shows. */
async function tab() {
  const view = { library: empty, stored: true };
  const sync = librarySync(BASE, {
    show: (l) => (view.library = l),
    stored: (ok) => (view.stored = ok),
    forked: () => {},
  });
  tabs.push(sync);
  await sleep();
  return {
    sync,
    view,
    async add(entry: HistoryEntry) {
      const before = view.library;
      view.library = { ...before, history: [entry, ...before.history] };
      sync.save(before, view.library, entry.id);
      await sleep();
    },
  };
}
const texts = (l: Library) =>
  l.history.map((h) => h.messages.map((m) => m.content).join("|")).sort();
const reload = async () => {
  for (const t of tabs.splice(0)) t.close();
  return tab();
};
const begin = () => {
  for (const t of tabs.splice(0)) t.close();
  installStorage();
};

test("a full disk and a library over 5 MB: the new chat survives a reload (H41-1)", async () => {
  begin();
  const a = await tab();
  await a.add(chat("big", 1, "x".repeat(6_000_000)));
  disk.full = true;
  await a.add(chat("new", 2));
  assert.equal(a.view.stored, false);
  disk.full = false;
  const again = await reload();
  assert.ok(again.view.library.history.some((h) => h.id === "new"));
});

test("unstored chats of two tabs both survive, and another tab's write removes neither (H41-1)", async () => {
  begin();
  const a = await tab(),
    b = await tab();
  disk.full = true;
  await a.add(chat("from a", 1));
  await b.add(chat("from b", 2));
  disk.full = false;
  const c = await tab();
  await c.add(chat("from c", 3));
  const again = await reload();
  assert.deepEqual(texts(again.view.library), ["from a", "from b", "from c"]);
  assert.equal(
    [...local.keys()].filter((k) => k.includes("unsaved")).length,
    0,
  );
});

test("reloads on a disk that stays full do not multiply an unstored chat", async () => {
  begin();
  let last = await tab();
  disk.full = true;
  const go = async (at: number) => {
    const before = last.view.library;
    const entry = chat("first", at, `turn ${at}`);
    last.view.library = {
      ...before,
      history: [entry, ...before.history.filter((h) => h.id !== "first")],
    };
    last.sync.save(before, last.view.library, "first");
    await sleep();
  };
  for (let at = 1; at <= 5; at++) {
    await go(at);
    last = await reload();
  }
  assert.deepEqual(texts(last.view.library), ["turn 5"]);
  disk.full = false;
});

test("a copy that its open tab wrote again since is not removed", async () => {
  begin();
  const a = await tab();
  disk.full = true;
  await a.add(chat("one", 1));
  const b = await tab();
  await a.add(chat("two", 2));
  await b.add(chat("from b", 3));
  const again = await reload();
  assert.ok(again.view.library.history.some((h) => h.id === "two"));
  disk.full = false;
});

test.after(() => {
  for (const t of tabs.splice(0)) t.close();
});

const legacy = (...history: HistoryEntry[]) =>
  disk.records.set(BASE, { presets: [], history });

test("what an old tab adds after the migration is taken in, and deleted chats stay deleted (H41-2)", async () => {
  begin();
  legacy(chat("kept", 1), chat("deleted", 2), chat("continued", 3));
  const a = await tab();
  const before = a.view.library;
  a.view.library = {
    ...before,
    history: before.history.filter((h) => h.id !== "deleted"),
  };
  a.sync.save(before, a.view.library);
  await sleep();
  // the old tab goes on: a new chat, and a later turn in an old one
  legacy(
    chat("kept", 1),
    chat("deleted", 2),
    chat("continued", 5, "more from the old tab"),
    chat("added", 6),
  );
  const b = await reload();
  assert.deepEqual(texts(b.view.library), [
    "added",
    "kept",
    "more from the old tab",
  ]);
});

test("a chat changed on both sides is kept twice, once however often the old tab saves (H41-2)", async () => {
  begin();
  legacy(chat("c", 1, "start"));
  const a = await tab();
  const before = a.view.library;
  a.view.library = {
    ...before,
    history: [chat("c", Date.now(), "new console")],
  };
  a.sync.save(before, a.view.library, "c");
  await sleep();
  legacy(chat("c", Date.now() + 1000, "old console"));
  await reload();
  legacy(chat("c", Date.now() + 2000, "old console, more"));
  const b = await reload();
  assert.deepEqual(texts(b.view.library), ["new console", "old console, more"]);
});

test("an upgrade on a full disk shows the old chats and says they are not saved (H41-4)", async () => {
  begin();
  legacy(chat("old", 1));
  disk.full = true;
  const a = await tab();
  assert.deepEqual(texts(a.view.library), ["old"]);
  assert.equal(a.view.stored, false);
  disk.full = false;
  await a.add(chat("new", 2));
  const b = await reload();
  assert.deepEqual(texts(b.view.library), ["new", "old"]);
});

test("a chat an old tab imports after the upgrade, with an old date, is taken in", async () => {
  begin();
  legacy(chat("kept", 5), chat("deleted", 6));
  const a = await tab();
  const before = a.view.library;
  a.view.library = {
    ...before,
    history: before.history.filter((h) => h.id !== "deleted"),
  };
  a.sync.save(before, a.view.library);
  await sleep();
  legacy(chat("kept", 5), chat("deleted", 6), chat("imported", 1));
  const b = await reload();
  assert.deepEqual(texts(b.view.library), ["imported", "kept"]);
});
