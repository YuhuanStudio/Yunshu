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

test.after(() => {
  for (const t of tabs.splice(0)) t.close();
});
