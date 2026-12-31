import assert from "node:assert/strict";
import test from "node:test";
import { librarySync, type LibrarySync } from "../src/library-sync.ts";
import type { HistoryEntry, Library } from "../src/playground-library.ts";
import {
  disk,
  installStorage,
  local,
  settled,
} from "./support/fake-storage.ts";

const BASE = "http://engine.test";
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
  await settled();
  return {
    sync,
    view,
    async add(entry: HistoryEntry) {
      const before = view.library;
      view.library = { ...before, history: [entry, ...before.history] };
      sync.save(before, view.library, entry.id);
      await settled();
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
    await settled();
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
