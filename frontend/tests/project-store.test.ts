import assert from "node:assert/strict";
import { test } from "node:test";
import {
  chatsIn,
  recentFolders,
  unfiledFolders,
  type Project,
} from "../src/project-store.ts";

const project = (id: string, path: string, used: number): Project => ({
  id,
  name: id,
  description: "",
  path,
  instructions: "",
  pinned: false,
  created: 0,
  used,
});

test("recent folders: newest first, once each, narrowed by what is typed", () => {
  const all = [
    project("a", "~/old", 1),
    project("b", "~/site", 3),
    project("c", "~/site", 2),
    project("d", "", 4),
  ];
  assert.deepEqual(recentFolders(all), ["~/site", "~/old"]);
  assert.deepEqual(recentFolders(all, "OL"), ["~/old"]);
  assert.deepEqual(recentFolders(all, "~/site"), []);
});

test("a project's conversations are those filed under it, newest first", () => {
  const names = [
    { id: "1", at: 1 },
    { id: "2", at: 2 },
    { id: "3", at: 3 },
  ];
  assert.deepEqual(
    chatsIn("p", names, { "1": "p", "2": "q", "3": "p" }).map((c) => c.id),
    ["3", "1"],
  );
});

test("folders of groups that no project has, once each", () => {
  const groups = [
    { name: "a", folder: "~/work/site" },
    { name: "b", folder: "~/work/site" },
    { name: "c", folder: "~/kept" },
    { name: "d", folder: "" },
  ];
  assert.deepEqual(unfiledFolders(groups, [{ path: "~/kept" }]), [
    { path: "~/work/site", name: "site", by: "a" },
  ]);
});
