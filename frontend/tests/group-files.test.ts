import assert from "node:assert/strict";
import test from "node:test";
import { groupStore, type Group } from "../src/group-store.ts";
import { talk, talks, type TalkEnv } from "../src/group-talk-run.ts";
import { keepFile, readFile } from "../src/group-files.ts";
import {
  calledOn,
  drawPrompt,
  heardBy,
  whoAnswers,
} from "../src/group-talk.ts";
import {
  classifyFile,
  DOCUMENT_MAX_BYTES,
  IMAGE_MAX_BYTES,
} from "../src/playground-files.ts";
import type { CompletionBody } from "../src/stream.ts";

const member = (id: string, name: string, kind?: "image") => ({
  id,
  name,
  role: "",
  model: "",
  color: "blue" as const,
  notes: "",
  ...(kind ? { kind } : {}),
});
const ann = member("a", "Ann");
const art = member("c", "Artist", "image");
const room = (over: Partial<Group> = {}): Group => ({
  id: "r",
  name: "Site",
  about: "",
  folder: "",
  answers: "all",
  members: [ann, art],
  lead: "a",
  messages: [],
  createdAt: 0,
  ...over,
});
const you = (text: string, to: string[] = []) => ({
  id: "u",
  at: 0,
  text,
  to,
});

test("a drawing member answers when named, or when nobody talks", () => {
  assert.deepEqual(whoAnswers(room(), you("hi")), ["a"]);
  assert.deepEqual(whoAnswers(room(), you("x", ["c"])), ["c"]);
  assert.deepEqual(whoAnswers(room({ members: [art] }), you("x")), ["c"]);
  assert.deepEqual(calledOn(room(), "a", "@Artist a cat"), ["c"]);
});

test("the words drawn are those that called, without the names", () => {
  assert.equal(
    drawPrompt(room(), art, [you("@Artist a red fox")]),
    "a red fox",
  );
  assert.equal(
    drawPrompt(room(), art, [
      you("a lighthouse at night"),
      { ...you("@artist", ["c"]), id: "v" },
    ]),
    "a lighthouse at night",
  );
  assert.equal(drawPrompt(room(), art, [you("@Artist", ["c"])]), "Site");
});

test("a chosen file is a picture, a document or refused", () => {
  const f = (name: string, type: string, size = 10) =>
    classifyFile({ name, type, size });
  assert.deepEqual(f("a.png", "image/png"), {
    kind: "image",
    mime: "image/png",
  });
  assert.deepEqual(f("a.md", ""), { kind: "doc", mime: "text/markdown" });
  assert.deepEqual(f("a.gif", "image/gif"), { refused: "image" });
  assert.deepEqual(f("a.png", "image/png", IMAGE_MAX_BYTES + 1), {
    refused: "image",
  });
  assert.deepEqual(f("a.pdf", "", DOCUMENT_MAX_BYTES + 1), { refused: "doc" });
});

const withFiles = () =>
  room({
    members: [ann],
    messages: [
      {
        ...you("look"),
        files: [
          { id: "p", kind: "image", name: "p.png", size: 3 },
          { id: "d", kind: "doc", name: "d.txt", size: 3 },
        ],
      },
    ],
  });

test("only a model that sees is sent pictures; the other is told", async () => {
  await keepFile("p", "data:image/png;base64,AAAA");
  await keepFile("d", "data:text/plain;base64,AAAA");
  for (const sees of [true, false]) {
    let sent: CompletionBody | undefined;
    const env: TalkEnv = {
      pick: () => "m",
      sees: () => sees,
      mcp: [],
      async stream(body, onDelta) {
        sent = body;
        onDelta({ content: "ok" });
      },
      describe: (e) => ({ message: String(e) }),
    };
    groupStore.set([withFiles()]);
    await talk("r", env);
    const content = sent!.messages.at(-1)!.content;
    assert.ok(Array.isArray(content));
    assert.deepEqual(
      content.map((p) => p.type),
      sees ? ["text", "image_url", "file"] : ["text", "file"],
    );
    assert.equal(
      groupStore.get()[0]!.messages.at(-1)!.unseen,
      sees ? undefined : 1,
    );
  }
  assert.equal(
    typeof heardBy(withFiles(), ann, withFiles().messages, "You")[0]!.content,
    "string",
  );
});

test("a drawn picture stays out of the room's text, and goes when the room is cleared", async () => {
  groupStore.set([room({ messages: [you("@Artist a fox", ["c"])] })]);
  await talk("r", {
    pick: () => "m",
    mcp: [],
    drawer: () => "img",
    draw: async () => "data:image/png;base64,AAAA",
    stream: async () => assert.fail("a drawer asks no chat model"),
    describe: (e) => ({ message: String(e) }),
  });
  assert.equal(talks.get().r, undefined);
  const made = groupStore.get()[0]!.messages.at(-1)!;
  assert.equal(made.from, "c");
  assert.equal(made.files![0]!.prompt, "a fox");
  assert.ok(!JSON.stringify(groupStore.get()).includes("base64"));
  const id = made.files![0]!.id;
  assert.ok(await readFile(id));
  groupStore.set([room()]);
  assert.equal(await readFile(id), undefined);
});

test("with no image model the drawer says so and can be asked again", async () => {
  groupStore.set([room({ messages: [you("x", ["c"])] })]);
  await talk("r", {
    pick: () => "m",
    mcp: [],
    drawer: () => undefined,
    stream: async () => {},
    describe: (e) => ({ message: String(e) }),
  });
  assert.ok(talks.get().r!.problem);
  assert.deepEqual(talks.get().r!.rest, ["c"]);
});
