import assert from "node:assert/strict";
import { test } from "node:test";
import { mediaParts, type Attached } from "../src/chat/attached.ts";
import { readCards, serves, serving, takes } from "../src/model-takes.ts";
import { parseLibraryData } from "../src/playground-library.ts";
import { toTaiwan } from "../src/zh-tw.ts";

const row = (
  id: string,
  kind: string,
  input?: string[],
  output?: string[],
) => ({
  id,
  kind,
  loaded: true,
  input_modalities: input,
  output_modalities: output,
});

test("what a model takes is what the engine reports, never its name or kind", () => {
  assert.equal(takes(row("Qwen-VL-omni", "vlm"), "image"), false);
  assert.equal(takes(row("x", "llm", ["text", "image"]), "image"), true);
  assert.equal(takes(row("x", "llm", ["text"]), "audio"), false);
});

test("what serves a role comes from the card's endpoints, and kind only when there are none", () => {
  const says = readCards({
    data: [
      {
        id: "asr",
        yunshu: { api: { endpoints: ["/v1/audio/transcriptions"] } },
      },
      {
        id: "see",
        yunshu: {
          api: { endpoints: ["/v1/chat/completions", "/v1/embeddings"] },
          input_modalities: ["text", "image"],
          output_modalities: ["text"],
          tools: { supported: false },
        },
      },
    ],
  });
  assert.equal(serves(row("asr", "asr"), "transcribe", says.get("asr")), true);
  assert.equal(serves(row("asr", "asr"), "translate", says.get("asr")), false);
  assert.equal(serves(row("see", "llm"), "read", says.get("see")), true);
  assert.equal(serves(row("see", "llm"), "embed", says.get("see")), false);
  assert.equal(says.get("see")?.tools, false);
  // an engine without endpoints on its cards
  assert.equal(serves(row("t", "tts"), "speak", undefined), true);
  assert.deepEqual(
    serving([row("asr", "asr"), row("see", "llm")], "transcribe", says).map(
      (m) => m.id,
    ),
    ["asr"],
  );
});

test("a recording goes as sound only to a model that hears, else as its words", () => {
  const wav: Attached = {
    kind: "audio",
    name: "a.wav",
    url: "data:audio/wav;base64,AAAA",
  };
  assert.equal(mediaParts(wav, true, false)[0].type, "input_audio");
  assert.match(
    JSON.stringify(mediaParts(wav, false, false)),
    /could not be passed on/,
  );
  // the person's corrected words stand, whatever the model hears
  assert.match(
    JSON.stringify(mediaParts({ ...wav, transcript: "right" }, true, false)),
    /right/,
  );
});

test("a video goes as its pictures and words, and says which are missing", () => {
  const video: Attached = {
    kind: "video",
    name: "v.mp4",
    url: "data:video/mp4;base64,AAAA",
    frames: ["data:image/jpeg;base64,A", "data:image/jpeg;base64,B"],
    times: [0.5, 1.5],
    transcript: "walnut",
  };
  const parts = mediaParts(video, false, true);
  assert.deepEqual(
    parts.map((p) => p.type),
    ["text", "image_url", "image_url"],
  );
  const blind = mediaParts(video, false, false);
  assert.equal(blind.length, 1);
  assert.match(JSON.stringify(blind), /pictures are not included/);
});

test("a picture that was not drawn and a recording's words are kept with the chat", () => {
  const { history } = parseLibraryData({
    history: [
      {
        id: "c",
        at: 1,
        model: "m",
        messages: [
          {
            role: "user",
            content: "",
            files: [
              {
                kind: "audio",
                name: "a.wav",
                url: "data:audio/wav;base64,AAAA",
                transcript: "hi",
              },
            ],
          },
          {
            role: "assistant",
            content: "",
            images: [{ id: "ig_1", status: "failed", reason: "no memory" }],
          },
        ],
      },
    ],
  });
  const [entry] = history;
  assert.equal(entry.messages[0].files?.[0].transcript, "hi");
  assert.equal(entry.messages[1].images?.[0].status, "failed");
  assert.equal(entry.messages[1].images?.[0].reason, "no memory");
});

test("Simplified turns into Taiwan's Traditional; code, links, Japanese and Traditional stand", async () => {
  assert.equal(await toTaiwan("软件和内存"), "軟體和記憶體");
  assert.equal(
    await toTaiwan("鼠标 `软件` [内存](https://a.tw/软件) https://b.tw/内存"),
    "滑鼠 `软件` [記憶體](https://a.tw/软件) https://b.tw/内存",
  );
  assert.equal(await toTaiwan("```\n软件\n```"), "```\n软件\n```");
  assert.equal(await toTaiwan("国会図書館です"), "国会図書館です");
  for (const same of ["台灣的軟體和記憶體", "後面的里程，只有干擾", "plain"])
    assert.equal(await toTaiwan(same), same);
});

test("a mention kept before places were, with names in its id, still opens", () => {
  const { history } = parseLibraryData({
    history: [
      {
        id: "old",
        at: 1,
        model: "m",
        messages: [
          {
            role: "user",
            content: "a fox",
            mentions: [
              {
                id: "tool:image draw picture",
                kind: "tool",
                ref: "image",
                label: "Image generation",
              },
            ],
          },
        ],
      },
    ],
  });
  const [mention] = history[0].messages[0].mentions!;
  assert.equal(mention.label, "Image generation");
  assert.equal(mention.at, undefined);
});

test("Taiwan conversion never normalizes protected code and URL bytes", async () => {
  assert.equal(
    await toTaiwan("软件 `臺灣` [软件](/臺灣/软件)"),
    "軟體 `臺灣` [軟體](/臺灣/软件)",
  );
  assert.equal(await toTaiwan("软件 `内存"), "軟體 `内存");
  assert.equal(await toTaiwan("软件 ``x ` 内存``"), "軟體 ``x ` 内存``");
  assert.equal(await toTaiwan("软件 [软件](/内存"), "軟體 [軟體](/内存");
});
