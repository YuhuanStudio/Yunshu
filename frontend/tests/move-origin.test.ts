import assert from "node:assert/strict";
import { test } from "node:test";
import { secureAddress, settled, trustedFrom } from "../src/move-origin.ts";

const at = (href: string) => new URL(href) as unknown as Location;

test("the same page over HTTPS, which knows where it was opened from", () => {
  assert.equal(
    secureAddress(19000, at("http://192.0.2.5:18999/console/#/playground")),
    "https://192.0.2.5:19000/console/?from=http%3A%2F%2F192.0.2.5%3A18999#/playground",
  );
});

test("only the plain side of the very same host hands anything over", () => {
  const here = at("https://192.0.2.5:19000/console/");
  assert.equal(
    trustedFrom("http://192.0.2.5:18999", here),
    "http://192.0.2.5:18999",
  );
  for (const other of [
    null,
    "",
    "http://192.0.2.6:18999",
    "http://192.0.2.5.example.com",
    "https://192.0.2.5:18999",
    "http://192.0.2.5:18999/console/",
    "javascript:alert(1)",
  ])
    assert.equal(trustedFrom(other, here), null, String(other));
  assert.equal(
    trustedFrom("http://192.0.2.5:18999", at("http://192.0.2.5:19000/")),
    null,
  );
});

test("settings move under the new address; what is there already stays", () => {
  const from = "http://a:1",
    to = "https://a:2";
  assert.deepEqual(
    settled(
      {
        "yunshu.notes": "n",
        "yunshu.default:http://a:1": '{"u":"http://a:1/v1"}',
        "yunshu.console.theme": "dark",
        other: "x",
      },
      from,
      to,
      (k) => k === "yunshu.console.theme",
    ),
    [
      ["yunshu.notes", "n"],
      ["yunshu.default:https://a:2", '{"u":"http://a:1/v1"}'],
    ],
  );
});

import { bringOver, openSecure } from "../src/move-origin.ts";
import { setTimeout as delay } from "node:timers/promises";

function browser(href: string) {
  const events = new EventTarget();
  const listeners = new Set<EventListener>();
  const child = { postMessage: (...args: unknown[]) => replies.push(args) };
  const replies: unknown[][] = [];
  const storage = new Map<string, string>([["yunshu.notes", "private notes"]]);
  const old = Object.getOwnPropertyDescriptors(globalThis);
  const win = {
    opener: child,
    open: () => child,
    addEventListener(type: string, listener: EventListener) {
      listeners.add(listener);
      events.addEventListener(type, listener);
    },
    removeEventListener(type: string, listener: EventListener) {
      listeners.delete(listener);
      events.removeEventListener(type, listener);
    },
  };
  for (const [key, value] of Object.entries({
    window: win,
    location: new URL(href),
    history: { replaceState: () => {} },
    localStorage: {
      get length() {
        return storage.size;
      },
      key: (i: number) => [...storage.keys()][i],
      getItem: (key: string) => storage.get(key) ?? null,
      setItem: (key: string, value: string) => storage.set(key, value),
    },
  }))
    Object.defineProperty(globalThis, key, { configurable: true, value });
  return {
    child,
    storage,
    replies,
    listeners,
    win,
    send(source: unknown, origin: string, data: unknown) {
      const event = new Event("message");
      Object.assign(event, { source, origin, data });
      events.dispatchEvent(event);
    },
    restore() {
      for (const key of ["window", "location", "history", "localStorage"])
        if (old[key]) Object.defineProperty(globalThis, key, old[key]);
        else Reflect.deleteProperty(globalThis, key);
    },
  };
}

test("only the window opened by this press can receive private data, once", async () => {
  const b = browser("http://a:1/console/");
  try {
    openSecure(2);
    b.send(
      { postMessage: (...args: unknown[]) => b.replies.push(args) },
      "https://a:2",
      { type: "yunshu-bring" },
    );
    await delay(0);
    assert.equal(b.replies.length, 0);
    assert.equal(b.listeners.size, 1);
    b.send(b.child, "https://a:2", { type: "yunshu-bring" });
    b.send(b.child, "https://a:2", { type: "yunshu-bring" });
    await delay(0);
    assert.equal(b.replies.length, 1);
    assert.equal(b.listeners.size, 0);
  } finally {
    b.restore();
  }
});

test("a blocked popup leaves no transfer listener", () => {
  const b = browser("http://a:1/console/");
  b.win.open = () => null as never;
  try {
    openSecure(2);
    assert.equal(b.listeners.size, 0);
  } finally {
    b.restore();
  }
});

test("receiver removes its listener on timeout and on success", async () => {
  const b = browser("https://a:2/console/?from=http%3A%2F%2Fa%3A1");
  try {
    await bringOver(5);
    assert.equal(b.listeners.size, 0);
    const pending = bringOver(100);
    b.send({}, "http://a:1", {
      type: "yunshu-brought",
      data: { settings: {}, library: { history: [], presets: [] } },
    });
    assert.equal(b.listeners.size, 1);
    b.send(b.child, "http://a:1", {
      type: "yunshu-brought",
      data: { settings: {}, library: { history: [], presets: [] } },
    });
    await pending;
    assert.equal(b.listeners.size, 0);
  } finally {
    b.restore();
  }
});

test("moving a setting's address never rewrites note text or a secret", () => {
  const from = "http://a:1",
    to = "https://a:2";
  assert.deepEqual(
    settled(
      {
        "yunshu.notes": `notes link to ${from}`,
        "yunshu.agent.secrets": JSON.stringify({ id: `secret-${from}` }),
        "yunshu.console.rememberedToken": JSON.stringify({
          baseUrl: from,
          token: `secret-${from}`,
        }),
        "yunshu.console.url": from,
        "yunshu.console.defaults:http://a:10": "other service",
      },
      from,
      to,
      () => false,
    ),
    [
      ["yunshu.notes", `notes link to ${from}`],
      ["yunshu.agent.secrets", JSON.stringify({ id: `secret-${from}` })],
      [
        "yunshu.console.rememberedToken",
        JSON.stringify({ baseUrl: to, token: `secret-${from}` }),
      ],
      ["yunshu.console.url", to],
      ["yunshu.console.defaults:http://a:10", "other service"],
    ],
  );
});

import {
  disk,
  installStorage,
  settled as diskSettled,
} from "./support/fake-storage.ts";
import { readStoredLibrary } from "../src/library-store.ts";
const chat = (id: string, content = id) => ({
  id,
  title: id,
  at: 1,
  model: "m",
  messages: [{ role: "user", content }],
});
const preset = {
  id: "p",
  name: "Preset",
  system: "",
  temperature: 1,
  maxTokens: null,
  thinking: "auto",
  format: "text",
  model: "m",
};

async function receiveLibrary(
  library: unknown,
  settings: Record<string, string> = {},
) {
  const b = browser("https://a:2/console/?from=http%3A%2F%2Fa%3A1");
  try {
    const pending = bringOver(100);
    b.send(b.child, "http://a:1", {
      type: "yunshu-brought",
      data: { settings, library },
    });
    await pending;
  } finally {
    b.restore();
  }
}

test("a handoff adds missing chats and presets without replacing HTTPS records, even on a second press", async () => {
  installStorage();
  disk.records.set("https://a:2\nh\nhere", chat("here"));
  disk.records.set("https://a:2\nh\nsame", chat("same", "HTTPS edit"));
  const library = {
    history: [chat("there", "x".repeat(6_000_000)), chat("same", "HTTP edit")],
    presets: [preset],
  };
  await receiveLibrary(library);
  await receiveLibrary(library);
  const kept = await readStoredLibrary("https://a:2");
  assert.equal(kept?.history.length, 3);
  assert.equal(kept?.presets.length, 1);
  assert.equal(
    kept?.history.find((x) => x.id === "same")?.messages[0].content,
    "HTTPS edit",
  );
  assert.equal(
    kept?.history.find((x) => x.id === "there")?.messages[0].content.length,
    6_000_000,
  );
});

test("presets move even when no chat was saved", async () => {
  installStorage();
  await receiveLibrary({ history: [], presets: [preset] });
  assert.equal((await readStoredLibrary("https://a:2"))?.presets.length, 1);
});

test("a full local settings store does not prevent the IndexedDB handoff", async () => {
  installStorage();
  const b = browser("https://a:2/console/?from=http%3A%2F%2Fa%3A1");
  Object.defineProperty(globalThis, "localStorage", {
    configurable: true,
    value: {
      getItem: () => null,
      setItem: () => {
        throw new Error("full");
      },
    },
  });
  try {
    const pending = bringOver(100);
    b.send(b.child, "http://a:1", {
      type: "yunshu-brought",
      data: {
        settings: { "yunshu.console.theme": "dark" },
        library: { history: [chat("there")], presets: [] },
      },
    });
    await pending;
    assert.equal((await readStoredLibrary("https://a:2"))?.history.length, 1);
  } finally {
    b.restore();
  }
});

test("the secure address preserves query switches and replaces only from", () => {
  assert.equal(
    secureAddress(
      443,
      at("http://[::1]:18999/console/?push=0&from=old#/playground"),
    ),
    "https://[::1]/console/?push=0&from=http%3A%2F%2F%5B%3A%3A1%5D%3A18999#/playground",
  );
});

test("the standard HTTPS port is compared as a canonical message origin", async () => {
  const b = browser("http://a:1/console/");
  try {
    openSecure(443);
    b.send(b.child, "https://a", { type: "yunshu-bring" });
    await diskSettled();
    const received = b.replies.length;
    // Also dispose the pre-repair listener if the canonical origin was rejected.
    b.send(b.child, "https://a:443", { type: "yunshu-bring" });
    await diskSettled();
    assert.equal(received, 1);
  } finally {
    b.restore();
  }
});

test("a pre-existing HTTPS notebook still receives missing notes, preserving colliding edits", async () => {
  const b = browser("https://a:2/console/?from=http%3A%2F%2Fa%3A1");
  const note = (id: string, body: string) => ({
    id,
    title: id,
    body,
    tags: [],
    folder: null,
    updated: 1,
  });
  b.storage.set(
    "yunshu.notes",
    JSON.stringify({ folders: [], notes: [note("same", "HTTPS edit")] }),
  );
  try {
    for (let i = 0; i < 2; i++) {
      const pending = bringOver(100);
      b.send(b.child, "http://a:1", {
        type: "yunshu-brought",
        data: {
          settings: {
            "yunshu.notes": JSON.stringify({
              folders: [{ id: "f", name: "From HTTP" }],
              notes: [
                note("same", "HTTP edit"),
                note("missing", "another note"),
              ],
            }),
          },
          library: { history: [], presets: [] },
        },
      });
      await pending;
    }
    const book = JSON.parse(b.storage.get("yunshu.notes")!);
    assert.equal(book.notes.length, 2);
    assert.equal(
      book.notes.find((n: { id: string }) => n.id === "same").body,
      "HTTPS edit",
    );
    assert.equal(
      book.notes.find((n: { id: string }) => n.id === "missing").body,
      "another note",
    );
    assert.equal(book.folders.length, 1);
  } finally {
    b.restore();
  }
});

test("an interrupted full-disk handoff can be retried with picture bytes intact", async () => {
  installStorage();
  const entry = {
    ...chat("picture"),
    messages: [
      {
        role: "assistant",
        content: "",
        images: [
          {
            id: "i",
            status: "done",
            url: "data:image/png;base64," + "A".repeat(6_000_000),
          },
        ],
      },
    ],
  };
  disk.full = true;
  await receiveLibrary({ history: [entry], presets: [preset] });
  assert.equal(disk.records.size, 0);
  disk.full = false;
  await receiveLibrary({ history: [entry], presets: [preset] });
  const kept = await readStoredLibrary("https://a:2");
  assert.equal(
    kept?.history[0].messages[0].images?.[0].url,
    entry.messages[0].images[0].url,
  );
  assert.equal(kept?.presets.length, 1);
});

test("the sender still carries IndexedDB chats when localStorage is blocked", async () => {
  installStorage();
  disk.records.set("http://a:1\nh\nchat", chat("chat"));
  const b = browser("http://a:1/console/");
  Object.defineProperty(globalThis, "localStorage", {
    configurable: true,
    get() {
      throw new Error("denied");
    },
  });
  try {
    openSecure(2);
    b.send(b.child, "https://a:2", { type: "yunshu-bring" });
    await diskSettled();
    const payload = b.replies[0][0] as {
      data: { settings: object; library: { history: { id: string }[] } };
    };
    assert.deepEqual(payload.data.settings, {});
    assert.equal(payload.data.library.history[0].id, "chat");
  } finally {
    b.restore();
  }
});
