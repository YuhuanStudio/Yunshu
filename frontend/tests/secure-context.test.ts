// LAN HTTP (http://192.168.x.x:8100) is not a secure context: crypto.randomUUID, navigator.clipboard and
// navigator.mediaDevices are undefined, and calling them threw inside the Playground send handler (12-14: the send
// button did nothing on another device).
import assert from "node:assert/strict";
import test from "node:test";
import {
  copyText,
  microphoneAvailable,
  randomId,
} from "../src/secure-context.ts";

function without<T>(obj: object, key: string, run: () => T): T {
  const had = Object.getOwnPropertyDescriptor(obj, key);
  Object.defineProperty(obj, key, {
    value: undefined,
    configurable: true,
    writable: true,
  });
  try {
    return run();
  } finally {
    if (had) Object.defineProperty(obj, key, had);
    else delete (obj as Record<string, unknown>)[key];
  }
}

test("randomId makes a v4 UUID without crypto.randomUUID", () => {
  const ids = without(globalThis.crypto, "randomUUID", () => [
    randomId(),
    randomId(),
  ]);
  for (const id of ids)
    assert.match(
      id,
      /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/,
    );
  assert.notEqual(ids[0], ids[1]);
});

test("copyText falls back to execCommand without navigator.clipboard, and rejects when nothing copied", async () => {
  let result = true;
  const calls: string[] = [];
  const area = {
    value: "",
    style: {},
    setAttribute() {},
    select() {},
    remove() {},
  };
  (globalThis as Record<string, unknown>).document = {
    createElement: () => area,
    body: { appendChild() {} },
    execCommand: (cmd: string) => (calls.push(cmd + ":" + area.value), result),
  };
  try {
    await without(navigator, "clipboard", () => copyText("hello"));
    assert.deepEqual(calls, ["copy:hello"]);
    result = false;
    await assert.rejects(without(navigator, "clipboard", () => copyText("x")));
  } finally {
    delete (globalThis as Record<string, unknown>).document;
  }
});

test("microphoneAvailable is false without navigator.mediaDevices", () => {
  assert.equal(
    without(navigator, "mediaDevices", () => microphoneAvailable()),
    false,
  );
});
