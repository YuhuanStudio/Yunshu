import assert from "node:assert/strict";
import test from "node:test";
import {
  answerKeyRequest,
  adminKeyEpoch,
  forgetAdminKeys,
  isAdminWrite,
  keepMadeKey,
  pendingKeyRequest,
  signOutAdminKeys,
  withAdminKey,
} from "../src/admin-key.ts";
import { refusalKind } from "../src/refusal-kind.ts";
import { requestAdminKey } from "../src/request-admin-key.ts";

const conn = { baseUrl: "http://x.test", token: "infer" };
const refuse = () => Object.assign(new Error("no"), { status: 403 });
const tick = () => new Promise((r) => setTimeout(r));
/** A server that only takes the admin key. */
const server = (sent: string[]) => async (c: { token: string }) => {
  sent.push(c.token);
  if (c.token !== "admin") throw refuse();
  return "done";
};

test("a refused change asks for a key and is sent again with it", async () => {
  forgetAdminKeys();
  const sent: string[] = [];
  const result = withAdminKey(conn, true, server(sent));
  await tick();
  assert.equal(pendingKeyRequest()?.refusal?.retry, false);
  answerKeyRequest("wrong");
  await tick();
  assert.equal(pendingKeyRequest()?.refusal?.retry, true);
  answerKeyRequest("admin");
  assert.equal(await result, "done");
  assert.deepEqual(sent, ["infer", "wrong", "admin"]);
  // kept for the next change of this address
  assert.equal(await withAdminKey(conn, true, server(sent)), "done");
  assert.equal(sent.at(-1), "admin");
  assert.equal(pendingKeyRequest(), null);
});

test("cancelling keeps the first refusal; reads are never asked about", async () => {
  forgetAdminKeys();
  const result = withAdminKey(conn, true, server([]));
  await tick();
  answerKeyRequest(null);
  await assert.rejects(result, { status: 403 });
  await assert.rejects(withAdminKey(conn, false, server([])), { status: 403 });
  assert.equal(pendingKeyRequest(), null);
});

test("only changes to the server count as admin writes", () => {
  assert.equal(isAdminWrite("POST", "/yunshu/maintenance"), true);
  assert.equal(isAdminWrite("DELETE", "/requests/r1"), true);
  assert.equal(isAdminWrite("POST", "/models/load"), true);
  assert.equal(isAdminWrite("POST", "/chat/completions"), false);
  assert.equal(isAdminWrite("GET", "/yunshu/keys"), false);
});

test("the key is kept for the tab, and a refused read drops it and is sent without it", async () => {
  const items = new Map<string, string>();
  globalThis.sessionStorage = {
    getItem: (k: string) => items.get(k) ?? null,
    setItem: (k: string, v: string) => void items.set(k, v),
    removeItem: (k: string) => void items.delete(k),
    key: (i: number) => [...items.keys()][i] ?? null,
    get length() {
      return items.size;
    },
  } as Storage;
  forgetAdminKeys();
  const result = withAdminKey(conn, true, server([]));
  await tick();
  answerKeyRequest("admin");
  await result;
  assert.deepEqual([...items.values()], ["admin"]);
  // the key was rotated: a read this Mac may make without one still answers
  const sent: string[] = [];
  const read = await withAdminKey(conn, false, async (c) => {
    sent.push(c.token);
    if (c.token === "admin")
      throw Object.assign(new Error("no"), { status: 401 });
    return "read";
  });
  assert.equal(read, "read");
  assert.deepEqual(sent, ["admin", "infer"]);
  assert.equal(items.size, 0);
});

test("signing out drops every kept key", async () => {
  const result = withAdminKey(conn, true, server([]));
  await tick();
  answerKeyRequest("admin");
  await result;
  signOutAdminKeys();
  const again: string[] = [];
  const asked = withAdminKey(conn, true, server(again));
  await tick();
  assert.equal(pendingKeyRequest()?.refusal?.retry, false);
  answerKeyRequest(null);
  await assert.rejects(asked);
  assert.deepEqual(again, ["infer"]);
});

test("a setting nobody may change from here is not asked about", async () => {
  forgetAdminKeys();
  await assert.rejects(
    withAdminKey(conn, true, async () => {
      throw Object.assign(new Error("no"), {
        status: 403,
        code: "exec_setting_read_only",
      });
    }),
    { status: 403 },
  );
  assert.equal(pendingKeyRequest(), null);
});

test("an admin key just made here is not asked for", async () => {
  forgetAdminKeys();
  keepMadeKey(conn.baseUrl, { key: { scopes: ["infer"] }, secret: "infer2" });
  keepMadeKey(conn.baseUrl, { key: { scopes: ["admin"] }, secret: "admin" });
  const sent: string[] = [];
  assert.equal(await withAdminKey(conn, true, server(sent)), "done");
  assert.deepEqual(sent, ["admin"]);
  assert.equal(pendingKeyRequest(), null);
});

const said = (status: number, message: string) =>
  Object.assign(new Error("no"), { status, detail: { message } });

test("the refusal says which of the server's reasons it is", () => {
  const kind = (status: number, text: string) => refusalKind(status, text);
  assert.equal(kind(401, "Invalid or missing API key"), "unknown");
  assert.equal(
    kind(403, "This API key lacks the 'admin' scope required"),
    "scope",
  );
  assert.equal(
    kind(429, "Too many failed authentication attempts"),
    "throttled",
  );
  assert.equal(
    kind(401, "No authentication configured, and this request"),
    "noauth",
  );
  assert.equal(
    kind(
      403,
      "Refused: this page was not served from the address it is writing to",
    ),
    "origin",
  );
});

test("an engine without auth is named before any key is typed", async () => {
  forgetAdminKeys();
  const result = withAdminKey(conn, true, async () => {
    throw said(
      401,
      "No authentication configured, and this request does not come from this machine.",
    );
  });
  await tick();
  assert.equal(
    refusalKind(
      pendingKeyRequest()?.refusal?.status,
      pendingKeyRequest()!.refusal!.text,
    ),
    "noauth",
  );
  answerKeyRequest(null);
  await assert.rejects(result);
});

test("a pasted key loses the note that came with it", async () => {
  forgetAdminKeys();
  const key = "ysk-" + "a".repeat(43);
  const sent: string[] = [];
  const result = withAdminKey(conn, true, async (c) => {
    sent.push(c.token);
    if (c.token !== key) throw refuse();
    return "done";
  });
  await tick();
  answerKeyRequest(`${key}\n(shown once; id k_123)`);
  assert.equal(await result, "done");
  assert.equal(sent.at(-1), key);
});

test("a key that is only throttled is not kept", async () => {
  forgetAdminKeys();
  let calls = 0;
  const result = withAdminKey(conn, true, async () => {
    throw ++calls === 1
      ? refuse()
      : said(429, "Too many failed authentication attempts");
  });
  await tick();
  answerKeyRequest("guess");
  await tick();
  assert.equal(
    refusalKind(
      pendingKeyRequest()?.refusal?.status,
      pendingKeyRequest()!.refusal!.text,
    ),
    "throttled",
  );
  answerKeyRequest(null);
  await assert.rejects(result);
});

test("a panel's button takes a key the server accepts, once for all panels", async () => {
  forgetAdminKeys();
  const before = adminKeyEpoch();
  const real = globalThis.fetch;
  globalThis.fetch = (async (_url: unknown, init?: RequestInit) =>
    new Headers(init?.headers).get("authorization") === "Bearer admin"
      ? new Response("{}")
      : new Response(
          JSON.stringify({ error: { message: "Invalid or missing API key" } }),
          { status: 401 },
        )) as typeof fetch;
  try {
    const done = requestAdminKey(conn.baseUrl);
    await tick();
    answerKeyRequest("wrong");
    await new Promise((r) => setTimeout(r, 20));
    assert.equal(
      refusalKind(
        pendingKeyRequest()?.refusal?.status,
        pendingKeyRequest()!.refusal!.text,
      ),
      "unknown",
    );
    answerKeyRequest("admin");
    assert.equal(await done, true);
  } finally {
    globalThis.fetch = real;
  }
  assert.equal(adminKeyEpoch(), before + 1);
  const sent: string[] = [];
  await withAdminKey(conn, false, server(sent));
  assert.deepEqual(sent, ["admin"]);
});
