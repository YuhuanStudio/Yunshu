import assert from "node:assert/strict";
import test from "node:test";
import {
  answerKeyRequest,
  forgetAdminKeys,
  isAdminWrite,
  pendingKeyRequest,
  withAdminKey,
} from "../src/admin-key.ts";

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
  assert.equal(pendingKeyRequest()?.failed, false);
  answerKeyRequest("wrong");
  await tick();
  assert.equal(pendingKeyRequest()?.failed, true);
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
