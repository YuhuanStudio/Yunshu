import assert from "node:assert/strict";
import test from "node:test";
import { exposureOf } from "../src/exposure.ts";

test("a console bound to every interface is never reported as this machine only", () => {
  assert.equal(
    exposureOf("127.0.0.1", { engine: "127.0.0.1", console: "0.0.0.0" }),
    "lan",
  );
  assert.equal(exposureOf("localhost", { engine: "0.0.0.0" }), "lan");
});

test("this machine only is said only when every server said loopback", () => {
  assert.equal(
    exposureOf("127.0.0.1", { engine: "127.0.0.1", console: "127.0.0.1" }),
    "loopback",
  );
  assert.equal(exposureOf("127.0.0.1", { engine: "::1" }), "loopback");
  assert.equal(exposureOf("127.0.0.1", { engine: null }), "unknown");
  assert.equal(
    exposureOf("127.0.0.1", { engine: "127.0.0.1", console: null }),
    "unknown",
  );
});

test("reaching the page over the network is proof enough", () => {
  assert.equal(exposureOf("192.168.1.5", { engine: null }), "lan");
});
