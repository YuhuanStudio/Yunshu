import { strict as assert } from "node:assert";
import { test } from "node:test";
import { missedBetween } from "../src/recentRequests.ts";

test("ring gaps count only within the same boot and a full snapshot", () => {
  const before = { boot_id: "a", latest_seq: 10 };
  const page = {
    boot_id: "a",
    latest_seq: 15,
    capacity: 2,
    data: [
      { request_id: "15", seq: 15 },
      { request_id: "14", seq: 14 },
    ],
  };
  assert.equal(missedBetween(before, page), 3);
  assert.equal(missedBetween({ ...before, boot_id: "b" }, page), 0);
  assert.equal(missedBetween(before, { ...page, capacity: 512 }), 0);
  // a restricted view: the server gives no count, only that the sequence moved
  assert.equal(missedBetween(before, { ...page, missed: null }), null);
  assert.equal(
    missedBetween(before, { ...page, missed: null, capacity: 512 }),
    0,
  );
});
